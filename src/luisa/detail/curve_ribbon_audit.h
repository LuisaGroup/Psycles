#pragma once

#include "../../render/world/geometry/curve_ribbon_component.h"
#include "curve_bspline_bounds.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <ostream>

namespace psycles::luisa_backend::detail {

// CPU verification of valid procedural candidates from the original control
// hull. This deliberately uses the upload implementation for the new bounds.
struct CurveRibbonAudit {
  struct Result {
    bool overlaps{};
    bool overlaps_prefix{};
    double excess{};
  };

  struct Counts {
    std::uint64_t checked{}, tight_misses{}, wide_misses{}, new_misses{};
    std::uint64_t tight_prefix_misses{}, wide_prefix_misses{};
    std::uint64_t tight_outside{}, wide_outside{}, new_outside{};
    double tight_max{}, wide_max{};
    std::uint32_t worst_instance{}, worst_segment{};

    void add(const Result &tight, const Result &wide, const luisa::uint4 &meta) noexcept {
      ++checked;
      tight_misses += !tight.overlaps;
      wide_misses += !wide.overlaps;
      new_misses += !tight.overlaps && wide.overlaps;
      tight_prefix_misses += !tight.overlaps_prefix;
      wide_prefix_misses += !wide.overlaps_prefix;
      tight_outside += tight.excess > 0.0;
      wide_outside += wide.excess > 0.0;
      new_outside += tight.excess > 0.0 && wide.excess == 0.0;
      if (tight.excess > tight_max) {
        tight_max = tight.excess;
        worst_instance = meta.z;
        worst_segment = meta.w;
      }
      wide_max = std::max(wide_max, wide.excess);
    }

    void json(std::ostream &out) const {
      out << "{\"checked\":" << checked
          << ",\"tight_ray_misses\":" << tight_misses << ",\"wide_ray_misses\":" << wide_misses
          << ",\"new_ray_misses\":" << new_misses
          << ",\"tight_prefix_misses\":" << tight_prefix_misses
          << ",\"wide_prefix_misses\":" << wide_prefix_misses
          << ",\"tight_point_outside\":" << tight_outside
          << ",\"wide_point_outside\":" << wide_outside
          << ",\"new_point_outside\":" << new_outside
          << ",\"tight_max_excess\":" << tight_max << ",\"wide_max_excess\":" << wide_max;
      if (tight_max > 0.0) {
        out << ",\"worst_instance\":" << worst_instance << ",\"worst_segment\":" << worst_segment;
      }
      out << '}';
    }
  };

  Counts all, guarded;
  std::array<Counts, CurveRibbonProbe::domain_count> by_domain{};
  std::array<luisa::uint4, CurveRibbonProbe::audit_vectors> worst{};
  std::uint64_t invalid{};

  void check(const luisa::uint4 *record) noexcept {
    const auto floats = [](const luisa::uint4 &v) {
      return Vec4f{std::bit_cast<float>(v.x), std::bit_cast<float>(v.y),
                   std::bit_cast<float>(v.z), std::bit_cast<float>(v.w)};
    };
    const auto xyz_finite = [](Vec4f v) {
      return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    };
    const auto o = floats(record[0]), d = floats(record[1]);
    const auto &meta = record[6];
    const double t = std::bit_cast<float>(meta.x);
    if (meta.y >= by_domain.size() || !xyz_finite(o) || !xyz_finite(d) ||
        (d.x == 0.0f && d.y == 0.0f && d.z == 0.0f) || !std::isfinite(t) ||
        !std::isfinite(o.w) || !(t >= o.w && t <= d.w)) {
      ++invalid;
      return;
    }
    const auto a = floats(record[2]), b = floats(record[3]);
    const auto c = floats(record[4]), e = floats(record[5]);
    for (const auto &key : {a, b, c, e}) {
      if (!xyz_finite(key) || !std::isfinite(key.w)) {
        ++invalid;
        return;
      }
    }
    const auto tight = bspline_bezier_bounds(a, b, c, e);
    // Match segment_bounds(..., false) with float min/max and radius expansion.
    luisa::compute::AABB wide{};
    const auto radius = std::max(std::max(a.w, b.w), std::max(c.w, e.w));
    const auto axis_bounds = [&](unsigned axis, float p, float q, float r, float s) {
      wide.packed_min[axis] = std::min(std::min(p, q), std::min(r, s)) - radius;
      wide.packed_max[axis] = std::max(std::max(p, q), std::max(r, s)) + radius;
    };
    axis_bounds(0, a.x, b.x, c.x, e.x);
    axis_bounds(1, a.y, b.y, c.y, e.y);
    axis_bounds(2, a.z, b.z, c.z, e.z);
    const std::array<double, 3u> origin{o.x, o.y, o.z}, dir{d.x, d.y, d.z};
    const auto test = [&](const luisa::compute::AABB &box, Result &result) {
      double enter = o.w, exit = d.w;
      bool parallel_miss = false;
      for (unsigned i = 0; i < 3u; ++i) {
        const double lo = box.packed_min[i], hi = box.packed_max[i];
        if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) { return false; }
        const double point = origin[i] + dir[i] * t;
        result.excess = std::max({result.excess, lo - point, point - hi});
        if (dir[i] == 0.0) {
          parallel_miss |= origin[i] < lo || origin[i] > hi;
        } else {
          const double u = (lo - origin[i]) / dir[i], v = (hi - origin[i]) / dir[i];
          enter = std::max(enter, std::min(u, v));
          exit = std::min(exit, std::max(u, v));
        }
      }
      result.overlaps = !parallel_miss && enter <= exit;
      result.overlaps_prefix = result.overlaps && enter <= t;
      return true;
    };
    Result tight_hit, wide_hit, guarded_hit;
    if (!test(tight, tight_hit) || !test(wide, wide_hit) ||
        !test(bspline_bezier_bounds(a, b, c, e, true), guarded_hit)) {
      ++invalid;
      return;
    }
    if (guarded_hit.excess > guarded.tight_max ||
        (guarded.tight_max == 0.0 && tight_hit.excess > all.tight_max)) {
      std::copy_n(record, worst.size(), worst.begin());
    }
    guarded.add(guarded_hit, wide_hit, meta);
    all.add(tight_hit, wide_hit, meta);
    by_domain[meta.y].add(tight_hit, wide_hit, meta);
  }
};

} // namespace psycles::luisa_backend::detail
