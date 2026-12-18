#pragma once

#include <psycles/core/math.h>
#include <luisa/runtime/rtx/aabb.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace psycles::luisa_backend::detail {

// Ribbons and thick curves evaluate all four components, including the
// radius. Convert one span to Bernstein form, with no change to shader keys.
// At any u the unit transverse offset has components in [-1,1], so each
// coordinate lies in the convex hull of (bezier_position +/- bezier_radius).
// This also contains the triangles joining every pair of subdivision rings.
template<typename Convert>
[[nodiscard]] inline luisa::compute::AABB curve_bezier_bounds(
    const Vec4f &a, const Vec4f &b, const Vec4f &c, const Vec4f &d,
    const Convert &bezier, bool guarded) noexcept {
  const auto radius = bezier(a.w, b.w, c.w, d.w);
  const auto max_radius = std::max({std::abs(a.w), std::abs(b.w),
                                    std::abs(c.w), std::abs(d.w)});
  const double coordinate_scale = guarded ? std::max({
      std::abs(a.x), std::abs(a.y), std::abs(a.z), std::abs(b.x), std::abs(b.y), std::abs(b.z),
      std::abs(c.x), std::abs(c.y), std::abs(c.z), std::abs(d.x), std::abs(d.y), std::abs(d.z)}) : 0.;
  luisa::compute::AABB result{};
  const auto bound = [&](unsigned axis, double p, double q, double r, double s) {
    const auto xyz = bezier(p, q, r, s);
    double lo = xyz[0] - std::abs(radius[0]), hi = xyz[0] + std::abs(radius[0]);
    for (unsigned i = 1; i < 4; ++i) {
      lo = std::min(lo, xyz[i] - std::abs(radius[i]));
      hi = std::max(hi, xyz[i] + std::abs(radius[i]));
    }
    // Pad relative to the input controls, including cancellation near
    // zero. Allow for float Horner evaluation, width normalization and
    // rounding back to float. Keep even a zero-width axis nondegenerate.
    constexpr double eps = std::numeric_limits<float>::epsilon();
    const double scale = std::max({std::abs(p), std::abs(q), std::abs(r), std::abs(s)}) + max_radius;
    double pad = 32.0 * eps * scale + std::numeric_limits<float>::min();
    if (guarded) {
      // Keep extra slack on top of the exact Bernstein envelope. The shader
      // rotates the span into ray space, so errors can cross axes. Reserve
      // a fraction of the control extent as well for grazing quad solves.
      // This is an additional numerical margin, not a bound on the condition
      // number of a nearly singular ray/triangle system.
      const auto extent = std::max({p, q, r, s}) - std::min({p, q, r, s});
      pad += 128.0 * eps * coordinate_scale + extent / 32.0 + max_radius / 8.0;
    }
    result.packed_min[axis] = static_cast<float>(lo - pad);
    result.packed_max[axis] = static_cast<float>(hi + pad);
  };
  bound(0, a.x, b.x, c.x, d.x);
  bound(1, a.y, b.y, c.y, d.y);
  bound(2, a.z, b.z, c.z, d.z);
  return result;
}

[[nodiscard]] inline luisa::compute::AABB bspline_bezier_bounds(
    const Vec4f &a, const Vec4f &b, const Vec4f &c, const Vec4f &d,
    bool guarded = false) noexcept {
  const auto bezier = [](double p, double q, double r, double s) {
    return std::array{(p + 4.0 * q + r) / 6.0, (2.0 * q + r) / 3.0,
                      (q + 2.0 * r) / 3.0, (q + 4.0 * r + s) / 6.0};
  };
  return curve_bezier_bounds(a, b, c, d, bezier, guarded);
}

} // namespace psycles::luisa_backend::detail
