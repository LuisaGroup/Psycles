/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <luisa/core/basic_types.h>
#include <luisa/runtime/rtx/aabb.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

namespace psycles::luisa_backend::detail {

// Preorder, two uint4 rows per node. The lower row stores the escape node
// in w, the upper row the original page ID (UINT32_MAX for an internal node).
// Descend at i + 1 on an internal hit, otherwise jump to escape. The root's
// escape equals the node count. Empty output lets the caller keep its existing
// proxy path for invalid inputs or an unaddressable tree.
[[nodiscard]] inline std::vector<luisa::uint4> build_partition_proxy_bvh(
    std::span<const luisa::compute::AABB> pages) {
  using Box = luisa::compute::AABB;
  using Index = std::uint32_t;
  constexpr Index internal = std::numeric_limits<Index>::max();
  const auto n = pages.size();
  if (!n || n > internal / 4u + 1u) { return {}; }
  for (const auto &box : pages) {
    for (auto a = 0u; a < 3u; ++a) {
      const auto lo = box.packed_min[a], hi = box.packed_max[a];
      if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) { return {}; }
    }
  }

  // Keep the exact input coordinates at leaves. Parent bounds only select
  // extrema, so no quantization or center/extent round trip can shrink them.
  const auto extend = [](Box &dst, const Box &src) {
    for (auto a = 0u; a < 3u; ++a) {
      dst.packed_min[a] = std::min(dst.packed_min[a], src.packed_min[a]);
      dst.packed_max[a] = std::max(dst.packed_max[a], src.packed_max[a]);
    }
  };
  const auto area = [](const Box &b) {
    const auto extent = [&](auto a) { return double(b.packed_max[a]) - b.packed_min[a]; };
    const auto x = extent(0), y = extent(1), z = extent(2);
    return x * y + y * z + z * x;
  };
  const auto pack = [](const std::array<float, 3> &v, Index w) {
    return luisa::uint4{std::bit_cast<Index>(v[0]), std::bit_cast<Index>(v[1]),
                        std::bit_cast<Index>(v[2]), w};
  };

  // Sort once, then retain the three centroid orders through stable splits.
  // Each SAH sweep considers every split position, including equal centroids.
  std::array<std::vector<Index>, 3> order;
  for (auto a = 0u; a < 3u; ++a) {
    auto &ids = order[a];
    ids.resize(n);
    std::iota(ids.begin(), ids.end(), 0u);
    const auto center = [&](Index id) {
      return double(pages[id].packed_min[a]) + pages[id].packed_max[a];
    };
    std::sort(ids.begin(), ids.end(), [&](Index i, Index j) {
      const auto x = center(i), y = center(j);
      return x == y ? i < j : x < y;
    });
  }

  std::vector<luisa::uint4> rows;
  rows.reserve(2u * (2u * n - 1u));
  std::vector<double> suffix(n);
  std::vector<Index> scratch(n);
  std::vector<std::uint8_t> left(n);
  const auto emit = [&](auto &&self, std::size_t begin, std::size_t end,
                        unsigned levels) -> void {
    const auto row = rows.size();
    const auto count = end - begin;
    if (count == 1u) {
      const auto page = order[0][begin];
      rows.push_back(pack(pages[page].packed_min, static_cast<Index>(row / 2u + 1u)));
      rows.push_back(pack(pages[page].packed_max, page));
      return;
    }

    // Reserve enough levels for either child to finish with balanced splits.
    // This also bounds recursion when an outlier repeatedly wins the SAH.
    const auto capacity = std::uint64_t{1} << (levels - 1u);
    auto best_cost = std::numeric_limits<double>::infinity();
    auto best_axis = 0u;
    auto mid = begin;
    Box bounds{};
    for (auto a = 0u; a < 3u; ++a) {
      const auto &ids = order[a];
      Box right = pages[ids[end - 1u]];
      for (auto i = end - 1u; i > begin; --i) {
        suffix[i] = area(right) * double(end - i);
        extend(right, pages[ids[i - 1u]]);
      }
      bounds = right;
      Box prefix = pages[ids[begin]];
      for (auto i = begin + 1u; i < end; ++i) {
        const auto l = i - begin, r = end - i;
        if (std::max(l, r) <= capacity) {
          const auto cost = area(prefix) * double(l) + suffix[i];
          if (cost < best_cost ||
              (cost == best_cost && std::max(l, r) < std::max(mid - begin, end - mid))) {
            best_cost = cost;
            best_axis = a;
            mid = i;
          }
        }
        extend(prefix, pages[ids[i]]);
      }
    }

    for (auto i = begin; i < end; ++i) { left[order[best_axis][i]] = i < mid; }
    for (auto a = 0u; a < 3u; ++a) {
      if (a == best_axis) { continue; }
      auto &ids = order[a];
      auto l = begin, r = mid;
      for (auto i = begin; i < end; ++i) {
        const auto id = ids[i];
        scratch[left[id] ? l++ : r++] = id;
      }
      std::copy_n(scratch.data() + begin, count, ids.data() + begin);
    }
    rows.push_back(pack(bounds.packed_min, 0u));
    rows.push_back(pack(bounds.packed_max, internal));
    self(self, begin, mid, levels - 1u);
    self(self, mid, end, levels - 1u);
    rows[row].w = static_cast<Index>(rows.size() / 2u);
  };
  emit(emit, 0u, n, 2u * static_cast<unsigned>(std::bit_width(n - 1u)));
  return rows;
}

}// namespace psycles::luisa_backend::detail
