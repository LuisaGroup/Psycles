#pragma once

#include "triangle_self_aliases.h"

#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace psycles::luisa_backend::detail {

// Keys use the disjoint Cycles triangle intervals. Only duplicate pages
// exist in the second level. Empty pages share an all-zero delta page.
struct TriangleSelfMap {
  static constexpr std::uint32_t page_shift = 8u;
  static constexpr std::uint32_t page_size = 1u << page_shift;
  luisa::compute::Buffer<luisa::uint> deltas;
  std::uint32_t page_count{};
  std::vector<std::uint32_t> geometry_offsets;

  [[nodiscard]] luisa::compute::UInt representative(
      luisa::compute::Expr<luisa::uint> id) const noexcept {
    using namespace luisa::compute;
    const auto page = deltas->read(min(id >> page_shift, page_count));
    return id - deltas->read(page + (id & (page_size - 1u)));
  }
};

// One indirection for populated blocks, with a shared identity mapping for
// sparse gaps and for primitives above the last block containing aliases.
[[nodiscard]] inline std::vector<luisa::uint> pack_triangle_self_map(
    std::span<const TriangleSelfAlias> aliases, std::uint32_t &page_count) {
  constexpr auto shift = TriangleSelfMap::page_shift;
  constexpr auto size = TriangleSelfMap::page_size;
  page_count = 0u;
  if (aliases.empty()) { return {}; }
  for (const auto &a : aliases) {
    page_count = std::max(page_count, (a.primitive >> shift) + 1u);
  }
  const auto empty = page_count + 1u;
  std::vector<luisa::uint> words(empty, empty);
  words.resize(empty + size);
  for (const auto &[primitive, canonical] : aliases) {
    const auto page = primitive >> shift;
    if (words[page] == empty) {
      if (words.size() > std::numeric_limits<luisa::uint>::max() - size) { return {}; }
      words[page] = static_cast<luisa::uint>(words.size());
      words.resize(words.size() + size);
    }
    words[words[page] + (primitive & (size - 1u))] = primitive - canonical;
  }
  return words;
}

// Same placement is essential: instances of a shared mesh keep distinct
// visibility. The representative is never used for shading, Ptex or picking.
[[nodiscard]] inline luisa::compute::Bool matches_triangle_endpoint(
    const TriangleSelfMap *map, luisa::compute::Expr<bool> same_instance,
    luisa::compute::Expr<luisa::uint> endpoint, luisa::compute::Expr<luisa::uint> candidate) noexcept {
  using namespace luisa::compute;
  Bool same = same_instance & (endpoint == candidate);
  if (map) {
    $if(same_instance & !same) {
      same = map->representative(endpoint) == map->representative(candidate);
    };
  }
  return same;
}

} // namespace psycles::luisa_backend::detail
