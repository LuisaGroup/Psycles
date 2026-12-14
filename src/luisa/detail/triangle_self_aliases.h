#pragma once

#include <luisa/core/basic_types.h>
#include <luisa/runtime/rtx/triangle.h>

#include <bit>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace psycles::luisa_backend::detail {

struct TriangleSelfAlias {
  std::uint32_t primitive;
  std::uint32_t canonical;

  bool operator==(const TriangleSelfAlias &) const = default;
};

// Local primitive IDs for self-exclusion only. Leave the original geometry,
// primitive numbering and shading attributes intact.
[[nodiscard]] inline std::vector<TriangleSelfAlias> build_triangle_self_aliases(
    std::span<const luisa::float3> positions,
    std::span<const luisa::compute::Triangle> triangles,
    std::span<const luisa::uint> slots) {
  const auto count = triangles.size();
  constexpr auto max_id = std::numeric_limits<std::uint32_t>::max();
  if (count < 2u || count > max_id || positions.empty() ||
      (!slots.empty() && slots.size() != count)) {
    return {};
  }

  // Compare the three actual coordinates, including subnormals, independently
  // of the host's floating-point mode and float3's alignment padding.
  struct Vertex {
    std::uint32_t x, y, z;
    bool operator==(const Vertex &) const = default;
    bool finite() const noexcept {
      return (x & 0x7fffffffu) < 0x7f800000u &&
             (y & 0x7fffffffu) < 0x7f800000u &&
             (z & 0x7fffffffu) < 0x7f800000u;
    }
  };
  const auto bits = [](float value) {
    const auto word = std::bit_cast<std::uint32_t>(value);
    return word == 0x80000000u ? 0u : word;
  };
  const auto vertex = [&](std::uint32_t index) {
    const auto &v = positions[index];
    return Vertex{bits(v.x), bits(v.y), bits(v.z)};
  };
  const auto material = [&](std::uint32_t index) { return slots.empty() ? 0u : slots[index]; };
  const auto mix = [](std::uint64_t h) {
    h = (h ^ (h >> 30u)) * 0xbf58476d1ce4e5b9ull;
    h = (h ^ (h >> 27u)) * 0x94d049bb133111ebull;
    return h ^ (h >> 31u);
  };
  const auto hash_vertex = [&](Vertex v) {
    return mix(((std::uint64_t{v.x} << 32u) | v.y) ^ (v.z * 0x9e3779b97f4a7c15ull));
  };

  // Linear probing at <= 2/3 load takes six scratch bytes per triangle.
  // Store primitive + 1 in the low bits (zero means empty). Spare high bits
  // cache a hash tag to avoid fetching unrelated triangles while probing.
  const auto id_mask = max_id >> std::countl_zero(static_cast<std::uint32_t>(count));
  std::vector<std::uint32_t> table(count + (count + 1u) / 2u, 0u);
  std::vector<TriangleSelfAlias> aliases;
  for (std::uint32_t i = 0u; i < count; ++i) {
    const auto &t = triangles[i];
    if (t.i0 >= positions.size() || t.i1 >= positions.size() || t.i2 >= positions.size()) {
      continue;
    }
    const auto a = vertex(t.i0), b = vertex(t.i1), c = vertex(t.i2);
    if (!a.finite() || !b.finite() || !c.finite()) { continue; }
    const auto slot = material(i);
    // The symmetric hash also admits reversed winding as a candidate. Only
    // exact cyclic equality below can create an alias.
    const auto hash = mix(hash_vertex(a) + hash_vertex(b) + hash_vertex(c) + slot);
    const auto tag = static_cast<std::uint32_t>(hash >> 32u) & ~id_mask;
    auto bucket = static_cast<std::size_t>(hash % table.size());
    for (;;) {
      const auto stored = table[bucket];
      if (stored == 0u) {
        table[bucket] = tag | (i + 1u);
        break;
      }
      const auto j = (stored & id_mask) - 1u;
      if ((stored & ~id_mask) == tag && material(j) == slot) {
        const auto &other = triangles[j];
        const auto x = vertex(other.i0), y = vertex(other.i1), z = vertex(other.i2);
        if ((a == x && b == y && c == z) || (a == y && b == z && c == x) ||
            (a == z && b == x && c == y)) {
          // Ascending insertion keeps the lowest primitive as representative.
          aliases.push_back({i, j});
          break;
        }
      }
      if (++bucket == table.size()) { bucket = 0u; }
    }
  }
  return aliases;
}

} // namespace psycles::luisa_backend::detail
