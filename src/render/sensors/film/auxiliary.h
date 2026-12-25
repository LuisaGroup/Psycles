#pragma once

#include <psycles/scene/render.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace psycles::render::detail {

// Geometric normals and object IDs share two float4 records, with depth
// in the unused W lane. In an atomic session that only needs Z, assign a
// separate lane to each pixel and omit both vector reductions.
struct DiagnosticPassStorage {
  bool vectors{};
  bool depth{};
  bool position{};

  [[nodiscard]] bool operator==(const DiagnosticPassStorage &) const noexcept = default;

  [[nodiscard]] constexpr std::uint32_t stride() const noexcept {
    return vectors ? (position ? 3u : 2u) : 0u;
  }

  [[nodiscard]] constexpr std::size_t slots(std::size_t pixels) const noexcept {
    // Preserve the legacy two-vector layout for Z, N and object IDs.
    // The position vector additionally carries first-surface coverage.
    if (stride() != 0u) return stride() * pixels;
    return depth ? pixels / 4u + (pixels % 4u != 0u) : 1u;
  }
};

[[nodiscard]] inline DiagnosticPassStorage diagnostic_pass_storage(
    bool optional_staged, std::span<const scene::PassRequest> passes) noexcept {
  DiagnosticPassStorage storage;
  for (const auto &p : passes) {
    using scene::PassKind;
    storage.depth |= p.kind == PassKind::depth;
    storage.position |= p.kind == PassKind::position;
    storage.vectors |= p.kind == PassKind::geometric_normal || p.kind == PassKind::object_id;
  }
  storage.vectors |= storage.position || (storage.depth && !optional_staged);
  return storage;
}

} // namespace psycles::render::detail
