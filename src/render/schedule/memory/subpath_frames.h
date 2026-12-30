#pragma once

#include "vram_residency_planner.h"

#include <algorithm>
#include <cstdint>

namespace psycles::render::detail::scheduler {

// A separate Coro program has its own persistent frame arena and indices.
// Limit its physical width after recording, without changing logical work.
struct SubpathFrames {
  std::uint32_t capacity{};
  std::uint64_t budget{};

  [[nodiscard]] static constexpr SubpathFrames plan(
      std::uint32_t limit, std::uint32_t lanes, bool volume) noexcept {
    const auto count = std::min(limit, lanes);
    if (!count) { return {}; }
    // Keep the auxiliary arena's funding independent of the camera
    // program. Preserve the surface quota and the optional volume share
    // even if the camera records multiple tasks or changes its layout.
    constexpr std::uint64_t surface_budget = 640u;
    constexpr std::uint64_t volume_budget = 128u;
    const auto per_lane = surface_budget + (volume ? volume_budget : 0u);
    return {count, std::max<std::uint64_t>(4096u, count * per_lane)};
  }

  [[nodiscard]] static constexpr std::uint64_t live_bytes(
      std::uint32_t count, std::uint32_t frame_bytes) noexcept {
    return count * estimate_coro_frame_bytes({.known_coro_frame_bytes = frame_bytes});
  }

  [[nodiscard]] constexpr std::uint32_t admit(std::uint32_t frame_bytes) const noexcept {
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(capacity, budget / live_bytes(1u, frame_bytes)));
  }
};

} // namespace psycles::render::detail::scheduler
