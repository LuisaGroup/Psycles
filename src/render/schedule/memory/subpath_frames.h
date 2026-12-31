#pragma once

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

  // The quote includes frame storage, queue indices, extension work and
  // transient allocations. Never infer it from the parent frame stride.
  template<typename Quote>
  [[nodiscard]] constexpr std::uint32_t admit(
      std::uint32_t requested, Quote quote) const noexcept {
    if (!capacity) { return requested; }
    auto hi = std::min(requested, capacity);
    if (!hi || quote(hi) <= budget) { return hi; }
    std::uint32_t lo = 0u;
    while (hi - lo > 1u) {
      const auto mid = lo + (hi - lo) / 2u;
      if (quote(mid) <= budget) { lo = mid; }
      else { hi = mid; }
    }
    return lo;
  }
};

} // namespace psycles::render::detail::scheduler
