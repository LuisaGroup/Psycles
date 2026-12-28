#pragma once

#include <algorithm>
#include <cstdint>

namespace psycles::render::detail::bidir {

// Shared by kernel specialization, the storage plan and dispatch.
// Always allocate at least 2 vertices so max_bounces == 0 can record camera
// endpoint v0 plus the directly visible hit v1 (emission/background/transparency).
[[nodiscard]] constexpr std::uint32_t subpath_depth(std::uint32_t max_bounces) noexcept {
  return std::clamp(max_bounces, 1u, 10u);
}

} // namespace psycles::render::detail::bidir
