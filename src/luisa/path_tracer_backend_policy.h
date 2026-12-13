#pragma once

#include <cstdint>
#include <limits>

namespace psycles::luisa_backend::detail {

// Watchdog-managed GPU backends must make forward progress between megakernel
// submissions. Wavefront schedulers self-throttle via wavefront_frame_capacity
// and never use this watchdog slicing bound.
inline constexpr auto watchdog_max_pixel_samples_per_dispatch =
    std::uint32_t{131072u};

[[nodiscard]] constexpr std::uint32_t
backend_watchdog_max_pixel_samples(bool gpu_dispatch) noexcept {
  return gpu_dispatch
             ? watchdog_max_pixel_samples_per_dispatch
             : std::numeric_limits<std::uint32_t>::max();
}

} // namespace psycles::luisa_backend::detail
