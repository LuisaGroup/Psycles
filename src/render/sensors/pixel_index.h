#pragma once

namespace psycles::render::sensors {

// Top-down index for custom camera walks. Storage and dispatch indices
// stay window-local. The Cycles sampler applies its own raster convention.
template<typename Window, typename UInt>
[[nodiscard]] inline UInt full_raster_pixel(
    const Window &window, const UInt &x, const UInt &y) noexcept {
  return (window.window_y + y) * window.full_width + (window.window_x + x);
}

} // namespace psycles::render::sensors
