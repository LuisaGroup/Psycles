#pragma once

#include <psycles/core/fast_div_device.h>
#include <luisa/dsl/operators.h>
#include <luisa/dsl/struct.h>

#include "pixel_index.h"

#include <cstdint>

namespace psycles::render::sensors {

// Reduction kernels only need the raster fields of RenderKernelParameters.
// Pass them by value. A pixel address is never stored in each reservoir.
struct RasterLayout {
  std::uint32_t window_x;
  std::uint32_t window_y;
  std::uint32_t full_width;
  std::uint32_t window_width;
  std::uint32_t window_width_div_mul;
  std::uint32_t window_width_div_shift;

  template<typename Parameters>
  [[nodiscard]] static RasterLayout from(const Parameters &p) noexcept {
    return {p.window_x, p.window_y, p.full_width, p.window_width,
            p.window_width_div_mul, p.window_width_div_shift};
  }
};

template<typename Parameters>
[[nodiscard]] inline luisa::compute::UInt full_raster_pixel(
    const Parameters &p, luisa::compute::UInt local) noexcept {
  const auto row = core::device::fast_div_u32(
      local, p.window_width_div_mul, p.window_width_div_shift);
  const luisa::compute::UInt column = local - row * p.window_width;
  return full_raster_pixel(p, column, row);
}

} // namespace psycles::render::sensors

LUISA_STRUCT(psycles::render::sensors::RasterLayout, window_x, window_y, full_width,
             window_width, window_width_div_mul, window_width_div_shift) {};
