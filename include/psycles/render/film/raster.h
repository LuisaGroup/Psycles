#pragma once

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::camera_sampling {

// Cycles addresses film pixels from the lower-left, whereas Psycles stores
// output rows from the upper-left. A displayed output row must therefore use
// the vertically mirrored Cycles row for every pixel-keyed sample dimension.
// Keeping this conversion next to the corresponding sub-pixel conversion
// makes the raster-coordinate invariant explicit:
//
//   2 * (cycles_y + cycles_filter_y) / height - 1
//     == 1 - 2 * (output_y + output_filter_y) / height.
[[nodiscard]] inline luisa::compute::UInt
cycles_pixel_y(luisa::compute::UInt output_y,
               luisa::compute::UInt height) noexcept {
    return height - 1u - output_y;
}

[[nodiscard]] inline luisa::compute::Float
output_filter_y(luisa::compute::Float cycles_filter_y) noexcept {
    return 1.0f - cycles_filter_y;
}

} // namespace psycles::luisa_backend::camera_sampling
