#pragma once

#include <limits>
#include <luisa/dsl/sugar.h>

namespace psycles::render::sensors::film {

// Both raster axes are measured on the projection plane. Changing the
// near clip must not change their projected size at a given camera depth.
// Return zero for degenerate projections so the caller can use its cone.
[[nodiscard]] inline luisa::compute::Float perspective_footprint_scale(
    luisa::compute::Float plane_z,
    luisa::compute::Float depth) noexcept {
    using namespace luisa::compute;
    const auto valid = (plane_z > 0.f) & (depth > 0.f);
    const Float scale = depth / select(1.f, plane_z, valid);
    return select(0.f, scale, valid & (scale <= std::numeric_limits<float>::max()));
}

// Cycles addresses film pixels from the lower-left, whereas Psycles stores
// output rows from the upper-left. A displayed output row must therefore use
// the vertically mirrored Cycles row for every pixel-keyed sample dimension.
// Keeping this conversion next to the corresponding sub-pixel conversion
// makes the raster-coordinate invariant explicit:
//
//   2 * (film_y + film_filter_y) / height - 1
//     == 1 - 2 * (output_y + output_filter_y) / height.
[[nodiscard]] inline luisa::compute::UInt
pixel_y(luisa::compute::UInt output_y,
               luisa::compute::UInt height) noexcept {
    return height - 1u - output_y;
}

[[nodiscard]] inline luisa::compute::Float
output_filter_y(luisa::compute::Float film_filter_y) noexcept {
    return 1.0f - film_filter_y;
}

} // namespace psycles::render::sensors::film
