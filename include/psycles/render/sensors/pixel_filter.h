#pragma once

#include <array>
#include <cstddef>

#include <psycles/scene/render.h>

namespace psycles::render::sensors {

// Cycles stores reconstruction-filter inverse CDFs in an interpolated lookup
// table. The even size and symmetric construction have observable endpoint
// behavior, so this is part of the camera sampling contract rather than an
// interchangeable numerical approximation.
inline constexpr std::size_t pixel_filter_table_size = 1024u;
using PixelFilterTable = std::array<float, pixel_filter_table_size>;

// The edge-subtracted Gaussian uses the same camera buffer extent with
// a different layout. Count and radius are followed by all original CDF
// knots and then a coarse inverse index. Lens calibration starts after
// the table in either mode.
inline constexpr std::size_t filter_cdf_begin = 2u;
inline constexpr std::size_t filter_coarse_count = 256u;
inline constexpr std::size_t filter_coarse_begin = pixel_filter_table_size - filter_coarse_count;
inline constexpr std::size_t filter_max_segments = filter_coarse_begin - filter_cdf_begin - 1u;

[[nodiscard]] float sample_piecewise_filter(const PixelFilterTable &table, float u);

[[nodiscard]] PixelFilterTable
make_pixel_filter_table(scene::PixelFilter filter, float width);
[[nodiscard]] PixelFilterTable
make_pixel_filter_table(scene::PixelFilter filter, float width,
                        float sigma);

} // namespace psycles::render::sensors
