#pragma once

#include <cstdint>

namespace psycles::render::sensors {

// Address slots for all sampler plugins. The 3D draw packs shutter time
// followed by both pupil coordinates. Rejection never advances the stream.
inline constexpr std::uint32_t filter_dimension = 0u;
inline constexpr std::uint32_t lens_time_dimension = 1u;

} // namespace psycles::render::sensors
