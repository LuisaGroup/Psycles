#pragma once

#include <cstdint>

namespace psycles::transport {

// Per-path dimension contract shared by every sequence generator. Keep the
// aliases between mutually exclusive volume, surface and subsurface events.
inline constexpr std::uint32_t terminate_dimension = 0u;
inline constexpr std::uint32_t light_dimension = 1u;
inline constexpr std::uint32_t light_terminate_dimension = 2u;
inline constexpr std::uint32_t surface_bsdf_dimension = 3u;
inline constexpr std::uint32_t surface_ao_dimension = 4u;
inline constexpr std::uint32_t surface_bevel_dimension = 5u;
inline constexpr std::uint32_t surface_bsdf_guiding_dimension = 6u;
inline constexpr std::uint32_t volume_phase_dimension = 3u;
inline constexpr std::uint32_t volume_reservoir_dimension = 4u;
inline constexpr std::uint32_t volume_scatter_distance_dimension = 5u;
inline constexpr std::uint32_t volume_expansion_order_dimension = 6u;
inline constexpr std::uint32_t volume_shade_offset_dimension = 7u;
inline constexpr std::uint32_t
    volume_phase_guiding_distance_dimension = 8u;
inline constexpr std::uint32_t
    volume_phase_guiding_equiangular_dimension = 9u;
inline constexpr std::uint32_t subsurface_bsdf_dimension = 0u;
inline constexpr std::uint32_t subsurface_color_channel_dimension = 1u;
inline constexpr std::uint32_t subsurface_scatter_distance_dimension = 2u;
inline constexpr std::uint32_t subsurface_guide_strategy_dimension = 3u;
inline constexpr std::uint32_t subsurface_guide_direction_dimension = 4u;
inline constexpr std::uint32_t bounce_dimension_count = 16u;
inline constexpr std::uint32_t first_bounce_offset =
    bounce_dimension_count;

template<typename Index>
[[nodiscard]] inline auto path_dimension(const Index &bounce, std::uint32_t dimension) noexcept {
    return first_bounce_offset + bounce * bounce_dimension_count + dimension;
}

// The volume expansion order is correlated across pixels on purpose. Only
// the sample number and the current RNG offset address this dimension.
template<typename Sample, typename Offset, typename Draw>
[[nodiscard]] inline auto volume_expansion_order(
    const Sample &sample, const Offset &rng_offset, Draw &&draw) noexcept {
    return draw(sample, 0u, rng_offset + volume_expansion_order_dimension);
}

} // namespace psycles::transport
