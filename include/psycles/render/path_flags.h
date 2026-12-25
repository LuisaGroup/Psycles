#pragma once

#include <cstdint>

namespace psycles::render::path_flag {

// Shared bits carried by camera, shadow and light paths across suspensions.
// Visibility is a separate mask. Preserve the Cycles PathRayFlag bit positions.
inline constexpr std::uint32_t none = 0u;
inline constexpr std::uint32_t reflect = 1u << 0u;
inline constexpr std::uint32_t singular = 1u << 1u;
inline constexpr std::uint32_t transparent = 1u << 2u;
inline constexpr std::uint32_t importance_bake = 1u << 3u;
inline constexpr std::uint32_t diffuse_ancestor = 1u << 4u;
inline constexpr std::uint32_t emission = 1u << 5u;
inline constexpr std::uint32_t mis_had_transmission = 1u << 6u;
inline constexpr std::uint32_t mis_skip = 1u << 7u;
inline constexpr std::uint32_t single_pass_done = 1u << 8u;
inline constexpr std::uint32_t transparent_background = 1u << 9u;
inline constexpr std::uint32_t terminate_on_next_surface = 1u << 10u;
inline constexpr std::uint32_t terminate_in_next_volume = 1u << 11u;
inline constexpr std::uint32_t terminate_after_transparent = 1u << 12u;
inline constexpr std::uint32_t terminate_after_volume = 1u << 13u;
inline constexpr std::uint32_t terminate =
    terminate_on_next_surface |
    terminate_in_next_volume |
    terminate_after_transparent |
    terminate_after_volume;
inline constexpr std::uint32_t subsurface_random_walk = 1u << 14u;
inline constexpr std::uint32_t subsurface_disk = 1u << 15u;
inline constexpr std::uint32_t subsurface_backfacing = 1u << 16u;
inline constexpr std::uint32_t subsurface =
    subsurface_random_walk |
    subsurface_disk |
    subsurface_backfacing;
inline constexpr std::uint32_t surface_pass = 1u << 18u;
inline constexpr std::uint32_t volume_pass = 1u << 19u;
inline constexpr std::uint32_t
    volume_primary_transmit = 1u << 24u;
// A spectral path has collapsed to its hero wavelength. XYZ and sampled
// spectra share this bit and each plugin supplies its own weight correction.
inline constexpr std::uint32_t spectral_collapsed = 1u << 25u;
inline constexpr std::uint32_t
    caustic_receiver_parent = 1u << 26u;
inline constexpr std::uint32_t
    caustic_caster_chain = 1u << 27u;
// Once the path loses the film-to-ray mapping, subsequent specular or
// transparent continuations cannot restore it. This bit survives suspension.
inline constexpr std::uint32_t uncorrelated_footprint = 1u << 28u;
// Marks the single eye vertex for which a photon estimate was requested
// this iteration. The shadow task retains it only for a marked emitter.
inline constexpr std::uint32_t photon_visible_point = 1u << 29u;
inline constexpr std::uint32_t any_pass =
    surface_pass | volume_pass;

} // namespace psycles::render::path_flag
