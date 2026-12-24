#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/integrators/transport/ray_differential.h> through the Psycles::luisa target."
#endif

#include <limits>
#include <luisa/dsl/sugar.h>

namespace psycles::render::integrators::transport::differentials {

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

struct SurfaceBounceUpdate {
    luisa::compute::Float position;
    luisa::compute::Float direction;
};

[[nodiscard]] inline luisa::compute::Float widen_direction(
    luisa::compute::Float previous_direction,
    luisa::compute::Float average_roughness_squared) noexcept {
    using namespace luisa::compute;
    return select(
        previous_direction,
        max(previous_direction,
            sqrt(max(average_roughness_squared, 0.0f))),
        average_roughness_squared > 0.0f);
}

// Cycles initializes a surface NEE shadow ray at the current compact
// positional radius, then widens its angular radius with exactly the same
// directional-mixture measure used by forward BSDF sampling.
[[nodiscard]] inline SurfaceBounceUpdate for_surface_shadow(
    luisa::compute::Float previous_direction,
    luisa::compute::Float surface_position,
    luisa::compute::Float average_roughness_squared) noexcept {
    return {
        .position = surface_position,
        .direction = widen_direction(
            previous_direction, average_roughness_squared)};
}

// Cycles stores ray differentials as two scalar cone radii. A regular surface
// bounce transfers the positional radius to the hit and widens the angular
// radius by the PDF-weighted BSDF roughness. Transparent continuation changes
// neither value because it is the same geometrical ray with an advanced tmin.
[[nodiscard]] inline SurfaceBounceUpdate after_surface_bounce(
    luisa::compute::Float previous_position,
    luisa::compute::Float previous_direction,
    luisa::compute::Float surface_position,
    luisa::compute::Float average_roughness_squared,
    luisa::compute::Bool transparent) noexcept {
    using namespace luisa::compute;
    const auto regular = for_surface_shadow(
        previous_direction,
        surface_position,
        average_roughness_squared);
    return {
        .position = select(
            regular.position, previous_position, transparent),
        .direction = select(
            regular.direction, previous_direction, transparent)};
}

} // namespace psycles::render::integrators::transport::differentials
