#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/volumes/volume_shadow_interval.h> through the Psycles::luisa target."
#endif

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend {

// A straight segment can cross each triangle at most once. At a shared
// plane, rounding can make three or more overlapping triangles recur at
// successive representable t values. Keep the last four identities, newest
// first, without rejecting other placements or moving the interval by epsilon.
struct VolumeShadowHitHistory {
    luisa::compute::UInt4 instances = luisa::compute::make_uint4(~0u);
    luisa::compute::UInt4 primitives = luisa::compute::make_uint4(~0u);

    [[nodiscard]] luisa::compute::Bool contains(
        luisa::compute::Expr<luisa::uint> instance,
        luisa::compute::Expr<luisa::uint> primitive) const noexcept;
    void observe(luisa::compute::Expr<luisa::uint> instance,
                 luisa::compute::Expr<luisa::uint> primitive) noexcept;
};

// Stateful host-stage representation of Cycles' transparent-shadow interval
// contract. A committed surface t has two deliberately distinct consumers:
// volume transport starts at the raw t, while the next surface query starts
// one representable float later. shader_setup_from_volume() also resets
// Light Path.Ray Length for every interval.
class VolumeShadowIntervalCursor {

  private:
    luisa::compute::Float _minimum;

  public:
    explicit VolumeShadowIntervalCursor(
        luisa::compute::Float minimum) noexcept;

    [[nodiscard]] luisa::compute::Float
    minimum() const noexcept;
    [[nodiscard]] luisa::compute::Float
    shader_ray_length() const noexcept;

    // Commits the raw medium boundary and returns the independently offset
    // tmin to use for the next ordered surface query.
    [[nodiscard]] luisa::compute::Float
    advance(
        luisa::compute::Float committed_t) noexcept;
};

}// namespace psycles::luisa_backend
