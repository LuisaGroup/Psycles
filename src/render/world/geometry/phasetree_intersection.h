#pragma once

#include "../types.h"

#include <psycles/core/device/types.h>
#include <luisa/dsl/syntax.h>

namespace psycles::render::detail {

struct PhaseTreeIntersection {
    luisa::compute::Bool valid{false};
    luisa::compute::Float distance{0.0f};
    luisa::compute::Bool started_inside{false};
};

struct PhaseTreeSurfaceSample {
    luisa::compute::Float3 object_position{luisa::make_float3(0.0f)};
    luisa::compute::Float3 object_normal{luisa::make_float3(0.0f, 1.0f, 0.0f)};
    luisa::compute::UInt outer_phase{255u};
    luisa::compute::UInt inner_phase{255u};
    luisa::compute::UInt material_phase{0u};
    luisa::compute::Float phase_proximity{1.0f};
    luisa::compute::Float sculpt_depth{0.0f};
    luisa::compute::Float glaze_thickness{0.0f};
    luisa::compute::Float groove_depth{0.0f};
};

// Exact 1-Lipschitz 8-phase intersection in object-local coordinates.
// Supports both exterior air starts and interior phase starts (exiting to air
// or crossing into an adjacent solid phase) with bracketed bisection refinement.
[[nodiscard]] PhaseTreeIntersection intersect_phasetree(
    const luisa::compute::Buffer<PhaseTreeHeaderGpu> &headers,
    const luisa::compute::Buffer<PhaseTreeOpGpu> &ops,
    luisa::compute::Expr<luisa::uint> header_index,
    const luisa::compute::Var<luisa::compute::Ray> &object_ray) noexcept;

// Reconstruct exact single-phase surface normal, outer/inner phase IDs, and
// phase-boundary proximity at the committed hit point P_local = O + D * t.
[[nodiscard]] PhaseTreeSurfaceSample evaluate_phasetree_surface(
    const luisa::compute::Buffer<PhaseTreeHeaderGpu> &headers,
    const luisa::compute::Buffer<PhaseTreeOpGpu> &ops,
    luisa::compute::Expr<luisa::uint> header_index,
    const luisa::compute::Var<luisa::compute::Ray> &object_ray,
    luisa::compute::Expr<float> committed_distance) noexcept;

} // namespace psycles::render::detail
