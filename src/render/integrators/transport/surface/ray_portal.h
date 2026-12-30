#pragma once

#include <psycles/render/integrators/transport/state.h>
#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::integrators::transport::surface {

// The exact mutable subset touched by continue_ray_portal. Fields
// absent here (dD, primitive identity, forward MIS and pass weights) are not
// rewritten by this operation. These are DSL values, never a device heap or
// an additional persistent coroutine-frame allocation.
struct RayPortalState {
  luisa::compute::Float3 P;
  luisa::compute::Float3 D;
  luisa::compute::Float tmin;
  luisa::compute::Float tmax;
  luisa::compute::Float dP;
  luisa::compute::Float3 throughput;
  luisa::compute::UInt isect_object;
  state::State path;
};

// Resolve the selected closure while the input pool is still live. The
// parent only needs the resulting ray and selection weight at commit.
struct RayPortalSample {
  luisa::compute::Float3 origin;
  luisa::compute::Float3 direction;
  luisa::compute::Float3 weight;
  luisa::compute::UInt object;
  luisa::compute::Bool valid;
};

[[nodiscard]] RayPortalSample sample_ray_portal(
    const shaders::KernelGlobals &kg, const shaders::ShaderData &sd,
    luisa::compute::Expr<std::uint32_t> closure_index,
    luisa::compute::Expr<luisa::float4x4> object_inverse_transform,
    luisa::compute::Expr<std::uint32_t> source_object) noexcept;

// Geometry provides the effective inverse at the hit, including motion.
[[nodiscard]] luisa::compute::UInt continue_ray_portal(
    const shaders::KernelGlobals &kg, const shaders::ShaderData &sd,
    luisa::compute::Expr<std::uint32_t> closure_index,
    luisa::compute::Expr<luisa::float4x4> object_inverse_transform,
    RayPortalState &portal, const state::Limits &limits) noexcept;

} // namespace psycles::render::integrators::transport::surface
