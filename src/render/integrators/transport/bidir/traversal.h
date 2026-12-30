#pragma once

#include "common.h"
#include "../../../schedule/coro/residency.h"

namespace psycles::render::detail::bidir {

// Luisa float3 has 16-byte alignment. Keep all vectors together so
// the CPU layout, device record and resumed subpaths have one stride.
struct SubpathRay {
  luisa::float3 origin{};
  luisa::float3 dir{0.0f, 0.0f, 1.0f};
  float t_max{kInfDist};
  luisa::uint skip_inst{kInvalidId};
  luisa::uint skip_prim{kInvalidId};
  luisa::uint2 history{};
};
static_assert(sizeof(SubpathRay) == 64u);

struct SubpathHit {
  luisa::float2 bary{};
  float t{kInfDist};
  luisa::uint inst{kInvalidId};
  luisa::uint prim{kInvalidId};
  luisa::uint hit{0u};
};

} // namespace psycles::render::detail::bidir

LUISA_STRUCT(psycles::render::detail::bidir::SubpathRay,
             origin, dir, t_max, skip_inst, skip_prim, history){};

LUISA_STRUCT(psycles::render::detail::bidir::SubpathHit,
             bary, t, inst, prim, hit){};

namespace psycles::render::detail::bidir {

template<typename State>
[[nodiscard]] inline Var<SubpathRay> walk_ray(
    const State &state, Float t_max = Float{kInfDist}) noexcept {
  Var<SubpathRay> ray{};
  ray.origin = state.ray_o;
  ray.dir = state.ray_d;
  ray.t_max = t_max;
  ray.skip_inst = state.skip_inst;
  ray.skip_prim = state.skip_prim;
  ray.history = state.history;
  return ray;
}

[[nodiscard]] Var<SubpathHit> intersect_closest_task(
    const std::shared_ptr<SceneData> &scene,
    const Var<SubpathRay> &ray,
    scheduler::ReplayStages residency = {}) noexcept;

// Test one shadow segment after the estimator has chosen its origin, direction
// and extent. Only exact hardware (instance, primitive) pairs are excluded.
// Missing endpoints cannot shadow unrelated instances with the same local ID.
[[nodiscard]] UInt2 bidir_endpoint_object_prim(
    const std::shared_ptr<SceneData> &scene,
    luisa::compute::Expr<luisa::uint> inst_id,
    luisa::compute::Expr<luisa::uint> prim_id) noexcept;

[[nodiscard]] Bool segment_visible(
    const std::shared_ptr<SceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt skip_inst0,
    UInt skip_prim0,
    UInt skip_inst1,
    UInt skip_prim1,
    UInt visibility = 0xffu,
    scheduler::ReplayStages residency = {}) noexcept;

[[nodiscard]] Var<CommittedHit> bidir_trace_closest(
    const std::shared_ptr<SceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt skip_inst,
    UInt skip_prim,
    UInt visibility = 0xffu,
    scheduler::ReplayStages residency = {}) noexcept;

[[nodiscard]] Var<CommittedHit> bidir_trace_object(
    const std::shared_ptr<SceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt target_inst,
    UInt skip_inst,
    UInt skip_prim) noexcept;

[[nodiscard]] Bool bidir_test_visibility(
    const std::shared_ptr<SceneData> &scene,
    Float3 p0, Float3 ng0, UInt inst0, UInt prim0,
    Float3 p1, Float3 ng1, UInt inst1, UInt prim1,
    Bool is_infinite_p1,
    UInt visibility = 0xffu,
    scheduler::ReplayStages residency = {}) noexcept;

} // namespace psycles::render::detail::bidir
