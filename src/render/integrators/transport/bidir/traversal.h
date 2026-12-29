#pragma once

#include "common.h"
#include "../../../schedule/coro/residency.h"

namespace psycles::render::detail::bidir {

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
