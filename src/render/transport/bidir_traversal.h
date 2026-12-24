#pragma once

#include "bidir_common.h"

namespace psycles::luisa_backend::detail::bidir {

// Test one shadow segment after the estimator has chosen its origin, direction
// and extent. Suppress the source primitive and the optional target. A target
// with no instance ID excludes the matching primitive on any instance.
[[nodiscard]] Bool segment_visible(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt skip_inst0,
    UInt skip_prim0,
    UInt skip_inst1,
    UInt skip_prim1) noexcept;

[[nodiscard]] Var<CommittedHit> bidir_trace_closest(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt skip_inst,
    UInt skip_prim) noexcept;

[[nodiscard]] Var<CommittedHit> bidir_trace_object(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt target_inst,
    UInt skip_inst,
    UInt skip_prim) noexcept;

[[nodiscard]] Bool bidir_test_visibility(
    const std::shared_ptr<LuisaSceneData> &scene,
    Float3 p0, Float3 ng0, UInt inst0, UInt prim0,
    Float3 p1, Float3 ng1, UInt inst1, UInt prim1,
    Bool is_infinite_p1) noexcept;

} // namespace psycles::luisa_backend::detail::bidir
