// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../schedule/contexts.h"
#include "../../integrators/transport/manifold/task.h"
#include "../../integrators/transport/direct/task.h"

#include <psycles/render/path_flags.h>

namespace psycles::render::detail {

// A task deposits into its owning sample before the join. Use the event
// state captured at launch, even if the parent has advanced its material.
// PathSampleContext selects atomic or local film storage at recording time.
inline void accumulate_direct_light_to_film(
    PathSampleContext &sample,
    const luisa::compute::Var<DirectLightTaskCall> &task,
    luisa::compute::Expr<luisa::float3> contribution) noexcept {
  sample.accumulate_radiance_at_state(
      contribution, task.path_flags, task.path_visibility, task.path_depth);
  sample.accumulate_scattered_light_at_state(
      contribution, task.path_flags, task.diffuse_weight,
      task.glossy_weight, task.path_depth == 0u);
}

inline void accumulate_caustic_to_film(
    PathSampleContext &sample,
    const luisa::compute::Var<CausticTaskCall> &task,
    luisa::compute::Expr<luisa::float3> contribution,
    luisa::compute::Expr<luisa::float3> receiver_diff_w,
    luisa::compute::Expr<luisa::float3> receiver_gloss_w) noexcept {
  sample.accumulate_radiance_at_state(
      contribution, task.path_flags, task.path_visibility, task.path_depth);
  const auto no_pass =
      (task.path_flags & path_flag::any_pass) == 0u;
  const auto pass_flags = luisa::compute::select(
      task.path_flags,
      task.path_flags | path_flag::surface_pass,
      no_pass);
  const auto pass_diff = luisa::compute::select(
      task.path_diffuse_weight, receiver_diff_w, no_pass);
  const auto pass_gloss = luisa::compute::select(
      task.path_glossy_weight, receiver_gloss_w, no_pass);
  sample.accumulate_scattered_light_at_state(
      contribution, pass_flags, pass_diff, pass_gloss, false);
}

} // namespace psycles::render::detail
