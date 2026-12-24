#pragma once

#include "../../world/scene_data.h"

#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::detail {

// Recover the procedural hit's Cycles curve/segment/u/v identity, then record
// curve_shader_setup. Geometry is read from KernelCurve/curve_keys, not from
// the former eager SurfacePoint attribute projection.
void cycles_svm_curve_shader_setup(
    const std::shared_ptr<LuisaSceneData> &scene,
    const shaders::KernelGlobals &kernel_globals,
    const shaders::TransformState &transforms,
    const Var<InstanceGpu> &instance, Expr<unsigned> segment_id,
    const Var<luisa::compute::Ray> &ray,
    shaders::ShaderData &shader_data) noexcept;

} // namespace psycles::render::detail
