#pragma once

#include "../../world/scene_data.h"

#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::detail {

// Reconstruct exact single-phase SDF surface position, geometric/shading normal,
// orthonormal tangent frame, active material phase shader ID, and PhaseTree
// shader attributes at the committed procedural hit distance.
void setup_phasetree_shader_data(
    const std::shared_ptr<SceneData> &scene,
    const shaders::TransformState &transforms,
    Expr<unsigned> instance_id,
    const Var<luisa::compute::Ray> &ray,
    shaders::ShaderData &shader_data) noexcept;

} // namespace psycles::render::detail
