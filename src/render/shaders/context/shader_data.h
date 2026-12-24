#pragma once

#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::detail {

// The common Cycles triangle_shader_setup / shader_setup_from_ray tail.
// Callers provide the actual intersection (surface/shadow) or sampled-light
// barycentrics. These host helpers record DSL, not device call boundaries.
void cycles_svm_triangle_shader_setup(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::TransformState &transforms,
    const shaders::TriangleVertices &vertices,
    shaders::ShaderData &shader_data,
    shaders::TriangleNormals *out_normals = nullptr) noexcept;

void cycles_svm_shader_setup_backfacing(
    shaders::ShaderData &shader_data) noexcept;

void cycles_svm_shader_setup_dudv(shaders::ShaderData &shader_data) noexcept;

} // namespace psycles::render::detail
