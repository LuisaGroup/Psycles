#pragma once

#include <psycles/render/shaders/context/shader.h>

#include <memory>

namespace psycles::render::detail {

struct SceneData;
struct RenderKernelParameters;
struct PartitionHitPayload;

// Resolve object transforms only when a surface or shadow graph uses them.
// Partitioned hits carry their own instance rows.
[[nodiscard]] shaders::TransformState ray_transforms(
    const std::shared_ptr<SceneData> &scene, const luisa::compute::UInt &object_index,
    const luisa::compute::Var<RenderKernelParameters> &parameters,
    const PartitionHitPayload *partition_hit) noexcept;

// The common Cycles triangle_shader_setup / shader_setup_from_ray tail.
// Callers provide the actual intersection (surface/shadow) or sampled-light
// barycentrics. These host helpers record DSL, not device call boundaries.
void setup_triangle_shader_data(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::TransformState &transforms,
    const shaders::TriangleVertices &vertices,
    shaders::ShaderData &shader_data,
    shaders::TriangleNormals *out_normals = nullptr) noexcept;

void set_shader_backfacing(
    shaders::ShaderData &shader_data) noexcept;

void set_shader_uv_differentials(shaders::ShaderData &shader_data) noexcept;

} // namespace psycles::render::detail
