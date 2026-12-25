#pragma once

#include "../../world/scene_data.h"
#include "../../schedule/memory/ooc/instance_partition_cache.h"

#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::detail {

struct ShadowShaderData {
  shaders::ShaderData shader_data;
  shaders::TransformState transforms;
};

// Common shader_setup_from_ray for main and shadow surface hits. Identity,
// precomputed object transforms and packed attributes have one source.
[[nodiscard]] ShadowShaderData setup_ray_shader_data(
    const std::shared_ptr<SceneData> &scene,
    const shaders::KernelGlobals &kernel_globals,
    const Var<luisa::compute::Ray> &ray, Expr<unsigned> instance,
    Expr<unsigned> primitive, Expr<luisa::float2> barycentric,
    Expr<float> distance, Expr<float> ray_dP, Expr<float> ray_dD,
    Expr<float> ray_time, Expr<unsigned> lcg_state,
    const Var<RenderKernelParameters> &parameters,
    Var<InstanceGpu> *out_instance = nullptr,
    shaders::TriangleVertices *out_vertices = nullptr,
    shaders::TriangleNormals *out_normals = nullptr,
    const PartitionHitPayload *partition_hit = nullptr) noexcept;

// Cycles shader_setup_from_ray, with intersection barycentrics and native
// object/triangle identity. ShaderData and SVM scratch never cross a cut.
[[nodiscard]] ShadowShaderData setup_shadow_shader_data(
    const std::shared_ptr<SceneData> &scene,
    const shaders::KernelGlobals &kernel_globals,
    const Var<luisa::compute::Ray> &ray,
    const Var<ShadowIntersectionCall> &intersection, Expr<float> ray_dP,
    Expr<float> ray_dD, const Var<ShadowShaderContextCall> &context,
    const Var<RenderKernelParameters> &parameters) noexcept;

using EvaluateShadowSurfaceCallable =
    Callable<ShadowSurfaceEvaluationCall(
        luisa::compute::Ray,
        ShadowIntersectionCall,
        float,
        float,
        ShadowShaderContextCall,
        RenderKernelParameters)>;

[[nodiscard]] EvaluateShadowSurfaceCallable
make_shadow_surface_callable(
    const std::shared_ptr<SceneData> &scene,
    bool enable_vt = false) noexcept;

} // namespace psycles::render::detail
