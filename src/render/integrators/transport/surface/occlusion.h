#pragma once

#include "../traversal/scene.h"

#include <psycles/render/samplers/sampler.h>
#include <psycles/render/shaders/context/shader.h>

#include <limits>
#include <memory>

namespace psycles::render::detail {

struct SurfaceOcclusionInput {
    std::shared_ptr<SceneData> scene;
    const Var<RenderKernelParameters> &parameters;
    std::shared_ptr<const SceneTraversalComponent> traversal;
    ScenePrimitiveIdentity source;
    const SamplerInstance *sampler{nullptr};
    luisa::compute::UInt sample_index{0u};
    luisa::compute::UInt rng_hash{0u};
    luisa::compute::UInt rng_offset{0u};
    luisa::compute::Float minimum_bsdf_pdf{std::numeric_limits<float>::max()};
    luisa::compute::UInt *ooc_miss_geometry{nullptr};
};

// Only the host recorder owns traversal, sampling and OOC replay state.
[[nodiscard]] std::shared_ptr<const shaders::AmbientOcclusionServices>
make_surface_occlusion(SurfaceOcclusionInput input) noexcept;

} // namespace psycles::render::detail
