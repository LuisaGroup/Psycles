#pragma once

#include "../scene_data.h"

namespace psycles::render::detail {

// The shader can observe camera projection and final render extent while
// baking. Each render session therefore owns its CDF, not the shared scene.
struct BackgroundSamplingDistribution {
    Buffer<luisa::float2> conditional;
    Buffer<luisa::float2> marginal;
};

struct BackgroundBakeRay {
  Float3 direction;
  Float differential;
};
[[nodiscard]] BackgroundBakeRay background_bake_ray(
    Float u, Float v, std::uint32_t width, std::uint32_t height) noexcept;

[[nodiscard]] Float3 evaluate_background_importance(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters, Float u, Float v) noexcept;

void configure_background_sampling(
    SceneData &scene,
    const SceneSnapshot &snapshot,
    bool include_environment) noexcept;

[[nodiscard]] std::shared_ptr<const BackgroundSamplingDistribution>
build_background_sampling_distribution(
    const std::shared_ptr<SceneData> &scene,
    Stream &stream, const RenderKernelParameters &parameters);

}// namespace psycles::render::detail
