#pragma once

#include "../../world/scene_data.h"

#include <psycles/render/shaders/context/shader.h>
#include <psycles/render/spectra/spectrum.h>

namespace psycles::render::detail {

enum class BackgroundEvaluation { forward, light, importance_bake };

[[nodiscard]] std::uint32_t cycles_svm_background_feature_mask(
    BackgroundEvaluation evaluation) noexcept;

// shader_setup_from_background, plus the entry-specific compact differential
// clamp. No SurfacePoint, material replay or object attribute preparation.
[[nodiscard]] shaders::ShaderData setup_cycles_svm_background_shader_data(
    const SceneData &scene, Float3 origin, Float3 direction,
    Float differential, Float time, UInt visibility,
    BackgroundEvaluation evaluation) noexcept;

struct BackgroundBakeRay {
  Float3 direction;
  Float differential;
};
[[nodiscard]] BackgroundBakeRay cycles_svm_background_bake_ray(
    Float u, Float v, std::uint32_t width, std::uint32_t height) noexcept;

[[nodiscard]] Float3 evaluate_cycles_svm_background_emission(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    Float3 origin, Float3 direction, Float differential, Float time,
    const shaders::PathState &state, UInt lcg_state,
    BackgroundEvaluation evaluation,
    UInt *vt_miss_page = nullptr,
    bool force_direct_textures = false) noexcept;

[[nodiscard]] SampledSpectrum evaluate_cycles_svm_background_emission_spectral(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    Float3 origin, Float3 direction, Float differential, Float time,
    const shaders::PathState &state, UInt lcg_state,
    BackgroundEvaluation evaluation,
    const SpectrumInstance &spectrum,
    const SampledWavelengths &swl,
    UInt *vt_miss_page = nullptr,
    bool force_direct_textures = false) noexcept;

} // namespace psycles::render::detail
