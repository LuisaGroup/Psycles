#pragma once

#include "background.h"

namespace psycles::render::detail {

[[nodiscard]] Float3 constant_environment_emission(
    const SceneData &scene, Float3 background) noexcept;
[[nodiscard]] SampledSpectrum constant_environment_emission_spectral(
    const SceneData &scene, Float3 background,
    const SpectrumInstance &spectrum,
    const SampledWavelengths &swl) noexcept;
[[nodiscard]] Float3 evaluate_environment_emission(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    Float3 origin, Float3 direction, Float differential, Float time,
    const shaders::PathState &state, UInt lcg_state,
    BackgroundEvaluation evaluation,
    UInt *vt_miss_page = nullptr,
    bool force_direct_textures = false) noexcept;
[[nodiscard]] SampledSpectrum evaluate_environment_emission_spectral(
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
