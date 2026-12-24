#pragma once

#include "../../world/scene_data.h"

#include <psycles/render/shaders/context/shader.h>
#include <psycles/render/spectra/spectrum.h>

namespace psycles::render::detail {

struct SvmCompilationPolicy;

// Lamp and shadow evaluations prepare different ray state, then translate
// the same emission graph with identical feature masks and stack budgets.
void evaluate_light_shader(const SceneData &scene, const SvmCompilationPolicy &svm_policy,
                           const shaders::KernelGlobals &kg, const shaders::TransformState &transforms,
                           shaders::ShaderData &sd, const shaders::PathState &state) noexcept;

// Cycles surface_shader_constant_emission: the native KernelShader record is
// the authority, including a black constant emitter. No graph is evaluated.
[[nodiscard]] Bool lookup_constant_emission(
    const SceneData &scene, UInt shader, Float3 &emission) noexcept;

// Forward and volume-light consumers already have the sampled lamp point.
// Preserve shader_setup_from_sample's input P/Ng/u/v rather than converting
// it to the retired SurfacePoint/parameter-block evaluator.
[[nodiscard]] Float3 evaluate_lamp_emission(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    UInt shader, UInt object, UInt primitive,
    Float3 position, Float3 normal, Float3 incoming, Float2 uv,
    Float distance, Float time, const shaders::PathState &state,
    UInt *vt_miss_page = nullptr) noexcept;

[[nodiscard]] SampledSpectrum evaluate_lamp_emission_spectral(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    UInt shader, UInt object, UInt primitive,
    Float3 position, Float3 normal, Float3 incoming, Float2 uv,
    Float distance, Float time, const shaders::PathState &state,
    const SpectrumInstance &spectrum,
    const SampledWavelengths &swl,
    UInt *vt_miss_page = nullptr) noexcept;

} // namespace psycles::render::detail
