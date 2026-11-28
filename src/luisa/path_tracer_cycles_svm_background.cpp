/* SPDX-FileCopyrightText: 2011-2024 Blender Foundation
 * SPDX-License-Identifier: Apache-2.0 */

#include "path_tracer_cycles_svm_background.h"

#include "cycles_svm_internal.h"
#include "path_tracer_cycles_svm_emission.h"
#include "path_tracer_cycles_svm_kernel_globals.h"

#include <psycles/luisa/background_sampling.h>
#include <psycles/luisa/cycles_svm_translator.h>

namespace psycles::luisa_backend::detail {
namespace svm = cycles_svm;
namespace abi = compiler::cycles_svm;

std::uint32_t cycles_svm_background_feature_mask(
    CyclesSvmBackgroundEvaluation evaluation) noexcept {
  switch (evaluation) {
    case CyclesSvmBackgroundEvaluation::forward:
      return svm::kernel_feature_node_mask_surface_background;
    case CyclesSvmBackgroundEvaluation::light:
      return svm::kernel_feature_node_mask_surface_light;
    case CyclesSvmBackgroundEvaluation::importance_bake:
      return svm::kernel_feature_node_mask_surface_light &
             ~(svm::kernel_feature_node_raytrace | svm::kernel_feature_node_light_path);
  }
  LUISA_ERROR_WITH_LOCATION("Invalid background evaluation domain.");
}

svm::ShaderData setup_cycles_svm_background_shader_data(
    const LuisaSceneData &scene, Float3 origin, Float3 direction,
    Float differential, Float time, UInt visibility,
    CyclesSvmBackgroundEvaluation evaluation) noexcept {
  if (evaluation != CyclesSvmBackgroundEvaluation::importance_bake) {
    const auto map_dD = scene.background_map_weight > 0.0f
                           ? std::min(pi / scene.background_map_height,
                                      2.0f * pi / scene.background_map_width)
                           : ray_maximum;
    if (evaluation == CyclesSvmBackgroundEvaluation::forward) {
      differential = select(min(differential, map_dD), differential,
                            (visibility & svm::path_ray_visibility_camera) != 0u);
    } else {
      differential = min(differential, map_dD);
    }
  }
  const auto normal = -direction;
  const auto basis = svm::detail::differential_from_compact(normal, 1.0f);
  const auto identity = make_float4x4(1.0f);
  const auto shader = scene.cycles_background_shader_id;
  svm::ShaderData sd{
      direction, normal, normal, normal, 0u, shader,
      (*scene.cycles_svm->kernel_shader_buffer)
          ->read(shader & svm::shader_mask).flags.cast<unsigned>(),
      0u, svm::primitive_none, 0.0f, 0.0f, svm::object_none, time,
      ray_maximum, differential, differential,
      differential, 0.0f, 0.0f, differential,
      basis.dx, basis.dy, identity, identity};
  sd.ray_P = origin;
  return sd;
}

CyclesSvmBackgroundBakeRay cycles_svm_background_bake_ray(
    Float u, Float v, std::uint32_t width, std::uint32_t height) noexcept {
  const auto direction = background_sampling::equirectangular_to_direction(u, v);
  const auto du = background_sampling::equirectangular_to_direction(
      u + 1.0f / width, v);
  const auto dv = background_sampling::equirectangular_to_direction(
      u, v + 1.0f / height);
  return {direction, 0.5f * (length(du - direction) + length(dv - direction))};
}

Float3 evaluate_cycles_svm_background_emission(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    Float3 origin, Float3 direction, Float differential, Float time,
    const svm::PathState &state, UInt lcg_state,
    CyclesSvmBackgroundEvaluation evaluation,
    UInt *vt_miss_page,
    bool force_direct_textures) noexcept {
  Float3 emission = make_float3(0.0f);
  Bool constant = false;
  const bool has_domain_meta = cycles_svm_has_domain_metadata(*scene);
  // kernel_background_evaluate deliberately runs the full shader even if its
  // output is constant. Forward and sampled emission use KernelShader's fast path.
  if (evaluation != CyclesSvmBackgroundEvaluation::importance_bake) {
    if (has_domain_meta && scene->cycles_background_shader_id != ~0u) {
      const auto bg_idx = scene->cycles_background_shader_id & svm::shader_mask;
      const auto &compilation = scene->cycles_svm->compilation;
      if (bg_idx < compilation.kernel_shaders.size()) {
        const auto &bg_shader = compilation.kernel_shaders[bg_idx];
        if ((bg_shader.flags &
             static_cast<int>(abi::SD_HAS_CONSTANT_EMISSION)) != 0) {
          const auto ce = bg_shader.constant_emission;
          return make_float3(ce.x, ce.y, ce.z);
        }
      } else {
        constant = cycles_svm_constant_emission(
            *scene, scene->cycles_background_shader_id, emission);
      }
    } else {
      constant = cycles_svm_constant_emission(
          *scene, scene->cycles_background_shader_id, emission);
    }
  }
  $if(!constant) {
    const PathCyclesSvmKernelGlobals kg{
        scene, parameters, scene->camera.projection, true, true,
        PathCyclesSvmShaderDomain::background, {},
        force_direct_textures, vt_miss_page};
    auto sd = setup_cycles_svm_background_shader_data(
        *scene, origin, direction, differential, time, state.visibility, evaluation);
    sd.lcg_state = lcg_state;
    const auto identity = make_float4x4(1.0f);
    const svm::TransformState transforms{parameters.camera_transform,
                                         parameters.camera_inverse_transform,
                                         identity, identity};
    const auto usage = cycles_svm_domain_entry_usage(
        *scene, PathCyclesSvmShaderDomain::background);
    const auto active_mask = cycles_svm_domain_shader_mask(
        *scene, PathCyclesSvmShaderDomain::background);
    const auto backend_name = scene->device.backend_name();
    const bool cpu_backend =
        backend_name == "fallback" || backend_name == "simd";
    svm::translate_svm_nodes_assume_valid(
        with_cycles_svm_tuning(
            *scene,
            svm::SvmTranslationRequest{
                .kernel_globals = kg,
                .table = scene->cycles_svm->compilation.table,
                .words = *scene->cycles_svm->word_buffer,
                .shader_type = abi::SHADER_TYPE_SURFACE,
                .kernel_features = scene->cycles_svm->kernel_features,
                .node_feature_mask = cycles_svm_background_feature_mask(evaluation),
                .node_types_used = usage.node_types_used,
                .transform_state = transforms,
                .shader_data = sd,
                .path_state = state,
                .stack_size = std::max<std::size_t>(1u, usage.peak_stack_usage),
                .noise_usage = usage.noise_usage,
                .active_shader_mask = active_mask,
                .max_groups_per_outlined_chunk = std::size_t{0u}}),
        cpu_backend ? svm::SvmBackendStrategy::direct_jit
                    : svm::SvmBackendStrategy::auto_select);
    $if((sd.flag & svm::shader_data_emission) != 0u) {
      emission = sd.closure_emission_background;
    };
  };
  return emission;
}

SampledSpectrum evaluate_cycles_svm_background_emission_spectral(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    Float3 origin, Float3 direction, Float differential, Float time,
    const svm::PathState &state, UInt lcg_state,
    CyclesSvmBackgroundEvaluation evaluation,
    const SpectrumInstance &spectrum,
    const SampledWavelengths &swl,
    UInt *vt_miss_page,
    bool force_direct_textures) noexcept {
  Float3 constant_rgb = make_float3(0.0f);
  Bool constant = false;
  const bool has_domain_meta = cycles_svm_has_domain_metadata(*scene);
  if (evaluation != CyclesSvmBackgroundEvaluation::importance_bake) {
    if (has_domain_meta && scene->cycles_background_shader_id != ~0u) {
      const auto bg_idx = scene->cycles_background_shader_id & svm::shader_mask;
      const auto &compilation = scene->cycles_svm->compilation;
      if (bg_idx < compilation.kernel_shaders.size()) {
        const auto &bg_shader = compilation.kernel_shaders[bg_idx];
        if ((bg_shader.flags &
             static_cast<int>(abi::SD_HAS_CONSTANT_EMISSION)) != 0) {
          const auto ce = bg_shader.constant_emission;
          return spectrum.decode_illuminant_eval(
              make_float3(ce.x, ce.y, ce.z), swl);
        }
      } else {
        constant = cycles_svm_constant_emission(
            *scene, scene->cycles_background_shader_id, constant_rgb);
      }
    } else {
      constant = cycles_svm_constant_emission(
          *scene, scene->cycles_background_shader_id, constant_rgb);
    }
  }
  auto emission = spectrum.zero();
  $if(constant) {
    emission = spectrum.decode_illuminant_eval(constant_rgb, swl);
  }
  $else {
    const PathCyclesSvmKernelGlobals kg{
        scene, parameters, scene->camera.projection, true, true,
        PathCyclesSvmShaderDomain::background, {},
        force_direct_textures, vt_miss_page, nullptr,
        spectrum.is_spectral() ? &spectrum : nullptr};
    auto sd = setup_cycles_svm_background_shader_data(
        *scene, origin, direction, differential, time, state.visibility,
        evaluation);
    sd.lcg_state = lcg_state;
    sd.spectrum = &spectrum;
    sd.wavelengths = swl;
    if (spectrum.is_spectral()) {
      sd.spectral_emission_background.emplace(spectrum.zero());
    }
    const auto identity = make_float4x4(1.0f);
    const svm::TransformState transforms{parameters.camera_transform,
                                         parameters.camera_inverse_transform,
                                         identity, identity};
    const auto usage = cycles_svm_domain_entry_usage(
        *scene, PathCyclesSvmShaderDomain::background);
    const auto active_mask = cycles_svm_domain_shader_mask(
        *scene, PathCyclesSvmShaderDomain::background);
    const auto backend_name = scene->device.backend_name();
    const bool cpu_backend =
        backend_name == "fallback" || backend_name == "simd";
    svm::translate_svm_nodes_assume_valid(
        with_cycles_svm_tuning(
            *scene,
            svm::SvmTranslationRequest{
                .kernel_globals = kg,
                .table = scene->cycles_svm->compilation.table,
                .words = *scene->cycles_svm->word_buffer,
                .shader_type = abi::SHADER_TYPE_SURFACE,
                .kernel_features = scene->cycles_svm->kernel_features,
                .node_feature_mask = cycles_svm_background_feature_mask(evaluation),
                .node_types_used = usage.node_types_used,
                .transform_state = transforms,
                .shader_data = sd,
                .path_state = state,
                .stack_size = std::max<std::size_t>(1u, usage.peak_stack_usage),
                .noise_usage = usage.noise_usage,
                .active_shader_mask = active_mask,
                .max_groups_per_outlined_chunk = std::size_t{0u}}),
        cpu_backend ? svm::SvmBackendStrategy::direct_jit
                    : svm::SvmBackendStrategy::auto_select);
    $if((sd.flag & svm::shader_data_emission) != 0u) {
      if (spectrum.is_spectral()) {
        emission = *sd.spectral_emission_background;
      } else {
        emission = spectrum.decode_illuminant_eval(
            sd.closure_emission_background, swl);
      }
    };
  };
  return emission;
}

} // namespace psycles::luisa_backend::detail
