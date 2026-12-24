/* SPDX-FileCopyrightText: 2011-2024 Blender Foundation
 * SPDX-License-Identifier: Apache-2.0 */

#include "emission.h"
#include "../../schedule/svm_compilation_policy.h"

#include "evaluation.h"
#include "kernel_globals.h"
#include "shader_data.h"
#include "../../schedule/memory/vt/cache.h"

#include <psycles/compiler/lowering/translator.h>

#include <algorithm>
#include <type_traits>

namespace psycles::render::detail {
namespace abi = compiler::svm;

Bool lookup_constant_emission(const SceneData &scene, UInt shader,
                                  Float3 &emission) noexcept {
  const auto record = (*scene.shader_runtime->kernel_shader_buffer)->read(
      shader & shaders::shader_mask);
  const auto constant =
      (record.flags & static_cast<int>(abi::SD_HAS_CONSTANT_EMISSION)) != 0;
  $if(constant) {
    const auto value = record.constant_emission;
    emission = make_float3(value.x, value.y, value.z);
  };
  return constant;
}

void evaluate_light_shader(const SceneData &scene, const SvmCompilationPolicy &svm_policy,
                           const shaders::KernelGlobals &kg, const shaders::TransformState &transforms,
                           shaders::ShaderData &sd, const shaders::PathState &state) noexcept {
  const auto usage = domain_entry_usage(
      scene, PathShaderDomain::light_emission);
  const auto active_mask = domain_shader_mask(
      scene, PathShaderDomain::light_emission);
  compiler::lowering::translate_svm_nodes_assume_valid(
      with_shader_tuning(
          scene,
          compiler::lowering::SvmTranslationRequest{
              .kernel_globals = kg,
              .table = scene.shader_runtime->compilation.table,
              .words = *scene.shader_runtime->word_buffer,
              .shader_type = abi::SHADER_TYPE_SURFACE,
              .kernel_features = scene.shader_runtime->kernel_features,
              .node_feature_mask = shaders::kernel_feature_node_mask_surface_light,
              .node_types_used = usage.node_types_used,
              .transform_state = transforms,
              .shader_data = sd,
              .path_state = state,
              .stack_size = std::max<std::size_t>(1u, usage.peak_stack_usage),
              .noise_usage = usage.noise_usage,
              .active_shader_mask = active_mask,
              .max_groups_per_outlined_chunk = svm_policy.chunk_groups,
              .max_chunk_jit_weight = svm_policy.chunk_weight,
              .outline_chunk_dispatcher = !svm_policy.outline_evaluation}),
      svm_policy.strategy);
}

namespace {

struct RgbLamp {
  Float3 &emission;
};

struct SpectralLamp {
  SampledSpectrum &emission;
  const SpectrumInstance &spectrum;
  const SampledWavelengths &swl;
};

template<typename Output>
void evaluate_lamp_graph(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    const UInt &shader, const UInt &object, const UInt &primitive,
    const Float3 &position, const Float3 &normal, const Float3 &incoming, const Float2 &uv,
    const Float &distance, const Float &time, const shaders::PathState &state,
    UInt *vt_miss_page, Output output) noexcept {
  constexpr bool spectral_output = std::is_same_v<Output, SpectralLamp>;
  constexpr auto name = spectral_output ? "simd_eval_lamp_emission_spectral"
                                        : "simd_eval_lamp_emission";
  const auto svm_policy = svm_compilation_policy(scene->device);
  UInt local_vt_miss = vt_invalid_page;
  UInt *local_vt_ptr = vt_miss_page != nullptr ? &local_vt_miss : nullptr;
  $outline_when_with_name(svm_policy.outline_evaluation, name) {
    // Lamp evaluation uses visibility NONE and EMISSION, so caustic
    // suppression cannot be active in this domain.
    const SpectrumInstance *spectral_context = nullptr;
    if constexpr (spectral_output) {
      if (output.spectrum.is_spectral()) { spectral_context = &output.spectrum; }
    }
    const SceneKernelGlobals kg{
        scene, parameters, scene->camera.projection, true, true,
        PathShaderDomain::light_emission, {}, false, local_vt_ptr,
        nullptr, spectral_context};
    const auto identity = make_float4x4(1.0f);
    shaders::TransformState transforms{parameters.camera_transform,
                                   parameters.camera_inverse_transform,
                                   identity, identity};
    shaders::ShaderData sd{
        position, normal, normal, incoming,
        static_cast<unsigned>(abi::PRIMITIVE_LAMP), shader,
        (*scene->shader_runtime->kernel_shader_buffer)
            ->read(shader & shaders::shader_mask).flags.cast<unsigned>(),
        0u, primitive, uv.x, uv.y, object, time, distance,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        make_float3(0.0f), make_float3(0.0f), identity, identity};
    if constexpr (spectral_output) {
      sd.spectrum = &output.spectrum;
      sd.wavelengths = output.swl;
      if (spectral_context != nullptr) {
        sd.spectral_emission_background.emplace(output.spectrum.zero());
      }
    }
    $if(object != shaders::object_none) {
      const auto record = scene->shader_runtime->objects->read_object(object);
      const auto unpack = [](Var<abi::PackedTransform> value) noexcept {
        return shaders::detail::transform_from_rows(
            make_float4(value.x.x, value.x.y, value.x.z, value.x.w),
            make_float4(value.y.x, value.y.y, value.y.z, value.y.w),
            make_float4(value.z.x, value.z.y, value.z.z, value.z.w));
      };
      sd.object_flag = scene->shader_runtime->objects->object_flag_buffer->read(object);
      transforms.object_to_world = unpack(record.tfm);
      transforms.world_to_object = unpack(record.itfm);
    };
    $if(primitive != shaders::primitive_none) {
      set_shader_backfacing(sd);
    };
    evaluate_light_shader(*scene, svm_policy, kg, transforms, sd, state);
    $if(((sd.flag & shaders::shader_data_emission) != 0u) &
        (abs(dot(sd.Ng, sd.wi)) > 0.0f)) {
      if constexpr (spectral_output) {
        if (spectral_context != nullptr) {
          output.emission = *sd.spectral_emission_background;
        } else {
          output.emission = output.spectrum.decode_illuminant_eval(
              sd.closure_emission_background, output.swl);
        }
      } else {
        output.emission = sd.closure_emission_background;
      }
    };
  };
  if (vt_miss_page != nullptr) {
    *vt_miss_page =
        ite(*vt_miss_page == vt_invalid_page, local_vt_miss, *vt_miss_page);
  }
}

} // namespace

Float3 evaluate_lamp_emission(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    UInt shader, UInt object, UInt primitive,
    Float3 position, Float3 normal, Float3 incoming, Float2 uv,
    Float distance, Float time, const shaders::PathState &state,
    UInt *vt_miss_page) noexcept {
  Float3 emission = make_float3(0.0f);
  const auto constant = lookup_constant_emission(*scene, shader, emission);
  $if(!constant) {
    evaluate_lamp_graph(scene, parameters, shader, object, primitive, position,
                        normal, incoming, uv, distance, time, state, vt_miss_page,
                        RgbLamp{emission});
  };
  return emission;
}

SampledSpectrum evaluate_lamp_emission_spectral(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    UInt shader, UInt object, UInt primitive,
    Float3 position, Float3 normal, Float3 incoming, Float2 uv,
    Float distance, Float time, const shaders::PathState &state,
    const SpectrumInstance &spectrum,
    const SampledWavelengths &swl,
    UInt *vt_miss_page) noexcept {
  Float3 constant_rgb = make_float3(0.0f);
  const auto constant =
      lookup_constant_emission(*scene, shader, constant_rgb);
  auto emission = spectrum.zero();
  $if(constant) {
    emission = spectrum.decode_illuminant_eval(constant_rgb, swl);
  }
  $else {
    evaluate_lamp_graph(scene, parameters, shader, object, primitive, position,
                        normal, incoming, uv, distance, time, state, vt_miss_page,
                        SpectralLamp{emission, spectrum, swl});
  };
  return emission;
}

} // namespace psycles::render::detail
