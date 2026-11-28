/* SPDX-FileCopyrightText: 2011-2024 Blender Foundation
 * SPDX-License-Identifier: Apache-2.0 */

#include "path_tracer_cycles_svm_emission.h"

#include "cycles_svm_internal.h"
#include "path_tracer_cycles_svm_kernel_globals.h"
#include "path_tracer_cycles_svm_shader_data.h"
#include "virtual_texture_cache.h"

#include <psycles/luisa/cycles_svm_translator.h>

#include <algorithm>

namespace psycles::luisa_backend::detail {
namespace svm = cycles_svm;
namespace abi = compiler::cycles_svm;

Bool cycles_svm_constant_emission(const LuisaSceneData &scene, UInt shader,
                                  Float3 &emission) noexcept {
  const auto record = (*scene.cycles_svm->kernel_shader_buffer)->read(
      shader & svm::shader_mask);
  const auto constant =
      (record.flags & static_cast<int>(abi::SD_HAS_CONSTANT_EMISSION)) != 0;
  $if(constant) {
    const auto value = record.constant_emission;
    emission = make_float3(value.x, value.y, value.z);
  };
  return constant;
}

Float3 evaluate_cycles_svm_lamp_emission(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    UInt shader, UInt object, UInt primitive,
    Float3 position, Float3 normal, Float3 incoming, Float2 uv,
    Float distance, Float time, const svm::PathState &state,
    UInt *vt_miss_page) noexcept {
  Float3 emission = make_float3(0.0f);
  const auto constant = cycles_svm_constant_emission(*scene, shader, emission);
  const auto backend_name = scene->device.backend_name();
  const bool is_simd = backend_name == "simd";
  const bool is_simd_wide = is_simd && scene->device.compute_warp_size() > 1u;
  const bool cpu_backend = backend_name == "fallback" || is_simd;
  $if(!constant) {
    UInt local_vt_miss = vt_invalid_page;
    UInt *local_vt_ptr = vt_miss_page != nullptr ? &local_vt_miss : nullptr;
    $outline_when_with_name(is_simd_wide, "simd_eval_lamp_emission") {
      // light_sample_shader_eval_forward uses visibility NONE and EMISSION.
      // Caustic suppression therefore cannot be active in this domain.
      const PathCyclesSvmKernelGlobals kg{
          scene, parameters, scene->camera.projection, true, true,
          PathCyclesSvmShaderDomain::light_emission, {}, false, local_vt_ptr};
      const auto identity = make_float4x4(1.0f);
      svm::TransformState transforms{parameters.camera_transform,
                                     parameters.camera_inverse_transform,
                                     identity, identity};
      svm::ShaderData sd{
          position, normal, normal, incoming,
          static_cast<unsigned>(abi::PRIMITIVE_LAMP), shader,
          (*scene->cycles_svm->kernel_shader_buffer)
              ->read(shader & svm::shader_mask).flags.cast<unsigned>(),
          0u, primitive, uv.x, uv.y, object, time, distance,
          0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
          make_float3(0.0f), make_float3(0.0f), identity, identity};
      $if(object != svm::object_none) {
        const auto record = scene->cycles_svm->objects->object_buffer->read(object);
        const auto unpack = [](Var<abi::PackedTransform> value) noexcept {
          return svm::detail::transform_from_rows(
              make_float4(value.x.x, value.x.y, value.x.z, value.x.w),
              make_float4(value.y.x, value.y.y, value.y.z, value.y.w),
              make_float4(value.z.x, value.z.y, value.z.z, value.z.w));
        };
        sd.object_flag = scene->cycles_svm->objects->object_flag_buffer->read(object);
        transforms.object_to_world = unpack(record.tfm);
        transforms.world_to_object = unpack(record.itfm);
      };
      $if(primitive != svm::primitive_none) {
        cycles_svm_shader_setup_backfacing(sd);
      };
      const auto usage = cycles_svm_domain_entry_usage(
          *scene, PathCyclesSvmShaderDomain::light_emission);
      const auto active_mask = cycles_svm_domain_shader_mask(
          *scene, PathCyclesSvmShaderDomain::light_emission);
      svm::translate_svm_nodes_assume_valid(
          with_cycles_svm_tuning(
              *scene,
              svm::SvmTranslationRequest{
                  .kernel_globals = kg,
                  .table = scene->cycles_svm->compilation.table,
                  .words = *scene->cycles_svm->word_buffer,
                  .shader_type = abi::SHADER_TYPE_SURFACE,
                  .kernel_features = scene->cycles_svm->kernel_features,
                  .node_feature_mask = svm::kernel_feature_node_mask_surface_light,
                  .node_types_used = usage.node_types_used,
                  .transform_state = transforms,
                  .shader_data = sd,
                  .path_state = state,
                  .stack_size = std::max<std::size_t>(1u, usage.peak_stack_usage),
                  .noise_usage = usage.noise_usage,
                  .active_shader_mask = active_mask,
                  .max_groups_per_outlined_chunk =
                      is_simd_wide
                          ? std::size_t{2u}
                          : (backend_name == "fallback" ? std::size_t{16u}
                                                        : std::size_t{0u}),
                  .max_chunk_jit_weight =
                      is_simd_wide ? std::size_t{180u} : std::size_t{900u},
                  .outline_chunk_dispatcher = !is_simd_wide}),
          cpu_backend ? svm::SvmBackendStrategy::direct_jit
                      : svm::SvmBackendStrategy::auto_select);
      $if(((sd.flag & svm::shader_data_emission) != 0u) &
          (abs(dot(sd.Ng, sd.wi)) > 0.0f)) {
        emission = sd.closure_emission_background;
      };
    };
    if (vt_miss_page != nullptr) {
      *vt_miss_page = ite(*vt_miss_page == vt_invalid_page, local_vt_miss, *vt_miss_page);
    }
  };
  return emission;
}

SampledSpectrum evaluate_cycles_svm_lamp_emission_spectral(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    UInt shader, UInt object, UInt primitive,
    Float3 position, Float3 normal, Float3 incoming, Float2 uv,
    Float distance, Float time, const svm::PathState &state,
    const SpectrumInstance &spectrum,
    const SampledWavelengths &swl,
    UInt *vt_miss_page) noexcept {
  Float3 constant_rgb = make_float3(0.0f);
  const auto constant =
      cycles_svm_constant_emission(*scene, shader, constant_rgb);
  auto emission = spectrum.zero();
  const auto backend_name = scene->device.backend_name();
  const bool is_simd = backend_name == "simd";
  const bool is_simd_wide = is_simd && scene->device.compute_warp_size() > 1u;
  const bool cpu_backend = backend_name == "fallback" || is_simd;
  $if(constant) {
    emission = spectrum.decode_illuminant_eval(constant_rgb, swl);
  }
  $else {
    UInt local_vt_miss = vt_invalid_page;
    UInt *local_vt_ptr = vt_miss_page != nullptr ? &local_vt_miss : nullptr;
    $outline_when_with_name(is_simd_wide, "simd_eval_lamp_emission_spectral") {
      const PathCyclesSvmKernelGlobals kg{
          scene, parameters, scene->camera.projection, true, true,
          PathCyclesSvmShaderDomain::light_emission, {}, false, local_vt_ptr,
          nullptr, spectrum.is_spectral() ? &spectrum : nullptr};
      const auto identity = make_float4x4(1.0f);
      svm::TransformState transforms{parameters.camera_transform,
                                     parameters.camera_inverse_transform,
                                     identity, identity};
      svm::ShaderData sd{
          position, normal, normal, incoming,
          static_cast<unsigned>(abi::PRIMITIVE_LAMP), shader,
          (*scene->cycles_svm->kernel_shader_buffer)
              ->read(shader & svm::shader_mask).flags.cast<unsigned>(),
          0u, primitive, uv.x, uv.y, object, time, distance,
          0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
          make_float3(0.0f), make_float3(0.0f), identity, identity};
      sd.spectrum = &spectrum;
      sd.wavelengths = swl;
      if (spectrum.is_spectral()) {
        sd.spectral_emission_background.emplace(spectrum.zero());
      }
      $if(object != svm::object_none) {
        const auto record = scene->cycles_svm->objects->object_buffer->read(object);
        const auto unpack = [](Var<abi::PackedTransform> value) noexcept {
          return svm::detail::transform_from_rows(
              make_float4(value.x.x, value.x.y, value.x.z, value.x.w),
              make_float4(value.y.x, value.y.y, value.y.z, value.y.w),
              make_float4(value.z.x, value.z.y, value.z.z, value.z.w));
        };
        sd.object_flag = scene->cycles_svm->objects->object_flag_buffer->read(object);
        transforms.object_to_world = unpack(record.tfm);
        transforms.world_to_object = unpack(record.itfm);
      };
      $if(primitive != svm::primitive_none) {
        cycles_svm_shader_setup_backfacing(sd);
      };
      const auto usage = cycles_svm_domain_entry_usage(
          *scene, PathCyclesSvmShaderDomain::light_emission);
      const auto active_mask = cycles_svm_domain_shader_mask(
          *scene, PathCyclesSvmShaderDomain::light_emission);
      svm::translate_svm_nodes_assume_valid(
          with_cycles_svm_tuning(
              *scene,
              svm::SvmTranslationRequest{
                  .kernel_globals = kg,
                  .table = scene->cycles_svm->compilation.table,
                  .words = *scene->cycles_svm->word_buffer,
                  .shader_type = abi::SHADER_TYPE_SURFACE,
                  .kernel_features = scene->cycles_svm->kernel_features,
                  .node_feature_mask = svm::kernel_feature_node_mask_surface_light,
                  .node_types_used = usage.node_types_used,
                  .transform_state = transforms,
                  .shader_data = sd,
                  .path_state = state,
                  .stack_size = std::max<std::size_t>(1u, usage.peak_stack_usage),
                  .noise_usage = usage.noise_usage,
                  .active_shader_mask = active_mask,
                  .max_groups_per_outlined_chunk =
                      is_simd_wide
                          ? std::size_t{2u}
                          : (backend_name == "fallback" ? std::size_t{16u}
                                                        : std::size_t{0u}),
                  .max_chunk_jit_weight =
                      is_simd_wide ? std::size_t{180u} : std::size_t{900u},
                  .outline_chunk_dispatcher = !is_simd_wide}),
          cpu_backend ? svm::SvmBackendStrategy::direct_jit
                      : svm::SvmBackendStrategy::auto_select);
      $if(((sd.flag & svm::shader_data_emission) != 0u) &
          (abs(dot(sd.Ng, sd.wi)) > 0.0f)) {
        if (spectrum.is_spectral()) {
          emission = *sd.spectral_emission_background;
        } else {
          emission = spectrum.decode_illuminant_eval(
              sd.closure_emission_background, swl);
        }
      };
    };
    if (vt_miss_page != nullptr) {
      *vt_miss_page =
          ite(*vt_miss_page == vt_invalid_page, local_vt_miss, *vt_miss_page);
    }
  };
  return emission;
}

} // namespace psycles::luisa_backend::detail
