/* SPDX-FileCopyrightText: 2011-2024 Blender Foundation
 * SPDX-License-Identifier: Apache-2.0 */

#include "volume.h"

#include "evaluation.h"
#include "kernel_globals.h"
#include "transform.h"
#include "../../schedule/svm_compilation_policy.h"

#include <psycles/compiler/translator.h>
#include <psycles/render/path_flags.h>
#include <psycles/render/spectra/spectrum.h>

#include <algorithm>

namespace psycles::render::detail {
namespace abi = compiler::svm;

shaders::ShaderData setup_volume_shader_data(
    Float3 origin, Float3 direction, Float minimum, Float time, UInt object,
    shaders::ClosurePool *closures) noexcept {
  const auto identity = make_float4x4(1.0f);
  const auto zero = make_float3(0.0f);
  shaders::ShaderData sd{
      origin + direction * minimum, -direction, -direction, -direction,
      static_cast<unsigned>(abi::PRIMITIVE_VOLUME), ~0u, 0u, 0u,
      shaders::primitive_none, 0.0f, 0.0f, object, time, 0.0f, 0.0f, 0.0f,
      0.0f, 0.0f, 0.0f, 0.0f, zero, zero, identity, identity, 0u, closures};
  sd.ray_P = origin;
  return sd;
}

void reset_volume_shader(shaders::ShaderData &sd, const shaders::PathState &state) noexcept {
  if (sd.closure != nullptr) {
    sd.closure->reset();
    $if(((state.visibility & shaders::path_ray_visibility_shadow) != 0u) |
        ((state.flag & (path_flag::terminate | path_flag::emission)) != 0u)) {
      sd.closure->set_left(0u);
    };
  }
  sd.flag = shaders::shader_data_is_volume_shader_eval |
            (sd.flag & static_cast<unsigned>(abi::SD_CACHE_MISS));
  sd.object_flag = 0u;
  if (sd.spectral_active()) {
    const auto zero_s = sd.spectrum->zero();
    if (sd.spectral_extinction.has_value()) {
      *sd.spectral_extinction = zero_s;
    }
    if (sd.spectral_scatter.has_value()) {
      *sd.spectral_scatter = zero_s;
    }
    if (sd.spectral_emission_background.has_value()) {
      *sd.spectral_emission_background = zero_s;
    }
  }
}

void evaluate_volume_shader(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    const UInt &object, const UInt &shader, shaders::ShaderData &sd,
    const shaders::PathState &state, bool shadow, std::uint32_t node_feature_mask) noexcept {
  sd.object = object;
  sd.shader = shader;
  sd.flag &= ~static_cast<unsigned>(abi::SD_SHADER_FLAGS);
  sd.flag |= (*scene->shader_runtime->kernel_shader_buffer)
                 ->read(sd.shader & shaders::shader_mask).flags.cast<unsigned>();
  sd.object_flag &= ~static_cast<unsigned>(abi::SD_OBJECT_FLAGS);
  Bool visible = true;
  $if(sd.object != shaders::object_none) {
    sd.object_flag |= scene->shader_runtime->objects->object_flag_buffer->read(sd.object);
    if (shadow) {
      const auto instance = scene->shader_runtime->objects->read_object(sd.object);
      visible = (instance.visibility & state.visibility) != 0u;
    }
  };
  $if(visible) {
    const auto identity = make_float4x4(1.0f);
    luisa::compute::Float4x4 object_to_world = identity, world_to_object = identity;
    $if(sd.object != shaders::object_none) {
      const auto instance = scene->shader_runtime->objects->read_object(sd.object);
      // Static admitted object image; invisible shadow entries return
      // before transform setup, exactly as volume_shader_eval_entry.
      object_to_world = shaders::detail::unpack_transform(instance.tfm);
      world_to_object = shaders::detail::unpack_transform(instance.itfm);
    };
    const SceneKernelGlobals kg{
        scene,
        parameters,
        scene->camera.projection,
        true,
        true,
        PathShaderDomain::all_shaders,
        {},
        false,
        nullptr,
        nullptr,
        sd.spectral_active() ? sd.spectrum : nullptr};
    const shaders::TransformState transforms{
        parameters.camera_transform, parameters.camera_inverse_transform,
        object_to_world, world_to_object};
    const auto usage = scene->shader_runtime->compilation.table.usage_for(
        abi::SHADER_TYPE_VOLUME);
    const auto strategy = svm_compilation_policy(scene->device).strategy;
    compiler::translate_svm_nodes_assume_valid(
        with_shader_tuning(
            *scene,
            compiler::SvmTranslationRequest{
                .kernel_globals = kg,
                .table = scene->shader_runtime->compilation.table,
                .words = *scene->shader_runtime->word_buffer,
                .shader_type = abi::SHADER_TYPE_VOLUME,
                .kernel_features = scene->shader_runtime->kernel_features,
                .node_feature_mask = node_feature_mask,
                .node_types_used = usage.node_types_used,
                .transform_state = transforms,
                .shader_data = sd,
                .path_state = state,
                .stack_size = std::max<std::size_t>(1u, usage.peak_stack_usage),
                .noise_usage = usage.noise_usage,
                .max_groups_per_outlined_chunk = std::size_t{0u}}),
        strategy);
  };
}

VolumeCoefficients extract_volume_coefficients(const shaders::ShaderData &sd) noexcept {
  const bool spectral =
      sd.spectral_active() && sd.spectral_extinction.has_value() &&
      sd.spectral_scatter.has_value() &&
      sd.spectral_emission_background.has_value();
  auto result = VolumeCoefficients::zero(spectral ? sd.spectrum : nullptr);
  result.has_extinction = (sd.flag & shaders::shader_data_extinction) != 0u;
  result.has_emission = (sd.flag & shaders::shader_data_emission) != 0u;
  result.has_scatter = (sd.flag & shaders::shader_data_scatter) != 0u;
  $if(result.has_extinction) {
    result.sigma_t = sd.closure_transparent_extinction;
    if (spectral) {
      *result.spectral_sigma_t = clamp_nonnegative(*sd.spectral_extinction);
    }
  };
  $if(result.has_emission) {
    result.emission = sd.closure_emission_background;
    if (spectral) {
      *result.spectral_emission =
          clamp_nonnegative(*sd.spectral_emission_background);
    }
  };
  if (sd.closure != nullptr) {
    $if(result.has_scatter) {
      UInt i = 0u;
      $while(i < sd.closure->count()) {
        const auto phase = sd.closure->volume_common(i);
        $if((phase.type >= static_cast<unsigned>(abi::CLOSURE_VOLUME_ID)) &
            (phase.type <= static_cast<unsigned>(abi::CLOSURE_VOLUME_DRAINE_ID))) {
          result.sigma_s += phase.weight;
        };
        i += 1u;
      };
      if (spectral) {
        *result.spectral_sigma_s = clamp_nonnegative(*sd.spectral_scatter);
      }
    };
  }
  if (spectral) {
    $if(result.has_scatter) {
      *result.spectral_sigma_t =
          spec_max(*result.spectral_sigma_t, *result.spectral_sigma_s);
    };
  }
  return result;
}

VolumeCoefficients evaluate_volume_coefficients(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    const UInt &object, const UInt &shader, shaders::ShaderData &sd,
    const shaders::PathState &state, bool shadow, std::uint32_t node_feature_mask) noexcept {
  sd.closure->set_left(0u);
  sd.closure_transparent_extinction = make_float3(0.0f);
  sd.closure_emission_background = make_float3(0.0f);
  const bool spectral =
      sd.spectral_active() && sd.spectral_extinction.has_value() &&
      sd.spectral_emission_background.has_value();
  if (spectral) {
    const auto zero_s = sd.spectrum->zero();
    *sd.spectral_extinction = zero_s;
    *sd.spectral_emission_background = zero_s;
    if (sd.spectral_scatter.has_value()) {
      *sd.spectral_scatter = zero_s;
    }
  }
  $if(shader != ~0u) {
    evaluate_volume_shader(scene, parameters, object, shader, sd, state, shadow, node_feature_mask);
  };
  auto result = VolumeCoefficients::zero(spectral ? sd.spectrum : nullptr);
  result.sigma_t = sd.closure_transparent_extinction;
  result.emission = sd.closure_emission_background;
  if (spectral) {
    *result.spectral_sigma_t = clamp_nonnegative(*sd.spectral_extinction);
    *result.spectral_emission = clamp_nonnegative(*sd.spectral_emission_background);
  }
  return result;
}

} // namespace psycles::render::detail
