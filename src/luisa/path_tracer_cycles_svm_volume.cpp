/* SPDX-FileCopyrightText: 2011-2024 Blender Foundation
 * SPDX-License-Identifier: Apache-2.0 */

#include "path_tracer_cycles_svm_volume.h"
#include "path_tracer_cycles_svm_kernel_globals.h"
#include "cycles_svm_internal.h"

#include <psycles/luisa/cycles_svm_translator.h>

#include <algorithm>

namespace psycles::luisa_backend::detail {
namespace svm = cycles_svm;
namespace abi = compiler::cycles_svm;

svm::ShaderData setup_cycles_svm_volume_shader_data(
    Float3 origin, Float3 direction, Float minimum, Float time, UInt object,
    svm::ClosurePool *closures) noexcept {
  const auto identity = make_float4x4(1.0f);
  const auto zero = make_float3(0.0f);
  svm::ShaderData sd{
      origin + direction * minimum, -direction, -direction, -direction,
      static_cast<unsigned>(abi::PRIMITIVE_VOLUME), ~0u, 0u, 0u,
      svm::primitive_none, 0.0f, 0.0f, object, time, 0.0f, 0.0f, 0.0f,
      0.0f, 0.0f, 0.0f, 0.0f, zero, zero, identity, identity, 0u, closures};
  sd.ray_P = origin;
  return sd;
}

Bool evaluate_cycles_svm_volume_entry(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    const VolumeStackEntry &entry, svm::ShaderData &sd,
    const svm::PathState &state, bool shadow, std::uint32_t node_feature_mask) noexcept {
  const auto valid = entry.shader != ~0u;
  $if(valid) {
    sd.object = entry.object;
    sd.shader = entry.shader;
    sd.flag &= ~static_cast<unsigned>(abi::SD_SHADER_FLAGS);
    sd.flag |= (*scene->cycles_svm->kernel_shader_buffer)
                   ->read(sd.shader & svm::shader_mask).flags.cast<unsigned>();
    sd.object_flag &= ~static_cast<unsigned>(abi::SD_OBJECT_FLAGS);
    Bool visible = true;
    $if(sd.object != svm::object_none) {
      sd.object_flag |= scene->cycles_svm->objects->object_flag_buffer->read(sd.object);
      if (shadow) {
        const auto object = scene->cycles_svm->objects->object_buffer->read(sd.object);
        visible = (object.visibility & state.visibility) != 0u;
      }
    };
    $if(visible) {
      const auto identity = make_float4x4(1.0f);
      luisa::compute::Float4x4 object_to_world = identity, world_to_object = identity;
      $if(sd.object != svm::object_none) {
        const auto object = scene->cycles_svm->objects->object_buffer->read(sd.object);
        const auto unpack = [](Var<abi::PackedTransform> t) {
          return svm::detail::transform_from_rows(
              make_float4(t.x.x, t.x.y, t.x.z, t.x.w),
              make_float4(t.y.x, t.y.y, t.y.z, t.y.w),
              make_float4(t.z.x, t.z.y, t.z.z, t.z.w));
        };
        // Static admitted object image; invisible shadow entries return
        // before transform setup, exactly as volume_shader_eval_entry.
        object_to_world = unpack(object.tfm);
        world_to_object = unpack(object.itfm);
      };
      const PathCyclesSvmKernelGlobals kg{
          scene,
          parameters,
          scene->camera.projection,
          true,
          true,
          PathCyclesSvmShaderDomain::all_shaders,
          {},
          false,
          nullptr,
          nullptr,
          sd.spectral_active() ? sd.spectrum : nullptr};
      const svm::TransformState transforms{
          parameters.camera_transform, parameters.camera_inverse_transform,
          object_to_world, world_to_object};
      const auto usage = scene->cycles_svm->compilation.table.usage_for(
          abi::SHADER_TYPE_VOLUME);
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
                  .shader_type = abi::SHADER_TYPE_VOLUME,
                  .kernel_features = scene->cycles_svm->kernel_features,
                  .node_feature_mask = node_feature_mask,
                  .node_types_used = usage.node_types_used,
                  .transform_state = transforms,
                  .shader_data = sd,
                  .path_state = state,
                  .stack_size = std::max<std::size_t>(1u, usage.peak_stack_usage),
                  .noise_usage = usage.noise_usage,
                  .max_groups_per_outlined_chunk = std::size_t{0u}}),
          cpu_backend ? svm::SvmBackendStrategy::direct_jit
                      : svm::SvmBackendStrategy::auto_select);
    };
  };
  return valid;
}

void evaluate_cycles_svm_volume_stack(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<RenderKernelParameters> &parameters, const VolumeStack &stack,
    svm::ShaderData &sd, const svm::PathState &state, bool shadow) noexcept {
  if (sd.closure != nullptr) {
    sd.closure->reset();
    $if(((state.visibility & svm::path_ray_visibility_shadow) != 0u) |
        ((state.flag & (svm::path_ray_terminate | svm::path_ray_emission)) != 0u)) {
      sd.closure->set_left(0u);
    };
  }
  sd.flag = svm::shader_data_is_volume_shader_eval |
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
  UInt i = 0u;
  $loop {
    const auto entry = stack.entry(i);
    $if(!evaluate_cycles_svm_volume_entry(scene, parameters, entry, sd, state, shadow)) {
      $break;
    };
    if (!shadow && sd.closure != nullptr) {
      $if(i > 0u) { sd.closure->merge_volume_closures(); };
    }
    i += 1u;
  };
}

VolumeCoefficients cycles_svm_volume_coefficients(const svm::ShaderData &sd) noexcept {
  const bool spectral =
      sd.spectral_active() && sd.spectral_extinction.has_value() &&
      sd.spectral_scatter.has_value() &&
      sd.spectral_emission_background.has_value();
  auto result = VolumeCoefficients::zero(spectral ? sd.spectrum : nullptr);
  result.has_extinction = (sd.flag & svm::shader_data_extinction) != 0u;
  result.has_emission = (sd.flag & svm::shader_data_emission) != 0u;
  result.has_scatter = (sd.flag & svm::shader_data_scatter) != 0u;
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
Bool cycles_svm_volume_is_homogeneous(
    const std::shared_ptr<LuisaSceneData> &scene, const VolumeStackEntry &entry) noexcept {
  const auto flags = (*scene->cycles_svm->kernel_shader_buffer)
      ->read(entry.shader & svm::shader_mask).flags.cast<unsigned>();
  Bool homogeneous = (flags & static_cast<unsigned>(abi::SD_HETEROGENEOUS_VOLUME)) == 0u;
  $if(homogeneous & ((flags & static_cast<unsigned>(abi::SD_NEED_VOLUME_ATTRIBUTES)) != 0u) &
      (entry.object != svm::object_none)) {
    homogeneous = (scene->cycles_svm->objects->object_flag_buffer->read(entry.object) &
                   static_cast<unsigned>(abi::SD_OBJECT_HAS_VOLUME_ATTRIBUTES)) == 0u;
  };
  return homogeneous;
}

PathCyclesSvmVolumeShader::PathCyclesSvmVolumeShader(
    std::shared_ptr<LuisaSceneData> scene,
    const Var<RenderKernelParameters> &parameters,
    Float3 origin, Float3 direction, Float minimum, Float time, UInt object,
    const svm::PathState &state, UInt lcg_state, bool shadow,
    bool coefficients_only,
    const SpectrumInstance *spectrum,
    std::optional<SampledWavelengths> wavelengths,
    std::uint32_t closure_capacity) noexcept
    : _scene{std::move(scene)}, _parameters{parameters},
      _closures{shadow || coefficients_only ? 0u :
                    std::min(closure_capacity, _scene->cycles_svm->compilation.max_closures)},
      _sd{setup_cycles_svm_volume_shader_data(
          origin, direction, minimum, time, object, &_closures)},
      _state{state}, _shadow{shadow} {
  _sd.flag = svm::shader_data_is_volume_shader_eval;
  _sd.lcg_state = lcg_state;
  _sd.spectrum = spectrum;
  _sd.wavelengths = std::move(wavelengths);
  if (_sd.spectral_active()) {
    const auto zero_s = spectrum->zero();
    _sd.spectral_extinction.emplace(zero_s);
    _sd.spectral_scatter.emplace(zero_s);
    _sd.spectral_emission_background.emplace(zero_s);
  }
}

VolumeCoefficients PathCyclesSvmVolumeShader::evaluate(
    const VolumeStack &stack, Float3 position, VolumePhaseSet *phases) const noexcept {
  _sd.P = position;
  evaluate_cycles_svm_volume_stack(_scene, _parameters, stack, _sd, _state, _shadow);
  if (phases != nullptr) { phases->copy_from(_closures); }
  return cycles_svm_volume_coefficients(_sd);
}

VolumeCoefficients PathCyclesSvmVolumeShader::evaluate_entry(
    const VolumeStackEntry &entry, Float3 position, std::uint32_t mask) const noexcept {
  _sd.P = position;
  _sd.closure->set_left(0u);
  _sd.closure_transparent_extinction = make_float3(0.0f);
  _sd.closure_emission_background = make_float3(0.0f);
  const bool spectral =
      _sd.spectral_active() && _sd.spectral_extinction.has_value() &&
      _sd.spectral_emission_background.has_value();
  if (spectral) {
    const auto zero_s = _sd.spectrum->zero();
    *_sd.spectral_extinction = zero_s;
    *_sd.spectral_emission_background = zero_s;
    if (_sd.spectral_scatter.has_value()) {
      *_sd.spectral_scatter = zero_s;
    }
  }
  static_cast<void>(evaluate_cycles_svm_volume_entry(
      _scene, _parameters, entry, _sd, _state, _shadow, mask));
  auto result = VolumeCoefficients::zero(spectral ? _sd.spectrum : nullptr);
  result.sigma_t = _sd.closure_transparent_extinction;
  result.emission = _sd.closure_emission_background;
  if (spectral) {
    *result.spectral_sigma_t = clamp_nonnegative(*_sd.spectral_extinction);
    *result.spectral_emission = clamp_nonnegative(*_sd.spectral_emission_background);
  }
  return result;
}

UInt PathCyclesSvmVolumeShader::shader_flags(const VolumeStackEntry &entry) const noexcept {
  return (*_scene->cycles_svm->kernel_shader_buffer)->read(entry.shader & svm::shader_mask)
      .flags.cast<unsigned>();
}

Float PathCyclesSvmVolumeShader::object_density(const VolumeStackEntry &entry) const noexcept {
  Float density = 1.0f;
  $if(entry.object != svm::object_none) {
    density = _scene->cycles_svm->objects->object_buffer->read(entry.object).volume_density;
  };
  return density;
}

luisa::compute::Float4x4 PathCyclesSvmVolumeShader::object_transform(
    const VolumeStackEntry &entry, bool inverse) const noexcept {
  luisa::compute::Float4x4 result = make_float4x4(1.0f);
  $if(entry.object != svm::object_none) {
    const auto object = _scene->cycles_svm->objects->object_buffer->read(entry.object);
    const auto t = inverse ? object.itfm : object.tfm;
    result = svm::detail::transform_from_rows(
        make_float4(t.x.x, t.x.y, t.x.z, t.x.w),
        make_float4(t.y.x, t.y.y, t.y.z, t.y.w),
        make_float4(t.z.x, t.z.y, t.z.z, t.z.w));
  };
  return result;
}

Bool PathCyclesSvmVolumeShader::camera_ray() const noexcept {
  return (_state.visibility & static_cast<unsigned>(abi::PATH_RAY_VISIBILITY_CAMERA)) != 0u;
}

Bool PathCyclesSvmVolumeShader::homogeneous(const VolumeStackEntry &entry) const noexcept {
  return cycles_svm_volume_is_homogeneous(_scene, entry);
}
} // namespace psycles::luisa_backend::detail
