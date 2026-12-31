/* SPDX-FileCopyrightText: 2011-2024 Blender Foundation
 * SPDX-License-Identifier: Apache-2.0 */

#include "path_shader.h"
#include "../../../shaders/phases/projection.h"
#include "../../../shaders/context/transform.h"
#include "../../../shaders/context/volume.h"

#include <psycles/render/path_flags.h>

#include <algorithm>
#include <limits>
#include <utility>

namespace psycles::render::detail {
namespace abi = compiler::svm;

void evaluate_volume_stack(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters, const VolumeStack &stack,
    shaders::ShaderData &sd, const shaders::PathState &state, bool shadow) noexcept {
  reset_volume_shader(sd, state);
  UInt i = 0u;
  $loop {
    const auto entry = stack.entry(i);
    const auto valid = entry.shader != ~0u;
    $if(valid) {
      evaluate_volume_shader(scene, parameters, entry.object, entry.shader, sd, state, shadow);
    };
    $if(!valid) { $break; };
    if (!shadow && sd.closure != nullptr) {
      $if(i > 0u) { sd.closure->merge_volume_closures(); };
    }
    i += 1u;
  };
}

Bool volume_is_homogeneous(
    const std::shared_ptr<SceneData> &scene, const VolumeStackEntry &entry) noexcept {
  const auto flags = (*scene->shader_runtime->kernel_shader_buffer)
      ->read(entry.shader & shaders::shader_mask).flags.cast<unsigned>();
  Bool homogeneous = (flags & static_cast<unsigned>(abi::SD_HETEROGENEOUS_VOLUME)) == 0u;
  $if(homogeneous & ((flags & static_cast<unsigned>(abi::SD_NEED_VOLUME_ATTRIBUTES)) != 0u) &
      (entry.object != shaders::object_none)) {
    homogeneous = (scene->shader_runtime->objects->object_flag_buffer->read(entry.object) &
                   static_cast<unsigned>(abi::SD_OBJECT_HAS_VOLUME_ATTRIBUTES)) == 0u;
  };
  return homogeneous;
}

PathVolumeShader::PathVolumeShader(
    std::shared_ptr<SceneData> scene,
    const Var<RenderKernelParameters> &parameters,
    Float3 origin, Float3 direction, Float minimum, Float time, UInt object,
    const shaders::PathState &state, UInt lcg_state, bool shadow,
    bool coefficients_only,
    const SpectrumInstance *spectrum,
    std::optional<SampledWavelengths> wavelengths,
    std::uint32_t closure_capacity) noexcept
    : _scene{std::move(scene)}, _parameters{parameters},
      _closures{shadow || coefficients_only ? 0u :
                    std::min(closure_capacity, _scene->shader_runtime->compilation.max_closures)},
      _sd{setup_volume_shader_data(
          origin, direction, minimum, time, object, &_closures)},
      _state{state}, _shadow{shadow} {
  _sd.flag = shaders::shader_data_is_volume_shader_eval;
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

VolumeCoefficients PathVolumeShader::evaluate(
    const VolumeStack &stack, Float3 position, VolumePhaseSet *phases) const noexcept {
  _sd.P = position;
  evaluate_volume_stack(_scene, _parameters, stack, _sd, _state, _shadow);
  if (phases != nullptr) { shaders::phase::project(*phases, _closures); }
  return extract_volume_coefficients(_sd);
}

VolumeCoefficients PathVolumeShader::evaluate_entry(
    const VolumeStackEntry &entry, Float3 position, std::uint32_t mask) const noexcept {
  _sd.P = position;
  return evaluate_volume_coefficients(
      _scene, _parameters, entry.object, entry.shader, _sd, _state, _shadow, mask);
}

UInt PathVolumeShader::shader_flags(const VolumeStackEntry &entry) const noexcept {
  return (*_scene->shader_runtime->kernel_shader_buffer)->read(entry.shader & shaders::shader_mask)
      .flags.cast<unsigned>();
}

Float PathVolumeShader::object_density(const VolumeStackEntry &entry) const noexcept {
  Float density = 1.0f;
  $if(entry.object != shaders::object_none) {
    density = _scene->shader_runtime->objects->read_object(entry.object).volume_density;
  };
  return density;
}

luisa::compute::Float4x4 PathVolumeShader::object_transform(
    const VolumeStackEntry &entry, bool inverse) const noexcept {
  luisa::compute::Float4x4 result = make_float4x4(1.0f);
  $if(entry.object != shaders::object_none) {
    const auto object = _scene->shader_runtime->objects->read_object(entry.object);
    const auto t = inverse ? object.itfm : object.tfm;
    result = shaders::detail::unpack_transform(t);
  };
  return result;
}

Bool PathVolumeShader::camera_ray() const noexcept {
  return (_state.visibility & static_cast<unsigned>(abi::PATH_RAY_VISIBILITY_CAMERA)) != 0u;
}

Bool PathVolumeShader::homogeneous(const VolumeStackEntry &entry) const noexcept {
  return volume_is_homogeneous(_scene, entry);
}
} // namespace psycles::render::detail
