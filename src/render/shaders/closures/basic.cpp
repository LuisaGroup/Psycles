/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "basic.h"
#include "allocation.h"
#include <psycles/render/path_flags.h>
#include <psycles/render/shaders/closures/oren_nayar.h>

#include <psycles/core/constants.h>
#include <psycles/core/device/vector_math.h>

#include <optional>

#include <luisa/dsl/sugar.h>

namespace psycles::render::shaders::detail {

using namespace luisa::compute;
using namespace compiler::svm;

using core::vector_math::average;

void emission_setup(ShaderData &sd, Expr<luisa::float3> weight,
                    const SampledSpectrum *spec_weight) noexcept {
  std::optional<SampledSpectrum> decoded;
  if (spec_weight == nullptr && sd.spectral_emission_background &&
      sd.spectral_active()) {
    decoded.emplace(sd.spectrum->decode_illuminant_eval(weight, *sd.wavelengths));
    spec_weight = &*decoded;
  }
  const bool write_spec =
      spec_weight != nullptr && sd.spectral_emission_background.has_value();
  $if((sd.flag & shader_data_emission) != 0u) {
    sd.closure_emission_background += weight;
    if (write_spec) {
      *sd.spectral_emission_background += *spec_weight;
    }
  }
  $else {
    sd.flag |= shader_data_emission;
    sd.closure_emission_background = weight;
    if (write_spec) {
      *sd.spectral_emission_background = *spec_weight;
    }
  };
}

void holdout_setup(ShaderData &sd, Expr<luisa::float3> weight) noexcept {
  if (sd.closure != nullptr) {
    static_cast<void>(sd.closure->allocate(
        static_cast<unsigned>(CLOSURE_HOLDOUT_ID), weight));
  }
  // Allocation failure does not suppress the holdout flag.
  sd.flag |= static_cast<unsigned>(SD_HOLDOUT);
}

void diffuse_setup(ShaderData &shader_data, Expr<luisa::float3> normal,
                   Expr<luisa::float3> weight) noexcept {
  if (shader_data.closure == nullptr) {
    return;
  }
  const auto allocated = bsdf_allocate_typed(
      shader_data, weight, static_cast<std::uint32_t>(CLOSURE_BSDF_DIFFUSE_ID),
      normal);
  $if(allocated.valid) {
    shader_data.flag |= shader_data_bsdf | shader_data_bsdf_has_eval;
  };
}

void oren_nayar_setup(ShaderData &shader_data, Expr<luisa::float3> normal,
                      Expr<luisa::float3> weight, Expr<float> roughness,
                      Expr<luisa::float3> color) noexcept {
  if (shader_data.closure == nullptr) {
    return;
  }
  auto &pool = *shader_data.closure;
  const auto allocated = bsdf_allocate_typed(
      shader_data, weight,
      static_cast<std::uint32_t>(CLOSURE_BSDF_OREN_NAYAR_ID), normal);
  $if(allocated.valid) {
    pool.set_oren_nayar_param(
        allocated.index,
        closure::oren_nayar_param(color, dot(normal, shader_data.wi), roughness));
    shader_data.flag |= shader_data_bsdf | shader_data_bsdf_has_eval;
  };
}

void translucent_setup(ShaderData &shader_data, Expr<luisa::float3> normal,
                       Expr<luisa::float3> weight) noexcept {
  if (shader_data.closure == nullptr) {
    return;
  }
  const auto allocated = bsdf_allocate_typed(
      shader_data, weight,
      static_cast<std::uint32_t>(CLOSURE_BSDF_TRANSLUCENT_ID), normal);
  $if(allocated.valid) {
    shader_data.flag |= shader_data_bsdf | shader_data_bsdf_has_eval |
                        shader_data_bsdf_has_transmission;
  };
}

void transparent_setup(ShaderData &shader_data, const PathState &path_state,
                       Expr<luisa::float3> weight) noexcept {
  const Float sample_weight = abs(average(weight));
  $if(sample_weight >= CLOSURE_WEIGHT_CUTOFF) {
    shader_data.closure_transparent_extinction += weight;
    $if((shader_data.flag & shader_data_transparent) != 0u) {
      if (shader_data.closure != nullptr) {
        auto &pool = *shader_data.closure;
        $outline_when_with_name(pool.options().outline_transparent_merge,
                                "svm_transparent_merge") {
          UInt index = 0u;
          Bool found = false;
          $while((index < pool.count()) & !found) {
            const auto closure = pool.common(index);
            $if(closure.type ==
                static_cast<std::uint32_t>(CLOSURE_BSDF_TRANSPARENT_ID)) {
              pool.add_weight(index, weight);
              pool.add_sample_weight(index, sample_weight);
              found = true;
            };
            index += 1u;
          };
        };
      }
    }
    $else {
      shader_data.flag |= shader_data_bsdf | shader_data_transparent;
      if (shader_data.closure != nullptr) {
        auto &pool = *shader_data.closure;
        const Bool terminating = (path_state.flag & path_flag::terminate) != 0u;
        $if(terminating) { pool.set_left(1u); };
        const auto allocated = pool.allocate(
            static_cast<std::uint32_t>(CLOSURE_BSDF_TRANSPARENT_ID), weight);
        $if(allocated.valid) {
          pool.set_sample_weight_and_normal(allocated.index, sample_weight,
                                            shader_data.N);
        }
        $elif(terminating) { pool.set_left(0u); };
      }
    };
  };
}

void toon_setup(ShaderData &shader_data, Expr<std::uint32_t> index,
                Expr<std::uint32_t> type, Expr<luisa::float3> normal,
                Expr<float> size_input, Expr<float> smooth_input) noexcept {
  auto &pool = *shader_data.closure;
  const auto size = clamp(size_input, 1.0e-5f, 1.0f) * core::half_pi;
  const auto smooth = clamp(smooth_input, 0.0f, 1.0f) * core::half_pi;
  pool.set_normal(index, normal);
  pool.set_toon_param(index, {.size = size, .smooth = smooth});
  pool.set_type(index, type);
  shader_data.flag |= shader_data_bsdf | shader_data_bsdf_has_eval;
}

} // namespace psycles::render::shaders::detail
