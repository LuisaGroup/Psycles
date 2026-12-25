/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "sheen.h"

#include "allocation.h"

#include <psycles/render/path_flags.h>
#include <psycles/core/constants.h>
#include <psycles/render/shaders/closures/bsdf_tables.h>
#include <psycles/render/shaders/closures/closure.h>
#include <psycles/core/device/directions.h>
#include <psycles/core/device/vector_math.h>

#include <luisa/dsl/sugar.h>

namespace psycles::render::shaders::detail {

using namespace luisa::compute;
using namespace compiler::svm;
namespace table_detail = ::psycles::render::detail;

namespace {

using core::vector_math::average;

struct SheenSetupResult {
  SheenParam param;
  Float albedo;
  Bool invalid;
};

[[nodiscard]] SheenSetupResult
sheen_setup_result(const KernelGlobals &kernel_globals,
                   const ShaderData &shader_data,
                   Expr<luisa::float3> normal,
                   Expr<float> roughness) noexcept {
  const auto canonical_roughness = clamp(roughness, 1.0e-3f, 1.0f);
  const auto basis = core::sampling::make_orthonormals_safe_tangent(
      normal, shader_data.wi);
  const auto cosine = dot(normal, shader_data.wi);
  const auto transform_a = table_detail::sample_lut_2d(
      kernel_globals, cosine, canonical_roughness,
      UInt{shaders::closure::bsdf_lut::sheen_ltc_offset}, 32u, 32u);
  const auto transform_b = table_detail::sample_lut_2d(
      kernel_globals, cosine, canonical_roughness,
      UInt{shaders::closure::bsdf_lut::sheen_ltc_offset + 32u * 32u}, 32u, 32u);
  const auto albedo = table_detail::sample_lut_2d(
      kernel_globals, cosine, canonical_roughness,
      UInt{shaders::closure::bsdf_lut::sheen_ltc_offset + 2u * 32u * 32u}, 32u, 32u);
  return {
      .param = {.roughness = canonical_roughness,
                .transform_a = transform_a,
                .transform_b = transform_b,
                .T = basis.tangent,
                .B = basis.bitangent},
      .albedo = albedo,
      /* Preserve Cycles' comparison form. With a malformed NaN table entry,
       * neither less-than predicate fires; changing this to >= would define a
       * different state transition. Scene tables themselves are finite. */
      .invalid = (abs(transform_a) < 1.0e-5f) | (albedo < 1.0e-5f)};
}

} // namespace

void sheen_setup(const KernelGlobals &kernel_globals, ShaderData &shader_data,
                 Expr<std::uint32_t> index, Expr<luisa::float3> normal,
                 Expr<float> roughness) noexcept {
  auto &pool = *shader_data.closure;
  pool.set_normal(index, normal);
  const auto setup =
      sheen_setup_result(kernel_globals, shader_data, normal, roughness);
  pool.set_type(index,
                static_cast<std::uint32_t>(CLOSURE_BSDF_SHEEN_ID));
  pool.set_sheen_param(index, setup.param);
  $if(setup.invalid) {
    pool.set_type(index,
                  static_cast<std::uint32_t>(CLOSURE_NONE_ID));
    pool.set_sample_weight(index, 0.0f);
  }
  $else {
    const auto common = pool.common(index);
    pool.set_weight(index, common.weight * setup.albedo);
    pool.set_sample_weight(index,
                           common.sample_weight * setup.albedo);
    shader_data.flag |= shader_data_bsdf | shader_data_bsdf_has_eval;
  };
}

void velvet_setup(ShaderData &shader_data, Expr<std::uint32_t> index,
                  Expr<luisa::float3> normal, Expr<float> roughness) noexcept {
  auto &pool = *shader_data.closure;
  pool.set_normal(index, normal);
  const auto canonical_sigma = max(roughness, 0.01f);
  pool.set_velvet_param(
      index,
      {.sigma = roughness,
       .invsigma2 = 1.0f / (canonical_sigma * canonical_sigma)});
  pool.set_type(
      index,
      static_cast<std::uint32_t>(CLOSURE_BSDF_ASHIKHMIN_VELVET_ID));
  shader_data.flag |= shader_data_bsdf | shader_data_bsdf_has_eval;
}

Float3 principled_sheen_setup(const KernelGlobals &kernel_globals,
                              ShaderData &shader_data,
                              const PathState &path_state,
                              Expr<luisa::float3> input_weight,
                              Expr<luisa::float3> normal,
                              Expr<float> roughness,
                              Expr<bool> open_pbr_fuzz,
                              Expr<luisa::float3> untinted_weight) noexcept {
  const Float3 weight = max(input_weight, make_float3(0.0f));
  const Float sample_weight = abs(average(weight));
  const Bool survives_cutoff =
      ((sample_weight >= CLOSURE_WEIGHT_CUTOFF) |
       ((shader_data.flag & shader_data_is_volume_shader_eval) != 0u)) &
      (sample_weight > 0.0f);
  const Bool emission_path = (path_state.flag & path_flag::emission) != 0u;

  ClosurePool::Allocation allocated{.index = 0u, .valid = false};
  Bool setup_active = false;
  $if(emission_path) { setup_active = survives_cutoff; }
  $else {
    allocated = bsdf_allocate(shader_data, weight);
    setup_active = allocated.valid;
  };

  Float3 layer_albedo = make_float3(0.0f);
  // Even black OpenPBR fuzz intercepts light. Evaluate its directional
  // albedo without manufacturing a zero-weight reflection closure.
  $if(setup_active | open_pbr_fuzz) {
    const auto setup =
        sheen_setup_result(kernel_globals, shader_data, normal, roughness);

    if (shader_data.closure != nullptr) {
      auto &pool = *shader_data.closure;
      $if(allocated.valid) {
        pool.set_normal(allocated.index, normal);
        pool.set_sheen_param(allocated.index, setup.param);
      };
    }

    $if(setup.invalid) {
      if (shader_data.closure != nullptr) {
        $if(allocated.valid) {
          /* bsdf_alloc already wrote CLOSURE_NONE. Sheen setup clears only the
           * sample weight and leaves the consumed common slot observable. */
          shader_data.closure->set_sample_weight(allocated.index, 0.0f);
        };
      }
    }
    $else {
      layer_albedo = select(weight, untinted_weight, open_pbr_fuzz) * setup.albedo;
      if (shader_data.closure != nullptr) {
        auto &pool = *shader_data.closure;
        $if(allocated.valid) {
          pool.set_type(allocated.index,
                        static_cast<std::uint32_t>(CLOSURE_BSDF_SHEEN_ID));
          pool.set_weight(allocated.index, weight * setup.albedo);
          pool.set_sample_weight(allocated.index,
                                 sample_weight * setup.albedo);
        };
      }
      $if(setup_active) {
        shader_data.flag |= shader_data_bsdf | shader_data_bsdf_has_eval;
      };
    };
  };
  return layer_albedo;
}

} // namespace psycles::render::shaders::detail
