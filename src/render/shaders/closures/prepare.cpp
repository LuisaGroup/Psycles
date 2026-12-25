/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "prepare.h"

#include <luisa/dsl/sugar.h>

namespace psycles::render::shaders::closure {

using namespace luisa::compute;
using surfaces::closure_cases;
using surfaces::closure_enabled;

void blur(ChiangHairClosure &closure,
          Expr<float> roughness) noexcept {
  closure.param.v = max(roughness, closure.param.v);
  closure.param.s = max(roughness, closure.param.s);
  closure.param.m0_roughness = max(roughness, closure.param.m0_roughness);
}

void blur(HuangHairClosure &closure,
          Expr<float> roughness) noexcept {
  closure.param.roughness = max(roughness, closure.param.roughness);
}

void blur(ClosurePool &pool, Expr<std::uint32_t> closure_index,
          Expr<float> roughness, surfaces::ClosureTypeMask closure_types) noexcept {
  const auto common = pool.common(closure_index);
  $switch(common.type) {
    closure_cases(closure_types,
                  {type_microfacet_ggx,
                   type_microfacet_ggx_refraction,
                   type_microfacet_ggx_glass,
                   type_thin_glass_transmission,
                   type_microfacet_beckmann,
                   type_microfacet_beckmann_refraction,
                   type_microfacet_beckmann_glass},
                  [&] {
                    pool.blur_microfacet_roughness(closure_index, roughness);
                  });

    if (closure_enabled(closure_types, type_ashikhmin_shirley)) {
      $case(type_ashikhmin_shirley) {
        pool.blur_microfacet_roughness(closure_index, roughness);
      };
    }
    if (closure_enabled(closure_types, type_hair_chiang)) {
      $case(type_hair_chiang) {
        auto closure = pool.chiang_hair(closure_index);
        blur(closure, roughness);
        pool.set_chiang_hair_param(closure_index, closure.param);
      };
    }
    if (closure_enabled(closure_types, type_hair_huang)) {
      $case(type_hair_huang) {
        auto closure = pool.huang_hair(closure_index);
        blur(closure, roughness);
        pool.set_huang_hair(closure_index, closure.param, closure.extra);
      };
    }
    $default{};
  };
}

void initialize(
    ClosurePool &pool, Expr<std::uint32_t> path_visibility,
    Expr<std::uint32_t> path_flag) noexcept {
  const auto stores_closures =
      ((path_visibility & path_ray_visibility_shadow) == 0u) &
      ((path_flag & (path_ray_terminate | path_ray_emission)) == 0u);
  pool.set_left(select(
      0u, static_cast<std::uint32_t>(pool.capacity()), stores_closures));
}

void prepare(
    ShaderData &shader_data, Expr<float> blur_roughness,
    surfaces::ClosureTypeMask closure_types) noexcept {
  $if(blur_roughness > 0.0f) {
    auto &pool = *shader_data.closure;
    if (pool.capacity() <= 1u) {
      $if(pool.count() != 0u) {
        const auto t = pool.closure_type(0u);
        $if(is_bsdf(t)) {
          blur(pool, 0u, blur_roughness, closure_types);
        };
      };
    } else {
      UInt index = 0u;
      $while(index < pool.count()) {
        const auto t = pool.closure_type(index);
        $if(is_bsdf(t)) {
          blur(pool, index, blur_roughness, closure_types);
        };
        index += 1u;
      };
    }
    shader_data.flag |= select(
        0u, shader_data_bsdf_has_eval,
        blur_roughness * blur_roughness >
            microfacet_singular_alpha_product);
  };
}

Float3 apply_holdout(ShaderData &sd) noexcept {
  namespace abi = compiler::svm;
  Float3 weight = make_float3(0.0f);
  $if((sd.object_flag & unsigned(abi::SD_OBJECT_HOLDOUT_MASK)) != 0u) {
    $if(((sd.flag & unsigned(abi::SD_TRANSPARENT)) != 0u) &
        ((sd.flag & unsigned(abi::SD_HAS_ONLY_VOLUME)) == 0u)) {
      weight = make_float3(1.0f) - sd.closure_transparent_extinction;
      if (sd.closure != nullptr) {
        UInt index = 0u;
        $while(index < sd.closure->count()) {
          $if(sd.closure->common(index).type != unsigned(abi::CLOSURE_BSDF_TRANSPARENT_ID)) {
            sd.closure->set_type(index, unsigned(abi::NBUILTIN_CLOSURES));
          };
          index += 1u;
        };
      }
      // Keep the original integer subtraction, not a set-difference rewrite.
      // Cycles 5.2.1 SD_CLOSURE_FLAGS does not include SD_TRANSPARENT.
      sd.flag &= ~unsigned(abi::SD_CLOSURE_FLAGS - (abi::SD_TRANSPARENT | abi::SD_BSDF));
    }
    $else { weight = make_float3(1.0f); };
  }
  $else {
    if (sd.closure != nullptr) {
      UInt index = 0u;
      $while(index < sd.closure->count()) {
        const auto sc = sd.closure->common(index);
        $if(sc.type == unsigned(abi::CLOSURE_HOLDOUT_ID)) { weight += sc.weight; };
        index += 1u;
      };
    }
  };
  return weight;
}

} // namespace psycles::render::shaders::closure
