/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "../../surfaces/dispatch.h"

#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::shaders::closure {

[[nodiscard]] constexpr surfaces::ClosureTypeMask types_for_kernel_features(
    std::uint32_t kernel_features) noexcept {
  auto result = surfaces::all_closure_types;
  // Direct projection of Cycles features.h: __HAIR__ encloses every hair
  // consumer, __PRINCIPLED_HAIR__ further guards Chiang/Huang, and
  // __SUBSURFACE__ encloses all BSSRDF consumers.
  if ((kernel_features & kernel_feature_hair) == 0u) {
    result &= ~(surfaces::ClosureTypeMask{1u} << type_hair_reflection);
    result &= ~(surfaces::ClosureTypeMask{1u} << type_hair_transmission);
    result &= ~(surfaces::ClosureTypeMask{1u} << type_hair_chiang);
    result &= ~(surfaces::ClosureTypeMask{1u} << type_hair_huang);
  } else if ((kernel_features & kernel_feature_node_principled_hair) == 0u) {
    result &= ~(surfaces::ClosureTypeMask{1u} << type_hair_chiang);
    result &= ~(surfaces::ClosureTypeMask{1u} << type_hair_huang);
  }
  if ((kernel_features & kernel_feature_subsurface) == 0u) {
    result &= ~(surfaces::ClosureTypeMask{1u} << type_scattering_subsurface);
    result &= ~(surfaces::ClosureTypeMask{1u} << type_scattering_fresnel_exit);
    result &= ~(surfaces::ClosureTypeMask{1u} << type_bssrdf_burley);
    result &= ~(surfaces::ClosureTypeMask{1u} << type_bssrdf_random_walk);
    result &= ~(surfaces::ClosureTypeMask{1u} <<
                type_bssrdf_random_walk_legacy);
    result &= ~(surfaces::ClosureTypeMask{1u} <<
                type_bssrdf_random_walk_skin);
  }
  // A reachable Ray Portal producer contributes NODE_PORTAL to the scene
  // feature mask. Its absence proves this closure and its consumer cases
  // unreachable, including scenes that use ordinary Light Path nodes.
  if ((kernel_features & kernel_feature_node_portal) == 0u) {
    result &= ~(surfaces::ClosureTypeMask{1u} << type_ray_portal);
  }
  return result;
}

void blur(ChiangHairClosure &closure,
          luisa::compute::Expr<float> roughness) noexcept;

void blur(HuangHairClosure &closure,
          luisa::compute::Expr<float> roughness) noexcept;

void blur(ClosurePool &pool,
          luisa::compute::Expr<std::uint32_t> closure_index,
          luisa::compute::Expr<float> roughness,
          surfaces::ClosureTypeMask closure_types = surfaces::all_closure_types) noexcept;

/* Exact closure-capacity initialization at the start of Cycles 5.2.1
 * surface_shader_eval(). A terminating, emission-only, or shadow evaluation
 * starts with num_closure_left == 0; bsdf_transparent_setup may temporarily
 * reopen one slot only for a terminating path. */
void initialize(
    ClosurePool &pool,
    luisa::compute::Expr<std::uint32_t> path_visibility,
    luisa::compute::Expr<std::uint32_t> path_flag) noexcept;

/* Cycles 5.2.1 surface_shader_prepare_closures() enters the Filter Glossy
 * closure traversal only for the blur_pdf < 1 path. Surface geometry has
 * already projected that predicate to a strictly-positive blur roughness;
 * zero therefore means that the whole traversal must remain unreachable. */
void prepare(
    ShaderData &shader_data,
    luisa::compute::Expr<float> blur_roughness,
    surfaces::ClosureTypeMask closure_types = surfaces::all_closure_types) noexcept;

// Mutate the retained closure types and
// flags in place. Counts, payloads, emission and transparent extinction remain
// untouched. The integrator owns eligibility, the film write and termination.
[[nodiscard]] luisa::compute::Float3 apply_holdout(ShaderData &shader_data) noexcept;

} // namespace psycles::render::shaders::closure
