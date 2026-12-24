/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "bsdf.h"
#include "../shaders/context/evaluation.h"

namespace psycles::luisa_backend::cycles_svm::detail {

/* Cycles 5.2.1 standalone Microfiber Sheen and Ashikhmin Velvet cases. The
 * cursor consumes exactly one SVMNodeSimpleBsdfData record. */
void node_sheen(const KernelGlobals &kernel_globals, Cursor &cursor,
                Stack &stack, luisa::compute::Expr<std::uint32_t> type,
                luisa::compute::Expr<luisa::float3> closure_weight,
                luisa::compute::Expr<float> mix_weight,
                ShaderData &shader_data) noexcept;

// The caller owns allocation and visibility. Both graph languages use
// the same lookup, invalidation, weight and flag transitions.
void sheen_setup(const KernelGlobals &kernel_globals, ShaderData &shader_data,
                 luisa::compute::Expr<std::uint32_t> index,
                 luisa::compute::Expr<luisa::float3> normal,
                 luisa::compute::Expr<float> roughness) noexcept;

void velvet_setup(ShaderData &shader_data, luisa::compute::Expr<std::uint32_t> index,
                  luisa::compute::Expr<luisa::float3> normal,
                  luisa::compute::Expr<float> roughness) noexcept;

/* Return the attenuation seen by the substrate. In OpenPBR the fuzz
 * tint only colors the reflected lobe, not this attenuation. */
[[nodiscard]] luisa::compute::Float3
principled_sheen_setup(const KernelGlobals &kernel_globals,
                       ShaderData &shader_data, const PathState &path_state,
                       luisa::compute::Expr<luisa::float3> input_weight,
                       luisa::compute::Expr<luisa::float3> normal,
                       luisa::compute::Expr<float> roughness,
                       luisa::compute::Expr<bool> open_pbr_fuzz,
                       luisa::compute::Expr<luisa::float3> untinted_weight) noexcept;

[[nodiscard]] BsdfEvaluation
bsdf_sheen_eval(const SheenClosure &closure,
                luisa::compute::Expr<luisa::float3> wi,
                luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfSample
bsdf_sheen_sample(const SheenClosure &closure,
                  luisa::compute::Expr<luisa::float3> Ng,
                  luisa::compute::Expr<luisa::float3> wi,
                  luisa::compute::Expr<luisa::float2> random) noexcept;

[[nodiscard]] BsdfEvaluation
bsdf_ashikhmin_velvet_eval(const VelvetClosure &closure,
                           luisa::compute::Expr<luisa::float3> wi,
                           luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfSample
bsdf_ashikhmin_velvet_sample(
    const VelvetClosure &closure, luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float2> random) noexcept;

} // namespace psycles::luisa_backend::cycles_svm::detail
