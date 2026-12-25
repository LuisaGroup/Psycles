/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "bsdf.h"

namespace psycles::render::shaders::detail {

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

} // namespace psycles::render::shaders::detail
