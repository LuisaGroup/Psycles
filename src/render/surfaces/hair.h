/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "bsdf.h"

namespace psycles::luisa_backend::cycles_svm::detail {

[[nodiscard]] BsdfEvaluation
bsdf_hair_reflection_eval(const HairClosure &closure,
                          luisa::compute::Expr<luisa::float3> wi,
                          luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfEvaluation
bsdf_hair_transmission_eval(const HairClosure &closure,
                            luisa::compute::Expr<luisa::float3> wi,
                            luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfSample bsdf_hair_reflection_sample(
    const HairClosure &closure, luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float2> random) noexcept;

[[nodiscard]] BsdfSample bsdf_hair_transmission_sample(
    const HairClosure &closure, luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float2> random) noexcept;

} // namespace psycles::luisa_backend::cycles_svm::detail
