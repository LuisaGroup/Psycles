/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "bsdf.h"

namespace psycles::render::shaders::bsdf {

[[nodiscard]] BsdfEvaluation
bsdf_hair_reflection_eval(const shaders::HairClosure &closure,
                          luisa::compute::Expr<luisa::float3> wi,
                          luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfEvaluation
bsdf_hair_transmission_eval(const shaders::HairClosure &closure,
                            luisa::compute::Expr<luisa::float3> wi,
                            luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfSample bsdf_hair_reflection_sample(
    const shaders::HairClosure &closure, luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float2> random) noexcept;

[[nodiscard]] BsdfSample bsdf_hair_transmission_sample(
    const shaders::HairClosure &closure, luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float2> random) noexcept;

} // namespace psycles::render::shaders::bsdf
