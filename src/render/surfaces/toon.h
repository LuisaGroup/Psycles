/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "bsdf.h"

namespace psycles::luisa_backend::cycles_svm::detail {

void toon_setup(ShaderData &shader_data, luisa::compute::Expr<std::uint32_t> index,
                luisa::compute::Expr<std::uint32_t> type,
                luisa::compute::Expr<luisa::float3> normal,
                luisa::compute::Expr<float> size_input,
                luisa::compute::Expr<float> smooth_input) noexcept;

[[nodiscard]] BsdfEvaluation
bsdf_diffuse_toon_eval(const ToonClosure &closure,
                       luisa::compute::Expr<luisa::float3> wi,
                       luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfSample
bsdf_diffuse_toon_sample(const ToonClosure &closure,
                         luisa::compute::Expr<luisa::float3> Ng,
                         luisa::compute::Expr<luisa::float3> wi,
                         luisa::compute::Expr<luisa::float2> random) noexcept;

[[nodiscard]] BsdfEvaluation
bsdf_glossy_toon_eval(const ToonClosure &closure,
                      luisa::compute::Expr<luisa::float3> wi,
                      luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfSample
bsdf_glossy_toon_sample(const ToonClosure &closure,
                        luisa::compute::Expr<luisa::float3> Ng,
                        luisa::compute::Expr<luisa::float3> wi,
                        luisa::compute::Expr<luisa::float2> random) noexcept;

} // namespace psycles::luisa_backend::cycles_svm::detail
