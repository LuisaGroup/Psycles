/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::shaders::detail {

// Color-only sources use the active illuminant decoder. A sampled source
// already includes strength and mixing, so never decode its RGB proxy.
void emission_setup(ShaderData &shader_data,
                    luisa::compute::Expr<luisa::float3> weight,
                    const SampledSpectrum *spec_weight = nullptr) noexcept;

void holdout_setup(ShaderData &shader_data,
                   luisa::compute::Expr<luisa::float3> weight) noexcept;

void diffuse_setup(ShaderData &shader_data,
                   luisa::compute::Expr<luisa::float3> normal,
                   luisa::compute::Expr<luisa::float3> weight) noexcept;

void oren_nayar_setup(ShaderData &shader_data,
                      luisa::compute::Expr<luisa::float3> normal,
                      luisa::compute::Expr<luisa::float3> weight,
                      luisa::compute::Expr<float> roughness,
                      luisa::compute::Expr<luisa::float3> color) noexcept;

void translucent_setup(ShaderData &shader_data,
                       luisa::compute::Expr<luisa::float3> normal,
                       luisa::compute::Expr<luisa::float3> weight) noexcept;

void transparent_setup(ShaderData &shader_data, const PathState &path_state,
                       luisa::compute::Expr<luisa::float3> weight) noexcept;

void toon_setup(ShaderData &shader_data, luisa::compute::Expr<std::uint32_t> index,
                luisa::compute::Expr<std::uint32_t> type,
                luisa::compute::Expr<luisa::float3> normal,
                luisa::compute::Expr<float> size_input,
                luisa::compute::Expr<float> smooth_input) noexcept;

} // namespace psycles::render::shaders::detail
