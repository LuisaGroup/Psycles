/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::shaders::detail {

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

} // namespace psycles::render::shaders::detail
