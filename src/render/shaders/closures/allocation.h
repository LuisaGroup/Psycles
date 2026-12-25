/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::shaders::detail {

[[nodiscard]] ClosurePool::Allocation
bsdf_allocate(ShaderData &shader_data,
              luisa::compute::Expr<luisa::float3> input_weight) noexcept;

[[nodiscard]] ClosurePool::Allocation bsdf_allocate_typed(
    ShaderData &shader_data,
    luisa::compute::Expr<luisa::float3> input_weight,
    luisa::compute::Expr<std::uint32_t> closure_type,
    luisa::compute::Expr<luisa::float3> normal) noexcept;

} // namespace psycles::render::shaders::detail
