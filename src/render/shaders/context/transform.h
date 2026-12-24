/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::shaders::detail {

[[nodiscard]] luisa::compute::Float4x4
transform_from_rows(luisa::compute::Expr<luisa::float4> x,
                    luisa::compute::Expr<luisa::float4> y,
                    luisa::compute::Expr<luisa::float4> z) noexcept;

// The compiler ABI stores three affine rows including translation.
// The Luisa matrix is column-major.
[[nodiscard]] luisa::compute::Float4x4 unpack_transform(
    const luisa::compute::Var<compiler::svm::PackedTransform> &transform) noexcept;

} // namespace psycles::render::shaders::detail
