/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/render/shaders/closures/parameters.h>

namespace psycles::render::shaders::closure {

[[nodiscard]] luisa::compute::Float oren_nayar_g(luisa::compute::Expr<float> cosine) noexcept;

[[nodiscard]] OrenNayarParam
oren_nayar_param(luisa::compute::Expr<luisa::float3> color,
                 luisa::compute::Expr<float> normal_view,
                 luisa::compute::Expr<float> roughness) noexcept;

} // namespace psycles::render::shaders::closure
