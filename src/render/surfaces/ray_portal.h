/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "bsdf.h"

namespace psycles::luisa_backend::cycles_svm::detail {

[[nodiscard]] BsdfEvaluation
bsdf_ray_portal_eval(const RayPortalClosure &closure,
                     luisa::compute::Expr<luisa::float3> wi,
                     luisa::compute::Expr<luisa::float3> wo) noexcept;

} // namespace psycles::luisa_backend::cycles_svm::detail
