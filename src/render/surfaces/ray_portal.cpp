/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "ray_portal.h"

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::cycles_svm::detail {

using namespace luisa::compute;
using namespace compiler::cycles_svm;

BsdfEvaluation bsdf_ray_portal_eval(const RayPortalClosure &,
                                    Expr<luisa::float3>,
                                    Expr<luisa::float3>) noexcept {
  return {.value = make_float3(0.0f), .pdf = 0.0f};
}

} // namespace psycles::luisa_backend::cycles_svm::detail
