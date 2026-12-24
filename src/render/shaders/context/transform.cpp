/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "transform.h"

#include <luisa/dsl/builtin.h>

namespace psycles::render::shaders::detail {

using namespace luisa::compute;

Float4x4 transform_from_rows(Expr<luisa::float4> x,
                             Expr<luisa::float4> y,
                             Expr<luisa::float4> z) noexcept {
  return make_float4x4(make_float4(x.x, y.x, z.x, 0.0f),
                       make_float4(x.y, y.y, z.y, 0.0f),
                       make_float4(x.z, y.z, z.z, 0.0f),
                       make_float4(x.w, y.w, z.w, 1.0f));
}

Float4x4 unpack_transform(const Var<compiler::svm::PackedTransform> &t) noexcept {
  return transform_from_rows(
      make_float4(t.x.x, t.x.y, t.x.z, t.x.w),
      make_float4(t.y.x, t.y.y, t.y.z, t.y.w),
      make_float4(t.z.x, t.z.y, t.z.z, t.z.w));
}

} // namespace psycles::render::shaders::detail
