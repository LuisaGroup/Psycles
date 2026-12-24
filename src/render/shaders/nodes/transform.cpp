/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "../context/evaluation.h"
#include "../context/transform.h"

#include <psycles/platform/transform.h>

namespace psycles::render::shaders::detail {

using namespace luisa::compute;

Float4x4 packed_transform(Cursor &cursor) noexcept {
  const auto [x0, x1, x2, x3, y0, y1, y2, y3, z0, z1, z2, z3] =
      cursor.affine_rows();
  const auto x = make_float4(x0, x1, x2, x3);
  const auto y = make_float4(y0, y1, y2, y3);
  const auto z = make_float4(z0, z1, z2, z3);
  return transform_from_rows(x, y, z);
}

Dual3 transform_point(Expr<luisa::float4x4> transform,
                      const Dual3 &value) noexcept {
  return {.val = platform::transform::point(transform, value.val),
          .dx = platform::transform::direction(transform, value.dx),
          .dy = platform::transform::direction(transform, value.dy)};
}

} // namespace psycles::render::shaders::detail
