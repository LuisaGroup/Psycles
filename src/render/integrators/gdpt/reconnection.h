#pragma once

#include "types.h"

namespace psycles::luisa_backend::detail::gdpt {

[[nodiscard]] inline Float rc_geom_jacobian(
    Float3 x_prev_p, Float3 x_k_p, Float3 x_k_ng,
    Float3 dir_y, Float dist_y2) noexcept {
  const Float3 d_x = x_k_p - x_prev_p;
  const Float dist_x2 = dot(d_x, d_x);
  const Float cos_kx = abs(dot(x_k_ng, -d_x * rsqrt(max(dist_x2, 1.0e-20f))));
  const Float cos_ky = abs(dot(x_k_ng, -dir_y));
  const Float num = cos_ky * dist_x2;
  const Float den = max(dist_y2 * cos_kx, 1.0e-20f);
  return num / den;
}

} // namespace psycles::luisa_backend::detail::gdpt
