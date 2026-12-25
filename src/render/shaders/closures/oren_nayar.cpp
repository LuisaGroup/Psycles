/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/render/shaders/closures/oren_nayar.h>

#include <psycles/core/constants.h>
#include <psycles/core/device/vector_math.h>

#include <luisa/dsl/sugar.h>

namespace psycles::render::shaders::closure {

using namespace luisa::compute;
using core::vector_math::square;
using core::vector_math::safe_sqrt;

Float oren_nayar_g(Expr<float> cos_theta) noexcept {
  Float result;
  $if(cos_theta < 1.0e-6f) { result = (core::half_pi - 2.0f / 3.0f) - cos_theta; }
  $else {
    const auto sin_theta = safe_sqrt(1.0f - square(cos_theta));
    const auto theta = acos(clamp(cos_theta, -1.0f, 1.0f));
    result = sin_theta * (theta - 2.0f / 3.0f - sin_theta * cos_theta) +
             2.0f / 3.0f * (sin_theta / cos_theta) *
                 (1.0f - square(sin_theta) * sin_theta);
  };
  return result;
}

OrenNayarParam oren_nayar_param(Expr<luisa::float3> color,
                           Expr<float> normal_view,
                           Expr<float> roughness) noexcept {
  const auto sigma = clamp(roughness, 0.0f, 1.0f);
  const auto a = 1.0f / (core::pi + sigma * (core::half_pi - 2.0f / 3.0f));
  const auto b = sigma * a;
  const auto albedo = clamp(color, 0.0f, 1.0f);
  const auto energy_average = a * core::pi + ((core::two_pi - 5.6f) / 3.0f) * b;
  const auto one_minus_energy_average = 1.0f - energy_average;
  // EON uses rho^2 in the full multi-scatter term. The mixture already
  // applies one rho through the closure weight on both eval and sample.
  const auto multiple_scatter =
      core::inverse_pi * albedo *
      (energy_average / one_minus_energy_average) /
      (make_float3(1.0f) - albedo * one_minus_energy_average);
  const auto view_energy = a * core::pi + b * oren_nayar_g(max(normal_view, 0.0f));
  return {.roughness = roughness,
          .a = a,
          .b = b,
          .multiscatter_term = multiple_scatter * (1.0f - view_energy)};
}

} // namespace psycles::render::shaders::closure
