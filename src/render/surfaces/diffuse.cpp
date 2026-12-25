/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "diffuse.h"
#include <psycles/core/constants.h>
#include <psycles/core/device/vector_math.h>

#include <psycles/render/shaders/closures/closure.h>
#include <psycles/core/device/directions.h>

#include <limits>

#include <luisa/dsl/sugar.h>

namespace psycles::render::surfaces {

using namespace luisa::compute;

namespace {

using core::vector_math::square;
using core::vector_math::safe_sqrt;

[[nodiscard]] Float oren_nayar_g(Expr<float> cos_theta) noexcept {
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

[[nodiscard]] Float3 oren_nayar_intensity(const shaders::OrenNayarClosure &closure,
                                          Expr<luisa::float3> normal,
                                          Expr<luisa::float3> view,
                                          Expr<luisa::float3> light) noexcept {
  const auto nl = max(dot(normal, light), 0.0f);
  Float3 result = make_float3(0.0f);
  $if(closure.param.b <= 0.0f) { result = make_float3(nl * core::inverse_pi); }
  $else {
    const auto nv = max(dot(normal, view), 0.0f);
    Float t = dot(light, view) - nl * nv;
    $if(t > 0.0f) {
      t /= luisa::compute::max(nl, nv) + std::numeric_limits<float>::min();
    };
    const auto single_scatter = closure.param.a + closure.param.b * t;
    const auto light_energy =
        closure.param.a * core::pi + closure.param.b * oren_nayar_g(nl);
    const auto multi_scatter =
        closure.param.multiscatter_term * (1.0f - light_energy);
    result = nl * (make_float3(single_scatter) + multi_scatter);
  };
  return result;
}

} // namespace

shaders::OrenNayarParam oren_nayar_param(Expr<luisa::float3> color,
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

BsdfEvaluation bsdf_diffuse_eval(const shaders::ShaderClosureCommon &closure,
                                 Expr<luisa::float3>,
                                 Expr<luisa::float3> wo) noexcept {
  const auto cosine = max(dot(closure.N, wo), 0.0f) * core::inverse_pi;
  return {.value = make_float3(cosine), .pdf = cosine};
}

BsdfSample bsdf_diffuse_sample(const shaders::ShaderClosureCommon &closure,
                               Expr<luisa::float3> Ng, Expr<luisa::float3>,
                               Expr<luisa::float2> random) noexcept {
  const auto hemisphere =
      core::sampling::sample_cosine_hemisphere(closure.N, random);
  Float pdf = hemisphere.pdf;
  Float3 value = make_float3(0.0f);
  $if(dot(Ng, hemisphere.direction) > 0.0f) { value = make_float3(pdf); }
  $else { pdf = 0.0f; };
  return {.value = value,
          .wo = hemisphere.direction,
          .pdf = pdf,
          .sampled_roughness = make_float2(1.0f),
          .eta = 1.0f,
          .label =
              shaders::closure::label_reflect | shaders::closure::label_diffuse};
}

BsdfEvaluation bsdf_translucent_eval(const shaders::ShaderClosureCommon &closure,
                                     Expr<luisa::float3>,
                                     Expr<luisa::float3> wo) noexcept {
  const auto cosine = max(-dot(closure.N, wo), 0.0f) * core::inverse_pi;
  return {.value = make_float3(cosine), .pdf = cosine};
}

BsdfSample bsdf_translucent_sample(const shaders::ShaderClosureCommon &closure,
                                   Expr<luisa::float3> Ng, Expr<luisa::float3>,
                                   Expr<luisa::float2> random) noexcept {
  const auto hemisphere =
      core::sampling::sample_cosine_hemisphere(-closure.N, random);
  Float pdf = hemisphere.pdf;
  Float3 value = make_float3(0.0f);
  $if(dot(Ng, hemisphere.direction) < 0.0f) { value = make_float3(pdf); }
  $else { pdf = 0.0f; };
  return {.value = value,
          .wo = hemisphere.direction,
          .pdf = pdf,
          .sampled_roughness = make_float2(1.0f),
          .eta = 1.0f,
          .label =
              shaders::closure::label_transmit | shaders::closure::label_diffuse};
}

BsdfEvaluation bsdf_oren_nayar_eval(const shaders::OrenNayarClosure &closure,
                                    Expr<luisa::float3> wi,
                                    Expr<luisa::float3> wo) noexcept {
  BsdfEvaluation result{.value = make_float3(0.0f), .pdf = 0.0f};
  const auto cosine = dot(closure.common.N, wo);
  $if(cosine > 0.0f) {
    result.pdf = cosine * core::inverse_pi;
    result.value = oren_nayar_intensity(closure, closure.common.N, wi, wo);
  };
  return result;
}

BsdfSample bsdf_oren_nayar_sample(const shaders::OrenNayarClosure &closure,
                                  Expr<luisa::float3> Ng,
                                  Expr<luisa::float3> wi,
                                  Expr<luisa::float2> random) noexcept {
  const auto hemisphere =
      core::sampling::sample_cosine_hemisphere(closure.common.N, random);
  Float pdf = hemisphere.pdf;
  Float3 value = make_float3(0.0f);
  $if(dot(Ng, hemisphere.direction) > 0.0f) {
    value = oren_nayar_intensity(closure, closure.common.N, wi,
                                 hemisphere.direction);
  }
  $else { pdf = 0.0f; };
  return {.value = value,
          .wo = hemisphere.direction,
          .pdf = pdf,
          .sampled_roughness = make_float2(1.0f),
          .eta = 1.0f,
          .label =
              shaders::closure::label_reflect | shaders::closure::label_diffuse};
}

BsdfEvaluation bsdf_rough_translucent_eval(const shaders::OrenNayarClosure &closure,
                                           Expr<luisa::float3> wi,
                                           Expr<luisa::float3> wo) noexcept {
  return bsdf_oren_nayar_eval(closure, reflect(wi, closure.common.N), wo);
}

BsdfSample bsdf_rough_translucent_sample(const shaders::OrenNayarClosure &closure,
                                         Expr<luisa::float3> Ng,
                                         Expr<luisa::float3> wi,
                                         Expr<luisa::float2> random) noexcept {
  auto result = bsdf_oren_nayar_sample(closure, -Ng,
                                       reflect(wi, closure.common.N), random);
  result.label = shaders::closure::label_transmit | shaders::closure::label_diffuse;
  return result;
}

BsdfEvaluation bsdf_transparent_eval(const shaders::ShaderClosureCommon &,
                                     Expr<luisa::float3>,
                                     Expr<luisa::float3>) noexcept {
  return {.value = make_float3(0.0f), .pdf = 0.0f};
}

BsdfSample bsdf_transparent_sample(const shaders::ShaderClosureCommon &,
                                   Expr<luisa::float3>,
                                   Expr<luisa::float3> wi) noexcept {
  return {.value = make_float3(1.0e6f),
          .wo = -wi,
          .pdf = 1.0e6f,
          .sampled_roughness = make_float2(0.0f),
          .eta = 1.0f,
          .label = shaders::closure::label_transmit |
                   shaders::closure::label_transparent};
}

} // namespace psycles::render::surfaces
