/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/core/constants.h>
#include <psycles/render/shaders/context/shader.h>
#include "microfacet.h"

#include <psycles/render/shaders/closures/microfacet_fresnel.h>

#include <psycles/render/shaders/closures/closure.h>
#include <psycles/core/device/directions.h>
#include <psycles/render/shaders/lobes/visible_normal.h>
#include <psycles/render/shaders/lobes/microfacet_math.h>
#include <psycles/core/device/vector_math.h>

#include <luisa/dsl/sugar.h>

#include <limits>

namespace psycles::render::shaders::bsdf {

using namespace luisa::compute;
using bsdf::DeviceMicrofacet;
namespace closure_type = ::psycles::render::shaders::closure;
namespace sample_mapping =
    ::psycles::core::sampling;

namespace {

enum class MicrofacetDistribution : std::uint32_t {
  beckmann,
  ggx,
};

using core::vector_math::square;
using core::vector_math::average;
using core::vector_math::safe_divide;

// Native rsqrt counterpart of safe_divide(1.0f, sqrt(value)): returns 0 for
// an exact zero length-squared and keeps rsqrt off the zero domain.
[[nodiscard]] Float safe_inverse_sqrt(Expr<float> value) noexcept {
  const Bool nonzero = value != 0.0f;
  return select(0.0f, rsqrt(select(1.0f, value, nonzero)), nonzero);
}

[[nodiscard]] Bool roughness_is_almost_specular(
    const shaders::MicrofacetParam &microfacet) noexcept {
  return microfacet.alpha_x * microfacet.alpha_y <=
         closure_type::microfacet_singular_alpha_product;
}

template<MicrofacetDistribution Distribution>
[[nodiscard]] Float lambda_from_squared_alpha_tangent(
    Expr<float> squared_alpha_tangent) noexcept {
  if constexpr (Distribution == MicrofacetDistribution::ggx) {
    // At grazing incidence tan^2 can overflow. Bound only the rsqrt
    // argument so its result stays positive. The product still tends to
    // infinity (zero masking), and finite inputs keep the native path.
    return DeviceMicrofacet::ggx_lambda(squared_alpha_tangent, [](Expr<float> x) {
      return x * rsqrt(min(x, std::numeric_limits<float>::max()));
    });
  } else {
    Float result;
    $if(squared_alpha_tangent < 0.39f) { result = 0.0f; }
    $else {
      const auto a = rsqrt(squared_alpha_tangent);
      result = ((0.396f * a - 1.259f) * a + 1.0f) /
               ((2.181f * a + 3.535f) * a);
    };
    return result;
  }
}

template<MicrofacetDistribution Distribution>
[[nodiscard]] Float microfacet_lambda(Expr<float> alpha_squared,
                                      Expr<float> cosine) noexcept {
  return lambda_from_squared_alpha_tangent<Distribution>(
      alpha_squared * max(1.0f / square(cosine) - 1.0f, 0.0f));
}

template<MicrofacetDistribution Distribution>
[[nodiscard]] Float microfacet_anisotropic_lambda(
    Expr<float> alpha_x, Expr<float> alpha_y,
    Expr<luisa::float3> direction) noexcept {
  const auto squared_alpha_tangent =
      DeviceMicrofacet::slope_squared(alpha_x, alpha_y, direction) / square(direction.z);
  return lambda_from_squared_alpha_tangent<Distribution>(
      squared_alpha_tangent);
}

template<MicrofacetDistribution Distribution, typename Closure>
[[nodiscard]] Float microfacet_distribution(
    const shaders::KernelGlobals &kernel_globals, const Closure &closure,
    Expr<float> alpha_squared, Expr<float> cosine_half,
    Expr<luisa::float3> half_vector, bool local_frame = false) noexcept {
  const auto cosine_half_squared = min(square(cosine_half), 1.0f);
  Float sine_half_squared = 1.0f - cosine_half_squared;
  if constexpr (Distribution == MicrofacetDistribution::ggx) {
    using Usage = compiler::svm::ClosureUsage;
    if (kernel_globals.closure_usage().has_fresnel(Usage::fresnel_turquin_schlick)) {
      // At the minimum Preview Surface alpha, a one-ulp error in N.H
      // is significant relative to alpha squared. Retain the transverse
      // components in both light evaluation and BSDF sampling.
      const auto stable_sine_squared = [&]() -> Float {
        if (local_frame) {
          return square(half_vector.x) + square(half_vector.y);
        }
        const auto perpendicular = cross(closure.common.N, half_vector);
        return dot(perpendicular, perpendicular);
      };
      sine_half_squared = select(sine_half_squared, stable_sine_squared(),
          closure.param.fresnel_type ==
              static_cast<std::uint32_t>(shaders::MicrofacetFresnel::turquin_schlick));
    }
  }
  if constexpr (Distribution == MicrofacetDistribution::beckmann) {
    return 1.0f /
           (exp(sine_half_squared /
                (cosine_half_squared * alpha_squared)) *
            psycles::core::pi * alpha_squared *
            square(cosine_half_squared));
  } else {
    return DeviceMicrofacet::ggx_isotropic(alpha_squared, cosine_half_squared,
                                    sine_half_squared);
  }
}

template<MicrofacetDistribution Distribution>
[[nodiscard]] Float microfacet_anisotropic_distribution(
    Expr<float> alpha_x, Expr<float> alpha_y,
    Expr<luisa::float3> half_vector) noexcept {
  if constexpr (Distribution == MicrofacetDistribution::beckmann) {
    const auto stretched = make_float3(half_vector.x / alpha_x,
                                       half_vector.y / alpha_y,
                                       half_vector.z);
    const auto cosine_half_squared = square(half_vector.z);
    const auto alpha_squared = alpha_x * alpha_y;
    return exp(-(square(stretched.x) + square(stretched.y)) /
               cosine_half_squared) /
           (psycles::core::pi * alpha_squared *
            square(cosine_half_squared));
  } else {
    return DeviceMicrofacet::ggx_anisotropic(alpha_x, alpha_y, half_vector);
  }
}

template<MicrofacetDistribution Distribution, typename Closure>
[[nodiscard]] BsdfEvaluation microfacet_eval(
    const shaders::KernelGlobals &kernel_globals, const Closure &closure,
    Expr<luisa::float3> wi, Expr<luisa::float3> wo,
    bool allow_transmission = true) noexcept {
  using Usage = compiler::svm::ClosureUsage;
  const auto usage = kernel_globals.closure_usage();
  constexpr auto trans_mask =
      Distribution == MicrofacetDistribution::ggx
          ? (Usage::bit(closure_type::type_microfacet_ggx_refraction) |
             Usage::bit(closure_type::type_microfacet_ggx_glass) |
             Usage::bit(closure_type::type_microfacet_multi_ggx_glass))
          : (Usage::bit(closure_type::type_microfacet_beckmann_refraction) |
             Usage::bit(closure_type::type_microfacet_beckmann_glass));
  const bool may_transmit =
      allow_transmission &&
      (usage.surface_closure_mask & trans_mask) != 0ull;
  const bool may_anisotropic =
      usage.has_fresnel(Usage::fresnel_anisotropic);

  BsdfEvaluation result{.value = make_float3(0.0f), .pdf = 0.0f};
  const auto &microfacet = closure.param;
  const auto normal = closure.common.N;
  const auto cosine_incoming = dot(normal, wi);
  const auto cosine_outgoing = dot(normal, wo);

  if (!may_transmit) {
    const auto rejected = (cosine_incoming <= 0.0f) |
                          (cosine_outgoing < 0.0f) |
                          roughness_is_almost_specular(microfacet);
    $if(!rejected) {
      const auto raw_half = wi + wo;
      const auto inverse_half_length =
          safe_inverse_sqrt(dot(raw_half, raw_half));
      const auto half_vector = raw_half * inverse_half_length;
      const auto cosine_half_incoming = dot(half_vector, wi);
      const auto fresnel = shaders::closure::microfacet_fresnel(
          kernel_globals, closure, cosine_half_incoming, false);
      $if(!all(fresnel.reflectance == make_float3(0.0f))) {
        const auto cosine_normal_half = dot(normal, half_vector);
        Float distribution;
        Float lambda_incoming;
        Float lambda_outgoing;
        const auto eval_isotropic = [&] {
          const auto alpha_squared =
              microfacet.alpha_x * microfacet.alpha_y;
          distribution = microfacet_distribution<Distribution>(
              kernel_globals, closure, alpha_squared,
              cosine_normal_half, half_vector);
          lambda_incoming = microfacet_lambda<Distribution>(
              alpha_squared, cosine_incoming);
          lambda_outgoing = microfacet_lambda<Distribution>(
              alpha_squared, cosine_outgoing);
        };
        if (!may_anisotropic) {
          eval_isotropic();
        } else {
          $if(microfacet.alpha_x == microfacet.alpha_y) {
            eval_isotropic();
          }
          $else {
            const auto basis = sample_mapping::make_orthonormals_tangent(
                normal, microfacet.T);
            const auto local_half = make_float3(
                dot(basis.tangent, half_vector),
                dot(basis.bitangent, half_vector), cosine_normal_half);
            const auto local_incoming = make_float3(
                dot(basis.tangent, wi), dot(basis.bitangent, wi),
                cosine_incoming);
            const auto local_outgoing = make_float3(
                dot(basis.tangent, wo), dot(basis.bitangent, wo),
                cosine_outgoing);
            distribution = microfacet_anisotropic_distribution<Distribution>(
                microfacet.alpha_x, microfacet.alpha_y, local_half);
            lambda_incoming = microfacet_anisotropic_lambda<Distribution>(
                microfacet.alpha_x, microfacet.alpha_y, local_incoming);
            lambda_outgoing = microfacet_anisotropic_lambda<Distribution>(
                microfacet.alpha_x, microfacet.alpha_y, local_outgoing);
          };
        }
        const auto common = DeviceMicrofacet::reflection_jacobian * distribution / cosine_incoming;
        result.pdf = DeviceMicrofacet::mask_visible(common, lambda_incoming);
        result.value = DeviceMicrofacet::mask_correlated(
            fresnel.reflectance * common, lambda_outgoing, lambda_incoming);
      };
    };
    return result;
  }

  const auto is_transmission = cosine_outgoing < 0.0f;
  const auto has_reflection =
      !closure_type::is_refraction_microfacet(closure.common.type);
  const auto has_transmission =
      closure_type::is_glass_microfacet(closure.common.type) |
      !has_reflection;
  const auto rejected =
      (cosine_incoming <= 0.0f) |
      roughness_is_almost_specular(microfacet) |
      (is_transmission & !has_transmission) |
      ((!is_transmission) & (!has_reflection));

  $if(!rejected) {
    const auto ht = microfacet.ior * wo + wi;
    const auto raw_half = select(wi + wo, select(-ht, ht, microfacet.ior < 1.0f),
                                 is_transmission);
    const auto inverse_half_length =
        safe_inverse_sqrt(dot(raw_half, raw_half));
    const auto half_vector = raw_half * inverse_half_length;
    const auto cosine_half_incoming = dot(half_vector, wi);
    const auto fresnel = shaders::closure::microfacet_fresnel(
        kernel_globals, closure, cosine_half_incoming);
    const auto fresnel_is_zero =
        all(fresnel.reflectance == make_float3(0.0f)) &
        all(fresnel.transmittance == make_float3(0.0f));

    const auto physical_half = (dot(normal, half_vector) > 0.0f) &
                               (cosine_half_incoming > 0.0f) &
                               (dot(half_vector, wo) < 0.0f);
    $if(!fresnel_is_zero & (!is_transmission | physical_half)) {
      const auto cosine_normal_half = dot(normal, half_vector);
      Float distribution;
      Float lambda_incoming;
      Float lambda_outgoing;
      const auto eval_isotropic = [&] {
        const auto alpha_squared =
            microfacet.alpha_x * microfacet.alpha_y;
        distribution = microfacet_distribution<Distribution>(
            kernel_globals, closure, alpha_squared,
            cosine_normal_half, half_vector);
        lambda_incoming = microfacet_lambda<Distribution>(
            alpha_squared, cosine_incoming);
        lambda_outgoing = microfacet_lambda<Distribution>(
            alpha_squared, cosine_outgoing);
      };
      if (!may_anisotropic) {
        eval_isotropic();
      } else {
        $if(microfacet.alpha_x == microfacet.alpha_y) {
          eval_isotropic();
        }
        $else {
          const auto basis = sample_mapping::make_orthonormals_tangent(
              normal, microfacet.T);
          const auto local_half = make_float3(
              dot(basis.tangent, half_vector),
              dot(basis.bitangent, half_vector), cosine_normal_half);
          const auto local_incoming = make_float3(
              dot(basis.tangent, wi), dot(basis.bitangent, wi),
              cosine_incoming);
          const auto local_outgoing = make_float3(
              dot(basis.tangent, wo), dot(basis.bitangent, wo),
              cosine_outgoing);
          distribution = microfacet_anisotropic_distribution<Distribution>(
              microfacet.alpha_x, microfacet.alpha_y, local_half);
          lambda_incoming = microfacet_anisotropic_lambda<Distribution>(
              microfacet.alpha_x, microfacet.alpha_y, local_incoming);
          lambda_outgoing = microfacet_anisotropic_lambda<Distribution>(
              microfacet.alpha_x, microfacet.alpha_y, local_outgoing);
        };
      }

      Float jacobian = DeviceMicrofacet::reflection_jacobian;
      $if(is_transmission) {
        jacobian = DeviceMicrofacet::refraction_jacobian_from_length(
            cosine_half_incoming, dot(half_vector, wo), microfacet.ior * inverse_half_length);
      };
      const auto common =
          distribution / cosine_incoming * jacobian;
      const auto reflection_probability =
          average(fresnel.reflectance) /
          average(fresnel.reflectance + fresnel.transmittance);
      const auto lobe_probability =
          select(reflection_probability, 1.0f - reflection_probability,
                 is_transmission);
      result.pdf = DeviceMicrofacet::mask_visible(common * lobe_probability, lambda_incoming);
      result.value =
          DeviceMicrofacet::mask_correlated(
              select(fresnel.reflectance, fresnel.transmittance, is_transmission) * common,
              lambda_outgoing, lambda_incoming);
    };
  };
  return result;
}

template<MicrofacetDistribution Distribution, typename Closure>
[[nodiscard]] BsdfSample microfacet_sample(
    const shaders::KernelGlobals &kernel_globals, const Closure &closure,
    Expr<luisa::float3> geometric_normal, Expr<luisa::float3> wi,
    Expr<luisa::float3> random,
    bool allow_transmission = true) noexcept {
  using Usage = compiler::svm::ClosureUsage;
  const auto usage = kernel_globals.closure_usage();
  constexpr auto trans_mask =
      Distribution == MicrofacetDistribution::ggx
          ? (Usage::bit(closure_type::type_microfacet_ggx_refraction) |
             Usage::bit(closure_type::type_microfacet_ggx_glass) |
             Usage::bit(closure_type::type_microfacet_multi_ggx_glass))
          : (Usage::bit(closure_type::type_microfacet_beckmann_refraction) |
             Usage::bit(closure_type::type_microfacet_beckmann_glass));
  const bool may_transmit =
      allow_transmission &&
      (usage.surface_closure_mask & trans_mask) != 0ull;
  const bool may_anisotropic =
      usage.has_fresnel(Usage::fresnel_anisotropic);

  BsdfSample result{.value = make_float3(0.0f),
                    .wo = make_float3(0.0f),
                    .pdf = 0.0f,
                    .sampled_roughness = make_float2(0.0f),
                    .eta = 0.0f,
                    .label = closure_type::label_none};
  const auto &microfacet = closure.param;
  const auto normal = closure.common.N;
  const auto cosine_incoming = dot(normal, wi);
  $if(cosine_incoming > 0.0f) {
    Bool singular = roughness_is_almost_specular(microfacet);
    Float3 half_vector;
    Float3 local_half = make_float3(0.0f);
    Float3 local_incoming = make_float3(0.0f);
    $if(singular) { half_vector = normal; }
    $else {
      Float3 basis_x;
      Float3 basis_y;
      if (!may_anisotropic) {
        const auto basis = sample_mapping::make_orthonormals(normal);
        basis_x = basis.tangent;
        basis_y = basis.bitangent;
      } else {
        $if(microfacet.alpha_x == microfacet.alpha_y) {
          const auto basis = sample_mapping::make_orthonormals(normal);
          basis_x = basis.tangent;
          basis_y = basis.bitangent;
        }
        $else {
          const auto basis = sample_mapping::make_orthonormals_tangent(
              normal, microfacet.T);
          basis_x = basis.tangent;
          basis_y = basis.bitangent;
        };
      }
      local_incoming = make_float3(dot(basis_x, wi), dot(basis_y, wi),
                                   cosine_incoming);
      if constexpr (Distribution == MicrofacetDistribution::ggx) {
        local_half = psycles::render::shaders::bsdf::sample_ggx_visible_normal_local(
            local_incoming, microfacet.alpha_x, microfacet.alpha_y,
            random.xy());
      } else {
        local_half = psycles::render::shaders::bsdf::sample_beckmann_visible_normal_local(
            local_incoming, microfacet.alpha_x, microfacet.alpha_y,
            random.xy());
      }
      half_vector = local_half.x * basis_x + local_half.y * basis_y +
                    local_half.z * normal;
    };
    const auto cosine_half_incoming = dot(half_vector, wi);
    const auto fresnel = shaders::closure::microfacet_fresnel(
        kernel_globals, closure, cosine_half_incoming, may_transmit);

    if (!may_transmit) {
      $if(!all(fresnel.reflectance == make_float3(0.0f))) {
        const Float3 wo = DeviceMicrofacet::reflect(wi, half_vector, cosine_half_incoming);
        const auto cosine_outgoing = dot(normal, wo);
        const auto cosine_geometric_outgoing = dot(geometric_normal, wo);
        $if((cosine_geometric_outgoing >= 0.0f) & (cosine_outgoing >= 0.0f)) {
          Float pdf = 1.0f;
          Float3 value = fresnel.reflectance;
          $if(singular) {
            pdf = 1.0e6f;
            value *= 1.0e6f;
          }
          $else {
            Float distribution;
            Float lambda_incoming;
            Float lambda_outgoing;
            const auto sample_isotropic = [&]() noexcept {
              const auto alpha_squared =
                  microfacet.alpha_x * microfacet.alpha_y;
              distribution = microfacet_distribution<Distribution>(
                  kernel_globals, closure, alpha_squared,
                  local_half.z, local_half, true);
              lambda_outgoing = microfacet_lambda<Distribution>(
                  alpha_squared, cosine_outgoing);
              lambda_incoming = microfacet_lambda<Distribution>(
                  alpha_squared, cosine_incoming);
            };
            if (!may_anisotropic) {
              sample_isotropic();
            } else {
              $if(microfacet.alpha_x == microfacet.alpha_y) {
                sample_isotropic();
              }
              $else {
                const auto local_outgoing =
                    DeviceMicrofacet::reflect(local_incoming, local_half, cosine_half_incoming);
                distribution =
                    microfacet_anisotropic_distribution<Distribution>(
                        microfacet.alpha_x, microfacet.alpha_y, local_half);
                lambda_outgoing = microfacet_anisotropic_lambda<Distribution>(
                    microfacet.alpha_x, microfacet.alpha_y, local_outgoing);
                lambda_incoming = microfacet_anisotropic_lambda<Distribution>(
                    microfacet.alpha_x, microfacet.alpha_y, local_incoming);
              };
            }
            const auto common = DeviceMicrofacet::reflection_jacobian * distribution / cosine_incoming;
            pdf = DeviceMicrofacet::mask_visible(common, lambda_incoming);
            value *= DeviceMicrofacet::mask_correlated(common, lambda_incoming, lambda_outgoing);
          };
          result.wo = wo;
          result.pdf = pdf;
          result.value = value;
          result.sampled_roughness =
              make_float2(microfacet.alpha_x, microfacet.alpha_y);
          result.eta = 1.0f;
          result.label = closure_type::label_reflect |
                         select(closure_type::label_glossy,
                                closure_type::label_singular, singular);
        };
      };
      return;
    }

    const auto eta = microfacet.ior;
    const auto inverse_eta = safe_divide(1.0f, eta);
    const auto fresnel_is_zero =
        all(fresnel.reflectance == make_float3(0.0f)) &
        all(fresnel.transmittance == make_float3(0.0f));
    $if(!fresnel_is_zero) {
      const auto reflection_probability =
          average(fresnel.reflectance) /
          average(fresnel.reflectance + fresnel.transmittance);
      const auto refract = random.z >= reflection_probability;
      const Float3 wo = select(
          DeviceMicrofacet::reflect(wi, half_vector, cosine_half_incoming),
          DeviceMicrofacet::refract_scaled(inverse_eta * wi, half_vector,
                                     inverse_eta * cosine_half_incoming, fresnel.cosine_transmitted),
          refract);
      const auto cosine_outgoing = dot(normal, wo);
      const auto cosine_geometric_outgoing = dot(geometric_normal, wo);
      const auto wrong_hemisphere =
          ((cosine_geometric_outgoing < 0.0f) != refract) |
          ((cosine_outgoing < 0.0f) != refract);
      $if(!wrong_hemisphere) {
        const Bool lobe_singular =
            singular | (refract & (abs(eta - 1.0f) < 1.0e-4f));
        Float pdf =
            select(reflection_probability, 1.0f - reflection_probability, refract);
        Float3 value =
            select(fresnel.reflectance, fresnel.transmittance, refract);

        $if(lobe_singular) {
          pdf *= 1.0e6f;
          value *= 1.0e6f;
        }
        $else {
          Float distribution;
          Float lambda_incoming;
          Float lambda_outgoing;
          const auto sample_isotropic = [&]() noexcept {
            const auto alpha_squared =
                microfacet.alpha_x * microfacet.alpha_y;
            distribution = microfacet_distribution<Distribution>(
                kernel_globals, closure, alpha_squared,
                local_half.z, local_half, true);
            lambda_outgoing = microfacet_lambda<Distribution>(
                alpha_squared, cosine_outgoing);
            lambda_incoming = microfacet_lambda<Distribution>(
                alpha_squared, cosine_incoming);
          };
          if (!may_anisotropic) {
            sample_isotropic();
          } else {
            $if(microfacet.alpha_x == microfacet.alpha_y) {
              sample_isotropic();
            }
            $else {
              const auto local_outgoing = select(
                  DeviceMicrofacet::reflect(local_incoming, local_half, cosine_half_incoming),
                  DeviceMicrofacet::refract_scaled(inverse_eta * local_incoming, local_half,
                                             inverse_eta * cosine_half_incoming, fresnel.cosine_transmitted), refract);
              distribution =
                  microfacet_anisotropic_distribution<Distribution>(
                      microfacet.alpha_x, microfacet.alpha_y, local_half);
              lambda_outgoing = microfacet_anisotropic_lambda<Distribution>(
                  microfacet.alpha_x, microfacet.alpha_y, local_outgoing);
              lambda_incoming = microfacet_anisotropic_lambda<Distribution>(
                  microfacet.alpha_x, microfacet.alpha_y, local_incoming);
            };
          }
          Float jacobian = DeviceMicrofacet::reflection_jacobian;
          $if(refract) {
            jacobian = DeviceMicrofacet::refraction_jacobian(
                cosine_half_incoming, fresnel.cosine_transmitted, cosine_half_incoming * inverse_eta);
          };
          const auto common =
              distribution / cosine_incoming * jacobian;
          pdf *= DeviceMicrofacet::mask_visible(common, lambda_incoming);
          value *= DeviceMicrofacet::mask_correlated(common, lambda_incoming, lambda_outgoing);
        };

        result.wo = wo;
        result.value = value;
        result.pdf = pdf;
        result.sampled_roughness =
            make_float2(microfacet.alpha_x, microfacet.alpha_y);
        result.eta = select(1.0f, eta, refract);
        result.label =
            select(closure_type::label_reflect,
                   closure_type::label_transmit, refract) |
            select(closure_type::label_glossy,
                   closure_type::label_singular, lobe_singular);
      };
    };
  };
  return result;
}

template<typename Closure>
[[nodiscard]] BsdfEvaluation ggx_eval(
    const shaders::KernelGlobals &kernel_globals, const Closure &closure,
    Expr<luisa::float3> wi, Expr<luisa::float3> wo,
    bool allow_transmission = true) noexcept {
  auto result = microfacet_eval<MicrofacetDistribution::ggx>(
      kernel_globals, closure, wi, wo, allow_transmission);
  result.value *= closure.param.energy_scale;
  return result;
}

template<typename Closure>
[[nodiscard]] BsdfSample ggx_sample(
    const shaders::KernelGlobals &kernel_globals, const Closure &closure,
    Expr<luisa::float3> geometric_normal, Expr<luisa::float3> wi,
    Expr<luisa::float3> random,
    bool allow_transmission = true) noexcept {
  auto result = microfacet_sample<MicrofacetDistribution::ggx>(
      kernel_globals, closure, geometric_normal, wi, random,
      allow_transmission);
  result.value *= closure.param.energy_scale;
  return result;
}

[[nodiscard]] Float xyz3_lobe_reflection_probability(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<float> cosine_incoming, const SampledSpectrum &eta_lambda,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    Expr<bool> is_dispersive, Expr<bool> singular) noexcept {
  const auto fn = shaders::closure::microfacet_fresnel_spectral(
      kernel_globals, closure, cosine_incoming, eta_lambda, spectrum, swl,
      is_dispersive, true);
  const Float refl = average(fn.reflectance, swl.secondary_terminated);
  const Float tot =
      average(fn.reflectance + fn.transmittance, swl.secondary_terminated);
  const Bool has_refl =
      !closure_type::is_refraction_microfacet(closure.common.type);
  const Bool has_trans =
      closure_type::is_glass_microfacet(closure.common.type) | !has_refl;
  Float p = select(select(1.0f, 0.0f, has_trans), refl / tot, tot > 0.0f);
  const Bool clamp_two_lobe = (!singular) & has_refl & has_trans;
  p = select(p, clamp(p, 0.05f, 0.95f),
             ((refl > 0.0f) & ((tot - refl) > 0.0f)) | clamp_two_lobe);
  return p;
}

template<MicrofacetDistribution Distribution>
[[nodiscard]] BsdfSpectralEvaluation xyz3_rough_dispersive_transmission_eval(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> wi, Expr<luisa::float3> wo,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    const SampledSpectrum &eta_lambda, Expr<float> refl_prob,
    Expr<float> cosine_incoming, Expr<float> base_lambda_incoming,
    Expr<float> base_lambda_outgoing) noexcept {
  const auto &microfacet = closure.param;
  const Float alpha_squared = microfacet.alpha_x * microfacet.alpha_y;
  using Usage = compiler::svm::ClosureUsage;
  const bool anisotropy = kernel_globals.closure_usage().has_fresnel(Usage::fresnel_anisotropic);
  Float lambda_incoming = base_lambda_incoming;
  Float lambda_outgoing = base_lambda_outgoing;
  Float3 u = make_float3(0.0f);
  Float3 v = make_float3(0.0f);
  if (anisotropy) {
    $if(microfacet.alpha_x != microfacet.alpha_y) {
      const auto n = closure.common.N;
      const auto basis = sample_mapping::make_orthonormals_tangent(n, microfacet.T);
      u = basis.tangent;
      v = basis.bitangent;
      lambda_incoming = microfacet_anisotropic_lambda<Distribution>(
          microfacet.alpha_x, microfacet.alpha_y, make_float3(dot(u, wi), dot(v, wi), dot(n, wi)));
      lambda_outgoing = microfacet_anisotropic_lambda<Distribution>(
          microfacet.alpha_x, microfacet.alpha_y, make_float3(dot(u, wo), dot(v, wo), dot(n, wo)));
    };
  }
  const std::uint32_t dim = spectrum.dimension();
  LUISA_ASSERT(dim <= 4u,
               "xyz3_rough_dispersive_transmission_eval expects dim <= 4.");
  // Lane results live in scalar SSA registers. Dynamically indexed
  // ArrayFloat<4> locals would block XIR SROA and spill to local memory even
  // though dim is a host compile-time constant.
  Float f0 = 0.0f;
  Float f1 = 0.0f;
  Float f2 = 0.0f;
  Float f3 = 0.0f;
  Float p0 = 0.0f;
  Float p1 = 0.0f;
  Float p2 = 0.0f;
  Float p3 = 0.0f;
  const auto eval_lane = [&](std::uint32_t k, Float &f_out,
                             Float &p_out) noexcept {
    const Float eta_k = eta_lambda.lane(k);
    const Float3 raw_h = eta_k * wo + wi;
    const Float len2_k = dot(raw_h, raw_h);
    $if(len2_k > 1.0e-12f) {
      const Float inv_k = rsqrt(len2_k);
      const Float3 h_k = select(-raw_h, raw_h, eta_k < 1.0f) * inv_k;
      const Float chi = dot(h_k, wi);
      const Float cho = dot(h_k, wo);
      const Float cnh = dot(closure.common.N, h_k);
      $if((cnh > 0.0f) & (chi > 0.0f) & (cho < 0.0f)) {
        Float d_k =
            microfacet_distribution<Distribution>(
                kernel_globals, closure, alpha_squared, cnh, h_k);
        if (anisotropy) {
          $if(microfacet.alpha_x != microfacet.alpha_y) {
            d_k = microfacet_anisotropic_distribution<Distribution>(
                microfacet.alpha_x, microfacet.alpha_y,
                make_float3(dot(u, h_k), dot(v, h_k), cnh));
          };
        }
        const Float t_k = shaders::closure::microfacet_fresnel_spectral(
                              kernel_globals, closure, chi,
                              spectrum.constant(eta_k), spectrum, swl,
                              Bool{true}, true)
                              .transmittance.hero();
        const Float j_k = DeviceMicrofacet::refraction_jacobian_from_length(
            chi, cho, eta_k * inv_k, d_k / cosine_incoming);
        f_out = DeviceMicrofacet::mask_correlated(t_k * j_k, lambda_incoming, lambda_outgoing);
        p_out = DeviceMicrofacet::mask_visible(j_k * (1.0f - refl_prob), lambda_incoming);
      };
    };
  };
  // The former device loop bound was select(dim, 1u, swl.secondary_terminated):
  // only the hero lane is evaluated when the secondary wavelengths have
  // terminated. Host-unroll over the compile-time dim and gate lanes >= 1 on
  // the same predicate so unused lanes stay zero.
  eval_lane(0u, f0, p0);
  if (dim > 1u) {
    $if(!swl.secondary_terminated) { eval_lane(1u, f1, p1); };
  }
  if (dim > 2u) {
    $if(!swl.secondary_terminated) { eval_lane(2u, f2, p2); };
  }
  if (dim > 3u) {
    $if(!swl.secondary_terminated) { eval_lane(3u, f3, p3); };
  }
  SampledSpectrum value_s = spectrum.constant(f0);
  SampledSpectrum pdf_s = spectrum.constant(p0);
  if (dim == 3u) {
    value_s = spec_select(
        SampledSpectrum::from_vec3(make_float3(f0, f1, f2)),
        SampledSpectrum::from_vec3(make_float3(f0)),
        swl.secondary_terminated);
    pdf_s = spec_select(
        SampledSpectrum::from_vec3(make_float3(p0, p1, p2)),
        SampledSpectrum::from_vec3(make_float3(p0)),
        swl.secondary_terminated);
  } else if (dim == 4u) {
    value_s = spec_select(
        SampledSpectrum::from_vec4(make_float4(f0, f1, f2, f3)),
        SampledSpectrum::from_vec4(make_float4(f0)),
        swl.secondary_terminated);
    pdf_s = spec_select(
        SampledSpectrum::from_vec4(make_float4(p0, p1, p2, p3)),
        SampledSpectrum::from_vec4(make_float4(p0)),
        swl.secondary_terminated);
  }
  return BsdfSpectralEvaluation{
      .value = value_s, .pdf = p0, .lane_pdf = pdf_s};
}

template<MicrofacetDistribution Distribution>
[[nodiscard]] BsdfSpectralEvaluation microfacet_eval_spectral_impl(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> wi, Expr<luisa::float3> wo,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    Expr<float> dispersion_abbe, bool allow_transmission = true) noexcept {
  using Usage = compiler::svm::ClosureUsage;
  const auto usage = kernel_globals.closure_usage();
  constexpr auto trans_mask =
      Distribution == MicrofacetDistribution::ggx
          ? (Usage::bit(closure_type::type_microfacet_ggx_refraction) |
             Usage::bit(closure_type::type_microfacet_ggx_glass) |
             Usage::bit(closure_type::type_microfacet_multi_ggx_glass))
          : (Usage::bit(closure_type::type_microfacet_beckmann_refraction) |
             Usage::bit(closure_type::type_microfacet_beckmann_glass));
  const bool may_transmit =
      allow_transmission &&
      (usage.surface_closure_mask & trans_mask) != 0ull;
  const bool may_anisotropic =
      usage.has_fresnel(Usage::fresnel_anisotropic);
  const bool has_disp = kernel_globals.has_dispersive_materials();

  BsdfSpectralEvaluation result{.value = spectrum.zero(), .pdf = 0.0f};
  if (kernel_globals.xyz3_rough_dispersion()) {
    result.lane_pdf.emplace(spectrum.zero());
  }
  const auto &microfacet = closure.param;
  const auto normal = closure.common.N;
  const auto cosine_incoming = dot(normal, wi);
  const auto cosine_outgoing = dot(normal, wo);

  if (!may_transmit) {
    const auto rejected = (cosine_incoming <= 0.0f) |
                          (cosine_outgoing < 0.0f) |
                          roughness_is_almost_specular(microfacet);
    $if(!rejected) {
      const auto raw_half = wi + wo;
      const auto inverse_half_length =
          safe_inverse_sqrt(dot(raw_half, raw_half));
      const auto half_vector = raw_half * inverse_half_length;
      const auto cosine_half_incoming = dot(half_vector, wi);
      const auto fresnel = shaders::closure::microfacet_fresnel_spectral(
          kernel_globals, closure, cosine_half_incoming,
          spectrum.constant(microfacet.ior), spectrum, swl, false, false);
      $if(any_nonzero(fresnel.reflectance)) {
        const auto cosine_normal_half = dot(normal, half_vector);
        Float distribution;
        Float lambda_incoming;
        Float lambda_outgoing;
        const auto eval_isotropic = [&] {
          const auto alpha_squared =
              microfacet.alpha_x * microfacet.alpha_y;
          distribution = microfacet_distribution<Distribution>(
              kernel_globals, closure, alpha_squared,
              cosine_normal_half, half_vector);
          lambda_incoming = microfacet_lambda<Distribution>(
              alpha_squared, cosine_incoming);
          lambda_outgoing = microfacet_lambda<Distribution>(
              alpha_squared, cosine_outgoing);
        };
        if (!may_anisotropic) {
          eval_isotropic();
        } else {
          $if(microfacet.alpha_x == microfacet.alpha_y) {
            eval_isotropic();
          }
          $else {
            const auto basis = sample_mapping::make_orthonormals_tangent(
                normal, microfacet.T);
            const auto local_half = make_float3(
                dot(basis.tangent, half_vector),
                dot(basis.bitangent, half_vector), cosine_normal_half);
            const auto local_incoming = make_float3(
                dot(basis.tangent, wi), dot(basis.bitangent, wi),
                cosine_incoming);
            const auto local_outgoing = make_float3(
                dot(basis.tangent, wo), dot(basis.bitangent, wo),
                cosine_outgoing);
            distribution = microfacet_anisotropic_distribution<Distribution>(
                microfacet.alpha_x, microfacet.alpha_y, local_half);
            lambda_incoming = microfacet_anisotropic_lambda<Distribution>(
                microfacet.alpha_x, microfacet.alpha_y, local_incoming);
            lambda_outgoing = microfacet_anisotropic_lambda<Distribution>(
                microfacet.alpha_x, microfacet.alpha_y, local_outgoing);
          };
        }
        const auto common = DeviceMicrofacet::reflection_jacobian * distribution / cosine_incoming;
        result.pdf = DeviceMicrofacet::mask_visible(common, lambda_incoming);
        if (result.lane_pdf.has_value()) {
          *result.lane_pdf = spectrum.constant(result.pdf);
        }
        result.value = DeviceMicrofacet::mask_correlated(
            fresnel.reflectance * common, lambda_outgoing, lambda_incoming);
      };
    };
    return result;
  }

  if (kernel_globals.xyz3_rough_dispersion()) {
    const auto is_transmission = cosine_outgoing < 0.0f;
    const auto has_reflection =
        !closure_type::is_refraction_microfacet(closure.common.type);
    const auto has_transmission =
        closure_type::is_glass_microfacet(closure.common.type) |
        !has_reflection;
    const auto rejected =
        (cosine_incoming <= 0.0f) |
        roughness_is_almost_specular(microfacet) |
        (is_transmission & !has_transmission) |
        ((!is_transmission) & (!has_reflection));
    $if(!rejected) {
      const Bool is_dispersive =
          has_disp ? (dispersion_abbe > 0.0f) : Bool{false};
      const auto eta_lambda =
          has_disp
              ? spectrum.lane_iors(microfacet.ior, dispersion_abbe, swl.lambdas)
              : spectrum.constant(microfacet.ior);
      const Float refl_prob = xyz3_lobe_reflection_probability(
          kernel_globals, closure, cosine_incoming, eta_lambda, spectrum, swl,
          is_dispersive, Bool{false});
      $if(is_transmission & is_dispersive) {
        const auto alpha_squared = microfacet.alpha_x * microfacet.alpha_y;
        const auto lambda_incoming =
            microfacet_lambda<Distribution>(alpha_squared, cosine_incoming);
        const auto lambda_outgoing =
            microfacet_lambda<Distribution>(alpha_squared, cosine_outgoing);
        const auto trans_eval =
            xyz3_rough_dispersive_transmission_eval<Distribution>(
                kernel_globals, closure, wi, wo, spectrum, swl, eta_lambda,
                refl_prob, cosine_incoming, lambda_incoming, lambda_outgoing);
        result.value = trans_eval.value;
        result.pdf = trans_eval.pdf;
        *result.lane_pdf = trans_eval.lane_pdf.has_value()
                               ? *trans_eval.lane_pdf
                               : spectrum.constant(trans_eval.pdf);
      }
      $else {
        const Float eta_hero = eta_lambda.hero();
        const Float3 raw_h =
            select(wi + wo,
                   select(-(eta_hero * wo + wi), eta_hero * wo + wi,
                          eta_hero < 1.0f),
                   is_transmission);
        const Float len2_h = dot(raw_h, raw_h);
        $if(len2_h > 1.0e-12f) {
          const Float inverse_half_length = rsqrt(len2_h);
          const Float3 half_vector = raw_h * inverse_half_length;
          const auto cosine_normal_half = dot(normal, half_vector);
          const auto cosine_half_incoming = dot(half_vector, wi);
          const auto valid_h = select(
              Bool{true},
              (cosine_normal_half > 0.0f) & (cosine_half_incoming > 0.0f) &
                  (dot(half_vector, wo) < 0.0f),
              is_transmission);
          $if(valid_h) {
            const auto fresnel = shaders::closure::microfacet_fresnel_spectral(
                kernel_globals, closure, cosine_half_incoming, eta_lambda,
                spectrum, swl, is_dispersive, true);
            const auto active_lobe =
                spec_select(fresnel.reflectance, fresnel.transmittance,
                            is_transmission);
            $if(any_nonzero(active_lobe)) {
              Float distribution;
              Float lambda_incoming;
              Float lambda_outgoing;
              const auto eval_isotropic = [&] {
                const auto alpha_squared =
                    microfacet.alpha_x * microfacet.alpha_y;
                distribution = microfacet_distribution<Distribution>(
                    kernel_globals, closure, alpha_squared,
                    cosine_normal_half, half_vector);
                lambda_incoming = microfacet_lambda<Distribution>(
                    alpha_squared, cosine_incoming);
                lambda_outgoing = microfacet_lambda<Distribution>(
                    alpha_squared, cosine_outgoing);
              };
              if (!may_anisotropic) {
                eval_isotropic();
              } else {
                $if(microfacet.alpha_x == microfacet.alpha_y) {
                  eval_isotropic();
                }
                $else {
                  const auto basis =
                      sample_mapping::make_orthonormals_tangent(
                          normal, microfacet.T);
                  const auto local_half = make_float3(
                      dot(basis.tangent, half_vector),
                      dot(basis.bitangent, half_vector), cosine_normal_half);
                  const auto local_incoming = make_float3(
                      dot(basis.tangent, wi), dot(basis.bitangent, wi),
                      cosine_incoming);
                  const auto local_outgoing = make_float3(
                      dot(basis.tangent, wo), dot(basis.bitangent, wo),
                      cosine_outgoing);
                  distribution =
                      microfacet_anisotropic_distribution<Distribution>(
                          microfacet.alpha_x, microfacet.alpha_y, local_half);
                  lambda_incoming =
                      microfacet_anisotropic_lambda<Distribution>(
                          microfacet.alpha_x, microfacet.alpha_y,
                          local_incoming);
                  lambda_outgoing =
                      microfacet_anisotropic_lambda<Distribution>(
                          microfacet.alpha_x, microfacet.alpha_y,
                          local_outgoing);
                };
              }
              const auto common = distribution / cosine_incoming *
                  select(DeviceMicrofacet::reflection_jacobian,
                         DeviceMicrofacet::refraction_jacobian_from_length(
                             cosine_half_incoming, dot(half_vector, wo), eta_hero * inverse_half_length),
                         is_transmission);
              const auto lobe_probability =
                  select(refl_prob, 1.0f - refl_prob, is_transmission);
              result.pdf = DeviceMicrofacet::mask_visible(common * lobe_probability, lambda_incoming);
              *result.lane_pdf = spectrum.constant(result.pdf);
              result.value = DeviceMicrofacet::mask_correlated(
                  active_lobe * common, lambda_outgoing, lambda_incoming);
            };
          };
        };
      };
    };
    return result;
  }

  const auto is_transmission = cosine_outgoing < 0.0f;
  const auto has_reflection =
      !closure_type::is_refraction_microfacet(closure.common.type);
  const auto has_transmission =
      closure_type::is_glass_microfacet(closure.common.type) |
      !has_reflection;
  const auto rejected =
      (cosine_incoming <= 0.0f) |
      roughness_is_almost_specular(microfacet) |
      (is_transmission & !has_transmission) |
      ((!is_transmission) & (!has_reflection));

  $if(!rejected) {
    const Bool is_dispersive = has_disp ? (dispersion_abbe > 0.0f) : Bool{false};
    const auto eta_lambda =
        has_disp
            ? spectrum.lane_iors(microfacet.ior, dispersion_abbe, swl.lambdas)
            : spectrum.constant(microfacet.ior);
    const Float eta_hero = eta_lambda.hero();
    const Float3 ht = eta_hero * wo + wi;
    const auto raw_half = select(wi + wo, select(-ht, ht, eta_hero < 1.0f),
                                 is_transmission);
    const auto inverse_half_length =
        safe_inverse_sqrt(dot(raw_half, raw_half));
    const auto half_vector = raw_half * inverse_half_length;
    const auto cosine_half_incoming = dot(half_vector, wi);
    const auto fresnel = shaders::closure::microfacet_fresnel_spectral(
        kernel_globals, closure, cosine_half_incoming, eta_lambda, spectrum,
        swl, is_dispersive, true);
    const auto hero_tir =
        is_transmission & is_dispersive & (fresnel.transmittance.hero() <= 0.0f);
    const auto fresnel_is_zero =
        hero_tir |
        ((!any_nonzero(fresnel.reflectance)) &
         (!any_nonzero(fresnel.transmittance)));

    $if(!fresnel_is_zero) {
      const auto cosine_normal_half = dot(normal, half_vector);
      Float distribution;
      Float lambda_incoming;
      Float lambda_outgoing;
      const auto eval_isotropic = [&] {
        const auto alpha_squared =
            microfacet.alpha_x * microfacet.alpha_y;
        distribution = microfacet_distribution<Distribution>(
            kernel_globals, closure, alpha_squared,
            cosine_normal_half, half_vector);
        lambda_incoming = microfacet_lambda<Distribution>(
            alpha_squared, cosine_incoming);
        lambda_outgoing = microfacet_lambda<Distribution>(
            alpha_squared, cosine_outgoing);
      };
      if (!may_anisotropic) {
        eval_isotropic();
      } else {
        $if(microfacet.alpha_x == microfacet.alpha_y) {
          eval_isotropic();
        }
        $else {
          const auto basis = sample_mapping::make_orthonormals_tangent(
              normal, microfacet.T);
          const auto local_half = make_float3(
              dot(basis.tangent, half_vector),
              dot(basis.bitangent, half_vector), cosine_normal_half);
          const auto local_incoming = make_float3(
              dot(basis.tangent, wi), dot(basis.bitangent, wi),
              cosine_incoming);
          const auto local_outgoing = make_float3(
              dot(basis.tangent, wo), dot(basis.bitangent, wo),
              cosine_outgoing);
          distribution = microfacet_anisotropic_distribution<Distribution>(
              microfacet.alpha_x, microfacet.alpha_y, local_half);
          lambda_incoming = microfacet_anisotropic_lambda<Distribution>(
              microfacet.alpha_x, microfacet.alpha_y, local_incoming);
          lambda_outgoing = microfacet_anisotropic_lambda<Distribution>(
              microfacet.alpha_x, microfacet.alpha_y, local_outgoing);
        };
      }

      Float jacobian = DeviceMicrofacet::reflection_jacobian;
      $if(is_transmission) {
        jacobian = DeviceMicrofacet::refraction_jacobian_from_length(
            cosine_half_incoming, dot(half_vector, wo), eta_hero * inverse_half_length);
      };
      const auto common = distribution / cosine_incoming * jacobian;
      const auto refl_mass =
          average(fresnel.reflectance, swl.secondary_terminated);
      const auto total_mass = average(
          fresnel.reflectance + fresnel.transmittance,
          swl.secondary_terminated);
      const auto reflection_probability =
          select(0.0f, refl_mass / total_mass, total_mass > 0.0f);
      const auto lobe_probability =
          select(reflection_probability, 1.0f - reflection_probability,
                 is_transmission);
      result.pdf = DeviceMicrofacet::mask_visible(common * lobe_probability, lambda_incoming);
      const auto factor = DeviceMicrofacet::mask_correlated(common, lambda_outgoing, lambda_incoming);
      auto lobe_f = spec_select(fresnel.reflectance, fresnel.transmittance,
                                is_transmission) *
                    factor;
      if (has_disp) {
        const Float hero_scale =
            select(static_cast<float>(spectrum.dimension()), 1.0f,
                   swl.secondary_terminated);
        auto disp_trans = spectrum.zero();
        disp_trans.set_lane(0u, lobe_f.hero() * hero_scale);
        lobe_f = spec_select(lobe_f, disp_trans,
                             is_transmission & is_dispersive);
      }
      result.value = lobe_f;
    };
  };
  return result;
}

template<MicrofacetDistribution Distribution>
[[nodiscard]] BsdfSpectralSample microfacet_sample_spectral_impl(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> geometric_normal, Expr<luisa::float3> wi,
    Expr<luisa::float3> random,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    Expr<float> dispersion_abbe, bool allow_transmission = true) noexcept {
  using Usage = compiler::svm::ClosureUsage;
  const auto usage = kernel_globals.closure_usage();
  constexpr auto trans_mask =
      Distribution == MicrofacetDistribution::ggx
          ? (Usage::bit(closure_type::type_microfacet_ggx_refraction) |
             Usage::bit(closure_type::type_microfacet_ggx_glass) |
             Usage::bit(closure_type::type_microfacet_multi_ggx_glass))
          : (Usage::bit(closure_type::type_microfacet_beckmann_refraction) |
             Usage::bit(closure_type::type_microfacet_beckmann_glass));
  const bool may_transmit =
      allow_transmission &&
      (usage.surface_closure_mask & trans_mask) != 0ull;
  const bool may_anisotropic =
      usage.has_fresnel(Usage::fresnel_anisotropic);
  const bool has_disp = kernel_globals.has_dispersive_materials();

  BsdfSpectralSample result{.value = spectrum.zero(),
                            .wo = make_float3(0.0f),
                            .pdf = 0.0f,
                            .sampled_roughness = make_float2(0.0f),
                            .eta = 0.0f,
                            .label = closure_type::label_none,
                            .terminated_secondary = false};
  if (kernel_globals.xyz3_rough_dispersion()) {
    result.lane_pdf.emplace(spectrum.zero());
  }
  const auto &microfacet = closure.param;
  const auto normal = closure.common.N;
  const auto cosine_incoming = dot(normal, wi);
  $if(cosine_incoming > 0.0f) {
    Bool singular = roughness_is_almost_specular(microfacet);
    Float3 half_vector;
    Float3 local_half = make_float3(0.0f);
    Float3 local_incoming = make_float3(0.0f);
    $if(singular) { half_vector = normal; }
    $else {
      Float3 basis_x;
      Float3 basis_y;
      if (!may_anisotropic) {
        const auto basis = sample_mapping::make_orthonormals(normal);
        basis_x = basis.tangent;
        basis_y = basis.bitangent;
      } else {
        $if(microfacet.alpha_x == microfacet.alpha_y) {
          const auto basis = sample_mapping::make_orthonormals(normal);
          basis_x = basis.tangent;
          basis_y = basis.bitangent;
        }
        $else {
          const auto basis = sample_mapping::make_orthonormals_tangent(
              normal, microfacet.T);
          basis_x = basis.tangent;
          basis_y = basis.bitangent;
        };
      }
      local_incoming = make_float3(dot(basis_x, wi), dot(basis_y, wi),
                                   cosine_incoming);
      if constexpr (Distribution == MicrofacetDistribution::ggx) {
        local_half = psycles::render::shaders::bsdf::sample_ggx_visible_normal_local(
            local_incoming, microfacet.alpha_x, microfacet.alpha_y,
            random.xy());
      } else {
        local_half = psycles::render::shaders::bsdf::sample_beckmann_visible_normal_local(
            local_incoming, microfacet.alpha_x, microfacet.alpha_y,
            random.xy());
      }
      half_vector = local_half.x * basis_x + local_half.y * basis_y +
                    local_half.z * normal;
    };
    const auto cosine_half_incoming = dot(half_vector, wi);

    if (!may_transmit) {
      const auto fresnel = shaders::closure::microfacet_fresnel_spectral(
          kernel_globals, closure, cosine_half_incoming,
          spectrum.constant(microfacet.ior), spectrum, swl, false, false);
      $if(any_nonzero(fresnel.reflectance)) {
        result.wo = DeviceMicrofacet::reflect(wi, half_vector, cosine_half_incoming);
        const auto cosine_outgoing = dot(normal, result.wo);
        const auto cosine_geometric_outgoing =
            dot(geometric_normal, result.wo);
        $if((cosine_geometric_outgoing >= 0.0f) & (cosine_outgoing >= 0.0f)) {
          result.value = fresnel.reflectance;
          result.pdf = 1.0f;
          $if(singular) {
            result.pdf = 1.0e6f;
            result.value *= 1.0e6f;
          }
          $else {
            Float distribution;
            Float lambda_incoming;
            Float lambda_outgoing;
            const auto sample_isotropic = [&] {
              const auto alpha_squared =
                  microfacet.alpha_x * microfacet.alpha_y;
              distribution = microfacet_distribution<Distribution>(
                  kernel_globals, closure, alpha_squared,
                  local_half.z, local_half, true);
              lambda_outgoing = microfacet_lambda<Distribution>(
                  alpha_squared, cosine_outgoing);
              lambda_incoming = microfacet_lambda<Distribution>(
                  alpha_squared, cosine_incoming);
            };
            if (!may_anisotropic) {
              sample_isotropic();
            } else {
              $if(microfacet.alpha_x == microfacet.alpha_y) {
                sample_isotropic();
              }
              $else {
                const auto local_outgoing =
                    DeviceMicrofacet::reflect(local_incoming, local_half, cosine_half_incoming);
                distribution =
                    microfacet_anisotropic_distribution<Distribution>(
                        microfacet.alpha_x, microfacet.alpha_y, local_half);
                lambda_outgoing = microfacet_anisotropic_lambda<Distribution>(
                    microfacet.alpha_x, microfacet.alpha_y, local_outgoing);
                lambda_incoming = microfacet_anisotropic_lambda<Distribution>(
                    microfacet.alpha_x, microfacet.alpha_y, local_incoming);
              };
            }
            const auto common = DeviceMicrofacet::reflection_jacobian * distribution / cosine_incoming;
            result.pdf = DeviceMicrofacet::mask_visible(common, lambda_incoming);
            result.value *= DeviceMicrofacet::mask_correlated(common, lambda_incoming, lambda_outgoing);
          };
          if (result.lane_pdf.has_value()) {
            *result.lane_pdf = spectrum.constant(result.pdf);
          }
          result.sampled_roughness =
              make_float2(microfacet.alpha_x, microfacet.alpha_y);
          result.eta = 1.0f;
          result.label = closure_type::label_reflect |
                         select(closure_type::label_glossy,
                                closure_type::label_singular, singular);
        };
      };
      return;
    }

    if (kernel_globals.xyz3_rough_dispersion()) {
      const Bool is_dispersive =
          has_disp ? (dispersion_abbe > 0.0f) : Bool{false};
      const auto eta_lambda =
          has_disp
              ? spectrum.lane_iors(microfacet.ior, dispersion_abbe, swl.lambdas)
              : spectrum.constant(microfacet.ior);
      const Float eta = eta_lambda.hero();
      const Float inverse_eta = safe_divide(1.0f, eta);
      const auto fresnel = shaders::closure::microfacet_fresnel_spectral(
          kernel_globals, closure, cosine_half_incoming, eta_lambda, spectrum,
          swl, is_dispersive, true);
      const auto fresnel_is_zero =
          (!any_nonzero(fresnel.reflectance)) &
          (!any_nonzero(fresnel.transmittance));
      $if(!fresnel_is_zero) {
        const Float reflection_probability = xyz3_lobe_reflection_probability(
            kernel_globals, closure, cosine_incoming, eta_lambda, spectrum, swl,
            is_dispersive, singular);
        const auto refract = random.z >= reflection_probability;
        const auto hero_tir =
            refract & (fresnel.transmittance.hero() <= 0.0f);
        $if(!hero_tir) {
          const Float cos_t = fresnel.cosine_transmitted.hero();
          $if(refract) {
            result.wo =
                DeviceMicrofacet::refract_scaled(inverse_eta * wi, half_vector,
                                           inverse_eta * cosine_half_incoming, cos_t);
          }
          $else {
            result.wo = DeviceMicrofacet::reflect(wi, half_vector, cosine_half_incoming);
          };
          const auto cosine_outgoing = dot(normal, result.wo);
          const auto cosine_geometric_outgoing =
              dot(geometric_normal, result.wo);
          const auto wrong_hemisphere =
              ((cosine_geometric_outgoing < 0.0f) != refract) |
              ((cosine_outgoing < 0.0f) != refract);
          $if(!wrong_hemisphere) {
            singular |= refract & (abs(eta - 1.0f) < 1.0e-4f);
            $if(singular) {
              $if(refract) {
                const Bool collapse = is_dispersive;
                result.terminated_secondary = collapse;
                auto collapsed_t = fresnel.transmittance * 1.0e6f;
                collapsed_t.terminate_secondary();
                result.value = spec_select(
                    fresnel.transmittance * 1.0e6f, collapsed_t, collapse);
                result.pdf = (1.0f - reflection_probability) * 1.0e6f;
              }
              $else {
                result.value = fresnel.reflectance * 1.0e6f;
                result.pdf = reflection_probability * 1.0e6f;
              };
              *result.lane_pdf = spectrum.constant(result.pdf);
            }
            $else {
              Float distribution;
              Float lambda_incoming;
              Float lambda_outgoing;
              const auto sample_isotropic = [&] {
                const auto alpha_squared =
                    microfacet.alpha_x * microfacet.alpha_y;
                distribution = microfacet_distribution<Distribution>(
                    kernel_globals, closure, alpha_squared,
                    local_half.z, local_half, true);
                lambda_outgoing = microfacet_lambda<Distribution>(
                    alpha_squared, cosine_outgoing);
                lambda_incoming = microfacet_lambda<Distribution>(
                    alpha_squared, cosine_incoming);
              };
              if (!may_anisotropic) {
                sample_isotropic();
              } else {
                $if(microfacet.alpha_x == microfacet.alpha_y) {
                  sample_isotropic();
                }
                $else {
                  const auto local_outgoing = select(
                      DeviceMicrofacet::reflect(local_incoming, local_half, cosine_half_incoming),
                      DeviceMicrofacet::refract_scaled(inverse_eta * local_incoming, local_half,
                                                 inverse_eta * cosine_half_incoming, cos_t), refract);
                  distribution =
                      microfacet_anisotropic_distribution<Distribution>(
                          microfacet.alpha_x, microfacet.alpha_y, local_half);
                  lambda_outgoing =
                      microfacet_anisotropic_lambda<Distribution>(
                          microfacet.alpha_x, microfacet.alpha_y,
                          local_outgoing);
                  lambda_incoming =
                      microfacet_anisotropic_lambda<Distribution>(
                          microfacet.alpha_x, microfacet.alpha_y,
                          local_incoming);
                };
              }
              $if(refract & is_dispersive) {
                const auto trans_eval =
                    xyz3_rough_dispersive_transmission_eval<Distribution>(
                        kernel_globals, closure, wi, result.wo, spectrum, swl,
                        eta_lambda, reflection_probability, cosine_incoming,
                        lambda_incoming, lambda_outgoing);
                result.value = trans_eval.value;
                result.pdf = trans_eval.pdf;
                *result.lane_pdf = trans_eval.lane_pdf.has_value()
                                       ? *trans_eval.lane_pdf
                                       : spectrum.constant(trans_eval.pdf);
              }
              $else {
                const auto lobe_prob = select(
                    reflection_probability, 1.0f - reflection_probability,
                    refract);
                const auto lobe_fresnel = spec_select(
                    fresnel.reflectance, fresnel.transmittance, refract);
                Float jacobian = DeviceMicrofacet::reflection_jacobian;
                $if(refract) {
                  jacobian = DeviceMicrofacet::refraction_jacobian(
                      cosine_half_incoming, cos_t, cosine_half_incoming * inverse_eta);
                };
                const auto common = distribution / cosine_incoming * jacobian;
                result.pdf = DeviceMicrofacet::mask_visible(common * lobe_prob, lambda_incoming);
                *result.lane_pdf = spectrum.constant(result.pdf);
                result.value = DeviceMicrofacet::mask_correlated(
                    lobe_fresnel * common, lambda_incoming, lambda_outgoing);
              };
            };
            result.sampled_roughness =
                make_float2(microfacet.alpha_x, microfacet.alpha_y);
            result.eta = select(1.0f, eta, refract);
            result.label =
                select(closure_type::label_reflect,
                       closure_type::label_transmit, refract) |
                select(closure_type::label_glossy,
                       closure_type::label_singular, singular);
          };
        };
      };
      return;
    }

    const Bool is_dispersive = has_disp ? (dispersion_abbe > 0.0f) : Bool{false};
    const auto eta_lambda =
        has_disp
            ? spectrum.lane_iors(microfacet.ior, dispersion_abbe, swl.lambdas)
            : spectrum.constant(microfacet.ior);
    const Float eta = eta_lambda.hero();
    const Float inverse_eta = safe_divide(1.0f, eta);
    const auto fresnel = shaders::closure::microfacet_fresnel_spectral(
        kernel_globals, closure, cosine_half_incoming, eta_lambda, spectrum,
        swl, is_dispersive, true);
    const auto fresnel_is_zero =
        (!any_nonzero(fresnel.reflectance)) &
        (!any_nonzero(fresnel.transmittance));
    $if(!fresnel_is_zero) {
      const auto refl_mass =
          average(fresnel.reflectance, swl.secondary_terminated);
      const auto total_mass = average(
          fresnel.reflectance + fresnel.transmittance,
          swl.secondary_terminated);
      const auto reflection_probability =
          select(0.0f, refl_mass / total_mass, total_mass > 0.0f);
      const auto refract = random.z >= reflection_probability;
      const auto hero_tir =
          refract & is_dispersive & (fresnel.transmittance.hero() <= 0.0f);
      $if(!hero_tir) {
        const Float cos_t = fresnel.cosine_transmitted.hero();
        $if(refract) {
          result.wo =
              DeviceMicrofacet::refract_scaled(inverse_eta * wi, half_vector,
                                         inverse_eta * dot(half_vector, wi), cos_t);
        }
        $else {
          result.wo = DeviceMicrofacet::reflect(wi, half_vector, cosine_half_incoming);
        };

        const auto cosine_outgoing = dot(normal, result.wo);
        const auto cosine_geometric_outgoing =
            dot(geometric_normal, result.wo);
        const auto wrong_hemisphere =
            ((cosine_geometric_outgoing < 0.0f) != refract) |
            ((cosine_outgoing < 0.0f) != refract);
        $if(!wrong_hemisphere) {
          $if(refract) {
            result.value = fresnel.transmittance;
            result.pdf = 1.0f - reflection_probability;
            singular |= abs(eta - 1.0f) < 1.0e-4f;
          }
          $else {
            result.value = fresnel.reflectance;
            result.pdf = reflection_probability;
          };

          $if(singular) {
            result.pdf *= 1.0e6f;
            result.value *= 1.0e6f;
          }
          $else {
            Float distribution;
            Float lambda_incoming;
            Float lambda_outgoing;
            const auto sample_isotropic = [&] {
              const auto alpha_squared =
                  microfacet.alpha_x * microfacet.alpha_y;
              distribution = microfacet_distribution<Distribution>(
                  kernel_globals, closure, alpha_squared,
                  local_half.z, local_half, true);
              lambda_outgoing = microfacet_lambda<Distribution>(
                  alpha_squared, cosine_outgoing);
              lambda_incoming = microfacet_lambda<Distribution>(
                  alpha_squared, cosine_incoming);
            };
            if (!may_anisotropic) {
              sample_isotropic();
            } else {
              $if(microfacet.alpha_x == microfacet.alpha_y) {
                sample_isotropic();
              }
              $else {
                const auto local_outgoing = select(
                    DeviceMicrofacet::reflect(local_incoming, local_half, cosine_half_incoming),
                    DeviceMicrofacet::refract_scaled(inverse_eta * local_incoming, local_half,
                                               inverse_eta * cosine_half_incoming, cos_t), refract);
                distribution =
                    microfacet_anisotropic_distribution<Distribution>(
                        microfacet.alpha_x, microfacet.alpha_y, local_half);
                lambda_outgoing = microfacet_anisotropic_lambda<Distribution>(
                    microfacet.alpha_x, microfacet.alpha_y, local_outgoing);
                lambda_incoming = microfacet_anisotropic_lambda<Distribution>(
                    microfacet.alpha_x, microfacet.alpha_y, local_incoming);
              };
            }
            Float jacobian = DeviceMicrofacet::reflection_jacobian;
            $if(refract) {
              jacobian = DeviceMicrofacet::refraction_jacobian(
                  cosine_half_incoming, cos_t, cosine_half_incoming * inverse_eta);
            };
            const auto common = distribution / cosine_incoming * jacobian;
            result.pdf *= DeviceMicrofacet::mask_visible(common, lambda_incoming);
            result.value *= DeviceMicrofacet::mask_correlated(common, lambda_incoming, lambda_outgoing);
          };

          if (has_disp) {
            const Bool terminate = refract & is_dispersive;
            result.terminated_secondary = terminate;
            auto collapsed_val = result.value;
            collapsed_val.terminate_secondary();
            result.value = spec_select(result.value, collapsed_val, terminate);
          }

          result.sampled_roughness =
              make_float2(microfacet.alpha_x, microfacet.alpha_y);
          result.eta = select(1.0f, eta, refract);
          result.label =
              select(closure_type::label_reflect,
                     closure_type::label_transmit, refract) |
              select(closure_type::label_glossy,
                     closure_type::label_singular, singular);
        };
      };
    };
  };
  return result;
}

} // namespace

BsdfEvaluation bsdf_microfacet_ggx_eval(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> wi, Expr<luisa::float3> wo) noexcept {
  return ggx_eval(kernel_globals, closure, wi, wo, true);
}

BsdfEvaluation bsdf_microfacet_ggx_eval(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetConductorClosure &closure,
    Expr<luisa::float3> wi, Expr<luisa::float3> wo) noexcept {
  return ggx_eval(kernel_globals, closure, wi, wo, false);
}

BsdfEvaluation bsdf_microfacet_ggx_eval(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetF82TintClosure &closure,
    Expr<luisa::float3> wi, Expr<luisa::float3> wo) noexcept {
  return ggx_eval(kernel_globals, closure, wi, wo, false);
}

BsdfSample bsdf_microfacet_ggx_sample(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> Ng, Expr<luisa::float3> wi,
    Expr<luisa::float3> random) noexcept {
  return ggx_sample(kernel_globals, closure, Ng, wi, random, true);
}

BsdfSample bsdf_microfacet_ggx_sample(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetConductorClosure &closure, Expr<luisa::float3> Ng,
    Expr<luisa::float3> wi, Expr<luisa::float3> random) noexcept {
  return ggx_sample(kernel_globals, closure, Ng, wi, random, false);
}

BsdfSample bsdf_microfacet_ggx_sample(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetF82TintClosure &closure, Expr<luisa::float3> Ng,
    Expr<luisa::float3> wi, Expr<luisa::float3> random) noexcept {
  return ggx_sample(kernel_globals, closure, Ng, wi, random, false);
}

BsdfEvaluation bsdf_microfacet_beckmann_eval(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> wi, Expr<luisa::float3> wo) noexcept {
  return microfacet_eval<MicrofacetDistribution::beckmann>(
      kernel_globals, closure, wi, wo);
}

BsdfEvaluation bsdf_microfacet_beckmann_eval(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetConductorClosure &closure,
    Expr<luisa::float3> wi, Expr<luisa::float3> wo) noexcept {
  return microfacet_eval<MicrofacetDistribution::beckmann>(
      kernel_globals, closure, wi, wo);
}

BsdfEvaluation bsdf_microfacet_beckmann_eval(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetF82TintClosure &closure,
    Expr<luisa::float3> wi, Expr<luisa::float3> wo) noexcept {
  return microfacet_eval<MicrofacetDistribution::beckmann>(
      kernel_globals, closure, wi, wo);
}

BsdfSample bsdf_microfacet_beckmann_sample(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> Ng, Expr<luisa::float3> wi,
    Expr<luisa::float3> random) noexcept {
  return microfacet_sample<MicrofacetDistribution::beckmann>(
      kernel_globals, closure, Ng, wi, random);
}

BsdfSample bsdf_microfacet_beckmann_sample(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetConductorClosure &closure, Expr<luisa::float3> Ng,
    Expr<luisa::float3> wi, Expr<luisa::float3> random) noexcept {
  return microfacet_sample<MicrofacetDistribution::beckmann>(
      kernel_globals, closure, Ng, wi, random);
}

BsdfSample bsdf_microfacet_beckmann_sample(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetF82TintClosure &closure, Expr<luisa::float3> Ng,
    Expr<luisa::float3> wi, Expr<luisa::float3> random) noexcept {
  return microfacet_sample<MicrofacetDistribution::beckmann>(
      kernel_globals, closure, Ng, wi, random);
}

namespace {

// Thin glass has a unit-index, untinted flipped GGX kernel. Spectral and
// RGB branch weights (including absorption) live on the closure itself.
[[nodiscard]] bool has_sheet_scatter(const shaders::KernelGlobals &kg,
                                     const shaders::MicrofacetClosure &closure) noexcept {
  using Usage = compiler::svm::ClosureUsage;
  return closure.storage != nullptr &&
         kg.closure_usage().has_principled(Usage::principled_sheet_multi);
}

// Sampling proportions 1 : scatter. Both proposals are continuous and
// belong to the same glossy transmission event, including for ray masks.
template<typename Result>
void combine_sheet_scatter(Result &result, Expr<float> scatter,
                           Expr<float> cosine) noexcept {
  const auto broad = scatter * max(0.0f, cosine) * psycles::core::inverse_pi;
  result.value += make_float3(broad);
  result.pdf = (result.pdf + broad) / (1.0f + scatter);
}

} // namespace

BsdfEvaluation bsdf_thin_glass_transmission_eval(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> wi, Expr<luisa::float3> wo) noexcept {
  const auto N = closure.common.N;
  auto result = bsdf_microfacet_ggx_eval(kernel_globals, closure, reflect(wi, N), wo);
  if (has_sheet_scatter(kernel_globals, closure)) {
    const auto scatter = closure.storage->thin_glass_scatter(closure.storage_index);
    $if((scatter > 0.0f) & (dot(N, wi) < 0.0f) & !roughness_is_almost_specular(closure.param)) {
      combine_sheet_scatter(result, scatter, dot(N, wo));
    };
  }
  return result;
}

BsdfSample bsdf_thin_glass_transmission_sample(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> Ng, Expr<luisa::float3> wi,
    Expr<luisa::float3> random) noexcept {
  BsdfSample result{.value = make_float3(0.0f),
                    .wo = make_float3(0.0f),
                    .pdf = 0.0f,
                    .sampled_roughness = make_float2(0.0f),
                    .eta = 0.0f,
                    .label = closure_type::label_none};
  $if(roughness_is_almost_specular(closure.param)) {
    result.value = make_float3(1.0e6f);
    result.wo = -wi;
    result.pdf = 1.0e6f;
    result.sampled_roughness = make_float2(0.0f);
    result.eta = 1.0f;
    result.label = closure_type::label_transmit |
                   closure_type::label_singular;
  }
  $else {
    const auto N = closure.common.N;
    const auto sample_peak = [&] {
      result = bsdf_microfacet_ggx_sample(
          kernel_globals, closure, -Ng, reflect(wi, N), random);
      $if(result.label != closure_type::label_none) {
        result.label = closure_type::label_transmit |
                       closure_type::label_glossy;
      };
    };
    if (has_sheet_scatter(kernel_globals, closure)) {
      const auto scatter = closure.storage->thin_glass_scatter(closure.storage_index);
      // Fresnel is resolved at setup. The peak only consumes random.xy.
      $if(random.z * (1.0f + scatter) < scatter) {
        const auto hemi = sample_mapping::sample_cosine_hemisphere(N, random.xy());
        $if((dot(N, wi) < 0.0f) & (dot(Ng, hemi.direction) < 0.0f)) {
          const auto peak = bsdf_microfacet_ggx_eval(
              kernel_globals, closure, reflect(wi, N), hemi.direction);
          result.value = peak.value;
          result.wo = hemi.direction;
          result.pdf = peak.pdf;
          result.sampled_roughness = make_float2(1.0f);
          result.eta = 1.0f;
          result.label = closure_type::label_transmit | closure_type::label_glossy;
        };
      }
      $else { sample_peak(); };
      $if((result.label != closure_type::label_none) & (scatter > 0.0f)) {
        combine_sheet_scatter(result, scatter, dot(N, result.wo));
      };
    } else {
      sample_peak();
    }
  };
  return result;
}

BsdfSpectralEvaluation bsdf_microfacet_ggx_eval_spectral(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> wi, Expr<luisa::float3> wo,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    Expr<float> dispersion_abbe) noexcept {
  auto result = microfacet_eval_spectral_impl<MicrofacetDistribution::ggx>(
      kernel_globals, closure, wi, wo, spectrum, swl, dispersion_abbe, true);
  result.value *= closure.param.energy_scale;
  return result;
}

BsdfSpectralSample bsdf_microfacet_ggx_sample_spectral(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> Ng, Expr<luisa::float3> wi, Expr<luisa::float3> random,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    Expr<float> dispersion_abbe) noexcept {
  auto result = microfacet_sample_spectral_impl<MicrofacetDistribution::ggx>(
      kernel_globals, closure, Ng, wi, random, spectrum, swl, dispersion_abbe,
      true);
  result.value *= closure.param.energy_scale;
  return result;
}

BsdfSpectralEvaluation bsdf_microfacet_beckmann_eval_spectral(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> wi, Expr<luisa::float3> wo,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    Expr<float> dispersion_abbe) noexcept {
  return microfacet_eval_spectral_impl<MicrofacetDistribution::beckmann>(
      kernel_globals, closure, wi, wo, spectrum, swl, dispersion_abbe, true);
}

BsdfSpectralSample bsdf_microfacet_beckmann_sample_spectral(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> Ng, Expr<luisa::float3> wi, Expr<luisa::float3> random,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    Expr<float> dispersion_abbe) noexcept {
  return microfacet_sample_spectral_impl<MicrofacetDistribution::beckmann>(
      kernel_globals, closure, Ng, wi, random, spectrum, swl, dispersion_abbe,
      true);
}

BsdfSpectralEvaluation bsdf_thin_glass_transmission_eval_spectral(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> wi, Expr<luisa::float3> wo,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    Expr<float> dispersion_abbe) noexcept {
  if (has_sheet_scatter(kernel_globals, closure)) {
    const auto neutral = bsdf_thin_glass_transmission_eval(kernel_globals, closure, wi, wo);
    BsdfSpectralEvaluation result{.value = spectrum.constant(neutral.value.x), .pdf = neutral.pdf};
    if (kernel_globals.xyz3_rough_dispersion()) {
      result.lane_pdf.emplace(spectrum.constant(neutral.pdf));
    }
    return result;
  }
  return bsdf_microfacet_ggx_eval_spectral(
      kernel_globals, closure, reflect(wi, closure.common.N), wo, spectrum, swl,
      dispersion_abbe);
}

BsdfSpectralSample bsdf_thin_glass_transmission_sample_spectral(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> Ng, Expr<luisa::float3> wi, Expr<luisa::float3> random,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    Expr<float> dispersion_abbe) noexcept {
  if (has_sheet_scatter(kernel_globals, closure)) {
    const auto neutral =
        bsdf_thin_glass_transmission_sample(kernel_globals, closure, Ng, wi, random);
    BsdfSpectralSample result{.value = spectrum.constant(neutral.value.x),
                              .wo = neutral.wo,
                              .pdf = neutral.pdf,
                              .sampled_roughness = neutral.sampled_roughness,
                              .eta = neutral.eta,
                              .label = neutral.label,
                              .terminated_secondary = false};
    if (kernel_globals.xyz3_rough_dispersion()) {
      result.lane_pdf.emplace(spectrum.constant(neutral.pdf));
    }
    return result;
  }
  BsdfSpectralSample result{.value = spectrum.zero(),
                            .wo = make_float3(0.0f),
                            .pdf = 0.0f,
                            .sampled_roughness = make_float2(0.0f),
                            .eta = 0.0f,
                            .label = closure_type::label_none,
                            .terminated_secondary = false};
  if (kernel_globals.xyz3_rough_dispersion()) {
    result.lane_pdf.emplace(spectrum.zero());
  }
  $if(roughness_is_almost_specular(closure.param)) {
    result.value = spectrum.constant(1.0e6f);
    result.wo = -wi;
    result.pdf = 1.0e6f;
    result.sampled_roughness = make_float2(0.0f);
    result.eta = 1.0f;
    result.label =
        closure_type::label_transmit | closure_type::label_singular;
    if (result.lane_pdf.has_value()) {
      *result.lane_pdf = spectrum.constant(1.0e6f);
    }
  }
  $else {
    const auto tmp = bsdf_microfacet_ggx_sample_spectral(
        kernel_globals, closure, -Ng, reflect(wi, closure.common.N), random,
        spectrum, swl, dispersion_abbe);
    result.value = tmp.value;
    result.wo = tmp.wo;
    result.pdf = tmp.pdf;
    result.sampled_roughness = tmp.sampled_roughness;
    result.eta = tmp.eta;
    result.label = tmp.label;
    result.terminated_secondary = tmp.terminated_secondary;
    if (result.lane_pdf.has_value()) {
      *result.lane_pdf =
          tmp.lane_pdf.has_value() ? *tmp.lane_pdf : spectrum.constant(tmp.pdf);
    }
    $if(result.label != closure_type::label_none) {
      result.label =
          closure_type::label_transmit | closure_type::label_glossy;
    };
  };
  return result;
}

} // namespace psycles::render::shaders::bsdf
