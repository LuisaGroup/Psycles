/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "cycles_svm_bsdf.h"

#include <luisa/dsl/sugar.h>
#include <psycles/luisa/cycles_closure.h>
#include <psycles/luisa/cycles_fast_math.h>

#include <initializer_list>
#include <utility>

#include "cycles_svm_ashikhmin_shirley.h"
#include "cycles_svm_hair.h"
#include "cycles_svm_microfacet.h"
#include "cycles_svm_microfacet_scattering.h"
#include "cycles_svm_principled_hair_chiang.h"
#include "cycles_svm_principled_hair_huang.h"
#include "cycles_svm_ray_portal.h"
#include "cycles_svm_sheen.h"
#include "cycles_svm_simple_closure.h"
#include "cycles_svm_toon.h"
#include "cycles_svm_measured.h"
#include "cycles_svm_scattering.h"

namespace psycles::luisa_backend::cycles_svm::detail {

using namespace luisa::compute;
namespace closure_type = ::psycles::luisa_backend::cycles_closure;

namespace {

[[nodiscard]] constexpr bool closure_enabled(ClosureTypeMask mask,
                                             std::uint32_t type) noexcept {
  return type < 64u && (mask & (ClosureTypeMask{1u} << type)) != 0u;
}

// Cycles uses several labels for one body. Filter labels at JIT time, then
// record that body once; this helper creates no device callable or predicate.
template <typename Body>
void closure_cases(ClosureTypeMask mask,
                   std::initializer_list<std::uint32_t> types,
                   Body&& body) noexcept {
  luisa::vector<std::uint32_t> enabled;
  enabled.reserve(types.size());
  for (auto type : types) {
    if (closure_enabled(mask, type)) {
      enabled.emplace_back(type);
    }
  }
  if (!enabled.empty()) {
    luisa::compute::detail::SwitchCaseStmtBuilder{
        luisa::span<const std::uint32_t>{enabled}} %
        std::forward<Body>(body);
  }
}

template<typename Body>
void scattering_cases(ClosureTypeMask mask,Body &&body) noexcept {
  closure_cases(mask, {closure_type::type_scattering_dielectric,
                       closure_type::type_scattering_thin_dielectric,
                       closure_type::type_scattering_conductor,
                       closure_type::type_scattering_coated_diffuse,
                       closure_type::type_scattering_coated_conductor,
                       closure_type::type_scattering_fiber,
                       closure_type::type_scattering_diffuse_transmission,
                       closure_type::type_scattering_subsurface,
                       closure_type::type_scattering_fresnel_exit},
                std::forward<Body>(body));
}

[[nodiscard]] constexpr ClosureTypeMask
closure_bit(std::uint32_t type) noexcept {
  return ClosureTypeMask{1u} << type;
}

/* Exact CLOSURE_IS_BSDF_MICROFACET interval members, including the two
 * authoring-only multi-GGX values. Retained SVM closures have already been
 * normalized by setup, but keeping the complete source predicate here makes
 * host reachability pruning commute with Cycles' device classification. */
inline constexpr auto microfacet_type_mask =
    closure_bit(closure_type::type_microfacet_ggx) |
    closure_bit(closure_type::type_microfacet_beckmann) |
    closure_bit(closure_type::type_microfacet_multi_ggx) |
    closure_bit(closure_type::type_ashikhmin_shirley) |
    closure_bit(closure_type::type_microfacet_beckmann_refraction) |
    closure_bit(closure_type::type_microfacet_ggx_refraction) |
    closure_bit(closure_type::type_thin_glass_transmission) |
    closure_bit(closure_type::type_microfacet_beckmann_glass) |
    closure_bit(closure_type::type_microfacet_ggx_glass) |
    closure_bit(closure_type::type_microfacet_multi_ggx_glass);

inline constexpr auto spectral_microfacet_type_mask =
    closure_bit(closure_type::type_microfacet_ggx) |
    closure_bit(closure_type::type_microfacet_ggx_refraction) |
    closure_bit(closure_type::type_microfacet_ggx_glass) |
    closure_bit(closure_type::type_thin_glass_transmission) |
    closure_bit(closure_type::type_microfacet_beckmann) |
    closure_bit(closure_type::type_microfacet_beckmann_refraction) |
    closure_bit(closure_type::type_microfacet_beckmann_glass);

[[nodiscard]] Bool is_diffuse(Expr<std::uint32_t> type) noexcept {
  return (type >= closure_type::type_diffuse) &
         (type <= closure_type::type_translucent);
}

[[nodiscard]] Bool is_singular(Expr<std::uint32_t> type) noexcept {
  return (type == closure_type::type_transparent) |
         (type == closure_type::type_ray_portal);
}

[[nodiscard]] Bool is_microfacet(Expr<std::uint32_t> type) noexcept {
  return ((type >= closure_type::type_microfacet_ggx) &
          (type <= closure_type::type_ashikhmin_shirley)) |
         ((type >= closure_type::type_microfacet_beckmann_refraction) &
          (type <= closure_type::type_thin_glass_transmission)) |
         ((type >= closure_type::type_microfacet_beckmann_glass) &
          (type <= closure_type::type_microfacet_multi_ggx_glass));
}

[[nodiscard]] Bool is_curve(const KernelGlobals &kernel_globals,
                            const ShaderData &shader_data) noexcept {
  if (!kernel_globals.has_curves()) {
    return false;
  }
  return (shader_data.type & primitive_curve) != 0u;
}

[[nodiscard]] Float square(Expr<float> value) noexcept { return value * value; }

// wi points back to the previous vertex, wo towards the newly sampled
// vertex. The value already includes abs(wo.Ns). The refractive half-vector
// Jacobian multiplies BOTH value and solid-angle PDF. Do not move that
// Jacobian here or apply eta^2 to the PDF a second time.
[[nodiscard]] Bool dielectric_interface(Expr<unsigned> type) noexcept {
  return closure_type::is_refraction_microfacet(type) |
         closure_type::is_glass_microfacet(type);
}

template<bool spectral, bool sampling, typename Result>
void transport_value(BsdfTransport transport, const KernelGlobals &kg,
                     const ShaderData &sd, Expr<unsigned> index,
                     const ShaderClosureCommon &common, Expr<luisa::float3> wo,
                     Result &result, const SpectrumInstance *spec = nullptr,
                     const SampledWavelengths *swl = nullptr) noexcept {
  if (transport.legacy()) { return; }

  const auto wi_ns = dot(sd.wi, common.N);
  const auto wo_ns = dot(wo, common.N);
  const Float3 ng = kg.has_curves() ? select(sd.Ng, common.N, is_curve(kg, sd))
                                    : sd.Ng;
  const auto wi_ng = dot(sd.wi, ng);
  const auto wo_ng = dot(wo, ng);
  const auto surface = closure_type::is_reflection_microfacet(common.type) |
                       dielectric_interface(common.type) |
                       (common.type == closure_type::type_thin_glass_transmission);
  // Shading-frame reflection can cross Ng. The adjoint still converts
  // between projected areas, with zero weight at either singular measure.
  const auto valid = select((wi_ns * wi_ng > 0.f) & (wo_ns * wo_ng > 0.f),
                            (wi_ns * wi_ng != 0.f) & (wo_ns * wo_ng != 0.f),
                            common.type == closure_type::type_frame_diffuse);
  if constexpr (sampling) {
    // Cycles represents a microfacet atom with the same proxy in value
    // and PDF. Undo it once. Preserve the Fresnel branch probability.
    const auto delta = (surface & ((result.label & closure_type::label_singular) != 0u)) |
                       ((result.label & closure_type::label_transparent) != 0u);
    $if(delta) {
      result.value *= 1.0e-6f;
      result.pdf *= 1.0e-6f;
      if constexpr (spectral) {
        if (result.lane_pdf) { *result.lane_pdf *= 1.0e-6f; }
      }
    };
  }

  const auto measured = common.type == closure_type::type_measured;
  $if((surface | measured | (closure_type::is_scattering(common.type) &
                   (common.type != closure_type::type_scattering_fiber))) & !valid) {
    result.pdf = 0.0f;
    if constexpr (spectral) {
      result.value = spec->zero();
      if (result.lane_pdf) { *result.lane_pdf = spec->zero(); }
    } else {
      result.value = make_float3(0.0f);
    }
  }
  $else {
    if (transport.mode == TransportMode::importance) {
      // Veach's adjoint shading-normal correction. Apply before combining
      // closures: e.g. a coat and its substrate can have different normals.
      const auto denom = abs(wi_ng * wo_ns);
      const auto ratio = abs(wi_ns * wo_ng) / select(1.0f, denom, denom > 0.0f);
      const auto corrected = select(0.0f, ratio, valid & !luisa::compute::isinf(ratio) & !luisa::compute::isnan(ratio));
      const auto directional = surface | measured | closure_type::is_scattering(common.type) |
                               closure_type::is_bsdf_diffuse(common.type) |
                               (common.type == closure_type::type_translucent);
      result.value *= select(1.0f, corrected, directional);
    } else {
      $if(dielectric_interface(common.type) & (wo_ns < 0.0f)) {
        const Float eta = sd.closure->microfacet_param(index).ior;
        if constexpr (spectral) {
          if (kg.has_dispersive_materials()) {
            const auto ior = spec->lane_iors(eta, kg.shader_dispersion_abbe(sd.shader),
                                             swl->lambdas);
            result.value = result.value / (ior * ior);
          } else {
            result.value *= 1.0f / square(eta);
          }
        } else {
          result.value *= 1.0f / square(eta);
        }
      };
    }
  };
}

[[nodiscard]] Float ggx_masking(Expr<float> alpha_squared,
                                Expr<float> cosine) noexcept {
  const auto squared_alpha_tangent =
      alpha_squared * max(1.0f / square(cosine) - 1.0f, 0.0f);
  const auto lambda = 0.5f * (sqrt(1.0f + squared_alpha_tangent) - 1.0f);
  return 1.0f / (1.0f + lambda);
}

[[nodiscard]] Float bump_shadowing_term(const KernelGlobals &kernel_globals,
                                        const ShaderData &shader_data,
                                        const ShaderClosureCommon &closure,
                                        Expr<luisa::float3> direction,
                                        Expr<bool> is_eval, ClosureTypeMask types) noexcept {
  Float result = 1.0f;
  Bool adjust = !all(closure.N == shader_data.N) & !is_curve(kernel_globals, shader_data);
  if (closure_enabled(types, closure_type::type_frame_diffuse)) {
    adjust &= closure.type != closure_type::type_frame_diffuse;
  }
  $if(adjust) {
    const auto cosine_smooth_direction = dot(shader_data.N, direction);
    const auto cosine_smooth_closure = dot(shader_data.N, closure.N);
    const auto cosine_closure_direction = dot(closure.N, direction);
    const auto diffuse = is_diffuse(closure.type);
    const auto crosses_smooth_surface = cosine_smooth_direction *
                                            cosine_smooth_closure *
                                            cosine_closure_direction <
                                        0.0f;
    $if(crosses_smooth_surface & (is_eval | diffuse)) { result = 0.0f; }
    $elif(diffuse &
          ((shader_data.flag & shader_data_use_bump_map_correction) != 0u)) {
      const auto cosine_i = abs(cosine_smooth_direction);
      const auto cosine_d = abs(cosine_smooth_closure);
      $if((cosine_d >= 1.0f) | (cosine_i >= 1.0f)) { result = 1.0f; }
      $elif(cosine_i < 1.0e-6f) { result = 0.0f; }
      $else {
        const auto tangent_d_squared = 1.0f / square(cosine_d) - 1.0f;
        const auto bump_alpha_squared =
            clamp(0.125f * tangent_d_squared, 0.0f, 1.0f);
        result = ggx_masking(bump_alpha_squared, cosine_i);
      };
    };
  };
  return result;
}

[[nodiscard]] Float shift_cos_in(Expr<float> cosine,
                                 Expr<float> frequency) noexcept {
  const auto clamped_cosine = min(cosine, 1.0f);
  // Native shift_cos_in uses fast_acosf, the short approximation already
  // shared with Cycles hair. Do not substitute the standard transcendental.
  const auto angle = cycles_fast_math::arc_cosine(clamped_cosine);
  return max(cos(angle * frequency), 0.0f) / clamped_cosine;
}

void assign(BsdfEvaluation &destination,
            const BsdfEvaluation &source) noexcept {
  destination.value = source.value;
  destination.pdf = source.pdf;
}

void assign(BsdfSample &destination, const BsdfSample &source) noexcept {
  destination.value = source.value;
  destination.wo = source.wo;
  destination.pdf = source.pdf;
  destination.sampled_roughness = source.sampled_roughness;
  destination.eta = source.eta;
  destination.label = source.label;
}

void assign(BsdfSpectralEvaluation &destination,
            const BsdfSpectralEvaluation &source) noexcept {
  destination.value = source.value;
  destination.pdf = source.pdf;
  if (destination.lane_pdf.has_value()) {
    *destination.lane_pdf = source.lane_pdf.has_value()
                                ? *source.lane_pdf
                                : SampledSpectrum::constant(
                                      destination.value.dim(), source.pdf);
  }
}

void assign(BsdfSpectralSample &destination,
            const BsdfSpectralSample &source) noexcept {
  destination.value = source.value;
  destination.wo = source.wo;
  destination.pdf = source.pdf;
  destination.sampled_roughness = source.sampled_roughness;
  destination.eta = source.eta;
  destination.label = source.label;
  destination.terminated_secondary = source.terminated_secondary;
  if (destination.lane_pdf.has_value()) {
    *destination.lane_pdf = source.lane_pdf.has_value()
                                ? *source.lane_pdf
                                : SampledSpectrum::constant(
                                      destination.value.dim(), source.pdf);
  }
}

[[nodiscard]] BsdfEvaluation
microfacet_eval(const KernelGlobals &kernel_globals, const ClosurePool &pool,
                Expr<std::uint32_t> index, Expr<luisa::float3> wi,
                Expr<luisa::float3> wo, bool ggx) noexcept {
  // Cycles dispatches the Fresnel tag inside microfacet_fresnel(), after the
  // shared half-vector calculation. Dispatching here clones the entire
  // geometry/distribution algorithm for every extra-payload type.
  const auto closure = pool.microfacet(index);
  if (ggx) {
    return bsdf_microfacet_ggx_eval(kernel_globals, closure, wi, wo);
  }
  return bsdf_microfacet_beckmann_eval(kernel_globals, closure, wi, wo);
}

[[nodiscard]] BsdfSample
microfacet_sample(const KernelGlobals &kernel_globals, const ClosurePool &pool,
                  Expr<std::uint32_t> index,
                  Expr<luisa::float3> geometric_normal, Expr<luisa::float3> wi,
                  Expr<luisa::float3> random, bool ggx) noexcept {
  const auto closure = pool.microfacet(index);
  if (ggx) {
    return bsdf_microfacet_ggx_sample(kernel_globals, closure,
                                     geometric_normal, wi, random);
  }
  return bsdf_microfacet_beckmann_sample(kernel_globals, closure,
                                        geometric_normal, wi, random);
}

void set_microfacet_roughness_eta(BsdfRoughnessEta &result,
                                  const ClosurePool &pool,
                                  Expr<std::uint32_t> index,
                                  Expr<luisa::float3> wo) noexcept {
  const auto common = pool.common(index);
  const auto param = pool.microfacet_param(index);
  result.roughness = make_float2(param.alpha_x, param.alpha_y);
  result.eta = select(1.0f, param.ior, dot(common.N, wo) < 0.0f);
}

} // namespace

Float bsdf_get_specular_roughness_squared(
    const ClosurePool &pool, Expr<std::uint32_t> closure_index) noexcept {
  const auto common = pool.common(closure_index);
  Float result = 1.0f;
  $if(is_singular(common.type)) { result = 0.0f; }
  $elif(closure_type::is_scattering(common.type) & !closure_type::is_bsdf_diffuse(common.type)) {
    const auto p = pool.scattering(closure_index);
    result = p.alpha_u * p.alpha_v;
  }
  $elif(is_microfacet(common.type)) {
    const auto param = pool.microfacet_param(closure_index);
    result = param.alpha_x * param.alpha_y;
  };
  return result;
}

Float bsdf_get_roughness_pass_squared(
    const ClosurePool &pool, Expr<std::uint32_t> closure_index) noexcept {
  const auto common = pool.common(closure_index);
  Float result = bsdf_get_specular_roughness_squared(pool, closure_index);
  $if((common.type == closure_type::type_oren_nayar) |
      (common.type == closure_type::type_rough_translucent)) {
    const auto roughness = pool.oren_nayar(closure_index).param.roughness;
    const auto squared = roughness * roughness;
    result = squared * squared;
  }
  $elif(closure_type::is_bsdf_diffuse(common.type)) { result = -1.0f; };
  return result;
}

BsdfSample bsdf_sample(const KernelGlobals &kernel_globals,
                       ShaderData &shader_data,
                       Expr<std::uint32_t> closure_index,
                       Expr<luisa::float3> random,
                       ClosureTypeMask closure_types,
    BsdfTransport transport) noexcept {
  auto &pool = *shader_data.closure;
  const auto common = pool.common(closure_index);
  const auto geometric_normal =
      kernel_globals.has_curves()
          ? select(shader_data.Ng, common.N,
                   is_curve(kernel_globals, shader_data))
          : shader_data.Ng;
  BsdfSample result{.value = make_float3(0.0f),
                    .wo = make_float3(0.0f),
                    .pdf = 0.0f,
                    .sampled_roughness = make_float2(0.0f),
                    .eta = 0.0f,
                    .label = closure_type::label_none};

  $switch(common.type) {
    if (closure_enabled(closure_types, closure_type::type_frame_diffuse)) {
      $case(closure_type::type_frame_diffuse) {
        assign(result, bsdf_diffuse_sample(common, common.N,
                                           shader_data.wi, random.xy()));
      };
    }
    if (closure_enabled(closure_types, closure_type::type_diffuse)) {
      $case(closure_type::type_diffuse) {
        assign(result, bsdf_diffuse_sample(common, geometric_normal,
                                           shader_data.wi, random.xy()));
      };
    }
    if (closure_enabled(closure_types, closure_type::type_oren_nayar)) {
      $case(closure_type::type_oren_nayar) {
        assign(result, bsdf_oren_nayar_sample(pool.oren_nayar(closure_index),
                                              geometric_normal, shader_data.wi,
                                              random.xy()));
      };
    }
    if (closure_enabled(closure_types, closure_type::type_rough_translucent)) {
      $case(closure_type::type_rough_translucent) {
        assign(result, bsdf_rough_translucent_sample(
                           pool.oren_nayar(closure_index), geometric_normal,
                           shader_data.wi, random.xy()));
      };
    }
    if (closure_enabled(closure_types, closure_type::type_translucent)) {
      $case(closure_type::type_translucent) {
        assign(result, bsdf_translucent_sample(common, geometric_normal,
                                               shader_data.wi, random.xy()));
      };
    }
    if (closure_enabled(closure_types, closure_type::type_transparent)) {
      $case(closure_type::type_transparent) {
        assign(result, bsdf_transparent_sample(common, geometric_normal,
                                               shader_data.wi));
      };
    }
    if (closure_enabled(closure_types, closure_type::type_ray_portal)) {
      $case(closure_type::type_ray_portal){
          /* Cycles kernel_asserts here: ray portals are consumed outside the
           * ordinary BSDF sampler. Release kernels retain LABEL_NONE. */
      };
    }
    closure_cases(closure_types,
                  {closure_type::type_microfacet_ggx,
                   closure_type::type_microfacet_ggx_refraction,
                   closure_type::type_microfacet_ggx_glass},
                  [&] {
                    assign(result,
                           microfacet_sample(kernel_globals, pool,
                                             closure_index, geometric_normal,
                                             shader_data.wi, random, true));
                  });

    if (closure_enabled(closure_types,
                        closure_type::type_thin_glass_transmission)) {
      $case(closure_type::type_thin_glass_transmission) {
        assign(result, bsdf_thin_glass_transmission_sample(
                           kernel_globals, pool.microfacet(closure_index),
                           geometric_normal, shader_data.wi, random));
      };
    }
    closure_cases(closure_types,
                  {closure_type::type_microfacet_beckmann,
                   closure_type::type_microfacet_beckmann_refraction,
                   closure_type::type_microfacet_beckmann_glass},
                  [&] {
                    assign(result,
                           microfacet_sample(kernel_globals, pool,
                                             closure_index, geometric_normal,
                                             shader_data.wi, random, false));
                  });

    if (closure_enabled(closure_types, closure_type::type_ashikhmin_shirley)) {
      $case(closure_type::type_ashikhmin_shirley) {
        assign(result, bsdf_ashikhmin_shirley_sample(
                           pool.microfacet(closure_index), geometric_normal,
                           shader_data.wi, random.xy()));
      };
    }
    if (closure_enabled(closure_types, closure_type::type_ashikhmin_velvet)) {
      $case(closure_type::type_ashikhmin_velvet) {
        assign(result, bsdf_ashikhmin_velvet_sample(
                           pool.velvet(closure_index), geometric_normal,
                           shader_data.wi, random.xy()));
      };
    }
    if (closure_enabled(closure_types, closure_type::type_diffuse_toon)) {
      $case(closure_type::type_diffuse_toon) {
        assign(result, bsdf_diffuse_toon_sample(pool.toon(closure_index),
                                                geometric_normal,
                                                shader_data.wi, random.xy()));
      };
    }
    scattering_cases(closure_types, [&] {
      assign(result, scattering_sample(shader_data, common, pool.scattering(closure_index),
                                       random, closure_types, transport, &kernel_globals));
    });
    if (closure_enabled(closure_types, closure_type::type_measured)) {
      $case(closure_type::type_measured) {
        assign(result, bsdf_measured_sample(kernel_globals, pool.measured(closure_index),
                                            geometric_normal, shader_data.wi, random.xy(),
                                            (shader_data.flag&shader_data_backfacing)!=0u));
      };
    }
    if (closure_enabled(closure_types, closure_type::type_glossy_toon)) {
      $case(closure_type::type_glossy_toon) {
        assign(result, bsdf_glossy_toon_sample(pool.toon(closure_index),
                                               geometric_normal, shader_data.wi,
                                               random.xy()));
      };
    }
    if (closure_enabled(closure_types, closure_type::type_hair_reflection)) {
      $case(closure_type::type_hair_reflection) {
        assign(result, bsdf_hair_reflection_sample(
                           pool.hair(closure_index), geometric_normal,
                           shader_data.wi, random.xy()));
      };
    }
    if (closure_enabled(closure_types, closure_type::type_hair_transmission)) {
      $case(closure_type::type_hair_transmission) {
        assign(result, bsdf_hair_transmission_sample(
                           pool.hair(closure_index), geometric_normal,
                           shader_data.wi, random.xy()));
      };
    }
    if (closure_enabled(closure_types, closure_type::type_hair_chiang)) {
      $case(closure_type::type_hair_chiang) {
        assign(result, bsdf_hair_chiang_sample(kernel_globals,
                                               pool.chiang_hair(closure_index),
                                               shader_data, random));
      };
    }
    if (closure_enabled(closure_types, closure_type::type_hair_huang)) {
      $case(closure_type::type_hair_huang) {
        assign(result, bsdf_hair_huang_sample(kernel_globals,
                                              pool.huang_hair(closure_index),
                                              shader_data, random));
      };
    }
    if (closure_enabled(closure_types, closure_type::type_sheen)) {
      $case(closure_type::type_sheen) {
        assign(result,
               bsdf_sheen_sample(pool.sheen(closure_index), geometric_normal,
                                 shader_data.wi, random.xy()));
      };
    }
    $default{};
  };

  $if((result.label & closure_type::label_transmit) != 0u) {
    const auto threshold =
        kernel_globals.transparent_roughness_squared_threshold();
    $if((threshold >= 0.0f) &
        ((result.label & closure_type::label_diffuse) == 0u) &
        (bsdf_get_specular_roughness_squared(pool, closure_index) <=
         threshold)) {
      result.label |= closure_type::label_transmit_transparent;
    };
  }
  $elif(result.label != closure_type::label_none) {
    if (kernel_globals.has_shadow_terminator_shading_offset()) {
      const auto frequency =
          kernel_globals.object_shadow_terminator_shading_offset(
              shader_data.object);
      $if(frequency > 1.0f) {
        result.value *= shift_cos_in(dot(result.wo, common.N), frequency);
      };
    }
    result.value *= bump_shadowing_term(kernel_globals, shader_data, common,
                                        result.wo, false, closure_types);
  };
  transport_value<false, true>(transport, kernel_globals, shader_data, closure_index,
                                common, result.wo, result);
  return result;
}

BsdfRoughnessEta bsdf_roughness_eta(const ClosurePool &pool,
                                    Expr<std::uint32_t> closure_index,
                                    Expr<luisa::float3> wo,
                                    ClosureTypeMask closure_types) noexcept {
  const auto common = pool.common(closure_index);
  BsdfRoughnessEta result{.roughness = make_float2(1.0f), .eta = 1.0f};
  $switch(common.type) {
    scattering_cases(closure_types, [&] {
      const auto p = pool.scattering(closure_index);
      result.roughness = make_float2(p.alpha_u, p.alpha_v);
      result.eta = select(1.f,p.ior,(common.type == closure_type::type_scattering_dielectric) &
                                    (dot(common.N,wo) < 0.f));
    });
    if (closure_enabled(closure_types, closure_type::type_transparent)) {
      $case(closure_type::type_transparent) {
        result.roughness = make_float2(0.0f);
      };
    }
    if (closure_enabled(closure_types, closure_type::type_ray_portal)) {
      $case(closure_type::type_ray_portal) {
        result.roughness = make_float2(0.0f);
      };
    }
    closure_cases(
        closure_types,
        {closure_type::type_microfacet_ggx,
         closure_type::type_microfacet_ggx_refraction,
         closure_type::type_microfacet_ggx_glass,
         closure_type::type_thin_glass_transmission,
         closure_type::type_microfacet_beckmann,
         closure_type::type_microfacet_beckmann_refraction,
         closure_type::type_microfacet_beckmann_glass},
        [&] { set_microfacet_roughness_eta(result, pool, closure_index, wo); });

    if (closure_enabled(closure_types, closure_type::type_ashikhmin_shirley)) {
      $case(closure_type::type_ashikhmin_shirley) {
        const auto param = pool.microfacet_param(closure_index);
        result.roughness = make_float2(param.alpha_x, param.alpha_y);
      };
    }
    if (closure_enabled(closure_types, closure_type::type_hair_reflection)) {
      $case(closure_type::type_hair_reflection) {
        const auto param = pool.hair(closure_index).param;
        result.roughness = make_float2(param.roughness1, param.roughness2);
      };
    }
    if (closure_enabled(closure_types, closure_type::type_hair_transmission)) {
      $case(closure_type::type_hair_transmission) {
        const auto param = pool.hair(closure_index).param;
        result.roughness = make_float2(param.roughness1, param.roughness2);
      };
    }
    if (closure_enabled(closure_types, closure_type::type_hair_chiang)) {
      $case(closure_type::type_hair_chiang) {
        const auto alpha = pool.chiang_hair(closure_index).param.m0_roughness;
        result.roughness = make_float2(alpha);
      };
    }
    if (closure_enabled(closure_types, closure_type::type_hair_huang)) {
      $case(closure_type::type_hair_huang) {
        const auto alpha = pool.huang_hair(closure_index).param.roughness;
        result.roughness = make_float2(alpha);
      };
    }
    if (closure_enabled(closure_types, closure_type::type_sheen)) {
      $case(closure_type::type_sheen) {
        const auto alpha = pool.sheen(closure_index).param.roughness;
        result.roughness = make_float2(alpha);
      };
    }
    $default{};
  };
  return result;
}

UInt bsdf_label(const KernelGlobals &kernel_globals, const ClosurePool &pool,
                Expr<std::uint32_t> closure_index, Expr<luisa::float3> wo,
                ClosureTypeMask closure_types) noexcept {
  const auto common = pool.common(closure_index);
  UInt result = closure_type::label_none;
  $switch(common.type) {
    closure_cases(closure_types, {closure_type::type_diffuse, closure_type::type_frame_diffuse},
                  [&] { result = closure_type::label_reflect | closure_type::label_diffuse; });
    if (closure_enabled(closure_types, closure_type::type_bssrdf_burley)) {
      $case(closure_type::type_bssrdf_burley) {
        result = closure_type::label_reflect | closure_type::label_diffuse;
      };
    }
    if (closure_enabled(closure_types, closure_type::type_bssrdf_random_walk)) {
      $case(closure_type::type_bssrdf_random_walk) {
        result = closure_type::label_reflect | closure_type::label_diffuse;
      };
    }
    if (closure_enabled(closure_types,
                        closure_type::type_bssrdf_random_walk_legacy)) {
      $case(closure_type::type_bssrdf_random_walk_legacy) {
        result = closure_type::label_reflect | closure_type::label_diffuse;
      };
    }
    if (closure_enabled(closure_types,
                        closure_type::type_bssrdf_random_walk_skin)) {
      $case(closure_type::type_bssrdf_random_walk_skin) {
        result = closure_type::label_reflect | closure_type::label_diffuse;
      };
    }
    if (closure_enabled(closure_types, closure_type::type_oren_nayar)) {
      $case(closure_type::type_oren_nayar) {
        result = closure_type::label_reflect | closure_type::label_diffuse;
      };
    }
    if (closure_enabled(closure_types, closure_type::type_translucent)) {
      $case(closure_type::type_translucent) {
        result = closure_type::label_transmit | closure_type::label_diffuse;
      };
    }
    if (closure_enabled(closure_types, closure_type::type_rough_translucent)) {
      $case(closure_type::type_rough_translucent) {
        result = closure_type::label_transmit | closure_type::label_diffuse;
      };
    }
    if (closure_enabled(closure_types, closure_type::type_transparent)) {
      $case(closure_type::type_transparent) {
        result = closure_type::label_transmit | closure_type::label_transparent;
      };
    }
    if (closure_enabled(closure_types, closure_type::type_ray_portal)) {
      $case(closure_type::type_ray_portal) {
        result = closure_type::label_transmit | closure_type::label_ray_portal;
      };
    }
    closure_cases(
        closure_types,
        {closure_type::type_microfacet_ggx,
         closure_type::type_microfacet_beckmann,
         closure_type::type_microfacet_ggx_refraction,
         closure_type::type_microfacet_beckmann_refraction,
         closure_type::type_microfacet_ggx_glass,
         closure_type::type_microfacet_beckmann_glass},
        [&] {
          const auto param = pool.microfacet_param(closure_index);
          result =
              select(closure_type::label_reflect, closure_type::label_transmit,
                     dot(common.N, wo) < 0.0f) |
              select(closure_type::label_singular, closure_type::label_glossy,
                     param.alpha_x * param.alpha_y >
                         closure_type::microfacet_singular_alpha_product);
        });

    if (closure_enabled(closure_types,
                        closure_type::type_thin_glass_transmission)) {
      $case(closure_type::type_thin_glass_transmission) {
        result = closure_type::label_transmit | closure_type::label_glossy;
      };
    }
    if (closure_enabled(closure_types, closure_type::type_ashikhmin_shirley)) {
      $case(closure_type::type_ashikhmin_shirley) {
        result = closure_type::label_reflect | closure_type::label_glossy;
      };
    }
    if (closure_enabled(closure_types, closure_type::type_ashikhmin_velvet)) {
      $case(closure_type::type_ashikhmin_velvet) {
        result = closure_type::label_reflect | closure_type::label_diffuse;
      };
    }
    if (closure_enabled(closure_types, closure_type::type_diffuse_toon)) {
      $case(closure_type::type_diffuse_toon) {
        result = closure_type::label_reflect | closure_type::label_diffuse;
      };
    }
    scattering_cases(closure_types, [&] {
      const auto p = pool.scattering(closure_index);
      const auto diffuse = closure_type::is_bsdf_diffuse(common.type);
      const auto delta = (common.type == closure_type::type_scattering_thin_dielectric) |
          (closure_type::is_scattering_glass(common.type) & (p.ior == 1.f)) |
          (luisa::compute::max(p.alpha_u,p.alpha_v) < 1.e-3f);
      result = select(closure_type::label_reflect, closure_type::label_transmit, dot(common.N, wo)<0.f) |
          select(select(closure_type::label_glossy, closure_type::label_singular, delta),
                 closure_type::label_diffuse, diffuse);
    });
    if (closure_enabled(closure_types, closure_type::type_measured)) {
      $case(closure_type::type_measured) {
        result = closure_type::label_reflect | closure_type::label_glossy;
      };
    }
    if (closure_enabled(closure_types, closure_type::type_glossy_toon)) {
      $case(closure_type::type_glossy_toon) {
        result = closure_type::label_reflect | closure_type::label_glossy;
      };
    }
    if (closure_enabled(closure_types, closure_type::type_hair_reflection)) {
      $case(closure_type::type_hair_reflection) {
        result = closure_type::label_reflect | closure_type::label_glossy;
      };
    }
    if (closure_enabled(closure_types, closure_type::type_hair_transmission)) {
      $case(closure_type::type_hair_transmission) {
        result = closure_type::label_transmit | closure_type::label_glossy;
      };
    }
    if (closure_enabled(closure_types, closure_type::type_hair_chiang)) {
      $case(closure_type::type_hair_chiang) {
        result =
            select(closure_type::label_reflect, closure_type::label_transmit,
                   dot(common.N, wo) < 0.0f) |
            closure_type::label_glossy;
      };
    }
    if (closure_enabled(closure_types, closure_type::type_hair_huang)) {
      $case(closure_type::type_hair_huang) {
        result = closure_type::label_reflect | closure_type::label_glossy;
      };
    }
    if (closure_enabled(closure_types, closure_type::type_sheen)) {
      $case(closure_type::type_sheen) {
        result = closure_type::label_reflect | closure_type::label_diffuse;
      };
    }
    $default{};
  };

  $if((result & closure_type::label_transmit) != 0u) {
    const auto threshold =
        kernel_globals.transparent_roughness_squared_threshold();
    $if((threshold >= 0.0f) & (bsdf_get_specular_roughness_squared(
                                   pool, closure_index) <= threshold)) {
      result |= closure_type::label_transmit_transparent;
    };
  };
  return result;
}

BsdfEvaluation bsdf_eval(const KernelGlobals &kernel_globals,
                         ShaderData &shader_data,
                         Expr<std::uint32_t> closure_index,
                         Expr<luisa::float3> wo,
                         ClosureTypeMask closure_types,
    BsdfTransport transport) noexcept {
  auto &pool = *shader_data.closure;
  const auto common = pool.common(closure_index);
  BsdfEvaluation result{.value = make_float3(0.0f), .pdf = 0.0f};
  Float bump =
      bump_shadowing_term(kernel_globals, shader_data, common, wo, true, closure_types);
  if (!transport.legacy()) {
    // The reflection terminator must not reject a transmitted direction.
    $if(dielectric_interface(common.type) & (dot(wo, common.N) < 0.0f)) {
      bump = 1.0f;
    };
  }
  $if(closure_type::is_scattering(common.type) & (dot(wo,common.N)<0.f)) { bump=1.f; };
  $if(bump != 0.0f) {
    $switch(common.type) {
      closure_cases(closure_types, {closure_type::type_diffuse, closure_type::type_frame_diffuse},
                    [&] { assign(result, bsdf_diffuse_eval(common, shader_data.wi, wo)); });
      if (closure_enabled(closure_types, closure_type::type_oren_nayar)) {
        $case(closure_type::type_oren_nayar) {
          assign(result, bsdf_oren_nayar_eval(pool.oren_nayar(closure_index),
                                              shader_data.wi, wo));
        };
      }
      if (closure_enabled(closure_types,
                          closure_type::type_rough_translucent)) {
        $case(closure_type::type_rough_translucent) {
          assign(result,
                 bsdf_rough_translucent_eval(pool.oren_nayar(closure_index),
                                             shader_data.wi, wo));
        };
      }
      if (closure_enabled(closure_types, closure_type::type_translucent)) {
        $case(closure_type::type_translucent) {
          assign(result, bsdf_translucent_eval(common, shader_data.wi, wo));
        };
      }
      if (closure_enabled(closure_types, closure_type::type_transparent)) {
        $case(closure_type::type_transparent) {
          assign(result, bsdf_transparent_eval(common, shader_data.wi, wo));
        };
      }
      if (closure_enabled(closure_types, closure_type::type_ray_portal)) {
        $case(closure_type::type_ray_portal) {
          assign(result, bsdf_ray_portal_eval(pool.ray_portal(closure_index),
                                              shader_data.wi, wo));
        };
      }
      closure_cases(
          closure_types,
          {closure_type::type_microfacet_ggx,
           closure_type::type_microfacet_ggx_refraction,
           closure_type::type_microfacet_ggx_glass},
          [&] {
            assign(result, microfacet_eval(kernel_globals, pool, closure_index,
                                           shader_data.wi, wo, true));
          });

      if (closure_enabled(closure_types,
                          closure_type::type_thin_glass_transmission)) {
        $case(closure_type::type_thin_glass_transmission) {
          assign(result, bsdf_thin_glass_transmission_eval(
                             kernel_globals, pool.microfacet(closure_index),
                             shader_data.wi, wo));
        };
      }
      closure_cases(
          closure_types,
          {closure_type::type_microfacet_beckmann,
           closure_type::type_microfacet_beckmann_refraction,
           closure_type::type_microfacet_beckmann_glass},
          [&] {
            assign(result, microfacet_eval(kernel_globals, pool, closure_index,
                                           shader_data.wi, wo, false));
          });

      if (closure_enabled(closure_types,
                          closure_type::type_ashikhmin_shirley)) {
        $case(closure_type::type_ashikhmin_shirley) {
          assign(result,
                 bsdf_ashikhmin_shirley_eval(pool.microfacet(closure_index),
                                             shader_data.wi, wo));
        };
      }
      if (closure_enabled(closure_types, closure_type::type_ashikhmin_velvet)) {
        $case(closure_type::type_ashikhmin_velvet) {
          assign(result, bsdf_ashikhmin_velvet_eval(pool.velvet(closure_index),
                                                    shader_data.wi, wo));
        };
      }
      if (closure_enabled(closure_types, closure_type::type_diffuse_toon)) {
        $case(closure_type::type_diffuse_toon) {
          assign(result, bsdf_diffuse_toon_eval(pool.toon(closure_index),
                                                shader_data.wi, wo));
        };
      }
      scattering_cases(closure_types, [&] {
        assign(result, scattering_eval(shader_data, common, pool.scattering(closure_index),
                                       wo, closure_types, transport, kernel_globals));
      });
      if (closure_enabled(closure_types, closure_type::type_measured)) {
        $case(closure_type::type_measured) {
          assign(result, bsdf_measured_eval(kernel_globals, pool.measured(closure_index),
                                            shader_data.wi, wo,
                                            (shader_data.flag&shader_data_backfacing)!=0u));
        };
      }
      if (closure_enabled(closure_types, closure_type::type_glossy_toon)) {
        $case(closure_type::type_glossy_toon) {
          assign(result, bsdf_glossy_toon_eval(pool.toon(closure_index),
                                               shader_data.wi, wo));
        };
      }
      if (closure_enabled(closure_types, closure_type::type_hair_reflection)) {
        $case(closure_type::type_hair_reflection) {
          assign(result, bsdf_hair_reflection_eval(pool.hair(closure_index),
                                                   shader_data.wi, wo));
        };
      }
      if (closure_enabled(closure_types,
                          closure_type::type_hair_transmission)) {
        $case(closure_type::type_hair_transmission) {
          assign(result, bsdf_hair_transmission_eval(pool.hair(closure_index),
                                                     shader_data.wi, wo));
        };
      }
      if (closure_enabled(closure_types, closure_type::type_hair_chiang)) {
        $case(closure_type::type_hair_chiang) {
          assign(result, bsdf_hair_chiang_eval(kernel_globals,
                                               pool.chiang_hair(closure_index),
                                               shader_data, wo));
        };
      }
      if (closure_enabled(closure_types, closure_type::type_hair_huang)) {
        $case(closure_type::type_hair_huang) {
          assign(result, bsdf_hair_huang_eval(kernel_globals,
                                              pool.huang_hair(closure_index),
                                              shader_data, wo));
        };
      }
      if (closure_enabled(closure_types, closure_type::type_sheen)) {
        $case(closure_type::type_sheen) {
          assign(result, bsdf_sheen_eval(pool.sheen(closure_index),
                                         shader_data.wi, wo));
        };
      }
      $default{};
    };

    result.value *= bump;
    if (kernel_globals.has_shadow_terminator_shading_offset()) {
      const auto frequency =
          kernel_globals.object_shadow_terminator_shading_offset(
              shader_data.object);
      $if(frequency > 1.0f) {
        const auto cosine = dot(wo, common.N);
        $if(cosine >= 0.0f) { result.value *= shift_cos_in(cosine, frequency); };
      };
    }
  };
  transport_value<false, false>(transport, kernel_globals, shader_data, closure_index,
                                common, wo, result);
  return result;
}

void bsdf_blur(ClosurePool &pool, Expr<std::uint32_t> closure_index,
               Expr<float> roughness, ClosureTypeMask closure_types) noexcept {
  const auto common = pool.common(closure_index);
  $switch(common.type) {
    closure_cases(closure_types,
                  {closure_type::type_microfacet_ggx,
                   closure_type::type_microfacet_ggx_refraction,
                   closure_type::type_microfacet_ggx_glass,
                   closure_type::type_thin_glass_transmission,
                   closure_type::type_microfacet_beckmann,
                   closure_type::type_microfacet_beckmann_refraction,
                   closure_type::type_microfacet_beckmann_glass},
                  [&] {
                    pool.blur_microfacet_roughness(closure_index, roughness);
                  });

    if (closure_enabled(closure_types, closure_type::type_ashikhmin_shirley)) {
      $case(closure_type::type_ashikhmin_shirley) {
        pool.blur_microfacet_roughness(closure_index, roughness);
      };
    }
    if (closure_enabled(closure_types, closure_type::type_hair_chiang)) {
      $case(closure_type::type_hair_chiang) {
        auto closure = pool.chiang_hair(closure_index);
        bsdf_hair_chiang_blur(closure, roughness);
        pool.set_chiang_hair_param(closure_index, closure.param);
      };
    }
    if (closure_enabled(closure_types, closure_type::type_hair_huang)) {
      $case(closure_type::type_hair_huang) {
        auto closure = pool.huang_hair(closure_index);
        bsdf_hair_huang_blur(closure, roughness);
        pool.set_huang_hair(closure_index, closure.param, closure.extra);
      };
    }
    $default{};
  };
}

Float3 bsdf_albedo(const KernelGlobals &kernel_globals,
                   const ShaderData &shader_data,
                   Expr<std::uint32_t> closure_index, Expr<bool> reflection,
                   Expr<bool> transmission,
                   ClosureTypeMask closure_types) noexcept {
  const auto &pool = *shader_data.closure;
  const auto common = pool.common(closure_index);
  Float3 result = common.weight;
  if ((closure_types & microfacet_type_mask) != 0u) {
    using Usage = compiler::cycles_svm::ClosureUsage;
    const auto usage = kernel_globals.closure_usage();
    const bool has_conductor = usage.has_fresnel(Usage::fresnel_conductor);
    const bool has_f82 = usage.has_fresnel(Usage::fresnel_f82_tint);
    $if(is_microfacet(common.type)) {
      Float3 factor = make_float3(0.0f);
      if (!has_conductor && !has_f82) {
        factor = bsdf_microfacet_estimate_albedo(
            kernel_globals, pool.microfacet(closure_index), shader_data.wi,
            reflection, transmission);
      } else {
        const auto param = pool.microfacet_param(closure_index);
        if (has_conductor && !has_f82) {
          $if(param.fresnel_type ==
              static_cast<std::uint32_t>(MicrofacetFresnel::conductor)) {
            factor = bsdf_microfacet_estimate_albedo(
                kernel_globals, pool.microfacet_conductor(closure_index),
                shader_data.wi, reflection, transmission);
          }
          $else {
            factor = bsdf_microfacet_estimate_albedo(
                kernel_globals, pool.microfacet(closure_index), shader_data.wi,
                reflection, transmission);
          };
        } else if (!has_conductor && has_f82) {
          $if(param.fresnel_type ==
              static_cast<std::uint32_t>(MicrofacetFresnel::f82_tint)) {
            factor = bsdf_microfacet_estimate_albedo(
                kernel_globals, pool.microfacet_f82_tint(closure_index),
                shader_data.wi, reflection, transmission);
          }
          $else {
            factor = bsdf_microfacet_estimate_albedo(
                kernel_globals, pool.microfacet(closure_index), shader_data.wi,
                reflection, transmission);
          };
        } else {
          $if(param.fresnel_type ==
              static_cast<std::uint32_t>(MicrofacetFresnel::conductor)) {
            factor = bsdf_microfacet_estimate_albedo(
                kernel_globals, pool.microfacet_conductor(closure_index),
                shader_data.wi, reflection, transmission);
          }
          $elif(param.fresnel_type ==
                static_cast<std::uint32_t>(MicrofacetFresnel::f82_tint)) {
            factor = bsdf_microfacet_estimate_albedo(
                kernel_globals, pool.microfacet_f82_tint(closure_index),
                shader_data.wi, reflection, transmission);
          }
          $else {
            factor = bsdf_microfacet_estimate_albedo(
                kernel_globals, pool.microfacet(closure_index), shader_data.wi,
                reflection, transmission);
          };
        }
      }
      result *= factor;
    };
  }
  if (closure_enabled(closure_types, closure_type::type_hair_chiang)) {
    $if(common.type == closure_type::type_hair_chiang) {
      result *=
          bsdf_hair_chiang_albedo(pool.chiang_hair(closure_index), shader_data);
    };
  }
  if (closure_enabled(closure_types, closure_type::type_hair_huang)) {
    $if(common.type == closure_type::type_hair_huang) {
      result *= bsdf_hair_huang_albedo(pool.huang_hair(closure_index));
    };
  }
  return result;
}

BsdfSpectralSample bsdf_sample_spectral(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    Expr<std::uint32_t> closure_index, Expr<luisa::float3> random,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    ClosureTypeMask closure_types,
    BsdfTransport transport) noexcept {
  auto &pool = *shader_data.closure;
  const auto common = pool.common(closure_index);
  const auto geometric_normal =
      kernel_globals.has_curves()
          ? select(shader_data.Ng, common.N,
                   is_curve(kernel_globals, shader_data))
          : shader_data.Ng;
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
  const Float abbe = kernel_globals.has_dispersive_materials()
                         ? kernel_globals.shader_dispersion_abbe(
                               shader_data.shader)
                         : Float{0.0f};
  const auto to_spec_eval = [&](const BsdfSample &s) noexcept {
    result.value = spectrum.decode_reflectance_eval(s.value, swl);
    result.wo = s.wo;
    result.pdf = s.pdf;
    result.sampled_roughness = s.sampled_roughness;
    result.eta = s.eta;
    result.label = s.label;
    if (result.lane_pdf.has_value()) {
      *result.lane_pdf = spectrum.constant(s.pdf);
    }
  };
  Bool applied_tail = false;
  $switch(common.type) {
    closure_cases(
        closure_types,
        {closure_type::type_microfacet_ggx,
         closure_type::type_microfacet_ggx_refraction,
         closure_type::type_microfacet_ggx_glass},
        [&] {
          assign(result,
                 bsdf_microfacet_ggx_sample_spectral(
                     kernel_globals, pool.microfacet(closure_index),
                     geometric_normal, shader_data.wi, random, spectrum, swl,
                     abbe));
        });
    if (closure_enabled(closure_types,
                        closure_type::type_thin_glass_transmission)) {
      $case(closure_type::type_thin_glass_transmission) {
        assign(result,
               bsdf_thin_glass_transmission_sample_spectral(
                   kernel_globals, pool.microfacet(closure_index),
                   geometric_normal, shader_data.wi, random, spectrum, swl,
                   abbe));
      };
    }
    closure_cases(
        closure_types,
        {closure_type::type_microfacet_beckmann,
         closure_type::type_microfacet_beckmann_refraction,
         closure_type::type_microfacet_beckmann_glass},
        [&] {
          assign(result,
                 bsdf_microfacet_beckmann_sample_spectral(
                     kernel_globals, pool.microfacet(closure_index),
                     geometric_normal, shader_data.wi, random, spectrum, swl,
                     abbe));
        });
    scattering_cases(closure_types, [&] {
      scattering_sample_spectral(result,kernel_globals,shader_data,common,
          pool.scattering(closure_index),random,spectrum,swl,closure_types,transport);
    });
    if (closure_enabled(closure_types, closure_type::type_measured)) {
      $case(closure_type::type_measured) {
        const MeasuredSpectralOutput target{result.value,spectrum,swl};
        const auto s=bsdf_measured_sample(kernel_globals,pool.measured(closure_index),
                                           geometric_normal,shader_data.wi,random.xy(),
                                           (shader_data.flag&shader_data_backfacing)!=0u,&target);
        result.wo=s.wo;
        result.pdf=s.pdf;
        result.sampled_roughness=s.sampled_roughness;
        result.eta=s.eta;
        result.label=s.label;
        if (result.lane_pdf) { *result.lane_pdf=spectrum.constant(s.pdf); }
      };
    }
    $default {
      // All remaining closures evaluate analytically in RGB and upsample to
      // active wavelengths here. Strip only the microfacet types handled above
      // (preserving ashikhmin_shirley) so this branch does not duplicate AST.
      const auto non_microfacet_types =
          closure_types & ~spectral_microfacet_type_mask & ~closure_type::scattering_mask &
            ~closure_bit(closure_type::type_measured);
      to_spec_eval(bsdf_sample(kernel_globals, shader_data, closure_index,
                               random, non_microfacet_types));
      applied_tail = true;
    };
  };

  $if(!applied_tail) {
    $if((result.label & closure_type::label_transmit) != 0u) {
      const auto threshold =
          kernel_globals.transparent_roughness_squared_threshold();
      $if((threshold >= 0.0f) &
          ((result.label & closure_type::label_diffuse) == 0u) &
          (bsdf_get_specular_roughness_squared(pool, closure_index) <=
           threshold)) {
        result.label |= closure_type::label_transmit_transparent;
      };
    }
    $elif(result.label != closure_type::label_none) {
      if (kernel_globals.has_shadow_terminator_shading_offset()) {
        const auto frequency =
            kernel_globals.object_shadow_terminator_shading_offset(
                shader_data.object);
        $if(frequency > 1.0f) {
          result.value *= shift_cos_in(dot(result.wo, common.N), frequency);
        };
      }
      result.value *= bump_shadowing_term(kernel_globals, shader_data, common,
                                          result.wo, false, closure_types);
    };
  };
  transport_value<true, true>(transport, kernel_globals, shader_data, closure_index,
                                common, result.wo, result, &spectrum, &swl);
  return result;
}

BsdfSpectralEvaluation bsdf_eval_spectral(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    Expr<std::uint32_t> closure_index, Expr<luisa::float3> wo,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    ClosureTypeMask closure_types,
    BsdfTransport transport) noexcept {
  auto &pool = *shader_data.closure;
  const auto common = pool.common(closure_index);
  BsdfSpectralEvaluation result{.value = spectrum.zero(), .pdf = 0.0f};
  if (kernel_globals.xyz3_rough_dispersion()) {
    result.lane_pdf.emplace(spectrum.zero());
  }
  Float bump =
      bump_shadowing_term(kernel_globals, shader_data, common, wo, true, closure_types);
  if (!transport.legacy()) {
    // The reflection terminator must not reject a transmitted direction.
    $if(dielectric_interface(common.type) & (dot(wo, common.N) < 0.0f)) {
      bump = 1.0f;
    };
  }
  const Float abbe = kernel_globals.has_dispersive_materials()
                         ? kernel_globals.shader_dispersion_abbe(
                               shader_data.shader)
                         : Float{0.0f};
  $if(closure_type::is_scattering(common.type) & (dot(wo,common.N)<0.f)) { bump=1.f; };
  $if(bump != 0.0f) {
    Bool applied_tail = false;
    $switch(common.type) {
      closure_cases(
          closure_types,
          {closure_type::type_microfacet_ggx,
           closure_type::type_microfacet_ggx_refraction,
           closure_type::type_microfacet_ggx_glass},
          [&] {
            assign(result,
                   bsdf_microfacet_ggx_eval_spectral(
                       kernel_globals, pool.microfacet(closure_index),
                       shader_data.wi, wo, spectrum, swl, abbe));
          });
      if (closure_enabled(closure_types,
                          closure_type::type_thin_glass_transmission)) {
        $case(closure_type::type_thin_glass_transmission) {
          assign(result,
                 bsdf_thin_glass_transmission_eval_spectral(
                     kernel_globals, pool.microfacet(closure_index),
                     shader_data.wi, wo, spectrum, swl, abbe));
        };
      }
      closure_cases(
          closure_types,
          {closure_type::type_microfacet_beckmann,
           closure_type::type_microfacet_beckmann_refraction,
           closure_type::type_microfacet_beckmann_glass},
          [&] {
            assign(result,
                   bsdf_microfacet_beckmann_eval_spectral(
                       kernel_globals, pool.microfacet(closure_index),
                       shader_data.wi, wo, spectrum, swl, abbe));
          });
      scattering_cases(closure_types, [&] {
        scattering_eval_spectral(result,kernel_globals,shader_data,common,
            pool.scattering(closure_index),wo,spectrum,swl,closure_types,transport);
      });
      if (closure_enabled(closure_types, closure_type::type_measured)) {
        $case(closure_type::type_measured) {
          const MeasuredSpectralOutput target{result.value,spectrum,swl};
          const auto e=bsdf_measured_eval(kernel_globals,pool.measured(closure_index),
                                           shader_data.wi,wo,
                                           (shader_data.flag&shader_data_backfacing)!=0u,&target);
          result.pdf=e.pdf;
          if (result.lane_pdf) { *result.lane_pdf=spectrum.constant(e.pdf); }
        };
      }
      $default {
        const auto non_microfacet_types =
            closure_types & ~spectral_microfacet_type_mask & ~closure_type::scattering_mask &
            ~closure_bit(closure_type::type_measured);
        const auto eval_rgb = bsdf_eval(kernel_globals, shader_data,
                                        closure_index, wo, non_microfacet_types);
        result.value = spectrum.decode_reflectance_eval(eval_rgb.value, swl);
        result.pdf = eval_rgb.pdf;
        if (result.lane_pdf.has_value()) {
          *result.lane_pdf = spectrum.constant(eval_rgb.pdf);
        }
        applied_tail = true;
      };
    };

    $if(!applied_tail) {
      result.value *= bump;
      if (kernel_globals.has_shadow_terminator_shading_offset()) {
        const auto frequency =
            kernel_globals.object_shadow_terminator_shading_offset(
                shader_data.object);
        $if(frequency > 1.0f) {
          const auto cosine = dot(wo, common.N);
          $if(cosine >= 0.0f) {
            result.value *= shift_cos_in(cosine, frequency);
          };
        };
      }
    };
  };
  transport_value<true, false>(transport, kernel_globals, shader_data, closure_index,
                                common, wo, result, &spectrum, &swl);
  return result;
}

} // namespace psycles::luisa_backend::cycles_svm::detail
