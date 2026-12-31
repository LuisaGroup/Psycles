/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "mixture.h"
#include <psycles/render/shaders/context/shader.h>

#include <psycles/render/shaders/closures/closure.h>

#include <luisa/dsl/sugar.h>

namespace psycles::render::shaders::bsdf {

using namespace luisa::compute;
namespace closure = ::psycles::render::shaders::closure;

// Use the same eligibility for the random interval and every MIS
// denominator. A photon walk through an interface discards diffuse/bssrdf
// scattering, including when those closures share a shader with glass.
[[nodiscard]] static Bool eligible_closure(Expr<unsigned> type,
                                            ClosureDomain domain) noexcept {
  if (domain == ClosureDomain::SpecularInterfaces) {
    return (closure::is_scattering_glass(type) & (type != closure::type_scattering_subsurface)) |
           (type == closure::type_scattering_conductor) |
           closure::is_reflection_microfacet(type) |
           closure::is_refraction_microfacet(type) |
           closure::is_glass_microfacet(type) |
           (type == closure::type_thin_glass_transmission) |
           (type == closure::type_transparent);
  }
  return closure::is_bsdf_or_bssrdf(type);
}

namespace {

[[nodiscard]] MixtureEvaluation zero_evaluation(
    std::uint32_t spectral_dim = 0u, bool spectral = false,
    bool lane_pdf = false) noexcept {
  MixtureEvaluation out{.diffuse = make_float3(0.0f),
                            .glossy = make_float3(0.0f),
                            .sum = make_float3(0.0f),
                            .pdf = 0.0f,
                            .average_roughness_squared = 0.0f};
  if (spectral) {
    out.spectral_diffuse.emplace(SampledSpectrum::zero(spectral_dim));
    out.spectral_glossy.emplace(SampledSpectrum::zero(spectral_dim));
    out.spectral_sum.emplace(SampledSpectrum::zero(spectral_dim));
    if (lane_pdf) {
      out.spectral_lane_pdf.emplace(SampledSpectrum::zero(spectral_dim));
    }
  }
  return out;
}

template <typename Vec>
void bsdf_eval_accum(MixtureEvaluation &result,
                     const shaders::ShaderClosureCommon &common, Expr<luisa::float3> wo,
                     const Vec &value) noexcept {
  if constexpr (std::is_same_v<Vec, SampledSpectrum>) {
    $if(closure::is_bsdf_diffuse(common.type)) { *result.spectral_diffuse += value; }
    $elif(closure::is_bsdf_glossy(common.type)) { *result.spectral_glossy += value; }
    $elif((closure::is_glass(common.type) | closure::is_scattering_glass(common.type)) & (dot(common.N, wo) > 0.0f)) {
      *result.spectral_glossy += value;
    };
    *result.spectral_sum += value;
  } else {
    $if(closure::is_bsdf_diffuse(common.type)) { result.diffuse += value; }
    $elif(closure::is_bsdf_glossy(common.type)) { result.glossy += value; }
    $elif((closure::is_glass(common.type) | closure::is_scattering_glass(common.type)) & (dot(common.N, wo) > 0.0f)) {
      result.glossy += value;
    };
    result.sum += value;
  }
}

[[nodiscard]] SampledSpectrum closure_spectral_weight(
    const shaders::ClosurePool &pool, Expr<std::uint32_t> index,
    const shaders::ShaderClosureCommon &common, const SpectrumInstance &spectrum,
    const SampledWavelengths &swl) noexcept {
  const auto upsampled = spectrum.decode_reflectance_eval(common.weight, swl);
  if (!pool.is_spectral()) {
    return upsampled;
  }
  return spec_select(upsampled, pool.spectral_weight(index),
                     pool.has_spectral_weight(index));
}

[[nodiscard]] Bool
excluded_by_light(Expr<std::uint32_t> type,
                       Expr<std::uint32_t> light_shader_flags) noexcept {
  Bool result = false;
  $if((light_shader_flags & shaders::shader_exclude_any) != 0u) {
    $if(((light_shader_flags & shaders::shader_exclude_diffuse) != 0u) &
        closure::is_bsdf_diffuse(type)) {
      result = true;
    };
    $if(((light_shader_flags & shaders::shader_exclude_glossy) != 0u) &
        closure::is_bsdf_glossy(type)) {
      result = true;
    };
    $if(((light_shader_flags & shaders::shader_exclude_transmit) != 0u) &
        closure::is_bsdf_transmission(type)) {
      result = true;
    };
    constexpr auto exclude_glass =
        shaders::shader_exclude_transmit | shaders::shader_exclude_glossy;
    $if(((light_shader_flags & exclude_glass) == exclude_glass) &
        (closure::is_glass(type) | closure::is_scattering_glass(type))) {
      result = true;
    };
  };
  return result;
}

/* Cycles' one-sample model fold is an ordered reduction over the retained
 * closure prefix. For eligible closure i with selection mass s_i and
 * directional density p_i, the returned density is
 *
 *                 sum_i(s_i p_i) / sum_i(s_i).
 *
 * BSSRDFs contribute selection mass but no directional density. This same
 * reduction is used for NEE and for the complement of a sampled BSDF; the
 * latter seeds all four sums with the selected closure and skips its index.
 * That algebraic identity is the reason this helper accepts explicit seeds
 * instead of maintaining two nearly-identical implementations. */
[[nodiscard]] MixtureEvaluation evaluate_mixture_mis(
    const shaders::KernelGlobals &kernel_globals, shaders::ShaderData &shader_data,
    const SampledWavelengths *wavelengths, Expr<luisa::float3> wo,
    Expr<std::uint32_t> skip_index, Expr<bool> has_skip,
    Expr<std::uint32_t> light_shader_flags, MixtureEvaluation result,
    Expr<float> sum_pdf, Expr<float> sum_sample_weight,
    Expr<float> sum_pdf_roughness_squared,
    shaders::closure::ClosureTypeMask closure_types, BsdfTransport transport,
    Expr<bool> selected_atom,
    std::optional<SampledSpectrum> initial_lane_pdf = std::nullopt,
    UInt *contributing_sides = nullptr) noexcept {
  const auto &pool = *shader_data.closure;
  Float accumulated_pdf = sum_pdf;
  Float accumulated_sample_weight = sum_sample_weight;
  Float accumulated_pdf_roughness_squared = sum_pdf_roughness_squared;
  const bool spectral = wavelengths != nullptr;
  std::optional<SampledSpectrum> accumulated_lane_pdf;
  if (spectral && result.spectral_lane_pdf.has_value()) {
    accumulated_lane_pdf.emplace(
        initial_lane_pdf.has_value()
            ? *initial_lane_pdf
            : shader_data.spectrum->zero());
  }
  const auto eval_slot = [&](Expr<std::uint32_t> index) noexcept {
    const auto common = pool.common(index);
    const auto eligible = eligible_closure(common.type, transport.domain);
    const auto add = [&](const auto &value) {
      bsdf_eval_accum(result, common, wo, value);
      if (contributing_sides) {
        // Keep the classification of every nonzero term in a mixture. A
        // shading-frame Lambertian always reflects, even when wo crosses Ng.
        const Bool reflected = (common.type == closure::type_frame_diffuse) |
                               (dot(shader_data.Ng, wo) >= 0.f);
        const auto side = select(closure::label_transmit, closure::label_reflect, reflected);
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(value)>, SampledSpectrum>) {
          *contributing_sides |= select(0u, side, any_nonzero(value));
        } else {
          *contributing_sides |= select(0u, side, any(value != make_float3(0.f)));
        }
      }
    };
    $if(eligible & ((!has_skip) | (index != skip_index))) {
      // A delta sample lives on the joint (closure, discrete branch)
      // space. Count every pick weight, but never add solid angle densities
      // or values to the selected atom.
      const auto eval_here = closure::is_bsdf(common.type);
      const Bool continuous = eval_here & !selected_atom;
      $if(continuous) {
        if (spectral) {
          const auto &spec = *shader_data.spectrum;
          const auto &swl = *wavelengths;
          const auto evaluation = bsdf_eval_spectral(
              kernel_globals, shader_data, index, wo, spec, swl, closure_types, transport);
          if (transport.uses_reduced_radiance()) {
            $if(evaluation.pdf != 0.0f) {
              $if(!excluded_by_light(common.type, light_shader_flags)) {
                add(evaluation.value *
                    closure_spectral_weight(pool, index, common, spec, swl));
              };
              const auto weighted_pdf = evaluation.pdf * common.sample_weight;
              accumulated_pdf += weighted_pdf;
              if (accumulated_lane_pdf.has_value()) {
                const auto lp = evaluation.lane_pdf.has_value()
                                    ? *evaluation.lane_pdf
                                    : spec.constant(evaluation.pdf);
                *accumulated_lane_pdf += lp * common.sample_weight;
              }
              accumulated_pdf_roughness_squared +=
                  weighted_pdf * bsdf_get_specular_roughness_squared(pool, index);
            };
          } else {
            $if(!excluded_by_light(common.type, light_shader_flags) &
                any_nonzero(evaluation.value)) {
              add(evaluation.value *
                  closure_spectral_weight(pool, index, common, spec, swl));
            };
            $if(evaluation.pdf != 0.0f) {
              const auto weighted_pdf = evaluation.pdf * common.sample_weight;
              accumulated_pdf += weighted_pdf;
              if (accumulated_lane_pdf.has_value()) {
                const auto lp = evaluation.lane_pdf.has_value()
                                    ? *evaluation.lane_pdf
                                    : spec.constant(evaluation.pdf);
                *accumulated_lane_pdf += lp * common.sample_weight;
              }
              accumulated_pdf_roughness_squared +=
                  weighted_pdf * bsdf_get_specular_roughness_squared(pool, index);
            };
          }
        } else {
          const auto evaluation =
              bsdf_eval(kernel_globals, shader_data, index, wo, closure_types, transport);
          if (transport.uses_reduced_radiance()) {
            $if(evaluation.pdf != 0.0f) {
              $if(!excluded_by_light(common.type, light_shader_flags)) {
                add(evaluation.value * common.weight);
              };
              const auto weighted_pdf = evaluation.pdf * common.sample_weight;
              accumulated_pdf += weighted_pdf;
              accumulated_pdf_roughness_squared +=
                  weighted_pdf * bsdf_get_specular_roughness_squared(pool, index);
            };
          } else {
            $if(!excluded_by_light(common.type, light_shader_flags) &
                any(evaluation.value != make_float3(0.0f))) {
              add(evaluation.value * common.weight);
            };
            $if(evaluation.pdf != 0.0f) {
              const auto weighted_pdf = evaluation.pdf * common.sample_weight;
              accumulated_pdf += weighted_pdf;
              accumulated_pdf_roughness_squared +=
                  weighted_pdf * bsdf_get_specular_roughness_squared(pool, index);
            };
          }
        }
      };
      accumulated_sample_weight += common.sample_weight;
    };
  };
  if (pool.capacity() <= 1u) {
    $if(pool.count() != 0u) { eval_slot(0u); };
  } else {
    UInt index = 0u;
    $while(index < pool.count()) {
      eval_slot(index);
      index += 1u;
    };
  }
  result.average_roughness_squared =
      select(0.0f, accumulated_pdf_roughness_squared / accumulated_pdf,
             accumulated_pdf > 0.0f);
  result.pdf = select(0.0f, accumulated_pdf / accumulated_sample_weight,
                      accumulated_sample_weight > 0.0f);
  if (result.spectral_lane_pdf.has_value() &&
      accumulated_lane_pdf.has_value()) {
    *result.spectral_lane_pdf =
        spec_select(SampledSpectrum::zero(accumulated_lane_pdf->dim()),
                    *accumulated_lane_pdf / accumulated_sample_weight,
                    accumulated_sample_weight > 0.0f);
  }
  return result;
}

} // namespace

MixtureEvaluation
evaluate_mixture(const shaders::KernelGlobals &kernel_globals,
                         shaders::ShaderData &shader_data, Expr<luisa::float3> wo,
                         Expr<std::uint32_t> light_shader_flags,
                         shaders::closure::ClosureTypeMask closure_types, BsdfTransport transport,
                         UInt *contributing_sides) noexcept {
  const bool spectral = shader_data.spectral_active();
  const std::uint32_t spectral_dim =
      spectral ? shader_data.spectrum->dimension() : 0u;
  const bool lane_pdf = spectral && kernel_globals.xyz3_rough_dispersion();
  auto result = evaluate_mixture_mis(
      kernel_globals, shader_data, spectral ? &*shader_data.wavelengths : nullptr,
      wo, 0u, false, light_shader_flags,
      zero_evaluation(spectral_dim, spectral, lane_pdf), 0.0f, 0.0f, 0.0f,
      closure_types, transport, false, std::nullopt, contributing_sides);
  result.pdf =
      select(0.0f, result.pdf, (light_shader_flags & shaders::shader_use_mis) != 0u);
  if (result.spectral_lane_pdf.has_value()) {
    *result.spectral_lane_pdf =
        spec_select(SampledSpectrum::zero(spectral_dim),
                    *result.spectral_lane_pdf,
                    (light_shader_flags & shaders::shader_use_mis) != 0u);
  }
  return result;
}

ClosurePick
pick_closure(const shaders::ShaderData &shader_data,
                                Expr<luisa::float3> random, ClosureDomain domain) noexcept {
  const auto &pool = *shader_data.closure;
  if (pool.capacity() <= 1u) {
    return {.index = 0u, .random = random};
  }
  UInt sampled = 0u;
  Float3 reused_random = random;

  /* This intentionally branches on the total retained closure count rather
   * than the eligible count. It is the exact Cycles fast-path condition. */
  $if(pool.count() > 1u) {
    $if(pool.count() == 2u) {
      const auto t0 = pool.closure_type(0u);
      const auto w0 = select(0.0f, pool.closure_sample_weight(0u),
                             eligible_closure(t0, domain));
      const auto t1 = pool.closure_type(1u);
      const auto w1 = select(0.0f, pool.closure_sample_weight(1u),
                             eligible_closure(t1, domain));
      const auto sum_w = w0 + w1;
      const auto target = random.z * sum_w;
      $if(target < w0) {
        sampled = 0u;
        reused_random = make_float3(random.xy(), target / w0);
      }
      $elif(target < sum_w) {
        sampled = 1u;
        reused_random = make_float3(random.xy(), (target - w0) / w1);
      };
    }
    $else {
      Float sum_sample_weight = 0.0f;
      UInt index = 0u;
      $while(index < pool.count()) {
        const auto t = pool.closure_type(index);
        $if(eligible_closure(t, domain)) {
          sum_sample_weight += pool.closure_sample_weight(index);
        };
        index += 1u;
      };

      const auto target = random.z * sum_sample_weight;
      Float partial_sum = 0.0f;
      index = 0u;
      $while(index < pool.count()) {
        const auto t = pool.closure_type(index);
        $if(eligible_closure(t, domain)) {
          const auto sw = pool.closure_sample_weight(index);
          const auto next_sum = partial_sum + sw;
          $if(target < next_sum) {
            sampled = index;
            reused_random = make_float3(random.xy(), (target - partial_sum) / sw);
            $break;
          };
          partial_sum = next_sum;
        };
        index += 1u;
      };
    };
  };

  return {.index = sampled, .random = reused_random};
}

template <typename WeightT>
[[nodiscard]] WeightT scale_bssrdf_sample_weight(
    const shaders::ClosurePool &pool, WeightT weight,
    Expr<float> selected_sample_weight) noexcept {
  if (pool.capacity() <= 1u) {
    return weight;
  }
  $if(pool.count() > 1u) {
    Float sum_sample_weight = 0.0f;
    UInt index = 0u;
    $while(index < pool.count()) {
      const auto common = pool.common(index);
      $if(closure::is_bsdf_or_bssrdf(common.type)) {
        sum_sample_weight += common.sample_weight;
      };
      index += 1u;
    };
    weight *= sum_sample_weight / selected_sample_weight;
  };
  return weight;
}

Float3 bssrdf_sample_weight(
    const shaders::ShaderData &shader_data, Expr<std::uint32_t> closure_index) noexcept {
  const auto &pool = *shader_data.closure;
  const auto selected = pool.common(closure_index);
  return scale_bssrdf_sample_weight(pool, selected.weight,
                                    selected.sample_weight);
}

SampledSpectrum bssrdf_sample_weight_spectral(
    const shaders::ShaderData &shader_data, Expr<std::uint32_t> closure_index,
    const SpectrumInstance &spectrum,
    const SampledWavelengths &swl) noexcept {
  const auto &pool = *shader_data.closure;
  const auto selected = pool.common(closure_index);
  const auto base =
      closure_spectral_weight(pool, closure_index, selected, spectrum, swl);
  return scale_bssrdf_sample_weight(pool, base, selected.sample_weight);
}

MixtureSample
sample_selected_closure(const shaders::KernelGlobals &kernel_globals,
                                   shaders::ShaderData &shader_data,
                                   const ClosurePick &pick,
                                   shaders::closure::ClosureTypeMask closure_types, BsdfTransport transport) noexcept {
  const auto &pool = *shader_data.closure;
  const auto common = pool.common(pick.index);
  const bool spectral = shader_data.spectral_active();
  if (spectral) {
    const auto &spec = *shader_data.spectrum;
    const auto &swl = *shader_data.wavelengths;
    const auto sampled = bsdf_sample_spectral(
        kernel_globals, shader_data, pick.index, pick.random, spec, swl,
        closure_types, transport);
    const bool track_lane_pdf = kernel_globals.xyz3_rough_dispersion();
    auto result = MixtureSample{
        .evaluation =
            zero_evaluation(spec.dimension(), true, track_lane_pdf),
        .wo = sampled.wo,
        .sampled_roughness = sampled.sampled_roughness,
        .eta = sampled.eta,
        .label = sampled.label,
        .spectral_terminated_secondary = sampled.terminated_secondary};

    $if(sampled.pdf != 0.0f) {
      const auto weighted_value =
          sampled.value *
          closure_spectral_weight(pool, pick.index, common, spec, swl);
      bsdf_eval_accum(result.evaluation, common, sampled.wo, weighted_value);
      const auto roughness_squared =
          bsdf_get_specular_roughness_squared(pool, pick.index);
      if (pool.capacity() <= 1u) {
        result.evaluation.pdf = sampled.pdf;
        result.evaluation.average_roughness_squared = roughness_squared;
        if (result.evaluation.spectral_lane_pdf.has_value()) {
          *result.evaluation.spectral_lane_pdf =
              sampled.lane_pdf.has_value()
                  ? *sampled.lane_pdf
                  : spec.constant(sampled.pdf);
        }
      } else {
        $if(pool.count() > 1u) {
          // Evaluate the other lobes at the wavelengths of this sample.
          // A sibling may be sampling the same incident closure for NEE.
          auto evaluation_wavelengths = swl;
          evaluation_wavelengths.secondary_terminated =
              swl.secondary_terminated | sampled.terminated_secondary;
          const Bool is_atom = transport.uses_reduced_radiance() ? Bool{closure::is_scattering(common.type) &
            ((sampled.label & closure::label_singular) != 0u)} :
              Bool{(sampled.label & (closure::label_singular | closure::label_transparent)) != 0u};
          const auto weighted_pdf = sampled.pdf * common.sample_weight;
          const std::optional<SampledSpectrum> initial_lane_pdf =
              track_lane_pdf
                  ? std::optional<SampledSpectrum>{
                        (sampled.lane_pdf.has_value()
                             ? *sampled.lane_pdf
                             : spec.constant(sampled.pdf)) *
                        common.sample_weight}
                  : std::nullopt;
          result.evaluation = evaluate_mixture_mis(
              kernel_globals, shader_data, &evaluation_wavelengths,
              sampled.wo, pick.index, true, 0u,
              result.evaluation, weighted_pdf, common.sample_weight,
              weighted_pdf * roughness_squared, closure_types, transport, is_atom,
              initial_lane_pdf);
          if (!spec.is_xyz3()) {
            $if(sampled.terminated_secondary) {
              result.evaluation.spectral_sum->terminate_secondary();
              result.evaluation.spectral_diffuse->terminate_secondary();
              result.evaluation.spectral_glossy->terminate_secondary();
            };
          }
        }
        $else {
          result.evaluation.pdf = sampled.pdf;
          result.evaluation.average_roughness_squared = roughness_squared;
          if (result.evaluation.spectral_lane_pdf.has_value()) {
            *result.evaluation.spectral_lane_pdf =
                sampled.lane_pdf.has_value()
                    ? *sampled.lane_pdf
                    : spec.constant(sampled.pdf);
          }
        };
      }
    };
    return result;
  }

  const auto sampled = bsdf_sample(kernel_globals, shader_data, pick.index,
                                   pick.random, closure_types, transport);
  auto result =
      MixtureSample{.evaluation = zero_evaluation(),
                              .wo = sampled.wo,
                              .sampled_roughness = sampled.sampled_roughness,
                              .eta = sampled.eta,
                              .label = sampled.label};

  $if(sampled.pdf != 0.0f) {
    const auto weighted_value = sampled.value * common.weight;
    bsdf_eval_accum(result.evaluation, common, sampled.wo, weighted_value);
    const auto roughness_squared =
        bsdf_get_specular_roughness_squared(pool, pick.index);
    if (pool.capacity() <= 1u) {
      result.evaluation.pdf = sampled.pdf;
      result.evaluation.average_roughness_squared = roughness_squared;
    } else {
      $if(pool.count() > 1u) {
        const Bool is_atom = transport.uses_reduced_radiance() ? Bool{closure::is_scattering(common.type) &
            ((sampled.label & closure::label_singular) != 0u)} :
            Bool{(sampled.label & (closure::label_singular | closure::label_transparent)) != 0u};
        const auto weighted_pdf = sampled.pdf * common.sample_weight;
        result.evaluation = evaluate_mixture_mis(
            kernel_globals, shader_data, nullptr, sampled.wo, pick.index, true, 0u,
            result.evaluation, weighted_pdf, common.sample_weight,
            weighted_pdf * roughness_squared, closure_types, transport, is_atom);
      }
      $else {
        result.evaluation.pdf = sampled.pdf;
        result.evaluation.average_roughness_squared = roughness_squared;
      };
    }
  };
  return result;
}

BsdfPdfPair mixture_pdf_pair(const shaders::KernelGlobals &kg,
                                           shaders::ShaderData &forward,
                                           shaders::ShaderData &reverse,
                                           shaders::closure::ClosureTypeMask types,
                                           ClosureDomain domain) noexcept {
  auto fwd = physical_radiance;
  auto rev = adjoint_importance;
  fwd.domain = rev.domain = domain;
  const auto p = evaluate_mixture(kg, forward, reverse.wi,
                                          shaders::shader_use_mis, types, fwd);
  const auto q = evaluate_mixture(kg, reverse, forward.wi,
                                          shaders::shader_use_mis, types, rev);
  return {.forward = p.pdf, .reverse = q.pdf};
}

BsdfPdfPair mixture_atom_pair(
    const shaders::KernelGlobals &kg, shaders::ShaderData &forward, shaders::ShaderData &reverse,
    Expr<unsigned> forward_index, Expr<unsigned> reverse_index,
    shaders::closure::ClosureTypeMask types, ClosureDomain domain) noexcept {
  const auto mass = [&](shaders::ShaderData &sd, Expr<unsigned> index, Expr<luisa::float3> wo,
                        BsdfTransport transport) {
    transport.domain = domain;
    Float result = 0.f;
    const auto &pool = *sd.closure;
    $if(index < pool.count()) {
      const auto common = pool.common(index);
      $if(eligible_closure(common.type, domain) & (common.sample_weight > 0.f) &
          closure::is_bsdf(common.type)) {
        // A microfacet atom's normal is fixed. Select the required side of
        // the Fresnel split, then let the ordinary sampler evaluate the mass.
        // An unsupported reverse direction (e.g. TIR) has zero probability.
        const auto transmit = dot(sd.Ng, sd.wi) * dot(sd.Ng, wo) < 0.f;
        const auto branch = select(0.f, 1.f - 0x1p-24f, transmit);
        const auto sample = sample_selected_closure(
            kg, sd, {.index = index, .random = make_float3(.5f, .5f, branch)}, types, transport);
        const auto diff = sample.wo - wo;
        const auto delta = (sample.label & (closure::label_singular | closure::label_transparent)) != 0u;
        const auto through = (sample.label & closure::label_transmit) != 0u;
        $if(delta & (through == transmit) & (dot(diff, diff) <= 1.e-10f)) {
          result = sample.evaluation.pdf;
        };
      };
    };
    return result;
  };
  return {.forward = mass(forward, forward_index, reverse.wi, physical_radiance),
          .reverse = mass(reverse, reverse_index, forward.wi, adjoint_importance)};
}

} // namespace psycles::render::shaders::bsdf
