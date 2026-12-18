/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "cycles_svm_microfacet_fresnel.h"

#include "thin_film_fresnel.h"

#include <psycles/luisa/cycles_closure.h>

#include <bit>

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::cycles_svm::detail {

using namespace luisa::compute;
namespace closure_type = ::psycles::luisa_backend::cycles_closure;
namespace thin_film = ::psycles::luisa_backend::detail;

namespace {

[[nodiscard]] Float square(Expr<float> value) noexcept {
  return value * value;
}

[[nodiscard]] Float4 square(Expr<luisa::float4> value) noexcept {
  return value * value;
}

[[nodiscard]] Float safe_divide(Expr<float> numerator,
                                Expr<float> denominator) noexcept {
  return select(0.0f, numerator / denominator, denominator != 0.0f);
}

[[nodiscard]] Float fresnel_conductor_channel(
    Expr<float> cosine_incoming, Expr<float> ior,
    Expr<float> extinction) noexcept {
  const auto ior_squared = square(ior);
  const auto extinction_squared = square(extinction);
  const auto two_ior_extinction = 2.0f * ior * extinction;
  const auto t1 = ior_squared - extinction_squared -
                  (1.0f - square(cosine_incoming));
  const auto t2 = sqrt(square(t1) + square(two_ior_extinction));
  const auto u_squared = max(0.5f * (t2 + t1), 0.0f);
  const auto v_squared = max(0.5f * (t2 - t1), 0.0f);
  const auto u = sqrt(u_squared);
  const auto v = sqrt(v_squared);

  const auto reflection_s = safe_divide(
      square(cosine_incoming - u) + v_squared,
      square(cosine_incoming + u) + v_squared);
  const auto t3 = (ior_squared - extinction_squared) * cosine_incoming;
  const auto t4 = two_ior_extinction * cosine_incoming;
  const auto reflection_p = safe_divide(
      square(t3 - u) + square(t4 - v),
      square(t3 + u) + square(t4 + v));
  return 0.5f * (reflection_s + reflection_p);
}

[[nodiscard]] Bool has_reflection(Expr<std::uint32_t> type) noexcept {
  return !closure_type::is_refraction_microfacet(type);
}

[[nodiscard]] Bool has_transmission(Expr<std::uint32_t> type) noexcept {
  const auto reflection = has_reflection(type);
  return closure_type::is_glass_microfacet(type) | !reflection;
}

void apply_lobe_mask(Expr<std::uint32_t> type,
                     MicrofacetFresnelEvaluation &result) noexcept {
  result.reflectance *= select(make_float3(0.0f), make_float3(1.0f),
                               has_reflection(type));
  result.transmittance *= select(make_float3(0.0f), make_float3(1.0f),
                                 has_transmission(type));
}

[[nodiscard]] MicrofacetFresnelEvaluation generalized_schlick_fresnel(
    const KernelGlobals &kernel_globals, const MicrofacetClosure &closure,
    Expr<float> cosine_incoming, bool may_transmit) noexcept {
  const auto fresnel = closure.load_generalized_schlick();
  MicrofacetFresnelEvaluation result{
      .reflectance = make_float3(0.0f),
      .transmittance = make_float3(0.0f),
      .cosine_transmitted = 0.0f};
  const auto usage = kernel_globals.closure_usage();
  const auto without_thin_film = [&] {
    const auto negative_exponent_path = [&] {
      const auto dielectric =
          fresnel_dielectric(cosine_incoming, closure.param.ior);
      const auto real_f0 = f0_from_ior(closure.param.ior);
      const auto interpolation =
          clamp((dielectric.reflectance - real_f0) / (1.0f - real_f0),
                0.0f, 1.0f);
      const auto reflected = lerp(fresnel.f0, fresnel.f90, interpolation);
      result.reflectance = reflected * fresnel.reflection_tint;
      if (may_transmit) {
        result.transmittance =
            (make_float3(1.0f) - reflected) * fresnel.transmission_tint;
        result.cosine_transmitted = dielectric.cosine_transmitted;
      }
    };
    if (!usage.has_fresnel(
            compiler::cycles_svm::ClosureUsage::fresnel_positive_exponent)) {
      negative_exponent_path();
    } else {
      $if(fresnel.exponent < 0.0f) { negative_exponent_path(); }
      $else {
        const auto cosine_transmitted_squared =
            1.0f - (1.0f - square(cosine_incoming)) /
                       square(closure.param.ior);
        $if(cosine_transmitted_squared <= 0.0f) {
          result.reflectance = fresnel.reflection_tint;
          if (may_transmit) {
            result.transmittance = make_float3(0.0f);
          }
        }
        $else {
          const auto cos_t = sqrt(cosine_transmitted_squared);
          const auto fresnel_angle = select(
              cosine_incoming, cos_t, closure.param.ior < 1.0f);
          const auto interpolation =
              pow(1.0f - fresnel_angle, fresnel.exponent);
          const auto reflected = lerp(fresnel.f0, fresnel.f90, interpolation);
          result.reflectance = reflected * fresnel.reflection_tint;
          if (may_transmit) {
            result.cosine_transmitted = cos_t;
            result.transmittance =
                (make_float3(1.0f) - reflected) *
                fresnel.transmission_tint;
          }
        };
      };
    }
  };
  if (kernel_globals.may_have_thin_film()) {
    $if(fresnel.thin_film.thickness >
        thin_film::thin_film_thickness_cutoff) {
      const auto film = thin_film::thin_film_dielectric_fresnel(
          kernel_globals, fresnel.thin_film.thickness,
          fresnel.thin_film.ior, closure.param.ior, fresnel.f0,
          cosine_incoming);
      result.reflectance = film.reflectance * fresnel.reflection_tint;
      if (may_transmit) {
        result.transmittance =
            (make_float3(1.0f) - film.reflectance) *
            fresnel.transmission_tint;
        result.cosine_transmitted = film.cosine_transmitted;
      }
    }
    $else { without_thin_film(); };
  } else {
    without_thin_film();
  }
  return result;
}

[[nodiscard]] MicrofacetFresnelEvaluation conductor_fresnel(
    const KernelGlobals &kernel_globals, const FresnelConductor &fresnel,
    Expr<float> cosine_incoming) noexcept {
  MicrofacetFresnelEvaluation result{
      .reflectance = make_float3(0.0f),
      .transmittance = make_float3(0.0f),
      .cosine_transmitted = 0.0f};
  if (!kernel_globals.may_have_thin_film()) {
    result.reflectance = fresnel_conductor(
        cosine_incoming, fresnel.ior, fresnel.extinction);
    return result;
  }
  $if(fresnel.thin_film.thickness > thin_film::thin_film_thickness_cutoff) {
    result.reflectance = thin_film::thin_film_conductor_fresnel(
        kernel_globals, fresnel.thin_film.thickness,
        fresnel.thin_film.ior, fresnel.ior, fresnel.extinction,
        cosine_incoming);
  }
  $else {
    result.reflectance = fresnel_conductor(
        cosine_incoming, fresnel.ior, fresnel.extinction);
  };
  return result;
}

[[nodiscard]] MicrofacetFresnelEvaluation f82_tint_fresnel(
    const KernelGlobals &kernel_globals, const FresnelF82Tint &fresnel,
    Expr<float> cosine_incoming) noexcept {
  MicrofacetFresnelEvaluation result{
      .reflectance = make_float3(0.0f),
      .transmittance = make_float3(0.0f),
      .cosine_transmitted = 0.0f};
  if (!kernel_globals.may_have_thin_film()) {
    result.reflectance = fresnel_f82(cosine_incoming, fresnel.f0, fresnel.b);
    return result;
  }
  $if(fresnel.thin_film.thickness > thin_film::thin_film_thickness_cutoff) {
    result.reflectance = thin_film::thin_film_f82_fresnel(
        kernel_globals, fresnel.thin_film.thickness,
        fresnel.thin_film.ior, fresnel.f0, fresnel.b, cosine_incoming);
  }
  $else {
    result.reflectance = fresnel_f82(cosine_incoming, fresnel.f0, fresnel.b);
  };
  return result;
}

void apply_lobe_mask_spectral(
    Expr<std::uint32_t> type, const SpectrumInstance &spectrum,
    MicrofacetFresnelSpectralEvaluation &result) noexcept {
  result.reflectance *=
      spec_select(spectrum.zero(), spectrum.one(), has_reflection(type));
  result.transmittance *=
      spec_select(spectrum.zero(), spectrum.one(), has_transmission(type));
}

template <typename Vec>
[[nodiscard]] std::pair<Vec, Vec> fresnel_dielectric_vec(
    Expr<float> cosine_incoming, const Vec &eta, const Vec &zero_v,
    const Vec &one_v, const Vec &eps_v) noexcept {
  const Float cos_i = abs(cosine_incoming);
  const Float sin2_i = 1.0f - square(cosine_incoming);
  const Vec eta_cos_t_sq = eta * eta - sin2_i;
  const auto valid = eta_cos_t_sq > 0.0f;
  const Vec cos_t = -sqrt(luisa::compute::max(eta_cos_t_sq, zero_v)) /
                    luisa::compute::max(eta, eps_v);
  const Vec r_s = (cos_i + eta * cos_t) / (cos_i - eta * cos_t);
  const Vec r_p = (cos_t + eta * cos_i) / (eta * cos_i - cos_t);
  const Vec refl = 0.5f * (r_s * r_s + r_p * r_p);
  return {select(one_v, refl, valid), select(zero_v, cos_t, valid)};
}

struct DielectricFresnelSpectral {
  SampledSpectrum reflectance;
  SampledSpectrum cosine_transmitted;
};

[[nodiscard]] DielectricFresnelSpectral fresnel_dielectric_spectral(
    Expr<float> cosine_incoming, const SampledSpectrum &eta_lambda) noexcept {
  if (eta_lambda.is_scalar()) {
    const auto [r, ct] = fresnel_dielectric_vec<Float>(
        cosine_incoming, eta_lambda.scalar(), 0.0f, 1.0f, 1.0e-6f);
    return {.reflectance = SampledSpectrum::from_scalar(r),
            .cosine_transmitted = SampledSpectrum::from_scalar(ct)};
  }
  if (eta_lambda.is_vec3()) {
    const auto [r, ct] = fresnel_dielectric_vec<Float3>(
        cosine_incoming, eta_lambda.vec3(), make_float3(0.0f), make_float3(1.0f),
        make_float3(1.0e-6f));
    return {.reflectance = SampledSpectrum::from_vec3(r),
            .cosine_transmitted = SampledSpectrum::from_vec3(ct)};
  }
  if (eta_lambda.is_vec4()) {
    const auto [r, ct] = fresnel_dielectric_vec<Float4>(
        cosine_incoming, eta_lambda.vec4(), make_float4(0.0f), make_float4(1.0f),
        make_float4(1.0e-6f));
    return {.reflectance = SampledSpectrum::from_vec4(r),
            .cosine_transmitted = SampledSpectrum::from_vec4(ct)};
  }
  if (eta_lambda.is_vec8()) {
    const auto &v = eta_lambda.vec8();
    const auto [r0, ct0] = fresnel_dielectric_vec<Float4>(
        cosine_incoming, v[0u], make_float4(0.0f), make_float4(1.0f),
        make_float4(1.0e-6f));
    const auto [r1, ct1] = fresnel_dielectric_vec<Float4>(
        cosine_incoming, v[1u], make_float4(0.0f), make_float4(1.0f),
        make_float4(1.0e-6f));
    return {.reflectance = SampledSpectrum::from_vec8(r0, r1),
            .cosine_transmitted = SampledSpectrum::from_vec8(ct0, ct1)};
  }
  const auto &src = eta_lambda.chunks();
  luisa::vector<Float4> refl_c;
  luisa::vector<Float4> ct_c;
  refl_c.reserve(src.size());
  ct_c.reserve(src.size());
  for (const auto &c : src) {
    const auto [r, ct] = fresnel_dielectric_vec<Float4>(
        cosine_incoming, c, make_float4(0.0f), make_float4(1.0f),
        make_float4(1.0e-6f));
    refl_c.emplace_back(r);
    ct_c.emplace_back(ct);
  }
  return {.reflectance = SampledSpectrum::from_chunks(eta_lambda.dim(),
                                                    std::move(refl_c)),
          .cosine_transmitted = SampledSpectrum::from_chunks(eta_lambda.dim(),
                                                             std::move(ct_c))};
}

template <typename Vec>
[[nodiscard]] Vec fresnel_dielectric_none_trans_vec(
    const Vec &refl, const Vec &zero_v, const Vec &one_v) noexcept {
  return select(one_v, zero_v, refl == 1.0f);
}

[[nodiscard]] SampledSpectrum fresnel_dielectric_none_transmittance(
    const SampledSpectrum &refl) noexcept {
  if (refl.is_scalar()) {
    return SampledSpectrum::from_scalar(
        fresnel_dielectric_none_trans_vec<Float>(refl.scalar(), 0.0f, 1.0f));
  }
  if (refl.is_vec3()) {
    return SampledSpectrum::from_vec3(
        fresnel_dielectric_none_trans_vec<Float3>(
            refl.vec3(), make_float3(0.0f), make_float3(1.0f)));
  }
  if (refl.is_vec4()) {
    return SampledSpectrum::from_vec4(
        fresnel_dielectric_none_trans_vec<Float4>(
            refl.vec4(), make_float4(0.0f), make_float4(1.0f)));
  }
  if (refl.is_vec8()) {
    const auto &v = refl.vec8();
    return SampledSpectrum::from_vec8(
        fresnel_dielectric_none_trans_vec<Float4>(
            v[0u], make_float4(0.0f), make_float4(1.0f)),
        fresnel_dielectric_none_trans_vec<Float4>(
            v[1u], make_float4(0.0f), make_float4(1.0f)));
  }
  const auto &src = refl.chunks();
  luisa::vector<Float4> dst;
  dst.reserve(src.size());
  for (const auto &c : src) {
    dst.emplace_back(fresnel_dielectric_none_trans_vec<Float4>(
        c, make_float4(0.0f), make_float4(1.0f)));
  }
  return SampledSpectrum::from_chunks(refl.dim(), std::move(dst));
}

template <typename Vec>
[[nodiscard]] std::tuple<Vec, Vec, Vec> generalized_schlick_pos_exp_vec(
    Expr<float> cosine_incoming, Expr<float> exponent, const Vec &eta,
    const Vec &f0_disp, const Vec &f90, const Vec &refl_tint,
    const Vec &trans_tint, const Vec &zero_v, const Vec &one_v,
    const Vec &eps_v) noexcept {
  const Float sin2_i = 1.0f - square(cosine_incoming);
  const Vec cos_t_sq =
      one_v - sin2_i / luisa::compute::max(eta * eta, eps_v);
  const auto valid = cos_t_sq > 0.0f;
  const Vec cos_t = sqrt(luisa::compute::max(cos_t_sq, zero_v));
  const Vec fresnel_angle = select(one_v * cosine_incoming, cos_t, eta < 1.0f);
  const Vec one_minus = clamp(one_v - fresnel_angle, 0.0f, 1.0f);
  const Vec interp = pow(one_minus, exponent);
  const Vec reflected = lerp(f0_disp, f90, interp);
  const Vec r_out = select(one_v, reflected, valid) * refl_tint;
  const Vec ct_out = select(zero_v, cos_t, valid);
  const Vec t_out = select(zero_v, (one_v - reflected) * trans_tint, valid);
  return {r_out, ct_out, t_out};
}

[[nodiscard]] MicrofacetFresnelSpectralEvaluation
generalized_schlick_fresnel_spectral(
    const KernelGlobals &kernel_globals, const MicrofacetClosure &closure,
    Expr<float> cosine_incoming, const SampledSpectrum &eta_lambda,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    Expr<bool> is_dispersive, bool may_transmit) noexcept {
  const auto fresnel = closure.load_generalized_schlick();
  MicrofacetFresnelSpectralEvaluation result{
      .reflectance = spectrum.zero(),
      .transmittance = spectrum.zero(),
      .cosine_transmitted = spectrum.zero()};
  const auto usage = kernel_globals.closure_usage();
  const auto refl_tint_spec =
      spectrum.decode_reflectance_eval(fresnel.reflection_tint, swl);
  const auto trans_tint_spec =
      spectrum.decode_reflectance_eval(fresnel.transmission_tint, swl);
  const auto f90_spec = spectrum.decode_reflectance_eval(fresnel.f90, swl);
  const Float real_f0_scalar = f0_from_ior(closure.param.ior);
  const auto one_s = spectrum.one();
  const auto eta_minus = eta_lambda - one_s;
  const auto eta_plus = spec_max(eta_lambda + one_s, 1.0e-6f);
  const auto real_f0_lambda = spec_square(eta_minus / eta_plus);
  const auto f0_base_spec = spectrum.decode_reflectance_eval(fresnel.f0, swl);
  const auto f0_disp_spec = spec_select(
      f0_base_spec,
      spec_clamp(real_f0_lambda *
                     (f0_base_spec / max(real_f0_scalar, 1.0e-6f)),
                 0.0f, 1.0f),
      is_dispersive);

  const auto without_thin_film = [&] {
    const auto negative_exponent_path = [&] {
      const auto dielectric =
          fresnel_dielectric_spectral(cosine_incoming, eta_lambda);
      const auto interpolation = spec_clamp(
          (dielectric.reflectance - real_f0_lambda) /
              spec_max(one_s - real_f0_lambda, 1.0e-6f),
          0.0f, 1.0f);
      const auto reflected = spec_lerp(f0_disp_spec, f90_spec, interpolation);
      result.reflectance = reflected * refl_tint_spec;
      if (may_transmit) {
        result.transmittance = (one_s - reflected) * trans_tint_spec;
        result.cosine_transmitted = dielectric.cosine_transmitted;
      }
    };
    if (!usage.has_fresnel(
            compiler::cycles_svm::ClosureUsage::fresnel_positive_exponent)) {
      negative_exponent_path();
    } else {
      $if(fresnel.exponent < 0.0f) { negative_exponent_path(); }
      $else {
        if (eta_lambda.is_scalar()) {
          const auto [r, ct, t] = generalized_schlick_pos_exp_vec<Float>(
              cosine_incoming, fresnel.exponent, eta_lambda.scalar(),
              f0_disp_spec.scalar(), f90_spec.scalar(), refl_tint_spec.scalar(),
              trans_tint_spec.scalar(), 0.0f, 1.0f, 1.0e-6f);
          result.reflectance = SampledSpectrum::from_scalar(r);
          if (may_transmit) {
            result.cosine_transmitted = SampledSpectrum::from_scalar(ct);
            result.transmittance = SampledSpectrum::from_scalar(t);
          }
        } else if (eta_lambda.is_vec3()) {
          const auto [r, ct, t] = generalized_schlick_pos_exp_vec<Float3>(
              cosine_incoming, fresnel.exponent, eta_lambda.vec3(),
              f0_disp_spec.vec3(), f90_spec.vec3(), refl_tint_spec.vec3(),
              trans_tint_spec.vec3(), make_float3(0.0f), make_float3(1.0f),
              make_float3(1.0e-6f));
          result.reflectance = SampledSpectrum::from_vec3(r);
          if (may_transmit) {
            result.cosine_transmitted = SampledSpectrum::from_vec3(ct);
            result.transmittance = SampledSpectrum::from_vec3(t);
          }
        } else if (eta_lambda.is_vec4()) {
          const auto [r, ct, t] = generalized_schlick_pos_exp_vec<Float4>(
              cosine_incoming, fresnel.exponent, eta_lambda.vec4(),
              f0_disp_spec.vec4(), f90_spec.vec4(), refl_tint_spec.vec4(),
              trans_tint_spec.vec4(), make_float4(0.0f), make_float4(1.0f),
              make_float4(1.0e-6f));
          result.reflectance = SampledSpectrum::from_vec4(r);
          if (may_transmit) {
            result.cosine_transmitted = SampledSpectrum::from_vec4(ct);
            result.transmittance = SampledSpectrum::from_vec4(t);
          }
        } else if (eta_lambda.is_vec8()) {
          const auto &ev = eta_lambda.vec8();
          const auto &f0v = f0_disp_spec.vec8();
          const auto &f90v = f90_spec.vec8();
          const auto &rtv = refl_tint_spec.vec8();
          const auto &ttv = trans_tint_spec.vec8();
          const auto [r0, ct0, t0] = generalized_schlick_pos_exp_vec<Float4>(
              cosine_incoming, fresnel.exponent, ev[0u], f0v[0u], f90v[0u],
              rtv[0u], ttv[0u], make_float4(0.0f), make_float4(1.0f),
              make_float4(1.0e-6f));
          const auto [r1, ct1, t1] = generalized_schlick_pos_exp_vec<Float4>(
              cosine_incoming, fresnel.exponent, ev[1u], f0v[1u], f90v[1u],
              rtv[1u], ttv[1u], make_float4(0.0f), make_float4(1.0f),
              make_float4(1.0e-6f));
          result.reflectance = SampledSpectrum::from_vec8(r0, r1);
          if (may_transmit) {
            result.cosine_transmitted = SampledSpectrum::from_vec8(ct0, ct1);
            result.transmittance = SampledSpectrum::from_vec8(t0, t1);
          }
        } else {
          const auto &ev = eta_lambda.chunks();
          const auto &f0v = f0_disp_spec.chunks();
          const auto &f90v = f90_spec.chunks();
          const auto &rtv = refl_tint_spec.chunks();
          const auto &ttv = trans_tint_spec.chunks();
          luisa::vector<Float4> rv, ctv, tv;
          rv.reserve(ev.size());
          ctv.reserve(ev.size());
          tv.reserve(ev.size());
          for (std::size_t k = 0u; k < ev.size(); ++k) {
            const auto [rk, ctk, tk] = generalized_schlick_pos_exp_vec<Float4>(
                cosine_incoming, fresnel.exponent, ev[k], f0v[k], f90v[k],
                rtv[k], ttv[k], make_float4(0.0f), make_float4(1.0f),
                make_float4(1.0e-6f));
            rv.emplace_back(rk);
            ctv.emplace_back(ctk);
            tv.emplace_back(tk);
          }
          result.reflectance =
              SampledSpectrum::from_chunks(eta_lambda.dim(), std::move(rv));
          if (may_transmit) {
            result.cosine_transmitted =
                SampledSpectrum::from_chunks(eta_lambda.dim(), std::move(ctv));
            result.transmittance =
                SampledSpectrum::from_chunks(eta_lambda.dim(), std::move(tv));
          }
        }
      };
    }
  };
  if (kernel_globals.may_have_thin_film()) {
    $if(fresnel.thin_film.thickness >
        thin_film::thin_film_thickness_cutoff) {
      const auto film = spectrum.thin_film_dielectric_fresnel(
          kernel_globals, fresnel.thin_film.thickness, fresnel.thin_film.ior,
          eta_lambda, f0_disp_spec, cosine_incoming, swl.lambdas);
      result.reflectance = film.reflectance * refl_tint_spec;
      if (may_transmit) {
        result.transmittance = (one_s - film.reflectance) * trans_tint_spec;
        result.cosine_transmitted = film.cosine_transmitted;
      }
    }
    $else { without_thin_film(); };
  } else {
    without_thin_film();
  }
  return result;
}

[[nodiscard]] MicrofacetFresnelSpectralEvaluation conductor_fresnel_spectral(
    const KernelGlobals &kernel_globals, const FresnelConductor &fresnel,
    Expr<float> cosine_incoming, const SpectrumInstance &spectrum,
    const SampledWavelengths &swl) noexcept {
  MicrofacetFresnelSpectralEvaluation result{
      .reflectance = spectrum.zero(),
      .transmittance = spectrum.zero(),
      .cosine_transmitted = spectrum.zero()};
  if (kernel_globals.may_have_thin_film()) {
    $if(fresnel.thin_film.thickness > thin_film::thin_film_thickness_cutoff) {
      const auto sub_ior =
          spectrum.decode_reflectance_eval(fresnel.ior, swl);
      const auto sub_ext =
          spectrum.decode_reflectance_eval(fresnel.extinction, swl);
      result.reflectance = spectrum.thin_film_conductor_fresnel(
          kernel_globals, fresnel.thin_film.thickness, fresnel.thin_film.ior,
          sub_ior, sub_ext, cosine_incoming, swl.lambdas);
    }
    $else {
      const Float3 refl_rgb = fresnel_conductor(
          cosine_incoming, fresnel.ior, fresnel.extinction);
      result.reflectance = spectrum.decode_reflectance_eval(refl_rgb, swl);
    };
  } else {
    const Float3 refl_rgb = fresnel_conductor(
        cosine_incoming, fresnel.ior, fresnel.extinction);
    result.reflectance = spectrum.decode_reflectance_eval(refl_rgb, swl);
  }
  return result;
}

[[nodiscard]] MicrofacetFresnelSpectralEvaluation f82_tint_fresnel_spectral(
    const KernelGlobals &kernel_globals, const FresnelF82Tint &fresnel,
    Expr<float> cosine_incoming, const SpectrumInstance &spectrum,
    const SampledWavelengths &swl) noexcept {
  MicrofacetFresnelSpectralEvaluation result{
      .reflectance = spectrum.zero(),
      .transmittance = spectrum.zero(),
      .cosine_transmitted = spectrum.zero()};
  if (kernel_globals.may_have_thin_film()) {
    $if(fresnel.thin_film.thickness > thin_film::thin_film_thickness_cutoff) {
      const auto f0_spec = spectrum.decode_reflectance_eval(fresnel.f0, swl);
      const auto b_spec =
          spectrum.decode_reflectance_eval(
              max(fresnel.b, make_float3(0.0f)), swl) -
          spectrum.decode_reflectance_eval(
              max(-fresnel.b, make_float3(0.0f)), swl);
      result.reflectance = spectrum.thin_film_f82_fresnel(
          kernel_globals, fresnel.thin_film.thickness, fresnel.thin_film.ior,
          f0_spec, b_spec, cosine_incoming, swl.lambdas);
    }
    $else {
      const Float3 refl_rgb =
          fresnel_f82(cosine_incoming, fresnel.f0, fresnel.b);
      result.reflectance = spectrum.decode_reflectance_eval(refl_rgb, swl);
    };
  } else {
    const Float3 refl_rgb =
        fresnel_f82(cosine_incoming, fresnel.f0, fresnel.b);
    result.reflectance = spectrum.decode_reflectance_eval(refl_rgb, swl);
  }
  return result;
}

} // namespace

Float f0_from_ior(Expr<float> ior) noexcept {
  const auto ratio = (ior - 1.0f) / (ior + 1.0f);
  return ratio * ratio;
}

DielectricFresnel fresnel_dielectric(Expr<float> cosine_incoming,
                                     Expr<float> ior) noexcept {
  const auto eta_cosine_transmitted_squared =
      square(ior) - (1.0f - square(cosine_incoming));
  DielectricFresnel result{
      .reflectance = 1.0f,
      .cosine_transmitted = 0.0f};
  /* Preserve Cycles' negative TIR predicate. The regular divisions do not
   * enter the AST/control-flow region of the rejected domain. */
  $if(eta_cosine_transmitted_squared <= 0.0f) {}
  $else {
    const auto cosine_i = abs(cosine_incoming);
    const auto cosine_t =
        -sqrt(max(eta_cosine_transmitted_squared, 0.0f)) / ior;
    const auto reflection_s =
        (cosine_i + ior * cosine_t) / (cosine_i - ior * cosine_t);
    const auto reflection_p =
        (cosine_t + ior * cosine_i) / (ior * cosine_i - cosine_t);
    result.reflectance =
        0.5f * (square(reflection_s) + square(reflection_p));
    result.cosine_transmitted = cosine_t;
  };
  return result;
}

Float3 fresnel_conductor(Expr<float> cosine_incoming,
                         Expr<luisa::float3> ior,
                         Expr<luisa::float3> extinction) noexcept {
  return make_float3(
      fresnel_conductor_channel(cosine_incoming, ior.x, extinction.x),
      fresnel_conductor_channel(cosine_incoming, ior.y, extinction.y),
      fresnel_conductor_channel(cosine_incoming, ior.z, extinction.z));
}

Float3 fresnel_f82(Expr<float> cosine_incoming,
                   Expr<luisa::float3> f0,
                   Expr<luisa::float3> b) noexcept {
  const auto s = clamp(1.0f - cosine_incoming, 0.0f, 1.0f);
  const auto s2 = s * s;
  const auto s5 = s2 * s2 * s;
  return clamp(lerp(f0, make_float3(1.0f), s5) -
                   b * cosine_incoming * s5 * s,
               make_float3(0.0f), make_float3(1.0f));
}

MicrofacetFresnelEvaluation microfacet_fresnel(
    const KernelGlobals &kernel_globals, const MicrofacetClosure &closure,
    Expr<float> cosine_incoming, bool may_transmit) noexcept {
  using Usage = compiler::cycles_svm::ClosureUsage;
  const auto usage = kernel_globals.closure_usage();
  MicrofacetFresnelEvaluation result{
      .reflectance = make_float3(0.0f),
      .transmittance = make_float3(0.0f),
      .cosine_transmitted = 0.0f};
  constexpr auto model_bits =
      Usage::fresnel_dielectric | Usage::fresnel_conductor |
      Usage::fresnel_f82_tint | Usage::fresnel_generalized_schlick |
      Usage::fresnel_none | Usage::fresnel_turquin_schlick;
  const auto active_models = usage.microfacet_fresnel_mask & model_bits;
  const auto eval_dielectric = [&] {
    const auto dielectric =
        fresnel_dielectric(cosine_incoming, closure.param.ior);
    result.reflectance = make_float3(dielectric.reflectance);
    if (may_transmit) {
      result.transmittance = make_float3(1.0f - dielectric.reflectance);
      result.cosine_transmitted = dielectric.cosine_transmitted;
    }
  };
  const auto eval_conductor = [&] {
    if (closure.storage != nullptr) {
      const auto typed =
          closure.storage->microfacet_conductor(closure.storage_index);
      result =
          conductor_fresnel(kernel_globals, typed.conductor, cosine_incoming);
    }
  };
  const auto eval_f82 = [&] {
    if (closure.storage != nullptr) {
      const auto typed =
          closure.storage->microfacet_f82_tint(closure.storage_index);
      result = f82_tint_fresnel(kernel_globals, typed.f82_tint, cosine_incoming);
    }
  };
  const auto eval_gs = [&] {
    result = generalized_schlick_fresnel(
        kernel_globals, closure, cosine_incoming, may_transmit);
  };
  const auto eval_turquin = [&] {
    const auto params = closure.load_generalized_schlick();
    const auto s = clamp(1.0f - cosine_incoming, 0.0f, 1.0f);
    const auto t = square(square(s)) * s;
    // ggx_eval and ggx_sample both multiply by 1/E afterwards. The
    // resulting reflectance is F * (1 + F * (1 - E) / E).
    const auto energy = 1.0f / closure.param.energy_scale;
    const auto reflected = lerp(params.f0, params.f90, t);
    result.reflectance = reflected *
        lerp(make_float3(energy), make_float3(1.0f), reflected);
  };
  const auto eval_none = [&] {
    result.reflectance = make_float3(1.0f);
    if (may_transmit) {
      result.transmittance = make_float3(1.0f);
      $if(has_transmission(closure.common.type)) {
        const auto dielectric =
            fresnel_dielectric(cosine_incoming, closure.param.ior);
        result.cosine_transmitted = dielectric.cosine_transmitted;
        $if(dielectric.reflectance == 1.0f) {
          result.transmittance = make_float3(0.0f);
        };
      };
    }
  };

  if (std::has_single_bit(active_models)) {
    if (active_models == Usage::fresnel_dielectric) {
      eval_dielectric();
    } else if (active_models == Usage::fresnel_conductor) {
      eval_conductor();
    } else if (active_models == Usage::fresnel_f82_tint) {
      eval_f82();
    } else if (active_models == Usage::fresnel_generalized_schlick) {
      eval_gs();
    } else if (active_models == Usage::fresnel_turquin_schlick) {
      eval_turquin();
    } else if (active_models == Usage::fresnel_none) {
      eval_none();
    }
  } else {
    $switch(closure.param.fresnel_type) {
      if (usage.has_fresnel(Usage::fresnel_dielectric)) {
        $case(static_cast<std::uint32_t>(MicrofacetFresnel::dielectric)) {
          eval_dielectric();
        };
      }
      if (usage.has_fresnel(Usage::fresnel_conductor)) {
        $case(static_cast<std::uint32_t>(MicrofacetFresnel::conductor)) {
          eval_conductor();
        };
      }
      if (usage.has_fresnel(Usage::fresnel_f82_tint)) {
        $case(static_cast<std::uint32_t>(MicrofacetFresnel::f82_tint)) {
          eval_f82();
        };
      }
      if (usage.has_fresnel(Usage::fresnel_generalized_schlick)) {
        $case(static_cast<std::uint32_t>(
            MicrofacetFresnel::generalized_schlick)) {
          eval_gs();
        };
      }
      if (usage.has_fresnel(Usage::fresnel_turquin_schlick)) {
        $case(static_cast<std::uint32_t>(MicrofacetFresnel::turquin_schlick)) {
          eval_turquin();
        };
      }
      if (usage.has_fresnel(Usage::fresnel_none)) {
        $case(static_cast<std::uint32_t>(MicrofacetFresnel::none)) {
          eval_none();
        };
      }
      $default{};
    };
  }
  if (may_transmit) {
    apply_lobe_mask(closure.common.type, result);
  }
  return result;
}

MicrofacetFresnelEvaluation microfacet_fresnel(
    const KernelGlobals &kernel_globals,
    const MicrofacetConductorClosure &closure,
    Expr<float> cosine_incoming, bool may_transmit) noexcept {
  auto result = conductor_fresnel(kernel_globals, closure.conductor, cosine_incoming);
  if (may_transmit) {
    apply_lobe_mask(closure.common.type, result);
  }
  return result;
}

MicrofacetFresnelEvaluation microfacet_fresnel(
    const KernelGlobals &kernel_globals,
    const MicrofacetF82TintClosure &closure,
    Expr<float> cosine_incoming, bool may_transmit) noexcept {
  auto result = f82_tint_fresnel(kernel_globals, closure.f82_tint, cosine_incoming);
  if (may_transmit) {
    apply_lobe_mask(closure.common.type, result);
  }
  return result;
}

MicrofacetFresnelSpectralEvaluation microfacet_fresnel_spectral(
    const KernelGlobals &kernel_globals, const MicrofacetClosure &closure,
    Expr<float> cosine_incoming, const SampledSpectrum &eta_lambda,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    Expr<bool> is_dispersive, bool may_transmit) noexcept {
  using Usage = compiler::cycles_svm::ClosureUsage;
  const auto usage = kernel_globals.closure_usage();
  MicrofacetFresnelSpectralEvaluation result{
      .reflectance = spectrum.zero(),
      .transmittance = spectrum.zero(),
      .cosine_transmitted = spectrum.zero()};
  constexpr auto model_bits =
      Usage::fresnel_dielectric | Usage::fresnel_conductor |
      Usage::fresnel_f82_tint | Usage::fresnel_generalized_schlick |
      Usage::fresnel_none | Usage::fresnel_turquin_schlick;
  const auto active_models = usage.microfacet_fresnel_mask & model_bits;
  const auto eval_dielectric = [&] {
    const auto dielectric =
        fresnel_dielectric_spectral(cosine_incoming, eta_lambda);
    result.reflectance = dielectric.reflectance;
    if (may_transmit) {
      result.transmittance = spectrum.one() - dielectric.reflectance;
      result.cosine_transmitted = dielectric.cosine_transmitted;
    }
  };
  const auto eval_conductor = [&] {
    if (closure.storage != nullptr) {
      const auto typed =
          closure.storage->microfacet_conductor(closure.storage_index);
      result = conductor_fresnel_spectral(kernel_globals, typed.conductor,
                                          cosine_incoming, spectrum, swl);
    }
  };
  const auto eval_f82 = [&] {
    if (closure.storage != nullptr) {
      const auto typed =
          closure.storage->microfacet_f82_tint(closure.storage_index);
      result = f82_tint_fresnel_spectral(kernel_globals, typed.f82_tint,
                                         cosine_incoming, spectrum, swl);
    }
  };
  const auto eval_gs = [&] {
    result = generalized_schlick_fresnel_spectral(
        kernel_globals, closure, cosine_incoming, eta_lambda, spectrum, swl,
        is_dispersive, may_transmit);
  };
  const auto eval_turquin = [&] {
    const auto params = closure.load_generalized_schlick();
    const auto s = clamp(1.0f - cosine_incoming, 0.0f, 1.0f);
    const auto t = square(square(s)) * s;
    // ggx_eval and ggx_sample both multiply by 1/E afterwards. The
    // resulting reflectance is F * (1 + F * (1 - E) / E).
    const auto energy = 1.0f / closure.param.energy_scale;
    const auto f0 = spectrum.decode_reflectance_eval(params.f0, swl);
    const auto f90 = spectrum.decode_reflectance_eval(params.f90, swl);
    const auto reflected = f0 + (f90 - f0) * t;
    result.reflectance = reflected *
        (spectrum.one() * energy + reflected * (1.0f - energy));
  };
  const auto eval_none = [&] {
    result.reflectance = spectrum.one();
    if (may_transmit) {
      $if(has_transmission(closure.common.type)) {
        const auto dielectric =
            fresnel_dielectric_spectral(cosine_incoming, eta_lambda);
        result.cosine_transmitted = dielectric.cosine_transmitted;
        result.transmittance =
            fresnel_dielectric_none_transmittance(dielectric.reflectance);
      }
      $else { result.transmittance = spectrum.one(); };
    }
  };

  if (std::has_single_bit(active_models)) {
    if (active_models == Usage::fresnel_dielectric) {
      eval_dielectric();
    } else if (active_models == Usage::fresnel_conductor) {
      eval_conductor();
    } else if (active_models == Usage::fresnel_f82_tint) {
      eval_f82();
    } else if (active_models == Usage::fresnel_generalized_schlick) {
      eval_gs();
    } else if (active_models == Usage::fresnel_turquin_schlick) {
      eval_turquin();
    } else if (active_models == Usage::fresnel_none) {
      eval_none();
    }
  } else {
    $switch(closure.param.fresnel_type) {
      if (usage.has_fresnel(Usage::fresnel_dielectric)) {
        $case(static_cast<std::uint32_t>(MicrofacetFresnel::dielectric)) {
          eval_dielectric();
        };
      }
      if (usage.has_fresnel(Usage::fresnel_conductor)) {
        $case(static_cast<std::uint32_t>(MicrofacetFresnel::conductor)) {
          eval_conductor();
        };
      }
      if (usage.has_fresnel(Usage::fresnel_f82_tint)) {
        $case(static_cast<std::uint32_t>(MicrofacetFresnel::f82_tint)) {
          eval_f82();
        };
      }
      if (usage.has_fresnel(Usage::fresnel_generalized_schlick)) {
        $case(static_cast<std::uint32_t>(
            MicrofacetFresnel::generalized_schlick)) {
          eval_gs();
        };
      }
      if (usage.has_fresnel(Usage::fresnel_turquin_schlick)) {
        $case(static_cast<std::uint32_t>(MicrofacetFresnel::turquin_schlick)) {
          eval_turquin();
        };
      }
      if (usage.has_fresnel(Usage::fresnel_none)) {
        $case(static_cast<std::uint32_t>(MicrofacetFresnel::none)) {
          eval_none();
        };
      }
      $default{};
    };
  }
  if (may_transmit) {
    apply_lobe_mask_spectral(closure.common.type, spectrum, result);
  }
  return result;
}

} // namespace psycles::luisa_backend::cycles_svm::detail
