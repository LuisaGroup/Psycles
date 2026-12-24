#include <psycles/render/spectra/spectrum.h>

#include <psycles/render/integrators/transport/state.h>
#include "../surfaces/thin_film_fresnel.h"

namespace psycles::luisa_backend {

using namespace luisa::compute;

namespace {

[[nodiscard]] Float3 xyz3_rotate3(Expr<luisa::float3> v,
                                  Expr<std::uint32_t> h) noexcept {
  const Float l0 = select(select(v.z, v.y, h == 1u), v.x, h == 0u);
  const Float l1 = select(select(v.x, v.z, h == 1u), v.y, h == 0u);
  const Float l2 = select(select(v.y, v.x, h == 1u), v.z, h == 0u);
  return make_float3(l0, l1, l2);
}

[[nodiscard]] Float3 xyz3_unrotate3(Expr<luisa::float3> e,
                                    Expr<std::uint32_t> h) noexcept {
  const auto h1 = make_float3(e.z, e.x, e.y);
  const auto h2 = make_float3(e.y, e.z, e.x);
  return select(select(h2, h1, h == 1u), e, h == 0u);
}

[[nodiscard]] UInt direct_light_byte_offset(Expr<std::uint32_t> cap,
                                            std::uint32_t stripe,
                                            Expr<std::uint32_t> slot,
                                            std::uint32_t elem_size) noexcept {
  return cap * stripe + slot * elem_size;
}

class Xyz3SpectrumInstance final : public SpectrumInstance {
private:
  contract::SpectrumConfig _config;
  const cycles_spectrum::SpectralTablesGpu *_tables;

public:
  Xyz3SpectrumInstance(contract::SpectrumConfig config,
                       const cycles_spectrum::SpectralTablesGpu *tables) noexcept
      : _config{std::move(config)}, _tables{tables} {}

  [[nodiscard]] std::string_view name() const noexcept override {
    return "xyz3";
  }
  [[nodiscard]] contract::SpectrumConfig config() const noexcept override {
    return _config;
  }
  [[nodiscard]] std::uint32_t dimension() const noexcept override { return 3u; }
  [[nodiscard]] bool is_fixed() const noexcept override { return false; }
  [[nodiscard]] bool supports_dispersion() const noexcept override {
    return true;
  }
  [[nodiscard]] bool has_wavelength_state() const noexcept override {
    return true;
  }
  [[nodiscard]] bool is_xyz3() const noexcept override { return true; }
  [[nodiscard]] bool allows_negative_rgb() const noexcept override {
    return true;
  }

  [[nodiscard]] bool needs_wavefront_pdf_ratio(
      bool scene_has_dispersive) const noexcept override {
    return scene_has_dispersive;
  }
  [[nodiscard]] bool needs_rough_dispersion_lane_pdf(
      bool scene_has_dispersive) const noexcept override {
    return scene_has_dispersive;
  }

  [[nodiscard]] const cycles_spectrum::SpectralTablesGpu *
  tables() const noexcept override {
    return _tables;
  }

  [[nodiscard]] SampledWavelengths sample_wavelengths(
      Expr<float> u) const noexcept override {
    return reconstruct_wavelengths_from_u(u, UInt{0u});
  }

  void init_wavefront_state(bool scene_has_dispersive, bool force_collapse,
                            Expr<float> u_lambda, SampledSpectrum &throughput,
                            WavefrontSpectrumState &state,
                            UInt &path_flags) const noexcept override {
    if (state.u_lambda.has_value()) {
      *state.u_lambda = u_lambda;
    } else {
      state.u_lambda.emplace(Float{u_lambda});
    }
    if (needs_wavefront_pdf_ratio(scene_has_dispersive)) {
      if (state.pdf_ratio.has_value()) {
        *state.pdf_ratio = make_float3(1.0f);
      } else {
        state.pdf_ratio.emplace(make_float3(1.0f));
      }
    } else {
      state.pdf_ratio.reset();
    }
    throughput.assign_or_rebind(one());
    if (force_collapse) {
      const auto swl = reconstruct_wavelengths(state, path_flags);
      collapse_to_hero(throughput, state, swl, path_flags, 1.0f);
    }
  }

  [[nodiscard]] SampledWavelengths reconstruct_wavelengths(
      const WavefrontSpectrumState &state,
      Expr<std::uint32_t> path_flags) const noexcept override {
    LUISA_ASSERT(state.u_lambda.has_value(),
                 "xyz3 reconstruct_wavelengths requires u_lambda.");
    return reconstruct_wavelengths_from_u(*state.u_lambda, path_flags);
  }

  [[nodiscard]] SampledWavelengths reconstruct_wavelengths_from_u(
      Expr<float> u_lambda, Expr<std::uint32_t> path_flags) const noexcept override {
    const Bool collapsed =
        (path_flags & cycles_path_state::flag_spectral_collapsed) != 0u;
    const auto decoded = cycles_spectrum::xyz3_decode_u(u_lambda);
    const Float3 base_lambdas =
        cycles_spectrum::sample_xyz3_lambdas(*_tables, decoded.u);
    const Float h_lambda =
        cycles_spectrum::xyz3_hero(base_lambdas, decoded.hero_index);
    const Float3 eff_xyz =
        select(base_lambdas, make_float3(h_lambda), collapsed);
    const Float3 eval_l =
        select(xyz3_rotate3(base_lambdas, decoded.hero_index),
               make_float3(h_lambda), collapsed);
    return SampledWavelengths{
        .lambdas = SampledSpectrum::from_vec3(eval_l),
        .pdfs = SampledSpectrum::one(3u),
        .secondary_terminated = collapsed,
        .hero_index = decoded.hero_index,
        .raw_lambdas_xyz = eff_xyz};
  }

  [[nodiscard]] SampledSpectrum to_eval_order(
      const SampledSpectrum &s, const SampledWavelengths &swl) const noexcept override {
    LUISA_ASSERT(swl.hero_index.has_value(),
                 "xyz3 to_eval_order requires hero_index.");
    return SampledSpectrum::from_vec3(xyz3_rotate3(s.vec3(), *swl.hero_index));
  }

  [[nodiscard]] SampledSpectrum from_eval_order(
      const SampledSpectrum &s, const SampledWavelengths &swl) const noexcept override {
    LUISA_ASSERT(swl.hero_index.has_value(),
                 "xyz3 from_eval_order requires hero_index.");
    return SampledSpectrum::from_vec3(
        xyz3_unrotate3(s.vec3(), *swl.hero_index));
  }

  void collapse_to_hero(SampledSpectrum &throughput,
                        WavefrontSpectrumState &state,
                        const SampledWavelengths &swl, UInt &path_flags,
                        Expr<float> hero_bsdf_weight) const noexcept override {
    LUISA_ASSERT(swl.hero_index.has_value() && swl.raw_lambdas_xyz.has_value(),
                 "xyz3 collapse_to_hero requires hero_index and raw_lambdas_xyz.");
    $if(swl.secondary_terminated) { throughput *= hero_bsdf_weight; }
    $else {
      const auto h = *swl.hero_index;
      const auto h_lambda = cycles_spectrum::xyz3_hero(*swl.raw_lambdas_xyz, h);
      const auto w_raw =
          cycles_spectrum::xyz3_collapse_weight(*_tables, h_lambda);
      const Float t_h = cycles_spectrum::xyz3_hero(throughput.vec3(), h);
      Float cf = 1.0f;
      if (state.pdf_ratio.has_value()) {
        const Float3 &r = *state.pdf_ratio;
        const Float r_h = cycles_spectrum::xyz3_hero(r, h);
        const Float r_mean = (r.x + r.y + r.z) * (1.0f / 3.0f);
        cf = select(0.0f, r_mean / max(r_h, 1.0e-30f), r_h > 0.0f);
      }
      throughput =
          SampledSpectrum::from_vec3((t_h * cf * hero_bsdf_weight) * w_raw);
    };
    path_flags |= cycles_path_state::flag_spectral_collapsed;
    if (state.pdf_ratio.has_value()) {
      *state.pdf_ratio = make_float3(1.0f);
    }
  }

  [[nodiscard]] Float update_rough_dispersion_mis(
      SampledSpectrum &throughput, WavefrontSpectrumState &state,
      const SampledWavelengths &swl, const SampledSpectrum &f_eval,
      Expr<float> scalar_pdf, const std::optional<SampledSpectrum> &lane_pdf,
      UInt &) const noexcept override {
    LUISA_ASSERT(swl.hero_index.has_value(),
                 "xyz3 update_rough_dispersion_mis requires hero_index.");
    const auto h = *swl.hero_index;
    const Float3 f_xyz = xyz3_unrotate3(f_eval.vec3(), h);
    if (!state.pdf_ratio.has_value() || !lane_pdf.has_value()) {
      throughput *=
          SampledSpectrum::from_vec3(f_xyz / max(scalar_pdf, 1.0e-30f));
      return scalar_pdf;
    }
    const Float3 p_xyz = max(xyz3_unrotate3(lane_pdf->vec3(), h), make_float3(0.0f));
    Float3 &r = *state.pdf_ratio;
    const Float r_sum = max(r.x + r.y + r.z, 1.0e-30f);
    const Float p_bar_raw = dot(r, p_xyz) / r_sum;
    const Float p_bar = select(p_bar_raw, scalar_pdf, swl.secondary_terminated);
    throughput *= SampledSpectrum::from_vec3(f_xyz / max(p_bar, 1.0e-30f));
    $if(!swl.secondary_terminated) {
      const Float3 next_r = r * p_xyz;
      const Float next_sum = next_r.x + next_r.y + next_r.z;
      r = select(make_float3(1.0f),
                 next_r * (3.0f / max(next_sum, 1.0e-30f)),
                 next_sum > 1.0e-30f);
    };
    return p_bar;
  }

  [[nodiscard]] Float mis_pdf(
      const WavefrontSpectrumState &state, const SampledWavelengths &swl,
      Expr<float> scalar_pdf,
      const std::optional<SampledSpectrum> &lane_pdf) const noexcept override {
    if (!state.pdf_ratio.has_value() || !lane_pdf.has_value() ||
        !swl.hero_index.has_value()) {
      return scalar_pdf;
    }
    const Float3 p_xyz = max(
        xyz3_unrotate3(lane_pdf->vec3(), *swl.hero_index), make_float3(0.0f));
    const Float3 &r = *state.pdf_ratio;
    const Float r_sum = max(r.x + r.y + r.z, 1.0e-30f);
    return select(dot(r, p_xyz) / r_sum, scalar_pdf, swl.secondary_terminated);
  }

  [[nodiscard]] Float hero_caustic_factor(
      const WavefrontSpectrumState &state,
      const SampledWavelengths &swl) const noexcept override {
    if (!state.pdf_ratio.has_value() || !swl.hero_index.has_value()) {
      return 1.0f;
    }
    const Float3 &r = *state.pdf_ratio;
    const Float r_h = cycles_spectrum::xyz3_hero(r, *swl.hero_index);
    const Float r_mean = (r.x + r.y + r.z) * (1.0f / 3.0f);
    return select(1.0f, select(0.0f, r_mean / max(r_h, 1.0e-30f), r_h > 0.0f),
                  !swl.secondary_terminated);
  }

  [[nodiscard]] SampledSpectrum decode_reflectance(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    LUISA_ASSERT(swl.raw_lambdas_xyz.has_value(),
                 "xyz3 decode_reflectance requires raw_lambdas_xyz.");
    const auto &l3 = *swl.raw_lambdas_xyz;
    return SampledSpectrum::from_vec3(
        cycles_spectrum::rgb_to_spectrum_reflectance(*_tables, rgb,
                                                     make_float4(l3, l3.x))
            .xyz());
  }

  [[nodiscard]] SampledSpectrum decode_illuminant(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    LUISA_ASSERT(swl.raw_lambdas_xyz.has_value(),
                 "xyz3 decode_illuminant requires raw_lambdas_xyz.");
    const auto &l3 = *swl.raw_lambdas_xyz;
    return SampledSpectrum::from_vec3(
        cycles_spectrum::rgb_to_spectrum_illuminant(*_tables, rgb,
                                                    make_float4(l3, l3.x))
            .xyz());
  }

  [[nodiscard]] SampledSpectrum decode_scale_invariant(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    LUISA_ASSERT(swl.raw_lambdas_xyz.has_value(),
                 "xyz3 decode_scale_invariant requires raw_lambdas_xyz.");
    const auto &l3 = *swl.raw_lambdas_xyz;
    return SampledSpectrum::from_vec3(
        cycles_spectrum::scale_invariant_rgb_to_spectrum(*_tables, rgb,
                                                         make_float4(l3, l3.x))
            .xyz());
  }

  [[nodiscard]] SampledSpectrum decode_reflectance_eval(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    const auto &l3 = swl.lambdas.vec3();
    return SampledSpectrum::from_vec3(
        cycles_spectrum::rgb_to_spectrum_reflectance(*_tables, rgb,
                                                     make_float4(l3, l3.x))
            .xyz());
  }

  [[nodiscard]] SampledSpectrum decode_illuminant_eval(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    const auto &l3 = swl.lambdas.vec3();
    return SampledSpectrum::from_vec3(
        cycles_spectrum::rgb_to_spectrum_illuminant(*_tables, rgb,
                                                    make_float4(l3, l3.x))
            .xyz());
  }

  [[nodiscard]] SampledSpectrum decode_scale_invariant_eval(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    const auto &l3 = swl.lambdas.vec3();
    return SampledSpectrum::from_vec3(
        cycles_spectrum::scale_invariant_rgb_to_spectrum(*_tables, rgb,
                                                         make_float4(l3, l3.x))
            .xyz());
  }

  [[nodiscard]] SampledSpectrum illuminant_spd_eval(
      const SampledWavelengths &swl) const noexcept override {
    const auto &l3 = swl.lambdas.vec3();
    return SampledSpectrum::from_vec3(
        cycles_spectrum::sample_illuminant_4(*_tables, make_float4(l3, l3.x))
            .xyz());
  }

  [[nodiscard]] SampledSpectrum blackbody_eval(
      Expr<float> temperature_kelvin,
      const SampledWavelengths &swl) const noexcept override {
    const auto &l3 = swl.lambdas.vec3();
    return SampledSpectrum::from_vec3(
        cycles_spectrum::blackbody_spd(*_tables, temperature_kelvin,
                                       make_float4(l3, l3.x))
            .xyz());
  }

  [[nodiscard]] SampledSpectrum wavelength_spd_eval(
      Expr<float> center_nm,
      const SampledWavelengths &swl) const noexcept override {
    const auto &l3 = swl.lambdas.vec3();
    return SampledSpectrum::from_vec3(
        cycles_spectrum::wavelength_spd(center_nm, make_float4(l3, l3.x))
            .xyz());
  }

  [[nodiscard]] Float3 evaluate_caustic_rgb(
      const SampledSpectrum &path_throughput, Expr<float> hero_cf,
      const SampledSpectrum &chain_product_eval, Expr<bool> chain_dispersive,
      const SampledWavelengths &swl) const noexcept override {
    LUISA_ASSERT(swl.hero_index.has_value() && swl.raw_lambdas_xyz.has_value(),
                 "xyz3 evaluate_caustic_rgb requires hero_index and raw_lambdas_xyz.");
    const auto h = *swl.hero_index;
    const auto h_lambda = cycles_spectrum::xyz3_hero(*swl.raw_lambdas_xyz, h);
    const auto prod_xyz3 = from_eval_order(chain_product_eval, swl).vec3();
    const auto hero_prod = chain_product_eval.hero();
    const auto collapsed_prev_xyz3 = path_throughput.vec3() * hero_prod;
    const auto t_h = cycles_spectrum::xyz3_hero(path_throughput.vec3(), h);
    const auto w_raw =
        cycles_spectrum::xyz3_collapse_weight(*_tables, h_lambda);
    const auto collapsed_local_xyz3 = (t_h * hero_cf * hero_prod) * w_raw;
    const auto base_xyz3 =
        select(path_throughput.vec3() * prod_xyz3, collapsed_local_xyz3,
               chain_dispersive);
    const auto raw_xyz3 =
        select(base_xyz3, collapsed_prev_xyz3, swl.secondary_terminated);
    return cycles_spectrum::xyz3_to_rgb(*_tables, raw_xyz3);
  }

  [[nodiscard]] Float3 caustic_bsdf_to_rgb(
      const SampledSpectrum &bsdf_eval, Expr<bool>,
      const SampledWavelengths &swl) const noexcept override {
    return reflectance_to_rgb(from_eval_order(bsdf_eval, swl), swl);
  }

  [[nodiscard]] Float3 to_rgb(
      const SampledSpectrum &radiance,
      const SampledWavelengths &) const noexcept override {
    return cycles_spectrum::xyz3_to_rgb(*_tables, radiance.vec3());
  }

  [[nodiscard]] Float3 reflectance_to_rgb(
      const SampledSpectrum &reflectance,
      const SampledWavelengths &swl) const noexcept override {
    LUISA_ASSERT(swl.raw_lambdas_xyz.has_value(),
                 "xyz3 reflectance_to_rgb requires raw_lambdas_xyz.");
    return cycles_spectrum::xyz3_reflectance_to_rgb(
        *_tables, reflectance.vec3(), *swl.raw_lambdas_xyz);
  }

  [[nodiscard]] Float luminance(
      const SampledSpectrum &reflectance,
      const SampledWavelengths &swl) const noexcept override {
    LUISA_ASSERT(swl.raw_lambdas_xyz.has_value(),
                 "xyz3 luminance requires raw_lambdas_xyz.");
    if (_config.detector) {
      // A measured green response need not be CIE y-bar. Use the calibrated
      // three-channel value for any sensor luminance request.
      return dot(reflectance_to_rgb(reflectance, swl), make_float3(_tables->rgb_to_y));
    }
    return cycles_spectrum::xyz3_luminance(
        *_tables, reflectance.vec3(), *swl.raw_lambdas_xyz);
  }

  [[nodiscard]] Float roulette_weight(
      const SampledSpectrum &throughput,
      const SampledWavelengths &) const noexcept override {
    return average(throughput, false);
  }

  [[nodiscard]] Float channel_mis_pdf(
      const SampledSpectrum &pdf_channels, const SampledSpectrum &weights,
      const SampledWavelengths &) const noexcept override {
    const auto &w = weights.vec3();
    const auto sum_w = max(w.x + w.y + w.z, 1.0e-30f);
    return dot(pdf_channels.vec3(), w) / sum_w;
  }

  [[nodiscard]] SampledSpectrum blackbody(
      Expr<float> temperature_kelvin,
      const SampledWavelengths &swl) const noexcept override {
    LUISA_ASSERT(swl.raw_lambdas_xyz.has_value(),
                 "xyz3 blackbody requires raw_lambdas_xyz.");
    const auto &l3 = *swl.raw_lambdas_xyz;
    return SampledSpectrum::from_vec3(
        cycles_spectrum::blackbody_spd(*_tables, temperature_kelvin,
                                       make_float4(l3, l3.x))
            .xyz());
  }

  [[nodiscard]] SampledSpectrum wavelength_spd(
      Expr<float> center_nm,
      const SampledWavelengths &swl) const noexcept override {
    LUISA_ASSERT(swl.raw_lambdas_xyz.has_value(),
                 "xyz3 wavelength_spd requires raw_lambdas_xyz.");
    const auto &l3 = *swl.raw_lambdas_xyz;
    return SampledSpectrum::from_vec3(
        cycles_spectrum::wavelength_spd(center_nm, make_float4(l3, l3.x))
            .xyz());
  }

  [[nodiscard]] Float hero_ior(
      Expr<float> ior_d, Expr<float> abbe_v,
      const SampledWavelengths &swl) const noexcept override {
    const Float h_lambda = swl.lambdas.hero();
    return cycles_spectrum::cauchy_ior(ior_d, abbe_v, make_float4(h_lambda)).x;
  }

  [[nodiscard]] SampledSpectrum lane_iors(
      Expr<float> ior_d, Expr<float> abbe_v,
      const SampledSpectrum &lambdas) const noexcept override {
    const auto &l3 = lambdas.vec3();
    return SampledSpectrum::from_vec3(
        cycles_spectrum::cauchy_ior(ior_d, abbe_v, make_float4(l3, l3.x))
            .xyz());
  }

  [[nodiscard]] ThinFilmDielectricSpectrumFresnel thin_film_dielectric_fresnel(
      const CyclesBsdfTableReader &, Expr<float> thickness,
      Expr<float> film_ior, const SampledSpectrum &substrate_ior,
      const SampledSpectrum &f0, Expr<float> cosine_incoming,
      const SampledSpectrum &lambdas) const noexcept override {
    Float3 refl;
    Float3 cos_t;
    for (std::uint32_t c = 0u; c < 3u; ++c) {
      const auto r = detail::thin_film_dielectric_fresnel_monochromatic(
          thickness, film_ior, substrate_ior.lane(c), f0.lane(c),
          cosine_incoming, lambdas.lane(c));
      if (c == 0u) {
        refl.x = r.reflectance;
        cos_t.x = r.cosine_transmitted;
      } else if (c == 1u) {
        refl.y = r.reflectance;
        cos_t.y = r.cosine_transmitted;
      } else {
        refl.z = r.reflectance;
        cos_t.z = r.cosine_transmitted;
      }
    }
    return {.reflectance = SampledSpectrum::from_vec3(refl),
            .cosine_transmitted = SampledSpectrum::from_vec3(cos_t)};
  }

  [[nodiscard]] SampledSpectrum thin_film_f82_fresnel(
      const CyclesBsdfTableReader &, Expr<float> thickness,
      Expr<float> film_ior, const SampledSpectrum &f0, const SampledSpectrum &b,
      Expr<float> cosine_incoming,
      const SampledSpectrum &lambdas) const noexcept override {
    return SampledSpectrum::from_vec3(make_float3(
        detail::thin_film_f82_fresnel_monochromatic(
            thickness, film_ior, f0.lane(0u), b.lane(0u), cosine_incoming,
            lambdas.lane(0u)),
        detail::thin_film_f82_fresnel_monochromatic(
            thickness, film_ior, f0.lane(1u), b.lane(1u), cosine_incoming,
            lambdas.lane(1u)),
        detail::thin_film_f82_fresnel_monochromatic(
            thickness, film_ior, f0.lane(2u), b.lane(2u), cosine_incoming,
            lambdas.lane(2u))));
  }

  [[nodiscard]] SampledSpectrum thin_film_conductor_fresnel(
      const CyclesBsdfTableReader &, Expr<float> thickness,
      Expr<float> film_ior, const SampledSpectrum &substrate_ior,
      const SampledSpectrum &substrate_extinction, Expr<float> cosine_incoming,
      const SampledSpectrum &lambdas) const noexcept override {
    return SampledSpectrum::from_vec3(make_float3(
        detail::thin_film_conductor_fresnel_monochromatic(
            thickness, film_ior, substrate_ior.lane(0u),
            substrate_extinction.lane(0u), cosine_incoming, lambdas.lane(0u)),
        detail::thin_film_conductor_fresnel_monochromatic(
            thickness, film_ior, substrate_ior.lane(1u),
            substrate_extinction.lane(1u), cosine_incoming, lambdas.lane(1u)),
        detail::thin_film_conductor_fresnel_monochromatic(
            thickness, film_ior, substrate_ior.lane(2u),
            substrate_extinction.lane(2u), cosine_incoming,
            lambdas.lane(2u))));
  }

  [[nodiscard]] std::uint32_t extra_direct_light_queue_bytes()
      const noexcept override {
    return 4u;
  }
  [[nodiscard]] std::uint32_t extra_caustics_queue_bytes()
      const noexcept override {
    return 0u;
  }

  void pack_direct_light_ext(
      Expr<ByteBuffer> buf, Expr<std::uint32_t> runtime_capacity,
      Expr<std::uint32_t> slot, std::uint32_t spectral_stripe_base,
      const SampledSpectrum &, const SampledSpectrum *,
      const SampledSpectrum *, Expr<float> u_lambda) const noexcept override {
    buf.write(direct_light_byte_offset(runtime_capacity, spectral_stripe_base,
                                       slot, sizeof(float)),
              def(Float{u_lambda}));
  }

  void unpack_direct_light_ext(
      Expr<ByteBuffer> buf, Expr<std::uint32_t> runtime_capacity,
      Expr<std::uint32_t> slot, std::uint32_t spectral_stripe_base,
      Expr<luisa::float3> base_shadow_xyz, Expr<luisa::float3> base_nee_xyz,
      Expr<float>, Expr<luisa::float3> base_light_xyz, Expr<float>,
      SampledSpectrum &out_shadow, SampledSpectrum *out_nee_path,
      SampledSpectrum *out_light_shader,
      Float &out_u_lambda) const noexcept override {
    out_shadow.assign_or_rebind(SampledSpectrum::from_vec3(base_shadow_xyz));
    if (out_nee_path != nullptr) {
      out_nee_path->assign_or_rebind(SampledSpectrum::from_vec3(base_nee_xyz));
    }
    if (out_light_shader != nullptr) {
      out_light_shader->assign_or_rebind(
          SampledSpectrum::from_vec3(base_light_xyz));
    }
    out_u_lambda = buf.read<float>(direct_light_byte_offset(
        runtime_capacity, spectral_stripe_base, slot, sizeof(float)));
  }

  void pack_caustics_ext(Expr<ByteBuffer>, Expr<std::uint32_t>,
                         std::uint32_t, const SampledSpectrum &,
                         const SampledSpectrum &) const noexcept override {}

  void unpack_caustics_ext(
      Expr<ByteBuffer>, Expr<std::uint32_t>, std::uint32_t,
      Expr<luisa::float4> base_throughput, Expr<luisa::float4> base_light_shader,
      SampledSpectrum &out_throughput,
      SampledSpectrum &out_light_shader) const noexcept override {
    out_throughput.assign_or_rebind(
        SampledSpectrum::from_vec3(base_throughput.xyz()));
    out_light_shader.assign_or_rebind(
        SampledSpectrum::from_vec3(base_light_shader.xyz()));
  }
};

class Xyz3SpectrumPlugin final : public SpectrumPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "xyz3";
  }
  [[nodiscard]] SpectrumSupport support() const noexcept override {
    return {.volume_history = false, .xyz3_collapse = true};
  }
  [[nodiscard]] std::shared_ptr<SpectrumInstance> create(
      SpectrumTableCache &table_cache,
      const contract::SpectrumConfig &config) const override {
    const auto &tables = table_cache.ensure_xyz3_tables(nullptr, config.detector);
    return std::make_shared<Xyz3SpectrumInstance>(config, &tables);
  }
};

} // namespace

namespace detail {
std::shared_ptr<const SpectrumPlugin> make_xyz3_spectrum_plugin() noexcept {
  return std::make_shared<Xyz3SpectrumPlugin>();
}
} // namespace detail

} // namespace psycles::luisa_backend
