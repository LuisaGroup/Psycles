#include <psycles/render/spectra/spectrum.h>

#include <psycles/render/transport/path_state.h>
#include "../surfaces/thin_film_fresnel.h"

namespace psycles::luisa_backend {

using namespace luisa::compute;

namespace {

[[nodiscard]] UInt direct_light_byte_offset(Expr<std::uint32_t> cap,
                                            std::uint32_t stripe,
                                            Expr<std::uint32_t> slot,
                                            std::uint32_t elem_size) noexcept {
  return cap * stripe + slot * elem_size;
}

[[nodiscard]] Float4 splat4_from_scalar(Expr<float> v) noexcept {
  return make_float4(v);
}

[[nodiscard]] Float wrap_u_shift(Expr<float> u, float offset) noexcept {
  const auto base = clamp(u, 0.0f, 0.99999994f) + offset;
  return select(base, base - 1.0f, base >= 1.0f);
}

// ============================================================================
// Single-wavelength (N = 1, "one") hero spectral transport.
// ============================================================================
class OneWavelengthSpectrumInstance final : public SpectrumInstance {
private:
  contract::SpectrumConfig _config;
  const cycles_spectrum::SpectralTablesGpu *_tables;

public:
  OneWavelengthSpectrumInstance(
      contract::SpectrumConfig config,
      const cycles_spectrum::SpectralTablesGpu *tables) noexcept
      : _config{std::move(config)}, _tables{tables} {}

  [[nodiscard]] std::string_view name() const noexcept override {
    return "one";
  }
  [[nodiscard]] contract::SpectrumConfig config() const noexcept override {
    return _config;
  }
  [[nodiscard]] std::uint32_t dimension() const noexcept override { return 1u; }
  [[nodiscard]] bool is_fixed() const noexcept override { return false; }
  [[nodiscard]] bool supports_dispersion() const noexcept override {
    return true;
  }
  [[nodiscard]] bool has_wavelength_state() const noexcept override {
    return true;
  }
  [[nodiscard]] bool needs_wavefront_pdf_ratio(bool) const noexcept override {
    return false;
  }
  [[nodiscard]] bool needs_rough_dispersion_lane_pdf(
      bool) const noexcept override {
    return false;
  }
  [[nodiscard]] const cycles_spectrum::SpectralTablesGpu *
  tables() const noexcept override {
    return _tables;
  }

  [[nodiscard]] SampledWavelengths sample_wavelengths(
      Expr<float> u) const noexcept override {
    const auto swl4 = cycles_spectrum::sample_visible_wavelengths(u);
    return SampledWavelengths{
        .lambdas = SampledSpectrum::from_scalar(swl4.lambdas.x),
        .pdfs = SampledSpectrum::from_scalar(swl4.pdfs.x),
        .secondary_terminated = false};
  }

  void init_wavefront_state(bool, bool, Expr<float> u_lambda,
                            SampledSpectrum &throughput,
                            WavefrontSpectrumState &state,
                            UInt &) const noexcept override {
    if (state.u_lambda.has_value()) {
      *state.u_lambda = u_lambda;
    } else {
      state.u_lambda.emplace(Float{u_lambda});
    }
    state.pdf_ratio.reset();
    throughput.assign_or_rebind(one());
  }

  [[nodiscard]] SampledWavelengths reconstruct_wavelengths(
      const WavefrontSpectrumState &state,
      Expr<std::uint32_t> path_flags) const noexcept override {
    LUISA_ASSERT(state.u_lambda.has_value(),
                 "one reconstruct_wavelengths requires u_lambda.");
    return reconstruct_wavelengths_from_u(*state.u_lambda, path_flags);
  }

  [[nodiscard]] SampledWavelengths reconstruct_wavelengths_from_u(
      Expr<float> u_lambda, Expr<std::uint32_t> path_flags) const noexcept override {
    const auto swl4 = cycles_spectrum::sample_visible_wavelengths(u_lambda);
    return SampledWavelengths{
        .lambdas = SampledSpectrum::from_scalar(swl4.lambdas.x),
        .pdfs = SampledSpectrum::from_scalar(swl4.pdfs.x),
        .secondary_terminated =
            (path_flags &
             cycles_path_state::flag_spectral_secondary_terminated) != 0u};
  }

  [[nodiscard]] SampledSpectrum to_eval_order(
      const SampledSpectrum &s, const SampledWavelengths &) const noexcept override {
    return s;
  }

  [[nodiscard]] SampledSpectrum from_eval_order(
      const SampledSpectrum &s, const SampledWavelengths &) const noexcept override {
    return s;
  }

  void collapse_to_hero(SampledSpectrum &throughput, WavefrontSpectrumState &,
                        const SampledWavelengths &, UInt &path_flags,
                        Expr<float> hero_bsdf_weight) const noexcept override {
    throughput *= hero_bsdf_weight;
    path_flags |= cycles_path_state::flag_spectral_secondary_terminated;
  }

  [[nodiscard]] Float update_rough_dispersion_mis(
      SampledSpectrum &throughput, WavefrontSpectrumState &,
      const SampledWavelengths &, const SampledSpectrum &f_eval,
      Expr<float> scalar_pdf, const std::optional<SampledSpectrum> &,
      UInt &) const noexcept override {
    throughput *= f_eval / max(scalar_pdf, 1.0e-30f);
    return scalar_pdf;
  }

  [[nodiscard]] Float mis_pdf(
      const WavefrontSpectrumState &, const SampledWavelengths &,
      Expr<float> scalar_pdf,
      const std::optional<SampledSpectrum> &) const noexcept override {
    return scalar_pdf;
  }

  [[nodiscard]] Float hero_caustic_factor(
      const WavefrontSpectrumState &,
      const SampledWavelengths &) const noexcept override {
    return 1.0f;
  }

  [[nodiscard]] SampledSpectrum decode_reflectance(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return SampledSpectrum::from_scalar(
        cycles_spectrum::rgb_to_spectrum_reflectance(
            *_tables, rgb, splat4_from_scalar(swl.lambdas.scalar()))
            .x);
  }

  [[nodiscard]] SampledSpectrum decode_illuminant(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return SampledSpectrum::from_scalar(
        cycles_spectrum::rgb_to_spectrum_illuminant(
            *_tables, rgb, splat4_from_scalar(swl.lambdas.scalar()))
            .x);
  }

  [[nodiscard]] SampledSpectrum decode_scale_invariant(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return SampledSpectrum::from_scalar(
        cycles_spectrum::scale_invariant_rgb_to_spectrum(
            *_tables, rgb, splat4_from_scalar(swl.lambdas.scalar()))
            .x);
  }

  [[nodiscard]] SampledSpectrum decode_reflectance_eval(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return decode_reflectance(rgb, swl);
  }

  [[nodiscard]] SampledSpectrum decode_illuminant_eval(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return decode_illuminant(rgb, swl);
  }

  [[nodiscard]] SampledSpectrum decode_scale_invariant_eval(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return decode_scale_invariant(rgb, swl);
  }

  [[nodiscard]] SampledSpectrum illuminant_spd_eval(
      const SampledWavelengths &swl) const noexcept override {
    return SampledSpectrum::from_scalar(
        cycles_spectrum::sample_illuminant_4(
            *_tables, splat4_from_scalar(swl.lambdas.scalar()))
            .x);
  }

  [[nodiscard]] SampledSpectrum blackbody_eval(
      Expr<float> temperature_kelvin,
      const SampledWavelengths &swl) const noexcept override {
    return blackbody(temperature_kelvin, swl);
  }

  [[nodiscard]] SampledSpectrum wavelength_spd_eval(
      Expr<float> center_nm,
      const SampledWavelengths &swl) const noexcept override {
    return wavelength_spd(center_nm, swl);
  }

  [[nodiscard]] Float3 evaluate_caustic_rgb(
      const SampledSpectrum &path_throughput, Expr<float>,
      const SampledSpectrum &chain_product_eval, Expr<bool>,
      const SampledWavelengths &swl) const noexcept override {
    return to_rgb(path_throughput * chain_product_eval, swl);
  }

  [[nodiscard]] Float3 caustic_bsdf_to_rgb(
      const SampledSpectrum &bsdf_eval, Expr<bool>,
      const SampledWavelengths &swl) const noexcept override {
    return to_rgb(bsdf_eval, swl);
  }

  [[nodiscard]] Float3 to_rgb(
      const SampledSpectrum &radiance,
      const SampledWavelengths &swl) const noexcept override {
    const cycles_spectrum::SampledWavelengths swl4{
        .lambdas = splat4_from_scalar(swl.lambdas.scalar()),
        .pdfs = splat4_from_scalar(swl.pdfs.scalar())};
    return cycles_spectrum::spectrum_to_rgb(
        *_tables, splat4_from_scalar(radiance.scalar()), swl4, Bool{true});
  }

  [[nodiscard]] Float3 reflectance_to_rgb(
      const SampledSpectrum &reflectance,
      const SampledWavelengths &swl) const noexcept override {
    const cycles_spectrum::SampledWavelengths swl4{
        .lambdas = splat4_from_scalar(swl.lambdas.scalar()),
        .pdfs = splat4_from_scalar(swl.pdfs.scalar())};
    return cycles_spectrum::reflectance_to_rgb(
        *_tables, splat4_from_scalar(reflectance.scalar()), swl4, Bool{true});
  }

  [[nodiscard]] Float luminance(
      const SampledSpectrum &reflectance,
      const SampledWavelengths &swl) const noexcept override {
    const cycles_spectrum::SampledWavelengths swl4{
        .lambdas = splat4_from_scalar(swl.lambdas.scalar()),
        .pdfs = splat4_from_scalar(swl.pdfs.scalar())};
    return cycles_spectrum::spectrum_luminance(
        *_tables, splat4_from_scalar(reflectance.scalar()), swl4, Bool{true});
  }

  [[nodiscard]] Float roulette_weight(
      const SampledSpectrum &throughput,
      const SampledWavelengths &) const noexcept override {
    return throughput.scalar();
  }

  [[nodiscard]] Float channel_mis_pdf(
      const SampledSpectrum &pdf_channels, const SampledSpectrum &,
      const SampledWavelengths &) const noexcept override {
    return pdf_channels.scalar();
  }

  [[nodiscard]] SampledSpectrum blackbody(
      Expr<float> temperature_kelvin,
      const SampledWavelengths &swl) const noexcept override {
    return SampledSpectrum::from_scalar(
        cycles_spectrum::blackbody_spd(
            *_tables, temperature_kelvin, splat4_from_scalar(swl.lambdas.scalar()))
            .x);
  }

  [[nodiscard]] SampledSpectrum wavelength_spd(
      Expr<float> center_nm,
      const SampledWavelengths &swl) const noexcept override {
    return SampledSpectrum::from_scalar(
        cycles_spectrum::wavelength_spd(
            center_nm, splat4_from_scalar(swl.lambdas.scalar()))
            .x);
  }

  [[nodiscard]] Float hero_ior(
      Expr<float> ior_d, Expr<float> abbe_v,
      const SampledWavelengths &swl) const noexcept override {
    return cycles_spectrum::cauchy_ior(
               ior_d, abbe_v, splat4_from_scalar(swl.lambdas.scalar()))
        .x;
  }

  [[nodiscard]] SampledSpectrum lane_iors(
      Expr<float> ior_d, Expr<float> abbe_v,
      const SampledSpectrum &lambdas) const noexcept override {
    return SampledSpectrum::from_scalar(
        cycles_spectrum::cauchy_ior(
            ior_d, abbe_v, splat4_from_scalar(lambdas.scalar()))
            .x);
  }

  [[nodiscard]] ThinFilmDielectricSpectrumFresnel thin_film_dielectric_fresnel(
      const CyclesBsdfTableReader &, Expr<float> thickness,
      Expr<float> film_ior, const SampledSpectrum &substrate_ior,
      const SampledSpectrum &f0, Expr<float> cosine_incoming,
      const SampledSpectrum &lambdas) const noexcept override {
    const auto r = detail::thin_film_dielectric_fresnel_monochromatic(
        thickness, film_ior, substrate_ior.scalar(), f0.scalar(),
        cosine_incoming, lambdas.scalar());
    return {.reflectance = SampledSpectrum::from_scalar(r.reflectance),
            .cosine_transmitted =
                SampledSpectrum::from_scalar(r.cosine_transmitted)};
  }

  [[nodiscard]] SampledSpectrum thin_film_f82_fresnel(
      const CyclesBsdfTableReader &, Expr<float> thickness,
      Expr<float> film_ior, const SampledSpectrum &f0, const SampledSpectrum &b,
      Expr<float> cosine_incoming,
      const SampledSpectrum &lambdas) const noexcept override {
    return SampledSpectrum::from_scalar(
        detail::thin_film_f82_fresnel_monochromatic(
            thickness, film_ior, f0.scalar(), b.scalar(), cosine_incoming,
            lambdas.scalar()));
  }

  [[nodiscard]] SampledSpectrum thin_film_conductor_fresnel(
      const CyclesBsdfTableReader &, Expr<float> thickness,
      Expr<float> film_ior, const SampledSpectrum &substrate_ior,
      const SampledSpectrum &substrate_extinction, Expr<float> cosine_incoming,
      const SampledSpectrum &lambdas) const noexcept override {
    return SampledSpectrum::from_scalar(
        detail::thin_film_conductor_fresnel_monochromatic(
            thickness, film_ior, substrate_ior.scalar(),
            substrate_extinction.scalar(), cosine_incoming, lambdas.scalar()));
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
    out_shadow.assign_or_rebind(
        SampledSpectrum::from_scalar(base_shadow_xyz.x));
    if (out_nee_path != nullptr) {
      out_nee_path->assign_or_rebind(
          SampledSpectrum::from_scalar(base_nee_xyz.x));
    }
    if (out_light_shader != nullptr) {
      out_light_shader->assign_or_rebind(
          SampledSpectrum::from_scalar(base_light_xyz.x));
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
        SampledSpectrum::from_scalar(base_throughput.x));
    out_light_shader.assign_or_rebind(
        SampledSpectrum::from_scalar(base_light_shader.x));
  }
};

// ============================================================================
// Hero Wavelength N=4 ("hero_4") & N=8 ("hero_8") shared chunked transport.
// ============================================================================
template <std::uint32_t N>
class HeroSpectrumInstance final : public SpectrumInstance {
  static_assert(N == 4u || N == 8u);

private:
  contract::SpectrumConfig _config;
  const cycles_spectrum::SpectralTablesGpu *_tables;
  std::unique_ptr<const cycles_spectrum::SpectralTablesGpu> _response;

  template <typename Fn>
  [[nodiscard]] SampledSpectrum eval_chunked_1arg(
      const SampledWavelengths &swl, Fn &&fn) const noexcept {
    if constexpr (N == 4u) {
      return SampledSpectrum::from_vec4(fn(swl.lambdas.vec4()));
    } else {
      const auto &lv = swl.lambdas.vec8();
      return SampledSpectrum::from_vec8(fn(lv[0u]), fn(lv[1u]));
    }
  }

public:
  HeroSpectrumInstance(
      contract::SpectrumConfig config,
      const cycles_spectrum::SpectralTablesGpu *tables,
      std::unique_ptr<const cycles_spectrum::SpectralTablesGpu> response) noexcept
      : _config{std::move(config)}, _tables{tables}, _response{std::move(response)} {}

  [[nodiscard]] std::string_view name() const noexcept override {
    return N == 4u ? "hero_4" : "hero_8";
  }
  [[nodiscard]] contract::SpectrumConfig config() const noexcept override {
    return _config;
  }
  [[nodiscard]] std::uint32_t dimension() const noexcept override { return N; }
  [[nodiscard]] bool is_fixed() const noexcept override { return false; }
  [[nodiscard]] bool supports_dispersion() const noexcept override {
    return true;
  }
  [[nodiscard]] bool has_wavelength_state() const noexcept override {
    return true;
  }
  [[nodiscard]] bool needs_wavefront_pdf_ratio(bool) const noexcept override {
    return false;
  }
  [[nodiscard]] bool needs_rough_dispersion_lane_pdf(
      bool) const noexcept override {
    return false;
  }
  [[nodiscard]] const cycles_spectrum::SpectralTablesGpu *
  tables() const noexcept override {
    return _tables;
  }

  [[nodiscard]] SampledWavelengths sample_wavelengths(
      Expr<float> u) const noexcept override {
    if constexpr (N == 4u) {
      const auto swl4 = cycles_spectrum::sample_visible_wavelengths(u);
      return SampledWavelengths{
          .lambdas = SampledSpectrum::from_vec4(swl4.lambdas),
          .pdfs = SampledSpectrum::from_vec4(swl4.pdfs),
          .secondary_terminated = false};
    } else {
      // Interleave two stratified 4-lane calls: u + {0, 2, 4, 6}/8 and
      // u + {1, 3, 5, 7}/8 so lane 0 stays hero u and all 8 form an exact
      // stratified circle without altering CIE/PDF normalization.
      const auto swl0 = cycles_spectrum::sample_visible_wavelengths(u);
      const auto swl1 =
          cycles_spectrum::sample_visible_wavelengths(wrap_u_shift(u, 0.125f));
      return SampledWavelengths{
          .lambdas = SampledSpectrum::from_vec8(swl0.lambdas, swl1.lambdas),
          .pdfs = SampledSpectrum::from_vec8(swl0.pdfs, swl1.pdfs),
          .secondary_terminated = false};
    }
  }

  void init_wavefront_state(bool, bool, Expr<float> u_lambda,
                            SampledSpectrum &throughput,
                            WavefrontSpectrumState &state,
                            UInt &) const noexcept override {
    if (state.u_lambda.has_value()) {
      *state.u_lambda = u_lambda;
    } else {
      state.u_lambda.emplace(Float{u_lambda});
    }
    state.pdf_ratio.reset();
    throughput.assign_or_rebind(one());
  }

  [[nodiscard]] SampledWavelengths reconstruct_wavelengths(
      const WavefrontSpectrumState &state,
      Expr<std::uint32_t> path_flags) const noexcept override {
    LUISA_ASSERT(state.u_lambda.has_value(),
                 "Hero reconstruct_wavelengths requires u_lambda.");
    return reconstruct_wavelengths_from_u(*state.u_lambda, path_flags);
  }

  [[nodiscard]] SampledWavelengths reconstruct_wavelengths_from_u(
      Expr<float> u_lambda, Expr<std::uint32_t> path_flags) const noexcept override {
    auto swl = sample_wavelengths(u_lambda);
    swl.secondary_terminated =
        (path_flags & cycles_path_state::flag_spectral_secondary_terminated) !=
        0u;
    return swl;
  }

  [[nodiscard]] SampledSpectrum to_eval_order(
      const SampledSpectrum &s, const SampledWavelengths &) const noexcept override {
    return s;
  }

  [[nodiscard]] SampledSpectrum from_eval_order(
      const SampledSpectrum &s, const SampledWavelengths &) const noexcept override {
    return s;
  }

  void collapse_to_hero(SampledSpectrum &throughput, WavefrontSpectrumState &,
                        const SampledWavelengths &swl, UInt &path_flags,
                        Expr<float> hero_bsdf_weight) const noexcept override {
    $if(swl.secondary_terminated) { throughput *= hero_bsdf_weight; }
    $else {
      throughput *= hero_bsdf_weight;
      throughput.terminate_secondary();
      path_flags |= cycles_path_state::flag_spectral_secondary_terminated;
    };
  }

  [[nodiscard]] Float update_rough_dispersion_mis(
      SampledSpectrum &throughput, WavefrontSpectrumState &,
      const SampledWavelengths &, const SampledSpectrum &f_eval,
      Expr<float> scalar_pdf, const std::optional<SampledSpectrum> &,
      UInt &) const noexcept override {
    throughput *= f_eval / max(scalar_pdf, 1.0e-30f);
    return scalar_pdf;
  }

  [[nodiscard]] Float mis_pdf(
      const WavefrontSpectrumState &, const SampledWavelengths &,
      Expr<float> scalar_pdf,
      const std::optional<SampledSpectrum> &) const noexcept override {
    return scalar_pdf;
  }

  [[nodiscard]] Float hero_caustic_factor(
      const WavefrontSpectrumState &,
      const SampledWavelengths &) const noexcept override {
    return 1.0f;
  }

  [[nodiscard]] SampledSpectrum decode_reflectance(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return eval_chunked_1arg(swl, [&](const Float4 &lam4) noexcept {
      return cycles_spectrum::rgb_to_spectrum_reflectance(*_tables, rgb, lam4);
    });
  }

  [[nodiscard]] SampledSpectrum decode_illuminant(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return eval_chunked_1arg(swl, [&](const Float4 &lam4) noexcept {
      return cycles_spectrum::rgb_to_spectrum_illuminant(*_tables, rgb, lam4);
    });
  }

  [[nodiscard]] SampledSpectrum decode_scale_invariant(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return eval_chunked_1arg(swl, [&](const Float4 &lam4) noexcept {
      return cycles_spectrum::scale_invariant_rgb_to_spectrum(*_tables, rgb,
                                                              lam4);
    });
  }

  [[nodiscard]] SampledSpectrum decode_reflectance_eval(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return decode_reflectance(rgb, swl);
  }

  [[nodiscard]] SampledSpectrum decode_illuminant_eval(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return decode_illuminant(rgb, swl);
  }

  [[nodiscard]] SampledSpectrum decode_scale_invariant_eval(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return decode_scale_invariant(rgb, swl);
  }

  [[nodiscard]] SampledSpectrum illuminant_spd_eval(
      const SampledWavelengths &swl) const noexcept override {
    return eval_chunked_1arg(swl, [&](const Float4 &lam4) noexcept {
      return cycles_spectrum::sample_illuminant_4(*_tables, lam4);
    });
  }

  [[nodiscard]] SampledSpectrum blackbody_eval(
      Expr<float> temperature_kelvin,
      const SampledWavelengths &swl) const noexcept override {
    return blackbody(temperature_kelvin, swl);
  }

  [[nodiscard]] SampledSpectrum wavelength_spd_eval(
      Expr<float> center_nm,
      const SampledWavelengths &swl) const noexcept override {
    return wavelength_spd(center_nm, swl);
  }

  [[nodiscard]] Float3 evaluate_caustic_rgb(
      const SampledSpectrum &path_throughput, Expr<float>,
      const SampledSpectrum &chain_product_eval, Expr<bool> chain_dispersive,
      const SampledWavelengths &swl) const noexcept override {
    auto local_swl = swl;
    local_swl.secondary_terminated =
        swl.secondary_terminated | chain_dispersive;
    return to_rgb(path_throughput * chain_product_eval, local_swl);
  }

  [[nodiscard]] Float3 caustic_bsdf_to_rgb(
      const SampledSpectrum &bsdf_eval, Expr<bool>,
      const SampledWavelengths &swl) const noexcept override {
    return to_rgb(bsdf_eval, swl);
  }

  [[nodiscard]] Float3 to_rgb(
      const SampledSpectrum &radiance,
      const SampledWavelengths &swl) const noexcept override {
    // Select once while recording the kernel. The sampled wavelengths,
    // PDFs, reflectance AOV and transport luminance still use the base observer.
    const auto &sensor = _response ? *_response : *_tables;
    if constexpr (N == 4u) {
      const cycles_spectrum::SampledWavelengths swl4{
          .lambdas = swl.lambdas.vec4(), .pdfs = swl.pdfs.vec4()};
      return cycles_spectrum::spectrum_to_rgb(
          sensor, radiance.vec4(), swl4, swl.secondary_terminated);
    } else {
      const auto &rv = radiance.vec8();
      const auto &lv = swl.lambdas.vec8();
      const auto &pv = swl.pdfs.vec8();
      const cycles_spectrum::SampledWavelengths swl0{.lambdas = lv[0u],
                                                     .pdfs = pv[0u]};
      Float3 out = cycles_spectrum::spectrum_to_rgb(
          sensor, rv[0u], swl0, swl.secondary_terminated);
      $if(!swl.secondary_terminated) {
        const cycles_spectrum::SampledWavelengths swl1{.lambdas = lv[1u],
                                                       .pdfs = pv[1u]};
        const Float3 c1 =
            cycles_spectrum::spectrum_to_rgb(sensor, rv[1u], swl1, Bool{false});
        out = 0.5f * (out + c1);
      };
      return out;
    }
  }

  [[nodiscard]] Float3 reflectance_to_rgb(
      const SampledSpectrum &reflectance,
      const SampledWavelengths &swl) const noexcept override {
    if constexpr (N == 4u) {
      const cycles_spectrum::SampledWavelengths swl4{
          .lambdas = swl.lambdas.vec4(), .pdfs = swl.pdfs.vec4()};
      return cycles_spectrum::reflectance_to_rgb(
          *_tables, reflectance.vec4(), swl4, swl.secondary_terminated);
    } else {
      const auto &rv = reflectance.vec8();
      const auto &lv = swl.lambdas.vec8();
      const auto &pv = swl.pdfs.vec8();
      const cycles_spectrum::SampledWavelengths swl0{.lambdas = lv[0u],
                                                     .pdfs = pv[0u]};
      Float3 out = cycles_spectrum::reflectance_to_rgb(
          *_tables, rv[0u], swl0, swl.secondary_terminated);
      $if(!swl.secondary_terminated) {
        const cycles_spectrum::SampledWavelengths swl1{.lambdas = lv[1u],
                                                       .pdfs = pv[1u]};
        const Float3 c1 = cycles_spectrum::reflectance_to_rgb(
            *_tables, rv[1u], swl1, Bool{false});
        out = 0.5f * (out + c1);
      };
      return out;
    }
  }

  [[nodiscard]] Float luminance(
      const SampledSpectrum &reflectance,
      const SampledWavelengths &swl) const noexcept override {
    if constexpr (N == 4u) {
      const cycles_spectrum::SampledWavelengths swl4{
          .lambdas = swl.lambdas.vec4(), .pdfs = swl.pdfs.vec4()};
      return cycles_spectrum::spectrum_luminance(
          *_tables, reflectance.vec4(), swl4, swl.secondary_terminated);
    } else {
      const auto &rv = reflectance.vec8();
      const auto &lv = swl.lambdas.vec8();
      const auto &pv = swl.pdfs.vec8();
      const cycles_spectrum::SampledWavelengths swl0{.lambdas = lv[0u],
                                                     .pdfs = pv[0u]};
      Float out = cycles_spectrum::spectrum_luminance(
          *_tables, rv[0u], swl0, swl.secondary_terminated);
      $if(!swl.secondary_terminated) {
        const cycles_spectrum::SampledWavelengths swl1{.lambdas = lv[1u],
                                                       .pdfs = pv[1u]};
        const Float y1 = cycles_spectrum::spectrum_luminance(
            *_tables, rv[1u], swl1, Bool{false});
        out = 0.5f * (out + y1);
      };
      return out;
    }
  }

  [[nodiscard]] Float roulette_weight(
      const SampledSpectrum &throughput,
      const SampledWavelengths &swl) const noexcept override {
    return max_component(throughput, swl.secondary_terminated);
  }

  [[nodiscard]] Float channel_mis_pdf(
      const SampledSpectrum &pdf_channels, const SampledSpectrum &weights,
      const SampledWavelengths &swl) const noexcept override {
    Float weighted_sum = 0.0f;
    Float total_w = 0.0f;
    for (std::uint32_t i = 0u; i < N; ++i) {
      const auto w = max(weights.lane(i), 0.0f);
      weighted_sum += pdf_channels.lane(i) * w;
      total_w += w;
    }
    const Float avg_p = weighted_sum / max(total_w, 1.0e-30f);
    return select(avg_p, pdf_channels.lane(0u), swl.secondary_terminated);
  }

  [[nodiscard]] SampledSpectrum blackbody(
      Expr<float> temperature_kelvin,
      const SampledWavelengths &swl) const noexcept override {
    return eval_chunked_1arg(swl, [&](const Float4 &lam4) noexcept {
      return cycles_spectrum::blackbody_spd(*_tables, temperature_kelvin, lam4);
    });
  }

  [[nodiscard]] SampledSpectrum wavelength_spd(
      Expr<float> center_nm,
      const SampledWavelengths &swl) const noexcept override {
    return eval_chunked_1arg(swl, [&](const Float4 &lam4) noexcept {
      return cycles_spectrum::wavelength_spd(center_nm, lam4);
    });
  }

  [[nodiscard]] Float hero_ior(
      Expr<float> ior_d, Expr<float> abbe_v,
      const SampledWavelengths &swl) const noexcept override {
    return cycles_spectrum::cauchy_ior(
               ior_d, abbe_v, splat4_from_scalar(swl.lambdas.hero()))
        .x;
  }

  [[nodiscard]] SampledSpectrum lane_iors(
      Expr<float> ior_d, Expr<float> abbe_v,
      const SampledSpectrum &lambdas) const noexcept override {
    if constexpr (N == 4u) {
      return SampledSpectrum::from_vec4(
          cycles_spectrum::cauchy_ior(ior_d, abbe_v, lambdas.vec4()));
    } else {
      const auto &lv = lambdas.vec8();
      return SampledSpectrum::from_vec8(
          cycles_spectrum::cauchy_ior(ior_d, abbe_v, lv[0u]),
          cycles_spectrum::cauchy_ior(ior_d, abbe_v, lv[1u]));
    }
  }

  [[nodiscard]] ThinFilmDielectricSpectrumFresnel thin_film_dielectric_fresnel(
      const CyclesBsdfTableReader &, Expr<float> thickness,
      Expr<float> film_ior, const SampledSpectrum &substrate_ior,
      const SampledSpectrum &f0, Expr<float> cosine_incoming,
      const SampledSpectrum &lambdas) const noexcept override {
    if constexpr (N == 4u) {
      const auto tf = detail::thin_film_dielectric_fresnel_spectral(
          thickness, film_ior, substrate_ior.vec4(), f0.vec4(),
          cosine_incoming, lambdas.vec4());
      return {.reflectance = SampledSpectrum::from_vec4(tf.reflectance),
              .cosine_transmitted =
                  SampledSpectrum::from_vec4(tf.cosine_transmitted)};
    } else {
      const auto &iv = substrate_ior.vec8();
      const auto &fv = f0.vec8();
      const auto &lv = lambdas.vec8();
      const auto tf0 = detail::thin_film_dielectric_fresnel_spectral(
          thickness, film_ior, iv[0u], fv[0u], cosine_incoming, lv[0u]);
      const auto tf1 = detail::thin_film_dielectric_fresnel_spectral(
          thickness, film_ior, iv[1u], fv[1u], cosine_incoming, lv[1u]);
      return {.reflectance =
                  SampledSpectrum::from_vec8(tf0.reflectance, tf1.reflectance),
              .cosine_transmitted = SampledSpectrum::from_vec8(
                  tf0.cosine_transmitted, tf1.cosine_transmitted)};
    }
  }

  [[nodiscard]] SampledSpectrum thin_film_f82_fresnel(
      const CyclesBsdfTableReader &, Expr<float> thickness,
      Expr<float> film_ior, const SampledSpectrum &f0, const SampledSpectrum &b,
      Expr<float> cosine_incoming,
      const SampledSpectrum &lambdas) const noexcept override {
    if constexpr (N == 4u) {
      return SampledSpectrum::from_vec4(detail::thin_film_f82_fresnel_spectral(
          thickness, film_ior, f0.vec4(), b.vec4(), cosine_incoming,
          lambdas.vec4()));
    } else {
      const auto &fv = f0.vec8();
      const auto &bv = b.vec8();
      const auto &lv = lambdas.vec8();
      return SampledSpectrum::from_vec8(
          detail::thin_film_f82_fresnel_spectral(
              thickness, film_ior, fv[0u], bv[0u], cosine_incoming, lv[0u]),
          detail::thin_film_f82_fresnel_spectral(
              thickness, film_ior, fv[1u], bv[1u], cosine_incoming, lv[1u]));
    }
  }

  [[nodiscard]] SampledSpectrum thin_film_conductor_fresnel(
      const CyclesBsdfTableReader &, Expr<float> thickness,
      Expr<float> film_ior, const SampledSpectrum &substrate_ior,
      const SampledSpectrum &substrate_extinction, Expr<float> cosine_incoming,
      const SampledSpectrum &lambdas) const noexcept override {
    if constexpr (N == 4u) {
      return SampledSpectrum::from_vec4(
          detail::thin_film_conductor_fresnel_spectral(
              thickness, film_ior, substrate_ior.vec4(),
              substrate_extinction.vec4(), cosine_incoming, lambdas.vec4()));
    } else {
      const auto &iv = substrate_ior.vec8();
      const auto &ev = substrate_extinction.vec8();
      const auto &lv = lambdas.vec8();
      return SampledSpectrum::from_vec8(
          detail::thin_film_conductor_fresnel_spectral(
              thickness, film_ior, iv[0u], ev[0u], cosine_incoming, lv[0u]),
          detail::thin_film_conductor_fresnel_spectral(
              thickness, film_ior, iv[1u], ev[1u], cosine_incoming, lv[1u]));
    }
  }

  [[nodiscard]] std::uint32_t extra_direct_light_queue_bytes()
      const noexcept override {
    return N == 4u ? 16u : 64u;
  }
  [[nodiscard]] std::uint32_t extra_caustics_queue_bytes()
      const noexcept override {
    return N == 4u ? 0u : 32u;
  }

  void pack_direct_light_ext(
      Expr<ByteBuffer> buf, Expr<std::uint32_t> runtime_capacity,
      Expr<std::uint32_t> slot, std::uint32_t spectral_stripe_base,
      const SampledSpectrum &shadow_or_unshadowed,
      const SampledSpectrum *nee_path_throughput,
      const SampledSpectrum *light_shader,
      Expr<float> u_lambda) const noexcept override {
    buf.write(
        direct_light_byte_offset(runtime_capacity, spectral_stripe_base, slot,
                                 sizeof(luisa::float4)),
        def(make_float4(shadow_or_unshadowed.lane(3u), u_lambda, 0.0f, 0.0f)));
    if constexpr (N == 8u) {
      buf.write(direct_light_byte_offset(runtime_capacity,
                                         spectral_stripe_base + 16u, slot,
                                         sizeof(luisa::float4)),
                def(shadow_or_unshadowed.vec8()[1u]));
      if (nee_path_throughput != nullptr) {
        buf.write(direct_light_byte_offset(runtime_capacity,
                                           spectral_stripe_base + 32u, slot,
                                           sizeof(luisa::float4)),
                  def(nee_path_throughput->vec8()[1u]));
      }
      if (light_shader != nullptr) {
        buf.write(direct_light_byte_offset(runtime_capacity,
                                           spectral_stripe_base + 48u, slot,
                                           sizeof(luisa::float4)),
                  def(light_shader->vec8()[1u]));
      }
    }
  }

  void unpack_direct_light_ext(
      Expr<ByteBuffer> buf, Expr<std::uint32_t> runtime_capacity,
      Expr<std::uint32_t> slot, std::uint32_t spectral_stripe_base,
      Expr<luisa::float3> base_shadow_xyz, Expr<luisa::float3> base_nee_xyz,
      Expr<float> base_nee_w, Expr<luisa::float3> base_light_xyz,
      Expr<float> base_light_w, SampledSpectrum &out_shadow,
      SampledSpectrum *out_nee_path, SampledSpectrum *out_light_shader,
      Float &out_u_lambda) const noexcept override {
    const Float4 s0 = buf.read<luisa::float4>(direct_light_byte_offset(
        runtime_capacity, spectral_stripe_base, slot, sizeof(luisa::float4)));
    out_u_lambda = s0.y;
    const Float4 shadow_lo = make_float4(base_shadow_xyz, s0.x);
    const Float4 nee_lo = make_float4(base_nee_xyz, base_nee_w);
    const Float4 light_lo = make_float4(base_light_xyz, base_light_w);
    if constexpr (N == 4u) {
      out_shadow.assign_or_rebind(SampledSpectrum::from_vec4(shadow_lo));
      if (out_nee_path != nullptr) {
        out_nee_path->assign_or_rebind(SampledSpectrum::from_vec4(nee_lo));
      }
      if (out_light_shader != nullptr) {
        out_light_shader->assign_or_rebind(
            SampledSpectrum::from_vec4(light_lo));
      }
    } else {
      const Float4 shadow_hi = buf.read<luisa::float4>(direct_light_byte_offset(
          runtime_capacity, spectral_stripe_base + 16u, slot,
          sizeof(luisa::float4)));
      out_shadow.assign_or_rebind(
          SampledSpectrum::from_vec8(shadow_lo, shadow_hi));
      if (out_nee_path != nullptr) {
        const Float4 nee_hi = buf.read<luisa::float4>(direct_light_byte_offset(
            runtime_capacity, spectral_stripe_base + 32u, slot,
            sizeof(luisa::float4)));
        out_nee_path->assign_or_rebind(
            SampledSpectrum::from_vec8(nee_lo, nee_hi));
      }
      if (out_light_shader != nullptr) {
        const Float4 light_hi = buf.read<luisa::float4>(
            direct_light_byte_offset(runtime_capacity,
                                     spectral_stripe_base + 48u, slot,
                                     sizeof(luisa::float4)));
        out_light_shader->assign_or_rebind(
            SampledSpectrum::from_vec8(light_lo, light_hi));
      }
    }
  }

  void pack_caustics_ext(Expr<ByteBuffer> buf,
                         Expr<std::uint32_t> task_byte_base,
                         std::uint32_t base_struct_bytes,
                         const SampledSpectrum &path_throughput,
                         const SampledSpectrum &light_shader) const noexcept override {
    if constexpr (N == 8u) {
      buf.write(task_byte_base + base_struct_bytes + 0u,
                def(path_throughput.vec8()[1u]));
      buf.write(task_byte_base + base_struct_bytes + 16u,
                def(light_shader.vec8()[1u]));
    } else {
      static_cast<void>(buf);
      static_cast<void>(task_byte_base);
      static_cast<void>(base_struct_bytes);
      static_cast<void>(path_throughput);
      static_cast<void>(light_shader);
    }
  }

  void unpack_caustics_ext(
      Expr<ByteBuffer> buf, Expr<std::uint32_t> task_byte_base,
      std::uint32_t base_struct_bytes, Expr<luisa::float4> base_throughput,
      Expr<luisa::float4> base_light_shader, SampledSpectrum &out_throughput,
      SampledSpectrum &out_light_shader) const noexcept override {
    if constexpr (N == 4u) {
      static_cast<void>(buf);
      static_cast<void>(task_byte_base);
      static_cast<void>(base_struct_bytes);
      out_throughput.assign_or_rebind(
          SampledSpectrum::from_vec4(base_throughput));
      out_light_shader.assign_or_rebind(
          SampledSpectrum::from_vec4(base_light_shader));
    } else {
      const Float4 tp_hi =
          buf.read<luisa::float4>(task_byte_base + base_struct_bytes + 0u);
      const Float4 ls_hi =
          buf.read<luisa::float4>(task_byte_base + base_struct_bytes + 16u);
      out_throughput.assign_or_rebind(
          SampledSpectrum::from_vec8(base_throughput, tp_hi));
      out_light_shader.assign_or_rebind(
          SampledSpectrum::from_vec8(base_light_shader, ls_hi));
    }
  }
};

template <std::uint32_t N>
class HeroSpectrumPlugin final : public SpectrumPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return N == 4u ? "hero_4" : "hero_8";
  }
  [[nodiscard]] contract::SpectrumKind kind() const noexcept override {
    return N == 4u ? contract::SpectrumKind::hero_4
                   : contract::SpectrumKind::hero_8;
  }
  [[nodiscard]] std::shared_ptr<SpectrumInstance> create(
      SpectrumTableCache &table_cache,
      const contract::SpectrumConfig &config) const override {
    const auto &tables = table_cache.ensure_base_tables();
    return std::make_shared<HeroSpectrumInstance<N>>(
        config, &tables, config.detector ? table_cache.make_hero_response(*config.detector)
                                         : nullptr);
  }
};

class OneWavelengthSpectrumPlugin final : public SpectrumPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "one";
  }
  [[nodiscard]] contract::SpectrumKind kind() const noexcept override {
    return contract::SpectrumKind::one_wavelength;
  }
  [[nodiscard]] std::shared_ptr<SpectrumInstance> create(
      SpectrumTableCache &table_cache,
      const contract::SpectrumConfig &config) const override {
    const auto &tables = table_cache.ensure_base_tables();
    return std::make_shared<OneWavelengthSpectrumInstance>(config, &tables);
  }
};

} // namespace

namespace detail {

std::shared_ptr<const SpectrumPlugin> make_hero_4_spectrum_plugin() noexcept {
  return std::make_shared<HeroSpectrumPlugin<4u>>();
}

std::shared_ptr<const SpectrumPlugin> make_hero_8_spectrum_plugin() noexcept {
  return std::make_shared<HeroSpectrumPlugin<8u>>();
}

std::shared_ptr<const SpectrumPlugin>
make_one_wavelength_spectrum_plugin() noexcept {
  return std::make_shared<OneWavelengthSpectrumPlugin>();
}

} // namespace detail

} // namespace psycles::luisa_backend
