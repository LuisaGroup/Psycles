#include <psycles/render/spectra/cache.h>
#include <psycles/render/spectra/conversion.h>
#include <psycles/render/spectra/lut.h>
#include <psycles/render/spectra/sample.h>
#include <psycles/render/spectra/spectrum.h>

#include <psycles/render/path_flags.h>
#include "../shaders/closures/thin_film_fresnel.h"

namespace psycles::render {

using namespace luisa::compute;

namespace {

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
  scene::SpectrumConfig _config;
  const spectra::DeviceLut *_lut;

public:
  OneWavelengthSpectrumInstance(
      scene::SpectrumConfig config,
      const spectra::DeviceLut *lut) noexcept
      : _config{std::move(config)}, _lut{lut} {}

  [[nodiscard]] std::string_view name() const noexcept override {
    return "one";
  }
  [[nodiscard]] scene::SpectrumConfig config() const noexcept override {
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
  [[nodiscard]] const spectra::DeviceLut *lut() const noexcept override {
    return _lut;
  }

  [[nodiscard]] SampledWavelengths sample_wavelengths(
      Expr<float> u) const noexcept override {
    const auto swl4 = spectra::sample_visible_wavelengths(u);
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
    const auto swl4 = spectra::sample_visible_wavelengths(u_lambda);
    return SampledWavelengths{
        .lambdas = SampledSpectrum::from_scalar(swl4.lambdas.x),
        .pdfs = SampledSpectrum::from_scalar(swl4.pdfs.x),
        .secondary_terminated =
            (path_flags &
             path_flag::spectral_collapsed) != 0u};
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
    path_flags |= path_flag::spectral_collapsed;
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
        spectra::rgb_to_spectrum_reflectance(
            *_lut, rgb, splat4_from_scalar(swl.lambdas.scalar()))
            .x);
  }

  [[nodiscard]] SampledSpectrum decode_illuminant(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return SampledSpectrum::from_scalar(
        spectra::rgb_to_spectrum_illuminant(
            *_lut, rgb, splat4_from_scalar(swl.lambdas.scalar()))
            .x);
  }

  [[nodiscard]] SampledSpectrum decode_scale_invariant(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return SampledSpectrum::from_scalar(
        spectra::scale_invariant_rgb_to_spectrum(
            *_lut, rgb, splat4_from_scalar(swl.lambdas.scalar()))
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
        spectra::sample_illuminant_4(
            *_lut, splat4_from_scalar(swl.lambdas.scalar()))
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
    const spectra::WavelengthPacket4 swl4{
        .lambdas = splat4_from_scalar(swl.lambdas.scalar()),
        .pdfs = splat4_from_scalar(swl.pdfs.scalar())};
    return spectra::spectrum_to_rgb(
        *_lut, splat4_from_scalar(radiance.scalar()), swl4, Bool{true});
  }

  [[nodiscard]] Float3 reflectance_to_rgb(
      const SampledSpectrum &reflectance,
      const SampledWavelengths &swl) const noexcept override {
    const spectra::WavelengthPacket4 swl4{
        .lambdas = splat4_from_scalar(swl.lambdas.scalar()),
        .pdfs = splat4_from_scalar(swl.pdfs.scalar())};
    return spectra::reflectance_to_rgb(
        *_lut, splat4_from_scalar(reflectance.scalar()), swl4, Bool{true});
  }

  [[nodiscard]] Float luminance(
      const SampledSpectrum &reflectance,
      const SampledWavelengths &swl) const noexcept override {
    const spectra::WavelengthPacket4 swl4{
        .lambdas = splat4_from_scalar(swl.lambdas.scalar()),
        .pdfs = splat4_from_scalar(swl.pdfs.scalar())};
    return spectra::spectrum_luminance(
        *_lut, splat4_from_scalar(reflectance.scalar()), swl4, Bool{true});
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
        spectra::blackbody_spd(
            *_lut, temperature_kelvin, splat4_from_scalar(swl.lambdas.scalar()))
            .x);
  }

  [[nodiscard]] SampledSpectrum wavelength_spd(
      Expr<float> center_nm,
      const SampledWavelengths &swl) const noexcept override {
    return SampledSpectrum::from_scalar(
        spectra::wavelength_spd(
            center_nm, splat4_from_scalar(swl.lambdas.scalar()))
            .x);
  }

  [[nodiscard]] Float hero_ior(
      Expr<float> ior_d, Expr<float> abbe_v,
      const SampledWavelengths &swl) const noexcept override {
    return spectra::cauchy_ior(
               ior_d, abbe_v, splat4_from_scalar(swl.lambdas.scalar()))
        .x;
  }

  [[nodiscard]] SampledSpectrum lane_iors(
      Expr<float> ior_d, Expr<float> abbe_v,
      const SampledSpectrum &lambdas) const noexcept override {
    return SampledSpectrum::from_scalar(
        spectra::cauchy_ior(
            ior_d, abbe_v, splat4_from_scalar(lambdas.scalar()))
            .x);
  }

  [[nodiscard]] ThinFilmDielectricSpectrumFresnel thin_film_dielectric_fresnel(
      const BsdfTableReader &, Expr<float> thickness,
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
      const BsdfTableReader &, Expr<float> thickness,
      Expr<float> film_ior, const SampledSpectrum &f0, const SampledSpectrum &b,
      Expr<float> cosine_incoming,
      const SampledSpectrum &lambdas) const noexcept override {
    return SampledSpectrum::from_scalar(
        detail::thin_film_f82_fresnel_monochromatic(
            thickness, film_ior, f0.scalar(), b.scalar(), cosine_incoming,
            lambdas.scalar()));
  }

  [[nodiscard]] SampledSpectrum thin_film_conductor_fresnel(
      const BsdfTableReader &, Expr<float> thickness,
      Expr<float> film_ior, const SampledSpectrum &substrate_ior,
      const SampledSpectrum &substrate_extinction, Expr<float> cosine_incoming,
      const SampledSpectrum &lambdas) const noexcept override {
    return SampledSpectrum::from_scalar(
        detail::thin_film_conductor_fresnel_monochromatic(
            thickness, film_ior, substrate_ior.scalar(),
            substrate_extinction.scalar(), cosine_incoming, lambdas.scalar()));
  }
};

// ============================================================================
// Hero Wavelength N=4 ("hero_4") & N=8 ("hero_8") shared chunked transport.
// ============================================================================
template <std::uint32_t N>
class HeroSpectrumInstance final : public SpectrumInstance {
  static_assert(N == 4u || N == 8u);

private:
  scene::SpectrumConfig _config;
  const spectra::DeviceLut *_lut;
  std::unique_ptr<const spectra::DeviceLut> _response;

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
      scene::SpectrumConfig config,
      const spectra::DeviceLut *lut,
      std::unique_ptr<const spectra::DeviceLut> response) noexcept
      : _config{std::move(config)}, _lut{lut}, _response{std::move(response)} {}

  [[nodiscard]] std::string_view name() const noexcept override {
    return N == 4u ? "hero_4" : "hero_8";
  }
  [[nodiscard]] scene::SpectrumConfig config() const noexcept override {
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
  [[nodiscard]] const spectra::DeviceLut *lut() const noexcept override {
    return _lut;
  }

  [[nodiscard]] SampledWavelengths sample_wavelengths(
      Expr<float> u) const noexcept override {
    if constexpr (N == 4u) {
      const auto swl4 = spectra::sample_visible_wavelengths(u);
      return SampledWavelengths{
          .lambdas = SampledSpectrum::from_vec4(swl4.lambdas),
          .pdfs = SampledSpectrum::from_vec4(swl4.pdfs),
          .secondary_terminated = false};
    } else {
      // Interleave two stratified 4-lane calls: u + {0, 2, 4, 6}/8 and
      // u + {1, 3, 5, 7}/8 so lane 0 stays hero u and all 8 form an exact
      // stratified circle without altering CIE/PDF normalization.
      const auto swl0 = spectra::sample_visible_wavelengths(u);
      const auto swl1 =
          spectra::sample_visible_wavelengths(wrap_u_shift(u, 0.125f));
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
        (path_flags & path_flag::spectral_collapsed) !=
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
      path_flags |= path_flag::spectral_collapsed;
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
      return spectra::rgb_to_spectrum_reflectance(*_lut, rgb, lam4);
    });
  }

  [[nodiscard]] SampledSpectrum decode_illuminant(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return eval_chunked_1arg(swl, [&](const Float4 &lam4) noexcept {
      return spectra::rgb_to_spectrum_illuminant(*_lut, rgb, lam4);
    });
  }

  [[nodiscard]] SampledSpectrum decode_scale_invariant(
      Expr<luisa::float3> rgb, const SampledWavelengths &swl) const noexcept override {
    return eval_chunked_1arg(swl, [&](const Float4 &lam4) noexcept {
      return spectra::scale_invariant_rgb_to_spectrum(*_lut, rgb,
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
      return spectra::sample_illuminant_4(*_lut, lam4);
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
    const auto &sensor = _response ? *_response : *_lut;
    if constexpr (N == 4u) {
      const spectra::WavelengthPacket4 swl4{
          .lambdas = swl.lambdas.vec4(), .pdfs = swl.pdfs.vec4()};
      return spectra::spectrum_to_rgb(
          sensor, radiance.vec4(), swl4, swl.secondary_terminated);
    } else {
      const auto &rv = radiance.vec8();
      const auto &lv = swl.lambdas.vec8();
      const auto &pv = swl.pdfs.vec8();
      const spectra::WavelengthPacket4 swl0{.lambdas = lv[0u],
                                                     .pdfs = pv[0u]};
      Float3 out = spectra::spectrum_to_rgb(
          sensor, rv[0u], swl0, swl.secondary_terminated);
      $if(!swl.secondary_terminated) {
        const spectra::WavelengthPacket4 swl1{.lambdas = lv[1u],
                                                       .pdfs = pv[1u]};
        const Float3 c1 =
            spectra::spectrum_to_rgb(sensor, rv[1u], swl1, Bool{false});
        out = 0.5f * (out + c1);
      };
      return out;
    }
  }

  [[nodiscard]] Float3 reflectance_to_rgb(
      const SampledSpectrum &reflectance,
      const SampledWavelengths &swl) const noexcept override {
    if constexpr (N == 4u) {
      const spectra::WavelengthPacket4 swl4{
          .lambdas = swl.lambdas.vec4(), .pdfs = swl.pdfs.vec4()};
      return spectra::reflectance_to_rgb(
          *_lut, reflectance.vec4(), swl4, swl.secondary_terminated);
    } else {
      const auto &rv = reflectance.vec8();
      const auto &lv = swl.lambdas.vec8();
      const auto &pv = swl.pdfs.vec8();
      const spectra::WavelengthPacket4 swl0{.lambdas = lv[0u],
                                                     .pdfs = pv[0u]};
      Float3 out = spectra::reflectance_to_rgb(
          *_lut, rv[0u], swl0, swl.secondary_terminated);
      $if(!swl.secondary_terminated) {
        const spectra::WavelengthPacket4 swl1{.lambdas = lv[1u],
                                                       .pdfs = pv[1u]};
        const Float3 c1 = spectra::reflectance_to_rgb(
            *_lut, rv[1u], swl1, Bool{false});
        out = 0.5f * (out + c1);
      };
      return out;
    }
  }

  [[nodiscard]] Float luminance(
      const SampledSpectrum &reflectance,
      const SampledWavelengths &swl) const noexcept override {
    if constexpr (N == 4u) {
      const spectra::WavelengthPacket4 swl4{
          .lambdas = swl.lambdas.vec4(), .pdfs = swl.pdfs.vec4()};
      return spectra::spectrum_luminance(
          *_lut, reflectance.vec4(), swl4, swl.secondary_terminated);
    } else {
      const auto &rv = reflectance.vec8();
      const auto &lv = swl.lambdas.vec8();
      const auto &pv = swl.pdfs.vec8();
      const spectra::WavelengthPacket4 swl0{.lambdas = lv[0u],
                                                     .pdfs = pv[0u]};
      Float out = spectra::spectrum_luminance(
          *_lut, rv[0u], swl0, swl.secondary_terminated);
      $if(!swl.secondary_terminated) {
        const spectra::WavelengthPacket4 swl1{.lambdas = lv[1u],
                                                       .pdfs = pv[1u]};
        const Float y1 = spectra::spectrum_luminance(
            *_lut, rv[1u], swl1, Bool{false});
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
      return spectra::blackbody_spd(*_lut, temperature_kelvin, lam4);
    });
  }

  [[nodiscard]] SampledSpectrum wavelength_spd(
      Expr<float> center_nm,
      const SampledWavelengths &swl) const noexcept override {
    return eval_chunked_1arg(swl, [&](const Float4 &lam4) noexcept {
      return spectra::wavelength_spd(center_nm, lam4);
    });
  }

  [[nodiscard]] Float hero_ior(
      Expr<float> ior_d, Expr<float> abbe_v,
      const SampledWavelengths &swl) const noexcept override {
    return spectra::cauchy_ior(
               ior_d, abbe_v, splat4_from_scalar(swl.lambdas.hero()))
        .x;
  }

  [[nodiscard]] SampledSpectrum lane_iors(
      Expr<float> ior_d, Expr<float> abbe_v,
      const SampledSpectrum &lambdas) const noexcept override {
    if constexpr (N == 4u) {
      return SampledSpectrum::from_vec4(
          spectra::cauchy_ior(ior_d, abbe_v, lambdas.vec4()));
    } else {
      const auto &lv = lambdas.vec8();
      return SampledSpectrum::from_vec8(
          spectra::cauchy_ior(ior_d, abbe_v, lv[0u]),
          spectra::cauchy_ior(ior_d, abbe_v, lv[1u]));
    }
  }

  [[nodiscard]] ThinFilmDielectricSpectrumFresnel thin_film_dielectric_fresnel(
      const BsdfTableReader &, Expr<float> thickness,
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
      const BsdfTableReader &, Expr<float> thickness,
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
      const BsdfTableReader &, Expr<float> thickness,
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
};

template <std::uint32_t N>
class HeroSpectrumPlugin final : public SpectrumPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return N == 4u ? "hero_4" : "hero_8";
  }
  [[nodiscard]] SpectrumSupport support() const noexcept override {
    return {.volume_history = false};
  }
  [[nodiscard]] std::shared_ptr<SpectrumInstance> create(
      SpectrumCache &cache,
      const scene::SpectrumConfig &config) const override {
    const auto &lut = cache.ensure_base_lut();
    return std::make_shared<HeroSpectrumInstance<N>>(
        config, &lut, config.detector ? cache.make_hero_response(*config.detector)
                                         : nullptr);
  }
};

class OneWavelengthSpectrumPlugin final : public SpectrumPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "one";
  }
  [[nodiscard]] SpectrumSupport support() const noexcept override {
    return {.volume_history = false};
  }
  [[nodiscard]] std::shared_ptr<SpectrumInstance> create(
      SpectrumCache &cache,
      const scene::SpectrumConfig &config) const override {
    const auto &lut = cache.ensure_base_lut();
    return std::make_shared<OneWavelengthSpectrumInstance>(config, &lut);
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

} // namespace psycles::render
