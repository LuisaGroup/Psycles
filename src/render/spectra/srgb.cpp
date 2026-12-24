#include <psycles/render/spectra/spectrum.h>

#include "../surfaces/thin_film_fresnel.h"

namespace psycles::luisa_backend {

using namespace luisa::compute;

namespace {

class SrgbSpectrumInstance final : public SpectrumInstance {
private:
  contract::SpectrumConfig _config;

public:
  explicit SrgbSpectrumInstance(contract::SpectrumConfig config) noexcept
      : _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override {
    return "srgb";
  }
  [[nodiscard]] contract::SpectrumConfig config() const noexcept override {
    return _config;
  }
  [[nodiscard]] std::uint32_t dimension() const noexcept override { return 3u; }
  [[nodiscard]] bool is_fixed() const noexcept override { return true; }
  [[nodiscard]] bool supports_dispersion() const noexcept override {
    return false;
  }
  [[nodiscard]] bool has_wavelength_state() const noexcept override {
    return false;
  }
  [[nodiscard]] bool needs_wavefront_pdf_ratio(bool) const noexcept override {
    return false;
  }
  [[nodiscard]] bool needs_rough_dispersion_lane_pdf(
      bool) const noexcept override {
    return false;
  }

  [[nodiscard]] SampledWavelengths sample_wavelengths(
      Expr<float>) const noexcept override {
    return SampledWavelengths{
        .lambdas = SampledSpectrum::constant(3u, 550.0f),
        .pdfs = SampledSpectrum::one(3u),
        .secondary_terminated = false};
  }

  void init_wavefront_state(bool, bool, Expr<float>, SampledSpectrum &throughput,
                            WavefrontSpectrumState &state,
                            UInt &) const noexcept override {
    throughput.assign_or_rebind(SampledSpectrum::from_vec3(make_float3(1.0f)));
    state.u_lambda.reset();
    state.pdf_ratio.reset();
  }

  [[nodiscard]] SampledWavelengths reconstruct_wavelengths(
      const WavefrontSpectrumState &, Expr<std::uint32_t>) const noexcept override {
    return sample_wavelengths(0.0f);
  }

  [[nodiscard]] SampledWavelengths reconstruct_wavelengths_from_u(
      Expr<float>, Expr<std::uint32_t>) const noexcept override {
    return sample_wavelengths(0.0f);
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
                        const SampledWavelengths &, UInt &,
                        Expr<float> hero_bsdf_weight) const noexcept override {
    throughput *= hero_bsdf_weight;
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
      Expr<luisa::float3> rgb, const SampledWavelengths &) const noexcept override {
    return SampledSpectrum::from_vec3(rgb);
  }

  [[nodiscard]] SampledSpectrum decode_illuminant(
      Expr<luisa::float3> rgb, const SampledWavelengths &) const noexcept override {
    return SampledSpectrum::from_vec3(rgb);
  }

  [[nodiscard]] SampledSpectrum decode_scale_invariant(
      Expr<luisa::float3> rgb, const SampledWavelengths &) const noexcept override {
    return SampledSpectrum::from_vec3(rgb);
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
      const SampledWavelengths &) const noexcept override {
    return one();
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
      const SampledWavelengths &) const noexcept override {
    return (path_throughput * chain_product_eval).vec3();
  }

  [[nodiscard]] Float3 caustic_bsdf_to_rgb(
      const SampledSpectrum &bsdf_eval, Expr<bool>,
      const SampledWavelengths &) const noexcept override {
    return bsdf_eval.vec3();
  }

  [[nodiscard]] Float3 to_rgb(
      const SampledSpectrum &radiance,
      const SampledWavelengths &) const noexcept override {
    return radiance.vec3();
  }

  [[nodiscard]] Float3 reflectance_to_rgb(
      const SampledSpectrum &reflectance,
      const SampledWavelengths &) const noexcept override {
    return reflectance.vec3();
  }

  [[nodiscard]] Float luminance(
      const SampledSpectrum &reflectance,
      const SampledWavelengths &) const noexcept override {
    const auto &c = reflectance.vec3();
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
  }

  [[nodiscard]] Float roulette_weight(
      const SampledSpectrum &throughput,
      const SampledWavelengths &) const noexcept override {
    return average(throughput, false);
  }

  [[nodiscard]] Float channel_mis_pdf(
      const SampledSpectrum &pdf_channels, const SampledSpectrum &weights,
      const SampledWavelengths &) const noexcept override {
    const auto sum_w =
        max(weights.vec3().x + weights.vec3().y + weights.vec3().z, 1.0e-30f);
    return dot(pdf_channels.vec3(), weights.vec3()) / sum_w;
  }

  [[nodiscard]] SampledSpectrum blackbody(
      Expr<float>, const SampledWavelengths &) const noexcept override {
    return SampledSpectrum::one(3u);
  }

  [[nodiscard]] SampledSpectrum wavelength_spd(
      Expr<float>, const SampledWavelengths &) const noexcept override {
    return SampledSpectrum::one(3u);
  }

  [[nodiscard]] Float hero_ior(Expr<float> ior_d, Expr<float>,
                               const SampledWavelengths &) const noexcept override {
    return ior_d;
  }

  [[nodiscard]] SampledSpectrum lane_iors(
      Expr<float> ior_d, Expr<float>,
      const SampledSpectrum &) const noexcept override {
    return SampledSpectrum::constant(3u, ior_d);
  }

  [[nodiscard]] ThinFilmDielectricSpectrumFresnel thin_film_dielectric_fresnel(
      const CyclesBsdfTableReader &services, Expr<float> thickness,
      Expr<float> film_ior, const SampledSpectrum &substrate_ior,
      const SampledSpectrum &f0, Expr<float> cosine_incoming,
      const SampledSpectrum &) const noexcept override {
    const auto tf = detail::thin_film_dielectric_fresnel(
        services, thickness, film_ior, substrate_ior.hero(), f0.vec3(),
        cosine_incoming);
    return {.reflectance = SampledSpectrum::from_vec3(tf.reflectance),
            .cosine_transmitted =
                SampledSpectrum::constant(3u, tf.cosine_transmitted)};
  }

  [[nodiscard]] SampledSpectrum thin_film_f82_fresnel(
      const CyclesBsdfTableReader &services, Expr<float> thickness,
      Expr<float> film_ior, const SampledSpectrum &f0, const SampledSpectrum &b,
      Expr<float> cosine_incoming,
      const SampledSpectrum &) const noexcept override {
    return SampledSpectrum::from_vec3(detail::thin_film_f82_fresnel(
        services, thickness, film_ior, f0.vec3(), b.vec3(), cosine_incoming));
  }

  [[nodiscard]] SampledSpectrum thin_film_conductor_fresnel(
      const CyclesBsdfTableReader &services, Expr<float> thickness,
      Expr<float> film_ior, const SampledSpectrum &substrate_ior,
      const SampledSpectrum &substrate_extinction, Expr<float> cosine_incoming,
      const SampledSpectrum &) const noexcept override {
    return SampledSpectrum::from_vec3(detail::thin_film_conductor_fresnel(
        services, thickness, film_ior, substrate_ior.vec3(),
        substrate_extinction.vec3(), cosine_incoming));
  }

  [[nodiscard]] std::uint32_t extra_direct_light_queue_bytes()
      const noexcept override {
    return 0u;
  }
  [[nodiscard]] std::uint32_t extra_caustics_queue_bytes()
      const noexcept override {
    return 0u;
  }

  void pack_direct_light_ext(
      Expr<ByteBuffer>, Expr<std::uint32_t>, Expr<std::uint32_t>,
      std::uint32_t, const SampledSpectrum &, const SampledSpectrum *,
      const SampledSpectrum *, Expr<float>) const noexcept override {}

  void unpack_direct_light_ext(
      Expr<ByteBuffer>, Expr<std::uint32_t>, Expr<std::uint32_t>,
      std::uint32_t, Expr<luisa::float3> base_shadow_xyz,
      Expr<luisa::float3> base_nee_xyz, Expr<float>,
      Expr<luisa::float3> base_light_xyz, Expr<float>,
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
    out_u_lambda = 0.0f;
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

class SrgbSpectrumPlugin final : public SpectrumPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "srgb";
  }
  [[nodiscard]] SpectrumSupport support() const noexcept override {
    return {.spectral = false, .volume_history = true, .rgb_cache = true};
  }
  [[nodiscard]] std::shared_ptr<SpectrumInstance> create(
      SpectrumTableCache &,
      const contract::SpectrumConfig &config) const override {
    return std::make_shared<SrgbSpectrumInstance>(config);
  }
};

} // namespace

namespace detail {
std::shared_ptr<const SpectrumPlugin> make_srgb_spectrum_plugin() noexcept {
  return std::make_shared<SrgbSpectrumPlugin>();
}
} // namespace detail

} // namespace psycles::luisa_backend
