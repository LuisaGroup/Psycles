#pragma once
#include <psycles/core/plugin_registry.h>
#include <psycles/io/linear_light.h>
#include <span>

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/spectra/spectrum.h> through the Psycles::luisa target."
#endif

#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/render/surfaces/bsdf_tables.h>
#include <psycles/render/spectra/sampled.h>
#include <psycles/render/spectra/spectral_tables.h>

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/dsl/syntax.h>
#include <luisa/luisa-compute.h>

namespace psycles::luisa_backend {

struct WavefrontSpectrumState {
  // Emplaced strictly during host AST recording when has_wavelength_state().
  std::optional<luisa::compute::Float> u_lambda{};
  // Emplaced strictly when needs_wavefront_pdf_ratio(scene_has_dispersive).
  std::optional<luisa::compute::Float3> pdf_ratio{};
};

struct ThinFilmDielectricSpectrumFresnel {
  SampledSpectrum reflectance;
  SampledSpectrum cosine_transmitted;
};

struct DirectLightSpectrumExtension {
  SampledSpectrum unshadowed_contribution;
  SampledSpectrum nee_path_throughput;
  SampledSpectrum light_shader;
  SampledSpectrum shadow_throughput;
  luisa::compute::Float u_lambda{0.0f};
};

class SpectrumInstance;

// Per-scene thread-safe spectral LUT builder and lazy GPU upload cache.
// Guarantees zero GPU buffer allocations/uploads when only `srgb` is used.
class SpectrumTableCache final {
private:
  using ConfigKey = contract::SpectrumConfig;

  luisa::compute::Device _device;
  luisa::compute::Stream *_default_stream{nullptr};
  luisa::compute::Stream *_override_stream{nullptr};
  contract::ShaderColorSpace _color_space;
  mutable std::mutex _mutex;
  mutable std::mutex _create_mutex;
  std::optional<cycles_spectrum::SpectralTablesHost> _host_tables;
  std::shared_ptr<cycles_spectrum::SpectralTablesGpu> _gpu_tables;
  // A device scene normally uses one detector. If a render session switches
  // sensor, keep the previously compiled instance and its tables immutable.
  using Detector = std::shared_ptr<const contract::SpectralDetector>;
  Detector _first_detector;
  std::vector<std::pair<Detector, std::shared_ptr<cycles_spectrum::SpectralTablesGpu>>>
      _other_detectors;
  std::vector<std::pair<ConfigKey, std::shared_ptr<const SpectrumInstance>>>
      _instances;

public:
  SpectrumTableCache(luisa::compute::Device device,
                     contract::ShaderColorSpace color_space = {}) noexcept;
  SpectrumTableCache(luisa::compute::Device &device,
                     luisa::compute::Stream &stream,
                     contract::ShaderColorSpace color_space = {}) noexcept;

  void ensure_illuminants(std::span<const io::LinearLightSpace> spaces,
                          luisa::compute::Stream &stream);
  [[nodiscard]] luisa::compute::Device &device() noexcept { return _device; }
  [[nodiscard]] luisa::compute::Stream *default_stream() noexcept {
    return _default_stream;
  }
  [[nodiscard]] const contract::ShaderColorSpace &color_space() const noexcept {
    return _color_space;
  }

  [[nodiscard]] const cycles_spectrum::SpectralTablesGpu &ensure_base_tables(
      luisa::compute::Stream *upload_stream = nullptr);
  // The cached spectrum instance owns this film-only lookup. Do not change
  // the shared transport or source tables when switching camera response.
  [[nodiscard]] std::unique_ptr<const cycles_spectrum::SpectralTablesGpu>
  make_hero_response(const contract::SpectralDetector &detector);
  [[nodiscard]] const cycles_spectrum::SpectralTablesGpu &ensure_xyz3_tables(
      luisa::compute::Stream *upload_stream = nullptr,
      const std::shared_ptr<const contract::SpectralDetector> &detector = {});
  [[nodiscard]] const cycles_spectrum::SpectralTablesGpu *
  try_gpu_tables() const noexcept;
  [[nodiscard]] bool has_gpu_tables() const noexcept;
  [[nodiscard]] bool has_xyz3_gpu_tables() const noexcept;

  [[nodiscard]] std::shared_ptr<const SpectrumInstance> get_or_create(
      const contract::SpectrumConfig &config,
      luisa::compute::Stream *upload_stream = nullptr);
};

// Host-polymorphic spectral transport contract recorded during DSL AST build.
class SpectrumInstance {
public:
  virtual ~SpectrumInstance() noexcept = default;

  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual contract::SpectrumConfig config() const noexcept = 0;
  [[nodiscard]] virtual std::uint32_t dimension() const noexcept = 0;
  [[nodiscard]] virtual bool is_fixed() const noexcept = 0;
  [[nodiscard]] bool is_spectral() const noexcept { return !is_fixed(); }
  [[nodiscard]] virtual bool supports_dispersion() const noexcept = 0;
  [[nodiscard]] virtual bool has_wavelength_state() const noexcept = 0;
  [[nodiscard]] virtual bool is_xyz3() const noexcept { return false; }
  [[nodiscard]] virtual bool allows_negative_rgb() const noexcept {
    return false;
  }

  // Strict host-side gates preserving zero alloca overhead when unused.
  [[nodiscard]] virtual bool needs_wavefront_pdf_ratio(
      bool scene_has_dispersive) const noexcept = 0;
  [[nodiscard]] virtual bool needs_rough_dispersion_lane_pdf(
      bool scene_has_dispersive) const noexcept = 0;

  [[nodiscard]] virtual const cycles_spectrum::SpectralTablesGpu *
  tables() const noexcept {
    return nullptr;
  }

  [[nodiscard]] SampledSpectrum zero() const noexcept {
    return SampledSpectrum::zero(dimension());
  }
  [[nodiscard]] SampledSpectrum one() const noexcept {
    return SampledSpectrum::one(dimension());
  }
  [[nodiscard]] SampledSpectrum constant(
      luisa::compute::Expr<float> scalar) const noexcept {
    return SampledSpectrum::constant(dimension(), scalar);
  }

  // Wavelength lifecycle & hero collapse / conditional MIS.
  [[nodiscard]] virtual SampledWavelengths sample_wavelengths(
      luisa::compute::Expr<float> u) const noexcept = 0;

  virtual void init_wavefront_state(
      bool scene_has_dispersive,
      bool force_collapse,
      luisa::compute::Expr<float> u_lambda,
      SampledSpectrum &throughput,
      WavefrontSpectrumState &state,
      luisa::compute::UInt &path_flags) const noexcept = 0;

  [[nodiscard]] virtual SampledWavelengths reconstruct_wavelengths(
      const WavefrontSpectrumState &state,
      luisa::compute::Expr<std::uint32_t> path_flags) const noexcept = 0;

  [[nodiscard]] virtual SampledWavelengths reconstruct_wavelengths_from_u(
      luisa::compute::Expr<float> u_lambda,
      luisa::compute::Expr<std::uint32_t> path_flags) const noexcept = 0;

  [[nodiscard]] virtual SampledSpectrum to_eval_order(
      const SampledSpectrum &s,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual SampledSpectrum from_eval_order(
      const SampledSpectrum &s,
      const SampledWavelengths &swl) const noexcept = 0;

  virtual void collapse_to_hero(
      SampledSpectrum &throughput,
      WavefrontSpectrumState &state,
      const SampledWavelengths &swl,
      luisa::compute::UInt &path_flags,
      luisa::compute::Expr<float> hero_bsdf_weight = 1.0f) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float update_rough_dispersion_mis(
      SampledSpectrum &throughput,
      WavefrontSpectrumState &state,
      const SampledWavelengths &swl,
      const SampledSpectrum &f_eval,
      luisa::compute::Expr<float> scalar_pdf,
      const std::optional<SampledSpectrum> &lane_pdf,
      luisa::compute::UInt &path_flags) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float mis_pdf(
      const WavefrontSpectrumState &state,
      const SampledWavelengths &swl,
      luisa::compute::Expr<float> scalar_pdf,
      const std::optional<SampledSpectrum> &lane_pdf) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float hero_caustic_factor(
      const WavefrontSpectrumState &state,
      const SampledWavelengths &swl) const noexcept = 0;

  // Color conversion, dispersion, emission, & thin-film Fresnel.
  [[nodiscard]] virtual SampledSpectrum decode_reflectance(
      luisa::compute::Expr<luisa::float3> rgb,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual SampledSpectrum decode_illuminant(
      luisa::compute::Expr<luisa::float3> rgb,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual SampledSpectrum decode_scale_invariant(
      luisa::compute::Expr<luisa::float3> rgb,
      const SampledWavelengths &swl) const noexcept = 0;

  // Eval-order counterparts matching `swl.lambdas` inside SVM / ClosurePool /
  // BSDF evaluation (identical to canonical order except on `xyz3`).
  [[nodiscard]] virtual SampledSpectrum decode_reflectance_eval(
      luisa::compute::Expr<luisa::float3> rgb,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual SampledSpectrum decode_illuminant_eval(
      luisa::compute::Expr<luisa::float3> rgb,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual SampledSpectrum decode_scale_invariant_eval(
      luisa::compute::Expr<luisa::float3> rgb,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual SampledSpectrum illuminant_spd_eval(
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual SampledSpectrum blackbody_eval(
      luisa::compute::Expr<float> temperature_kelvin,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual SampledSpectrum wavelength_spd_eval(
      luisa::compute::Expr<float> center_nm,
      const SampledWavelengths &swl) const noexcept = 0;

  // Unified MNEE / SMS caustics conversion & local collapse helpers.
  [[nodiscard]] virtual luisa::compute::Float3 evaluate_caustic_rgb(
      const SampledSpectrum &path_throughput,
      luisa::compute::Expr<float> hero_cf,
      const SampledSpectrum &chain_product_eval,
      luisa::compute::Expr<bool> chain_dispersive,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float3 caustic_bsdf_to_rgb(
      const SampledSpectrum &bsdf_eval,
      luisa::compute::Expr<bool> chain_dispersive,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float3 to_rgb(
      const SampledSpectrum &radiance,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float3 reflectance_to_rgb(
      const SampledSpectrum &reflectance,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float luminance(
      const SampledSpectrum &reflectance,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float roulette_weight(
      const SampledSpectrum &throughput,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float channel_mis_pdf(
      const SampledSpectrum &pdf_channels,
      const SampledSpectrum &weights,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual SampledSpectrum blackbody(
      luisa::compute::Expr<float> temperature_kelvin,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual SampledSpectrum wavelength_spd(
      luisa::compute::Expr<float> center_nm,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float hero_ior(
      luisa::compute::Expr<float> ior_d,
      luisa::compute::Expr<float> abbe_v,
      const SampledWavelengths &swl) const noexcept = 0;

  [[nodiscard]] virtual SampledSpectrum lane_iors(
      luisa::compute::Expr<float> ior_d,
      luisa::compute::Expr<float> abbe_v,
      const SampledSpectrum &lambdas) const noexcept = 0;

  [[nodiscard]] virtual ThinFilmDielectricSpectrumFresnel
  thin_film_dielectric_fresnel(
      const CyclesBsdfTableReader &services,
      luisa::compute::Expr<float> thickness,
      luisa::compute::Expr<float> film_ior,
      const SampledSpectrum &substrate_ior,
      const SampledSpectrum &f0,
      luisa::compute::Expr<float> cosine_incoming,
      const SampledSpectrum &lambdas) const noexcept = 0;

  [[nodiscard]] virtual SampledSpectrum thin_film_f82_fresnel(
      const CyclesBsdfTableReader &services,
      luisa::compute::Expr<float> thickness,
      luisa::compute::Expr<float> film_ior,
      const SampledSpectrum &f0,
      const SampledSpectrum &b,
      luisa::compute::Expr<float> cosine_incoming,
      const SampledSpectrum &lambdas) const noexcept = 0;

  [[nodiscard]] virtual SampledSpectrum thin_film_conductor_fresnel(
      const CyclesBsdfTableReader &services,
      luisa::compute::Expr<float> thickness,
      luisa::compute::Expr<float> film_ior,
      const SampledSpectrum &substrate_ior,
      const SampledSpectrum &substrate_extinction,
      luisa::compute::Expr<float> cosine_incoming,
      const SampledSpectrum &lambdas) const noexcept = 0;

  // Detached queue sidecar layout & SoA/AoS packing.
  [[nodiscard]] virtual std::uint32_t extra_direct_light_queue_bytes()
      const noexcept = 0;
  [[nodiscard]] virtual std::uint32_t extra_caustics_queue_bytes()
      const noexcept = 0;

  virtual void pack_direct_light_ext(
      luisa::compute::Expr<luisa::compute::ByteBuffer> buf,
      luisa::compute::Expr<std::uint32_t> runtime_capacity,
      luisa::compute::Expr<std::uint32_t> slot,
      std::uint32_t spectral_stripe_base,
      const SampledSpectrum &shadow_or_unshadowed,
      const SampledSpectrum *nee_path_throughput,
      const SampledSpectrum *light_shader,
      luisa::compute::Expr<float> u_lambda) const noexcept = 0;

  virtual void unpack_direct_light_ext(
      luisa::compute::Expr<luisa::compute::ByteBuffer> buf,
      luisa::compute::Expr<std::uint32_t> runtime_capacity,
      luisa::compute::Expr<std::uint32_t> slot,
      std::uint32_t spectral_stripe_base,
      luisa::compute::Expr<luisa::float3> base_shadow_xyz,
      luisa::compute::Expr<luisa::float3> base_nee_xyz,
      luisa::compute::Expr<float> base_nee_w,
      luisa::compute::Expr<luisa::float3> base_light_xyz,
      luisa::compute::Expr<float> base_light_w,
      SampledSpectrum &out_shadow,
      SampledSpectrum *out_nee_path,
      SampledSpectrum *out_light_shader,
      luisa::compute::Float &out_u_lambda) const noexcept = 0;

  virtual void pack_caustics_ext(
      luisa::compute::Expr<luisa::compute::ByteBuffer> buf,
      luisa::compute::Expr<std::uint32_t> task_byte_base,
      std::uint32_t base_struct_bytes,
      const SampledSpectrum &path_throughput,
      const SampledSpectrum &light_shader) const noexcept = 0;

  virtual void unpack_caustics_ext(
      luisa::compute::Expr<luisa::compute::ByteBuffer> buf,
      luisa::compute::Expr<std::uint32_t> task_byte_base,
      std::uint32_t base_struct_bytes,
      luisa::compute::Expr<luisa::float4> base_throughput,
      luisa::compute::Expr<luisa::float4> base_light_shader,
      SampledSpectrum &out_throughput,
      SampledSpectrum &out_light_shader) const noexcept = 0;
};

// Metadata for host planning. An unannotated spectral plugin receives
// a conservative history radius and cannot consume an RGB-only cache.
struct SpectrumSupport {
  bool spectral{true};
  bool volume_history{true};
  bool rgb_cache{false};
  bool xyz3_collapse{false};
};

class SpectrumPlugin {
public:
  virtual ~SpectrumPlugin() noexcept = default;
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual SpectrumSupport support() const noexcept { return {}; }
  [[nodiscard]] virtual std::shared_ptr<SpectrumInstance> create(
      SpectrumTableCache &table_cache,
      const contract::SpectrumConfig &config) const = 0;
};

class SpectrumRegistry final : public core::PluginRegistry<SpectrumPlugin> {
  SpectrumRegistry() noexcept;

public:
  [[nodiscard]] static SpectrumRegistry &instance() noexcept;

  using core::PluginRegistry<SpectrumPlugin>::find;
  [[nodiscard]] std::shared_ptr<const SpectrumPlugin>
  find(const contract::SpectrumConfig &config) const noexcept {
    return find(config.plugin_name);
  }
  [[nodiscard]] SpectrumSupport support(const contract::SpectrumConfig &config) const noexcept;
  [[nodiscard]] std::shared_ptr<SpectrumInstance> create(
      SpectrumTableCache &table_cache,
      const contract::SpectrumConfig &config) const;
};

} // namespace psycles::luisa_backend
