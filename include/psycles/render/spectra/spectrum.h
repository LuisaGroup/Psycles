#pragma once
#include <psycles/io/linear_light.h>
#include <span>

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/spectra/spectrum.h> through the Psycles::luisa target."
#endif

#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/render/surfaces/bsdf_tables.h>
#include <psycles/render/spectra/spectral_tables.h>

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <source_location>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <luisa/dsl/syntax.h>
#include <luisa/luisa-compute.h>

namespace psycles::luisa_backend {

// Register-friendly spectral storage: never uses GPU Local<float>, matching
// scalar (dim=1), vec3 (dim=3: srgb & xyz3), vec4 (dim=4: hero_4), vec8
// (dim=8: 2x Float4 for hero_8), or chunked Float4 vector (custom dim > 8).
class SampledSpectrum final {
public:
  using Storage = std::variant<
      luisa::compute::Float,
      luisa::compute::Float3,
      luisa::compute::Float4,
      std::array<luisa::compute::Float4, 2u>,
      luisa::vector<luisa::compute::Float4>>;

private:
  std::uint32_t _dim{3u};
  Storage _data{luisa::compute::Float3{}};

  SampledSpectrum(std::uint32_t dim, Storage data) noexcept
      : _dim{dim}, _data{std::move(data)} {}

public:
  // Default construction uses 3-lane Float3 (zero-overhead default profile).
  SampledSpectrum() noexcept = default;
  SampledSpectrum(const SampledSpectrum &other) noexcept;
  SampledSpectrum(SampledSpectrum &&) noexcept = default;
  SampledSpectrum &operator=(const SampledSpectrum &other) noexcept;
  SampledSpectrum &operator=(SampledSpectrum &&other) noexcept;

  // Assigns into existing DSL storage if matching representation, otherwise
  // rebinds host variant metadata + DSL Vars (used when initializing fields
  // constructed before active dimension was known).
  void assign_or_rebind(const SampledSpectrum &other) noexcept;

  [[nodiscard]] static SampledSpectrum zero(std::uint32_t dim) noexcept;
  [[nodiscard]] static SampledSpectrum one(std::uint32_t dim) noexcept;
  [[nodiscard]] static SampledSpectrum constant(
      std::uint32_t dim, luisa::compute::Expr<float> scalar) noexcept;
  [[nodiscard]] static SampledSpectrum from_scalar(
      luisa::compute::Expr<float> value) noexcept;
  [[nodiscard]] static SampledSpectrum from_vec3(
      luisa::compute::Expr<luisa::float3> value) noexcept;
  [[nodiscard]] static SampledSpectrum from_vec4(
      luisa::compute::Expr<luisa::float4> value) noexcept;
  [[nodiscard]] static SampledSpectrum from_vec8(
      luisa::compute::Expr<luisa::float4> lo,
      luisa::compute::Expr<luisa::float4> hi) noexcept;
  [[nodiscard]] static SampledSpectrum from_chunks(
      std::uint32_t dim,
      luisa::vector<luisa::compute::Float4> chunks) noexcept;

  [[nodiscard]] std::uint32_t dim() const noexcept { return _dim; }
  [[nodiscard]] std::uint32_t chunk_count() const noexcept;

  [[nodiscard]] bool is_scalar() const noexcept {
    return std::holds_alternative<luisa::compute::Float>(_data);
  }
  [[nodiscard]] bool is_vec3() const noexcept {
    return std::holds_alternative<luisa::compute::Float3>(_data);
  }
  [[nodiscard]] bool is_vec4() const noexcept {
    return std::holds_alternative<luisa::compute::Float4>(_data);
  }
  [[nodiscard]] bool is_vec8() const noexcept {
    return std::holds_alternative<std::array<luisa::compute::Float4, 2u>>(_data);
  }
  [[nodiscard]] bool is_chunked() const noexcept {
    return std::holds_alternative<luisa::vector<luisa::compute::Float4>>(_data);
  }

  [[nodiscard]] const luisa::compute::Float &scalar(
      std::source_location loc = std::source_location::current()) const noexcept;
  [[nodiscard]] luisa::compute::Float &scalar(
      std::source_location loc = std::source_location::current()) noexcept;

  [[nodiscard]] const luisa::compute::Float3 &vec3(
      std::source_location loc = std::source_location::current()) const noexcept;
  [[nodiscard]] luisa::compute::Float3 &vec3(
      std::source_location loc = std::source_location::current()) noexcept;

  [[nodiscard]] const luisa::compute::Float4 &vec4(
      std::source_location loc = std::source_location::current()) const noexcept;
  [[nodiscard]] luisa::compute::Float4 &vec4(
      std::source_location loc = std::source_location::current()) noexcept;

  [[nodiscard]] const std::array<luisa::compute::Float4, 2u> &vec8(
      std::source_location loc = std::source_location::current()) const noexcept;
  [[nodiscard]] std::array<luisa::compute::Float4, 2u> &vec8(
      std::source_location loc = std::source_location::current()) noexcept;

  [[nodiscard]] const luisa::vector<luisa::compute::Float4> &chunks(
      std::source_location loc = std::source_location::current()) const noexcept;
  [[nodiscard]] luisa::vector<luisa::compute::Float4> &chunks(
      std::source_location loc = std::source_location::current()) noexcept;

  [[nodiscard]] luisa::compute::Float hero() const noexcept;
  [[nodiscard]] luisa::compute::Float lane(std::uint32_t idx) const noexcept;
  void set_lane(std::uint32_t idx, luisa::compute::Expr<float> value) noexcept;

  // Returns first 4 lanes padded with lane(0) or 0 for legacy 4-lane interop.
  [[nodiscard]] luisa::compute::Float4 chunk_at(std::uint32_t chunk_idx) const noexcept;

  void terminate_secondary() noexcept;

  SampledSpectrum &operator+=(const SampledSpectrum &rhs) noexcept;
  SampledSpectrum &operator-=(const SampledSpectrum &rhs) noexcept;
  SampledSpectrum &operator*=(const SampledSpectrum &rhs) noexcept;
  SampledSpectrum &operator/=(const SampledSpectrum &rhs) noexcept;
  SampledSpectrum &operator*=(luisa::compute::Expr<float> s) noexcept;
  SampledSpectrum &operator/=(luisa::compute::Expr<float> s) noexcept;

private:
  [[nodiscard]] static SampledSpectrum add_impl(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept;
  [[nodiscard]] static SampledSpectrum sub_impl(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept;
  [[nodiscard]] static SampledSpectrum mul_impl(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept;
  [[nodiscard]] static SampledSpectrum div_impl(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept;
  [[nodiscard]] static SampledSpectrum scale_impl(
      const SampledSpectrum &a, luisa::compute::Expr<float> s) noexcept;
  [[nodiscard]] static SampledSpectrum div_scale_impl(
      const SampledSpectrum &a, luisa::compute::Expr<float> s) noexcept;
  [[nodiscard]] static SampledSpectrum select_impl(
      const SampledSpectrum &false_val, const SampledSpectrum &true_val,
      luisa::compute::Expr<bool> predicate) noexcept;
  [[nodiscard]] static SampledSpectrum exp_impl(
      const SampledSpectrum &s) noexcept;
  [[nodiscard]] static SampledSpectrum sqrt_impl(
      const SampledSpectrum &s) noexcept;

public:
  // Hidden friends ensure ADL-only lookup on SampledSpectrum and never hide
  // LuisaCompute DSL global operators/functions inside psycles::luisa_backend.
  [[nodiscard]] friend SampledSpectrum operator+(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept {
    return add_impl(a, b);
  }
  [[nodiscard]] friend SampledSpectrum operator-(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept {
    return sub_impl(a, b);
  }
  [[nodiscard]] friend SampledSpectrum operator*(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept {
    return mul_impl(a, b);
  }
  [[nodiscard]] friend SampledSpectrum operator/(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept {
    return div_impl(a, b);
  }
  [[nodiscard]] friend SampledSpectrum operator*(
      const SampledSpectrum &a, luisa::compute::Expr<float> s) noexcept {
    return scale_impl(a, s);
  }
  [[nodiscard]] friend SampledSpectrum operator*(
      luisa::compute::Expr<float> s, const SampledSpectrum &a) noexcept {
    return scale_impl(a, s);
  }
  [[nodiscard]] friend SampledSpectrum operator/(
      const SampledSpectrum &a, luisa::compute::Expr<float> s) noexcept {
    return div_scale_impl(a, s);
  }
  [[nodiscard]] friend SampledSpectrum select(
      const SampledSpectrum &false_val, const SampledSpectrum &true_val,
      luisa::compute::Expr<bool> predicate) noexcept {
    return select_impl(false_val, true_val, predicate);
  }
  friend SampledSpectrum spec_select(
      const SampledSpectrum &false_val, const SampledSpectrum &true_val,
      luisa::compute::Expr<bool> predicate) noexcept;
  [[nodiscard]] friend SampledSpectrum exp(
      const SampledSpectrum &s) noexcept {
    return exp_impl(s);
  }
  [[nodiscard]] friend SampledSpectrum sqrt(
      const SampledSpectrum &s) noexcept {
    return sqrt_impl(s);
  }
};
[[nodiscard]] luisa::compute::Float max_component(
    const SampledSpectrum &s,
    luisa::compute::Expr<bool> secondary_terminated = false) noexcept;
[[nodiscard]] luisa::compute::Float max_abs_component(
    const SampledSpectrum &s,
    luisa::compute::Expr<bool> secondary_terminated = false) noexcept;
[[nodiscard]] luisa::compute::Float min_component(
    const SampledSpectrum &s,
    luisa::compute::Expr<bool> secondary_terminated = false) noexcept;
[[nodiscard]] luisa::compute::Float average(
    const SampledSpectrum &s,
    luisa::compute::Expr<bool> secondary_terminated = false) noexcept;
[[nodiscard]] luisa::compute::Bool any_nonzero(
    const SampledSpectrum &s) noexcept;
[[nodiscard]] luisa::compute::Bool all_zero(
    const SampledSpectrum &s) noexcept;
[[nodiscard]] luisa::compute::Bool all_finite(
    const SampledSpectrum &s) noexcept;
[[nodiscard]] SampledSpectrum clamp_nonnegative(
    const SampledSpectrum &s) noexcept;
[[nodiscard]] SampledSpectrum safe_div(
    const SampledSpectrum &num, const SampledSpectrum &den) noexcept;
[[nodiscard]] SampledSpectrum spec_max(
    const SampledSpectrum &a, const SampledSpectrum &b) noexcept;
[[nodiscard]] SampledSpectrum spec_max(
    const SampledSpectrum &a, luisa::compute::Expr<float> scalar) noexcept;
[[nodiscard]] SampledSpectrum spec_clamp(
    const SampledSpectrum &a, luisa::compute::Expr<float> lo,
    luisa::compute::Expr<float> hi) noexcept;
[[nodiscard]] SampledSpectrum spec_lerp(
    const SampledSpectrum &a, const SampledSpectrum &b,
    const SampledSpectrum &t) noexcept;
[[nodiscard]] SampledSpectrum spec_select(
    const SampledSpectrum &false_val, const SampledSpectrum &true_val,
    luisa::compute::Expr<bool> predicate) noexcept;
[[nodiscard]] SampledSpectrum spec_pow(
    const SampledSpectrum &a, luisa::compute::Expr<float> exponent) noexcept;
[[nodiscard]] SampledSpectrum spec_square(
    const SampledSpectrum &a) noexcept;
[[nodiscard]] luisa::compute::Bool spec_any_greater(
    const SampledSpectrum &a, luisa::compute::Expr<float> threshold) noexcept;
[[nodiscard]] luisa::compute::Float3 spec_component_ratio(
    const SampledSpectrum &num, const SampledSpectrum &den,
    luisa::compute::Expr<bool> secondary_terminated) noexcept;

struct SampledWavelengths {
  SampledSpectrum lambdas;
  SampledSpectrum pdfs;
  luisa::compute::Bool secondary_terminated{false};
  // Canonical xyz3 coordinates & hero index (nullopt on non-xyz3 plugins).
  std::optional<luisa::compute::UInt> hero_index{};
  std::optional<luisa::compute::Float3> raw_lambdas_xyz{};
};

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
  struct ConfigKey {
    contract::SpectrumKind kind{contract::SpectrumKind::srgb};
    std::string plugin_name;
    float lambda_min_nm{360.0f};
    float lambda_max_nm{830.0f};
    std::shared_ptr<const contract::SpectralDetector> detector;

    [[nodiscard]] bool operator==(const ConfigKey &) const noexcept = default;
  };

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

class SpectrumPlugin {
public:
  virtual ~SpectrumPlugin() noexcept = default;
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual contract::SpectrumKind kind() const noexcept = 0;
  [[nodiscard]] virtual std::shared_ptr<SpectrumInstance> create(
      SpectrumTableCache &table_cache,
      const contract::SpectrumConfig &config) const = 0;
};

class SpectrumRegistry final {
private:
  mutable std::mutex _mutex;
  std::vector<std::shared_ptr<const SpectrumPlugin>> _plugins;
  SpectrumRegistry() noexcept;

public:
  [[nodiscard]] static SpectrumRegistry &instance() noexcept;

  void register_plugin(std::shared_ptr<const SpectrumPlugin> plugin);
  [[nodiscard]] std::shared_ptr<const SpectrumPlugin> find(
      std::string_view name) const noexcept;
  [[nodiscard]] std::shared_ptr<const SpectrumPlugin> find(
      const contract::SpectrumConfig &config) const noexcept;
  [[nodiscard]] std::shared_ptr<SpectrumInstance> create(
      SpectrumTableCache &table_cache,
      const contract::SpectrumConfig &config) const;
};

[[nodiscard]] std::string_view default_spectrum_plugin_name(
    contract::SpectrumKind kind) noexcept;

} // namespace psycles::luisa_backend
