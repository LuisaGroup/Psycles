#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/spectra/spectral_tables.h> through the Psycles::luisa target."
#endif

#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <source_location>
#include <span>
#include <utility>
#include <variant>

#include <luisa/dsl/sugar.h>
#include <luisa/luisa-compute.h>

namespace psycles::luisa_backend::cycles_spectrum {

inline constexpr std::uint32_t spectral_wavelength_count = 4u;
inline constexpr float spectral_lambda_min = 360.0f;
inline constexpr float spectral_lambda_max = 830.0f;
inline constexpr float spectral_lambda_span =
    spectral_lambda_max - spectral_lambda_min;
inline constexpr std::uint32_t spectral_cie_sample_count = 471u;
inline constexpr std::uint32_t rgb2spec_table_resolution = 96u;
inline constexpr std::uint32_t blackbody_lut_count = 256u;
inline constexpr std::uint32_t xyz3_cdfinv_lut_count = 2048u;
inline constexpr std::uint32_t xyz3_collapse_lut_count = 512u;
inline constexpr float blackbody_temp_min = 600.0f;
inline constexpr float blackbody_temp_max = 20000.0f;

// PBRT-v4 SampleVisibleWavelengths sech^2 importance-sampling parameters
// centered at 538 nm over [360, 830] nm.
inline constexpr double wavelength_sample_a = 0.0072;
inline constexpr double wavelength_sample_center = 538.0;
inline constexpr double wavelength_sample_t_lo = -0.8569189982493341;
inline constexpr double wavelength_sample_t_hi = 0.9706040286366544;
inline constexpr double wavelength_sample_span = 1.8275230268859885;
inline constexpr double wavelength_sample_pdf_scale = 0.003939758845096658;

struct SampledWavelengths {
  luisa::compute::Float4 lambdas;
  luisa::compute::Float4 pdfs;
};

struct SpectralTablesHost {
  // .xyz = CMF(lambda) / Y_int, .w = D65_norm(lambda)
  luisa::vector<luisa::float4> cie_illuminant;
  // 3 faces x res^3 entries: .xyz = (c0, c1, c2), .w = 0.0f
  luisa::vector<luisa::float4> rgb2spec_coeffs;
  // 256 entries over log-space T in [600K, 20000K], scaling peak-normalized
  // Planck radiance so integral(spd * y_bar) / Y_int == 1.0.
  luisa::vector<float> blackbody_norm;
  luisa::float3 spec_xyz_to_r{};
  luisa::float3 spec_xyz_to_g{};
  luisa::float3 spec_xyz_to_b{};
  luisa::float3 rgb_to_y{};
  // xyz3 CDF^-1 LUT: 2048 entries, .xyz = (F_X^-1(u), F_Y^-1(u), F_Z^-1(u)), .w = 0
  luisa::vector<luisa::float4> xyz3_cdfinv;
  // xyz3 collapse LUT: 512 entries over [360..830] nm, .xyz = W_raw(lambda), .w = p_mix(lambda)
  luisa::vector<luisa::float4> xyz3_collapse;
  luisa::float3 xyz3_integral_ratio{};
  luisa::float3 xyz3_to_r{};
  luisa::float3 xyz3_to_g{};
  luisa::float3 xyz3_to_b{};
};

struct IlluminantAtlas;
struct SpectralTablesGpu {
  std::shared_ptr<const IlluminantAtlas> illuminants;
  luisa::compute::Buffer<luisa::float4> cie_illuminant_buffer;
  luisa::compute::Buffer<luisa::float4> rgb2spec_buffer;
  luisa::compute::Buffer<float> blackbody_norm_buffer;
  luisa::compute::Buffer<luisa::float4> xyz3_cdfinv_buffer;
  luisa::compute::Buffer<luisa::float4> xyz3_collapse_buffer;
  luisa::float3 spec_xyz_to_r{};
  luisa::float3 spec_xyz_to_g{};
  luisa::float3 spec_xyz_to_b{};
  luisa::float3 rgb_to_y{};
  luisa::float3 xyz3_integral_ratio{};
  luisa::float3 xyz3_to_r{};
  luisa::float3 xyz3_to_g{};
  luisa::float3 xyz3_to_b{};
};

// Host builders & test/CPU reference utilities.
[[nodiscard]] SpectralTablesHost build_spectral_base_tables_host(
    const contract::ShaderColorSpace &color_space);

void populate_xyz3_tables_host(SpectralTablesHost &tables) noexcept;

// Sensitivity and calibration only. Does not generate a sampling distribution.
[[nodiscard]] SpectralTablesHost build_detector_response_host(
    const SpectralTablesHost &base, const contract::SpectralDetector &detector);

// Only the sampling PDFs, collapse weights and detector-to-working-space
// matrix vary. The RGB reconstruction table and physical illuminant stay fixed.
[[nodiscard]] SpectralTablesHost build_xyz3_detector_host(
    const SpectralTablesHost &base, const contract::SpectralDetector &detector);

[[nodiscard]] SpectralTablesHost build_spectral_tables_host(
    const contract::ShaderColorSpace &color_space);

void upload_spectral_base_tables(
    luisa::compute::Device &device, luisa::compute::Stream &stream,
    const SpectralTablesHost &host, SpectralTablesGpu &gpu);

void upload_spectral_xyz3_tables(
    luisa::compute::Device &device, luisa::compute::Stream &stream,
    SpectralTablesHost &host, SpectralTablesGpu &gpu);

[[nodiscard]] std::shared_ptr<SpectralTablesGpu> upload_spectral_tables(
    luisa::compute::Device &device, luisa::compute::Stream &stream,
    const contract::ShaderColorSpace &color_space);

[[nodiscard]] float sample_visible_wavelength_host(float u) noexcept;
[[nodiscard]] float visible_wavelength_pdf_host(float lambda_nm) noexcept;

[[nodiscard]] std::array<float, 3u> eval_rgb2spec_coeffs_host(
    const SpectralTablesHost &tables, luisa::float3 rgb) noexcept;

[[nodiscard]] luisa::float4 eval_rgb2spec_reflectance_host(
    const SpectralTablesHost &tables, luisa::float3 rgb,
    luisa::float4 lambdas) noexcept;

[[nodiscard]] luisa::float3 integrate_reflectance_xyz_host(
    const SpectralTablesHost &tables,
    luisa::float3 rgb) noexcept;

[[nodiscard]] luisa::float3 sample_xyz3_lambdas_host(
    const SpectralTablesHost &tables, float u) noexcept;

[[nodiscard]] luisa::float3 xyz3_collapse_weight_host(
    const SpectralTablesHost &tables, float lambda_nm) noexcept;

[[nodiscard]] luisa::float3 xyz3_pdf_host(
    const SpectralTablesHost &tables, float lambda_nm) noexcept;

[[nodiscard]] luisa::float3 xyz3_to_rgb_host(
    const SpectralTablesHost &tables, luisa::float3 raw) noexcept;

// Device DSL wavelength sampling & spectral color conversions.
struct Xyz3DecodedU {
  luisa::compute::UInt hero_index;
  luisa::compute::Float u;
};

[[nodiscard]] Xyz3DecodedU xyz3_decode_u(
    luisa::compute::Expr<float> u_raw) noexcept;

[[nodiscard]] luisa::compute::Float3 sample_xyz3_lambdas(
    const SpectralTablesGpu &tables, luisa::compute::Expr<float> u) noexcept;

[[nodiscard]] luisa::compute::Float3 xyz3_collapse_weight(
    const SpectralTablesGpu &tables,
    luisa::compute::Expr<float> lambda_nm) noexcept;

[[nodiscard]] luisa::compute::Float xyz3_hero(
    luisa::compute::Expr<luisa::float3> v,
    luisa::compute::Expr<std::uint32_t> h) noexcept;

[[nodiscard]] luisa::compute::Float3 xyz3_to_rgb(
    const SpectralTablesGpu &tables,
    luisa::compute::Expr<luisa::float3> raw) noexcept;

[[nodiscard]] luisa::compute::Float3 xyz3_reflectance_to_rgb(
    const SpectralTablesGpu &tables,
    luisa::compute::Expr<luisa::float3> reflectance,
    luisa::compute::Expr<luisa::float3> lambdas_xyz) noexcept;

[[nodiscard]] luisa::compute::Float xyz3_luminance(
    const SpectralTablesGpu &tables,
    luisa::compute::Expr<luisa::float3> reflectance,
    luisa::compute::Expr<luisa::float3> lambdas_xyz) noexcept;

[[nodiscard]] SampledWavelengths sample_visible_wavelengths(
    luisa::compute::Expr<float> u_lambda) noexcept;

[[nodiscard]] luisa::compute::Float4 visible_wavelength_pdfs(
    luisa::compute::Expr<luisa::float4> lambdas) noexcept;

[[nodiscard]] luisa::compute::Float4 rgb_to_spectrum_reflectance(
    const SpectralTablesGpu &tables, luisa::compute::Expr<luisa::float3> rgb,
    luisa::compute::Expr<luisa::float4> lambdas) noexcept;

[[nodiscard]] luisa::compute::Float4 rgb_to_spectrum_illuminant(
    const SpectralTablesGpu &tables, luisa::compute::Expr<luisa::float3> rgb,
    luisa::compute::Expr<luisa::float4> lambdas) noexcept;

[[nodiscard]] luisa::compute::Float4 sample_illuminant_4(
    const SpectralTablesGpu &tables,
    luisa::compute::Expr<luisa::float4> lambdas) noexcept;

[[nodiscard]] luisa::compute::Float3 spectrum_to_rgb(
    const SpectralTablesGpu &tables, luisa::compute::Expr<luisa::float4> radiance,
    const SampledWavelengths &wavelengths,
    luisa::compute::Expr<bool> secondary_terminated) noexcept;

[[nodiscard]] luisa::compute::Float3 reflectance_to_rgb(
    const SpectralTablesGpu &tables,
    luisa::compute::Expr<luisa::float4> reflectance,
    const SampledWavelengths &wavelengths,
    luisa::compute::Expr<bool> secondary_terminated) noexcept;

[[nodiscard]] luisa::compute::Float spectrum_luminance(
    const SpectralTablesGpu &tables,
    luisa::compute::Expr<luisa::float4> reflectance,
    const SampledWavelengths &wavelengths,
    luisa::compute::Expr<bool> secondary_terminated) noexcept;

[[nodiscard]] luisa::compute::Float4 blackbody_spd(
    const SpectralTablesGpu &tables,
    luisa::compute::Expr<float> temperature_kelvin,
    luisa::compute::Expr<luisa::float4> lambdas) noexcept;

[[nodiscard]] luisa::compute::Float4 wavelength_spd(
    luisa::compute::Expr<float> center_nm,
    luisa::compute::Expr<luisa::float4> lambdas) noexcept;

[[nodiscard]] luisa::compute::Float4 cauchy_ior(
    luisa::compute::Expr<float> ior_d,
    luisa::compute::Expr<float> abbe_v,
    luisa::compute::Expr<luisa::float4> lambdas) noexcept;

// Scale-invariant RGB -> reflectance spectrum lookup for quantities such as
// subsurface scattering radius that span [1e-5, 1e3] where raw rgb2spec dark/HDR
// branches differ in LUT precision.
[[nodiscard]] inline luisa::compute::Float4 scale_invariant_rgb_to_spectrum(
    const SpectralTablesGpu &tables, luisa::compute::Expr<luisa::float3> rgb,
    luisa::compute::Expr<luisa::float4> lambdas) noexcept {
  const auto clamped =
      luisa::compute::max(rgb, luisa::compute::make_float3(0.0f));
  const auto m = luisa::compute::max(
      clamped.x, luisa::compute::max(clamped.y, clamped.z));
  const auto mn = luisa::compute::min(
      clamped.x, luisa::compute::min(clamped.y, clamped.z));
  const auto is_gray =
      (m - mn) <= 1.0e-6f * luisa::compute::max(m, 1.0f);
  luisa::compute::Float4 out = luisa::compute::make_float4(m);
  $if(!is_gray & (m > 0.0f)) {
    const auto normalized =
        clamped * (0.5f / luisa::compute::max(m, 1.0e-30f));
    out = (2.0f * m) * rgb_to_spectrum_reflectance(tables, normalized, lambdas);
  };
  return out;
}

[[nodiscard]] inline luisa::compute::Float avg_active(
    luisa::compute::Expr<luisa::float4> v,
    luisa::compute::Expr<bool> secondary_terminated,
    std::uint32_t lane_count) noexcept {
  if (lane_count == 3u) {
    return luisa::compute::select(
        (v.x + v.y + v.z) * (1.0f / 3.0f), v.x, secondary_terminated);
  }
  return luisa::compute::select(
      (v.x + v.y + v.z + v.w) * 0.25f, v.x, secondary_terminated);
}

[[nodiscard]] inline luisa::compute::Float max_active(
    luisa::compute::Expr<luisa::float4> v,
    luisa::compute::Expr<bool> secondary_terminated) noexcept {
  return luisa::compute::select(
      luisa::compute::max(luisa::compute::max(v.x, v.y),
                          luisa::compute::max(v.z, v.w)),
      v.x, secondary_terminated);
}

[[nodiscard]] inline luisa::compute::Float max_abs_active(
    luisa::compute::Expr<luisa::float4> v,
    luisa::compute::Expr<bool> secondary_terminated) noexcept {
  const auto a = luisa::compute::abs(v);
  return luisa::compute::select(
      luisa::compute::max(luisa::compute::max(a.x, a.y),
                          luisa::compute::max(a.z, a.w)),
      a.x, secondary_terminated);
}

[[nodiscard]] inline luisa::compute::Float min_active(
    luisa::compute::Expr<luisa::float4> v,
    luisa::compute::Expr<bool> secondary_terminated) noexcept {
  return luisa::compute::select(
      luisa::compute::min(luisa::compute::min(v.x, v.y),
                          luisa::compute::min(v.z, v.w)),
      v.x, secondary_terminated);
}

} // namespace psycles::luisa_backend::cycles_spectrum
