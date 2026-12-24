#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/spectra/lut.h> through the Psycles::luisa target."
#endif

#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

#include <cstdint>
#include <memory>

#include <luisa/luisa-compute.h>

namespace psycles::render::spectra {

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

struct HostLut {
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
struct DeviceLut {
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

// Build on the host and upload only the tables needed by the selected plugin.
[[nodiscard]] HostLut build_base_lut(
    const scene::ShaderColorSpace &color_space);

// Sensitivity and calibration only. Does not generate a sampling distribution.
[[nodiscard]] HostLut build_detector_response_host(
    const HostLut &base, const scene::SpectralDetector &detector);

// Only the sampling PDFs, collapse weights and detector-to-working-space
// matrix vary. The RGB reconstruction table and physical illuminant stay fixed.
[[nodiscard]] HostLut build_xyz3_detector_host(
    const HostLut &base, const scene::SpectralDetector &detector);

[[nodiscard]] HostLut build_lut(
    const scene::ShaderColorSpace &color_space);

void upload_base_lut(
    luisa::compute::Device &device, luisa::compute::Stream &stream,
    const HostLut &host, DeviceLut &gpu);

void upload_xyz3_lut(
    luisa::compute::Device &device, luisa::compute::Stream &stream,
    HostLut &host, DeviceLut &gpu);

} // namespace psycles::render::spectra
