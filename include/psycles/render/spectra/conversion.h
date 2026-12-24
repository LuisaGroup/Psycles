#pragma once

#include <psycles/render/spectra/sample.h>

#include <array>
#include <luisa/dsl/sugar.h>

namespace psycles::render::spectra {

[[nodiscard]] std::array<float, 3u> eval_rgb2spec_coeffs_host(
    const HostLut &lut, luisa::float3 rgb) noexcept;

[[nodiscard]] luisa::float4 eval_rgb2spec_reflectance_host(
    const HostLut &lut, luisa::float3 rgb,
    luisa::float4 lambdas) noexcept;

[[nodiscard]] luisa::float3 integrate_reflectance_xyz_host(
    const HostLut &lut,
    luisa::float3 rgb) noexcept;

[[nodiscard]] luisa::float3 xyz3_to_rgb_host(
    const HostLut &lut, luisa::float3 raw) noexcept;

[[nodiscard]] luisa::compute::Float3 xyz3_to_rgb(
    const DeviceLut &lut,
    luisa::compute::Expr<luisa::float3> raw) noexcept;

[[nodiscard]] luisa::compute::Float3 xyz3_reflectance_to_rgb(
    const DeviceLut &lut,
    luisa::compute::Expr<luisa::float3> reflectance,
    luisa::compute::Expr<luisa::float3> lambdas_xyz) noexcept;

[[nodiscard]] luisa::compute::Float xyz3_luminance(
    const DeviceLut &lut,
    luisa::compute::Expr<luisa::float3> reflectance,
    luisa::compute::Expr<luisa::float3> lambdas_xyz) noexcept;

[[nodiscard]] luisa::compute::Float4 rgb_to_spectrum_reflectance(
    const DeviceLut &lut, luisa::compute::Expr<luisa::float3> rgb,
    luisa::compute::Expr<luisa::float4> lambdas) noexcept;

[[nodiscard]] luisa::compute::Float4 rgb_to_spectrum_illuminant(
    const DeviceLut &lut, luisa::compute::Expr<luisa::float3> rgb,
    luisa::compute::Expr<luisa::float4> lambdas) noexcept;

[[nodiscard]] luisa::compute::Float4 sample_illuminant_4(
    const DeviceLut &lut,
    luisa::compute::Expr<luisa::float4> lambdas) noexcept;

[[nodiscard]] luisa::compute::Float3 spectrum_to_rgb(
    const DeviceLut &lut, luisa::compute::Expr<luisa::float4> radiance,
    const WavelengthPacket4 &wavelengths,
    luisa::compute::Expr<bool> secondary_terminated) noexcept;

[[nodiscard]] luisa::compute::Float3 reflectance_to_rgb(
    const DeviceLut &lut,
    luisa::compute::Expr<luisa::float4> reflectance,
    const WavelengthPacket4 &wavelengths,
    luisa::compute::Expr<bool> secondary_terminated) noexcept;

[[nodiscard]] luisa::compute::Float spectrum_luminance(
    const DeviceLut &lut,
    luisa::compute::Expr<luisa::float4> reflectance,
    const WavelengthPacket4 &wavelengths,
    luisa::compute::Expr<bool> secondary_terminated) noexcept;

[[nodiscard]] luisa::compute::Float4 blackbody_spd(
    const DeviceLut &lut,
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
    const DeviceLut &lut, luisa::compute::Expr<luisa::float3> rgb,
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
    out = (2.0f * m) * rgb_to_spectrum_reflectance(lut, normalized, lambdas);
  };
  return out;
}

} // namespace psycles::render::spectra
