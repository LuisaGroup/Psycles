#pragma once

#include <psycles/render/spectra/lut.h>

#include <luisa/dsl/sugar.h>

namespace psycles::render::spectra {

// PBRT-v4 SampleVisibleWavelengths sech^2 importance-sampling parameters
// centered at 538 nm over [360, 830] nm.
inline constexpr double wavelength_sample_a = 0.0072;
inline constexpr double wavelength_sample_center = 538.0;
inline constexpr double wavelength_sample_t_lo = -0.8569189982493341;
inline constexpr double wavelength_sample_t_hi = 0.9706040286366544;
inline constexpr double wavelength_sample_span = 1.8275230268859885;
inline constexpr double wavelength_sample_pdf_scale = 0.003939758845096658;

struct WavelengthPacket4 {
  luisa::compute::Float4 lambdas;
  luisa::compute::Float4 pdfs;
};

[[nodiscard]] float sample_visible_wavelength_host(float u) noexcept;
[[nodiscard]] float visible_wavelength_pdf_host(float lambda_nm) noexcept;

[[nodiscard]] luisa::float3 sample_xyz3_lambdas_host(
    const HostLut &lut, float u) noexcept;

[[nodiscard]] luisa::float3 xyz3_collapse_weight_host(
    const HostLut &lut, float lambda_nm) noexcept;

[[nodiscard]] luisa::float3 xyz3_pdf_host(
    const HostLut &lut, float lambda_nm) noexcept;

struct Xyz3DecodedU {
  luisa::compute::UInt hero_index;
  luisa::compute::Float u;
};

[[nodiscard]] Xyz3DecodedU xyz3_decode_u(
    luisa::compute::Expr<float> u_raw) noexcept;

[[nodiscard]] luisa::compute::Float3 sample_xyz3_lambdas(
    const DeviceLut &lut, luisa::compute::Expr<float> u) noexcept;

[[nodiscard]] luisa::compute::Float3 xyz3_collapse_weight(
    const DeviceLut &lut,
    luisa::compute::Expr<float> lambda_nm) noexcept;

[[nodiscard]] luisa::compute::Float xyz3_hero(
    luisa::compute::Expr<luisa::float3> v,
    luisa::compute::Expr<std::uint32_t> h) noexcept;

[[nodiscard]] WavelengthPacket4 sample_visible_wavelengths(
    luisa::compute::Expr<float> u_lambda) noexcept;

[[nodiscard]] luisa::compute::Float4 visible_wavelength_pdfs(
    luisa::compute::Expr<luisa::float4> lambdas) noexcept;

} // namespace psycles::render::spectra
