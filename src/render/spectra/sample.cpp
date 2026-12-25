#include <psycles/core/device/recording.h>
#include <psycles/render/spectra/sample.h>

#include <algorithm>
#include <cmath>

namespace psycles::render::spectra {

using namespace luisa::compute;

namespace {

[[nodiscard]] Float safe_atanh(Expr<float> x) noexcept {
  const auto xc = clamp(x, -0.999999f, 0.999999f);
  return 0.5f * log((1.0f + xc) / (1.0f - xc));
}

[[nodiscard]] Float4 safe_cosh4(Expr<luisa::float4> x) noexcept {
  const auto e = exp(clamp(abs(x), make_float4(0.0f), make_float4(20.0f)));
  return 0.5f * (e + 1.0f / e);
}

[[nodiscard]] Float4 wrap_fract_stratified(Expr<float> u) noexcept {
  const auto base = clamp(u, 0.0f, 0.99999994f);
  const auto u1 = base + 0.25f;
  const auto u2 = base + 0.50f;
  const auto u3 = base + 0.75f;
  return make_float4(base,
                     select(u1, u1 - 1.0f, u1 >= 1.0f),
                     select(u2, u2 - 1.0f, u2 >= 1.0f),
                     select(u3, u3 - 1.0f, u3 >= 1.0f));
}

[[nodiscard]] Callable<luisa::float4(luisa::float4)>
visible_wavelength_pdfs_callable() noexcept {
  return core::device::record_once([]() noexcept {
    Callable result{[](Float4 lambdas) noexcept {
      constexpr float a = static_cast<float>(wavelength_sample_a);
      constexpr float center = static_cast<float>(wavelength_sample_center);
      constexpr float pdf_scale = static_cast<float>(wavelength_sample_pdf_scale);
      const auto c = safe_cosh4(a * (lambdas - make_float4(center)));
      const auto pdf = make_float4(pdf_scale) / (c * c);
      const auto valid = (lambdas >= spectral_lambda_min) &&
                         (lambdas <= spectral_lambda_max);
      return select(make_float4(0.0f), pdf, valid);
    }};
    result.set_name("cycles_visible_wavelength_pdfs");
    return result;
  });
}

[[nodiscard]] Callable<luisa::float4(float)>
sample_visible_wavelengths_callable() noexcept {
  return core::device::record_once([]() noexcept {
    Callable result{[](Float u_lambda) noexcept {
      const auto u = wrap_fract_stratified(u_lambda);
      constexpr float inv_a = static_cast<float>(1.0 / wavelength_sample_a);
      constexpr float center = static_cast<float>(wavelength_sample_center);
      constexpr float t_lo = static_cast<float>(wavelength_sample_t_lo);
      constexpr float span = static_cast<float>(wavelength_sample_span);

      const auto l0 =
          clamp(center + inv_a * safe_atanh(t_lo + span * u.x),
                spectral_lambda_min, spectral_lambda_max);
      const auto l1 =
          clamp(center + inv_a * safe_atanh(t_lo + span * u.y),
                spectral_lambda_min, spectral_lambda_max);
      const auto l2 =
          clamp(center + inv_a * safe_atanh(t_lo + span * u.z),
                spectral_lambda_min, spectral_lambda_max);
      const auto l3 =
          clamp(center + inv_a * safe_atanh(t_lo + span * u.w),
                spectral_lambda_min, spectral_lambda_max);
      return make_float4(l0, l1, l2, l3);
    }};
    result.set_name("cycles_sample_visible_wavelengths");
    return result;
  });
}

[[nodiscard]] Callable<luisa::float3(
    Buffer<luisa::float4>, float)>
sample_xyz3_lambdas_callable() noexcept {
  return core::device::record_once([]() noexcept {
    Callable result{[](BufferVar<luisa::float4> cdfinv_buf, Float u) noexcept {
      constexpr float max_idx = static_cast<float>(xyz3_cdfinv_lut_count - 1u);
      const auto pos = clamp(u, 0.0f, 1.0f) * max_idx;
      const auto i0 = min(cast<std::uint32_t>(pos), xyz3_cdfinv_lut_count - 2u);
      const auto frac = clamp(pos - cast<float>(i0), 0.0f, 1.0f);
      const auto a = cdfinv_buf.read(i0).xyz();
      const auto b = cdfinv_buf.read(i0 + 1u).xyz();
      return clamp(lerp(a, b, frac),
                   make_float3(spectral_lambda_min),
                   make_float3(spectral_lambda_max));
    }};
    result.set_name("cycles_sample_xyz3_lambdas");
    return result;
  });
}

[[nodiscard]] Callable<luisa::float3(
    Buffer<luisa::float4>, float)>
xyz3_collapse_weight_callable() noexcept {
  return core::device::record_once([]() noexcept {
    Callable result{[](BufferVar<luisa::float4> collapse_buf,
                       Float lambda_nm) noexcept {
      constexpr float max_idx =
          static_cast<float>(xyz3_collapse_lut_count - 1u);
      const auto t =
          clamp((lambda_nm - spectral_lambda_min) * (1.0f / spectral_lambda_span),
                0.0f, 1.0f) *
          max_idx;
      const auto i0 =
          min(cast<std::uint32_t>(t), xyz3_collapse_lut_count - 2u);
      const auto frac = clamp(t - cast<float>(i0), 0.0f, 1.0f);
      const auto a = collapse_buf.read(i0).xyz();
      const auto b = collapse_buf.read(i0 + 1u).xyz();
      return max(lerp(a, b, frac), make_float3(0.0f));
    }};
    result.set_name("cycles_xyz3_collapse_weight");
    return result;
  });
}

} // namespace

WavelengthPacket4 sample_visible_wavelengths(Expr<float> u_lambda) noexcept {
  const Float4 lambdas = sample_visible_wavelengths_callable()(u_lambda);
  return {.lambdas = lambdas, .pdfs = visible_wavelength_pdfs(lambdas)};
}

Float4 visible_wavelength_pdfs(Expr<luisa::float4> lambdas) noexcept {
  return visible_wavelength_pdfs_callable()(lambdas);
}

Xyz3DecodedU xyz3_decode_u(Expr<float> u_raw) noexcept {
  const Float uc = clamp(u_raw, 0.0f, 0.99999994f);
  const Float scaled = uc * 3.0f;
  const UInt h = min(cast<std::uint32_t>(scaled), 2u);
  const Float u = clamp(scaled - h.cast<float>(), 0.0f, 0.99999994f);
  return {.hero_index = h, .u = u};
}

Float3 sample_xyz3_lambdas(const DeviceLut &lut,
                           Expr<float> u) noexcept {
  return sample_xyz3_lambdas_callable()(lut.xyz3_cdfinv_buffer, u);
}

Float3 xyz3_collapse_weight(const DeviceLut &lut,
                            Expr<float> lambda_nm) noexcept {
  return xyz3_collapse_weight_callable()(lut.xyz3_collapse_buffer,
                                         lambda_nm);
}

Float xyz3_hero(Expr<luisa::float3> v, Expr<std::uint32_t> h) noexcept {
  return select(select(v.z, v.y, h == 1u), v.x, h == 0u);
}

float sample_visible_wavelength_host(float u) noexcept {
  const double uc = std::clamp(static_cast<double>(u), 0.0, 1.0);
  const double t =
      std::clamp(wavelength_sample_t_lo + wavelength_sample_span * uc,
                 -0.99999999, 0.99999999);
  const double wl = wavelength_sample_center +
                    std::atanh(t) / wavelength_sample_a;
  return static_cast<float>(
      std::clamp(wl, static_cast<double>(spectral_lambda_min),
                 static_cast<double>(spectral_lambda_max)));
}

float visible_wavelength_pdf_host(float lambda_nm) noexcept {
  if (lambda_nm < spectral_lambda_min || lambda_nm > spectral_lambda_max) {
    return 0.0f;
  }
  const double c = std::cosh(wavelength_sample_a *
                             (static_cast<double>(lambda_nm) -
                              wavelength_sample_center));
  return static_cast<float>(wavelength_sample_pdf_scale / (c * c));
}

luisa::float3 sample_xyz3_lambdas_host(
    const HostLut &lut, float u) noexcept {
  const double pos =
      std::clamp(static_cast<double>(u), 0.0, 1.0) *
      static_cast<double>(xyz3_cdfinv_lut_count - 1u);
  const std::size_t i0 = std::min(static_cast<std::size_t>(pos),
                                  static_cast<std::size_t>(xyz3_cdfinv_lut_count - 2u));
  const float frac = static_cast<float>(pos - static_cast<double>(i0));
  const auto a = lut.xyz3_cdfinv[i0];
  const auto b = lut.xyz3_cdfinv[i0 + 1u];
  return luisa::make_float3(
      std::clamp(a.x + (b.x - a.x) * frac, spectral_lambda_min, spectral_lambda_max),
      std::clamp(a.y + (b.y - a.y) * frac, spectral_lambda_min, spectral_lambda_max),
      std::clamp(a.z + (b.z - a.z) * frac, spectral_lambda_min, spectral_lambda_max));
}

luisa::float3 xyz3_collapse_weight_host(
    const HostLut &lut, float lambda_nm) noexcept {
  const double t =
      std::clamp((static_cast<double>(lambda_nm) - spectral_lambda_min) /
                     static_cast<double>(spectral_lambda_span),
                 0.0, 1.0) *
      static_cast<double>(xyz3_collapse_lut_count - 1u);
  const std::size_t i0 = std::min(static_cast<std::size_t>(t),
                                  static_cast<std::size_t>(xyz3_collapse_lut_count - 2u));
  const float frac = static_cast<float>(t - static_cast<double>(i0));
  const auto a = lut.xyz3_collapse[i0];
  const auto b = lut.xyz3_collapse[i0 + 1u];
  return luisa::make_float3(a.x + (b.x - a.x) * frac,
                            a.y + (b.y - a.y) * frac,
                            a.z + (b.z - a.z) * frac);
}

luisa::float3 xyz3_pdf_host(
    const HostLut &lut, float lambda_nm) noexcept {
  if (lambda_nm < spectral_lambda_min || lambda_nm > spectral_lambda_max) {
    return luisa::make_float3(0.0f);
  }
  const double pos = std::clamp(static_cast<double>(lambda_nm - spectral_lambda_min),
                                0.0, static_cast<double>(spectral_lambda_span));
  const std::size_t i0 = std::min(static_cast<std::size_t>(pos),
                                  static_cast<std::size_t>(spectral_cie_sample_count - 2u));
  const double frac = pos - static_cast<double>(i0);
  const auto c0 = lut.cie_illuminant[i0];
  const auto c1 = lut.cie_illuminant[i0 + 1u];
  const double cx = std::max(0.0, c0.x * (1.0 - frac) + c1.x * frac);
  const double cy = std::max(0.0, c0.y * (1.0 - frac) + c1.y * frac);
  const double cz = std::max(0.0, c0.z * (1.0 - frac) + c1.z * frac);
  const auto &ratio = lut.xyz3_integral_ratio;
  return luisa::make_float3(static_cast<float>(cx / std::max<double>(ratio.x, 1.0e-30)),
                            static_cast<float>(cy / std::max<double>(ratio.y, 1.0e-30)),
                            static_cast<float>(cz / std::max<double>(ratio.z, 1.0e-30)));
}

} // namespace psycles::render::spectra
