#include "thin_film_fresnel.h"
#include <psycles/platform/native_vector_math.h>

#include <psycles/render/surfaces/bsdf_tables.h>
#include <psycles/platform/fast_math.h>
#include <luisa/dsl/sugar.h>

namespace psycles::render::detail {

using namespace luisa::compute;

namespace {

struct ComplexFloat {
  Float real;
  Float imaginary;
};

struct PolarizedDielectricFresnel {
  Float2 reflectance;
  Float cosine_transmitted;
  Float2 reflection_phase_cosine;
  Bool total_internal_reflection;
};

struct PolarizedConductorFresnel {
  Float reflection_s;
  Float reflection_p;
  ComplexFloat phase_s;
  ComplexFloat phase_p;
};

[[nodiscard]] ComplexFloat complex_multiply(const ComplexFloat &lhs,
                                            const ComplexFloat &rhs) noexcept {
  return {.real = lhs.real * rhs.real - lhs.imaginary * rhs.imaginary,
          .imaginary = lhs.real * rhs.imaginary + lhs.imaginary * rhs.real};
}

[[nodiscard]] ComplexFloat complex_scale(const ComplexFloat &value,
                                         Float scale) noexcept {
  return {.real = value.real * scale, .imaginary = value.imaginary * scale};
}

using platform::vector_math::square;

[[nodiscard]] Float f0_from_ior(Float ior) noexcept {
  const auto ratio = (ior - 1.0f) / (ior + 1.0f);
  return ratio * ratio;
}

[[nodiscard]] Float fresnel_f82_scalar(Float cosine, Float f0,
                                       Float b) noexcept {
  const auto s = clamp(1.0f - cosine, 0.0f, 1.0f);
  const auto s2 = s * s;
  const auto s5 = s2 * s2 * s;
  return clamp(lerp(f0, 1.0f, s5) - b * cosine * s5 * s, 0.0f, 1.0f);
}

[[nodiscard]] Float fresnel_f82_b_scalar(Float f0, Float f82) noexcept {
  constexpr float f = 6.0f / 7.0f;
  constexpr float f5 = f * f * f * f * f;
  return (7.0f / (f5 * f)) * (lerp(f0, 1.0f, f5) - f82);
}

[[nodiscard]] PolarizedDielectricFresnel
fresnel_dielectric_polarized(Float cosine_incoming, Float eta) noexcept {
  const auto eta_cosine_transmitted_squared =
      eta * eta - (1.0f - cosine_incoming * cosine_incoming);
  const auto total_internal_reflection = eta_cosine_transmitted_squared <= 0.0f;
  const auto cosine_i = abs(cosine_incoming);
  const auto cosine_t =
      -sqrt(max(eta_cosine_transmitted_squared, 0.0f)) / max(eta, 1.0e-20f);
  const auto denominator_s = cosine_i - eta * cosine_t;
  const auto denominator_p = eta * cosine_i - cosine_t;
  const auto amplitude_s = (cosine_i + eta * cosine_t) /
                           select(1.0f, denominator_s, denominator_s != 0.0f);
  const auto amplitude_p = (cosine_t + eta * cosine_i) /
                           select(1.0f, denominator_p, denominator_p != 0.0f);
  const auto regular_reflectance =
      make_float2(amplitude_s * amplitude_s, amplitude_p * amplitude_p);
  const auto regular_phase =
      make_float2(select(-1.0f, 1.0f, amplitude_s >= 0.0f),
                  select(-1.0f, 1.0f, amplitude_p >= 0.0f));
  return {
      .reflectance = select(regular_reflectance, make_float2(1.0f),
                            total_internal_reflection),
      .cosine_transmitted = select(cosine_t, 0.0f, total_internal_reflection),
      .reflection_phase_cosine =
          select(regular_phase, make_float2(1.0f), total_internal_reflection),
      .total_internal_reflection = total_internal_reflection};
}

[[nodiscard]] PolarizedConductorFresnel
fresnel_conductor_polarized(Float cosine_incoming, Float ambient_ior,
                            Float conductor_n, Float conductor_k, Float f82,
                            bool use_f82_model) noexcept {
  const auto eta1_squared = square(ambient_ior);
  const auto eta2_squared = square(conductor_n);
  const auto k2_squared = square(conductor_k);
  const auto two_eta2_k2 = 2.0f * conductor_n * conductor_k;
  const auto t1 = eta2_squared - k2_squared -
                  eta1_squared * (1.0f - square(cosine_incoming));
  const auto t2 = sqrt(square(t1) + square(two_eta2_k2));
  const auto u_squared = max(0.5f * (t2 + t1), 0.0f);
  const auto v_squared = max(0.5f * (t2 - t1), 0.0f);
  const auto u = sqrt(u_squared);
  const auto v = sqrt(v_squared);

  Float reflection_s;
  Float reflection_p;
  if (use_f82_model) {
    const auto relative_n = conductor_n / max(ambient_ior, 1.0e-20f);
    const auto relative_k_squared =
        square(conductor_k / max(ambient_ior, 1.0e-20f));
    const auto f0 = (square(relative_n - 1.0f) + relative_k_squared) /
                    max(square(relative_n + 1.0f) + relative_k_squared,
                        1.0e-20f);
    const auto reflectance = fresnel_f82_scalar(
        cosine_incoming, f0, fresnel_f82_b_scalar(f0, f82));
    reflection_s = reflectance;
    reflection_p = reflectance;
  } else {
    reflection_s =
        (square(ambient_ior * cosine_incoming - u) + v_squared) /
        max(square(ambient_ior * cosine_incoming + u) + v_squared,
            1.0e-20f);
    const auto t3 = (eta2_squared - k2_squared) * cosine_incoming;
    const auto t4 = two_eta2_k2 * cosine_incoming;
    reflection_p =
        (square(t3 - ambient_ior * u) +
         square(t4 - ambient_ior * v)) /
        max(square(t3 + ambient_ior * u) +
                square(t4 + ambient_ior * v),
            1.0e-20f);
  }

  const auto phase_s_real =
      -u_squared - v_squared + square(ambient_ior * cosine_incoming);
  const auto phase_s_imaginary = -2.0f * ambient_ior * cosine_incoming * v;
  const auto phase_s_magnitude =
      sqrt(square(phase_s_real) + square(phase_s_imaginary));

  const auto phase_p_real =
      square((eta2_squared + k2_squared) * cosine_incoming) -
      eta1_squared * (u_squared + v_squared);
  const auto phase_p_imaginary =
      2.0f * ambient_ior * cosine_incoming *
      (two_eta2_k2 * u - (eta2_squared - k2_squared) * v);
  const auto phase_p_magnitude =
      sqrt(square(phase_p_real) + square(phase_p_imaginary));

  return {
      .reflection_s = reflection_s,
      .reflection_p = reflection_p,
      .phase_s = {.real = select(
                      1.0f, phase_s_real / max(phase_s_magnitude, 1.0e-20f),
                      phase_s_magnitude != 0.0f),
                  .imaginary = select(0.0f,
                                      phase_s_imaginary /
                                          max(phase_s_magnitude, 1.0e-20f),
                                      phase_s_magnitude != 0.0f)},
      .phase_p = {
          .real = select(1.0f, phase_p_real / max(phase_p_magnitude, 1.0e-20f),
                         phase_p_magnitude != 0.0f),
          .imaginary =
              select(0.0f, phase_p_imaginary / max(phase_p_magnitude, 1.0e-20f),
                     phase_p_magnitude != 0.0f)}};
}

template <std::uint32_t Channel>
[[nodiscard]] ComplexFloat
lookup_sensitivity(const CyclesBsdfTableReader &services,
                   Float optical_path_difference) noexcept {
  static_assert(Channel < 3u);
  constexpr float two_pi = 6.28318530717958647692f;
  constexpr auto size = surfaces::bsdf_lut::thin_film_table_size;
  const auto coordinate = two_pi * optical_path_difference / 60000.0f;
  return {.real = cycles_table_1d(
              services, coordinate,
              UInt{surfaces::bsdf_lut::thin_film_offset + Channel * size}, size),
          .imaginary = cycles_table_1d(
              services, coordinate,
              UInt{surfaces::bsdf_lut::thin_film_offset + (Channel + 3u) * size},
              size)};
}

template <std::uint32_t Channel>
[[nodiscard]] Float airy_summation(const CyclesBsdfTableReader &services,
                                   Float reflection_12, Float reflection_23,
                                   Float optical_path_difference,
                                   ComplexFloat phase) noexcept {
  const auto transmission_121 = 1.0f - reflection_12;
  const auto reflection_123 = reflection_12 * reflection_23;
  const auto amplitude_123 = sqrt(max(reflection_123, 0.0f));
  const auto series = square(transmission_121) * reflection_23 /
                      max(1.0f - reflection_123, 1.0e-20f);
  auto accumulator = phase;
  Float result = series + reflection_12;
  Float coefficient = series - transmission_121;
  // This is a fixed third-order Fourier approximation, not a transport or
  // scene-depth loop. The host loop deliberately records exactly the three
  // mathematical orders used by Cycles 5.2.
  for (auto order = 1u; order < 4u; ++order) {
    coefficient *= amplitude_123;
    const auto sensitivity = lookup_sensitivity<Channel>(
        services, static_cast<float>(order) * optical_path_difference);
    result += coefficient * 2.0f *
              (accumulator.real * sensitivity.real +
               accumulator.imaginary * sensitivity.imaginary);
    accumulator = complex_multiply(accumulator, phase);
  }
  return result;
}

[[nodiscard]] Float effective_film_ior(Float thickness, Float authored_ior,
                                       Float ambient_ior) noexcept {
  const auto t = clamp(thickness, 0.0f, 1.0f);
  const auto smooth = t * t * (3.0f - 2.0f * t);
  return select(authored_ior, lerp(ambient_ior, authored_ior, smooth),
                thickness < 1.0f);
}

template <std::uint32_t Channel, bool Conductive, bool F82Model = false>
[[nodiscard]] Float
iridescence_channel(const CyclesBsdfTableReader &services, Float thickness,
                    Float authored_film_ior, Float ambient_ior,
                    Float substrate_n, Float substrate_k, Float f82,
                    Float cosine_incoming, Float &cosine_transmitted) noexcept {
  const auto film_ior =
      effective_film_ior(thickness, authored_film_ior, ambient_ior);
  const auto top = fresnel_dielectric_polarized(
      cosine_incoming, film_ior / max(ambient_ior, 1.0e-20f));
  cosine_transmitted = 0.0f;
  Float result = 1.0f;
  $if(!top.total_internal_reflection) {
    Float reflection_23_s;
    Float reflection_23_p;
    ComplexFloat phase_23_s;
    ComplexFloat phase_23_p;
    Bool bottom_total_internal_reflection = false;
    if constexpr (Conductive) {
      const auto bottom = fresnel_conductor_polarized(
          -top.cosine_transmitted, film_ior, substrate_n, substrate_k, f82,
          F82Model);
      reflection_23_s = bottom.reflection_s;
      reflection_23_p = bottom.reflection_p;
      phase_23_s = bottom.phase_s;
      phase_23_p = bottom.phase_p;
    } else {
      const auto bottom = fresnel_dielectric_polarized(
          -top.cosine_transmitted, substrate_n / max(film_ior, 1.0e-20f));
      reflection_23_s = bottom.reflectance.x;
      reflection_23_p = bottom.reflectance.y;
      phase_23_s = {.real = bottom.reflection_phase_cosine.x,
                    .imaginary = 0.0f};
      phase_23_p = {.real = bottom.reflection_phase_cosine.y,
                    .imaginary = 0.0f};
      bottom_total_internal_reflection = bottom.total_internal_reflection;
      cosine_transmitted = bottom.cosine_transmitted;
    }
    $if(!bottom_total_internal_reflection) {
      const auto optical_path_difference =
          -2.0f * film_ior * thickness * top.cosine_transmitted;
      const auto phase_s =
          complex_scale(phase_23_s, -top.reflection_phase_cosine.x);
      const auto reflection_s =
          airy_summation<Channel>(services, top.reflectance.x, reflection_23_s,
                                  optical_path_difference, phase_s);
      const auto phase_p =
          complex_scale(phase_23_p, -top.reflection_phase_cosine.y);
      const auto reflection_p =
          airy_summation<Channel>(services, top.reflectance.y, reflection_23_p,
                                  optical_path_difference, phase_p);
      result = clamp(0.5f * (reflection_s + reflection_p), 0.0f, 1.0f);
    };
  };
  return result;
}

template <std::uint32_t Channel>
[[nodiscard]] Float f82_channel(const CyclesBsdfTableReader &services, Float thickness,
                                Float film_ior, Float f0, Float b,
                                Float cosine_incoming) noexcept {
  const auto r = min(f0, 0.999f);
  const auto g = fresnel_f82_scalar(1.0f / 7.0f, f0, b);
  const auto sqrt_r = sqrt(max(r, 0.0f));
  const auto n = lerp((1.0f + sqrt_r) / max(1.0f - sqrt_r, 1.0e-20f),
                      (1.0f - r) / max(1.0f + r, 1.0e-20f), g);
  const auto k = sqrt(
      max((r * square(n + 1.0f) - square(n - 1.0f)) / max(1.0f - r, 1.0e-20f),
          0.0f));
  Float unused_cosine;
  return iridescence_channel<Channel, true, true>(
      services, thickness, film_ior, 1.0f, n, k, g, cosine_incoming,
      unused_cosine);
}

[[nodiscard]] Float airy_monochromatic_closed_form(Float reflection_12,
                                                   Float reflection_23,
                                                   Float optical_path_difference,
                                                   Float wavelength_nm,
                                                   ComplexFloat phase) noexcept {
  const auto turns =
      optical_path_difference / max(wavelength_nm, 1.0f);
  const auto sc = platform::fast_math::sine_cosine_turns(turns);
  const auto c = phase.real * sc.cosine + phase.imaginary * sc.sine;
  const auto r123 = reflection_12 * reflection_23;
  const auto a123 = sqrt(max(r123, 0.0f));
  const auto cross_term = 2.0f * a123 * c;
  const auto denom = max(1.0f + r123 - cross_term, 1.0e-20f);
  return clamp((reflection_12 + reflection_23 - cross_term) / denom, 0.0f,
               1.0f);
}

template <bool Conductive, bool F82Model = false>
[[nodiscard]] Float iridescence_monochromatic(
    Float thickness, Float authored_film_ior, Float ambient_ior,
    Float substrate_n, Float substrate_k, Float f82, Float cosine_incoming,
    Float wavelength_nm, Float &cosine_transmitted) noexcept {
  const auto film_ior =
      effective_film_ior(thickness, authored_film_ior, ambient_ior);
  const auto top = fresnel_dielectric_polarized(
      cosine_incoming, film_ior / max(ambient_ior, 1.0e-20f));
  cosine_transmitted = 0.0f;
  Float result = 1.0f;
  $if(!top.total_internal_reflection) {
    Float reflection_23_s;
    Float reflection_23_p;
    ComplexFloat phase_23_s;
    ComplexFloat phase_23_p;
    Bool bottom_total_internal_reflection = false;
    if constexpr (Conductive) {
      const auto bottom = fresnel_conductor_polarized(
          -top.cosine_transmitted, film_ior, substrate_n, substrate_k, f82,
          F82Model);
      reflection_23_s = bottom.reflection_s;
      reflection_23_p = bottom.reflection_p;
      phase_23_s = bottom.phase_s;
      phase_23_p = bottom.phase_p;
    } else {
      const auto bottom = fresnel_dielectric_polarized(
          -top.cosine_transmitted, substrate_n / max(film_ior, 1.0e-20f));
      reflection_23_s = bottom.reflectance.x;
      reflection_23_p = bottom.reflectance.y;
      phase_23_s = {.real = bottom.reflection_phase_cosine.x,
                    .imaginary = 0.0f};
      phase_23_p = {.real = bottom.reflection_phase_cosine.y,
                    .imaginary = 0.0f};
      bottom_total_internal_reflection = bottom.total_internal_reflection;
      cosine_transmitted = bottom.cosine_transmitted;
    }
    $if(!bottom_total_internal_reflection) {
      const auto optical_path_difference =
          -2.0f * film_ior * thickness * top.cosine_transmitted;
      const auto phase_s =
          complex_scale(phase_23_s, -top.reflection_phase_cosine.x);
      const auto reflection_s = airy_monochromatic_closed_form(
          top.reflectance.x, reflection_23_s, optical_path_difference,
          wavelength_nm, phase_s);
      const auto phase_p =
          complex_scale(phase_23_p, -top.reflection_phase_cosine.y);
      const auto reflection_p = airy_monochromatic_closed_form(
          top.reflectance.y, reflection_23_p, optical_path_difference,
          wavelength_nm, phase_p);
      result = clamp(0.5f * (reflection_s + reflection_p), 0.0f, 1.0f);
    };
  };
  return result;
}

[[nodiscard]] Float f82_monochromatic(Float thickness, Float film_ior, Float f0,
                                      Float b, Float cosine_incoming,
                                      Float wavelength_nm) noexcept {
  const auto r = min(f0, 0.999f);
  const auto g = fresnel_f82_scalar(1.0f / 7.0f, f0, b);
  const auto sqrt_r = sqrt(max(r, 0.0f));
  const auto n = lerp((1.0f + sqrt_r) / max(1.0f - sqrt_r, 1.0e-20f),
                      (1.0f - r) / max(1.0f + r, 1.0e-20f), g);
  const auto k = sqrt(
      max((r * square(n + 1.0f) - square(n - 1.0f)) / max(1.0f - r, 1.0e-20f),
          0.0f));
  Float unused_cosine;
  return iridescence_monochromatic<true, true>(thickness, film_ior, 1.0f, n, k,
                                               g, cosine_incoming, wavelength_nm,
                                               unused_cosine);
}

} // namespace

ThinFilmDielectricFresnel
thin_film_dielectric_fresnel(const CyclesBsdfTableReader &services, Float thickness,
                             Float film_ior, Float substrate_ior, Float3 f0,
                             Float cosine_incoming) noexcept {
  Float cosine_transmitted;
  const auto red = iridescence_channel<0u, false>(
      services, thickness, film_ior, 1.0f, substrate_ior, 0.0f, -1.0f,
      cosine_incoming, cosine_transmitted);
  Float ignored_cosine;
  const auto green = iridescence_channel<1u, false>(
      services, thickness, film_ior, 1.0f, substrate_ior, 0.0f, -1.0f,
      cosine_incoming, ignored_cosine);
  const auto blue = iridescence_channel<2u, false>(
      services, thickness, film_ior, 1.0f, substrate_ior, 0.0f, -1.0f,
      cosine_incoming, ignored_cosine);
  Float3 reflectance = make_float3(red, green, blue);
  const auto real_f0 = f0_from_ior(substrate_ior);
  $if((real_f0 > 1.0e-5f) & !all(reflectance == make_float3(1.0f))) {
    const auto interpolation =
        clamp((reflectance - make_float3(1.0f)) / (real_f0 - 1.0f),
              make_float3(0.0f), make_float3(1.0f));
    const auto factor = f0 / real_f0;
    reflectance *= lerp(make_float3(1.0f), factor, interpolation);
  };
  return {.reflectance = reflectance, .cosine_transmitted = cosine_transmitted};
}

Float3 thin_film_f82_fresnel(const CyclesBsdfTableReader &services, Float thickness,
                             Float film_ior, Float3 f0, Float3 b,
                             Float cosine_incoming) noexcept {
  return make_float3(f82_channel<0u>(services, thickness, film_ior, f0.x, b.x,
                                     cosine_incoming),
                     f82_channel<1u>(services, thickness, film_ior, f0.y, b.y,
                                     cosine_incoming),
                     f82_channel<2u>(services, thickness, film_ior, f0.z, b.z,
                                     cosine_incoming));
}

Float3 thin_film_conductor_fresnel(
    const CyclesBsdfTableReader &services, Float thickness, Float film_ior,
    Float3 substrate_ior, Float3 substrate_extinction,
    Float cosine_incoming) noexcept {
  Float unused_cosine;
  return make_float3(
      iridescence_channel<0u, true>(
          services, thickness, film_ior, 1.0f, substrate_ior.x,
          substrate_extinction.x, -1.0f, cosine_incoming, unused_cosine),
      iridescence_channel<1u, true>(
          services, thickness, film_ior, 1.0f, substrate_ior.y,
          substrate_extinction.y, -1.0f, cosine_incoming, unused_cosine),
      iridescence_channel<2u, true>(
          services, thickness, film_ior, 1.0f, substrate_ior.z,
          substrate_extinction.z, -1.0f, cosine_incoming, unused_cosine));
}

ThinFilmDielectricFresnelScalar thin_film_dielectric_fresnel_monochromatic(
    Float thickness, Float film_ior, Float substrate_ior, Float f0,
    Float cosine_incoming, Float wavelength_nm) noexcept {
  Float cos_t;
  auto r_c = iridescence_monochromatic<false>(
      thickness, film_ior, 1.0f, substrate_ior, 0.0f, -1.0f,
      cosine_incoming, wavelength_nm, cos_t);
  const auto real_f0 = f0_from_ior(substrate_ior);
  $if((real_f0 > 1.0e-5f) & (abs(1.0f - real_f0) > 1.0e-6f) & (r_c != 1.0f)) {
    const auto interpolation =
        clamp((r_c - 1.0f) / (real_f0 - 1.0f), 0.0f, 1.0f);
    const auto factor = f0 / real_f0;
    r_c = r_c * lerp(1.0f, factor, interpolation);
  };
  return {.reflectance = r_c, .cosine_transmitted = cos_t};
}

Float thin_film_f82_fresnel_monochromatic(
    Float thickness, Float film_ior, Float f0, Float b, Float cosine_incoming,
    Float wavelength_nm) noexcept {
  return f82_monochromatic(thickness, film_ior, f0, b, cosine_incoming,
                           wavelength_nm);
}

Float thin_film_conductor_fresnel_monochromatic(
    Float thickness, Float film_ior, Float substrate_ior,
    Float substrate_extinction, Float cosine_incoming,
    Float wavelength_nm) noexcept {
  Float unused_cosine;
  return iridescence_monochromatic<true>(
      thickness, film_ior, 1.0f, substrate_ior, substrate_extinction, -1.0f,
      cosine_incoming, wavelength_nm, unused_cosine);
}

ThinFilmDielectricFresnelSpectral thin_film_dielectric_fresnel_spectral(
    Float thickness, Float film_ior, Float4 substrate_ior, Float4 f0,
    Float cosine_incoming, Float4 lambdas) noexcept {
  Float cos_t[4];
  Float refl[4];
  for (std::uint32_t c = 0u; c < 4u; ++c) {
    const auto r = thin_film_dielectric_fresnel_monochromatic(
        thickness, film_ior, substrate_ior[c], f0[c], cosine_incoming,
        lambdas[c]);
    refl[c] = r.reflectance;
    cos_t[c] = r.cosine_transmitted;
  }
  return {.reflectance = make_float4(refl[0], refl[1], refl[2], refl[3]),
          .cosine_transmitted =
              make_float4(cos_t[0], cos_t[1], cos_t[2], cos_t[3])};
}

Float4 thin_film_f82_fresnel_spectral(Float thickness, Float film_ior,
                                      Float4 f0, Float4 b,
                                      Float cosine_incoming,
                                      Float4 lambdas) noexcept {
  return make_float4(
      thin_film_f82_fresnel_monochromatic(thickness, film_ior, f0.x, b.x,
                                          cosine_incoming, lambdas.x),
      thin_film_f82_fresnel_monochromatic(thickness, film_ior, f0.y, b.y,
                                          cosine_incoming, lambdas.y),
      thin_film_f82_fresnel_monochromatic(thickness, film_ior, f0.z, b.z,
                                          cosine_incoming, lambdas.z),
      thin_film_f82_fresnel_monochromatic(thickness, film_ior, f0.w, b.w,
                                          cosine_incoming, lambdas.w));
}

Float4 thin_film_conductor_fresnel_spectral(Float thickness, Float film_ior,
                                            Float4 substrate_ior,
                                            Float4 substrate_extinction,
                                            Float cosine_incoming,
                                            Float4 lambdas) noexcept {
  return make_float4(
      thin_film_conductor_fresnel_monochromatic(
          thickness, film_ior, substrate_ior.x, substrate_extinction.x,
          cosine_incoming, lambdas.x),
      thin_film_conductor_fresnel_monochromatic(
          thickness, film_ior, substrate_ior.y, substrate_extinction.y,
          cosine_incoming, lambdas.y),
      thin_film_conductor_fresnel_monochromatic(
          thickness, film_ior, substrate_ior.z, substrate_extinction.z,
          cosine_incoming, lambdas.z),
      thin_film_conductor_fresnel_monochromatic(
          thickness, film_ior, substrate_ior.w, substrate_extinction.w,
          cosine_incoming, lambdas.w));
}

} // namespace psycles::render::detail
