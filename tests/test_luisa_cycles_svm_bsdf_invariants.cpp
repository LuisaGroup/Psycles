#include <psycles/render/shaders/closures/oren_nayar.h>
// SPDX-License-Identifier: Apache-2.0
// Randomized BSDF invariant tests (split into tight per-family kernels with
// minimal ClosureTypeMask/ClosureUsage for fast fallback/vk/cuda compilation):
//   Part A: RGB sample/eval consistency, finiteness, non-negativity,
//           hemisphere sign, unit length, and Helmholtz reciprocity.
//   Part B: Spectral sample/eval consistency (hero_4 & xyz3).
//   Part C: Monte Carlo directional albedo bounds & Huang Hair MC consistency.

#include <psycles/scene/scene.h>
#include <psycles/render/shaders/closures/bsdf_tables.h>
#include <psycles/render/shaders/closures/closure.h>
#include <psycles/core/device/directions.h>
#include <psycles/render/shaders/context/shader.h>
#include <psycles/render/spectra/cache.h>
#include <psycles/render/spectra/spectrum.h>

#include "../src/render/integrators/transport/surface/bsdf.h"
#include "../src/render/integrators/transport/surface/lobes/microfacet.h"
#include "../src/render/integrators/transport/surface/lobes/hair_huang.h"
#include "../src/render/integrators/transport/surface/lobes/diffuse.h"
#include "../src/render/integrators/transport/surface/mixture.h"
#include "luisa_cycles_svm_test_kernel_globals.h"
#include "../src/render/world/bsdf_tables.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

using namespace luisa::compute;
namespace b = psycles::render;
namespace bsdf = psycles::render::bsdf;
namespace c = psycles::scene;
namespace closure = psycles::render::shaders::closure;
namespace mapping = psycles::core::sampling;
namespace shaders = psycles::render::shaders;
namespace tables = psycles::render::shaders::closure::bsdf_lut;
namespace table_detail = psycles::render::detail;
using Usage = psycles::compiler::svm::ClosureUsage;

inline constexpr float half_pi = 1.57079632679489661923f;
inline constexpr float two_pi = 6.28318530717958647692f;
inline constexpr float pi = 3.14159265358979323846f;

constexpr Usage make_usage(psycles::render::shaders::closure::ClosureTypeMask mask,
                           std::uint32_t fresnel_mask) noexcept {
  Usage u = Usage::none();
  u.surface_closure_mask = mask;
  u.microfacet_fresnel_mask = fresnel_mask;
  return u;
}

class TableKernelGlobals final
    : public psycles::test_support::DefaultKernelGlobals {
private:
  const BufferFloat *_table;
  Usage _usage;
  bool _thin_film;
  const b::SpectrumInstance *_spectrum;
  bool _dispersive;

public:
  TableKernelGlobals(const BufferFloat &table, Usage usage,
                     bool thin_film = false,
                     const b::SpectrumInstance *spectrum = nullptr,
                     bool dispersive = false) noexcept
      : _table{&table}, _usage{usage}, _thin_film{thin_film},
        _spectrum{spectrum}, _dispersive{dispersive} {}

  [[nodiscard]] bool may_have_thin_film() const noexcept override {
    return _thin_film;
  }

  [[nodiscard]] Usage closure_usage() const noexcept override {
    return _usage;
  }

  [[nodiscard]] Float
  bsdf_lut_data(Expr<std::uint32_t> index) const noexcept override {
    return _table->read(index);
  }

  [[nodiscard]] const b::SpectrumInstance *
  spectrum() const noexcept override {
    return _spectrum;
  }

  [[nodiscard]] bool has_dispersive_materials() const noexcept override {
    return _dispersive;
  }

  [[nodiscard]] Float
  shader_dispersion_abbe(Expr<std::uint32_t>) const noexcept override {
    return _dispersive ? 25.0f : 0.0f;
  }
};

[[nodiscard]] UInt pcg_next(UInt &state) noexcept {
  const UInt oldstate = state;
  state = oldstate * 747796405u + 2891336453u;
  const UInt word =
      ((oldstate >> ((oldstate >> 28u) + 4u)) ^ oldstate) * 277803737u;
  return (word >> 22u) ^ word;
}

[[nodiscard]] Float rand_float(UInt &state) noexcept {
  return min((pcg_next(state) >> 8u).cast<float>() * (1.0f / 16777216.0f),
             0.99999994f);
}

[[nodiscard]] Float rel_diff(Expr<float> a, Expr<float> b) noexcept {
  return abs(a - b) / max(1.0f, max(abs(a), abs(b)));
}

[[nodiscard]] Float rel_diff3(Expr<luisa::float3> a,
                              Expr<luisa::float3> b) noexcept {
  return max(rel_diff(a.x, b.x), max(rel_diff(a.y, b.y), rel_diff(a.z, b.z)));
}

[[nodiscard]] Bool all_finite3(Expr<luisa::float3> v) noexcept {
  return !(luisa::compute::dsl::isnan(v.x) | luisa::compute::dsl::isinf(v.x) | luisa::compute::dsl::isnan(v.y) | luisa::compute::dsl::isinf(v.y) |
           luisa::compute::dsl::isnan(v.z) | luisa::compute::dsl::isinf(v.z));
}

[[nodiscard]] Bool all_nonneg3(Expr<luisa::float3> v) noexcept {
  return (v.x >= -1.0e-7f) & (v.y >= -1.0e-7f) & (v.z >= -1.0e-7f);
}

[[nodiscard]] shaders::ShaderData
make_base_sd(shaders::ClosurePool *pool, Expr<luisa::float3> N,
             Expr<luisa::float3> wi, Expr<luisa::float3> dpdu,
             Expr<luisa::float3> dpdv, UInt seed = 0x12345678u) noexcept {
  const auto identity = make_float4x4(1.0f);
  return {make_float3(0.0f), N, N, wi,
          shaders::primitive_triangle, 0u, 0u, 0u,
          shaders::primitive_none, 0.0f, 0.0f, 0u, 0.0f, 1.0f,
          0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
          dpdu, dpdv, identity, identity, seed, pool};
}

void setup_sheen(const TableKernelGlobals &kg, shaders::ClosurePool &pool,
                 Expr<luisa::float3> N, Expr<luisa::float3> wi,
                 Expr<float> roughness, Expr<float> weight,
                 Expr<float> sample_weight) noexcept {
  const auto cos_ni = dot(N, wi);
  const auto sb = mapping::make_orthonormals_safe_tangent(N, wi);
  const auto a = table_detail::sample_lut_2d(
      kg, cos_ni, roughness, UInt{tables::sheen_ltc_offset}, 32u, 32u);
  const auto b = table_detail::sample_lut_2d(
      kg, cos_ni, roughness, UInt{tables::sheen_ltc_offset + 32u * 32u}, 32u,
      32u);
  const auto slot = pool.allocate(closure::type_sheen, make_float3(weight));
  pool.set_normal(slot.index, N);
  pool.set_sample_weight(slot.index, sample_weight);
  pool.set_sheen_param(slot.index, {.roughness = roughness,
                                    .transform_a = a,
                                    .transform_b = b,
                                    .T = sb.tangent,
                                    .B = sb.bitangent});
}

// ============================================================================
// Part A: Randomized RGB invariants split into 5 tight family kernels
// ============================================================================
enum class RgbFamily : std::uint8_t {
  simple_sheen_toon = 0u,
  microfacet_reflect,
  microfacet_transmit_glass,
  hair,
  mixture,
};

struct RgbCaseInfo {
  const char *name;
  bool recip;
};

template <RgbFamily Fam>
void populate_rgb_family(Expr<std::uint32_t> cid, const TableKernelGlobals &kg,
                         shaders::ClosurePool &pool,
                         shaders::ShaderData &sd, Expr<luisa::float3> base_N,
                         Expr<luisa::float3> T, Expr<luisa::float3> B,
                         Expr<luisa::float3> wi, Bool reverse_mode,
                         Expr<bool> crossed) noexcept {
  const Float flip = select(1.0f, -1.0f, reverse_mode & crossed);
  const Float3 N = base_N * flip;
  sd = make_base_sd(&pool, N, wi, T, B);

  if constexpr (Fam == RgbFamily::simple_sheen_toon) {
    $switch(cid) {
      $case(0u) { // diffuse
        const auto s = pool.allocate(closure::type_diffuse, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
      };
      $case(1u) { // translucent
        const auto s = pool.allocate(closure::type_translucent, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
      };
      $case(2u) { // oren_nayar_0.25
        const auto s = pool.allocate(closure::type_oren_nayar, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_oren_nayar_param(
            s.index, shaders::closure::oren_nayar_param(make_float3(0.75f, 0.45f, 0.25f),
                                              dot(N, wi), 0.25f));
      };
      $case(3u) { // oren_nayar_0.85
        const auto s = pool.allocate(closure::type_oren_nayar, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_oren_nayar_param(
            s.index, shaders::closure::oren_nayar_param(make_float3(0.85f, 0.65f, 0.35f),
                                              dot(N, wi), 0.85f));
      };
      $case(4u) { // rough_translucent
        const auto s = pool.allocate(closure::type_rough_translucent, make_float3(1.0f));
        pool.set_normal(s.index, -N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_oren_nayar_param(
            s.index, shaders::closure::oren_nayar_param(make_float3(0.7f, 0.5f, 0.3f),
                                              dot(N, wi), 0.60f));
      };
      $case(5u) { // sheen_microfiber
        setup_sheen(kg, pool, N, wi, 0.50f, 1.0f, 1.0f);
      };
      $case(6u) { // ashikhmin_velvet
        const auto s = pool.allocate(closure::type_ashikhmin_velvet, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        constexpr float sigma = 0.65f;
        pool.set_velvet_param(
            s.index, {.sigma = sigma, .invsigma2 = 1.0f / (sigma * sigma)});
      };
      $case(7u) { // diffuse_toon
        const auto s = pool.allocate(closure::type_diffuse_toon, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_toon_param(
            s.index, {.size = 0.45f * half_pi, .smooth = 0.25f * half_pi});
      };
      $case(8u) { // glossy_toon
        const auto s = pool.allocate(closure::type_glossy_toon, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_toon_param(
            s.index, {.size = 0.50f * half_pi, .smooth = 0.20f * half_pi});
      };
    };
  } else if constexpr (Fam == RgbFamily::microfacet_reflect) {
    $switch(cid) {
      $case(0u) { // ggx_refl_iso
        const auto s = pool.allocate(closure::type_microfacet_ggx, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.30f, .alpha_y = 0.30f, .ior = 1.5f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::none),
                      .T = T});
      };
      $case(1u) { // ggx_refl_aniso_dielectric
        const auto s = pool.allocate(closure::type_microfacet_ggx, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.18f, .alpha_y = 0.62f, .ior = 1.5f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::dielectric),
                      .T = T});
      };
      $case(2u) { // ggx_refl_conductor_thinfilm
        const auto s = pool.allocate(closure::type_microfacet_ggx, make_float3(1.0f));
        static_cast<void>(pool.allocate_extra(s, 1u));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.25f, .alpha_y = 0.45f, .ior = 1.5f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::conductor),
                      .T = T});
        pool.set_fresnel_conductor(
            s.index, {.thin_film = {.thickness = 350.0f, .ior = 1.38f},
                      .ior = make_float3(0.28f, 0.92f, 1.45f),
                      .extinction = make_float3(3.1f, 2.2f, 1.7f)});
      };
      $case(3u) { // ggx_refl_f82_tint
        const auto s = pool.allocate(closure::type_microfacet_ggx, make_float3(1.0f));
        static_cast<void>(pool.allocate_extra(s, 1u));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.35f, .alpha_y = 0.22f, .ior = 1.5f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::f82_tint),
                      .T = T});
        pool.set_fresnel_f82_tint(
            s.index, {.thin_film = {.thickness = 0.0f, .ior = 1.3f},
                      .f0 = make_float3(0.85f, 0.55f, 0.15f),
                      .b = make_float3(0.10f, -0.05f, 0.03f)});
      };
      $case(4u) { // ggx_refl_genschlick_thinfilm
        const auto s = pool.allocate(closure::type_microfacet_ggx, make_float3(1.0f));
        static_cast<void>(pool.allocate_extra(s, 1u));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.32f, .alpha_y = 0.32f, .ior = 1.5f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::generalized_schlick),
                      .T = T});
        pool.set_generalized_schlick(
            s.index, {.thin_film = {.thickness = 320.0f, .ior = 1.40f},
                      .reflection_tint = make_float3(1.0f),
                      .transmission_tint = make_float3(0.0f),
                      .f0 = make_float3(0.04f, 0.06f, 0.09f),
                      .f90 = make_float3(1.0f),
                      .exponent = 5.0f});
      };
      $case(5u) { // ggx_refl_multiscatter
        const auto s = pool.allocate(closure::type_microfacet_ggx, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.55f, .alpha_y = 0.55f, .ior = 1.5f,
                      .energy_scale = 1.25f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::none),
                      .T = T});
      };
      $case(6u) { // beckmann_refl_aniso
        const auto s = pool.allocate(closure::type_microfacet_beckmann, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.25f, .alpha_y = 0.55f, .ior = 1.0f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::none),
                      .T = T});
      };
      $case(7u) { // ashikhmin_shirley_iso
        const auto s = pool.allocate(closure::type_ashikhmin_shirley, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.38f, .alpha_y = 0.38f, .ior = 1.0f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::none),
                      .T = T});
      };
      $case(8u) { // ashikhmin_shirley_aniso
        const auto s = pool.allocate(closure::type_ashikhmin_shirley, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.22f, .alpha_y = 0.62f, .ior = 1.0f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::none),
                      .T = T});
      };
    };
  } else if constexpr (Fam == RgbFamily::microfacet_transmit_glass) {
    $switch(cid) {
      $case(0u) { // ggx_refract_enter
        const Float ior = select(1.5f, 1.0f / 1.5f, reverse_mode & crossed);
        const auto s = pool.allocate(closure::type_microfacet_ggx_refraction, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.35f, .alpha_y = 0.35f, .ior = ior,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::dielectric),
                      .T = T});
      };
      $case(1u) { // ggx_glass_aniso_enter
        const Float ior = select(1.5f, 1.0f / 1.5f, reverse_mode & crossed);
        const auto s = pool.allocate(closure::type_microfacet_ggx_glass, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.25f, .alpha_y = 0.55f, .ior = ior,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::dielectric),
                      .T = T});
      };
      $case(2u) { // ggx_glass_exit
        const Float ior = select(1.0f / 1.5f, 1.5f, reverse_mode & crossed);
        const auto s = pool.allocate(closure::type_microfacet_ggx_glass, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.35f, .alpha_y = 0.35f, .ior = ior,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::dielectric),
                      .T = T});
      };
      $case(3u) { // beckmann_glass_enter
        const Float ior = select(1.5f, 1.0f / 1.5f, reverse_mode & crossed);
        const auto s = pool.allocate(closure::type_microfacet_beckmann_glass, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.35f, .alpha_y = 0.35f, .ior = ior,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::dielectric),
                      .T = T});
      };
      $case(4u) { // thin_glass_transmission
        const auto s = pool.allocate(closure::type_thin_glass_transmission, make_float3(1.0f));
        pool.set_normal(s.index, -N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.35f, .alpha_y = 0.35f, .ior = 1.0f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::none),
                      .T = T});
      };
    };
  } else if constexpr (Fam == RgbFamily::hair) {
    sd.type = shaders::primitive_curve;
    $switch(cid) {
      $case(0u) { // hair_reflection
        const Float3 curve_N = normalize(wi - T * dot(T, wi));
        sd.N = curve_N;
        sd.Ng = curve_N;
        const auto s = pool.allocate(closure::type_hair_reflection, make_float3(1.0f));
        pool.set_normal(s.index, curve_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_hair_param(s.index, {.T = T, .roughness1 = 0.25f,
                                      .roughness2 = 1.0f, .offset = 0.0f});
      };
      $case(1u) { // hair_transmission
        const Float3 curve_N = normalize(wi - T * dot(T, wi));
        sd.N = curve_N;
        sd.Ng = curve_N;
        const auto s = pool.allocate(closure::type_hair_transmission, make_float3(1.0f));
        pool.set_normal(s.index, curve_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_hair_param(s.index, {.T = T, .roughness1 = 0.25f,
                                      .roughness2 = 0.45f, .offset = -0.1f});
      };
      $case(2u) { // hair_chiang_nocoat
        sd.dPdu = T;
        const auto s = pool.allocate(closure::type_hair_chiang, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_chiang_hair_param(s.index,
                                   {.sigma = make_float3(0.2f, 0.4f, 0.7f),
                                    .v = 0.22f, .s = 0.35f, .alpha = 0.035f,
                                    .eta = 1.55f, .m0_roughness = 0.22f,
                                    .h = 0.3f});
      };
      $case(3u) { // hair_chiang_coat
        sd.dPdu = T;
        const auto s = pool.allocate(closure::type_hair_chiang, make_float3(1.0f));
        pool.set_normal(s.index, N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_chiang_hair_param(s.index,
                                   {.sigma = make_float3(0.2f, 0.4f, 0.7f),
                                    .v = 0.25f, .s = 0.35f, .alpha = 0.035f,
                                    .eta = 1.55f, .m0_roughness = 0.08f,
                                    .h = 0.3f});
      };
    };
  } else {
    const auto d = pool.allocate(closure::type_diffuse, make_float3(0.35f));
    pool.set_normal(d.index, N);
    pool.set_sample_weight(d.index, 0.35f);
    const auto g = pool.allocate(closure::type_microfacet_ggx, make_float3(0.40f));
    pool.set_normal(g.index, N);
    pool.set_sample_weight(g.index, 0.40f);
    pool.set_microfacet_param(
        g.index, {.alpha_x = 0.35f, .alpha_y = 0.35f, .ior = 1.5f,
                  .energy_scale = 1.0f,
                  .fresnel_type = static_cast<std::uint32_t>(
                      shaders::MicrofacetFresnel::dielectric),
                  .T = T});
    setup_sheen(kg, pool, N, wi, 0.45f, 0.25f, 0.25f);
  }
}

template <RgbFamily Fam>
[[nodiscard]] bool run_rgb_family(
    Device &device, Stream &stream, const Buffer<float> &table_buf,
    std::span<const RgbCaseInfo> cases, psycles::render::shaders::closure::ClosureTypeMask mask,
    Usage usage, bool thin_film, std::uint32_t seed_salt) {
  constexpr std::uint32_t spc = 512u;
  const std::uint32_t n_cases = static_cast<std::uint32_t>(cases.size());

  Kernel1D<Buffer<float>, std::uint32_t, Buffer<std::uint32_t>,
           Buffer<std::uint32_t>, Buffer<float>>
      kernel = [mask, usage, thin_film, seed_salt](
                   BufferFloat table, UInt samples_per_case,
                   BufferUInt checked_counts, BufferUInt fail_counts,
                   BufferFloat max_errs) noexcept {
        const UInt tid = dispatch_x();
        const UInt cid = tid / samples_per_case;
        const UInt sid = tid % samples_per_case;
        UInt rng = seed_salt ^ (cid * 0x9e3779b9u) ^
                   (sid * 0x85ebca6bu + 0x27d4eb2du);
        static_cast<void>(pcg_next(rng));

        const Float3 base_N = normalize(make_float3(0.2f, -0.3f, 1.0f));
        const auto basis = mapping::make_orthonormals_tangent(
            base_N, normalize(make_float3(0.9f, 0.2f, -0.1f)));
        const Float3 T = basis.tangent;
        const Float3 B = basis.bitangent;
        const Float cos_i = 0.08f + 0.90f * rand_float(rng);
        const Float sin_i = sqrt(max(1.0f - cos_i * cos_i, 0.0f));
        const Float phi_i = two_pi * rand_float(rng);
        const Float3 wi =
            sin_i * (cos(phi_i) * T + sin(phi_i) * B) + cos_i * base_N;
        const Float3 u =
            make_float3(rand_float(rng), rand_float(rng), rand_float(rng));

        const TableKernelGlobals kg{table, usage, thin_film};
        shaders::ClosurePool pool{Fam == RgbFamily::mixture ? 4u : 2u};
        shaders::ShaderData sd = make_base_sd(&pool, base_N, wi, T, B);
        populate_rgb_family<Fam>(cid, kg, pool, sd, base_N, T, B, wi, false,
                                 false);

        Float3 s_val = make_float3(0.0f);
        Float3 s_wo = make_float3(0.0f);
        Float s_pdf = 0.0f;
        Float s_eta = 0.0f;
        Float2 s_rough = make_float2(0.0f);
        UInt s_label = closure::label_none;
        if constexpr (Fam == RgbFamily::mixture) {
          const auto pick = bsdf::pick_closure(sd, u);
          const auto s =
              bsdf::sample_selected_closure(kg, sd, pick, mask);
          s_val = s.evaluation.sum;
          s_wo = s.wo;
          s_pdf = s.evaluation.pdf;
          s_eta = s.eta;
          s_rough = s.sampled_roughness;
          s_label = s.label;
        } else {
          const auto s = bsdf::bsdf_sample(kg, sd, 0u, u, mask);
          s_val = s.value;
          s_wo = s.wo;
          s_pdf = s.pdf;
          s_eta = s.eta;
          s_rough = s.sampled_roughness;
          s_label = s.label;
        }

        Bool failed = false;
        Float err = 0.0f;
        failed |= !all_finite3(s_val) | !all_finite3(s_wo) |
                  luisa::compute::dsl::isnan(s_pdf) | luisa::compute::dsl::isinf(s_pdf) | luisa::compute::dsl::isnan(s_eta) | luisa::compute::dsl::isinf(s_eta) |
                  luisa::compute::dsl::isnan(s_rough.x) | luisa::compute::dsl::isinf(s_rough.x) |
                  luisa::compute::dsl::isnan(s_rough.y) | luisa::compute::dsl::isinf(s_rough.y);
        failed |= !all_nonneg3(s_val) | (s_pdf < -1.0e-7f);

        $if(s_label == closure::label_none) {
          failed |=
              (max(s_val.x, max(s_val.y, s_val.z)) > 0.0f) | (s_pdf > 0.0f);
        }
        $elif((s_pdf > 0.0f) & ((s_label & closure::label_singular) == 0u)) {
          const Float len_err = abs(length(s_wo) - 1.0f);
          failed |= (len_err > 2.0e-3f);
          err = max(err, len_err);

          const Float cos_o = dot(base_N, s_wo);
          if constexpr (Fam != RgbFamily::hair) {
            const Bool is_refl = (s_label & closure::label_reflect) != 0u;
            const Bool is_tran = (s_label & closure::label_transmit) != 0u;
            $if(is_refl & !is_tran) { failed |= (cos_o < -1.0e-4f); };
            $if(is_tran & !is_refl) { failed |= (cos_o > 1.0e-4f); };
          }

          Bool skip_eval = false;
          if constexpr (Fam == RgbFamily::hair) {
            $if(cid == 0u) {
              const Float iz = dot(T, wi);
              const Float3 ly = normalize(wi - T * iz);
              const Float oz = dot(T, s_wo);
              const Float3 oy = normalize(s_wo - T * oz);
              skip_eval = (dot(sd.N, s_wo) <= 1.0e-3f) |
                          (dot(oy, ly) <= 1.0e-3f) | (abs(oz) > 0.999f);
            };
          }
          const Bool well_conditioned =
              (abs(cos_o) > 2.0e-3f) & (abs(dot(base_N, wi)) > 2.0e-3f) &
              !skip_eval;

          $if(well_conditioned) {
            checked_counts.atomic(cid).fetch_add(1u);
            Float3 e_val = make_float3(0.0f);
            Float e_pdf = 0.0f;
            if constexpr (Fam == RgbFamily::mixture) {
              const auto ev = bsdf::evaluate_mixture(
                  kg, sd, s_wo, shaders::shader_use_mis, mask);
              e_val = ev.sum;
              e_pdf = ev.pdf;
            } else {
              const auto ev = bsdf::bsdf_eval(kg, sd, 0u, s_wo, mask);
              e_val = ev.value;
              e_pdf = ev.pdf;
            }
            failed |= !all_finite3(e_val) | luisa::compute::dsl::isnan(e_pdf) | luisa::compute::dsl::isinf(e_pdf) |
                      !all_nonneg3(e_val) | (e_pdf < -1.0e-7f);
            const Float se_err =
                max(rel_diff3(s_val, e_val), rel_diff(s_pdf, e_pdf));
            err = max(err, se_err);
            const float se_tol =
                (Fam == RgbFamily::hair) ? 1.5e-2f : 3.0e-3f;
            failed |= (se_err > se_tol);

            if constexpr (Fam == RgbFamily::simple_sheen_toon ||
                          Fam == RgbFamily::microfacet_reflect ||
                          Fam == RgbFamily::microfacet_transmit_glass) {
              Bool check_recip = false;
              Bool is_thin_trans = false;
              Bool is_refractive = false;
              if constexpr (Fam == RgbFamily::simple_sheen_toon) {
                check_recip = (cid <= 4u) | (cid == 6u);
                is_thin_trans = (cid == 1u) | (cid == 4u);
              } else if constexpr (Fam == RgbFamily::microfacet_reflect) {
                check_recip = (cid != 5u);
              } else {
                check_recip = true;
                is_thin_trans = (cid == 4u);
                is_refractive = (cid < 4u);
              }

              $if(check_recip & (abs(cos_o) > 0.05f) & (cos_i > 0.05f)) {
                const Bool crossed =
                    is_thin_trans | (is_refractive & (cos_o < 0.0f));
                shaders::ClosurePool rpool{2u};
                shaders::ShaderData rsd =
                    make_base_sd(&rpool, base_N, s_wo, T, B);
                populate_rgb_family<Fam>(cid, kg, rpool, rsd, base_N, T, B,
                                         s_wo, true, crossed);
                const auto rev = bsdf::bsdf_eval(kg, rsd, 0u, wi, mask);
                const Float cos_i_abs = abs(cos_i);
                const Float cos_o_abs = abs(cos_o);
                Float3 lhs = e_val * cos_i_abs;
                if constexpr (Fam == RgbFamily::microfacet_transmit_glass) {
                  $if(is_refractive & (cos_o < 0.0f)) {
                    lhs /= max(s_eta * s_eta, 1.0e-6f);
                  };
                }
                const Float r_err = rel_diff3(lhs, rev.value * cos_o_abs);
                err = max(err, r_err);
                failed |= (r_err > 4.0e-3f);

                if constexpr (Fam == RgbFamily::microfacet_transmit_glass) {
                  $if(is_refractive & (cos_o < 0.0f)) {
                    const auto phys_fwd = bsdf::bsdf_eval(
                        kg, sd, 0u, s_wo, mask, b::physical_radiance);
                    const auto adj_rev = bsdf::bsdf_eval(
                        kg, rsd, 0u, wi, mask, b::adjoint_importance);
                    const Float pa_err = rel_diff3(phys_fwd.value * cos_i_abs,
                                                   adj_rev.value * cos_o_abs);
                    err = max(err, pa_err);
                    failed |= (pa_err > 4.0e-3f);
                  };
                }
              };
            }
          };
        };

        max_errs.atomic(cid).fetch_max(err);
        $if(failed) { fail_counts.atomic(cid).fetch_add(1u); };
      };

  auto checked_buf = device.create_buffer<std::uint32_t>(n_cases);
  auto fail_buf = device.create_buffer<std::uint32_t>(n_cases);
  auto err_buf = device.create_buffer<float>(n_cases);
  std::vector<std::uint32_t> zeros_u(n_cases, 0u);
  std::vector<float> zeros_f(n_cases, 0.0f);
  std::vector<std::uint32_t> checked(n_cases);
  std::vector<std::uint32_t> fails(n_cases);
  std::vector<float> errs(n_cases);

  const auto shader = device.compile(
      kernel, ShaderOption{.enable_cache = false, .enable_fast_math = true});
  stream << checked_buf.copy_from(zeros_u.data())
         << fail_buf.copy_from(zeros_u.data())
         << err_buf.copy_from(zeros_f.data())
         << shader(table_buf, spc, checked_buf, fail_buf, err_buf)
                .dispatch(n_cases * spc)
         << checked_buf.copy_to(checked.data())
         << fail_buf.copy_to(fails.data()) << err_buf.copy_to(errs.data())
         << synchronize();

  bool ok = true;
  for (std::size_t i = 0u; i < cases.size(); ++i) {
    const bool pass = fails[i] == 0u && checked[i] >= (spc / 5u);
    if (!pass) {
      ok = false;
    }
    std::cout << (pass ? "  [PASS] " : "  [FAIL] ") << std::left
              << std::setw(30) << cases[i].name << std::right
              << " checked=" << checked[i] << "/" << spc
              << " fails=" << fails[i] << " max_err=" << std::scientific
              << std::setprecision(2) << errs[i]
              << (cases[i].recip ? " [recip]" : "") << '\n';
  }
  return ok;
}

[[nodiscard]] bool run_part_a(Device &device, Stream &stream,
                              const Buffer<float> &table_buf,
                              std::string_view backend) {
  std::cout << "Part A: RGB BSDF invariants on " << backend << '\n';
  bool ok = true;

  constexpr std::array<RgbCaseInfo, 9u> simple_cases{{
      {"diffuse", true}, {"translucent", true}, {"oren_nayar_0.25", true},
      {"oren_nayar_0.85", true}, {"rough_translucent", true},
      {"sheen_microfiber", false}, {"ashikhmin_velvet", true},
      {"diffuse_toon", false}, {"glossy_toon", false},
  }};
  constexpr psycles::render::shaders::closure::ClosureTypeMask simple_mask =
      Usage::bit(closure::type_diffuse) | Usage::bit(closure::type_translucent) |
      Usage::bit(closure::type_oren_nayar) |
      Usage::bit(closure::type_rough_translucent) |
      Usage::bit(closure::type_sheen) |
      Usage::bit(closure::type_ashikhmin_velvet) |
      Usage::bit(closure::type_diffuse_toon) |
      Usage::bit(closure::type_glossy_toon);
  ok &= run_rgb_family<RgbFamily::simple_sheen_toon>(
      device, stream, table_buf, simple_cases, simple_mask,
      make_usage(simple_mask, 0u), false, 0x13579bdfu);

  constexpr std::array<RgbCaseInfo, 9u> refl_cases{{
      {"ggx_refl_iso", true}, {"ggx_refl_aniso_dielectric", true},
      {"ggx_refl_conductor_thinfilm", true}, {"ggx_refl_f82_tint", true},
      {"ggx_refl_genschlick_thinfilm", true}, {"ggx_refl_multiscatter", false},
      {"beckmann_refl_aniso", true}, {"ashikhmin_shirley_iso", true},
      {"ashikhmin_shirley_aniso", true},
  }};
  constexpr psycles::render::shaders::closure::ClosureTypeMask refl_mask =
      Usage::bit(closure::type_microfacet_ggx) |
      Usage::bit(closure::type_microfacet_beckmann) |
      Usage::bit(closure::type_ashikhmin_shirley);
  constexpr auto refl_fresnel =
      Usage::fresnel_none | Usage::fresnel_dielectric |
      Usage::fresnel_conductor | Usage::fresnel_f82_tint |
      Usage::fresnel_generalized_schlick | Usage::fresnel_anisotropic |
      Usage::fresnel_positive_exponent;
  ok &= run_rgb_family<RgbFamily::microfacet_reflect>(
      device, stream, table_buf, refl_cases, refl_mask,
      make_usage(refl_mask, refl_fresnel), true, 0x2468ace1u);

  constexpr std::array<RgbCaseInfo, 5u> trans_cases{{
      {"ggx_refract_enter", true}, {"ggx_glass_aniso_enter", true},
      {"ggx_glass_exit", true}, {"beckmann_glass_enter", true},
      {"thin_glass_transmission", true},
  }};
  constexpr psycles::render::shaders::closure::ClosureTypeMask trans_mask =
      Usage::bit(closure::type_microfacet_ggx_refraction) |
      Usage::bit(closure::type_microfacet_ggx_glass) |
      Usage::bit(closure::type_microfacet_beckmann_glass) |
      Usage::bit(closure::type_thin_glass_transmission);
  constexpr auto trans_fresnel =
      Usage::fresnel_none | Usage::fresnel_dielectric |
      Usage::fresnel_anisotropic;
  ok &= run_rgb_family<RgbFamily::microfacet_transmit_glass>(
      device, stream, table_buf, trans_cases, trans_mask,
      make_usage(trans_mask, trans_fresnel), false, 0x369cf258u);

  constexpr std::array<RgbCaseInfo, 4u> hair_cases{{
      {"hair_reflection", false}, {"hair_transmission", false},
      {"hair_chiang_nocoat", false}, {"hair_chiang_coat", false},
  }};
  constexpr psycles::render::shaders::closure::ClosureTypeMask hair_mask =
      Usage::bit(closure::type_hair_reflection) |
      Usage::bit(closure::type_hair_transmission) |
      Usage::bit(closure::type_hair_chiang);
  ok &= run_rgb_family<RgbFamily::hair>(
      device, stream, table_buf, hair_cases, hair_mask,
      make_usage(hair_mask, 0u), false, 0x48ae159du);

  constexpr std::array<RgbCaseInfo, 1u> mix_cases{{
      {"surface_shader_mixture", false},
  }};
  constexpr psycles::render::shaders::closure::ClosureTypeMask mix_mask =
      Usage::bit(closure::type_diffuse) |
      Usage::bit(closure::type_microfacet_ggx) |
      Usage::bit(closure::type_sheen);
  ok &= run_rgb_family<RgbFamily::mixture>(
      device, stream, table_buf, mix_cases, mix_mask,
      make_usage(mix_mask, Usage::fresnel_dielectric), false, 0x5ad19c73u);

  return ok;
}

// ============================================================================
// Part B: Spectral sample/eval consistency (hero_4 and xyz3)
// ============================================================================
inline constexpr std::array<const char *, 6u> kSpecNames{{
    "ggx_glass_nondisp", "ggx_glass_disp_abbe25", "ggx_thinfilm_dielectric",
    "ggx_thinfilm_conductor", "beckmann_glass", "thin_glass_transmission",
}};

[[nodiscard]] bool run_part_b(Device &device, Stream &stream,
                              const Buffer<float> &table_buf,
                              std::string_view backend) {
  const c::ShaderColorSpace cs{};
  b::SpectrumCache spec_cache{device, stream, cs};
  constexpr std::uint32_t samples_per_case = 256u;
  constexpr psycles::render::shaders::closure::ClosureTypeMask spec_mask =
      Usage::bit(closure::type_microfacet_ggx) |
      Usage::bit(closure::type_microfacet_ggx_glass) |
      Usage::bit(closure::type_microfacet_beckmann_glass) |
      Usage::bit(closure::type_thin_glass_transmission);
  constexpr Usage spec_usage = make_usage(
      spec_mask, Usage::fresnel_none | Usage::fresnel_dielectric |
                     Usage::fresnel_conductor |
                     Usage::fresnel_generalized_schlick |
                     Usage::fresnel_anisotropic);

  bool ok = true;
  std::cout << "Part B: Spectral BSDF sample/eval consistency on " << backend
            << '\n';
  for (const auto kind_name : {"hero_4", "xyz3"}) {
    const auto spec_inst =
        b::SpectrumRegistry::instance().create(spec_cache, {.plugin_name = kind_name});
    const std::uint32_t dim = spec_inst->dimension();

    for (const bool dispersive : {false, true}) {
      Kernel1D<Buffer<float>, std::uint32_t, Buffer<std::uint32_t>,
               Buffer<std::uint32_t>, Buffer<float>>
          kernel = [&spec_inst, dispersive, dim, spec_usage](
                       BufferFloat table, UInt spc, BufferUInt checked_counts,
                       BufferUInt fail_counts, BufferFloat max_errs) noexcept {
            const UInt tid = dispatch_x();
            const UInt cid = tid / spc;
            const UInt sid = tid % spc;
            UInt rng = 0x51a9c3d7u ^ (cid * 0x9e3779b9u) ^
                       (sid * 0x85ebca6bu);
            static_cast<void>(pcg_next(rng));

            const Float3 N = normalize(make_float3(0.2f, -0.3f, 1.0f));
            const auto basis = mapping::make_orthonormals_tangent(
                N, normalize(make_float3(0.9f, 0.2f, -0.1f)));
            const Float cos_i = 0.15f + 0.80f * rand_float(rng);
            const Float sin_i = sqrt(max(1.0f - cos_i * cos_i, 0.0f));
            const Float phi_i = two_pi * rand_float(rng);
            const Float3 wi =
                sin_i * (cos(phi_i) * basis.tangent +
                         sin(phi_i) * basis.bitangent) +
                cos_i * N;
            const Float3 u =
                make_float3(rand_float(rng), rand_float(rng), rand_float(rng));
            const auto swl = spec_inst->sample_wavelengths(rand_float(rng));

            const TableKernelGlobals kg{table, spec_usage, true,
                                        spec_inst.get(), dispersive};
            shaders::ClosurePool pool{
                2u, {.spectral_dim = spec_inst->dimension()}};
            auto sd = make_base_sd(&pool, N, wi, basis.tangent, basis.bitangent);
            sd.spectrum = spec_inst.get();
            sd.wavelengths = swl;

            $switch(cid) {
              $case(0u) {
                const auto s = pool.allocate(closure::type_microfacet_ggx_glass,
                                             make_float3(1.0f));
                pool.set_normal(s.index, N);
                pool.set_sample_weight(s.index, 1.0f);
                pool.set_microfacet_param(
                    s.index, {.alpha_x = 0.30f, .alpha_y = 0.30f, .ior = 1.5f,
                              .energy_scale = 1.0f,
                              .fresnel_type = static_cast<std::uint32_t>(
                                  shaders::MicrofacetFresnel::dielectric),
                              .T = basis.tangent});
              };
              $case(1u) {
                const auto s = pool.allocate(closure::type_microfacet_ggx_glass,
                                             make_float3(1.0f));
                pool.set_normal(s.index, N);
                pool.set_sample_weight(s.index, 1.0f);
                pool.set_microfacet_param(
                    s.index, {.alpha_x = 0.25f, .alpha_y = 0.25f, .ior = 1.5f,
                              .energy_scale = 1.0f,
                              .fresnel_type = static_cast<std::uint32_t>(
                                  shaders::MicrofacetFresnel::dielectric),
                              .T = basis.tangent});
              };
              $case(2u) {
                const auto s = pool.allocate(closure::type_microfacet_ggx_glass,
                                             make_float3(1.0f));
                static_cast<void>(pool.allocate_extra(s, 1u));
                pool.set_normal(s.index, N);
                pool.set_sample_weight(s.index, 1.0f);
                pool.set_microfacet_param(
                    s.index, {.alpha_x = 0.28f, .alpha_y = 0.28f, .ior = 1.5f,
                              .energy_scale = 1.0f,
                              .fresnel_type = static_cast<std::uint32_t>(
                                  shaders::MicrofacetFresnel::generalized_schlick),
                              .T = basis.tangent});
                pool.set_generalized_schlick(
                    s.index, {.thin_film = {.thickness = 350.0f, .ior = 1.38f},
                              .reflection_tint = make_float3(1.0f),
                              .transmission_tint = make_float3(1.0f),
                              .f0 = make_float3(0.04f),
                              .f90 = make_float3(1.0f),
                              .exponent = -1.0f});
              };
              $case(3u) {
                const auto s = pool.allocate(closure::type_microfacet_ggx,
                                             make_float3(1.0f));
                static_cast<void>(pool.allocate_extra(s, 1u));
                pool.set_normal(s.index, N);
                pool.set_sample_weight(s.index, 1.0f);
                pool.set_microfacet_param(
                    s.index, {.alpha_x = 0.22f, .alpha_y = 0.45f, .ior = 1.5f,
                              .energy_scale = 1.0f,
                              .fresnel_type = static_cast<std::uint32_t>(
                                  shaders::MicrofacetFresnel::conductor),
                              .T = basis.tangent});
                pool.set_fresnel_conductor(
                    s.index, {.thin_film = {.thickness = 400.0f, .ior = 1.45f},
                              .ior = make_float3(0.28f, 0.92f, 1.45f),
                              .extinction = make_float3(3.1f, 2.2f, 1.7f)});
              };
              $case(4u) {
                const auto s = pool.allocate(
                    closure::type_microfacet_beckmann_glass, make_float3(1.0f));
                pool.set_normal(s.index, N);
                pool.set_sample_weight(s.index, 1.0f);
                pool.set_microfacet_param(
                    s.index, {.alpha_x = 0.35f, .alpha_y = 0.35f, .ior = 1.5f,
                              .energy_scale = 1.0f,
                              .fresnel_type = static_cast<std::uint32_t>(
                                  shaders::MicrofacetFresnel::dielectric),
                              .T = basis.tangent});
              };
              $case(5u) {
                const auto s = pool.allocate(
                    closure::type_thin_glass_transmission, make_float3(1.0f));
                pool.set_normal(s.index, -N);
                pool.set_sample_weight(s.index, 1.0f);
                pool.set_microfacet_param(
                    s.index, {.alpha_x = 0.30f, .alpha_y = 0.30f, .ior = 1.0f,
                              .energy_scale = 1.0f,
                              .fresnel_type = static_cast<std::uint32_t>(
                                  shaders::MicrofacetFresnel::none),
                              .T = basis.tangent});
              };
            };

            $if((cid == 1u) == dispersive) {
              const auto s = bsdf::bsdf_sample_spectral(
                  kg, sd, 0u, u, *spec_inst, swl, spec_mask);
              Bool failed = luisa::compute::dsl::isnan(s.pdf) | luisa::compute::dsl::isinf(s.pdf) | (s.pdf < -1.0e-7f);
              Float err = 0.0f;
              for (std::uint32_t k = 0u; k < dim; ++k) {
                const Float v = s.value.lane(k);
                failed |= luisa::compute::dsl::isnan(v) | luisa::compute::dsl::isinf(v) | (v < -1.0e-7f);
              }
              $if((s.label != closure::label_none) & (s.pdf > 0.0f) &
                  ((s.label & closure::label_singular) == 0u) &
                  (abs(dot(N, s.wo)) > 2.0e-3f)) {
                checked_counts.atomic(cid).fetch_add(1u);
                const auto ev = bsdf::bsdf_eval_spectral(
                    kg, sd, 0u, s.wo, *spec_inst, swl, spec_mask);
                failed |= luisa::compute::dsl::isnan(ev.pdf) | luisa::compute::dsl::isinf(ev.pdf) | (ev.pdf < -1.0e-7f);
                err = max(err, rel_diff(s.pdf, ev.pdf));
                const Float hero_scale = select(1.0f, static_cast<float>(dim),
                                                s.terminated_secondary);
                for (std::uint32_t k = 0u; k < dim; ++k) {
                  const Float sv = s.value.lane(k);
                  const Float ev_v = ev.value.lane(k);
                  failed |= luisa::compute::dsl::isnan(ev_v) | luisa::compute::dsl::isinf(ev_v) | (ev_v < -1.0e-7f);
                  if (k == 0u) {
                    // Pre-bounce bsdf_eval_spectral scales the hero lane by dim
                    // when secondary wavelengths are terminated on refraction.
                    err = max(err, rel_diff(sv * hero_scale, ev_v));
                  } else {
                    $if(!s.terminated_secondary) {
                      err = max(err, rel_diff(sv, ev_v));
                    }
                    $else {
                      failed |= (abs(sv) > 1.0e-6f) | (abs(ev_v) > 1.0e-6f);
                    };
                  }
                }
                failed |= (err > 5.0e-3f);
              };
              max_errs.atomic(cid).fetch_max(err);
              $if(failed) { fail_counts.atomic(cid).fetch_add(1u); };
            };
          };

      auto checked_buf = device.create_buffer<std::uint32_t>(6u);
      auto fail_buf = device.create_buffer<std::uint32_t>(6u);
      auto err_buf = device.create_buffer<float>(6u);
      std::array<std::uint32_t, 6u> zeros_u{};
      std::array<float, 6u> zeros_f{};
      std::array<std::uint32_t, 6u> checked{};
      std::array<std::uint32_t, 6u> fails{};
      std::array<float, 6u> errs{};

      const auto shader = device.compile(
          kernel, ShaderOption{.enable_cache = false, .enable_fast_math = true});
      stream << checked_buf.copy_from(zeros_u.data())
             << fail_buf.copy_from(zeros_u.data())
             << err_buf.copy_from(zeros_f.data())
             << shader(table_buf, samples_per_case, checked_buf, fail_buf,
                       err_buf)
                    .dispatch(6u * samples_per_case)
             << checked_buf.copy_to(checked.data())
             << fail_buf.copy_to(fails.data()) << err_buf.copy_to(errs.data())
             << synchronize();

      for (std::uint32_t cid = 0u; cid < 6u; ++cid) {
        if ((cid == 1u) != dispersive) {
          continue;
        }
        const bool pass = fails[cid] == 0u && checked[cid] >= 64u;
        if (!pass) {
          ok = false;
        }
        std::cout << (pass ? "  [PASS] " : "  [FAIL] ") << std::left
                  << std::setw(28) << kSpecNames[cid] << " (" << kind_name
                  << ")" << std::right << " checked=" << checked[cid] << "/"
                  << samples_per_case << " fails=" << fails[cid]
                  << " max_err=" << std::scientific << std::setprecision(2)
                  << errs[cid] << '\n';
      }
    }
  }
  return ok;
}

// ============================================================================
// Part C: Monte Carlo directional albedo bounds & Huang Hair MC consistency
// ============================================================================
struct AlbedoCaseDesc {
  std::uint32_t id;
  const char *name;
  bool energy_preserving;
  float tol;
};

inline constexpr std::array<AlbedoCaseDesc, 16u> kAlbedoCases{{
    {0u, "diffuse", true, 0.035f},
    {1u, "translucent", true, 0.035f},
    {2u, "oren_nayar_0.7", true, 0.045f},
    {3u, "rough_translucent_0.7", true, 0.045f},
    {4u, "multi_ggx_refl", true, 0.05f},
    {5u, "multi_ggx_glass", true, 0.06f},
    {6u, "hair_chiang_white", true, 0.05f},
    {7u, "hair_huang_white", true, 0.05f},
    {8u, "single_ggx_refl", false, 0.03f},
    {9u, "single_beckmann_refl", false, 0.03f},
    {10u, "ashikhmin_shirley", false, 0.03f},
    {11u, "sheen_microfiber", false, 0.03f},
    {12u, "diffuse_toon", false, 0.03f},
    {13u, "glossy_toon", false, 0.03f},
    {14u, "hair_reflection", false, 0.03f},
    {15u, "hair_transmission", false, 0.03f},
}};
inline constexpr std::array<float, 3u> kAlbedoCosines{{0.95f, 0.60f, 0.25f}};

[[nodiscard]] bool run_part_c(Device &device, Stream &stream,
                              const Buffer<float> &table_buf,
                              std::string_view backend) {
  constexpr psycles::render::shaders::closure::ClosureTypeMask alb_mask =
      Usage::bit(closure::type_diffuse) | Usage::bit(closure::type_translucent) |
      Usage::bit(closure::type_oren_nayar) |
      Usage::bit(closure::type_rough_translucent) |
      Usage::bit(closure::type_microfacet_ggx) |
      Usage::bit(closure::type_microfacet_ggx_glass) |
      Usage::bit(closure::type_microfacet_beckmann) |
      Usage::bit(closure::type_ashikhmin_shirley) |
      Usage::bit(closure::type_sheen) |
      Usage::bit(closure::type_diffuse_toon) |
      Usage::bit(closure::type_glossy_toon) |
      Usage::bit(closure::type_hair_reflection) |
      Usage::bit(closure::type_hair_transmission) |
      Usage::bit(closure::type_hair_chiang);
  constexpr Usage alb_usage = make_usage(
      alb_mask, Usage::fresnel_none | Usage::fresnel_dielectric |
                    Usage::fresnel_anisotropic);

  const std::uint32_t samples_per_eval = (backend == "fallback") ? 2048u : 4096u;
  constexpr std::uint32_t total_slots = 16u * 3u;
  auto sum_buf = device.create_buffer<float>(total_slots * 3u);
  std::vector<float> zeros(total_slots * 3u, 0.0f);
  std::vector<float> sums(total_slots * 3u);

  Kernel1D<Buffer<float>, std::uint32_t, Buffer<float>> alb_kernel =
      [alb_usage](BufferFloat table, UInt spc, BufferFloat albedo_sums) noexcept {
        const UInt tid = dispatch_x();
        const UInt slot = tid / spc;
        const UInt sid = tid % spc;
        const UInt cid = slot / 3u;
        const UInt aid = slot % 3u;
        UInt rng = 0x3f2a1b4cu ^ (slot * 0x9e3779b9u) ^
                   (sid * 0x85ebca6bu + 0x27d4eb2du);
        static_cast<void>(pcg_next(rng));
        const Float3 u =
            make_float3(rand_float(rng), rand_float(rng), rand_float(rng));

        const Float3 N = normalize(make_float3(0.2f, -0.3f, 1.0f));
        const auto basis = mapping::make_orthonormals_tangent(
            N, normalize(make_float3(0.9f, 0.2f, -0.1f)));
        Float cos_i = 0.95f;
        $if(aid == 1u) { cos_i = 0.60f; }
        $elif(aid == 2u) { cos_i = 0.25f; };
        const Float3 wi =
            sqrt(max(1.0f - cos_i * cos_i, 0.0f)) * basis.tangent + cos_i * N;

        const TableKernelGlobals kg{table, alb_usage, false};
        shaders::ClosurePool pool{2u};
        auto sd = make_base_sd(&pool, N, wi, basis.tangent, basis.bitangent, rng);
        Float3 weight = make_float3(1.0f);
        Bool is_huang = false;
        Float3 contrib = make_float3(0.0f);

        $switch(cid) {
          $case(0u) {
            const auto s = pool.allocate(closure::type_diffuse, make_float3(1.0f));
            pool.set_normal(s.index, N);
            pool.set_sample_weight(s.index, 1.0f);
          };
          $case(1u) {
            const auto s = pool.allocate(closure::type_translucent, make_float3(1.0f));
            pool.set_normal(s.index, N);
            pool.set_sample_weight(s.index, 1.0f);
          };
          $case(2u) {
            const auto s = pool.allocate(closure::type_oren_nayar, make_float3(1.0f));
            pool.set_normal(s.index, N);
            pool.set_sample_weight(s.index, 1.0f);
            pool.set_oren_nayar_param(
                s.index, shaders::closure::oren_nayar_param(make_float3(1.0f), dot(N, wi), 0.70f));
          };
          $case(3u) {
            const auto s = pool.allocate(closure::type_rough_translucent, make_float3(1.0f));
            pool.set_normal(s.index, -N);
            pool.set_sample_weight(s.index, 1.0f);
            pool.set_oren_nayar_param(
                s.index, shaders::closure::oren_nayar_param(make_float3(1.0f), dot(N, wi), 0.70f));
          };
          $case(4u) {
            constexpr float alpha = 0.36f;
            const Float e = table_detail::sample_lut_2d(
                kg, sqrt(alpha), dot(wi, N), UInt{tables::ggx_e_offset}, 32u, 32u);
            const auto s = pool.allocate(closure::type_microfacet_ggx, make_float3(1.0f));
            pool.set_normal(s.index, N);
            pool.set_sample_weight(s.index, 1.0f);
            pool.set_microfacet_param(
                s.index, {.alpha_x = alpha, .alpha_y = alpha, .ior = 1.5f,
                          .energy_scale = 1.0f + (1.0f - e) / max(e, 1.0e-5f),
                          .fresnel_type = static_cast<std::uint32_t>(
                              shaders::MicrofacetFresnel::none),
                          .T = basis.tangent});
          };
          $case(5u) {
            constexpr float alpha = 0.36f;
            constexpr float ior = 1.5f;
            const Float z = sqrt(abs((ior - 1.0f) / (ior + 1.0f)));
            const Float e = table_detail::sample_lut_3d(
                kg, sqrt(alpha), dot(wi, N), z, UInt{tables::ggx_glass_e_offset},
                16u, 16u, 16u);
            const auto s = pool.allocate(closure::type_microfacet_ggx_glass, make_float3(1.0f));
            pool.set_normal(s.index, N);
            pool.set_sample_weight(s.index, 1.0f);
            pool.set_microfacet_param(
                s.index, {.alpha_x = alpha, .alpha_y = alpha, .ior = ior,
                          .energy_scale = 1.0f + (1.0f - e) / max(e, 1.0e-5f),
                          .fresnel_type = static_cast<std::uint32_t>(
                              shaders::MicrofacetFresnel::dielectric),
                          .T = basis.tangent});
          };
          $case(6u) {
            sd.type = shaders::primitive_curve;
            sd.dPdu = basis.tangent;
            const auto s = pool.allocate(closure::type_hair_chiang, make_float3(1.0f));
            pool.set_normal(s.index, N);
            pool.set_sample_weight(s.index, 1.0f);
            pool.set_chiang_hair_param(s.index,
                                       {.sigma = make_float3(0.0f), .v = 0.25f,
                                        .s = 0.35f, .alpha = 0.035f,
                                        .eta = 1.55f, .m0_roughness = 0.25f,
                                        .h = 0.3f});
          };
          $case(7u) {
            is_huang = true;
            const Float3 hy = basis.tangent;
            const Float3 hz = normalize(wi - hy * dot(wi, hy));
            const Float3 hx = cross(hy, hz);
            const shaders::HuangHairClosure hc{
                .common = {.weight = make_float3(1.0f),
                           .type = closure::type_hair_huang,
                           .sample_weight = 1.0f,
                           .N = hx},
                .param = {.sigma = make_float3(0.0f), .roughness = 0.40f,
                          .tilt = 0.05f, .eta = 1.55f, .aspect_ratio = 1.0f,
                          .h = 0.0f},
                .extra = {.R = 1.0f, .TT = 1.0f, .TRT = 1.0f, .Y = hy, .Z = hz,
                          .wi = make_float3(0.0f, dot(wi, hy), dot(wi, hz)),
                          .radius = 0.5f, .e2 = 0.0f, .pixel_coverage = 1.0f}};
            const auto s = bsdf::bsdf_hair_huang_sample(kg, hc, sd, u);
            $if((s.label != closure::label_none) & (s.pdf > 0.0f)) {
              contrib = s.value / s.pdf;
            };
          };
          $case(8u) {
            const auto s = pool.allocate(closure::type_microfacet_ggx, make_float3(1.0f));
            pool.set_normal(s.index, N);
            pool.set_sample_weight(s.index, 1.0f);
            pool.set_microfacet_param(
                s.index, {.alpha_x = 0.45f, .alpha_y = 0.45f, .ior = 1.5f,
                          .energy_scale = 1.0f,
                          .fresnel_type = static_cast<std::uint32_t>(
                              shaders::MicrofacetFresnel::none),
                          .T = basis.tangent});
          };
          $case(9u) {
            const auto s = pool.allocate(closure::type_microfacet_beckmann, make_float3(1.0f));
            pool.set_normal(s.index, N);
            pool.set_sample_weight(s.index, 1.0f);
            pool.set_microfacet_param(
                s.index, {.alpha_x = 0.45f, .alpha_y = 0.45f, .ior = 1.0f,
                          .energy_scale = 1.0f,
                          .fresnel_type = static_cast<std::uint32_t>(
                              shaders::MicrofacetFresnel::none),
                          .T = basis.tangent});
          };
          $case(10u) {
            const auto s = pool.allocate(closure::type_ashikhmin_shirley, make_float3(1.0f));
            pool.set_normal(s.index, N);
            pool.set_sample_weight(s.index, 1.0f);
            pool.set_microfacet_param(
                s.index, {.alpha_x = 0.35f, .alpha_y = 0.55f, .ior = 1.0f,
                          .energy_scale = 1.0f,
                          .fresnel_type = static_cast<std::uint32_t>(
                              shaders::MicrofacetFresnel::none),
                          .T = basis.tangent});
          };
          $case(11u) {
            const auto alb = table_detail::sample_lut_2d(
                kg, dot(N, wi), 0.5f,
                UInt{tables::sheen_ltc_offset + 2u * 32u * 32u}, 32u, 32u);
            weight = make_float3(alb);
            setup_sheen(kg, pool, N, wi, 0.5f, alb, alb);
          };
          $case(12u) {
            const auto s = pool.allocate(closure::type_diffuse_toon, make_float3(1.0f));
            pool.set_normal(s.index, N);
            pool.set_sample_weight(s.index, 1.0f);
            pool.set_toon_param(
                s.index, {.size = 0.55f * half_pi, .smooth = 0.25f * half_pi});
          };
          $case(13u) {
            const auto s = pool.allocate(closure::type_glossy_toon, make_float3(1.0f));
            pool.set_normal(s.index, N);
            pool.set_sample_weight(s.index, 1.0f);
            pool.set_toon_param(
                s.index, {.size = 0.50f * half_pi, .smooth = 0.20f * half_pi});
          };
          $case(14u) {
            sd.wi = N;
            sd.type = shaders::primitive_curve;
            const auto s = pool.allocate(closure::type_hair_reflection, make_float3(1.0f));
            pool.set_normal(s.index, N);
            pool.set_sample_weight(s.index, 1.0f);
            pool.set_hair_param(s.index, {.T = basis.tangent, .roughness1 = 0.30f,
                                          .roughness2 = 0.45f, .offset = 0.0f});
          };
          $case(15u) {
            sd.wi = N;
            sd.type = shaders::primitive_curve;
            const auto s = pool.allocate(closure::type_hair_transmission, make_float3(1.0f));
            pool.set_normal(s.index, N);
            pool.set_sample_weight(s.index, 1.0f);
            pool.set_hair_param(s.index, {.T = basis.tangent, .roughness1 = 0.30f,
                                          .roughness2 = 0.45f, .offset = -0.1f});
          };
        };

        $if(!is_huang) {
          const auto s = bsdf::bsdf_sample(kg, sd, 0u, u, alb_mask);
          $if((s.label != closure::label_none) & (s.pdf > 0.0f)) {
            contrib = weight * (s.value / s.pdf);
          };
        };

        albedo_sums.atomic(slot * 3u + 0u).fetch_add(contrib.x);
        albedo_sums.atomic(slot * 3u + 1u).fetch_add(contrib.y);
        albedo_sums.atomic(slot * 3u + 2u).fetch_add(contrib.z);
      };

  const auto opt = ShaderOption{.enable_cache = false, .enable_fast_math = true};
  const auto alb_shader = device.compile(alb_kernel, opt);
  stream << sum_buf.copy_from(zeros.data())
         << alb_shader(table_buf, samples_per_eval, sum_buf)
                .dispatch(total_slots * samples_per_eval)
         << sum_buf.copy_to(sums.data()) << synchronize();

  bool ok = true;
  std::cout << "Part C: MC directional albedo bounds on " << backend << '\n';
  for (const auto &tc : kAlbedoCases) {
    bool case_ok = true;
    std::cout << "  ";
    for (std::uint32_t a = 0u; a < 3u; ++a) {
      const std::size_t base = (static_cast<std::size_t>(tc.id) * 3u + a) * 3u;
      const float r = sums[base + 0u] / static_cast<float>(samples_per_eval);
      const float g = sums[base + 1u] / static_cast<float>(samples_per_eval);
      const float bl = sums[base + 2u] / static_cast<float>(samples_per_eval);
      const float mean = (r + g + bl) / 3.0f;
      if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(bl)) {
        case_ok = false;
      } else if (tc.energy_preserving) {
        if (std::abs(r - 1.0f) > tc.tol || std::abs(g - 1.0f) > tc.tol ||
            std::abs(bl - 1.0f) > tc.tol) {
          case_ok = false;
        }
      } else {
        if (r <= 0.0f || g <= 0.0f || bl <= 0.0f || r > 1.0f + tc.tol ||
            g > 1.0f + tc.tol || bl > 1.0f + tc.tol) {
          case_ok = false;
        }
      }
      if (a == 0u) {
        std::cout << (case_ok ? "[PASS] " : "[FAIL] ") << std::left
                  << std::setw(24) << tc.name << std::right << std::fixed
                  << std::setprecision(4);
      }
      std::cout << " cos=" << kAlbedoCosines[a] << ":" << mean;
    }
    if (!case_ok) {
      ok = false;
    }
    std::cout << (tc.energy_preserving ? " [==1]" : " [<=1]") << '\n';
  }

  // Huang Hair MC sample-vs-eval consistency
  const std::uint32_t huang_n = (backend == "fallback") ? 4096u : 8192u;
  const float huang_tol = (backend == "fallback") ? 0.07f : 0.06f;
  constexpr Usage huang_usage =
      make_usage(Usage::bit(closure::type_hair_huang), 0u);
  Kernel1D<Buffer<float>, std::uint32_t, Buffer<float>> huang_kernel =
      [huang_usage](BufferFloat table, UInt, BufferFloat hsums) noexcept {
        const UInt sid = dispatch_x();
        UInt rng = 0x77b139e5u ^ (sid * 0x9e3779b9u + 0x27d4eb2du);
        static_cast<void>(pcg_next(rng));
        const Float3 u =
            make_float3(rand_float(rng), rand_float(rng), rand_float(rng));
        const Float2 u2 = make_float2(rand_float(rng), rand_float(rng));

        const Float3 wi = normalize(make_float3(0.35f, 0.20f, 0.915f));
        const Float3 Y = make_float3(0.0f, 1.0f, 0.0f);
        const Float3 Z = normalize(wi - Y * dot(wi, Y));
        const Float3 N = cross(Y, Z);

        const TableKernelGlobals kg{table, huang_usage, false};
        auto sd_s = make_base_sd(nullptr, N, wi, Y, Z, rng);
        auto sd_e = make_base_sd(nullptr, N, wi, Y, Z, rng ^ 0x55aa55aau);
        const shaders::HuangHairClosure hc{
            .common = {.weight = make_float3(1.0f),
                       .type = closure::type_hair_huang,
                       .sample_weight = 1.0f,
                       .N = N},
            .param = {.sigma = make_float3(0.12f, 0.34f, 0.56f),
                      .roughness = 0.45f, .tilt = 0.05f, .eta = 1.55f,
                      .aspect_ratio = 1.0f, .h = 0.0f},
            .extra = {.R = 0.8f, .TT = 0.9f, .TRT = 0.7f, .Y = Y, .Z = Z,
                      .wi = make_float3(0.0f, dot(wi, Y), dot(wi, Z)),
                      .radius = 0.5f, .e2 = 0.0f, .pixel_coverage = 1.0f}};

        const auto s = bsdf::bsdf_hair_huang_sample(kg, hc, sd_s, u);
        Float3 sv = make_float3(0.0f);
        $if((s.label != closure::label_none) & (s.pdf > 0.0f)) {
          sv = s.value / s.pdf;
        };
        const Float z = 2.0f * u2.x - 1.0f;
        const Float r = sqrt(max(1.0f - z * z, 0.0f));
        const Float phi = two_pi * u2.y;
        const Float3 wo_unif = make_float3(r * cos(phi), r * sin(phi), z);
        const Float3 ev_c =
            bsdf::bsdf_hair_huang_eval(kg, hc, sd_e, wo_unif).value *
            (4.0f * pi);
        hsums.atomic(0u).fetch_add(sv.x);
        hsums.atomic(1u).fetch_add(sv.y);
        hsums.atomic(2u).fetch_add(sv.z);
        hsums.atomic(3u).fetch_add(ev_c.x);
        hsums.atomic(4u).fetch_add(ev_c.y);
        hsums.atomic(5u).fetch_add(ev_c.z);
      };

  auto hsum_buf = device.create_buffer<float>(6u);
  std::array<float, 6u> hzeros{};
  std::array<float, 6u> hsums{};
  const auto huang_shader = device.compile(huang_kernel, opt);
  stream << hsum_buf.copy_from(hzeros.data())
         << huang_shader(table_buf, huang_n, hsum_buf).dispatch(huang_n)
         << hsum_buf.copy_to(hsums.data()) << synchronize();
  bool huang_ok = true;
  for (std::size_t ch = 0u; ch < 3u; ++ch) {
    const float es = hsums[ch] / static_cast<float>(huang_n);
    const float ee = hsums[ch + 3u] / static_cast<float>(huang_n);
    if (!std::isfinite(es) || !std::isfinite(ee) || es < 0.0f || ee < 0.0f ||
        es > 1.0f || ee > 1.0f || std::abs(es - ee) > huang_tol) {
      huang_ok = false;
    }
  }
  if (!huang_ok) {
    ok = false;
  }
  std::cout << (huang_ok ? "  [PASS] " : "  [FAIL] ")
            << "huang_hair_mc_consistency sample=(" << hsums[0] / huang_n << ","
            << hsums[1] / huang_n << "," << hsums[2] / huang_n << ") eval=("
            << hsums[3] / huang_n << "," << hsums[4] / huang_n << ","
            << hsums[5] / huang_n << ")\n";
  return ok;
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::string_view backend{argc > 1 ? argv[1] : "fallback"};
    Context context{argv[0]};
    auto device = context.create_device(backend);
    auto stream = device.create_stream();
    const auto table_values =
        table_detail::make_bsdf_lut(c::ShaderColorSpace{});
    auto table_buf = device.create_buffer<float>(table_values.size());
    stream << table_buf.copy_from(table_values.data()) << synchronize();

    const bool ok_a = run_part_a(device, stream, table_buf, backend);
    const bool ok_b = run_part_b(device, stream, table_buf, backend);
    const bool ok_c = run_part_c(device, stream, table_buf, backend);
    return (ok_a && ok_b && ok_c) ? EXIT_SUCCESS : EXIT_FAILURE;
  } catch (const std::exception &e) {
    std::cerr << "Exception in test_luisa_cycles_svm_bsdf_invariants: "
              << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
