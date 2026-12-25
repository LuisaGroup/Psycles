#include <psycles/render/shaders/closures/oren_nayar.h>
// SPDX-License-Identifier: Apache-2.0
// Chi-squared sampling-vs-PDF goodness-of-fit and PDF normalization tests
// across all continuous Cycles SVM BSDFs and multi-closure mixtures.
// Split into tight per-family kernels with minimal ClosureTypeMask/ClosureUsage
// so fallback/vk/cuda compile only the active closures per kernel.

#include <psycles/scene/scene.h>
#include <psycles/render/shaders/closures/bsdf_tables.h>
#include <psycles/render/shaders/closures/closure.h>
#include <psycles/core/device/directions.h>
#include <psycles/render/shaders/context/shader.h>

#include "../src/render/integrators/transport/surface/bsdf.h"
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
namespace closure = psycles::render::shaders::closure;
namespace bsdf = psycles::render::bsdf;
namespace mapping = psycles::core::sampling;
namespace shaders = psycles::render::shaders;
namespace tables = psycles::render::shaders::closure::bsdf_lut;
namespace table_detail = psycles::render::detail;
using Usage = psycles::compiler::svm::ClosureUsage;

inline constexpr float half_pi = 1.57079632679489661923f;
inline constexpr float two_pi = 6.28318530717958647692f;
inline constexpr std::uint32_t sample_count = 65536u;

class TableKernelGlobals final
    : public psycles::test_support::DefaultKernelGlobals {
private:
  const BufferFloat *_table;
  Usage _usage;
  bool _thin_film;

public:
  TableKernelGlobals(const BufferFloat &table, Usage usage,
                     bool thin_film = false) noexcept
      : _table{&table}, _usage{usage}, _thin_film{thin_film} {}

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
};

enum class Domain : std::uint8_t {
  upper,
  lower,
  sphere,
};

enum class Family : std::uint8_t {
  simple_sheen_toon = 0u,
  microfacet_ashikhmin,
  hair,
  mixture,
};

enum CaseId : std::uint32_t {
  // Family: simple_sheen_toon
  case_diffuse = 0u,
  case_translucent,
  case_oren_nayar,
  case_rough_translucent,
  case_sheen_microfiber,
  case_ashikhmin_velvet,
  case_diffuse_toon,
  case_glossy_toon,
  // Family: microfacet_ashikhmin
  case_ggx_reflect_iso,
  case_ggx_reflect_aniso_conductor,
  case_ggx_refract_enter,
  case_ggx_refract_exit,
  case_ggx_glass_iso_enter,
  case_ggx_glass_aniso_exit,
  case_beckmann_reflect_iso,
  case_beckmann_reflect_aniso,
  case_beckmann_glass_enter,
  case_thin_glass_transmission,
  case_ashikhmin_shirley_iso,
  case_ashikhmin_shirley_aniso,
  // Family: hair
  case_hair_reflection,
  case_hair_transmission,
  case_principled_hair_chiang,
  // Family: mixture
  case_surface_shader_mixture,
  case_count
};

struct CaseDesc {
  CaseId id;
  Family family;
  const char *name;
  Domain domain;
  bool expect_unit_integral;
};

inline constexpr std::array<CaseDesc, case_count> kCases{{
    {case_diffuse, Family::simple_sheen_toon, "diffuse", Domain::upper, true},
    {case_translucent, Family::simple_sheen_toon, "translucent", Domain::lower, true},
    {case_oren_nayar, Family::simple_sheen_toon, "oren_nayar", Domain::upper, true},
    {case_rough_translucent, Family::simple_sheen_toon, "rough_translucent", Domain::lower, true},
    {case_sheen_microfiber, Family::simple_sheen_toon, "sheen_microfiber", Domain::upper, true},
    {case_ashikhmin_velvet, Family::simple_sheen_toon, "ashikhmin_velvet", Domain::upper, true},
    {case_diffuse_toon, Family::simple_sheen_toon, "diffuse_toon", Domain::upper, true},
    {case_glossy_toon, Family::simple_sheen_toon, "glossy_toon", Domain::upper, false},
    {case_ggx_reflect_iso, Family::microfacet_ashikhmin, "ggx_reflect_iso", Domain::upper, false},
    {case_ggx_reflect_aniso_conductor, Family::microfacet_ashikhmin, "ggx_reflect_aniso_conductor", Domain::upper, false},
    {case_ggx_refract_enter, Family::microfacet_ashikhmin, "ggx_refract_enter", Domain::lower, false},
    {case_ggx_refract_exit, Family::microfacet_ashikhmin, "ggx_refract_exit", Domain::lower, false},
    {case_ggx_glass_iso_enter, Family::microfacet_ashikhmin, "ggx_glass_iso_enter", Domain::sphere, false},
    {case_ggx_glass_aniso_exit, Family::microfacet_ashikhmin, "ggx_glass_aniso_exit", Domain::sphere, false},
    {case_beckmann_reflect_iso, Family::microfacet_ashikhmin, "beckmann_reflect_iso", Domain::upper, false},
    {case_beckmann_reflect_aniso, Family::microfacet_ashikhmin, "beckmann_reflect_aniso", Domain::upper, false},
    {case_beckmann_glass_enter, Family::microfacet_ashikhmin, "beckmann_glass_enter", Domain::sphere, false},
    {case_thin_glass_transmission, Family::microfacet_ashikhmin, "thin_glass_transmission", Domain::lower, false},
    {case_ashikhmin_shirley_iso, Family::microfacet_ashikhmin, "ashikhmin_shirley_iso", Domain::upper, false},
    {case_ashikhmin_shirley_aniso, Family::microfacet_ashikhmin, "ashikhmin_shirley_aniso", Domain::upper, false},
    {case_hair_reflection, Family::hair, "hair_reflection", Domain::upper, true},
    {case_hair_transmission, Family::hair, "hair_transmission", Domain::lower, true},
    {case_principled_hair_chiang, Family::hair, "principled_hair_chiang", Domain::sphere, true},
    {case_surface_shader_mixture, Family::mixture, "surface_shader_mixture", Domain::upper, false},
}};

constexpr Usage make_usage(psycles::render::shaders::closure::ClosureTypeMask mask,
                           std::uint32_t fresnel_mask) noexcept {
  Usage u = Usage::none();
  u.surface_closure_mask = mask;
  u.microfacet_fresnel_mask = fresnel_mask;
  return u;
}

inline constexpr psycles::render::shaders::closure::ClosureTypeMask kSimpleMask =
    Usage::bit(closure::type_diffuse) |
    Usage::bit(closure::type_translucent) |
    Usage::bit(closure::type_oren_nayar) |
    Usage::bit(closure::type_rough_translucent) |
    Usage::bit(closure::type_sheen) |
    Usage::bit(closure::type_ashikhmin_velvet) |
    Usage::bit(closure::type_diffuse_toon) |
    Usage::bit(closure::type_glossy_toon);
inline constexpr Usage kSimpleUsage = make_usage(kSimpleMask, 0u);

inline constexpr psycles::render::shaders::closure::ClosureTypeMask kMicrofacetMask =
    Usage::bit(closure::type_microfacet_ggx) |
    Usage::bit(closure::type_microfacet_ggx_refraction) |
    Usage::bit(closure::type_microfacet_ggx_glass) |
    Usage::bit(closure::type_microfacet_beckmann) |
    Usage::bit(closure::type_microfacet_beckmann_glass) |
    Usage::bit(closure::type_thin_glass_transmission) |
    Usage::bit(closure::type_ashikhmin_shirley);
inline constexpr Usage kMicrofacetUsage = make_usage(
    kMicrofacetMask, Usage::fresnel_none | Usage::fresnel_dielectric |
                         Usage::fresnel_conductor | Usage::fresnel_anisotropic);

inline constexpr psycles::render::shaders::closure::ClosureTypeMask kHairMask =
    Usage::bit(closure::type_hair_reflection) |
    Usage::bit(closure::type_hair_transmission) |
    Usage::bit(closure::type_hair_chiang);
inline constexpr Usage kHairUsage = make_usage(kHairMask, 0u);

inline constexpr psycles::render::shaders::closure::ClosureTypeMask kMixMask =
    Usage::bit(closure::type_diffuse) |
    Usage::bit(closure::type_microfacet_ggx) |
    Usage::bit(closure::type_sheen);
inline constexpr Usage kMixUsage = make_usage(kMixMask, Usage::fresnel_dielectric);

[[nodiscard]] shaders::ShaderData
make_base_sd(shaders::ClosurePool *pool, Expr<luisa::float3> normal,
             Expr<luisa::float3> wi, Expr<luisa::float3> dpdu,
             Expr<luisa::float3> dpdv) noexcept {
  const auto identity = make_float4x4(1.0f);
  return {make_float3(0.0f), normal, normal, wi,
          shaders::primitive_triangle, 0u, 0u, 0u,
          shaders::primitive_none, 0.0f, 0.0f, 0u, 0.0f, 1.0f,
          0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
          dpdu, dpdv, identity, identity, 0x12345678u, pool};
}

void setup_sheen_closure(const TableKernelGlobals &kg,
                         shaders::ClosurePool &pool,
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

template <Family Fam>
void populate_family(Expr<std::uint32_t> case_id, const TableKernelGlobals &kg,
                     shaders::ClosurePool &pool,
                     shaders::ShaderData &sd, Float3 &frame_T,
                     Float3 &frame_B, Float3 &frame_N) noexcept {
  const auto base_N = normalize(make_float3(0.2f, -0.3f, 1.0f));
  const auto basis = mapping::make_orthonormals_tangent(
      base_N, normalize(make_float3(0.9f, 0.2f, -0.1f)));
  frame_N = base_N;
  frame_T = basis.tangent;
  frame_B = basis.bitangent;
  const auto oblique_wi =
      normalize(0.55f * basis.tangent + 0.52f * basis.bitangent + 0.65f * base_N);
  const auto grazing_wi =
      normalize(0.80f * basis.tangent + 0.42f * basis.bitangent + 0.43f * base_N);
  sd = make_base_sd(&pool, base_N, oblique_wi, basis.tangent, basis.bitangent);

  if constexpr (Fam == Family::simple_sheen_toon) {
    $switch(case_id) {
      $case(static_cast<std::uint32_t>(case_diffuse)) {
        const auto s = pool.allocate(closure::type_diffuse, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
      };
      $case(static_cast<std::uint32_t>(case_translucent)) {
        const auto s = pool.allocate(closure::type_translucent, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
      };
      $case(static_cast<std::uint32_t>(case_oren_nayar)) {
        const auto s = pool.allocate(closure::type_oren_nayar, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_oren_nayar_param(
            s.index, shaders::closure::oren_nayar_param(make_float3(0.8f, 0.6f, 0.4f),
                                              dot(base_N, sd.wi), 0.7f));
      };
      $case(static_cast<std::uint32_t>(case_rough_translucent)) {
        const auto s = pool.allocate(closure::type_rough_translucent, make_float3(1.0f));
        pool.set_normal(s.index, -base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_oren_nayar_param(
            s.index, shaders::closure::oren_nayar_param(make_float3(0.7f, 0.5f, 0.3f),
                                              dot(base_N, sd.wi), 0.65f));
      };
      $case(static_cast<std::uint32_t>(case_sheen_microfiber)) {
        setup_sheen_closure(kg, pool, base_N, sd.wi, 0.5f, 1.0f, 1.0f);
      };
      $case(static_cast<std::uint32_t>(case_ashikhmin_velvet)) {
        const auto s = pool.allocate(closure::type_ashikhmin_velvet, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        constexpr float sigma = 0.65f;
        pool.set_velvet_param(
            s.index, {.sigma = sigma, .invsigma2 = 1.0f / (sigma * sigma)});
      };
      $case(static_cast<std::uint32_t>(case_diffuse_toon)) {
        const auto s = pool.allocate(closure::type_diffuse_toon, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_toon_param(
            s.index, {.size = 0.35f * half_pi,
                      .smooth = (2.0f / 3.0f - 0.35f) * half_pi});
      };
      $case(static_cast<std::uint32_t>(case_glossy_toon)) {
        sd.wi = grazing_wi;
        const auto s = pool.allocate(closure::type_glossy_toon, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_toon_param(
            s.index, {.size = 0.50f * half_pi, .smooth = 0.20f * half_pi});
      };
    };
  } else if constexpr (Fam == Family::microfacet_ashikhmin) {
    $switch(case_id) {
      $case(static_cast<std::uint32_t>(case_ggx_reflect_iso)) {
        const auto s = pool.allocate(closure::type_microfacet_ggx, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.35f, .alpha_y = 0.35f, .ior = 1.5f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::dielectric),
                      .T = basis.tangent});
      };
      $case(static_cast<std::uint32_t>(case_ggx_reflect_aniso_conductor)) {
        const auto s = pool.allocate(closure::type_microfacet_ggx, make_float3(1.0f));
        static_cast<void>(pool.allocate_extra(s, 1u));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.25f, .alpha_y = 0.60f, .ior = 1.5f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::conductor),
                      .T = basis.tangent});
        pool.set_fresnel_conductor(
            s.index, {.thin_film = {.thickness = 0.0f, .ior = 1.3f},
                      .ior = make_float3(0.3f, 0.8f, 1.2f),
                      .extinction = make_float3(3.0f, 2.0f, 1.5f)});
      };
      $case(static_cast<std::uint32_t>(case_ggx_refract_enter)) {
        const auto s = pool.allocate(closure::type_microfacet_ggx_refraction, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.35f, .alpha_y = 0.35f, .ior = 1.5f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::dielectric),
                      .T = basis.tangent});
      };
      $case(static_cast<std::uint32_t>(case_ggx_refract_exit)) {
        const auto s = pool.allocate(closure::type_microfacet_ggx_refraction, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.40f, .alpha_y = 0.40f, .ior = 1.0f / 1.5f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::dielectric),
                      .T = basis.tangent});
      };
      $case(static_cast<std::uint32_t>(case_ggx_glass_iso_enter)) {
        const auto s = pool.allocate(closure::type_microfacet_ggx_glass, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.35f, .alpha_y = 0.35f, .ior = 1.5f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::dielectric),
                      .T = basis.tangent});
      };
      $case(static_cast<std::uint32_t>(case_ggx_glass_aniso_exit)) {
        const auto s = pool.allocate(closure::type_microfacet_ggx_glass, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.30f, .alpha_y = 0.55f, .ior = 1.0f / 1.5f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::dielectric),
                      .T = basis.tangent});
      };
      $case(static_cast<std::uint32_t>(case_beckmann_reflect_iso)) {
        const auto s = pool.allocate(closure::type_microfacet_beckmann, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.35f, .alpha_y = 0.35f, .ior = 1.0f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::none),
                      .T = basis.tangent});
      };
      $case(static_cast<std::uint32_t>(case_beckmann_reflect_aniso)) {
        const auto s = pool.allocate(closure::type_microfacet_beckmann, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.28f, .alpha_y = 0.55f, .ior = 1.0f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::none),
                      .T = basis.tangent});
      };
      $case(static_cast<std::uint32_t>(case_beckmann_glass_enter)) {
        const auto s = pool.allocate(closure::type_microfacet_beckmann_glass, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.40f, .alpha_y = 0.40f, .ior = 1.5f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::dielectric),
                      .T = basis.tangent});
      };
      $case(static_cast<std::uint32_t>(case_thin_glass_transmission)) {
        const auto s = pool.allocate(closure::type_thin_glass_transmission, make_float3(1.0f));
        pool.set_normal(s.index, -base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.35f, .alpha_y = 0.35f, .ior = 1.0f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::none),
                      .T = basis.tangent});
      };
      $case(static_cast<std::uint32_t>(case_ashikhmin_shirley_iso)) {
        const auto s = pool.allocate(closure::type_ashikhmin_shirley, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.40f, .alpha_y = 0.40f, .ior = 1.0f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::none),
                      .T = basis.tangent});
      };
      $case(static_cast<std::uint32_t>(case_ashikhmin_shirley_aniso)) {
        const auto s = pool.allocate(closure::type_ashikhmin_shirley, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_microfacet_param(
            s.index, {.alpha_x = 0.25f, .alpha_y = 0.60f, .ior = 1.0f,
                      .energy_scale = 1.0f,
                      .fresnel_type = static_cast<std::uint32_t>(
                          shaders::MicrofacetFresnel::none),
                      .T = basis.tangent});
      };
    };
  } else if constexpr (Fam == Family::hair) {
    sd.type = shaders::primitive_curve;
    $switch(case_id) {
      $case(static_cast<std::uint32_t>(case_hair_reflection)) {
        sd.wi = base_N;
        const auto s = pool.allocate(closure::type_hair_reflection, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_hair_param(s.index, {.T = basis.tangent, .roughness1 = 0.30f,
                                      .roughness2 = 0.45f, .offset = 0.0f});
      };
      $case(static_cast<std::uint32_t>(case_hair_transmission)) {
        sd.wi = base_N;
        const auto s = pool.allocate(closure::type_hair_transmission, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_hair_param(s.index, {.T = basis.tangent, .roughness1 = 0.30f,
                                      .roughness2 = 0.45f, .offset = -0.1f});
      };
      $case(static_cast<std::uint32_t>(case_principled_hair_chiang)) {
        sd.dPdu = basis.tangent;
        frame_N = basis.tangent;
        frame_T = base_N;
        frame_B = cross(frame_N, frame_T);
        const auto s = pool.allocate(closure::type_hair_chiang, make_float3(1.0f));
        pool.set_normal(s.index, base_N);
        pool.set_sample_weight(s.index, 1.0f);
        pool.set_chiang_hair_param(s.index,
                                   {.sigma = make_float3(0.2f, 0.4f, 0.7f),
                                    .v = 0.35f, .s = 0.45f, .alpha = 0.035f,
                                    .eta = 1.55f, .m0_roughness = 0.35f,
                                    .h = 0.3f});
      };
    };
  } else {
    const auto d = pool.allocate(closure::type_diffuse, make_float3(0.35f));
    pool.set_normal(d.index, base_N);
    pool.set_sample_weight(d.index, 0.35f);
    const auto g = pool.allocate(closure::type_microfacet_ggx, make_float3(0.40f));
    pool.set_normal(g.index, base_N);
    pool.set_sample_weight(g.index, 0.40f);
    pool.set_microfacet_param(
        g.index, {.alpha_x = 0.35f, .alpha_y = 0.35f, .ior = 1.5f,
                  .energy_scale = 1.0f,
                  .fresnel_type = static_cast<std::uint32_t>(
                      shaders::MicrofacetFresnel::dielectric),
                  .T = basis.tangent});
    setup_sheen_closure(kg, pool, base_N, sd.wi, 0.45f, 0.25f, 0.25f);
  }
}

[[nodiscard]] UInt pcg_next(UInt &state) noexcept {
  const UInt oldstate = state;
  state = oldstate * 747796405u + 2891336453u;
  const UInt word = ((oldstate >> ((oldstate >> 28u) + 4u)) ^ oldstate) * 277803737u;
  return (word >> 22u) ^ word;
}

[[nodiscard]] Float rand_float(UInt &state) noexcept {
  return min((pcg_next(state) >> 8u).cast<float>() * (1.0f / 16777216.0f),
             0.99999994f);
}

inline constexpr std::array<float, 8u> kGLNodes{{
    -0.9602898565f, -0.7966664774f, -0.5255324099f, -0.1834346425f,
    0.1834346425f, 0.5255324099f, 0.7966664774f, 0.9602898565f}};
inline constexpr std::array<float, 8u> kGLWeights{{
    0.1012285363f, 0.2223810345f, 0.3137066459f, 0.3626837834f,
    0.3626837834f, 0.3137066459f, 0.2223810345f, 0.1012285363f}};

template <Family Fam>
[[nodiscard]] auto make_integrate_kernel(psycles::render::shaders::closure::ClosureTypeMask mask,
                                         Usage usage) {
  return Kernel1D<Buffer<float>, std::uint32_t, std::uint32_t, std::uint32_t,
                  float, float, Buffer<float>>{
      [mask, usage](BufferFloat table, UInt case_id, UInt n_mu, UInt n_phi,
                    Float mu_min, Float mu_max,
                    BufferFloat expected_probs) noexcept {
        const UInt bin_idx = dispatch_x();
        const UInt i = bin_idx / n_phi;
        const UInt j = bin_idx % n_phi;

        const TableKernelGlobals kg{table, usage, false};
        shaders::ClosurePool pool{Fam == Family::mixture ? 4u : 2u};
        shaders::ShaderData sd = make_base_sd(
            &pool, make_float3(0.0f, 0.0f, 1.0f), make_float3(0.0f, 0.0f, 1.0f),
            make_float3(1.0f, 0.0f, 0.0f), make_float3(0.0f, 1.0f, 0.0f));
        Float3 frame_T, frame_B, frame_N;
        populate_family<Fam>(case_id, kg, pool, sd, frame_T, frame_B, frame_N);

        const Float dmu = (mu_max - mu_min) / n_mu.cast<float>();
        const Float dphi = two_pi / n_phi.cast<float>();
        const Float mu_mid = mu_min + (i.cast<float>() + 0.5f) * dmu;
        const Float phi_mid = (j.cast<float>() + 0.5f) * dphi;
        const Float half_dmu = 0.5f * dmu;
        const Float half_dphi = 0.5f * dphi;

        const Constant<float> gl_nodes{kGLNodes};
        const Constant<float> gl_weights{kGLWeights};

        Float sum = 0.0f;
        $for(a, 8u) {
          const Float mu = mu_mid + gl_nodes[a] * half_dmu;
          const Float sin_theta = sqrt(max(1.0f - mu * mu, 0.0f));
          const Float w_mu = gl_weights[a];
          $for(b, 8u) {
            const Float phi = phi_mid + gl_nodes[b] * half_dphi;
            const Float w_phi = gl_weights[b];
            const Float3 wo =
                sin_theta * (cos(phi) * frame_T + sin(phi) * frame_B) +
                mu * frame_N;
            Float pdf = 0.0f;
            if constexpr (Fam == Family::mixture) {
              pdf = bsdf::evaluate_mixture(
                        kg, sd, wo, shaders::shader_use_mis, mask)
                        .pdf;
            } else {
              pdf = bsdf::bsdf_eval(kg, sd, 0u, wo, mask).pdf;
            }
            sum += w_mu * w_phi * pdf;
          };
        };
        expected_probs.write(bin_idx, sum * half_dmu * half_dphi);
      }};
}

template <Family Fam>
[[nodiscard]] auto make_sample_kernel(psycles::render::shaders::closure::ClosureTypeMask mask,
                                      Usage usage) {
  return Kernel1D<Buffer<float>, std::uint32_t, std::uint32_t, std::uint32_t,
                  float, float, std::uint32_t, Buffer<std::uint32_t>>{
      [mask, usage](BufferFloat table, UInt case_id, UInt n_mu, UInt n_phi,
                    Float mu_min, Float mu_max, UInt seed_base,
                    BufferUInt hist) noexcept {
        const UInt tid = dispatch_x();
        UInt rng = seed_base ^ (tid * 747796405u + 2891336453u);
        static_cast<void>(pcg_next(rng));
        const Float3 u =
            make_float3(rand_float(rng), rand_float(rng), rand_float(rng));

        const TableKernelGlobals kg{table, usage, false};
        shaders::ClosurePool pool{Fam == Family::mixture ? 4u : 2u};
        shaders::ShaderData sd = make_base_sd(
            &pool, make_float3(0.0f, 0.0f, 1.0f), make_float3(0.0f, 0.0f, 1.0f),
            make_float3(1.0f, 0.0f, 0.0f), make_float3(0.0f, 1.0f, 0.0f));
        Float3 frame_T, frame_B, frame_N;
        populate_family<Fam>(case_id, kg, pool, sd, frame_T, frame_B, frame_N);

        Float3 wo = make_float3(0.0f);
        Float pdf = 0.0f;
        UInt label = closure::label_none;
        if constexpr (Fam == Family::mixture) {
          const auto pick = bsdf::pick_closure(sd, u);
          const auto s =
              bsdf::sample_selected_closure(kg, sd, pick, mask);
          wo = s.wo;
          pdf = s.evaluation.pdf;
          label = s.label;
        } else {
          const auto s = bsdf::bsdf_sample(kg, sd, 0u, u, mask);
          wo = s.wo;
          pdf = s.pdf;
          label = s.label;
        }

        const UInt reject_bin = n_mu * n_phi;
        const UInt ood_bin = reject_bin + 1u;

        $if((label == closure::label_none) | (pdf <= 0.0f)) {
          hist.atomic(reject_bin).fetch_add(1u);
        }
        $else {
          const Float mu = dot(wo, frame_N);
          $if((mu < mu_min - 1.0e-4f) | (mu > mu_max + 1.0e-4f) |
              luisa::compute::dsl::isnan(mu) | luisa::compute::dsl::isinf(mu)) {
            hist.atomic(ood_bin).fetch_add(1u);
          }
          $else {
            const Float x = dot(wo, frame_T);
            const Float y = dot(wo, frame_B);
            Float phi = atan2(y, x);
            $if(phi < 0.0f) { phi += two_pi; };
            const Float mu_norm =
                clamp((mu - mu_min) / (mu_max - mu_min), 0.0f, 0.9999999f);
            const Float phi_norm = clamp(phi / two_pi, 0.0f, 0.9999999f);
            const UInt i =
                min((mu_norm * n_mu.cast<float>()).cast<std::uint32_t>(),
                    n_mu - 1u);
            const UInt j =
                min((phi_norm * n_phi.cast<float>()).cast<std::uint32_t>(),
                    n_phi - 1u);
            hist.atomic(i * n_phi + j).fetch_add(1u);
          };
        };
      }};
}

[[nodiscard]] double gamma_q(double a, double x) noexcept {
  if (x <= 0.0) {
    return 1.0;
  }
  const double gln = std::lgamma(a);
  if (x < a + 1.0) {
    double ap = a;
    double sum = 1.0 / a;
    double del = sum;
    for (int n = 1; n <= 400; ++n) {
      ap += 1.0;
      del *= x / ap;
      sum += del;
      if (std::abs(del) < std::abs(sum) * 1.0e-14) {
        break;
      }
    }
    const double p = sum * std::exp(-x + a * std::log(x) - gln);
    return std::clamp(1.0 - p, 0.0, 1.0);
  }
  constexpr double fpmin = 1.0e-300;
  double b = x + 1.0 - a;
  double c = 1.0 / fpmin;
  double d = 1.0 / b;
  double h = d;
  for (int i = 1; i <= 400; ++i) {
    const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
    b += 2.0;
    d = an * d + b;
    if (std::abs(d) < fpmin) {
      d = fpmin;
    }
    c = b + an / c;
    if (std::abs(c) < fpmin) {
      c = fpmin;
    }
    d = 1.0 / d;
    const double del = d * c;
    h *= del;
    if (std::abs(del - 1.0) < 1.0e-14) {
      break;
    }
  }
  const double q = std::exp(-x + a * std::log(x) - gln) * h;
  return std::clamp(q, 0.0, 1.0);
}

template <Family Fam>
[[nodiscard]] bool run_family(Device &device, Stream &stream,
                              const Buffer<float> &table_buf,
                              Buffer<float> &probs_buf,
                              Buffer<std::uint32_t> &hist_buf,
                              psycles::render::shaders::closure::ClosureTypeMask mask, Usage usage) {
  const auto opt = ShaderOption{.enable_cache = false, .enable_fast_math = true};
  const auto integrate_shader =
      device.compile(make_integrate_kernel<Fam>(mask, usage), opt);
  const auto sample_shader =
      device.compile(make_sample_kernel<Fam>(mask, usage), opt);

  constexpr std::uint32_t max_bins = 16u * 20u;
  std::vector<float> probs(max_bins);
  std::vector<std::uint32_t> hist(max_bins + 2u);
  std::vector<std::uint32_t> zeros(max_bins + 2u, 0u);

  bool ok = true;
  for (const auto &tc : kCases) {
    if (tc.family != Fam) {
      continue;
    }
    std::uint32_t n_mu = 10u;
    std::uint32_t n_phi = 20u;
    float mu_min = 0.0f;
    float mu_max = 1.0f;
    if (tc.domain == Domain::lower) {
      mu_min = -1.0f;
      mu_max = 0.0f;
    } else if (tc.domain == Domain::sphere) {
      n_mu = 16u;
      mu_min = -1.0f;
      mu_max = 1.0f;
    }
    const std::uint32_t n_bins = n_mu * n_phi;
    const std::uint32_t seed_base =
        0x9e3779b9u ^ (static_cast<std::uint32_t>(tc.id) * 0x85ebca6bu);

    stream << hist_buf.copy_from(zeros.data())
           << integrate_shader(table_buf, static_cast<std::uint32_t>(tc.id),
                               n_mu, n_phi, mu_min, mu_max, probs_buf)
                  .dispatch(n_bins)
           << sample_shader(table_buf, static_cast<std::uint32_t>(tc.id), n_mu,
                            n_phi, mu_min, mu_max, seed_base, hist_buf)
                  .dispatch(sample_count)
           << probs_buf.copy_to(probs.data())
           << hist_buf.copy_to(hist.data()) << synchronize();

    double pdf_sum = 0.0;
    bool finite_ok = true;
    for (std::uint32_t b = 0u; b < n_bins; ++b) {
      if (!std::isfinite(probs[b]) || probs[b] < -1.0e-6f) {
        finite_ok = false;
      }
      pdf_sum += std::max(0.0, static_cast<double>(probs[b]));
    }
    const std::uint32_t reject_obs = hist[n_bins];
    const std::uint32_t ood_obs = hist[n_bins + 1u];
    const bool integral_ok =
        finite_ok && (tc.expect_unit_integral
                          ? std::abs(pdf_sum - 1.0) <= 3.0e-3
                          : (pdf_sum > 0.05 && pdf_sum <= 1.0 + 3.0e-3));

    struct Cell {
      double obs;
      double exp;
    };
    std::vector<Cell> cells;
    cells.reserve(n_bins + 1u);
    for (std::uint32_t b = 0u; b < n_bins; ++b) {
      cells.push_back({static_cast<double>(hist[b]),
                       std::max(0.0, static_cast<double>(probs[b])) *
                           static_cast<double>(sample_count)});
    }
    const double reject_exp =
        std::max(0.0, 1.0 - pdf_sum) * static_cast<double>(sample_count);
    cells.push_back({static_cast<double>(reject_obs), reject_exp});

    std::vector<Cell> pooled;
    double acc_obs = 0.0;
    double acc_exp = 0.0;
    for (const auto &c : cells) {
      acc_obs += c.obs;
      acc_exp += c.exp;
      if (acc_exp >= 5.0) {
        pooled.push_back({acc_obs, acc_exp});
        acc_obs = 0.0;
        acc_exp = 0.0;
      }
    }
    if (acc_exp > 0.0 || acc_obs > 0.0) {
      if (!pooled.empty()) {
        pooled.back().obs += acc_obs;
        pooled.back().exp += acc_exp;
      } else {
        pooled.push_back({acc_obs, acc_exp});
      }
    }

    double chi2 = 0.0;
    for (const auto &c : pooled) {
      const double diff = c.obs - c.exp;
      chi2 += (diff * diff) / c.exp;
    }
    const int dof = static_cast<int>(pooled.size()) - 1;
    const double pval = (dof >= 1 && std::isfinite(chi2))
                            ? gamma_q(0.5 * static_cast<double>(dof), 0.5 * chi2)
                            : 0.0;

    const bool pass = integral_ok && ood_obs == 0u && dof >= 1 && pval >= 1.0e-4;
    if (!pass) {
      ok = false;
    }
    std::cout << (pass ? "  [PASS] " : "  [FAIL] ") << std::left
              << std::setw(30) << tc.name << std::right << " pdf_sum="
              << std::fixed << std::setprecision(5) << pdf_sum
              << " rej=" << reject_obs << "/" << std::setprecision(1)
              << reject_exp << " ood=" << ood_obs
              << " chi2=" << std::setprecision(2) << chi2 << " dof=" << dof
              << " p=" << std::scientific << std::setprecision(3) << pval
              << '\n';
  }
  return ok;
}

[[nodiscard]] bool run(std::string_view backend, char **argv) {
  Context context{argv[0]};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();

  const auto table_values = table_detail::make_bsdf_lut(
      psycles::scene::ShaderColorSpace{});
  auto table_buf = device.create_buffer<float>(table_values.size());
  stream << table_buf.copy_from(table_values.data()) << synchronize();

  constexpr std::uint32_t max_bins = 16u * 20u;
  auto probs_buf = device.create_buffer<float>(max_bins);
  auto hist_buf = device.create_buffer<std::uint32_t>(max_bins + 2u);

  std::cout << "Running BSDF chi2 tests on " << backend
            << " (N=" << sample_count << ")\n";
  bool ok = true;
  ok &= run_family<Family::simple_sheen_toon>(
      device, stream, table_buf, probs_buf, hist_buf, kSimpleMask, kSimpleUsage);
  ok &= run_family<Family::microfacet_ashikhmin>(
      device, stream, table_buf, probs_buf, hist_buf, kMicrofacetMask,
      kMicrofacetUsage);
  ok &= run_family<Family::hair>(device, stream, table_buf, probs_buf, hist_buf,
                                 kHairMask, kHairUsage);
  ok &= run_family<Family::mixture>(device, stream, table_buf, probs_buf,
                                    hist_buf, kMixMask, kMixUsage);
  return ok;
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::string_view backend{argc > 1 ? argv[1] : "fallback"};
    return run(backend, argv) ? EXIT_SUCCESS : EXIT_FAILURE;
  } catch (const std::exception &e) {
    std::cerr << "Exception in test_luisa_cycles_svm_bsdf_chi2: " << e.what()
              << '\n';
    return EXIT_FAILURE;
  }
}
