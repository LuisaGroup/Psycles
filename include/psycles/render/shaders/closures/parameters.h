/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/shaders/closures/parameters.h> through the Psycles::luisa target."
#endif

#include <cstdint>

#include <luisa/dsl/syntax.h>

namespace psycles::render::shaders {

/* Common ShaderClosure prefix copied from Cycles 5.2.1 kernel/types.h. These
 * are host bundles of Luisa expressions; they do not invent a second closure
 * model or pre-evaluate a directional response. */
struct ShaderClosureCommon {
  luisa::compute::Float3 weight;
  luisa::compute::UInt type;
  luisa::compute::Float sample_weight;
  luisa::compute::Float3 N;
};

/* SHADER_CLOSURE_VOLUME_BASE has no normal. Its phase parameters start at
 * byte 20, overlapping ShaderClosure::N; a volume read must not inspect N or
 * the inactive suffix of another phase payload. */
struct ShaderVolumeClosureCommon {
  luisa::compute::Float3 weight;
  luisa::compute::UInt type;
  luisa::compute::Float sample_weight;
};

struct OrenNayarParam {
  luisa::compute::Float roughness;
  luisa::compute::Float a;
  luisa::compute::Float b;
  luisa::compute::Float3 multiscatter_term;
};

struct OrenNayarClosure {
  ShaderClosureCommon common;
  OrenNayarParam param;
};

struct SheenParam {
  luisa::compute::Float roughness;
  luisa::compute::Float transform_a;
  luisa::compute::Float transform_b;
  luisa::compute::Float3 T;
  luisa::compute::Float3 B;
};

struct SheenClosure {
  ShaderClosureCommon common;
  SheenParam param;
};

struct VelvetParam {
  luisa::compute::Float sigma;
  luisa::compute::Float invsigma2;
};

struct VelvetClosure {
  ShaderClosureCommon common;
  VelvetParam param;
};

/* Typed projection of Cycles 5.2.1 kernel/closure/bsdf_toon.h::ToonBsdf. */
struct ToonParam {
  luisa::compute::Float size;
  luisa::compute::Float smooth;
};

struct ToonClosure {
  ShaderClosureCommon common;
  ToonParam param;
};

// Compact common header and one tail slot for two-interface, fiber and
// transmission parameters. The tail index uses the existing extra-slot ABI.
struct ScatteringParam {
  luisa::compute::Float3 tangent;
  luisa::compute::Float alpha_u, alpha_v, ior, tilt;
  luisa::compute::Float3 primary, secondary, albedo;
  luisa::compute::Float thickness, phase_g, base_u, base_v;
  luisa::compute::UInt depth, samples, optical_table;
  luisa::compute::Bool from_reflectance = false;
};

struct MeasuredClosure {
  ShaderClosureCommon common;
  luisa::compute::UInt table_offset;
  luisa::compute::Float3 tangent;
};

/* Typed projection of Cycles 5.2.1
 * kernel/closure/bsdf_ray_portal.h::RayPortalClosure. */
struct RayPortalParam {
  luisa::compute::Float3 P;
  luisa::compute::Float3 D;
};

struct RayPortalClosure {
  ShaderClosureCommon common;
  RayPortalParam param;
};

/* Typed projection of Cycles 5.2.1 kernel/closure/bsdf_hair.h::HairBsdf. */
struct HairParam {
  luisa::compute::Float3 T;
  luisa::compute::Float roughness1;
  luisa::compute::Float roughness2;
  luisa::compute::Float offset;
};

struct HairClosure {
  ShaderClosureCommon common;
  HairParam param;
};

/* Typed projection of Cycles 5.2.1
 * kernel/closure/bsdf_principled_hair_chiang.h::ChiangHairBSDF. */
struct ChiangHairParam {
  luisa::compute::Float3 sigma;
  luisa::compute::Float v;
  luisa::compute::Float s;
  luisa::compute::Float alpha;
  luisa::compute::Float eta;
  luisa::compute::Float m0_roughness;
  luisa::compute::Float h;
  luisa::compute::UInt tint_slot{0u};
};

struct ChiangHairTints {
  luisa::compute::Float3 reflection;
  luisa::compute::Float3 transmission;
  luisa::compute::Float3 secondary;
};

struct ChiangHairClosure {
  ShaderClosureCommon common;
  ChiangHairParam param;
  std::optional<ChiangHairTints> tints{};
};

/* Typed projections of Cycles 5.2.1
 * kernel/closure/bsdf_principled_hair_huang.h. HuangHairExtra consumes one
 * closure-sized tail slot; the SoA pool associates that slot with its owning
 * ordinary closure while preserving the same two-slot allocator transition. */
struct HuangHairParam {
  luisa::compute::Float3 sigma;
  luisa::compute::Float roughness;
  luisa::compute::Float tilt;
  luisa::compute::Float eta;
  luisa::compute::Float aspect_ratio;
  luisa::compute::Float h;
};

struct HuangHairExtra {
  luisa::compute::Float R;
  luisa::compute::Float TT;
  luisa::compute::Float TRT;
  luisa::compute::Float3 Y;
  luisa::compute::Float3 Z;
  luisa::compute::Float3 wi;
  luisa::compute::Float radius;
  luisa::compute::Float e2;
  luisa::compute::Float pixel_coverage;
};

struct HuangHairClosure {
  ShaderClosureCommon common;
  HuangHairParam param;
  HuangHairExtra extra;
};

/* Typed projection of Cycles 5.2.1 kernel/closure/bssrdf.h::Bssrdf. */
struct BssrdfParam {
  luisa::compute::Float3 radius;
  luisa::compute::Float3 albedo;
  luisa::compute::Float anisotropy;
  luisa::compute::Float ior;
  luisa::compute::Float alpha;
};

struct BssrdfClosure {
  ShaderClosureCommon common;
  BssrdfParam param;
};

/* MicrofacetFresnel values copied from Cycles 5.2.1
 * kernel/closure/bsdf_microfacet.h. */
enum class MicrofacetFresnel : std::uint32_t {
  none = 0u,
  dielectric = 1u,
  dielectric_tint = 2u,
  conductor = 3u,
  generalized_schlick = 4u,
  f82_tint = 5u,
  // Reflection-only generalized Schlick with directional GGX compensation.
  turquin_schlick = 6u,
};

struct FresnelThinFilm {
  luisa::compute::Float thickness;
  luisa::compute::Float ior;
};

struct FresnelGeneralizedSchlick {
  FresnelThinFilm thin_film;
  luisa::compute::Float3 reflection_tint;
  luisa::compute::Float3 transmission_tint;
  luisa::compute::Float3 f0;
  luisa::compute::Float3 f90;
  luisa::compute::Float exponent;
};

struct FresnelConductor {
  FresnelThinFilm thin_film;
  luisa::compute::Float3 ior;
  luisa::compute::Float3 extinction;
};

struct FresnelF82Tint {
  FresnelThinFilm thin_film;
  luisa::compute::Float3 f0;
  luisa::compute::Float3 b;
};

struct MicrofacetParam {
  luisa::compute::Float alpha_x;
  luisa::compute::Float alpha_y;
  luisa::compute::Float ior;
  luisa::compute::Float energy_scale;
  luisa::compute::UInt fresnel_type;
  luisa::compute::Float3 T;
};

class ClosurePool;

struct MicrofacetClosure {
  ShaderClosureCommon common;
  MicrofacetParam param;
  /* Inline payload is used by standalone closure probes. Closures projected
   * from ClosurePool retain a host-side storage handle instead: this is the
   * DSL equivalent of Cycles' tagged MicrofacetBsdf::fresnel pointer and lets
   * the extra payload be loaded only in the live Fresnel branch. */
  FresnelGeneralizedSchlick generalized_schlick;
  const ClosurePool *storage{nullptr};
  luisa::compute::UInt storage_index{0u};

  [[nodiscard]] FresnelGeneralizedSchlick
  load_generalized_schlick() const noexcept;
};

struct MicrofacetConductorClosure {
  ShaderClosureCommon common;
  MicrofacetParam param;
  FresnelConductor conductor;
};

struct MicrofacetF82TintClosure {
  ShaderClosureCommon common;
  MicrofacetParam param;
  FresnelF82Tint f82_tint;
};

} // namespace psycles::render::shaders
