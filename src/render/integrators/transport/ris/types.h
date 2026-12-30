#pragma once

#include "../../../samplers/pcg.h"
#include "../bidir/common.h"
#include "reservoir.h"

#include <psycles/core/device/fast_div.h>

namespace psycles::render::detail::ris {

using namespace luisa::compute;
using bidir::kInfDist;
using bidir::kInvalidId;
using bidir::kInv4Pi;
using bidir::kInvPi;
using bidir::kPi;
using bidir::kRayEps;

inline constexpr std::uint32_t kRestirMaxDepth = 12u;
inline constexpr std::uint32_t kRestirMaxNeighbors = 8u;
inline constexpr std::uint32_t kRestirMaxPrimBounce = 3u;

// PrimaryHit flags (low 8 bits; bits 8..11 store prim_bounce 1..3)
inline constexpr std::uint32_t kPrimValid = 1u << 0u;
inline constexpr std::uint32_t kPrimPureLambert = 1u << 1u;
inline constexpr std::uint32_t kPrimHasRough = 1u << 2u;
inline constexpr std::uint32_t kPrimPureRough = 1u << 3u;
inline constexpr std::uint32_t kPrimIsCurve = 1u << 4u;

// RestirReservoir rc_type (packed in packed_meta bits 0..3)
inline constexpr std::uint32_t kRcEmpty = 0u;
inline constexpr std::uint32_t kRcDirectLight = 1u;
inline constexpr std::uint32_t kRcDirectSurface = 2u;
inline constexpr std::uint32_t kRcDelayedLight = 3u;
inline constexpr std::uint32_t kRcDelayedSurface = 4u;
inline constexpr std::uint32_t kRcPureReplay = 5u;

// RestirReservoir rc_flags
inline constexpr std::uint32_t kRcFlagIsNee = 1u << 0u;
inline constexpr std::uint32_t kRcFlagIsInfinite = 1u << 1u;
inline constexpr std::uint32_t kRcFlagIsDeltaLight = 1u << 2u;
inline constexpr std::uint32_t kRcFlagTwoSided = 1u << 3u;
inline constexpr std::uint32_t kRcFlagX2Lambert = 1u << 4u;
inline constexpr std::uint32_t kRcFlagX2NextNee = 1u << 5u;
inline constexpr std::uint32_t kRcFlagX2NextBsdfLight = 1u << 6u;
inline constexpr std::uint32_t kRcFlagX2NextDeltaLight = 1u << 7u;
inline constexpr std::uint32_t kRcFlagTargetIsNee = 1u << 8u;
inline constexpr std::uint32_t kRcFlagTargetWantRough = 1u << 9u;
inline constexpr std::uint32_t kRcFlagTargetIsEnv = 1u << 10u;
inline constexpr std::uint32_t kRcFlagNoMis = 1u << 11u;

// Walk prev_flags
inline constexpr std::uint32_t kWalkPrevDelta = 1u << 0u;
inline constexpr std::uint32_t kWalkPrevRough = 1u << 1u;
inline constexpr std::uint32_t kWalkPrevTransBg = 1u << 2u;
inline constexpr std::uint32_t kWalkPrevHasTrans = 1u << 3u;
inline constexpr std::uint32_t kWalkPrevValidMis = 1u << 4u;
inline constexpr std::uint32_t kWalkCrossedSubsurface = 1u << 5u;
inline constexpr std::uint32_t kWalkPrevSameDepth = 1u << 6u;

// RestirRcVisItemGpu::needs_x2_svm mode
inline constexpr std::uint32_t kVisModeGiDirect = 0u;
inline constexpr std::uint32_t kVisModeGiX2Svm = 1u;
inline constexpr std::uint32_t kVisModeDiDirect = 3u;

// Init NEE target mode
inline constexpr std::uint32_t kInitNeeToDirectEmit = 0u;
inline constexpr std::uint32_t kInitNeeToDiRes = 1u;
inline constexpr std::uint32_t kInitNeeToGiRes = 2u;
inline constexpr std::uint32_t kInitNeeToGiSum = 3u;
inline constexpr std::uint32_t kInitNeeToX2Nee = 4u;

// Preserve the incident path at the receiver, including specular and
// transparent prefixes. This replaces the two position and throughput
// float4 buffers without increasing storage or casting history through float.
struct RestirPrefixGpu {
  luisa::float4 position_beta_x{};
  luisa::float2 beta_yz{};
  luisa::uint2 history{};
};
static_assert(sizeof(RestirPrefixGpu) == 32u);

// Packed 64-byte DI geometry payload (hot F.xyz + W live in coalesced float4 buffer!).
// All 16B slots use float4/uint4 (align 16, size 16) so there is zero float3 padding.
struct RestirDiGeomGpu {
  luisa::float4 rc_p_pdf{};   // (rc_p.xyz, rc_pdf_pos)
  luisa::float4 rc_ng_inst{}; // (rc_ng.xyz, as<float>(rc_inst))
  luisa::float4 L_tail_prim{};// (L_tail.xyz, as<float>(rc_prim))
  luisa::uint4 flags_pad{};   // (rc_flags, analytic_light_prim, shader_flags, light_obj)
};
static_assert(sizeof(RestirDiGeomGpu) == 64u);

// Packed 80-byte GI geometry payload (hot F.xyz + W live in coalesced float4 buffer!).
struct RestirGiGeomGpu {
  luisa::float4 rc_p_pdf{};        // (rc_p.xyz, rc_pdf_pos)
  luisa::float4 rc_ng_inst{};      // (rc_ng.xyz, as<float>(rc_inst))
  luisa::float4 rc_wo_prim{};      // (rc_wo.xyz, as<float>(rc_prim))
  luisa::float4 L_tail_meta{};     // (L_tail.xyz, as<float>(packed_meta))
  luisa::float4 bary_flags_seed{}; // (rc_bary.x, rc_bary.y, as<float>(rc_flags), as<float>(replay_seed))
};
static_assert(sizeof(RestirGiGeomGpu) == 80u);

// Sidecar per-pixel d==k NEE branch at non-Lambertian reconnection vertex x_k (32 B).
struct RestirX2NeeGpu {
  luisa::float4 L_tail_pdf{}; // (L_tail_nee.xyz, pdf_nee)
  luisa::float4 wo_flags{};   // (wo_nee.xyz, as<float>(flags)); flags: bit0 has_nee, bit1 is_delta_light
};
static_assert(sizeof(RestirX2NeeGpu) == 32u);

// Packed 64-byte rc_sum reconnection metadata (written ONCE deterministically at trigger_surf_rc).
struct RestirRcMetaGpu {
  luisa::float4 rc_p_inst{};       // (rc_p.xyz, as<float>(rc_inst))
  luisa::float4 rc_ng_prim{};      // (rc_ng.xyz, as<float>(rc_prim))
  luisa::float4 rc_wo_meta{};      // (rc_wo.xyz, as<float>(packed_meta))
  luisa::float4 bary_flags_seed{}; // (rc_bary.x, rc_bary.y, as<float>(rc_flags), as<float>(valid_seed))
};
static_assert(sizeof(RestirRcMetaGpu) == 64u);

// Packed 176-byte walk state for init bounces (only written on active bounce pixels, never bulk-zeroed!).
struct RestirInitWalkGpu {
  luisa::float4 ray_o_pdf{};          // (ray_o.xyz, prev_bsdf_pdf)
  luisa::float4 ray_d_skip_inst{};    // (ray_d.xyz, as<float>(skip_inst))
  luisa::float4 beta_skip_prim{};     // (beta.xyz, as<float>(skip_prim))
  luisa::float4 beta_after_rc_seed{}; // (beta_after_rc.xyz, as<float>(path_seed))
  luisa::float4 rc_p_q0{};            // (rc_p.xyz, rc_q0_times_pgen)
  luisa::float4 rc_ng_inst{};         // (rc_ng.xyz, as<float>(rc_inst))
  luisa::float4 rc_wo_prim{};         // (rc_wo.xyz, as<float>(rc_prim))
  luisa::float4 bary_flags_dist{};    // (rc_bary.x, rc_bary.y, ray_dD, prim_dist)
  luisa::float4 mis_origin_pad{};     // (mis_origin_p.xyz, ray_dP)
  luisa::uint4 bounce_flags_pad{};    // (packed rc_b|prim_b|prev_flags|rc_flags, packed_mis_ns, mis_receiver_obj, history.bits.x)
  luisa::uint4 hist_min_pdf_pad{};    // (history.bits.y, as<uint>(min_bsdf_pdf), as<uint>(ray_tmax), 0)
};
static_assert(sizeof(RestirInitWalkGpu) == 176u);

// Packed 64-byte shadow ray + skip IDs.
struct RestirShadowRayGpu {
  luisa::float4 origin_tmax{}; // (origin.xyz, t_max)
  luisa::float4 dir_pix{};     // (dir.xyz, as<float>(pixel_idx))
  luisa::uint4 skip{};         // (skip_inst0, skip_prim0, skip_inst1, skip_prim1)
  luisa::uint4 history_pad{};  // (history.bits.x, history.bits.y, 0, 0)
};
static_assert(sizeof(RestirShadowRayGpu) == 64u);

// Lean 48-byte payload for batched deep NEE (GiSum & X2Nee & DirectEmit & SmoothGiRes).
struct RestirDeepNeePayloadGpu {
  luisa::float4 F0_pdf{};     // (F0.xyz, pdf_or_w)
  luisa::float4 L_tail_mode{};// (L_tail0.xyz, as<float>(mode_flags)); mode_flags low 4 bits: mode
  luisa::float4 wo_seed{};    // (wo_or_p.xyz, as<float>(seed_or_meta))
};
static_assert(sizeof(RestirDeepNeePayloadGpu) == 48u);

// Packed 64-byte visibility queue item (used for temporal shifts, non-Lambertian spatial shifts, and x2_svm).
// meta = (vis_mask, min_bsdf_pdf_bits, dst_slot, packed src_pix|mode); trace_rc_vis_k recovers skip_inst1/skip_prim1
// from already-loaded src_di/src_gi based on is_di (and eval_x2_svm_k reads min_bsdf_pdf, src_pix & dst_slot).
// meta.w packs (src_pix in bits 0..29 up to 0x3fffffff, needs_x2_svm mode 0..3 in bits 30..31);
// src_pix spans 1,073,741,823 pixels without 24-bit truncation.
struct RestirRcVisItemGpu {
  luisa::float4 origin_tmax{};      // (origin.xyz, t_max)
  luisa::float4 dir_skip_inst0{};   // (dir.xyz, as<float>(skip_inst0))
  luisa::float4 A_val_skip_prim0{}; // (A_val.xyz, as<float>(skip_prim0))
  luisa::uint4 meta{};              // (vis_mask, as<uint>(pdf_r), dst_slot, packed src_pix|mode)
};
static_assert(sizeof(RestirRcVisItemGpu) == 64u);

struct RestirSpatialOffsetsGpu {
  luisa::uint ox{0u};
  luisa::uint oy{0u};
  luisa::uint k_count{0u};
  luisa::uint pad0{0u};
  luisa::uint mx0{0u};
  luisa::uint my0{0u};
  luisa::uint mx1{0u};
  luisa::uint my1{0u};
  luisa::uint mx2{0u};
  luisa::uint my2{0u};
  luisa::uint mx3{0u};
  luisa::uint my3{0u};
  luisa::uint mx4{0u};
  luisa::uint my4{0u};
  luisa::uint mx5{0u};
  luisa::uint my5{0u};
  luisa::uint mx6{0u};
  luisa::uint my6{0u};
  luisa::uint mx7{0u};
  luisa::uint my7{0u};
};

} // namespace psycles::render::detail::ris

LUISA_STRUCT(psycles::render::detail::ris::RestirPrefixGpu,
             position_beta_x, beta_yz, history){};
LUISA_STRUCT(psycles::render::detail::ris::RestirDiGeomGpu,
             rc_p_pdf, rc_ng_inst, L_tail_prim, flags_pad){};

LUISA_STRUCT(psycles::render::detail::ris::RestirGiGeomGpu,
             rc_p_pdf, rc_ng_inst, rc_wo_prim, L_tail_meta, bary_flags_seed){};

LUISA_STRUCT(psycles::render::detail::ris::RestirX2NeeGpu,
             L_tail_pdf, wo_flags){};

LUISA_STRUCT(psycles::render::detail::ris::RestirRcMetaGpu,
             rc_p_inst, rc_ng_prim, rc_wo_meta, bary_flags_seed){};

LUISA_STRUCT(psycles::render::detail::ris::RestirInitWalkGpu,
             ray_o_pdf, ray_d_skip_inst, beta_skip_prim, beta_after_rc_seed,
             rc_p_q0, rc_ng_inst, rc_wo_prim, bary_flags_dist,
             mis_origin_pad, bounce_flags_pad, hist_min_pdf_pad){};

LUISA_STRUCT(psycles::render::detail::ris::RestirShadowRayGpu,
             origin_tmax, dir_pix, skip, history_pad){};

LUISA_STRUCT(psycles::render::detail::ris::RestirDeepNeePayloadGpu,
             F0_pdf, L_tail_mode, wo_seed){};

LUISA_STRUCT(psycles::render::detail::ris::RestirRcVisItemGpu,
             origin_tmax, dir_skip_inst0, A_val_skip_prim0, meta){};

LUISA_STRUCT(psycles::render::detail::ris::RestirSpatialOffsetsGpu,
             ox, oy, k_count, pad0,
             mx0, my0, mx1, my1, mx2, my2, mx3, my3,
             mx4, my4, mx5, my5, mx6, my6, mx7, my7){};

namespace psycles::render::detail::ris {

[[nodiscard]] inline Var<RestirPrefixGpu> restir_prefix(
    Float3 position, Float3 beta, UInt2 history) noexcept {
  Var<RestirPrefixGpu> prefix{};
  prefix.position_beta_x = make_float4(position, beta.x);
  prefix.beta_yz = beta.yz();
  prefix.history = history;
  return prefix;
}

[[nodiscard]] inline Float3 restir_throughput(const Var<RestirPrefixGpu> &prefix) noexcept {
  return make_float3(prefix.position_beta_x.w, prefix.beta_yz);
}

[[nodiscard]] inline UInt restir_pack_meta(
    UInt rc_type, UInt rc_bounce, UInt target_bounce) noexcept {
  return (rc_type & 0xfu) | ((rc_bounce & 0xfu) << 4u) | ((target_bounce & 0xfu) << 8u);
}

inline constexpr std::uint32_t kRestirVisMaxSrcPix = 0x3fffffffu;

// RestirRcVisItemGpu meta.w packing: bits 0..29 = src_pix, bits 30..31 = needs_x2_svm mode.
[[nodiscard]] inline UInt restir_vis_pack_src_mode(UInt src_pix, UInt mode) noexcept {
  return (src_pix & kRestirVisMaxSrcPix) | ((mode & 3u) << 30u);
}
[[nodiscard]] inline UInt restir_vis_src_pix(UInt packed_src_mode) noexcept {
  return packed_src_mode & kRestirVisMaxSrcPix;
}
[[nodiscard]] inline UInt restir_vis_mode(UInt packed_src_mode) noexcept {
  return packed_src_mode >> 30u;
}

[[nodiscard]] inline UInt restir_meta_type(UInt meta) noexcept { return meta & 0xfu; }
[[nodiscard]] inline UInt restir_meta_rc_bounce(UInt meta) noexcept { return (meta >> 4u) & 0xfu; }
[[nodiscard]] inline UInt restir_meta_target_bounce(UInt meta) noexcept { return (meta >> 8u) & 0xfu; }

[[nodiscard]] inline UInt restir_pack_prim_fb(UInt flags, UInt prim_bounce) noexcept {
  return (flags & 0xffu) | ((prim_bounce & 0xfu) << 8u);
}

[[nodiscard]] inline UInt restir_prim_flags(UInt fb) noexcept { return fb & 0xffu; }
[[nodiscard]] inline UInt restir_prim_bounce(UInt fb) noexcept { return (fb >> 8u) & 0xfu; }

[[nodiscard]] inline UInt restir_walk_pack_state(
    UInt rc_bounce, UInt prim_bounce, UInt prev_flags, UInt rc_flags = UInt{0u}) noexcept {
  return (rc_bounce & 0xffu) | ((prim_bounce & 0xffu) << 8u) |
         ((prev_flags & 0xffu) << 16u) | ((rc_flags & 0xffu) << 24u);
}
[[nodiscard]] inline UInt restir_walk_rc_bounce(UInt packed) noexcept { return packed & 0xffu; }
[[nodiscard]] inline UInt restir_walk_prim_bounce(UInt packed) noexcept { return (packed >> 8u) & 0xffu; }
[[nodiscard]] inline UInt restir_walk_prev_flags(UInt packed) noexcept { return (packed >> 16u) & 0xffu; }
[[nodiscard]] inline UInt restir_walk_rc_flags(UInt packed) noexcept { return packed >> 24u; }
[[nodiscard]] inline UInt restir_walk_set_prim_bounce(UInt packed, UInt prim_bounce) noexcept {
  return (packed & ~0xff00u) | ((prim_bounce & 0xffu) << 8u);
}

[[nodiscard]] inline Float restir_target_pdf(Float3 F, bool allow_signed = false) noexcept {
  const Float l = bidir::luminance(allow_signed ? abs(F) : max(F, make_float3(0.0f)));
  return select(0.0f, l, !luisa::compute::dsl::isnan(l) & !luisa::compute::dsl::isinf(l) & (l > 0.0f));
}

[[nodiscard]] inline UInt restir_hash32(UInt x) noexcept {
  UInt h = x;
  h ^= h >> 16u;
  h *= 0x7feb352du;
  h ^= h >> 15u;
  h *= 0x846ca68bu;
  h ^= h >> 16u;
  return h;
}

[[nodiscard]] inline Float restir_u32_to_f01(UInt v) noexcept {
  return min(cast<float>(v >> 8u) * 0x1.0p-24f, 0.99999994f);
}

[[nodiscard]] inline Float restir_next_u(UInt &state) noexcept {
  state = restir_hash32(state + 0x9e3779b9u);
  return restir_u32_to_f01(state);
}

[[nodiscard]] inline Bool stream_candidate(Float &sum, const Float &weight, UInt &state) noexcept {
  return update(sum, weight, [&] { return restir_next_u(state); });
}

// Reused candidates have their multiplicity folded into the weights.
// Their target is guarded independently of the fresh proposal formula.
[[nodiscard]] inline Float reuse_weight(const Float &sum, const Float &target) noexcept {
  return select(0.0f, sum / max(target, 1.0e-20f), (target > 0.0f) & (sum > 0.0f));
}

// The R2 displacement is constant across a sample. Round it once, before
// adding the pixel scramble, so fusion cannot contract the two operations.
[[nodiscard]] inline luisa::float2 r2_offset(std::uint32_t pass_id) noexcept {
  const float s = static_cast<float>(pass_id + 1u);
  return luisa::float2{s * 0.7548776662466927f, s * 0.5698402909980532f};
}

[[nodiscard]] inline Float2 restir_r2_2d(UInt base_seed, UInt pix, Float2 offset, UInt salt) noexcept {
  const UInt h0 = restir_hash32(base_seed ^ (pix * 0x9e3779b9u) ^ salt);
  const UInt h1 = restir_hash32(h0 ^ 0x85ebca6bu);
  const Float u0 = fract(restir_u32_to_f01(h0) + offset.x);
  const Float u1 = fract(restir_u32_to_f01(h1) + offset.y);
  return make_float2(min(u0, 0.99999994f), min(u1, 0.99999994f));
}

[[nodiscard]] inline UInt restir_path_seed(UInt base_seed, UInt pix, UInt pass_id) noexcept {
  return restir_hash32(base_seed ^ (pix * 0x9e3779b9u) ^ (pass_id * 0x85ebca6bu + 0x27d4eb2du));
}

[[nodiscard]] inline Float3 restir_rand_bsdf(UInt path_seed, UInt depth) noexcept {
  const UInt b = restir_hash32(path_seed ^ (depth * 0x2c1b3c6du + 0x10000003u));
  return make_float3(restir_u32_to_f01(b),
                     restir_u32_to_f01(restir_hash32(b + 1u)),
                     restir_u32_to_f01(restir_hash32(b + 2u)));
}

[[nodiscard]] inline Float restir_rand_nee_light(UInt path_seed, UInt depth) noexcept {
  return restir_u32_to_f01(restir_hash32(path_seed ^ (depth * 0x6eed0e9du + 0x517cc1b7u)));
}

[[nodiscard]] inline Float2 restir_rand_nee_2d(UInt path_seed, UInt depth) noexcept {
  const UInt b = restir_hash32(path_seed ^ (depth * 0x94d049bbu + 0x7f4a7c15u));
  return make_float2(restir_u32_to_f01(b), restir_u32_to_f01(restir_hash32(b + 1u)));
}

[[nodiscard]] inline Float restir_rand_rr(UInt path_seed, UInt depth) noexcept {
  return restir_u32_to_f01(restir_hash32(path_seed ^ (depth * 0xbf58476du + 0x3243f6a8u)));
}

[[nodiscard]] inline UInt restir_sss_seed(UInt path_seed, UInt depth) noexcept {
  return samplers::pcg::mix(path_seed, 0x517cc1b7u + depth * 131u);
}

[[nodiscard]] inline Float2 restir_rand_sss_entry(UInt sss_seed) noexcept {
  return make_float2(samplers::pcg::sample(sss_seed, 0u),
                     samplers::pcg::sample(sss_seed, 1u));
}

[[nodiscard]] inline Float restir_rand_sss_nee_light(UInt sss_seed) noexcept {
  return samplers::pcg::sample(sss_seed, 2u);
}

[[nodiscard]] inline Float2 restir_rand_sss_nee_2d(UInt sss_seed) noexcept {
  return make_float2(samplers::pcg::sample(sss_seed, 3u),
                     samplers::pcg::sample(sss_seed, 4u));
}

[[nodiscard]] inline Float2 restir_rand_sss_exit_bsdf(UInt sss_seed) noexcept {
  return make_float2(samplers::pcg::sample(sss_seed, 5u),
                     samplers::pcg::sample(sss_seed, 6u));
}

[[nodiscard]] inline Float restir_rand_sss_resample(UInt sss_seed) noexcept {
  return samplers::pcg::sample(sss_seed, 7u);
}

[[nodiscard]] inline Float restir_rand_sss_step(UInt sss_seed, UInt step, UInt slot) noexcept {
  return samplers::pcg::sample(samplers::pcg::mix(sss_seed, 16u + step), slot);
}

} // namespace psycles::render::detail::ris
