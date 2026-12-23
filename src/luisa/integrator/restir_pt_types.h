#pragma once

#include "bidir_common.h"

namespace psycles::luisa_backend::detail::restir_pt {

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
inline constexpr float kRestirCosMin = 1.0e-5f;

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

// Walk prev_flags
inline constexpr std::uint32_t kWalkPrevDelta = 1u << 0u;
inline constexpr std::uint32_t kWalkPrevRough = 1u << 1u;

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

// Cold 64-byte DI geometry payload (hot F.xyz + W live in coalesced float4 buffer!).
struct RestirDiGeomGpu {
  luisa::float3 rc_p{};
  float rc_pdf_pos{0.0f};
  luisa::float3 rc_ng{};
  luisa::uint rc_inst{kInvalidId};
  luisa::float3 L_tail{};
  luisa::uint rc_prim{kInvalidId};
  luisa::uint rc_flags{0u};
  luisa::uint pad0{0u};
  luisa::uint pad1{0u};
  luisa::uint pad2{0u};
};

// Cold 80-byte GI geometry payload (hot F.xyz + W live in coalesced float4 buffer!).
struct RestirGiGeomGpu {
  luisa::float3 rc_p{};
  float rc_pdf_pos{0.0f};
  luisa::float3 rc_ng{};
  luisa::uint rc_inst{kInvalidId};
  luisa::float3 rc_wo{};
  luisa::uint rc_prim{kInvalidId};
  luisa::float3 L_tail{};
  luisa::uint packed_meta{0u};
  luisa::float2 rc_bary{};
  luisa::uint rc_flags{0u};
  luisa::uint replay_seed{0u};
};

// Sidecar per-pixel d==k NEE branch at non-Lambertian reconnection vertex x_k.
struct RestirX2NeeGpu {
  luisa::float3 L_tail_nee{};
  float pdf_nee{0.0f};
  luisa::float3 wo_nee{};
  luisa::uint flags{0u}; // bit 0: has_nee, bit 1: is_delta_light
};

// Compact 64-byte rc_sum reconnection metadata (written ONCE deterministically at trigger_surf_rc).
struct RestirRcMetaGpu {
  luisa::float3 rc_p{};
  luisa::uint rc_inst{kInvalidId};
  luisa::float3 rc_ng{};
  luisa::uint rc_prim{kInvalidId};
  luisa::float3 rc_wo{};
  luisa::uint packed_meta{0u};
  luisa::float2 rc_bary{};
  luisa::uint rc_flags{0u};
  luisa::uint valid_seed{0u}; // 0 if invalid, else (path_seed | 1u)
};

// Walk state for init bounces (only written on active bounce pixels, never bulk-zeroed!).
struct RestirInitWalkGpu {
  luisa::float3 ray_o{};
  float prev_bsdf_pdf{0.0f};
  luisa::float3 ray_d{0.0f, 0.0f, 1.0f};
  luisa::uint skip_inst{kInvalidId};
  luisa::float3 beta{};
  luisa::uint skip_prim{kInvalidId};
  luisa::float3 beta_after_rc{};
  luisa::uint path_seed{0u};
  luisa::float3 rc_p{};
  float rc_q0_times_pgen{0.0f};
  luisa::float3 rc_ng{};
  luisa::uint rc_inst{kInvalidId};
  luisa::float3 rc_wo{};
  luisa::uint rc_prim{kInvalidId};
  luisa::float2 rc_bary{};
  luisa::uint rc_flags{0u};
  float prim_dist{0.0f};
  luisa::uint rc_bounce{0u};
  luisa::uint prev_flags{0u};
  luisa::uint prim_bounce{0u};
  luisa::uint pad0{0u};
};

// Compact 48-byte shadow ray + skip IDs.
struct RestirShadowRayGpu {
  luisa::float3 origin{};
  float t_max{kInfDist};
  luisa::float3 dir{0.0f, 0.0f, 1.0f};
  luisa::uint pixel_idx{0u};
  luisa::uint skip_inst0{kInvalidId};
  luisa::uint skip_prim0{kInvalidId};
  luisa::uint skip_inst1{kInvalidId};
  luisa::uint skip_prim1{kInvalidId};
};

// Lean 48-byte payload for batched deep NEE (GiSum & X2Nee & DirectEmit & SmoothGiRes).
struct RestirDeepNeePayloadGpu {
  luisa::float3 F0{};
  float pdf_or_w{0.0f};
  luisa::float3 L_tail0{};
  luisa::uint mode_flags{0u}; // low 4 bits: mode, upper bits: extra flags/meta
  luisa::float3 wo_or_p{};
  luisa::uint seed_or_meta{0u};
};

// Compact 80-byte visibility queue item (ONLY used for non-Lambertian spatial shifts & x2_svm!).
struct RestirRcVisItemGpu {
  luisa::float3 origin{};
  float t_max{kInfDist};
  luisa::float3 dir{0.0f, 0.0f, 1.0f};
  luisa::uint skip_inst0{kInvalidId};
  luisa::float3 A_val{};
  luisa::uint skip_prim0{kInvalidId};
  luisa::uint skip_inst1{kInvalidId};
  luisa::uint skip_prim1{kInvalidId};
  luisa::uint dst_slot{0u};
  luisa::uint src_pix{0u};
  luisa::uint needs_x2_svm{0u};
  luisa::uint pad0{0u};
  luisa::uint pad1{0u};
  luisa::uint pad2{0u};
};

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

} // namespace psycles::luisa_backend::detail::restir_pt

LUISA_STRUCT(psycles::luisa_backend::detail::restir_pt::RestirDiGeomGpu,
             rc_p, rc_pdf_pos, rc_ng, rc_inst, L_tail, rc_prim, rc_flags,
             pad0, pad1, pad2){};

LUISA_STRUCT(psycles::luisa_backend::detail::restir_pt::RestirGiGeomGpu,
             rc_p, rc_pdf_pos, rc_ng, rc_inst, rc_wo, rc_prim, L_tail,
             packed_meta, rc_bary, rc_flags, replay_seed){};

LUISA_STRUCT(psycles::luisa_backend::detail::restir_pt::RestirX2NeeGpu,
             L_tail_nee, pdf_nee, wo_nee, flags){};

LUISA_STRUCT(psycles::luisa_backend::detail::restir_pt::RestirRcMetaGpu,
             rc_p, rc_inst, rc_ng, rc_prim, rc_wo, packed_meta,
             rc_bary, rc_flags, valid_seed){};

LUISA_STRUCT(psycles::luisa_backend::detail::restir_pt::RestirInitWalkGpu,
             ray_o, prev_bsdf_pdf, ray_d, skip_inst, beta, skip_prim,
             beta_after_rc, path_seed, rc_p, rc_q0_times_pgen, rc_ng, rc_inst,
             rc_wo, rc_prim, rc_bary, rc_flags, prim_dist, rc_bounce,
             prev_flags, prim_bounce, pad0){};

LUISA_STRUCT(psycles::luisa_backend::detail::restir_pt::RestirShadowRayGpu,
             origin, t_max, dir, pixel_idx, skip_inst0, skip_prim0,
             skip_inst1, skip_prim1){};

LUISA_STRUCT(psycles::luisa_backend::detail::restir_pt::RestirDeepNeePayloadGpu,
             F0, pdf_or_w, L_tail0, mode_flags, wo_or_p, seed_or_meta){};

LUISA_STRUCT(psycles::luisa_backend::detail::restir_pt::RestirRcVisItemGpu,
             origin, t_max, dir, skip_inst0, A_val, skip_prim0,
             skip_inst1, skip_prim1, dst_slot, src_pix, needs_x2_svm,
             pad0, pad1, pad2){};

LUISA_STRUCT(psycles::luisa_backend::detail::restir_pt::RestirSpatialOffsetsGpu,
             ox, oy, k_count, pad0,
             mx0, my0, mx1, my1, mx2, my2, mx3, my3,
             mx4, my4, mx5, my5, mx6, my6, mx7, my7){};

namespace psycles::luisa_backend::detail::restir_pt {

[[nodiscard]] inline UInt restir_pack_meta(
    UInt rc_type, UInt rc_bounce, UInt target_bounce) noexcept {
  return (rc_type & 0xfu) | ((rc_bounce & 0xfu) << 4u) | ((target_bounce & 0xfu) << 8u);
}

[[nodiscard]] inline UInt restir_meta_type(UInt meta) noexcept { return meta & 0xfu; }
[[nodiscard]] inline UInt restir_meta_rc_bounce(UInt meta) noexcept { return (meta >> 4u) & 0xfu; }
[[nodiscard]] inline UInt restir_meta_target_bounce(UInt meta) noexcept { return (meta >> 8u) & 0xfu; }

[[nodiscard]] inline UInt restir_pack_prim_fb(UInt flags, UInt prim_bounce) noexcept {
  return (flags & 0xffu) | ((prim_bounce & 0xfu) << 8u);
}

[[nodiscard]] inline UInt restir_prim_flags(UInt fb) noexcept { return fb & 0xffu; }
[[nodiscard]] inline UInt restir_prim_bounce(UInt fb) noexcept { return (fb >> 8u) & 0xfu; }

[[nodiscard]] inline Float restir_target_pdf(Float3 F) noexcept {
  const Float l = bidir::luminance(max(F, make_float3(0.0f)));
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

[[nodiscard]] inline Float2 restir_r2_2d(UInt base_seed, UInt pix, UInt pass_id, UInt salt) noexcept {
  const UInt h0 = restir_hash32(base_seed ^ (pix * 0x9e3779b9u) ^ salt);
  const UInt h1 = restir_hash32(h0 ^ 0x85ebca6bu);
  const Float s = cast<float>(pass_id + 1u);
  const Float u0 = fract(restir_u32_to_f01(h0) + s * 0.7548776662466927f);
  const Float u1 = fract(restir_u32_to_f01(h1) + s * 0.5698402909980532f);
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

} // namespace psycles::luisa_backend::detail::restir_pt
