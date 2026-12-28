#pragma once

#include "../../samplers/pcg.h"
#include "../transport/bidir/common.h"

#include <psycles/render/integrators/transport/state.h>
#include <psycles/scene/scene.h>

namespace psycles::render::detail::gdpt {

using namespace luisa::compute;
using bidir::kInvalidId;
using bidir::kInfDist;
using bidir::kRayEps;
using bidir::kPi;
using bidir::kInvPi;
using bidir::kInv4Pi;

inline constexpr std::uint32_t kGdptShadowVisibility =
    scene::visibility_bit(scene::RayVisibility::shadow);
inline constexpr std::uint32_t kGdptRoughScatterVisibility =
    scene::visibility_bit(scene::RayVisibility::diffuse) |
    scene::visibility_bit(scene::RayVisibility::glossy) |
    scene::visibility_bit(scene::RayVisibility::transmission);

inline constexpr std::uint32_t kGdptMaxDepth = 12u;
inline constexpr std::uint32_t kGdptNoReconnect = 0xffu;
inline constexpr std::uint32_t kGdptNeighborCount = 4u;

// Bit flags for GdptBaseBounceRecGpu::flags
inline constexpr std::uint32_t kGdptBounceEmRcValid = 1u << 0u;
inline constexpr std::uint32_t kGdptBounceEmRcTwoSided = 1u << 1u;
inline constexpr std::uint32_t kGdptBounceEmReplayValid = 1u << 2u;
inline constexpr std::uint32_t kGdptBounceEmIsEnv = 1u << 3u;
inline constexpr std::uint32_t kGdptBounceIsBssrdf = 1u << 4u;

// Bit flags for GdptReconnectRecGpu::flags
inline constexpr std::uint32_t kGdptRcNextEmValid = 1u << 0u;
inline constexpr std::uint32_t kGdptRcHasBsdfCont = 1u << 1u;
inline constexpr std::uint32_t kGdptRcNeeIsDelta = 1u << 2u;

// Bit flags for prev_flags in walk structs
inline constexpr std::uint32_t kGdptPrevDelta = 1u << 0u;
inline constexpr std::uint32_t kGdptPrevRough = 1u << 1u;
inline constexpr std::uint32_t kGdptPrevTransBg = 1u << 2u;
inline constexpr std::uint32_t kGdptPrevHasTrans = 1u << 3u;
inline constexpr std::uint32_t kGdptPrevValidMis = 1u << 4u;
inline constexpr std::uint32_t kGdptPrevSameDepth = 1u << 5u;

// Reconstruction modes
inline constexpr std::uint32_t kGdptReconL2 = 0u;
inline constexpr std::uint32_t kGdptReconL1 = 1u;
inline constexpr std::uint32_t kGdptReconPrimal = 2u;
inline constexpr std::uint32_t kGdptReconGx = 3u;
inline constexpr std::uint32_t kGdptReconGy = 4u;

struct GdptBaseWalkGpu {
  luisa::float3 ray_o{};
  float prev_bsdf_pdf{};
  luisa::float3 ray_d{0.0f, 0.0f, 1.0f};
  luisa::uint skip_inst{kInvalidId};
  luisa::float3 beta{};
  luisa::uint skip_prim{kInvalidId};
  luisa::float3 beta_sub{};
  luisa::uint path_seed{};
  luisa::float3 prev_p{};
  luisa::uint pixel_idx{};
  luisa::uint rc_state{}; // 0=prefix, 2=at x_{k+1}, 3=deeper than x_{k+1}
  luisa::uint prev_flags{};
  luisa::uint2 history{};
  luisa::uint packed_mis_ns{};
  luisa::float3 mis_origin_p{};
  luisa::uint mis_receiver_obj{kInvalidId};
  float ray_dP{0.0f};
  float ray_dD{0.0f};
  luisa::uint full_pixel_idx{0u};
  float min_bsdf_pdf{3.402823466e+38f};
};

struct GdptBaseBounceRecGpu {
  luisa::float3 C_em_replay{};
  float em_rc_pdf_pos{};
  luisa::float3 em_rc_p{};
  float em_rc_prev_pdf{};
  luisa::float3 em_rc_ng{};
  luisa::uint em_rc_inst{kInvalidId};
  luisa::float3 em_rc_Le{};
  luisa::uint em_rc_prim{kInvalidId};
  luisa::float3 em_rc_prev_p{};
  luisa::uint flags{};
  luisa::float3 em_rc_base_C{};
  luisa::uint em_rc_shader_flags{0u};
  luisa::uint em_rc_light_obj{kInvalidId};
};

struct GdptReconnectRecGpu {
  luisa::uint rc_depth{kGdptNoReconnect};
  luisa::uint base_max_d{};
  luisa::uint flags{};
  luisa::uint x_k_inst{kInvalidId};
  luisa::float3 x_k_p{};
  luisa::uint x_k_prim{kInvalidId};
  luisa::float3 x_k_ng{};
  float prev_bsdf_pdf{};
  luisa::float3 x_prev_p{};
  float x_k_bsdf_pdf{};
  luisa::float3 x_k_wo{};
  float rc_next_em_l_pdf_w{};
  luisa::float2 x_k_bary{};
  float rc_nee_pdf_solid{};
  luisa::uint rc_nee_shader_flags{0u};
  luisa::float3 rc_next_em_Le{};
  luisa::uint rc_nee_light_obj{kInvalidId};
  luisa::float3 rc_next_em_base_C{};
  float pad2{};
  luisa::float3 rc_nee_wi{};
  float pad3{};
  luisa::float3 rc_nee_Le_over_pdf{};
  float pad4{};
  luisa::float3 rc_nee_base_C{};
  float pad5{};
};

struct GdptBaseShadowItemGpu {
  luisa::float3 origin{};
  float t_max{kInfDist};
  luisa::float3 dir{0.0f, 0.0f, 1.0f};
  luisa::uint skip_inst0{kInvalidId};
  luisa::float3 contrib_primal{};
  luisa::uint skip_prim0{kInvalidId};
  luisa::float3 contrib_sub{};
  luisa::uint skip_inst1{kInvalidId};
  luisa::uint skip_prim1{kInvalidId};
  luisa::uint base_lane{};
  luisa::uint depth{};
  luisa::uint pixel_idx{};
  luisa::uint target_mode{}; // 0=replay NEE, 1=rc_nee at x_k, 2=deeper NEE
  luisa::uint2 history{};
  luisa::uint pad2{};
};

struct GdptShiftWalkGpu {
  luisa::float3 ray_o{};
  float prev_bsdf_pdf{};
  luisa::float3 ray_d{0.0f, 0.0f, 1.0f};
  luisa::uint skip_inst{kInvalidId};
  luisa::float3 beta{};
  luisa::uint skip_prim{kInvalidId};
  luisa::float3 prev_p{};
  luisa::uint base_lane{};
  luisa::uint grad_idx{};
  luisa::uint grad_axis_and_sign{}; // bit 0: 0=Gx, 1=Gy; bit 1: 0=+1, 1=-1
  luisa::uint prev_flags{};
  luisa::uint path_seed{};
  luisa::uint2 history{};
  luisa::uint packed_mis_ns{};
  luisa::float3 mis_origin_p{};
  luisa::uint mis_receiver_obj{kInvalidId};
  float ray_dP{0.0f};
  float ray_dD{0.0f};
  float min_bsdf_pdf{3.402823466e+38f};
  luisa::uint pad1{0u};
};

struct GdptGradShadowItemGpu {
  luisa::float3 origin{};
  float t_max{kInfDist};
  luisa::float3 dir{0.0f, 0.0f, 1.0f};
  luisa::uint skip_inst0{kInvalidId};
  luisa::float3 C_base{};
  luisa::uint skip_prim0{kInvalidId};
  luisa::float3 C_off{};
  luisa::uint skip_inst1{kInvalidId};
  luisa::uint skip_prim1{kInvalidId};
  luisa::uint grad_idx{};
  luisa::uint grad_axis_and_sign{};
  float shift_w{};
  luisa::uint vis_mask{kGdptShadowVisibility};
  luisa::uint2 history{};
  luisa::uint pad0{0u};
  luisa::uint pad1{0u};
};

struct GdptRcVisItemGpu {
  luisa::float3 origin{};
  float t_max{kInfDist};
  luisa::float3 dir{0.0f, 0.0f, 1.0f};
  luisa::uint skip_inst0{kInvalidId};
  luisa::float3 y_prev_p{};
  luisa::uint skip_prim0{kInvalidId};
  luisa::float3 y_prev_beta_f_over_pdf{};
  luisa::uint skip_inst1{kInvalidId};
  luisa::uint skip_prim1{kInvalidId};
  luisa::uint base_lane{};
  luisa::uint grad_idx{};
  luisa::uint grad_axis_and_sign{};
  float r_prev{};
  float J_geom{};
  luisa::uint vis_mask{kGdptRoughScatterVisibility};
  float min_bsdf_pdf{3.402823466e+38f};
};

struct GdptSssWalkItemGpu {
  luisa::float3 entry_p{};
  luisa::uint entry_inst{kInvalidId};
  luisa::float3 entry_ng{};
  luisa::uint entry_prim{kInvalidId};
  luisa::float3 wi{};
  float bssrdf_ior{1.4f};
  luisa::float3 bssrdf_albedo{};
  float bssrdf_roughness{0.0f};
  luisa::float3 bssrdf_radius{};
  float bssrdf_anisotropy{0.0f};
  luisa::float3 bssrdf_normal{};
  luisa::uint bssrdf_method{0u};
  luisa::float3 beta{};
  luisa::uint lane_idx{};
  luisa::float3 beta_sub{};
  luisa::uint base_lane{};
  luisa::uint pixel_idx{};
  luisa::uint depth{};
  luisa::uint path_seed{};
  luisa::uint rc_state{};
  luisa::uint grad_idx{};
  luisa::uint grad_axis_and_sign{};
  luisa::float3 entry_ns{};
  luisa::uint bssrdf_table{0u};
  luisa::uint2 history{};
  luisa::uint backfacing{0u};
  float min_bsdf_pdf{3.402823466e+38f};
};

} // namespace psycles::render::detail::gdpt

LUISA_STRUCT(psycles::render::detail::gdpt::GdptBaseWalkGpu,
             ray_o, prev_bsdf_pdf, ray_d, skip_inst, beta, skip_prim,
             beta_sub, path_seed, prev_p, pixel_idx, rc_state, prev_flags,
             history, packed_mis_ns, mis_origin_p, mis_receiver_obj,
             ray_dP, ray_dD, full_pixel_idx, min_bsdf_pdf){};

LUISA_STRUCT(psycles::render::detail::gdpt::GdptBaseBounceRecGpu,
             C_em_replay, em_rc_pdf_pos, em_rc_p, em_rc_prev_pdf,
             em_rc_ng, em_rc_inst, em_rc_Le, em_rc_prim,
             em_rc_prev_p, flags, em_rc_base_C, em_rc_shader_flags,
             em_rc_light_obj){};

LUISA_STRUCT(psycles::render::detail::gdpt::GdptReconnectRecGpu,
             rc_depth, base_max_d, flags, x_k_inst,
             x_k_p, x_k_prim, x_k_ng, prev_bsdf_pdf,
             x_prev_p, x_k_bsdf_pdf, x_k_wo, rc_next_em_l_pdf_w,
             x_k_bary, rc_nee_pdf_solid, rc_nee_shader_flags,
             rc_next_em_Le, rc_nee_light_obj, rc_next_em_base_C, pad2,
             rc_nee_wi, pad3, rc_nee_Le_over_pdf, pad4,
             rc_nee_base_C, pad5){};

LUISA_STRUCT(psycles::render::detail::gdpt::GdptBaseShadowItemGpu,
             origin, t_max, dir, skip_inst0, contrib_primal, skip_prim0,
             contrib_sub, skip_inst1, skip_prim1, base_lane, depth,
             pixel_idx, target_mode, history, pad2){};

LUISA_STRUCT(psycles::render::detail::gdpt::GdptShiftWalkGpu,
             ray_o, prev_bsdf_pdf, ray_d, skip_inst, beta, skip_prim,
             prev_p, base_lane, grad_idx, grad_axis_and_sign, prev_flags,
             path_seed, history, packed_mis_ns, mis_origin_p, mis_receiver_obj,
             ray_dP, ray_dD, min_bsdf_pdf, pad1){};

LUISA_STRUCT(psycles::render::detail::gdpt::GdptGradShadowItemGpu,
             origin, t_max, dir, skip_inst0, C_base, skip_prim0,
             C_off, skip_inst1, skip_prim1, grad_idx, grad_axis_and_sign,
             shift_w, vis_mask, history, pad0, pad1){};

LUISA_STRUCT(psycles::render::detail::gdpt::GdptRcVisItemGpu,
             origin, t_max, dir, skip_inst0, y_prev_p, skip_prim0,
             y_prev_beta_f_over_pdf, skip_inst1, skip_prim1, base_lane,
             grad_idx, grad_axis_and_sign, r_prev, J_geom, vis_mask, min_bsdf_pdf){};

LUISA_STRUCT(psycles::render::detail::gdpt::GdptSssWalkItemGpu,
             entry_p, entry_inst, entry_ng, entry_prim, wi, bssrdf_ior,
             bssrdf_albedo, bssrdf_roughness, bssrdf_radius, bssrdf_anisotropy,
             bssrdf_normal, bssrdf_method, beta, lane_idx, beta_sub, base_lane,
             pixel_idx, depth, path_seed, rc_state, grad_idx, grad_axis_and_sign,
             entry_ns, bssrdf_table, history, backfacing, min_bsdf_pdf){};

namespace psycles::render::detail::gdpt {

// Stateless deterministic hash-based primary sample stream for exact replay across neighbor shifts.
[[nodiscard]] inline UInt gdpt_path_seed(UInt params_seed, UInt pix, UInt sample_id) noexcept {
  return samplers::pcg::mix(params_seed ^ (pix * 0x9e3779b9u + 0x7f4a7c15u), sample_id + 1u);
}

[[nodiscard]] inline Float2 gdpt_rand_subpixel(UInt seed) noexcept {
  return make_float2(samplers::pcg::sample(seed, 0u), samplers::pcg::sample(seed, 1u));
}

[[nodiscard]] inline Float2 gdpt_rand_lens(UInt seed) noexcept {
  const UInt lens_seed = samplers::pcg::mix(seed, 0x9e3779b9u);
  return make_float2(samplers::pcg::sample(lens_seed, 0u),
                     samplers::pcg::sample(lens_seed, 1u));
}

[[nodiscard]] inline Float gdpt_rand_nee_light(UInt seed, UInt depth) noexcept {
  return samplers::pcg::sample(seed, 2u + depth * 8u + 0u);
}

[[nodiscard]] inline Float2 gdpt_rand_nee_2d(UInt seed, UInt depth) noexcept {
  const UInt base = 2u + depth * 8u;
  return make_float2(samplers::pcg::sample(seed, base + 1u),
                     samplers::pcg::sample(seed, base + 2u));
}

[[nodiscard]] inline Float3 gdpt_rand_bsdf(UInt seed, UInt depth) noexcept {
  const UInt base = 2u + depth * 8u;
  return make_float3(samplers::pcg::sample(seed, base + 3u),
                     samplers::pcg::sample(seed, base + 4u),
                     samplers::pcg::sample(seed, base + 5u));
}

// Stateless deterministic SSS random stream for exact replay across neighbor shifts.
[[nodiscard]] inline UInt gdpt_sss_seed(UInt path_seed, UInt depth) noexcept {
  return samplers::pcg::mix(path_seed, 0x517cc1b7u + depth * 131u);
}

[[nodiscard]] inline Float2 gdpt_rand_sss_entry(UInt sss_seed) noexcept {
  return make_float2(samplers::pcg::sample(sss_seed, 0u),
                     samplers::pcg::sample(sss_seed, 1u));
}

[[nodiscard]] inline Float gdpt_rand_sss_nee_light(UInt sss_seed) noexcept {
  return samplers::pcg::sample(sss_seed, 2u);
}

[[nodiscard]] inline Float2 gdpt_rand_sss_nee_2d(UInt sss_seed) noexcept {
  return make_float2(samplers::pcg::sample(sss_seed, 3u),
                     samplers::pcg::sample(sss_seed, 4u));
}

[[nodiscard]] inline Float2 gdpt_rand_sss_exit_bsdf(UInt sss_seed) noexcept {
  return make_float2(samplers::pcg::sample(sss_seed, 5u),
                     samplers::pcg::sample(sss_seed, 6u));
}

[[nodiscard]] inline Float gdpt_rand_sss_resample(UInt sss_seed) noexcept {
  return samplers::pcg::sample(sss_seed, 7u);
}

[[nodiscard]] inline UInt gdpt_sss_step_seed(UInt sss_seed, UInt step) noexcept {
  return samplers::pcg::mix(sss_seed, 16u + step);
}

[[nodiscard]] inline Float3 gdpt_read_rgb3(const BufferVar<float> &buf, UInt idx) noexcept {
  const UInt b = idx * 3u;
  return make_float3(buf.read(b + 0u), buf.read(b + 1u), buf.read(b + 2u));
}

inline void gdpt_write_rgb3(const BufferVar<float> &buf, UInt idx, Float3 c) noexcept {
  const UInt b = idx * 3u;
  buf.write(b + 0u, c.x);
  buf.write(b + 1u, c.y);
  buf.write(b + 2u, c.z);
}

// Signed atomic RGB accumulation (NO >= 0 clamping so gradients remain strictly unbiased).
inline void gdpt_atomic_add_signed_rgb3(const BufferVar<float> &buf,
                                        UInt idx,
                                        Float3 c) noexcept {
  $if(bidir::is_finite3(c)) {
    const UInt b = idx * 3u;
    $if(c.x != 0.0f) { static_cast<void>(buf.atomic(b + 0u).fetch_add(c.x)); };
    $if(c.y != 0.0f) { static_cast<void>(buf.atomic(b + 1u).fetch_add(c.y)); };
    $if(c.z != 0.0f) { static_cast<void>(buf.atomic(b + 2u).fetch_add(c.z)); };
  };
}

// Accumulate signed gradient contribution into Gx or Gy.
// axis_and_sign: bit 0 = 0(Gx)/1(Gy), bit 1 = 0(+1)/1(-1).
inline void gdpt_accum_grad(const BufferVar<float> &gx_buf,
                            const BufferVar<float> &gy_buf,
                            UInt grad_idx,
                            UInt axis_and_sign,
                            Float3 delta_rgb) noexcept {
  const Float sgn = select(1.0f, -1.0f, (axis_and_sign & 2u) != 0u);
  const Float3 v = delta_rgb * sgn;
  $if((axis_and_sign & 1u) == 0u) {
    gdpt_atomic_add_signed_rgb3(gx_buf, grad_idx, v);
  }
  $else {
    gdpt_atomic_add_signed_rgb3(gy_buf, grad_idx, v);
  };
}

} // namespace psycles::render::detail::gdpt
