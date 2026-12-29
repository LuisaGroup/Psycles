#pragma once

#include "../transport/mlt/buffers.h"

namespace psycles::render::detail::pssmlt {

struct PssmltWalkStateGpu {
  luisa::float3 ray_o{};
  float prev_bsdf_pdf{};
  luisa::float3 ray_d{0.0f, 0.0f, 1.0f};
  luisa::uint skip_inst{bidir::kInvalidId};
  luisa::float3 beta{};
  luisa::uint skip_prim{bidir::kInvalidId};
  luisa::uint s1_cursor{};
  luisa::uint replay_seed{};
  luisa::uint spec_bounce{1u};
  luisa::uint2 history{};
  luisa::float3 mis_origin_p{};
  luisa::uint packed_mis_ns{};
  luisa::uint mis_receiver_obj{bidir::kInvalidId};
  luisa::uint prev_flags{};
  float ray_dP{0.0f};
  float ray_dD{0.0f};
  luisa::uint sample_iter{0u};
  luisa::uint full_pixel_idx{0u};
  float min_bsdf_pdf{3.402823466e+38f};
};

struct PssmltChainStateGpu {
  luisa::float3 cur_L{};
  float cur_I{};
  luisa::uint cur_px{};
  luisa::uint cur_py{};
  luisa::uint prop_px{};
  luisa::uint prop_py{};
  luisa::uint rng_state{};
  luisa::uint current_iter{};
  luisa::uint last_large_iter{};
  luisa::uint max_used_dim{};
  luisa::uint large_step{};
  luisa::uint replay_seed{};
};

using Storage = mlt::Buffers<PssmltChainStateGpu, mlt::CameraOnly>;

} // namespace psycles::render::detail::pssmlt

LUISA_STRUCT(psycles::render::detail::pssmlt::PssmltWalkStateGpu,
             ray_o, prev_bsdf_pdf, ray_d, skip_inst, beta, skip_prim,
             s1_cursor, replay_seed, spec_bounce, history,
             mis_origin_p, packed_mis_ns, mis_receiver_obj, prev_flags,
             ray_dP, ray_dD, sample_iter, full_pixel_idx, min_bsdf_pdf){};

LUISA_STRUCT(psycles::render::detail::pssmlt::PssmltChainStateGpu,
             cur_L, cur_I, cur_px, cur_py, prop_px, prop_py,
             rng_state, current_iter, last_large_iter, max_used_dim,
             large_step, replay_seed){};
