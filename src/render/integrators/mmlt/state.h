#pragma once

#include "../transport/mlt/buffers.h"

namespace psycles::render::detail::mmlt {

struct MmltWalkStateGpu {
  luisa::float3 ray_o{};
  float pdf_fwd{};
  luisa::float3 ray_d{0.0f, 0.0f, 1.0f};
  luisa::uint skip_inst{bidir::kInvalidId};
  luisa::float3 beta{};
  luisa::uint skip_prim{bidir::kInvalidId};
  luisa::uint cursor{};
  luisa::uint max_verts{};
  luisa::uint replay_seed{};
  luisa::uint2 history{};
  float ray_dP{0.0f};
  float ray_dD{0.0f};
  luisa::uint sample_iter{0u};
  luisa::uint full_pixel_idx{0u};
  float min_bsdf_pdf{3.402823466e+38f};
  float seg_dist_accum{0.0f};
  luisa::uint walk_flags{0u};
  luisa::uint mis_origin_obj{bidir::kInvalidId};
  luisa::uint pad0{0u};
};

struct MmltChainStateGpu {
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
  luisa::uint depth{};
  luisa::uint strat_s{};
  luisa::uint strat_t{};
  luisa::uint pad0{};
};

using Storage = mlt::Buffers<MmltWalkStateGpu, MmltChainStateGpu, mlt::Connections>;

} // namespace psycles::render::detail::mmlt

LUISA_STRUCT(psycles::render::detail::mmlt::MmltWalkStateGpu,
             ray_o, pdf_fwd, ray_d, skip_inst, beta, skip_prim,
             cursor, max_verts, replay_seed, history,
             ray_dP, ray_dD, sample_iter, full_pixel_idx, min_bsdf_pdf,
             seg_dist_accum, walk_flags, mis_origin_obj, pad0){};

LUISA_STRUCT(psycles::render::detail::mmlt::MmltChainStateGpu,
             cur_L, cur_I, cur_px, cur_py, prop_px, prop_py,
             rng_state, current_iter, last_large_iter, max_used_dim,
             large_step, replay_seed, depth, strat_s, strat_t, pad0){};
