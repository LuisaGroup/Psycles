#pragma once

#include "../transport/mlt/buffers.h"

namespace psycles::luisa_backend::detail::pssmlt {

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
  luisa::uint pad0{};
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

using Storage = mlt::Buffers<PssmltWalkStateGpu, PssmltChainStateGpu, mlt::CameraOnly>;

} // namespace psycles::luisa_backend::detail::pssmlt

LUISA_STRUCT(psycles::luisa_backend::detail::pssmlt::PssmltWalkStateGpu,
             ray_o, prev_bsdf_pdf, ray_d, skip_inst, beta, skip_prim,
             s1_cursor, replay_seed, spec_bounce, pad0){};

LUISA_STRUCT(psycles::luisa_backend::detail::pssmlt::PssmltChainStateGpu,
             cur_L, cur_I, cur_px, cur_py, prop_px, prop_py,
             rng_state, current_iter, last_large_iter, max_used_dim,
             large_step, replay_seed){};
