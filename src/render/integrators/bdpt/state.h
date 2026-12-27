#pragma once

#include "../transport/bidir/wavefront.h"

namespace psycles::render::detail::bdpt {

struct BdptWalkStateGpu {
  luisa::float3 ray_o{};
  float pdf_fwd{};
  luisa::float3 ray_d{0.0f, 0.0f, 1.0f};
  luisa::uint skip_inst{bidir::kInvalidId};
  luisa::float3 beta{};
  luisa::uint skip_prim{bidir::kInvalidId};
  luisa::uint rng_state{};
  luisa::uint rng_inc{};
  luisa::uint history{};
  luisa::uint pixel_idx{};
  float ray_dP{0.0f};
  float ray_dD{0.0f};
  luisa::uint rng_hash{0u};
  luisa::uint sample_id{0u};
};

} // namespace psycles::render::detail::bdpt

LUISA_STRUCT(psycles::render::detail::bdpt::BdptWalkStateGpu,
             ray_o, pdf_fwd, ray_d, skip_inst, beta, skip_prim,
             rng_state, rng_inc, history, pixel_idx,
             ray_dP, ray_dD, rng_hash, sample_id){};
