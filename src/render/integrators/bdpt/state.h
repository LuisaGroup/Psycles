#pragma once

#include "../../transport/bidir_wavefront.h"

namespace psycles::luisa_backend::detail::bdpt {

struct BdptWalkStateGpu {
  luisa::float3 ray_o{};
  float pdf_fwd{};
  luisa::float3 ray_d{0.0f, 0.0f, 1.0f};
  luisa::uint skip_inst{bidir::kInvalidId};
  luisa::float3 beta{};
  luisa::uint skip_prim{bidir::kInvalidId};
  luisa::uint rng_state{};
  luisa::uint rng_inc{};
  luisa::uint prev_is_inf{};
  luisa::uint pad0{};
};

} // namespace psycles::luisa_backend::detail::bdpt

LUISA_STRUCT(psycles::luisa_backend::detail::bdpt::BdptWalkStateGpu,
             ray_o, pdf_fwd, ray_d, skip_inst, beta, skip_prim,
             rng_state, rng_inc, prev_is_inf, pad0){};
