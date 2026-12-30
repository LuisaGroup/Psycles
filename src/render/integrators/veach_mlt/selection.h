// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../samplers/pcg.h"
#include "path.h"

namespace psycles::render::detail::veach_mlt {

using namespace bidir;

// Analyze once, then select exactly one of the mutually exclusive moves.
[[nodiscard]] inline Int3 choose_mutation(
    const BufferVar<VeachVertexGpu> &verts, UInt base, UInt len,
    const scene::IntegratorConfig &cfg, samplers::pcg::Stream &rng) noexcept {
  Int kind = -1;
  Int arg0 = -1;
  Int arg1 = -1;
  const auto pa = veach_analyze_path(verts, base, len);
  const auto probs = veach_mutation_probs(pa, cfg);
  const Float u_mut = rng.next_float();
  $if(u_mut < probs.p0) {
    kind = 0;
  }
  $elif((u_mut < probs.p0 + probs.p1) & (pa.lens_a >= 0)) {
    kind = 1;
    arg0 = pa.lens_a;
  }
  $elif((u_mut < probs.p0 + probs.p1 + probs.p2) & (pa.caustic_a >= 0)) {
    kind = 2;
    arg0 = pa.caustic_a;
  }
  $elif((u_mut < probs.p0 + probs.p1 + probs.p2 + probs.p3) & (pa.mc_b >= 0)) {
    kind = 3;
    arg0 = pa.mc_b;
  }
  $elif((pa.mf_c >= 0) & (pa.mf_b >= 2)) {
    kind = 4;
    arg0 = pa.mf_c;
    arg1 = pa.mf_b;
  };
  return make_int3(kind, arg0, arg1);
}

} // namespace psycles::render::detail::veach_mlt
