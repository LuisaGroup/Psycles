// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "types.h"

namespace psycles::render::detail::nrc {

// The network predicts scattered radiance divided by reflectance. A
// training tail uses the local reflectance without camera throughput.
[[nodiscard]] inline Float3 training_tail(const Float3 &tail_fac, const Float3 &y_out) noexcept {
  const Float3 raw_pred = max(y_out, make_float3(0.0f));
  const Float3 cached = tail_fac * raw_pred;
  return select(make_float3(0.0f), min(cached, make_float3(1.0e4f)), is_finite3(cached));
}

// A chain contains rough vertices only. Specular edges folded into the
// previous vertex already include their throughput and intervening emission.
inline void finalize_chain(const BufferVar<NrcTrainVertexGpu> &chains,
                           const BufferVar<NrcTrainSampleGpu> &samples,
                           const BufferUInt &sample_counter, const UInt &tid,
                           const UInt &vertex_count, const UInt &max_samples,
                           Float3 L_next) noexcept {
  const UInt base = tid * kMaxChainVerts;
  UInt rem = min(vertex_count, kMaxChainVerts);
  $while(rem > 0u) {
    rem -= 1u;
    const auto v = chains.read(base + rem);
    const Float3 L_scattered = v.direct_rad + v.edge_emit + v.edge_beta * L_next;
    const Float3 L_clean = select(
        make_float3(0.0f),
        clamp(L_scattered, make_float3(0.0f), make_float3(1.0e4f)),
        is_finite3(L_scattered));
    L_next = L_clean;

    $if(v.valid != 0u) {
      const UInt slot = sample_counter.atomic(0u).fetch_add(1u);
      $if(slot < max_samples) {
        Var<NrcTrainSampleGpu> ts{};
        ts.pos = v.pos;
        ts.roughness = v.roughness;
        ts.wo = v.wo;
        ts.normal = v.normal;
        ts.diffuse_albedo = v.diffuse_albedo;
        ts.specular_albedo = v.specular_albedo;
        ts.target_rad = L_clean;
        samples.write(slot, ts);
      };
    };
  };
}

} // namespace psycles::render::detail::nrc
