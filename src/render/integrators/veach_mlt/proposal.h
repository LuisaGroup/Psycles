// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../samplers/pcg.h"
#include "buffers.h"
#include "mutations.h"

namespace psycles::render::detail::veach_mlt {

inline void kahan_add_dsl(Float2 &acc, Float val) noexcept {
  const Float y = val - acc.y;
  const Float t = acc.x + y;
  acc.y = (t - acc.x) - y;
  acc.x = t;
}

// A dispatch lane owns one selected chain. Selection and acceptance remain
// separate launches. Index the proposal, normalization and RNG state by
// chain even when a continuation resumes on a different physical lane.
inline void propose_bidir(
    const std::shared_ptr<SceneData> &scene, CameraProjection proj,
    const BidirLightMeta &light_meta, const scene::IntegratorConfig &cfg,
    const BufferVar<VeachPathHeaderGpu> &cur_hdrs,
    const BufferVar<VeachPathHeaderGpu> &prop_hdrs,
    const BufferFloat &prop_acc, const BufferVar<VeachVertexGpu> &chain_verts,
    const BufferVar<BidirVertexGpu> &bidir_cam, const BufferVar<BidirVertexGpu> &bidir_light,
    const BufferUInt &rng_state, const BufferUInt &mut_queues, const BufferUInt &mut_counts,
    const BufferFloat2 &norm_sum_buf, const BufferUInt &norm_cnt_buf,
    const Var<RenderKernelParameters> &params, const Var<BidirCameraParams> &cam,
    const UInt &chains, const UInt &max_verts, const UInt &tid,
    PathCoroutineCutPolicy cuts) noexcept {
  const UInt active_n = min(mut_counts.read(0u), chains);
  $if(tid < active_n) {
    const UInt c = mut_queues.read(tid);
    BidirSurfaceContext surf_ctx{scene, params, proj};
    samplers::pcg::Stream rng{};
    rng.state = rng_state.read(c);
    rng.inc = ((c + 1u) << 1u) | 1u;
    const UInt cur_base = c * kVeachMaxVerts;
    const UInt prop_base = (chains + c) * kVeachMaxVerts;
    const auto cur_hdr = cur_hdrs.read(c);
    Var<VeachPathHeaderGpu> prop_hdr = prop_hdrs.read(c);
    Float norm_est = 0.0f;
    const Float acc = veach_mutate_bidir_full(
        scene, surf_ctx, light_meta, params, cam, cfg,
        UInt{kVeachIndirectMinLen}, max_verts,
        bidir_cam, bidir_light, c * max_verts,
        chain_verts, cur_base, cur_hdr, chain_verts, prop_base, prop_hdr,
        norm_est, rng, cuts);
    Float2 na = norm_sum_buf.read(c);
    kahan_add_dsl(na, norm_est);
    norm_sum_buf.write(c, na);
    norm_cnt_buf.write(c, norm_cnt_buf.read(c) + 1u);
    prop_hdrs.write(c, prop_hdr);
    prop_acc.write(c, acc);
    rng_state.write(c, rng.state);
  };
}

} // namespace psycles::render::detail::veach_mlt
