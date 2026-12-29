// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../samplers/pcg.h"
#include "buffers.h"
#include "full_path.h"
#include "mutations.h"

namespace psycles::render::detail::veach_mlt {

inline void kahan_add_dsl(Float2 &acc, Float val) noexcept {
  const Float y = val - acc.y;
  const Float t = acc.x + y;
  acc.y = (t - acc.x) - y;
  acc.x = t;
}

// The queued reference stores the choice in an int4. Serial and staged
// walkers carry it locally. Analyze the current path once per selection.
[[nodiscard]] inline Int4 choose_mutation(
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
  return make_int4(kind, arg0, arg1, 0);
}

inline void accept_proposal(
    const std::shared_ptr<SceneData> &scene,
    const BufferFloat &splat_rgb, const Var<BidirCameraParams> &cam,
    const BufferVar<VeachVertexGpu> &chain_verts, UInt cur_base, UInt prop_base,
    Var<VeachPathHeaderGpu> &cur_hdr, const Var<VeachPathHeaderGpu> &prop_hdr,
    Float acc, samplers::pcg::Stream &rng) noexcept {
  using luisa::compute::isnan;
  using luisa::compute::isinf;
  const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
  acc = select(0.0f, clamp(acc, 0.0f, 1.0f), !isnan(acc) & !isinf(acc));
  // Unit-luminance splat. The global fp64 b_final is applied once in splat_scale.
  $if((prop_hdr.lum > 0.0f) & (acc > 0.0f)) {
    const UInt ppx = min(cast<luisa::uint>(max(prop_hdr.pixel.x, 0.0f)), cam.window_w - 1u);
    const UInt ppy = min(cast<luisa::uint>(max(prop_hdr.pixel.y, 0.0f)), cam.window_h - 1u);
    atomic_splat_rgb(splat_rgb, ppx, ppy, cam.window_w, cam.window_h,
                     prop_hdr.radiance * (acc / prop_hdr.lum), allow_signed);
  };
  $if((cur_hdr.lum > 0.0f) & (acc < 1.0f)) {
    const UInt cpx = min(cast<luisa::uint>(max(cur_hdr.pixel.x, 0.0f)), cam.window_w - 1u);
    const UInt cpy = min(cast<luisa::uint>(max(cur_hdr.pixel.y, 0.0f)), cam.window_h - 1u);
    atomic_splat_rgb(splat_rgb, cpx, cpy, cam.window_w, cam.window_h,
                     cur_hdr.radiance * ((1.0f - acc) / cur_hdr.lum), allow_signed);
  };

  $if(rng.next_float() < acc) {
    cur_hdr = prop_hdr;
    veach_copy_path(chain_verts, cur_base, chain_verts, prop_base, prop_hdr.len);
  };
}

// Chain indices remain logical addresses across compaction. Only a full
// proposal contributes a normalization sample, including rejected paths.
// One chain chooses one proposal. The cut after the draw partitions
// lanes without consuming an extra random dimension or materializing a
// mutation list. The scalar recorder emits the same branch without a cut.
inline constexpr char mutation_bidir[] = "veach_choose_bidir";
inline constexpr char mutation_lens[] = "veach_choose_lens";
inline constexpr char mutation_caustic[] = "veach_choose_caustic";
inline constexpr char mutation_multichain[] = "veach_choose_multichain";
inline constexpr char mutation_manifold[] = "veach_choose_manifold";

template<typename Observe>
[[nodiscard]] inline Float sample_proposal(
    const std::shared_ptr<SceneData> &scene, const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta, const scene::IntegratorConfig &cfg,
    const Var<RenderKernelParameters> &params, const Var<BidirCameraParams> &cam,
    const BufferVar<VeachVertexGpu> &chain_verts, UInt cur_base, UInt prop_base,
    const Var<VeachPathHeaderGpu> &cur_hdr, Var<VeachPathHeaderGpu> &prop_hdr,
    const BufferVar<VeachVertexGpu> &work_verts, UInt wbase,
    const BufferVar<BidirVertexGpu> &bidir_cam, const BufferVar<BidirVertexGpu> &bidir_light,
    UInt bidir_base, UInt max_verts, samplers::pcg::Stream &rng,
    PathCoroutineCutPolicy cuts, Observe &&observe) noexcept {
  prop_hdr.len = 0u;
  prop_hdr.lum = 0.0f;
  prop_hdr.radiance = make_float3(0.0f);
  Float acc = 0.0f;

  const auto choice = choose_mutation(chain_verts, cur_base, cur_hdr.len, cfg, rng);

  $if(choice.x == 0) {
    maybe_suspend(cuts, mutation_bidir);
    Float norm_est = 0.0f;
    acc = veach_mutate_bidir_full(
        scene, surf_ctx, light_meta, params, cam, cfg,
        UInt{kVeachIndirectMinLen}, max_verts,
        bidir_cam, bidir_light, bidir_base,
        chain_verts, cur_base, cur_hdr,
        chain_verts, prop_base, prop_hdr,
        norm_est, rng, cuts);
    observe(norm_est);
  }
  $elif(choice.x == 1) {
    maybe_suspend(cuts, mutation_lens);
    acc = veach_mutate_lens(
        scene, surf_ctx, light_meta, params, cam, cfg,
        chain_verts, cur_base, cur_hdr,
        chain_verts, prop_base, prop_hdr,
        choice.y, rng, cuts);
  }
  $elif(choice.x == 2) {
    maybe_suspend(cuts, mutation_caustic);
    acc = veach_mutate_caustic(
        scene, surf_ctx, light_meta, params, cam, cfg,
        chain_verts, cur_base, cur_hdr,
        chain_verts, prop_base, prop_hdr,
        choice.y, rng, cuts);
  }
  $elif(choice.x == 3) {
    maybe_suspend(cuts, mutation_multichain);
    acc = veach_mutate_multichain(
        scene, surf_ctx, light_meta, params, cam, cfg,
        chain_verts, cur_base, cur_hdr,
        chain_verts, prop_base, prop_hdr,
        choice.y, rng, cuts);
  }
  $elif(choice.x == 4) {
    maybe_suspend(cuts, mutation_manifold);
    acc = veach_mutate_manifold(
        scene, surf_ctx, light_meta, params, cam, cfg,
        chain_verts, cur_base, cur_hdr,
        chain_verts, prop_base, prop_hdr,
        work_verts, wbase, choice.y, choice.z, rng, cuts);
  };
  return acc;
}

inline void propose_chain(
    const std::shared_ptr<SceneData> &scene, CameraProjection proj,
    const BidirLightMeta &light_meta, const scene::IntegratorConfig &cfg,
    const BufferVar<VeachPathHeaderGpu> &cur_hdrs,
    const BufferVar<VeachPathHeaderGpu> &prop_hdrs,
    const BufferFloat &prop_acc, const BufferVar<VeachVertexGpu> &chain_verts,
    const BufferVar<BidirVertexGpu> &bidir_cam, const BufferVar<BidirVertexGpu> &bidir_light,
    const BufferUInt &rng_state, const BufferVar<VeachVertexGpu> &work_verts,
    const BufferFloat2 &norm_sum_buf, const BufferUInt &norm_cnt_buf,
    const Var<RenderKernelParameters> &params, const Var<BidirCameraParams> &cam,
    UInt chains, UInt max_verts, UInt c, PathCoroutineCutPolicy cuts,
    BidirSurfaceContextOptions surf_opts = {}) noexcept {
  const auto cur_hdr = cur_hdrs.read(c);
  // Acceptance has the same length guard. Inactive chains consume no random
  // dimensions and never publish proposals or normalization estimates.
  $if(cur_hdr.len >= kVeachIndirectMinLen) {
    BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts.without_lod_telemetry()};
    samplers::pcg::Stream rng{};
    rng.state = rng_state.read(c);
    rng.inc = ((c + 1u) << 1u) | 1u;
    Var<VeachPathHeaderGpu> prop_hdr{};
    const Float acc = sample_proposal(
        scene, surf_ctx, light_meta, cfg, params, cam,
        chain_verts, c * kVeachMaxVerts, (chains + c) * kVeachMaxVerts, cur_hdr, prop_hdr,
        work_verts, c * (kMaxManifoldChain + 2u), bidir_cam, bidir_light, c * max_verts,
        max_verts, rng, cuts, [&](Float sample) {
          Float2 sum = norm_sum_buf.read(c);
          kahan_add_dsl(sum, sample);
          norm_sum_buf.write(c, sum);
          norm_cnt_buf.write(c, norm_cnt_buf.read(c) + 1u);
        });
    prop_hdrs.write(c, prop_hdr);
    prop_acc.write(c, acc);
    rng_state.write(c, rng.state);
  }
  $else {
    // The acceptance phase reads one slot per chain on every iteration.
    // Do not publish an earlier proposal for an uninitialized chain.
    prop_hdrs.write(c, Var<VeachPathHeaderGpu>{});
    prop_acc.write(c, 0.0f);
  };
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
    PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none,
    BidirSurfaceContextOptions surf_opts = {}) noexcept {
  const UInt active_n = min(mut_counts.read(0u), chains);
  $if(tid < active_n) {
    const UInt c = mut_queues.read(tid);
    BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts.without_lod_telemetry()};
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
