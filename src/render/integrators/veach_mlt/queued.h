// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "proposal.h"
#include "../../schedule/executor.h"

#include <array>
#include <optional>

namespace psycles::render::detail::veach_mlt {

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
    const UInt &chains, const UInt &max_verts, const UInt &tid) noexcept {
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
        norm_est, rng);
    Float2 na = norm_sum_buf.read(c);
    kahan_add_dsl(na, norm_est);
    norm_sum_buf.write(c, na);
    norm_cnt_buf.write(c, norm_cnt_buf.read(c) + 1u);
    prop_hdrs.write(c, prop_hdr);
    prop_acc.write(c, acc);
    rng_state.write(c, rng.state);
  };
}

// Independent explicit wavefront reference. The staged program neither
// compiles these kernels nor allocates their dispatch buffers.
class QueuedProposals {
  using ClearCountsKernelT = Shader1D<Buffer<luisa::uint>>;
  using PickKernelT = Shader1D<
      Buffer<VeachPathHeaderGpu>, Buffer<VeachPathHeaderGpu>, Buffer<float>,
      Buffer<VeachVertexGpu>, Buffer<luisa::uint>, Buffer<luisa::int4>,
      Buffer<luisa::uint>, Buffer<luisa::uint>, std::uint32_t>;
  using StepBidirKernelT = Shader1D<
      Buffer<VeachPathHeaderGpu>, Buffer<VeachPathHeaderGpu>, Buffer<float>,
      Buffer<VeachVertexGpu>, Buffer<BidirVertexGpu>, Buffer<BidirVertexGpu>,
      Buffer<luisa::uint>,
      Buffer<luisa::uint>, Buffer<luisa::uint>,
      Buffer<luisa::float2>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams, std::uint32_t>;
  using StepPerturbKernelT = Shader1D<
      Buffer<VeachPathHeaderGpu>, Buffer<VeachPathHeaderGpu>, Buffer<float>,
      Buffer<VeachVertexGpu>, Buffer<VeachVertexGpu>,
      Buffer<luisa::uint>, Buffer<luisa::int4>,
      Buffer<luisa::uint>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams, std::uint32_t>;

  std::optional<ClearCountsKernelT> _clear_counts_k;
  std::optional<PickKernelT> _pick_kernel;
  std::optional<StepBidirKernelT> _step_bidir_kernel;
  std::array<std::optional<StepPerturbKernelT>, mutation_classes - 1u> _perturb;
  std::uint32_t _stride{};

public:
  void prepare(const std::shared_ptr<SceneData> &scene, CameraProjection proj,
               const BidirLightMeta &light_meta, const scene::IntegratorConfig &cfg,
               std::uint32_t max_verts, const ShaderOption &opt) {
    constexpr std::uint32_t block_sz = 128u;
    auto &device = scene->device;
    if (_stride != max_verts) {
      _step_bidir_kernel.reset();
      _stride = max_verts;
    }
    if (!_clear_counts_k) {
      Kernel1D ck = [](BufferUInt counts) noexcept {
        set_block_size(32u);
        const UInt i = dispatch_x();
        $if(i < mutation_classes) {
          counts.write(i, 0u);
        };
      };
      ck.function()->set_name("veach_clear_mut_counts");
      _clear_counts_k = device.compile(ck, opt);
    }

    if (!_pick_kernel) {
      Kernel1D pk = [cfg](BufferVar<VeachPathHeaderGpu> cur_hdrs,
                          BufferVar<VeachPathHeaderGpu> prop_hdrs,
                          BufferFloat prop_acc,
                          BufferVar<VeachVertexGpu> chain_verts,
                          BufferUInt rng_state,
                          BufferVar<luisa::int4> mut_info,
                          BufferUInt mut_queues,
                          BufferUInt mut_counts,
                          UInt chains) noexcept {
        set_block_size(block_sz);
        const UInt c = dispatch_x();
        $if(c < chains) {
          Var<VeachPathHeaderGpu> ph{};
          ph.len = 0u;
          ph.lum = 0.0f;
          ph.radiance = make_float3(0.0f);
          prop_hdrs.write(c, ph);
          prop_acc.write(c, 0.0f);

          Int4 choice = make_int4(-1, -1, -1, 0);
          const auto cur_hdr = cur_hdrs.read(c);
          $if(cur_hdr.len >= kVeachIndirectMinLen) {
            samplers::pcg::Stream rng{};
            rng.state = rng_state.read(c);
            rng.inc = ((c + 1u) << 1u) | 1u;
            const UInt cur_base = c * kVeachMaxVerts;
            choice = choose_mutation(chain_verts, cur_base, cur_hdr.len, cfg, rng);
            rng_state.write(c, rng.state);
          };
          mut_info.write(c, choice);
          $if(choice.x >= 0) {
            const auto kind = cast<luisa::uint>(choice.x);
            const UInt slot = mut_counts.atomic(kind).fetch_add(1u);
            mut_queues.write(kind * chains + slot, c);
          };
        };
      };
      pk.function()->set_name("veach_step_pick");
      _pick_kernel = device.compile(pk, opt);
    }

    if (!_step_bidir_kernel) {
      Kernel1D sb = [scene, proj, light_meta, cfg, max_verts](
                        BufferVar<VeachPathHeaderGpu> cur_hdrs,
                        BufferVar<VeachPathHeaderGpu> prop_hdrs,
                        BufferFloat prop_acc,
                        BufferVar<VeachVertexGpu> chain_verts,
                        BufferVar<BidirVertexGpu> bidir_cam,
                        BufferVar<BidirVertexGpu> bidir_light,
                        BufferUInt rng_state,
                        BufferUInt mut_queues,
                        BufferUInt mut_counts,
                        BufferFloat2 norm_sum_buf,
                        BufferUInt norm_cnt_buf,
                        Var<RenderKernelParameters> params,
                        Var<BidirCameraParams> cam,
                        UInt chains) noexcept {
        set_block_size(block_sz);
        propose_bidir(
            scene, proj, light_meta, cfg, cur_hdrs, prop_hdrs, prop_acc, chain_verts,
            bidir_cam, bidir_light, rng_state, mut_queues, mut_counts, norm_sum_buf,
            norm_cnt_buf, params, cam, chains, max_verts, dispatch_x());
      };
      sb.function()->set_name("veach_step_bidir");
      _step_bidir_kernel = device.compile(sb, opt);
    }

    constexpr std::array names{"veach_step_lens", "veach_step_caustic",
                               "veach_step_multichain", "veach_step_manifold"};
    static_assert(names.size() == mutation_classes - 1u);
    for (std::uint32_t kind = 1u; kind < mutation_classes; ++kind) {
      auto &kernel = _perturb[kind - 1u];
      if (kernel) { continue; }
      Kernel1D step = [scene, proj, light_meta, cfg, kind](
                        BufferVar<VeachPathHeaderGpu> cur_hdrs,
                        BufferVar<VeachPathHeaderGpu> prop_hdrs,
                        BufferFloat prop_acc,
                        BufferVar<VeachVertexGpu> chain_verts,
                        BufferVar<VeachVertexGpu> work_verts,
                        BufferUInt rng_state,
                        BufferVar<luisa::int4> mut_info,
                        BufferUInt mut_queues,
                        BufferUInt mut_counts,
                        Var<RenderKernelParameters> params,
                        Var<BidirCameraParams> cam,
                        UInt chains) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt active_n = min(mut_counts.read(kind), chains);
        $if(tid < active_n) {
          const UInt c = mut_queues.read(chains * kind + tid);
          const auto info = mut_info.read(c);
          BidirSurfaceContext surf_ctx{scene, params, proj};
          samplers::pcg::Stream rng{};
          rng.state = rng_state.read(c);
          rng.inc = ((c + 1u) << 1u) | 1u;
          const UInt cur_base = c * kVeachMaxVerts;
          const UInt prop_base = (chains + c) * kVeachMaxVerts;
          const auto cur_hdr = cur_hdrs.read(c);
          Var<VeachPathHeaderGpu> prop_hdr = prop_hdrs.read(c);
          const auto apply = [&](auto mutate) {
            return mutate(scene, surf_ctx, light_meta, params, cam, cfg,
                          chain_verts, cur_base, cur_hdr, chain_verts, prop_base,
                          prop_hdr, info.y, rng, PathCoroutineCutPolicy::none);
          };
          // kind is a recording-time value, independent of the chain data.
          const auto acc = [&]() -> Float {
            if (kind == 1u) { return apply(veach_mutate_lens); }
            if (kind == 2u) { return apply(veach_mutate_caustic); }
            if (kind == 3u) { return apply(veach_mutate_multichain); }
            return veach_mutate_manifold(
                scene, surf_ctx, light_meta, params, cam, cfg, chain_verts, cur_base,
                cur_hdr, chain_verts, prop_base, prop_hdr, work_verts,
                c * (kMaxManifoldChain + 2u), info.y, info.z, rng);
          }();
          prop_hdrs.write(c, prop_hdr);
          prop_acc.write(c, acc);
          rng_state.write(c, rng.state);
        };
      };
      step.function()->set_name(names[kind - 1u]);
      kernel = device.compile(step, opt);
    }
  }

  void propose(Stream &stream, const PathKernelDispatch &dispatch, const BidirCameraParams &cam_params,
               Shape shape, Buffers &storage) {
    const auto num_chains = shape.batch.chains;
    stream << (*_clear_counts_k)(storage.mut_counts).dispatch(mutation_classes)
           << (*_pick_kernel)(storage.cur_headers, storage.prop_headers, storage.prop_acc,
                              storage.chain_verts, storage.chain_rng_state, storage.chain_mut_info,
                              storage.mut_queues, storage.mut_counts, num_chains)
                  .dispatch(num_chains);
    stream << (*_step_bidir_kernel)(
                  storage.cur_headers, storage.prop_headers, storage.prop_acc,
                  storage.chain_verts, storage.bidir_cam, storage.bidir_light,
                  storage.chain_rng_state, storage.mut_queues, storage.mut_counts,
                  storage.chain_norm_sum, storage.chain_norm_cnt,
                  dispatch.parameters, cam_params, num_chains)
                  .dispatch(num_chains);
    for (auto &kernel : _perturb) {
      stream << (*kernel)(storage.cur_headers, storage.prop_headers, storage.prop_acc,
                          storage.chain_verts, storage.work_verts,
                          storage.chain_rng_state, storage.chain_mut_info,
                          storage.mut_queues, storage.mut_counts,
                          dispatch.parameters, cam_params, num_chains)
                    .dispatch(num_chains);
    }
  }
};

} // namespace psycles::render::detail::veach_mlt
