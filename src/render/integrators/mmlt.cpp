#include "../schedule/coro/wavefront_step.h"
#include "../transport/bidir_wavefront_connect.h"
#include "mmlt/walk.h"
#include "../schedule/builder.h"
#include "../schedule/executor.h"

#include <psycles/render/integrators/integrator.h>

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace psycles::luisa_backend::detail {
namespace {

using namespace bidir;
using luisa::compute::isinf;
using luisa::compute::isnan;

using mmlt::MmltChainStateGpu;
using mmlt::MmltWalkStateGpu;

class MmltRunner final : public CustomIntegratorRunner, public RenderMemoryProvider {
public:
  MmltRunner(const PathKernelConfig &config,
             const PathKernelExecutorConfig &exec_cfg,
             contract::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera_projection},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(*config.scene)} {}

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return _buffers.plan(mlt::planned_batch(request), true);
  }

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool) override {
    const bool is_cpu = execution_policy(_scene->device).is_scalar_cpu();
    const auto batch = mlt::Batch::for_render(_int_cfg, is_cpu, std::max(dispatch.pixel_count, 1u),
                                              dispatch.samples, dispatch.parameters.max_bounces);
    const auto [pixel_count, n_boot, boot_tile, num_chains, max_depth] = batch;
    const auto n_mut_per_chain = batch.mutations_per_chain(dispatch.samples);
    const std::uint32_t num_depths = max_depth + 1u;
    const std::uint32_t max_verts = std::min(max_depth + 2u, kMaxSubpathVerts);
    const std::uint32_t boot_shadow_cap = batch.lanes() * 2u;

    _tracer.initialize(_scene, _enable_cache);
    _buffers.reserve(_scene->device, batch, true, _enable_cache);
    auto &queue = _buffers.closest;
    auto &paths = _buffers.paths;
    ensure_kernels(max_depth, num_depths, max_verts, is_cpu);

    const auto cam_params = build_bidir_camera_params(
        dispatch.parameters, _camera_projection, {dispatch.width, dispatch.height});
    const std::uint32_t batch_seed =
        host_pcg_hash32(dispatch.parameters.seed ^ (dispatch.sample_first * 0x85ebca6bu + 31u));

    const scheduler::ImmediateWavefront traversal{
        stream, _tracer, queue.active_a, queue.active_b, queue.trace_rays, queue.trace_hits, _buffers.counters};
    auto run_subpath_walks = [&](std::uint32_t lanes, bool is_cam, bool is_replay, bool write_pss) {
      auto &walk = is_cam ? _walk_cam_k : _walk_light_k;
      auto &vertices = is_cam ? paths.cam_verts : paths.light_verts;
      auto &counts = is_cam ? paths.cam_counts : paths.light_counts;
      traversal.walk(1u, max_verts, lanes, [&](std::uint32_t bounce, auto step) {
        auto [in_idx, out_idx, in_off, out_off] = step;
        stream << (*walk)(_buffers.pss_buffer, _buffers.chain_states, vertices, counts, _buffers.walk_states,
                          in_idx, queue.trace_hits, out_idx, queue.trace_rays, _buffers.counters,
                          in_off, out_off, lanes, dispatch.parameters, cam_params,
                          bounce, is_replay ? 1u : 0u, write_pss ? 1u : 0u)
                      .dispatch(lanes);
      });
    };

    // 1. Bootstrap across all depths
    const std::size_t boot_w_count = static_cast<std::size_t>(n_boot) * num_depths;
    for (std::uint32_t off = 0u; off < n_boot; off += boot_tile) {
      const std::uint32_t cnt = std::min(boot_tile, n_boot - off);
      _tracer.clear_f32(stream, paths.boot_L, cnt * num_depths * 3u);

      _tracer.clear_u32(stream, _buffers.counters, 4u);
      stream << (*_init_cam_k)(_buffers.pss_buffer, _buffers.chain_states, _buffers.chain_seeds, paths.chain_depths,
                               paths.cam_verts, paths.cam_counts, _buffers.walk_states, queue.active_a, queue.trace_rays, _buffers.counters,
                               cam_params, cnt, 0u, off, batch_seed)
                    .dispatch(cnt);
      run_subpath_walks(cnt, true, true, false);

      _tracer.clear_u32(stream, _buffers.counters, 4u);
      stream << (*_init_light_k)(_buffers.pss_buffer, _buffers.chain_states, _buffers.chain_seeds, paths.chain_depths,
                                 paths.light_verts, paths.light_counts, _buffers.walk_states, queue.active_a, queue.trace_rays, _buffers.counters,
                                 cam_params, cnt, 0u, off, batch_seed)
                    .dispatch(cnt);
      run_subpath_walks(cnt, false, true, false);

      for (std::uint32_t d = 0u; d < num_depths; ++d) {
        traversal.shadows(_buffers.shadow_items, 2u, boot_shadow_cap, paths.boot_L, [&] {
          stream << (*_connect_boot_k)(paths.cam_verts, paths.cam_counts, paths.light_verts, paths.light_counts,
                                       paths.boot_L, _buffers.shadow_items, _buffers.counters, boot_shadow_cap,
                                       dispatch.parameters, cam_params, off, cnt, batch_seed, d)
                        .dispatch(cnt);
        });
      }
      stream << (*_collect_boot_k)(paths.boot_L, _buffers.boot_weights, off, cnt).dispatch(cnt);
    }

    std::vector<float> host_weights(boot_w_count, 0.0f);
    stream << _buffers.boot_weights.view(0u, boot_w_count).copy_to(host_weights.data()) << synchronize();

    std::vector<double> b_d(num_depths, 0.0);
    double b_total = 0.0;
    std::vector<HostAliasTable> alias_by_depth(num_depths);
    std::vector<std::vector<std::uint32_t>> seed_idx_by_depth(num_depths);
    for (std::uint32_t d = 0u; d < num_depths; ++d) {
      double sum_d = 0.0;
      std::vector<float> w_d;
      for (std::uint32_t i = 0u; i < n_boot; ++i) {
        const float w = host_weights[static_cast<std::size_t>(i) * num_depths + d];
        if (w > 0.0f && std::isfinite(w)) {
          sum_d += static_cast<double>(w);
          w_d.push_back(w);
          seed_idx_by_depth[d].push_back(i);
        }
      }
      b_d[d] = sum_d / static_cast<double>(n_boot);
      b_total += b_d[d];
      if (!w_d.empty()) {
        alias_by_depth[d].build(w_d);
      }
    }

    _buffers.splat.clear(stream);
    if (b_total <= 0.0) {
      _buffers.splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                             pixel_count, dispatch.samples, 0.0f, true);
      return;
    }

    std::vector<double> depth_cdf(num_depths, 0.0);
    double running = 0.0;
    std::uint32_t last_nonzero_d = 0u;
    for (std::uint32_t d = 0u; d < num_depths; ++d) {
      if (b_d[d] > 0.0 && !seed_idx_by_depth[d].empty()) {
        running += b_d[d] / b_total;
        last_nonzero_d = d;
      }
      depth_cdf[d] = running;
    }
    depth_cdf[last_nonzero_d] = 1.0;

    std::vector<luisa::uint> init_seeds(num_chains, 0u);
    std::vector<luisa::uint> init_depths(num_chains, last_nonzero_d);
    for (std::uint32_t c = 0u; c < num_chains; ++c) {
      const double u_d =
          (static_cast<double>(c) + static_cast<double>(host_hash_float(batch_seed ^ 0x13198a2eu, c))) /
          static_cast<double>(num_chains);
      std::uint32_t depth = last_nonzero_d;
      for (std::uint32_t d = 0u; d < num_depths; ++d) {
        if (b_d[d] > 0.0 && !seed_idx_by_depth[d].empty() && u_d <= depth_cdf[d]) {
          depth = d;
          break;
        }
      }
      const std::uint32_t pick = alias_by_depth[depth].sample_host(host_hash_float(batch_seed ^ 0x03707344u, c));
      init_depths[c] = depth;
      init_seeds[c] = host_mlt_boot_seed(batch_seed, seed_idx_by_depth[depth][pick]);
    }

    // 2. Initialize chains via replay
    _tracer.clear_f32(stream, _buffers.prop_L, num_chains * 3u);
    stream << _buffers.chain_seeds.view(0u, num_chains).copy_from(init_seeds.data())
           << paths.chain_depths.view(0u, num_chains).copy_from(init_depths.data());
    _tracer.clear_u32(stream, _buffers.counters, 4u);
    stream << (*_init_cam_k)(_buffers.pss_buffer, _buffers.chain_states, _buffers.chain_seeds, paths.chain_depths,
                             paths.cam_verts, paths.cam_counts, _buffers.walk_states, queue.active_a, queue.trace_rays, _buffers.counters,
                             cam_params, num_chains, 1u, 0u, batch_seed)
                  .dispatch(num_chains);
    run_subpath_walks(num_chains, true, true, true);
    _tracer.clear_u32(stream, _buffers.counters, 4u);
    stream << (*_init_light_k)(_buffers.pss_buffer, _buffers.chain_states, _buffers.chain_seeds, paths.chain_depths,
                               paths.light_verts, paths.light_counts, _buffers.walk_states, queue.active_a, queue.trace_rays, _buffers.counters,
                               cam_params, num_chains, 1u, 0u, batch_seed)
                  .dispatch(num_chains);
    run_subpath_walks(num_chains, false, true, true);
    traversal.shadows(_buffers.shadow_items, 2u, boot_shadow_cap, _buffers.prop_L, [&] {
      stream << (*_connect_chain_k)(_buffers.pss_buffer, _buffers.chain_states, paths.cam_verts, paths.cam_counts,
                                    paths.light_verts, paths.light_counts, _buffers.prop_L,
                                    _buffers.shadow_items, _buffers.counters, boot_shadow_cap,
                                    dispatch.parameters, cam_params, num_chains, 1u)
                    .dispatch(num_chains);
    });
    stream << (*_finish_init_k)(_buffers.chain_states, _buffers.prop_L, num_chains).dispatch(num_chains);

    // 3. Metropolis mutations
    for (std::uint64_t m = 0u; m < n_mut_per_chain; ++m) {
      _tracer.clear_f32(stream, _buffers.prop_L, num_chains * 3u);
      _tracer.clear_u32(stream, _buffers.counters, 4u);
      stream << (*_init_cam_k)(_buffers.pss_buffer, _buffers.chain_states, _buffers.chain_seeds, paths.chain_depths,
                               paths.cam_verts, paths.cam_counts, _buffers.walk_states, queue.active_a, queue.trace_rays, _buffers.counters,
                               cam_params, num_chains, 2u, 0u, batch_seed)
                    .dispatch(num_chains);
      run_subpath_walks(num_chains, true, false, true);
      _tracer.clear_u32(stream, _buffers.counters, 4u);
      stream << (*_init_light_k)(_buffers.pss_buffer, _buffers.chain_states, _buffers.chain_seeds, paths.chain_depths,
                                 paths.light_verts, paths.light_counts, _buffers.walk_states, queue.active_a, queue.trace_rays, _buffers.counters,
                                 cam_params, num_chains, 2u, 0u, batch_seed)
                    .dispatch(num_chains);
      run_subpath_walks(num_chains, false, false, true);
      traversal.shadows(_buffers.shadow_items, 2u, boot_shadow_cap, _buffers.prop_L, [&] {
        stream << (*_connect_chain_k)(_buffers.pss_buffer, _buffers.chain_states, paths.cam_verts, paths.cam_counts,
                                      paths.light_verts, paths.light_counts, _buffers.prop_L,
                                      _buffers.shadow_items, _buffers.counters, boot_shadow_cap,
                                      dispatch.parameters, cam_params, num_chains, 0u)
                      .dispatch(num_chains);
      });
      stream << (*_mh_step_k)(_buffers.splat.buffer(), _buffers.pss_buffer, _buffers.chain_states, _buffers.prop_L,
                              cam_params, num_chains, static_cast<float>(b_total))
                    .dispatch(num_chains);
      if ((m + 1u) % 64u == 0u) {
        stream << synchronize();
      }
    }

    _buffers.splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                           pixel_count, dispatch.samples, batch.splat_scale(dispatch.samples), true);
  }

private:
  void ensure_kernels(std::uint32_t max_depth,
                      std::uint32_t num_depths,
                      std::uint32_t max_verts,
                      bool is_cpu) {
    if (_connect_chain_k && _compiled_max_verts == max_verts) {
      return;
    }
    _compiled_max_verts = max_verts;
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const float large_prob = std::clamp(_int_cfg.mlt_large_step_prob, 0.0f, 1.0f);
    const float sigma = std::max(_int_cfg.mlt_sigma, 1.0e-5f);
    const std::uint32_t block_sz = is_cpu ? 64u : 128u;
    const ShaderOption opt{.enable_cache = _enable_cache};

    {
      Kernel1D k = [max_verts, large_prob, sigma, block_sz](
                       BufferVar<PrimarySampleGpu> pss,
                       BufferVar<MmltChainStateGpu> chains,
                       BufferUInt chain_seeds,
                       BufferUInt chain_depths,
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferUInt cam_counts,
                       BufferVar<MmltWalkStateGpu> walks,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> trace_rays,
                       BufferUInt counters,
                       Var<BidirCameraParams> cam,
                       UInt count,
                       UInt mode,
                       UInt boot_off,
                       UInt batch_seed) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if(lane < count) {
          const mmlt::Walk path{pss, chains, cam_verts, cam_counts, walks, lane, count, sigma};
          path.start_camera(chain_seeds, chain_depths, cam, max_verts, large_prob, mode,
                            boot_off, batch_seed, [&](const auto &ray) noexcept {
                              const UInt slot = counters.atomic(0u).fetch_add(1u);
                              active_out.write(slot, lane);
                              trace_rays.write(slot, ray);
                            });
        };
      };
      k.function()->set_name("mmlt_wf_init_cam");
      _init_cam_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [scene, light_meta, max_verts, sigma, block_sz](
                       BufferVar<PrimarySampleGpu> pss,
                       BufferVar<MmltChainStateGpu> chains,
                       BufferUInt chain_seeds,
                       BufferUInt,
                       BufferVar<BidirVertexGpu> light_verts,
                       BufferUInt light_counts,
                       BufferVar<MmltWalkStateGpu> walks,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> trace_rays,
                       BufferUInt counters,
                       Var<BidirCameraParams>,
                       UInt count,
                       UInt mode,
                       UInt boot_off,
                       UInt batch_seed) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if(lane < count) {
          const mmlt::Walk path{pss, chains, light_verts, light_counts, walks, lane, count, sigma};
          path.start_light(scene, light_meta, chain_seeds, max_verts, mode,
                           boot_off, batch_seed, [&](const auto &ray) noexcept {
                             const UInt slot = counters.atomic(0u).fetch_add(1u);
                             active_out.write(slot, lane);
                             trace_rays.write(slot, ray);
                           });
        };
      };
      k.function()->set_name("mmlt_wf_init_light");
      _init_light_k = _scene->device.compile(k, opt);
    }

    auto make_walk_kernel = [&](bool is_cam) {
      Kernel1D k = [scene, proj, light_meta, sigma, block_sz, is_cam](
                       BufferVar<PrimarySampleGpu> pss,
                       BufferVar<MmltChainStateGpu> chains,
                       BufferVar<BidirVertexGpu> verts,
                       BufferUInt counts,
                       BufferVar<MmltWalkStateGpu> walks,
                       BufferUInt active_in,
                       BufferVar<WfTraceHitGpu> trace_hits,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> out_rays,
                       BufferUInt counters,
                       UInt in_cnt_off,
                       UInt out_cnt_off,
                       UInt num_lanes,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt cur_idx,
                       UInt is_replay_u,
                       UInt write_pss_u) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt active_n = min(counters.read(in_cnt_off), num_lanes);
        $if(tid < active_n) {
          const UInt lane = active_in.read(tid);
          const auto hit = trace_hits.read(tid);
          const mmlt::Walk path{pss, chains, verts, counts, walks, lane, num_lanes, sigma};
          path.shade(is_cam, scene, proj, light_meta, params, cam, cur_idx,
                     is_replay_u != 0u, write_pss_u != 0u, hit, [&](const auto &ray) noexcept {
                       const UInt slot = counters.atomic(out_cnt_off).fetch_add(1u);
                       active_out.write(slot, lane);
                       out_rays.write(slot, ray);
                     });
        };
      };
      k.function()->set_name(is_cam ? "mmlt_wf_walk_cam" : "mmlt_wf_walk_light");
      return _scene->device.compile(k, opt);
    };
    _walk_cam_k = make_walk_kernel(true);
    _walk_light_k = make_walk_kernel(false);

    {
      Kernel1D k = [scene, proj, light_meta, num_depths, block_sz](
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferUInt cam_counts,
                       BufferVar<BidirVertexGpu> light_verts,
                       BufferUInt light_counts,
                       BufferFloat boot_L,
                       BufferVar<WfShadowItemGpu> shadow_items,
                       BufferUInt counters,
                       UInt shadow_cap,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt boot_off,
                       UInt boot_cnt,
                       UInt batch_seed,
                       UInt d) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if(lane < boot_cnt) {
          const UInt rseed = dsl_mlt_boot_seed(batch_seed, boot_off + lane);
          MltReplayStreamAdapter s0{rseed, 0u, kMMLTStreams, 0u};
          (void)s0.next_float();
          (void)s0.next_float();
          const Float u_strat = s0.next_float();
          const UInt n_strat = mlt_mmlt_num_strategies(d);
          const UInt s = min(cast<luisa::uint>(u_strat * cast<float>(n_strat)), n_strat - 1u);
          const UInt t = d + 2u - s;
          $if((t <= cam_counts.read(lane)) & (s <= light_counts.read(lane))) {
            MltReplayStreamAdapter s3{rseed, 3u, kMMLTStreams, 0u};
            BidirSurfaceContext surf_ctx{scene, params, proj};
            UInt spx = 0u, spy = 0u;
            Bool is_sp = false;
            bidir_connect_wf_enqueue(
                scene, surf_ctx, light_meta, params, cam,
                light_verts, lane, cam_verts, lane, boot_cnt,
                s, t, Bool{false}, Bool{false}, lane * num_depths + d,
                boot_L, shadow_items, counters, 2u, shadow_cap,
                s3, spx, spy, is_sp);
          };
        };
      };
      k.function()->set_name("mmlt_wf_connect_boot");
      _connect_boot_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [scene, proj, light_meta, sigma, block_sz](
                       BufferVar<PrimarySampleGpu> pss,
                       BufferVar<MmltChainStateGpu> chains,
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferUInt cam_counts,
                       BufferVar<BidirVertexGpu> light_verts,
                       BufferUInt light_counts,
                       BufferFloat prop_L,
                       BufferVar<WfShadowItemGpu> shadow_items,
                       BufferUInt counters,
                       UInt shadow_cap,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt num_chains,
                       UInt is_replay_u) noexcept {
        set_block_size(block_sz);
        const UInt c = dispatch_x();
        $if(c < num_chains) {
          auto ch = chains.read(c);
          const UInt s = ch.strat_s;
          const UInt t = ch.strat_t;
          $if((t <= cam_counts.read(c)) & (s <= light_counts.read(c))) {
            PcgRngDsl rng{};
            rng.state = ch.rng_state;
            rng.inc = ((c + 1u) << 1u) | 1u;
            PssSamplerDsl sampler{pss, c, num_chains, ch.current_iter, ch.last_large_iter,
                                  ch.max_used_dim, ch.large_step != 0u, is_replay_u != 0u,
                                  ch.replay_seed, &rng, sigma};
            MltStreamAdapter s3{&sampler, 3u, kMMLTStreams, 0u};
            BidirSurfaceContext surf_ctx{scene, params, proj};
            UInt spx = 0u, spy = 0u;
            Bool is_sp = false;
            bidir_connect_wf_enqueue(
                scene, surf_ctx, light_meta, params, cam,
                light_verts, c, cam_verts, c, num_chains,
                s, t, Bool{false}, Bool{false}, c,
                prop_L, shadow_items, counters, 2u, shadow_cap,
                s3, spx, spy, is_sp);
            $if(is_sp) {
              ch.prop_px = spx;
              ch.prop_py = spy;
            };
            ch.rng_state = rng.state;
            ch.max_used_dim = sampler.max_used_dim;
            chains.write(c, ch);
          };
        };
      };
      k.function()->set_name("mmlt_wf_connect_chain");
      _connect_chain_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [num_depths, block_sz](BufferFloat boot_L, BufferFloat boot_w, UInt off, UInt cnt) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        $if(tid < cnt) {
          UInt d = 0u;
          $while(d < num_depths) {
            const UInt idx = (tid * num_depths + d) * 3u;
            const Float3 L = make_float3(boot_L.read(idx + 0u), boot_L.read(idx + 1u), boot_L.read(idx + 2u));
            const Float n_strat = cast<float>(mlt_mmlt_num_strategies(d));
            const Float w = max(0.0f, luminance(L)) * n_strat;
            boot_w.write((off + tid) * num_depths + d, select(0.0f, w, !isnan(w) & !isinf(w)));
            d += 1u;
          };
        };
      };
      k.function()->set_name("mmlt_wf_collect_boot");
      _collect_boot_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [block_sz](BufferVar<MmltChainStateGpu> chains, BufferFloat prop_L, UInt cnt) noexcept {
        set_block_size(block_sz);
        const UInt c = dispatch_x();
        $if(c < cnt) {
          auto ch = chains.read(c);
          const UInt b = c * 3u;
          const Float3 L = sanitize_radiance(make_float3(
              prop_L.read(b + 0u), prop_L.read(b + 1u), prop_L.read(b + 2u)));
          const Float n_strat = cast<float>(mlt_mmlt_num_strategies(ch.depth));
          ch.cur_L = L * n_strat;
          ch.cur_I = max(0.0f, luminance(ch.cur_L));
          ch.cur_px = ch.prop_px;
          ch.cur_py = ch.prop_py;
          chains.write(c, ch);
        };
      };
      k.function()->set_name("mmlt_wf_finish_init");
      _finish_init_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [sigma, block_sz](
                       BufferFloat splat_rgb,
                       BufferVar<PrimarySampleGpu> pss,
                       BufferVar<MmltChainStateGpu> chains,
                       BufferFloat prop_L_buf,
                       Var<BidirCameraParams> cam,
                       UInt cnt,
                       Float b_total) noexcept {
        set_block_size(block_sz);
        const UInt c = dispatch_x();
        $if(c < cnt) {
          auto ch = chains.read(c);
          const UInt b = c * 3u;
          const Float n_strat = cast<float>(mlt_mmlt_num_strategies(ch.depth));
          const Float3 prop_L = sanitize_radiance(make_float3(
              prop_L_buf.read(b + 0u), prop_L_buf.read(b + 1u), prop_L_buf.read(b + 2u)) * n_strat);
          const Float prop_I = max(0.0f, luminance(prop_L));
          const Float acc = select(
              select(0.0f, 1.0f, prop_I > 0.0f),
              min(1.0f, prop_I / max(ch.cur_I, 1.0e-30f)),
              ch.cur_I > 0.0f);

          $if(prop_I > 0.0f) {
            const Float wp = acc * b_total / prop_I;
            atomic_splat_rgb(splat_rgb, ch.prop_px, ch.prop_py, cam.window_w, cam.window_h, prop_L * wp);
          };
          $if(ch.cur_I > 0.0f) {
            const Float wc = (1.0f - acc) * b_total / ch.cur_I;
            atomic_splat_rgb(splat_rgb, ch.cur_px, ch.cur_py, cam.window_w, cam.window_h, ch.cur_L * wc);
          };

          PcgRngDsl rng{};
          rng.state = ch.rng_state;
          rng.inc = ((c + 1u) << 1u) | 1u;
          PssSamplerDsl sampler{pss, c, cnt, ch.current_iter, ch.last_large_iter,
                                ch.max_used_dim, ch.large_step != 0u, false, ch.replay_seed, &rng, sigma};
          $if(rng.next_float() < acc) {
            sampler.accept();
            ch.cur_L = prop_L;
            ch.cur_I = prop_I;
            ch.cur_px = ch.prop_px;
            ch.cur_py = ch.prop_py;
          }
          $else {
            sampler.reject();
          };
          ch.rng_state = rng.state;
          ch.current_iter = sampler.current_iter;
          ch.last_large_iter = sampler.last_large_step_iter;
          ch.max_used_dim = sampler.max_used_dim;
          chains.write(c, ch);
        };
      };
      k.function()->set_name("mmlt_wf_mh_step");
      _mh_step_k = _scene->device.compile(k, opt);
    }
    (void)max_depth;
  }

  std::shared_ptr<LuisaSceneData> _scene;
  CameraProjection _camera_projection;
  bool _enable_cache{true};
  contract::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  mmlt::Storage _buffers;
  BidirWavefrontTracer _tracer;

  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>, Buffer<luisa::uint>, Buffer<luisa::uint>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<MmltWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceRayGpu>, Buffer<luisa::uint>,
      BidirCameraParams, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _init_cam_k;
  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>, Buffer<luisa::uint>, Buffer<luisa::uint>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<MmltWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceRayGpu>, Buffer<luisa::uint>,
      BidirCameraParams, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _init_light_k;
  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<MmltWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceHitGpu>, Buffer<luisa::uint>,
      Buffer<WfTraceRayGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t, std::uint32_t,
      RenderKernelParameters, BidirCameraParams, std::uint32_t, std::uint32_t, std::uint32_t>> _walk_cam_k;
  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<MmltWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceHitGpu>, Buffer<luisa::uint>,
      Buffer<WfTraceRayGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t, std::uint32_t,
      RenderKernelParameters, BidirCameraParams, std::uint32_t, std::uint32_t, std::uint32_t>> _walk_light_k;
  std::optional<Shader1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<float>, Buffer<WfShadowItemGpu>, Buffer<luisa::uint>, std::uint32_t,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _connect_boot_k;
  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<float>, Buffer<WfShadowItemGpu>, Buffer<luisa::uint>, std::uint32_t,
      RenderKernelParameters, BidirCameraParams, std::uint32_t, std::uint32_t>> _connect_chain_k;
  std::optional<Shader1D<Buffer<float>, Buffer<float>, std::uint32_t, std::uint32_t>> _collect_boot_k;
  std::optional<Shader1D<Buffer<MmltChainStateGpu>, Buffer<float>, std::uint32_t>> _finish_init_k;
  std::optional<Shader1D<
      Buffer<float>, Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>, Buffer<float>,
      BidirCameraParams, std::uint32_t, float>> _mh_step_k;
  std::uint32_t _compiled_max_verts{0u};
};

class MmltIntegratorInstance final : public IntegratorInstance {
public:
  explicit MmltIntegratorInstance(contract::IntegratorConfig config) noexcept
      : _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override { return "mmlt"; }
  [[nodiscard]] const contract::IntegratorConfig &config() const noexcept override { return _config; }
  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    return {.supports_direct_light_queue = false,
            .supports_caustics_queue = false,
            .supports_surface_sorting = false,
            .supports_volume_guiding = false,
            .uses_cycles_stage_partition = false};
  }
  void emit_sample(const PathKernelConfig &, PathSampleContext &,
                   PathCoroutineCutPolicy, const SampleCompleteHandler &) const noexcept override {}
  [[nodiscard]] std::shared_ptr<CustomIntegratorRunner>
  create_custom_runner(const PathKernelConfig &config,
                       const PathKernelExecutorConfig &executor_config) const override {
    return std::make_shared<MmltRunner>(config, executor_config, _config);
  }

private:
  contract::IntegratorConfig _config;
};

class MmltPlugin final : public IntegratorPlugin, public RenderMemoryProvider {
public:
  [[nodiscard]] bool uses_wavefront_frames(
      const RenderMemoryRequest &) const noexcept override {
    return false;
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return mmlt::Storage{}.plan(mlt::planned_batch(request), true);
  }

  [[nodiscard]] std::string_view name() const noexcept override { return "mmlt"; }
  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const contract::IntegratorConfig &config) const override {
    return std::make_shared<MmltIntegratorInstance>(config);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_mmlt_integrator_plugin() noexcept {
  return std::make_shared<MmltPlugin>();
}

} // namespace psycles::luisa_backend::detail
