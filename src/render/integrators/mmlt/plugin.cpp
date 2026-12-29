#include "../../schedule/queues/buffer_clear.h"
#include "../../schedule/coro/wavefront_step.h"
#include "../../samplers/pcg.h"
#include "../transport/bidir/wavefront_connect.h"
#include "program.h"
#include "../transport/bidir/transparency.h"
#include "../transport/mlt/metropolis.h"
#include "../../schedule/builder.h"
#include "../../schedule/executor.h"
#include "../../schedule/memory/geometry_replay.h"

#include "../registry/mlt.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace psycles::render::detail {
namespace {

using namespace bidir;
using luisa::compute::isinf;
using luisa::compute::isnan;

using mmlt::MmltChainStateGpu;
using mmlt::MmltWalkStateGpu;

class MmltRunner final : public CustomIntegratorRunner, public RenderMemoryProvider,
                         public DepthSpecializedKernels, public GeometryReplayRunner {
public:
  static constexpr std::string_view key{"mmlt"};

  [[nodiscard]] static std::uint64_t auxiliary_wavefront_frames(
      const AuxiliaryWavefrontRequest &request) noexcept {
    const auto &cfg = request.memory.integrator;
    const auto boot_limit = std::min<std::uint32_t>(
        65536u, std::max(1u, mlt::Batch::staged_lane_limit(cfg)));
    const auto chain_limit = std::min<std::uint32_t>(
        65536u,
        std::max(1u, mlt::Batch::for_render(cfg, false, UINT32_MAX, 0u, 1u).chains));
    const bool shadow_coro = request.has_transparent_surfaces
                                 ? request.residency.active()
                                 : request.residency.rays();
    const bool connect_coro = request.has_transparent_surfaces
                                  ? request.residency.active()
                                  : request.residency.textures;
    return (shadow_coro ? request.bounded_frames(65536u) : 0ull) +
           (connect_coro
                ? request.bounded_frames(boot_limit) +
                      request.bounded_frames(chain_limit)
                : 0ull) +
           ((request.transparent_or_holdout && request.residency.active())
                ? request.bounded_frames(65536u)
                : 0ull);
  }

  MmltRunner(const PathKernelConfig &config,
             const PathKernelExecutorConfig &exec_cfg,
             scene::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera.projection},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _exec_cfg{exec_cfg},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(
            config.scene, config.background_sampling, config.use_light_tree)},
        _surf_opts{make_bidir_surface_context_options(config)} {
    _buffers.splat.compile(_scene->device, _enable_cache);
    if (scheduler::select_subpath_mode(_scene->device, exec_cfg.scheduler) !=
        scheduler::SubpathMode::queued) {
      _program.emplace();
      mmlt::compile_walks(*_program, exec_cfg, _scene, _camera_projection,
                          _light_meta, _int_cfg, _surf_opts);
    } else {
      _tracer.compile_closest(_scene, _enable_cache);
    }
    _tracer.compile_shadow(_scene, _exec_cfg);
    _clear_counts.compile(_scene->device, _enable_cache);
    _clear_values.compile(_scene->device, _enable_cache);
    if (config.transparent_background || bidir_scene_may_have_holdout(*_scene)) {
      _transparency.prepare(_scene, _camera_projection, _light_meta, _exec_cfg, _surf_opts);
    }
  }

  void prepare_depth(std::uint32_t max_bounces) override {
    const auto depth = subpath_depth(max_bounces);
    if (_prepared_depth == depth) { return; }
    compile_kernels(depth + 1u, std::min(depth + 2u, kMaxSubpathVerts),
                    platform::execution_policy(_scene->device).is_scalar_cpu());
    _prepared_depth = depth;
  }

  [[nodiscard]] scheduler::ReplayStages bound_replay_stages() const noexcept override {
    if (!_program) { return {}; }
    const auto shadow_domain = _scene->has_transparent_shadow_materials
                                   ? ResidencyDomain::rays_and_shading
                                   : ResidencyDomain::rays_only;
    const auto connect_domain = _scene->may_have_transparent_surfaces()
                                    ? ResidencyDomain::rays_and_shading
                                    : ResidencyDomain::shading_only;
    auto stages = intersect_domain_replay_stages(
        _program->bound_residency(), _tracer.shadow_bound_residency(), shadow_domain);
    if (_connect_boot_k) {
      stages = intersect_domain_replay_stages(
          stages, _connect_boot_k->bound_residency(), connect_domain);
    }
    if (_connect_chain_k) {
      stages = intersect_domain_replay_stages(
          stages, _connect_chain_k->bound_residency(), connect_domain);
    }
    if (_transparency.is_compiled()) {
      stages = intersect_replay_stages(stages, _transparency.bound_residency());
    }
    return stages;
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    auto plan = _buffers.plan(mlt::planned_batch(request), !_program);
    CoroSchedulerMemoryAccounting acc{plan};
    if (_program) { acc.add_live(_program->device_memory_usage()); }
    acc.add_live(_tracer.shadow_device_memory_usage());
    acc.add_live(_transparency.device_memory_usage());
    const auto target_depth = subpath_depth(request.max_bounces);
    const bool depth_changed = _prepared_depth != target_depth;
    if (_connect_boot_k) {
      if (depth_changed && _program) {
        acc.add_replacement(
            _connect_boot_k->device_memory_usage(),
            quote_connect_boot_memory(target_depth + 1u));
      } else {
        acc.add_live(_connect_boot_k->device_memory_usage(), depth_changed);
      }
    } else if (_program) {
      acc.add_cold(quote_connect_boot_memory(target_depth + 1u));
    }
    if (_connect_chain_k) {
      if (depth_changed && _program) {
        acc.add_replacement(
            _connect_chain_k->device_memory_usage(), quote_connect_chain_memory());
      } else {
        acc.add_live(_connect_chain_k->device_memory_usage(), depth_changed);
      }
    } else if (_program) {
      acc.add_cold(quote_connect_chain_memory());
    }
    acc.finish();
    return plan;
  }

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool) override {
    const bool is_cpu = platform::execution_policy(_scene->device).is_scalar_cpu();
    const auto batch = mlt::Batch::for_render(_int_cfg, is_cpu, std::max(dispatch.pixel_count, 1u),
                                              dispatch.samples, dispatch.parameters.max_bounces);
    const auto [pixel_count, n_boot, boot_tile, num_chains, max_depth] = batch;
    const auto n_mut_per_chain = batch.mutations_per_chain(dispatch.samples);
    const std::uint32_t num_depths = max_depth + 1u;
    const std::uint32_t max_verts = std::min(max_depth + 2u, kMaxSubpathVerts);
    const std::uint32_t boot_shadow_cap = batch.lanes() * 2u;

    LUISA_ASSERT(_prepared_depth == max_depth, "MMLT dispatch depth was not prepared.");
    _buffers.reserve(_scene->device, batch, !_program);
    auto &queue = _buffers.closest;
    auto &paths = _buffers.paths;

    const auto cam_params = build_bidir_camera_params(
        dispatch.parameters, _camera_projection, {dispatch.width, dispatch.height});
    const std::uint32_t batch_seed =
        samplers::pcg::hash(dispatch.parameters.seed ^ (dispatch.sample_first * 0x85ebca6bu + 31u));

    const scheduler::ImmediateWavefront traversal{
        stream, _tracer, _clear_counts, queue.active_a, queue.active_b, queue.trace_rays, queue.trace_hits, _buffers.counters};
    auto walk = [&](std::uint32_t lanes, bool camera, std::uint32_t phase, std::uint32_t offset,
                    std::uint32_t sample_iter) {
      auto &vertices = camera ? paths.cam_verts : paths.light_verts;
      auto &counts = camera ? paths.cam_counts : paths.light_counts;
      if (_program) {
        _program->dispatch(stream, lanes, _buffers.pss_buffer, _buffers.chain_states,
                           _buffers.chain_seeds, paths.chain_depths, vertices, counts,
                           dispatch.parameters, cam_params, lanes,
                           phase, offset, batch_seed, max_verts, camera ? 1u : 0u, sample_iter);
        return;
      }
      auto &init = camera ? _init_cam_k : _init_light_k;
      auto &step = camera ? _walk_cam_k : _walk_light_k;
      _clear_counts(stream, _buffers.counters, 4u);
      stream << (*init)(_buffers.pss_buffer, _buffers.chain_states,
                        _buffers.chain_seeds, paths.chain_depths, vertices, counts,
                        _buffers.walk_states, queue.active_a, queue.trace_rays, _buffers.counters,
                        dispatch.parameters, cam_params, lanes, phase, offset, batch_seed,
                        sample_iter).dispatch(lanes);
      const std::uint32_t extra_steps =
          (_scene->may_have_transparent_surfaces() || bidir_scene_may_have_ray_portal(*_scene))
              ? (dispatch.parameters.transparent_max_bounces + 8u)
              : 0u;
      traversal.walk(1u, max_verts + extra_steps, lanes, [&](std::uint32_t bounce, auto queues) {
        auto [in_idx, out_idx, in_off, out_off] = queues;
        stream << (*step)(_buffers.pss_buffer, _buffers.chain_states, vertices, counts, _buffers.walk_states,
                          in_idx, queue.trace_hits, out_idx, queue.trace_rays, _buffers.counters,
                          in_off, out_off, lanes, dispatch.parameters, cam_params,
                          bounce, phase != 2u ? 1u : 0u, phase != 0u ? 1u : 0u)
                      .dispatch(lanes);
      });
    };
    auto walk_pair = [&](std::uint32_t lanes, std::uint32_t phase, std::uint32_t offset,
                         std::uint32_t sample_iter) {
      walk(lanes, true, phase, offset, sample_iter);
      walk(lanes, false, phase, offset, sample_iter);
    };

    // 1. Bootstrap across all depths
    const std::size_t boot_w_count = static_cast<std::size_t>(n_boot) * num_depths;
    for (std::uint32_t off = 0u; off < n_boot; off += boot_tile) {
      const std::uint32_t cnt = std::min(boot_tile, n_boot - off);
      _clear_values(stream, paths.boot_L, cnt * num_depths * 3u);

      walk_pair(cnt, 0u, off, 0u);

      for (std::uint32_t d = 0u; d < num_depths; ++d) {
        traversal.shadows(_buffers.shadow_items, 2u, boot_shadow_cap, paths.boot_L, dispatch.parameters, [&] {
          _connect_boot_k->dispatch(
              stream, cnt, paths.cam_verts, paths.cam_counts,
              paths.light_verts, paths.light_counts,
              paths.boot_L, _buffers.shadow_items, _buffers.counters, boot_shadow_cap,
              dispatch.parameters, cam_params, off, cnt, batch_seed, d);
        });
      }
      stream << (*_collect_boot_k)(paths.boot_L, _buffers.boot_weights, dispatch.parameters, off, cnt)
                    .dispatch(cnt);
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

    _buffers.splat.clear(stream, pixel_count);
    if (b_total <= 0.0) {
      _buffers.splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                             pixel_count, dispatch.samples, 0.0f, true);
      _transparency.accumulate(stream, _scene, _camera_projection, _light_meta,
                               dispatch, cam_params, _exec_cfg);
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

    _init_seeds.resize(num_chains);
    _init_depths.assign(num_chains, last_nonzero_d);
    for (std::uint32_t c = 0u; c < num_chains; ++c) {
      const double u_d =
          (static_cast<double>(c) + static_cast<double>(samplers::pcg::sample(batch_seed ^ 0x13198a2eu, c))) /
          static_cast<double>(num_chains);
      std::uint32_t depth = last_nonzero_d;
      for (std::uint32_t d = 0u; d < num_depths; ++d) {
        if (b_d[d] > 0.0 && !seed_idx_by_depth[d].empty() && u_d <= depth_cdf[d]) {
          depth = d;
          break;
        }
      }
      const std::uint32_t pick =
          alias_by_depth[depth].sample_host(samplers::pcg::sample(batch_seed ^ 0x03707344u, c));
      _init_depths[c] = depth;
      _init_seeds[c] = mlt_boot_seed(batch_seed, seed_idx_by_depth[depth][pick]);
    }

    // 2. Initialize chains via replay
    _clear_values(stream, _buffers.prop_L, num_chains * 3u);
    stream << _buffers.chain_seeds.view(0u, num_chains).copy_from(_init_seeds.data())
           << paths.chain_depths.view(0u, num_chains).copy_from(_init_depths.data());
    walk_pair(num_chains, 1u, 0u, 0u);
    traversal.shadows(_buffers.shadow_items, 2u, boot_shadow_cap, _buffers.prop_L, dispatch.parameters, [&] {
      _connect_chain_k->dispatch(
          stream, num_chains, _buffers.pss_buffer, _buffers.chain_states,
          paths.cam_verts, paths.cam_counts,
          paths.light_verts, paths.light_counts, _buffers.prop_L,
          _buffers.shadow_items, _buffers.counters, boot_shadow_cap,
          dispatch.parameters, cam_params, num_chains, 1u);
    });
    stream << (*_finish_init_k)(_buffers.chain_states, _buffers.prop_L, num_chains).dispatch(num_chains);

    // 3. Metropolis mutations
    for (std::uint64_t m = 0u; m < n_mut_per_chain; ++m) {
      _clear_values(stream, _buffers.prop_L, num_chains * 3u);
      walk_pair(num_chains, 2u, 0u, static_cast<std::uint32_t>(m + 1u));
          traversal.shadows(_buffers.shadow_items, 2u, boot_shadow_cap, _buffers.prop_L, dispatch.parameters, [&] {
            _connect_chain_k->dispatch(
                stream, num_chains, _buffers.pss_buffer, _buffers.chain_states,
                paths.cam_verts, paths.cam_counts,
                paths.light_verts, paths.light_counts, _buffers.prop_L,
                _buffers.shadow_items, _buffers.counters, boot_shadow_cap,
                dispatch.parameters, cam_params, num_chains, 0u);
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
    _transparency.accumulate(stream, _scene, _camera_projection, _light_meta,
                             dispatch, cam_params, _exec_cfg);
  }

private:
  [[nodiscard]] std::uint32_t connect_boot_max_frames() const noexcept {
    return std::min<std::uint32_t>(
        65536u, std::max(1u, mlt::Batch::staged_lane_limit(_int_cfg)));
  }

  [[nodiscard]] std::uint32_t connect_chain_max_frames() const noexcept {
    return std::min<std::uint32_t>(
        65536u,
        std::max(1u, mlt::Batch::for_render(_int_cfg, false, UINT32_MAX, 0u, 1u).chains));
  }

  auto make_connect_boot_recorder(std::uint32_t num_depths,
                                  const BidirSurfaceContextOptions &connect_surf_opts) const noexcept {
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    return [scene, proj, light_meta, num_depths, connect_surf_opts](
               scheduler::ReplayStages residency) {
      return [scene, proj, light_meta = light_meta.with_residency(residency),
              num_depths, connect_surf_opts = connect_surf_opts.with_residency(residency)](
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
        const UInt lane = dispatch_x();
        $if((lane < boot_cnt) & (d <= params.max_bounces)) {
          const UInt rseed = mlt_boot_seed(batch_seed, boot_off + lane);
          MltReplayStreamAdapter s0{rseed, 0u, kMMLTStreams, 0u};
          (void)s0.next_float();
          (void)s0.next_float();
          const Float u_strat = s0.next_float();
          const UInt n_strat = mlt_mmlt_num_strategies(d);
          const UInt s = min(cast<luisa::uint>(u_strat * cast<float>(n_strat)), n_strat - 1u);
          const UInt t = d + 2u - s;
          $if((t <= cam_counts.read(lane)) &
              (s <= connection_limit(light_meta, light_counts.read(lane)))) {
            MltReplayStreamAdapter s3{rseed, 3u, kMMLTStreams, 0u};
            BidirSurfaceContext surf_ctx{scene, params, proj, connect_surf_opts};
            UInt spx = 0u, spy = 0u;
            Bool is_sp = false;
            bidir_connect_wf_enqueue(
                scene, surf_ctx, light_meta, params, cam,
                light_verts, lane, cam_verts, lane, boot_cnt,
                s, t, false, false, lane * num_depths + d,
                boot_L, shadow_items, counters, 2u, shadow_cap,
                s3, spx, spy, is_sp);
          };
        };
      };
    };
  }

  auto make_connect_chain_recorder(
      const BidirSurfaceContextOptions &connect_surf_opts) const noexcept {
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const float sigma = std::max(_int_cfg.mlt_sigma, 1.0e-5f);
    return [scene, proj, light_meta, sigma, connect_surf_opts](
               scheduler::ReplayStages residency) {
      return [scene, proj, light_meta = light_meta.with_residency(residency),
              sigma, connect_surf_opts = connect_surf_opts.with_residency(residency)](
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
        const UInt c = dispatch_x();
        $if(c < num_chains) {
          auto ch = chains.read(c);
          const UInt s = ch.strat_s;
          const UInt t = ch.strat_t;
          $if((t <= cam_counts.read(c)) &
              (s <= connection_limit(light_meta, light_counts.read(c)))) {
            samplers::pcg::Stream rng{};
            rng.state = ch.rng_state;
            rng.inc = ((c + 1u) << 1u) | 1u;
            PssSamplerDsl sampler{pss, c, num_chains, ch.current_iter, ch.last_large_iter,
                                  ch.max_used_dim, ch.large_step != 0u, is_replay_u != 0u,
                                  ch.replay_seed, &rng, sigma};
            MltStreamAdapter s3{&sampler, 3u, kMMLTStreams, 0u};
            BidirSurfaceContext surf_ctx{scene, params, proj, connect_surf_opts};
            UInt spx = 0u, spy = 0u;
            Bool is_sp = false;
            bidir_connect_wf_enqueue(
                scene, surf_ctx, light_meta, params, cam,
                light_verts, c, cam_verts, c, num_chains,
                s, t, false, false, c,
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
    };
  }

  void compile_kernels(std::uint32_t num_depths, std::uint32_t max_verts, bool is_cpu) {
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const float large_prob = std::clamp(_int_cfg.mlt_large_step_prob, 0.0f, 1.0f);
    const float sigma = std::max(_int_cfg.mlt_sigma, 1.0e-5f);
    const std::uint32_t block_sz = is_cpu ? 64u : 128u;
    const ShaderOption opt{.enable_cache = _enable_cache};

    if (!_program) {
      Kernel1D k = [max_verts, large_prob, sigma, block_sz, init_cam_opts = _surf_opts](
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
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt count,
                       UInt mode,
                       UInt boot_off,
                       UInt batch_seed,
                       UInt sample_iter) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if(lane < count) {
          Var<MmltWalkStateGpu> ws{};
          const mmlt::Walk path{
              pss, chains, cam_verts, cam_counts, ws, lane, count, sigma, init_cam_opts};
          path.start_camera(chain_seeds, chain_depths, params, cam, max_verts, large_prob, mode,
                            boot_off, batch_seed, sample_iter,
                            [&]() noexcept {
                              walks.write(lane, ws);
                              enqueue_walk_ray(ws, lane, active_out, trace_rays, counters, 0u);
                            });
        };
      };
      k.function()->set_name("mmlt_wf_init_cam");
      _init_cam_k = _scene->device.compile(k, opt);
    }

    if (!_program) {
      Kernel1D k = [scene, light_meta, max_verts, sigma, block_sz,
                    init_light_opts = _surf_opts.without_lod_telemetry()](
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
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams>,
                       UInt count,
                       UInt mode,
                       UInt boot_off,
                       UInt batch_seed,
                       UInt sample_iter) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if(lane < count) {
          Var<MmltWalkStateGpu> ws{};
          const mmlt::Walk path{
              pss, chains, light_verts, light_counts, ws, lane, count, sigma, init_light_opts};
          path.start_light(scene, light_meta, params, chain_seeds, max_verts, mode,
                           boot_off, batch_seed, sample_iter,
                           [&]() noexcept {
                             walks.write(lane, ws);
                             enqueue_walk_ray(ws, lane, active_out, trace_rays, counters, 0u);
                           });
        };
      };
      k.function()->set_name("mmlt_wf_init_light");
      _init_light_k = _scene->device.compile(k, opt);
    }

    auto make_walk_kernel = [&](bool is_cam) {
      const auto walk_surf_opts = is_cam ? _surf_opts : _surf_opts.without_lod_telemetry();
      Kernel1D k = [scene, proj, light_meta, sigma, block_sz, is_cam, walk_surf_opts](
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
          auto ws = walks.read(lane);
          const mmlt::Walk path{pss, chains, verts, counts, ws, lane, num_lanes, sigma, walk_surf_opts};
          const auto emit_fn = [&]() noexcept {
            walks.write(lane, ws);
            Float next_t_max = Float{kInfDist};
            if (is_cam && walk_surf_opts.ambient_occlusion_bounce_approximation) {
              const SurfaceHistory nh{ws.history};
              next_t_max = bidir_ao_ray_tmax(
                  scene, params, bidir_is_ao_bounce(nh, params), ws.mis_origin_obj);
            }
            enqueue_walk_ray(ws, lane, active_out, out_rays, counters, out_cnt_off, next_t_max);
          };
          path.shade(is_cam, scene, proj, light_meta, params, cam, cur_idx,
                     is_replay_u != 0u, write_pss_u != 0u, hit, emit_fn, emit_fn);
        };
      };
      k.function()->set_name(is_cam ? "mmlt_wf_walk_cam" : "mmlt_wf_walk_light");
      return _scene->device.compile(k, opt);
    };
    if (!_program) {
      _walk_cam_k = make_walk_kernel(true);
      _walk_light_k = make_walk_kernel(false);
    }

    const auto connect_surf_opts = _surf_opts.without_lod_telemetry();
    const auto connect_domain = _scene->may_have_transparent_surfaces()
                                    ? bidir::ResidencyDomain::rays_and_shading
                                    : bidir::ResidencyDomain::shading_only;
    _connect_boot_k.emplace().compile(
        scene, _exec_cfg, connect_domain,
        "mmlt_wf_connect_boot", block_sz,
        make_connect_boot_recorder(num_depths, connect_surf_opts),
        connect_boot_max_frames(), opt);
    _connect_chain_k.emplace().compile(
        scene, _exec_cfg, connect_domain,
        "mmlt_wf_connect_chain", block_sz,
        make_connect_chain_recorder(connect_surf_opts),
        connect_chain_max_frames(), opt);

    const bool allow_signed = bidir_scene_may_have_ray_portal(*_scene);
    {
      Kernel1D k = [num_depths, block_sz, allow_signed](
                       BufferFloat boot_L, BufferFloat boot_w,
                       Var<RenderKernelParameters> params, UInt off, UInt cnt) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        $if(tid < cnt) {
          UInt d = 0u;
          $while(d < num_depths) {
            Float w = 0.0f;
            $if(d <= params.max_bounces) {
              const UInt idx = (tid * num_depths + d) * 3u;
              const Float3 L = make_float3(boot_L.read(idx + 0u), boot_L.read(idx + 1u), boot_L.read(idx + 2u));
              const Float n_strat = cast<float>(mlt_mmlt_num_strategies(d));
              w = max(0.0f, luminance(allow_signed ? abs(L) : L)) * n_strat;
            };
            boot_w.write((off + tid) * num_depths + d, select(0.0f, w, !isnan(w) & !isinf(w)));
            d += 1u;
          };
        };
      };
      k.function()->set_name("mmlt_wf_collect_boot");
      _collect_boot_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [block_sz, allow_signed](BufferVar<MmltChainStateGpu> chains, BufferFloat prop_L, UInt cnt) noexcept {
        set_block_size(block_sz);
        const UInt c = dispatch_x();
        $if(c < cnt) {
          auto ch = chains.read(c);
          const UInt b = c * 3u;
          const Float3 L = sanitize_radiance(make_float3(
              prop_L.read(b + 0u), prop_L.read(b + 1u), prop_L.read(b + 2u)), allow_signed);
          const Float n_strat = cast<float>(mlt_mmlt_num_strategies(ch.depth));
          ch.cur_L = L * n_strat;
          ch.cur_I = max(0.0f, luminance(allow_signed ? abs(ch.cur_L) : ch.cur_L));
          ch.cur_px = ch.prop_px;
          ch.cur_py = ch.prop_py;
          chains.write(c, ch);
        };
      };
      k.function()->set_name("mmlt_wf_finish_init");
      _finish_init_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = record_metropolis_step<MmltChainStateGpu>(
          sigma, block_sz, [](const auto &chain, const Float3 &raw) {
            return raw * cast<float>(mlt_mmlt_num_strategies(chain.depth));
          },
          allow_signed);
      k.function()->set_name("mmlt_wf_mh_step");
      _mh_step_k = _scene->device.compile(k, opt);
    }
  }

  std::shared_ptr<SceneData> _scene;
  CameraProjection _camera_projection;
  bool _enable_cache{true};
  PathKernelExecutorConfig _exec_cfg{};
  scene::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  BidirSurfaceContextOptions _surf_opts;
  mmlt::Storage _buffers;
  BidirTransparencyPass _transparency;
  std::optional<mmlt::WalkProgram> _program;
  BidirWavefrontTracer _tracer;
  scheduler::BufferClear<luisa::uint> _clear_counts;
  scheduler::BufferClear<float> _clear_values;

  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>, Buffer<luisa::uint>, Buffer<luisa::uint>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<MmltWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceRayGpu>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
      std::uint32_t>> _init_cam_k;
  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>, Buffer<luisa::uint>, Buffer<luisa::uint>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<MmltWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceRayGpu>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
      std::uint32_t>> _init_light_k;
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
  using ConnectBootProg = bidir::ResidencyProgram1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<float>, Buffer<WfShadowItemGpu>, Buffer<luisa::uint>, std::uint32_t,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>;
  using ConnectChainProg = bidir::ResidencyProgram1D<
      Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<float>, Buffer<WfShadowItemGpu>, Buffer<luisa::uint>, std::uint32_t,
      RenderKernelParameters, BidirCameraParams, std::uint32_t, std::uint32_t>;

  [[nodiscard]] luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
  quote_connect_boot_memory(std::uint32_t num_depths) const noexcept {
    if (_boot_quote && _boot_quote_depths == num_depths) {
      return *_boot_quote;
    }
    const auto connect_surf_opts = _surf_opts.without_lod_telemetry();
    const auto connect_domain = _scene->may_have_transparent_surfaces()
                                    ? bidir::ResidencyDomain::rays_and_shading
                                    : bidir::ResidencyDomain::shading_only;
    const std::uint32_t block_sz =
        platform::execution_policy(_scene->device).is_scalar_cpu() ? 64u : 128u;
    const ShaderOption opt{.enable_cache = _enable_cache};
    _boot_quote = ConnectBootProg::quote_memory(
        _scene, _exec_cfg, connect_domain, block_sz,
        make_connect_boot_recorder(num_depths, connect_surf_opts),
        connect_boot_max_frames(), opt);
    _boot_quote_depths = num_depths;
    return *_boot_quote;
  }

  [[nodiscard]] luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
  quote_connect_chain_memory() const noexcept {
    if (!_chain_quote) {
      const auto connect_surf_opts = _surf_opts.without_lod_telemetry();
      const auto connect_domain = _scene->may_have_transparent_surfaces()
                                      ? bidir::ResidencyDomain::rays_and_shading
                                      : bidir::ResidencyDomain::shading_only;
      const std::uint32_t block_sz =
          platform::execution_policy(_scene->device).is_scalar_cpu() ? 64u : 128u;
      const ShaderOption opt{.enable_cache = _enable_cache};
      _chain_quote = ConnectChainProg::quote_memory(
          _scene, _exec_cfg, connect_domain, block_sz,
          make_connect_chain_recorder(connect_surf_opts),
          connect_chain_max_frames(), opt);
    }
    return *_chain_quote;
  }

  std::optional<ConnectBootProg> _connect_boot_k;
  std::optional<ConnectChainProg> _connect_chain_k;
  mutable std::optional<luisa::compute::coro::CoroSchedulerDeviceMemoryUsage> _boot_quote;
  mutable std::uint32_t _boot_quote_depths{};
  mutable std::optional<luisa::compute::coro::CoroSchedulerDeviceMemoryUsage> _chain_quote;
  std::optional<Shader1D<Buffer<float>, Buffer<float>, RenderKernelParameters, std::uint32_t, std::uint32_t>> _collect_boot_k;
  std::optional<Shader1D<Buffer<MmltChainStateGpu>, Buffer<float>, std::uint32_t>> _finish_init_k;
  std::optional<Shader1D<
      Buffer<float>, Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>, Buffer<float>,
      BidirCameraParams, std::uint32_t, float>> _mh_step_k;
  std::uint32_t _prepared_depth{};
  std::vector<luisa::uint> _init_seeds;
  std::vector<luisa::uint> _init_depths;
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_mmlt_integrator_plugin() noexcept {
  return std::make_shared<mlt::Plugin<MmltRunner, mmlt::Storage>>();
}

} // namespace psycles::render::detail
