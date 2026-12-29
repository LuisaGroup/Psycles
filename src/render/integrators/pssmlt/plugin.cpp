#include "../../schedule/queues/buffer_clear.h"
#include "../../schedule/coro/wavefront_step.h"
#include "../../samplers/pcg.h"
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

using pssmlt::PssmltChainStateGpu;
using pssmlt::PssmltSubsurfaceExitGpu;
using pssmlt::PssmltSubsurfaceItemGpu;
using pssmlt::PssmltWalkStateGpu;

class PssmltRunner final : public CustomIntegratorRunner, public RenderMemoryProvider,
                           public GeometryReplayRunner {
public:
  static constexpr std::string_view key{"pssmlt"};

  [[nodiscard]] static std::uint64_t auxiliary_wavefront_frames(
      const AuxiliaryWavefrontRequest &request) noexcept {
    return (request.transparent_or_holdout && request.residency.active())
               ? request.bounded_frames(65536u)
               : 0ull;
  }

  PssmltRunner(const PathKernelConfig &config,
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
      pssmlt::compile_walk(*_program, exec_cfg, _scene, _camera_projection,
                           _light_meta, _int_cfg, _surf_opts);
    } else {
      _clear_counts.compile(_scene->device, _enable_cache);
      _tracer.compile_closest(_scene, _enable_cache);
      _tracer.compile_shadow(_scene, _enable_cache);
    }
    compile_kernels(platform::execution_policy(_scene->device).is_scalar_cpu());
    if (config.transparent_background || bidir_scene_may_have_holdout(*_scene)) {
      _transparency.prepare(_scene, _camera_projection, _light_meta, _exec_cfg, _surf_opts);
    }
  }

  [[nodiscard]] scheduler::ReplayStages bound_replay_stages() const noexcept override {
    if (!_program) { return {}; }
    auto stages = _program->bound_residency();
    if (_transparency.is_compiled()) {
      stages = intersect_replay_stages(stages, _transparency.bound_residency());
    }
    return stages;
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    const auto batch = mlt::planned_batch(request);
    auto plan = _buffers.plan(batch, !_program);
    if (!_program && bidir_scene_has_subsurface(*_scene) && batch.pixels) {
      _sss_buffers.plan(plan, batch.lanes());
    }
    CoroSchedulerMemoryAccounting acc{plan};
    if (_program) { acc.add_live(_program->device_memory_usage()); }
    acc.add_live(_transparency.device_memory_usage());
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

    _buffers.reserve(_scene->device, batch, !_program);
    const bool use_sss_queue = !_program && _sss_trace_k.has_value();
    if (use_sss_queue) {
      _sss_buffers.reserve(_scene->device, batch.lanes());
    }

    const auto cam_params = build_bidir_camera_params(
        dispatch.parameters, _camera_projection, {dispatch.width, dispatch.height});
    const std::uint32_t batch_seed =
        samplers::pcg::hash(dispatch.parameters.seed ^ (dispatch.sample_first * 0x9e3779b9u + 17u));

    // Bootstrap, replay and mutation share the same walk. The following
    // command on the stream observes the completed direct-light work.
    auto walk = [&](std::uint32_t lanes, std::uint32_t phase, std::uint32_t offset,
                    std::uint32_t sample_iter) {
      auto &storage = _buffers;
      if (_program) {
        _program->dispatch(stream, lanes, storage.pss_buffer, storage.chain_states,
                           storage.chain_seeds, storage.prop_L,
                           dispatch.parameters, cam_params, lanes, phase, offset, batch_seed,
                           max_depth, sample_iter);
        return;
      }
      auto &queue = storage.closest;
      const scheduler::ImmediateWavefront traversal{
          stream, _tracer, _clear_counts, queue.active_a, queue.active_b,
          queue.trace_rays, queue.trace_hits, storage.counters};
      _clear_counts(stream, storage.counters, 4u);
      stream << (*_start_k)(storage.pss_buffer, storage.chain_states, storage.chain_seeds,
                            storage.walk_states, storage.prop_L, queue.active_a, queue.trace_rays,
                            storage.counters, cam_params, lanes, phase, offset, batch_seed,
                            sample_iter, dispatch.parameters.max_bounces)
                    .dispatch(lanes);
      const std::uint32_t sss_clear_slot = use_sss_queue ? 3u : kInvalidId;
      const std::uint32_t extra_steps =
          (_scene->may_have_transparent_surfaces() || bidir_scene_may_have_ray_portal(*_scene))
              ? (dispatch.parameters.transparent_max_bounces + 8u)
              : 0u;
      traversal.walk(0u, max_depth + 1u + extra_steps, lanes, [&](std::uint32_t d, auto step) {
        traversal.shadows(storage.shadow_items, 2u, lanes, storage.prop_L, dispatch.parameters, [&] {
          auto [in_idx, out_idx, in_off, out_off] = step;
          const std::uint32_t walk_depth = std::min(d, max_depth);
          if (use_sss_queue) {
            stream << (*_bounce_sss_k)(storage.pss_buffer, storage.chain_states,
                                       storage.walk_states, storage.prop_L, in_idx, queue.trace_hits,
                                       out_idx, queue.trace_rays, storage.shadow_items,
                                       _sss_buffers.items, storage.counters, in_off, out_off,
                                       lanes, dispatch.parameters, walk_depth, max_depth, phase)
                          .dispatch(lanes)
                   << (*_sss_trace_k)(storage.chain_states, _sss_buffers.items,
                                      _sss_buffers.exits, storage.counters, lanes, walk_depth, phase)
                          .dispatch(lanes)
                   << (*_sss_shade_k)(storage.pss_buffer, storage.chain_states,
                                      storage.walk_states, storage.prop_L, _sss_buffers.items,
                                      _sss_buffers.exits, out_idx, queue.trace_rays,
                                      storage.shadow_items, storage.counters, out_off, lanes,
                                      dispatch.parameters, walk_depth, phase)
                          .dispatch(lanes);
          } else {
            stream << (*_bounce_k)(storage.pss_buffer, storage.chain_states,
                                   storage.walk_states, storage.prop_L, in_idx, queue.trace_hits,
                                   out_idx, queue.trace_rays, storage.shadow_items, storage.counters,
                                   in_off, out_off, lanes, dispatch.parameters, walk_depth,
                                   max_depth, phase)
                          .dispatch(lanes);
          }
        }, true);
      }, 2u, sss_clear_slot);
    };

    // 1. Bootstrap pass
    for (std::uint32_t off = 0u; off < n_boot; off += boot_tile) {
      const std::uint32_t cnt = std::min(boot_tile, n_boot - off);
      walk(cnt, 0u, off, 0u);
      stream << (*_collect_boot_k)(_buffers.prop_L, _buffers.boot_weights, off, cnt).dispatch(cnt);
    }

    std::vector<float> host_weights(n_boot, 0.0f);
    stream << _buffers.boot_weights.view(0u, n_boot).copy_to(host_weights.data()) << synchronize();

    double sum_w = 0.0;
    for (float w : host_weights) {
      if (w > 0.0f && std::isfinite(w)) {
        sum_w += static_cast<double>(w);
      }
    }
    const float b = static_cast<float>(sum_w / static_cast<double>(n_boot));
    _buffers.splat.clear(stream, pixel_count);
    if (b <= 0.0f) {
      _buffers.splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                             pixel_count, dispatch.samples, 0.0f, true);
      _transparency.accumulate(stream, _scene, _camera_projection, _light_meta,
                               dispatch, cam_params, _exec_cfg);
      return;
    }

    const auto picks = mlt_stratified_resample_indices(
        host_weights, num_chains, batch_seed ^ 0x243f6a88u);
    _init_seeds.resize(num_chains);
    for (std::uint32_t c = 0u; c < num_chains; ++c) {
      _init_seeds[c] = mlt_boot_seed(batch_seed, picks[c]);
    }

    // 2. Initialize chains via replay
    stream << _buffers.chain_seeds.view(0u, num_chains).copy_from(_init_seeds.data());
    walk(num_chains, 1u, 0u, 0u);
    stream << (*_finish_init_k)(_buffers.chain_states, _buffers.prop_L, num_chains).dispatch(num_chains);

    // 3. Metropolis mutations
    for (std::uint64_t m = 0u; m < n_mut_per_chain; ++m) {
      walk(num_chains, 2u, 0u, static_cast<std::uint32_t>(m + 1u));
      stream << (*_mh_step_k)(_buffers.splat.buffer(), _buffers.pss_buffer, _buffers.chain_states, _buffers.prop_L,
                              cam_params, num_chains, b)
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
  void compile_kernels(bool is_cpu) {
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const float large_prob = std::clamp(_int_cfg.mlt_large_step_prob, 0.0f, 1.0f);
    const float sigma = std::max(_int_cfg.mlt_sigma, 1.0e-5f);
    const std::uint32_t block_sz = is_cpu ? 64u : 128u;
    const ShaderOption opt{.enable_cache = _enable_cache};

    if (!_program) {
      Kernel1D k = [large_prob, sigma, block_sz](
                       BufferVar<PrimarySampleGpu> pss,
                       BufferVar<PssmltChainStateGpu> chains,
                       BufferUInt chain_seeds,
                       BufferVar<PssmltWalkStateGpu> walks,
                       BufferFloat prop_L,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> trace_rays,
                       BufferUInt counters,
                       Var<BidirCameraParams> cam,
                       UInt count,
                       UInt mode,
                       UInt boot_off,
                       UInt batch_seed,
                       UInt sample_iter,
                       UInt max_bounces) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if(lane < count) {
          Var<PssmltWalkStateGpu> ws{};
          const pssmlt::Walk path{pss, chains, ws, prop_L, lane, count, sigma};
          path.start(large_prob, chain_seeds, cam, max_bounces, mode, boot_off, batch_seed, sample_iter,
                     [&]() noexcept {
                       walks.write(lane, ws);
                       enqueue_walk_ray(ws, lane, active_out, trace_rays, counters, 0u);
                     });
        };
      };
      k.function()->set_name("pssmlt_wf_start");
      _start_k = _scene->device.compile(k, opt);
    }

    if (!_program) {
      if (bidir_scene_has_subsurface(*scene)) {
        Kernel1D k = [scene, proj, light_meta, sigma, block_sz, surf_opts = _surf_opts](
                         BufferVar<PrimarySampleGpu> pss,
                         BufferVar<PssmltChainStateGpu> chains,
                         BufferVar<PssmltWalkStateGpu> walks,
                         BufferFloat prop_L,
                         BufferUInt active_in,
                         BufferVar<WfTraceHitGpu> trace_hits,
                         BufferUInt active_out,
                         BufferVar<WfTraceRayGpu> out_rays,
                         BufferVar<WfShadowItemGpu> shadow_items,
                         BufferVar<PssmltSubsurfaceItemGpu> sss_items,
                         BufferUInt counters,
                         UInt in_cnt_off,
                         UInt out_cnt_off,
                         UInt count,
                         Var<RenderKernelParameters> params,
                         UInt depth,
                         UInt max_depth,
                         UInt phase) noexcept {
          set_block_size(block_sz);
          const UInt tid = dispatch_x();
          const UInt active_n = min(counters.read(in_cnt_off), count);
          $if(tid < active_n) {
            const UInt lane = active_in.read(tid);
            const auto hit = trace_hits.read(tid);
            auto ws = walks.read(lane);
            const pssmlt::Walk path{pss, chains, ws, prop_L, lane, count, sigma, surf_opts};
            const auto emit_fn = [&]() noexcept {
              walks.write(lane, ws);
              Float next_t_max = Float{kInfDist};
              if (surf_opts.ambient_occlusion_bounce_approximation) {
                const SurfaceHistory nh{ws.history};
                next_t_max = bidir_ao_ray_tmax(
                    scene, params, bidir_is_ao_bounce(nh, params), ws.mis_receiver_obj);
              }
              enqueue_walk_ray(ws, lane, active_out, out_rays, counters, out_cnt_off, next_t_max);
            };
            path.shade(scene, proj, light_meta, params, depth, max_depth, phase != 2u, phase != 0u, hit,
                       emit_fn, emit_fn,
                       [&](const auto &item) noexcept {
                         enqueue_shadow_task(shadow_items, counters, 2u, count, item);
                       },
                       [&](const Var<PssmltSubsurfaceItemGpu> &sss_item) noexcept {
                         walks.write(lane, ws);
                         const UInt slot = counters.atomic(3u).fetch_add(1u);
                         $if(slot < count) {
                           sss_items.write(slot, sss_item);
                         };
                       });
          };
        };
        k.function()->set_name("pssmlt_wf_bounce_compute");
        _bounce_sss_k = _scene->device.compile(k, opt);

        Kernel1D tk = [scene, block_sz](
                          BufferVar<PssmltChainStateGpu> chains,
                          BufferVar<PssmltSubsurfaceItemGpu> sss_items,
                          BufferVar<PssmltSubsurfaceExitGpu> sss_exits,
                          BufferUInt counters,
                          UInt count,
                          UInt depth,
                          UInt phase) noexcept {
          set_block_size(block_sz);
          const UInt tid = dispatch_x();
          const UInt sss_n = min(counters.read(3u), count);
          $if(tid < sss_n) {
            const auto item = sss_items.read(tid);
            const auto ex = pssmlt::Walk::trace_subsurface(
                scene, chains, item, depth, phase != 2u, phase != 0u);
            sss_exits.write(tid, ex);
          };
        };
        tk.function()->set_name("pssmlt_wf_subsurface_trace");
        _sss_trace_k = _scene->device.compile(tk, opt);

        Kernel1D sk = [scene, proj, light_meta, sigma, block_sz, surf_opts = _surf_opts](
                          BufferVar<PrimarySampleGpu> pss,
                          BufferVar<PssmltChainStateGpu> chains,
                          BufferVar<PssmltWalkStateGpu> walks,
                          BufferFloat prop_L,
                          BufferVar<PssmltSubsurfaceItemGpu> sss_items,
                          BufferVar<PssmltSubsurfaceExitGpu> sss_exits,
                          BufferUInt active_out,
                          BufferVar<WfTraceRayGpu> out_rays,
                          BufferVar<WfShadowItemGpu> shadow_items,
                          BufferUInt counters,
                          UInt out_cnt_off,
                          UInt count,
                          Var<RenderKernelParameters> params,
                          UInt depth,
                          UInt phase) noexcept {
          set_block_size(block_sz);
          const UInt tid = dispatch_x();
          const UInt sss_n = min(counters.read(3u), count);
          $if(tid < sss_n) {
            const auto ex = sss_exits.read(tid);
            $if(ex.inst != kInvalidId) {
              const auto item = sss_items.read(tid);
              const UInt lane = item.lane;
              auto ws = walks.read(lane);
              const pssmlt::Walk path{pss, chains, ws, prop_L, lane, count, sigma, surf_opts};
              path.shade_subsurface_exit(
                  scene, proj, light_meta, params, depth, phase != 2u, phase != 0u, item, ex,
                  [&]() noexcept {
                    walks.write(lane, ws);
                    Float next_t_max = Float{kInfDist};
                    if (surf_opts.ambient_occlusion_bounce_approximation) {
                      const SurfaceHistory nh{ws.history};
                      next_t_max = bidir_ao_ray_tmax(
                          scene, params, bidir_is_ao_bounce(nh, params), ws.mis_receiver_obj);
                    }
                    enqueue_walk_ray(ws, lane, active_out, out_rays, counters, out_cnt_off, next_t_max);
                  },
                  [&](const auto &sh_item) noexcept {
                    enqueue_shadow_task(shadow_items, counters, 2u, count, sh_item);
                  });
            };
          };
        };
        sk.function()->set_name("pssmlt_wf_subsurface_shade");
        _sss_shade_k = _scene->device.compile(sk, opt);
      } else {
        Kernel1D k = [scene, proj, light_meta, sigma, block_sz, surf_opts = _surf_opts](
                         BufferVar<PrimarySampleGpu> pss,
                         BufferVar<PssmltChainStateGpu> chains,
                         BufferVar<PssmltWalkStateGpu> walks,
                         BufferFloat prop_L,
                         BufferUInt active_in,
                         BufferVar<WfTraceHitGpu> trace_hits,
                         BufferUInt active_out,
                         BufferVar<WfTraceRayGpu> out_rays,
                         BufferVar<WfShadowItemGpu> shadow_items,
                         BufferUInt counters,
                         UInt in_cnt_off,
                         UInt out_cnt_off,
                         UInt count,
                         Var<RenderKernelParameters> params,
                         UInt depth,
                         UInt max_depth,
                         UInt phase) noexcept {
          set_block_size(block_sz);
          const UInt tid = dispatch_x();
          const UInt active_n = min(counters.read(in_cnt_off), count);
          $if(tid < active_n) {
            const UInt lane = active_in.read(tid);
            const auto hit = trace_hits.read(tid);
            auto ws = walks.read(lane);
            const pssmlt::Walk path{pss, chains, ws, prop_L, lane, count, sigma, surf_opts};
            const auto emit_fn = [&]() noexcept {
              walks.write(lane, ws);
              Float next_t_max = Float{kInfDist};
              if (surf_opts.ambient_occlusion_bounce_approximation) {
                const SurfaceHistory nh{ws.history};
                next_t_max = bidir_ao_ray_tmax(
                    scene, params, bidir_is_ao_bounce(nh, params), ws.mis_receiver_obj);
              }
              enqueue_walk_ray(ws, lane, active_out, out_rays, counters, out_cnt_off, next_t_max);
            };
            path.shade(scene, proj, light_meta, params, depth, max_depth, phase != 2u, phase != 0u, hit,
                       emit_fn, emit_fn,
                       [&](const auto &item) noexcept {
                         enqueue_shadow_task(shadow_items, counters, 2u, count, item);
                       });
          };
        };
        k.function()->set_name("pssmlt_wf_bounce");
        _bounce_k = _scene->device.compile(k, opt);
      }
    }

    const bool allow_signed = bidir_scene_may_have_ray_portal(*_scene);
    {
      Kernel1D k = [block_sz, allow_signed](BufferFloat prop_L, BufferFloat boot_w, UInt off, UInt cnt) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        $if(tid < cnt) {
          const UInt b = tid * 3u;
          const Float3 L = make_float3(prop_L.read(b + 0u), prop_L.read(b + 1u), prop_L.read(b + 2u));
          const Float w = max(0.0f, luminance(allow_signed ? abs(L) : L));
          boot_w.write(off + tid, select(0.0f, w, !isnan(w) & !isinf(w)));
        };
      };
      k.function()->set_name("pssmlt_wf_collect_boot");
      _collect_boot_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [block_sz, allow_signed](BufferVar<PssmltChainStateGpu> chains, BufferFloat prop_L, UInt cnt) noexcept {
        set_block_size(block_sz);
        const UInt c = dispatch_x();
        $if(c < cnt) {
          auto ch = chains.read(c);
          const UInt b = c * 3u;
          const Float3 L = sanitize_radiance(make_float3(
              prop_L.read(b + 0u), prop_L.read(b + 1u), prop_L.read(b + 2u)), allow_signed);
          ch.cur_L = L;
          ch.cur_I = max(0.0f, luminance(allow_signed ? abs(L) : L));
          ch.cur_px = ch.prop_px;
          ch.cur_py = ch.prop_py;
          chains.write(c, ch);
        };
      };
      k.function()->set_name("pssmlt_wf_finish_init");
      _finish_init_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = record_metropolis_step<PssmltChainStateGpu>(
          sigma, block_sz, [](const auto &, const Float3 &raw) { return raw; }, allow_signed);
      k.function()->set_name("pssmlt_wf_mh_step");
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
  pssmlt::Storage _buffers;
  BidirTransparencyPass _transparency;
  std::optional<pssmlt::WalkProgram> _program;
  BidirWavefrontTracer _tracer;
  scheduler::BufferClear<luisa::uint> _clear_counts;
  std::vector<luisa::uint> _init_seeds;

  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<PssmltChainStateGpu>, Buffer<luisa::uint>,
      Buffer<PssmltWalkStateGpu>, Buffer<float>, Buffer<luisa::uint>,
      Buffer<WfTraceRayGpu>, Buffer<luisa::uint>, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _start_k;
  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<PssmltChainStateGpu>, Buffer<PssmltWalkStateGpu>,
      Buffer<float>, Buffer<luisa::uint>, Buffer<WfTraceHitGpu>, Buffer<luisa::uint>,
      Buffer<WfTraceRayGpu>, Buffer<WfShadowItemGpu>, Buffer<luisa::uint>,
      std::uint32_t, std::uint32_t, std::uint32_t, RenderKernelParameters,
      std::uint32_t, std::uint32_t, std::uint32_t>> _bounce_k;
  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<PssmltChainStateGpu>, Buffer<PssmltWalkStateGpu>,
      Buffer<float>, Buffer<luisa::uint>, Buffer<WfTraceHitGpu>, Buffer<luisa::uint>,
      Buffer<WfTraceRayGpu>, Buffer<WfShadowItemGpu>, Buffer<PssmltSubsurfaceItemGpu>,
      Buffer<luisa::uint>, std::uint32_t, std::uint32_t, std::uint32_t,
      RenderKernelParameters, std::uint32_t, std::uint32_t, std::uint32_t>> _bounce_sss_k;
  std::optional<Shader1D<
      Buffer<PssmltChainStateGpu>, Buffer<PssmltSubsurfaceItemGpu>,
      Buffer<PssmltSubsurfaceExitGpu>, Buffer<luisa::uint>,
      std::uint32_t, std::uint32_t, std::uint32_t>> _sss_trace_k;
  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<PssmltChainStateGpu>, Buffer<PssmltWalkStateGpu>,
      Buffer<float>, Buffer<PssmltSubsurfaceItemGpu>, Buffer<PssmltSubsurfaceExitGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceRayGpu>, Buffer<WfShadowItemGpu>,
      Buffer<luisa::uint>, std::uint32_t, std::uint32_t, RenderKernelParameters,
      std::uint32_t, std::uint32_t>> _sss_shade_k;
  pssmlt::SubsurfaceBuffers _sss_buffers;
  std::optional<Shader1D<Buffer<float>, Buffer<float>, std::uint32_t, std::uint32_t>> _collect_boot_k;
  std::optional<Shader1D<Buffer<PssmltChainStateGpu>, Buffer<float>, std::uint32_t>> _finish_init_k;
  std::optional<Shader1D<
      Buffer<float>, Buffer<PrimarySampleGpu>, Buffer<PssmltChainStateGpu>, Buffer<float>,
      BidirCameraParams, std::uint32_t, float>> _mh_step_k;
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_pssmlt_integrator_plugin() noexcept {
  return std::make_shared<mlt::Plugin<PssmltRunner, pssmlt::Storage>>();
}

} // namespace psycles::render::detail
