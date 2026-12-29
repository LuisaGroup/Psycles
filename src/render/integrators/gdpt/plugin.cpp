#include "../../schedule/queues/buffer_clear.h"
#include "../transport/bidir/traversal.h"
#include "buffers.h"
#include "../../sensors/pixel_index.h"
#include "../../schedule/coro/wavefront_step.h"
#include "../transport/bidir/light.h"
#include "../transport/bidir/wavefront.h"
#include "../transport/surface/partition.h"
#include "cpu_megakernel.h"
#include "base.h"
#include "shift.h"
#include "queued.h"
#include "program.h"
#include "types.h"

#include "../../schedule/builder.h"
#include "../../schedule/executor.h"
#include "../../schedule/host_profiler_hook.h"
#include "../../schedule/memory/geometry_replay.h"

#include "../registry/runner.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace psycles::render::detail {
namespace {

using namespace bidir;
using namespace gdpt;

class GdptRunner final : public CustomIntegratorRunner, public RenderMemoryProvider,
                         public GeometryReplayRunner {
public:
  static constexpr std::string_view key{"gdpt"};

  GdptRunner(const PathKernelConfig &config,
             const PathKernelExecutorConfig &exec_cfg,
             scene::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera.projection},
        _scheduler{exec_cfg.scheduler},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(
            config.scene, config.background_sampling, config.use_light_tree)},
        _surf_opts{bidir::make_bidir_surface_context_options(config)} {
    const bool scalar = platform::execution_policy(_scene->device).is_scalar_cpu();
    const bool staged = !scalar && scheduler::uses_staged_subpath(_scheduler);
    const bool has_sss = _scene->subsurface_accel.has_value();
    _clear_values.compile(_scene->device, _enable_cache);
    if (!scalar) { _clear_counts.compile(_scene->device, _enable_cache); }
    _poisson.initialize(_scene->device, _enable_cache);
    // Depth and record stride are dispatch arguments in all three modes.
    if (scalar) {
      const ShaderOption opt{.enable_cache = _enable_cache};
      _cpu_mega_k = gdpt_compile_cpu_megakernel(
          _scene, _camera_projection, _light_meta, has_sss, opt, _surf_opts);
    } else if (staged) {
      _program.emplace();
      gdpt::compile_walks(*_program, exec_cfg, _scene, _camera_projection, _light_meta, has_sss,
                          _surf_opts);
    } else {
      _tracer.compile_closest(_scene, _enable_cache);
      compile_queued(has_sss);
    }
  }

  [[nodiscard]] scheduler::ReplayStages bound_replay_stages() const noexcept override {
    return _program ? _program->bound_residency() : scheduler::ReplayStages{};
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    auto plan = _buffers.plan(gdpt::Shape::for_render(request));
    CoroSchedulerMemoryAccounting acc{plan};
    if (_program) { acc.add_live(_program->device_memory_usage()); }
    acc.finish();
    return plan;
  }

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool is_first_batch) override {
    [[maybe_unused]] auto _hp = detail::host_profile_zone("psycles.gdpt.render");
    const std::uint32_t width = std::max(dispatch.width, 1u);
    const std::uint32_t height = std::max(dispatch.height, 1u);
    const std::uint32_t pixel_count = std::max(dispatch.pixel_count, 1u);
    const bool has_sss = _scene->subsurface_accel.has_value();

    const std::uint32_t total_samples = std::max(dispatch.samples, 1u);
    const auto cam_params = build_bidir_camera_params(
        dispatch.parameters, _camera_projection, {dispatch.width, dispatch.height});
    const float tau_r = std::clamp(_int_cfg.gdpt_roughness_threshold, 0.0f, 1.0f);
    const float d_min = std::max(_int_cfg.gdpt_min_distance, 0.0f);

    const auto shape = gdpt::Shape::for_render({
        _scene->device, _int_cfg, pixel_count, _scheduler,
        total_samples, dispatch.parameters.max_bounces, has_sss});
    auto &b = _buffers;
    const bool grew = b.reserve(_scene->device, shape);
    if (is_first_batch || grew || _accum_samples == 0u) {
      _clear_values(stream, b.primal, pixel_count * 3u);
      _clear_values(stream, b.gx, pixel_count * 3u);
      _clear_values(stream, b.gy, pixel_count * 3u);
      _clear_values(stream, b.transparency, pixel_count);
      _accum_samples = 0u;
    }

    if (shape.scalar) {
      stream << (*_cpu_mega_k)(b.primal, b.gx, b.gy, b.transparency, dispatch.parameters, cam_params,
                               pixel_count, dispatch.sample_first, total_samples,
                               shape.depth, tau_r, d_min)
                    .dispatch(pixel_count);
    } else {
      render_waves(stream, dispatch, shape, cam_params, tau_r, d_min);
    }

    // Reconstruction consumes every base and offset. It cannot run until
    // all independent sample waves and their visibility tasks have drained.
    _accum_samples += total_samples;
    _poisson.solve(stream, b.reconstruction, b.primal, b.gx, b.gy, b.transparency,
                   dispatch.combined, dispatch.sample_count, width, height,
                   _accum_samples, _int_cfg);
  }

private:
  void render_waves(Stream &stream, const PathKernelDispatch &dispatch,
                     const gdpt::Shape &shape, const BidirCameraParams &cam_params,
                     float tau_r, float d_min) {
    const auto &waves = shape.waves;
    const auto max_depth = shape.depth;
    const auto stride_d = shape.stride();
    const auto alloc_base = shape.base();
    const auto alloc_shift = shape.shifts();
    const auto base_shadow_cap = shape.base_shadows();
    const auto grad_shadow_cap = shape.gradient_shadows();
    const auto rc_vis_cap = alloc_shift;
    const bool has_sss = shape.subsurface;
    auto &b = _buffers;
    waves.record(dispatch.sample_first, [&](scheduler::SampleWaves::Wave wave) {
        const auto [sample_first, p_off, p_cnt, num_base] = wave;
        const std::uint32_t num_shift = num_base * kGdptNeighborCount;

        // Clear per-wave scratch buffers
        _clear_values(stream, b.base_nee_replay_rgb, num_base * stride_d * 3u);
        if (has_sss) {
          _clear_values(stream, b.base_sss_nee_rgb, num_base * stride_d * 3u);
        } else {
          _clear_values(stream, b.base_sss_nee_rgb, 3u);
        }
        _clear_counts(stream, b.base_rc_nee_vis, num_base);
        _clear_values(stream, b.rc_L_deeper, num_base * 3u);
        _clear_values(stream, b.rc_base_C_deeper, num_base * 3u);

        if (_program) {
          const auto launch = [&](std::uint32_t count, std::uint32_t shifted) {
            _program->dispatch(stream, count, b.primal, b.gx, b.gy, b.transparency, b.base_recs,
                               b.base_nee_replay_rgb, b.base_sss_nee_rgb, b.rc_recs,
                               b.base_rc_nee_vis, b.rc_L_deeper, b.rc_base_C_deeper,
                               b.base_shadows, b.grad_shadows, b.rc_vis_items, b.shift_sss_items,
                               dispatch.parameters, cam_params, p_off, p_cnt, sample_first,
                               num_base, max_depth, tau_r, d_min, shifted);
          };
          launch(num_base, 0u);
          launch(num_shift, 1u);
          return;
        }

        const scheduler::ImmediateWavefront traversal{
            stream, _tracer, _clear_counts, b.closest.active_a, b.closest.active_b,
            b.closest.trace_rays, b.closest.trace_hits, b.counters};
        const std::uint32_t extra_steps =
            (bidir::bidir_scene_may_have_transparent_surface(*_scene) ||
             bidir::bidir_scene_may_have_ray_portal(*_scene))
                ? std::min(dispatch.parameters.transparent_max_bounces, 256u) + 16u
                : 0u;
        // Phase 1: Base path wavefront
        _clear_counts(stream, b.counters, 5u);
        stream << (*_base_init_k)(b.base_walks, b.base_recs, b.rc_recs, b.transparency,
                                  b.closest.active_a, b.closest.trace_rays, b.counters,
                                  dispatch.parameters, cam_params,
                                  p_off, p_cnt, sample_first,
                                  num_base, stride_d)
                      .dispatch(num_base);

        traversal.walk(0u, stride_d + extra_steps, num_base, [&](std::uint32_t d, auto step) {
          auto [in_idx, out_idx, in_cnt_off, out_cnt_off] = step;
          _clear_counts(stream, b.counters.view(2u, 2u), 2u);
          stream << (*_base_bounce_k)(b.base_walks, b.base_recs, b.rc_recs,
                                      b.rc_L_deeper, b.rc_base_C_deeper, b.primal,
                                      b.transparency,
                                      in_idx, b.closest.trace_hits, out_idx, b.closest.trace_rays,
                                      b.base_shadows, b.base_sss_items, b.counters,
                                      in_cnt_off, out_cnt_off, base_shadow_cap, alloc_base,
                                      dispatch.parameters, cam_params,
                                      num_base, d, stride_d, max_depth, tau_r, d_min)
                        .dispatch(num_base);
          if (has_sss) {
            stream << (*_base_sss_k)(b.base_sss_items, b.counters, 3u, alloc_base,
                                     b.base_walks, out_idx, b.closest.trace_rays,
                                     b.base_shadows, out_cnt_off, base_shadow_cap,
                                     dispatch.parameters)
                          .dispatch(alloc_base);
          }
          stream << (*_base_shadow_k)(b.base_shadows, b.counters, 2u, base_shadow_cap,
                                      b.primal, b.base_nee_replay_rgb,
                                      b.base_sss_nee_rgb,
                                      b.base_rc_nee_vis, b.rc_L_deeper, b.rc_base_C_deeper,
                                      dispatch.parameters, stride_d, b.rc_recs)
                        .dispatch(base_shadow_cap);
        });

        // Phase 2: 4-neighbor hybrid shift wavefront
        _clear_counts(stream, b.counters, 5u);
        stream << (*_shift_init_k)(b.shift_walks, b.closest.active_a, b.closest.trace_rays, b.counters,
                                   dispatch.parameters, cam_params,
                                   p_off, p_cnt, sample_first,
                                   num_base, num_shift)
                      .dispatch(num_shift);

        traversal.walk(0u, stride_d + extra_steps, num_shift, [&](std::uint32_t d, auto step) {
          auto [in_idx, out_idx, in_cnt_off, out_cnt_off] = step;
          _clear_counts(stream, b.counters.view(2u, 3u), 3u);
          stream << (*_shift_bounce_k)(b.shift_walks, b.base_recs, b.base_nee_replay_rgb,
                                       b.base_sss_nee_rgb,
                                       b.rc_recs, b.base_rc_nee_vis, b.rc_base_C_deeper,
                                       b.gx, b.gy,
                                       in_idx, b.closest.trace_hits, out_idx, b.closest.trace_rays,
                                       b.grad_shadows, b.rc_vis_items, b.shift_sss_items, b.counters,
                                       in_cnt_off, out_cnt_off, grad_shadow_cap, rc_vis_cap, alloc_shift,
                                       dispatch.parameters, cam_params,
                                       num_shift, d, stride_d, max_depth, tau_r, d_min)
                        .dispatch(num_shift);
          if (has_sss) {
            stream << (*_shift_sss_k)(b.shift_sss_items, b.counters, 4u, alloc_shift,
                                      b.shift_walks, out_idx, b.closest.trace_rays, b.grad_shadows,
                                      b.base_recs, b.base_nee_replay_rgb, b.base_sss_nee_rgb,
                                      b.rc_recs, b.base_rc_nee_vis, b.rc_base_C_deeper,
                                      b.gx, b.gy,
                                      out_cnt_off, grad_shadow_cap, stride_d,
                                      dispatch.parameters)
                          .dispatch(alloc_shift);
          }
          stream << (*_grad_shadow_k)(b.grad_shadows, b.counters, 2u, grad_shadow_cap,
                                      b.gx, b.gy, dispatch.parameters)
                        .dispatch(grad_shadow_cap);
          _clear_counts(stream, b.counters.view(2u, 1u), 1u);
          stream << (*_rc_vis_k)(b.rc_vis_items, b.counters, 3u, 2u, rc_vis_cap,
                                 b.rc_vis_passed, b.rc_recs, b.base_rc_nee_vis,
                                 b.rc_base_C_deeper, b.gx, b.gy)
                        .dispatch(rc_vis_cap);
          stream << (*_rc_eval_xk_k)(b.rc_vis_items, b.rc_vis_passed, b.counters, 2u, rc_vis_cap,
                                     b.rc_recs, b.base_rc_nee_vis, b.rc_L_deeper, b.rc_base_C_deeper,
                                     b.gx, b.gy,
                                     dispatch.parameters, tau_r)
                        .dispatch(rc_vis_cap);
        });
    });
  }

  void compile_queued(bool has_sss) {
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    constexpr std::uint32_t block_sz = 128u;
    const ShaderOption opt{.enable_cache = _enable_cache};

    // 1. Base init kernel
    {
      Kernel1D k = [block_sz](
                       BufferVar<GdptBaseWalkGpu> walks,
                       BufferVar<GdptBaseBounceRecGpu> recs,
                       BufferVar<GdptReconnectRecGpu> rc_recs,
                       BufferFloat accum_transparency,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> trace_rays,
                       BufferUInt counters,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt p_off,
                       UInt p_cnt,
                       UInt sample_first,
                       UInt num_base,
                       UInt s_d) noexcept {
        set_block_size(block_sz);
        const UInt b = dispatch_x();
        $if(b < num_base) {
          start_base(params, cam, p_off, p_cnt, sample_first, recs, rc_recs,
                     accum_transparency, b, s_d,
                     QueuedSuccessor{walks, active_out, trace_rays, counters, 0u, b});
        };
      };
      k.function()->set_name("gdpt_base_init");
      _base_init_k = _scene->device.compile(k, opt);
    }

    // 2. Base bounce kernel (1 SVM eval)
    {
      Kernel1D k = [scene, proj, light_meta, block_sz, has_sss, surf_opts = _surf_opts](
                       BufferVar<GdptBaseWalkGpu> walks,
                       BufferVar<GdptBaseBounceRecGpu> recs,
                       BufferVar<GdptReconnectRecGpu> rc_recs,
                       BufferFloat rc_L_deeper,
                       BufferFloat rc_base_C_deeper,
                       BufferFloat accum_primal,
                       BufferFloat accum_transparency,
                       BufferUInt active_in,
                       BufferVar<WfTraceHitGpu> trace_hits,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> out_rays,
                       BufferVar<GdptBaseShadowItemGpu> shadow_items,
                       BufferVar<GdptSssWalkItemGpu> sss_items,
                       BufferUInt counters,
                       UInt in_cnt_off,
                       UInt out_cnt_off,
                       UInt shadow_cap,
                       UInt sss_cap,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams>,
                       UInt num_base,
                       UInt depth,
                       UInt s_d,
                       UInt max_d,
                       Float tau_r,
                       Float d_min) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt active_n = min(counters.read(in_cnt_off), num_base);
        $if(tid < active_n) {
          const UInt b = active_in.read(tid);
          const auto hit = trace_hits.read(tid);
          auto ws = walks.read(b);
          const UInt lane_depth = min(SurfaceHistory{ws.history}.bounce(), max_d);
          const auto succ =
              QueuedSuccessor{walks, active_out, out_rays, counters, out_cnt_off, b};
          step_base(scene, proj, light_meta, params, recs, rc_recs,
                    rc_L_deeper, rc_base_C_deeper, accum_primal, accum_transparency,
                    ws, hit, b, lane_depth, s_d, max_d, tau_r, d_min, has_sss,
                    succ, succ,
                    scheduler::TaskWriter{shadow_items, counters, 2u, shadow_cap},
                    scheduler::TaskWriter{sss_items, counters, 3u, sss_cap},
                    surf_opts);
        };
      };
      k.function()->set_name("gdpt_base_bounce");
      _base_bounce_k = _scene->device.compile(k, opt);
    }

    // 3. Base shadow kernel (RT-only)
    {
      Kernel1D k = [scene, block_sz](
                       BufferVar<GdptBaseShadowItemGpu> items,
                       BufferUInt counters,
                       UInt count_off,
                       UInt max_cap,
                       BufferFloat accum_primal,
                       BufferFloat base_nee_replay_rgb,
                       BufferFloat base_sss_nee_rgb,
                       BufferUInt base_rc_nee_vis,
                       BufferFloat rc_L_deeper,
                       BufferFloat rc_base_C_deeper,
                       Var<RenderKernelParameters> params,
                       UInt s_d,
                       BufferVar<GdptReconnectRecGpu> rc_recs) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt n = min(counters.read(count_off), max_cap);
        $if(tid < n) {
          const auto it = items.read(tid);
          resolve_base_shadow(scene, params, it, accum_primal, base_nee_replay_rgb,
                              base_sss_nee_rgb, base_rc_nee_vis, rc_L_deeper,
                              rc_base_C_deeper, s_d, rc_recs);
        };
      };
      k.function()->set_name("gdpt_base_shadow");
      _base_shadow_k = _scene->device.compile(k, opt);
    }

    // 3b. Base BSSRDF random-walk kernel (RT-only, no SVM)
    if (has_sss) {
      _base_sss_k = gdpt_compile_base_sss_kernel(scene, proj, light_meta, block_sz, opt, _surf_opts);
    }

    // 4. Shift init kernel (4 neighbor shifts per base lane)
    {
      Kernel1D k = [block_sz](
                       BufferVar<GdptShiftWalkGpu> walks,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> trace_rays,
                       BufferUInt counters,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt p_off,
                       UInt p_cnt,
                       UInt sample_first,
                       UInt num_base,
                       UInt num_shift) noexcept {
        set_block_size(block_sz);
        const UInt s_lane = dispatch_x();
        $if(s_lane < num_shift) {
          start_shift(params, cam, p_off, p_cnt, sample_first, s_lane, num_base,
                      QueuedSuccessor{walks, active_out, trace_rays, counters, 0u, s_lane});
        };
      };
      k.function()->set_name("gdpt_shift_init");
      _shift_init_k = _scene->device.compile(k, opt);
    }

    // 5. Shift bounce kernel (1 SVM eval)
    {
      Kernel1D k = [scene, proj, light_meta, block_sz, has_sss,
                    shift_surf_opts = _surf_opts.without_lod_telemetry()](
                       BufferVar<GdptShiftWalkGpu> walks,
                       BufferVar<GdptBaseBounceRecGpu> base_recs,
                       BufferFloat base_nee_replay_rgb,
                       BufferFloat base_sss_nee_rgb,
                       BufferVar<GdptReconnectRecGpu> rc_recs,
                       BufferUInt base_rc_nee_vis,
                       BufferFloat rc_base_C_deeper,
                       BufferFloat accum_gx,
                       BufferFloat accum_gy,
                       BufferUInt active_in,
                       BufferVar<WfTraceHitGpu> trace_hits,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> out_rays,
                       BufferVar<GdptGradShadowItemGpu> grad_shadows,
                       BufferVar<GdptRcVisItemGpu> rc_vis_items,
                       BufferVar<GdptSssWalkItemGpu> shift_sss_items,
                       BufferUInt counters,
                       UInt in_cnt_off,
                       UInt out_cnt_off,
                       UInt grad_shadow_cap,
                       UInt rc_vis_cap,
                       UInt shift_sss_cap,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams>,
                       UInt num_shift,
                       UInt depth,
                       UInt s_d,
                       UInt max_d,
                       Float tau_r,
                       Float d_min) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt active_n = min(counters.read(in_cnt_off), num_shift);
        $if(tid < active_n) {
          const UInt s_lane = active_in.read(tid);
          const auto hit = trace_hits.read(tid);
          const auto sw = walks.read(s_lane);
          const UInt lane_depth = min(SurfaceHistory{sw.history}.bounce(), max_d);
          const auto succ =
              QueuedSuccessor{walks, active_out, out_rays, counters, out_cnt_off, s_lane};
          step_shift(scene, proj, light_meta, params, base_recs, base_nee_replay_rgb,
                     base_sss_nee_rgb, rc_recs, base_rc_nee_vis, rc_base_C_deeper,
                     accum_gx, accum_gy, sw, hit, s_lane, lane_depth, s_d, max_d, tau_r,
                     d_min, has_sss, succ, succ,
                     scheduler::TaskWriter{grad_shadows, counters, 2u, grad_shadow_cap},
                     scheduler::TaskWriter{shift_sss_items, counters, 4u, shift_sss_cap},
                     scheduler::TaskWriter{rc_vis_items, counters, 3u, rc_vis_cap},
                     shift_surf_opts);
        };
      };
      k.function()->set_name("gdpt_shift_bounce");
      _shift_bounce_k = _scene->device.compile(k, opt);
    }

    // 5b. Shift BSSRDF random-walk kernel (RT-only, no SVM)
    if (has_sss) {
      _shift_sss_k = gdpt_compile_shift_sss_kernel(scene, proj, light_meta, block_sz, opt, _surf_opts);
    }

    // 6. Gradient shadow kernel (RT-only)
    {
      Kernel1D k = [scene, block_sz](
                       BufferVar<GdptGradShadowItemGpu> items,
                       BufferUInt counters,
                       UInt count_off,
                       UInt max_cap,
                       BufferFloat accum_gx,
                       BufferFloat accum_gy,
                       Var<RenderKernelParameters> params) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt n = min(counters.read(count_off), max_cap);
        $if(tid < n) {
          const auto it = items.read(tid);
          resolve_shift_shadow(scene, params, it, accum_gx, accum_gy);
        };
      };
      k.function()->set_name("gdpt_grad_shadow");
      _grad_shadow_k = _scene->device.compile(k, opt);
    }

    // 7. Reconnection visibility kernel (RT-only)
    {
      Kernel1D k = [scene, block_sz](
                       BufferVar<GdptRcVisItemGpu> items,
                       BufferUInt counters,
                       UInt in_count_off,
                       UInt out_count_off,
                       UInt max_cap,
                       BufferUInt passed_out,
                       BufferVar<GdptReconnectRecGpu> rc_recs,
                       BufferUInt base_rc_nee_vis,
                       BufferFloat rc_base_C_deeper,
                       BufferFloat accum_gx,
                       BufferFloat accum_gy) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt n = min(counters.read(in_count_off), max_cap);
        $if(tid < n) {
          const auto it = items.read(tid);
          check_reconnection(scene, it, rc_recs, base_rc_nee_vis, rc_base_C_deeper,
                             accum_gx, accum_gy, [&] {
            const UInt slot = counters.atomic(out_count_off).fetch_add(1u);
            $if(slot < max_cap) { passed_out.write(slot, tid); };
          });
        };
      };
      k.function()->set_name("gdpt_rc_vis");
      _rc_vis_k = _scene->device.compile(k, opt);
    }

    // 8. Reconnection x_k evaluation kernel (1 SVM eval)
    {
      Kernel1D k = [scene, proj, block_sz,
                    shift_surf_opts = _surf_opts.without_lod_telemetry()](
                       BufferVar<GdptRcVisItemGpu> items,
                       BufferUInt passed_in,
                       BufferUInt counters,
                       UInt count_off,
                       UInt max_cap,
                       BufferVar<GdptReconnectRecGpu> rc_recs,
                       BufferUInt base_rc_nee_vis,
                       BufferFloat rc_L_deeper,
                       BufferFloat rc_base_C_deeper,
                       BufferFloat accum_gx,
                       BufferFloat accum_gy,
                       Var<RenderKernelParameters> params,
                       Float tau_r) noexcept {
        set_block_size(block_sz);
        const UInt pid = dispatch_x();
        const UInt n = min(counters.read(count_off), max_cap);
        $if(pid < n) {
          const UInt idx = passed_in.read(pid);
          const auto it = items.read(idx);
          evaluate_reconnection(scene, proj, params, it, rc_recs, base_rc_nee_vis,
                                rc_L_deeper, rc_base_C_deeper, accum_gx, accum_gy, tau_r,
                                shift_surf_opts);
        };
      };
      k.function()->set_name("gdpt_rc_eval_xk");
      _rc_eval_xk_k = _scene->device.compile(k, opt);
    }
  }

  std::shared_ptr<SceneData> _scene;
  CameraProjection _camera_projection;
  PathScheduler _scheduler;
  bool _enable_cache{true};
  scene::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  BidirSurfaceContextOptions _surf_opts;
  BidirWavefrontTracer _tracer;
  scheduler::BufferClear<luisa::uint> _clear_counts;
  scheduler::BufferClear<float> _clear_values;
  GdptPoissonSolver _poisson;

  std::uint32_t _accum_samples{0u};
  std::optional<gdpt::WalkProgram> _program;

  gdpt::Buffers _buffers;

  std::optional<Shader1D<
      Buffer<GdptBaseWalkGpu>, Buffer<GdptBaseBounceRecGpu>, Buffer<GdptReconnectRecGpu>,
      Buffer<float>, Buffer<luisa::uint>, Buffer<WfTraceRayGpu>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _base_init_k;

  std::optional<Shader1D<
      Buffer<GdptBaseWalkGpu>, Buffer<GdptBaseBounceRecGpu>, Buffer<GdptReconnectRecGpu>,
      Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
      Buffer<luisa::uint>, Buffer<WfTraceHitGpu>, Buffer<luisa::uint>, Buffer<WfTraceRayGpu>,
      Buffer<GdptBaseShadowItemGpu>, Buffer<GdptSssWalkItemGpu>, Buffer<luisa::uint>,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, float, float>> _base_bounce_k;

  std::optional<Shader1D<
      Buffer<GdptBaseShadowItemGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
      Buffer<float>, Buffer<float>, Buffer<float>, Buffer<luisa::uint>, Buffer<float>, Buffer<float>,
      RenderKernelParameters, std::uint32_t, Buffer<GdptReconnectRecGpu>>> _base_shadow_k;

  std::optional<Shader1D<
      Buffer<GdptSssWalkItemGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
      Buffer<GdptBaseWalkGpu>, Buffer<luisa::uint>, Buffer<WfTraceRayGpu>,
      Buffer<GdptBaseShadowItemGpu>, std::uint32_t, std::uint32_t,
      RenderKernelParameters>> _base_sss_k;

  std::optional<Shader1D<
      Buffer<GdptShiftWalkGpu>, Buffer<luisa::uint>, Buffer<WfTraceRayGpu>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _shift_init_k;

  std::optional<Shader1D<
      Buffer<GdptShiftWalkGpu>, Buffer<GdptBaseBounceRecGpu>, Buffer<float>, Buffer<float>,
      Buffer<GdptReconnectRecGpu>, Buffer<luisa::uint>, Buffer<float>,
      Buffer<float>, Buffer<float>,
      Buffer<luisa::uint>, Buffer<WfTraceHitGpu>, Buffer<luisa::uint>, Buffer<WfTraceRayGpu>,
      Buffer<GdptGradShadowItemGpu>, Buffer<GdptRcVisItemGpu>, Buffer<GdptSssWalkItemGpu>,
      Buffer<luisa::uint>,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, float, float>> _shift_bounce_k;

  std::optional<Shader1D<
      Buffer<GdptSssWalkItemGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
      Buffer<GdptShiftWalkGpu>, Buffer<luisa::uint>, Buffer<WfTraceRayGpu>,
      Buffer<GdptGradShadowItemGpu>,
      Buffer<GdptBaseBounceRecGpu>, Buffer<float>, Buffer<float>,
      Buffer<GdptReconnectRecGpu>, Buffer<luisa::uint>, Buffer<float>,
      Buffer<float>, Buffer<float>,
      std::uint32_t, std::uint32_t, std::uint32_t,
      RenderKernelParameters>> _shift_sss_k;

  std::optional<Shader1D<
      Buffer<GdptGradShadowItemGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
      Buffer<float>, Buffer<float>, RenderKernelParameters>> _grad_shadow_k;

  std::optional<Shader1D<
      Buffer<GdptRcVisItemGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t, std::uint32_t,
      Buffer<luisa::uint>, Buffer<GdptReconnectRecGpu>, Buffer<luisa::uint>, Buffer<float>,
      Buffer<float>, Buffer<float>>> _rc_vis_k;

  std::optional<Shader1D<
      Buffer<GdptRcVisItemGpu>, Buffer<luisa::uint>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
      Buffer<GdptReconnectRecGpu>, Buffer<luisa::uint>, Buffer<float>, Buffer<float>,
      Buffer<float>, Buffer<float>,
      RenderKernelParameters, float>> _rc_eval_xk_k;

  std::optional<GdptCpuMegaShader> _cpu_mega_k;
};

class GdptPlugin final : public RunnerPlugin<GdptRunner>, public BoundedWavefrontProvider {
public:
  [[nodiscard]] bool uses_wavefront_frames(const RenderMemoryRequest &request) const noexcept override {
    return gdpt::Shape::for_render(request).staged;
  }

  [[nodiscard]] std::uint32_t wavefront_lane_limit(
      const scene::IntegratorConfig &) const noexcept override {
    return gdpt::Shape::lane_limit * kGdptNeighborCount;
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return gdpt::Buffers::cold_plan(request);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_gdpt_integrator_plugin() noexcept {
  return std::make_shared<GdptPlugin>();
}

} // namespace psycles::render::detail
