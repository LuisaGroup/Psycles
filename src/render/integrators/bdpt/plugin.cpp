#include "../../schedule/queues/buffer_clear.h"
#include "../transport/bidir/connections.h"
#include "../../samplers/pcg.h"
#include "../transport/bidir/walk.h"
#include "../../schedule/sample_waves.h"
#include "../../schedule/coro/wavefront_step.h"
#include "../../schedule/queues/command_batch.h"
#include "../transport/bidir/wavefront.h"
#include "program.h"
#include "sampling.h"
#include "../../sensors/pixel_index.h"
#include "../../sensors/raster_layout.h"
#include "buffers.h"

#include "../../schedule/builder.h"
#include "../../schedule/executor.h"
#include "../../schedule/host_profiler_hook.h"
#include "../../schedule/memory/geometry_replay.h"

#include <psycles/platform/device_execution.h>
#include "../registry/runner.h"
#include <psycles/render/schedule/memory/render_memory.h>

#include <algorithm>
#include <utility>

namespace psycles::render::detail {
namespace {

using namespace bidir;

using bdpt::BdptWalkStateGpu;

[[nodiscard]] bdpt::Execution select_execution(Device &device, PathScheduler schedule) {
  if (platform::execution_policy(device).is_scalar_cpu()) { return bdpt::Execution::scalar; }
  return scheduler::uses_staged_subpath(schedule)
             ? bdpt::Execution::staged : bdpt::Execution::queued;
}

[[nodiscard]] bdpt::Shape planned_shape(bdpt::Execution execution,
                                        const RenderMemoryRequest &request) noexcept {
  // A progressive session can later submit any number of samples. Admit
  // the bounded wave, while actual allocations only grow to dispatched work.
  return bdpt::Shape::for_render(execution, request.pixels,
      request.samples ? request.samples : bdpt::Shape::lane_limit, request.max_bounces);
}

class BdptRunner final : public CustomIntegratorRunner, public RenderMemoryProvider,
                         public DepthSpecializedKernels, public GeometryReplayRunner {
public:
  static constexpr std::string_view key{"bdpt"};

  BdptRunner(const PathKernelConfig &config,
             const PathKernelExecutorConfig &exec_cfg,
             scene::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera.projection},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _exec_cfg{exec_cfg},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(
            config.scene, config.background_sampling, config.use_light_tree)},
        _surf_opts{make_bidir_surface_context_options(config)},
        _execution{select_execution(_scene->device, exec_cfg.scheduler)} {
    _clear_values.compile(_scene->device, _enable_cache);
    if (_execution != bdpt::Execution::scalar) {
      _tracer.compile_shadow(_scene, _exec_cfg);
      if (_execution == bdpt::Execution::staged) {
        const bool record_primary =
            (_int_cfg.bdpt_debug_s <= 0) &&
            (_int_cfg.bdpt_debug_t < 0 || _int_cfg.bdpt_debug_t == 2);
        _walk_program.emplace();
        bdpt::compile_walks(*_walk_program, exec_cfg, _scene, _camera_projection, _light_meta,
                            record_primary, _surf_opts);
      } else {
        _tracer.compile_closest(_scene, _enable_cache);
      }
    }
  }

  void prepare_depth(std::uint32_t max_bounces) override {
    const auto depth = subpath_depth(max_bounces);
    if (_prepared_depth == depth) { return; }
    if (_execution == bdpt::Execution::scalar) {
      compile_cpu_kernels(depth);
    } else if (!_connect_cam_k) {
      compile_kernels();
    }
    _prepared_depth = depth;
  }

  [[nodiscard]] scheduler::ReplayStages bound_replay_stages() const noexcept override {
    if (_execution != bdpt::Execution::staged || !_walk_program) {
      return {};
    }
    const auto shadow_domain = _scene->has_transparent_shadow_materials
                                   ? ResidencyDomain::rays_and_shading
                                   : ResidencyDomain::rays_only;
    const auto cam_domain = _scene->may_have_transparent_surfaces()
                                ? ResidencyDomain::rays_and_shading
                                : ResidencyDomain::shading_only;
    auto stages = intersect_domain_replay_stages(
        _walk_program->bound_residency(), _tracer.shadow_bound_residency(), shadow_domain);
    if (_connect_cam_k) {
      stages = intersect_domain_replay_stages(
          stages, _connect_cam_k->bound_residency(), cam_domain);
    }
    if (_connect_light_k) {
      stages = intersect_domain_replay_stages(
          stages, _connect_light_k->bound_residency(), ResidencyDomain::shading_only);
    }
    if (_connect_surf_k) {
      stages = intersect_domain_replay_stages(
          stages, _connect_surf_k->bound_residency(), ResidencyDomain::shading_only);
    }
    return stages;
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    auto plan = _buffers.plan(planned_shape(_execution, request));
    CoroSchedulerMemoryAccounting acc{plan};
    if (_walk_program) { acc.add_live(_walk_program->device_memory_usage()); }
    acc.add_live(_tracer.shadow_device_memory_usage());
    if (_connect_cam_k) {
      acc.add_live(_connect_cam_k->device_memory_usage());
      if (_connect_light_k) { acc.add_live(_connect_light_k->device_memory_usage()); }
      if (_connect_surf_k) { acc.add_live(_connect_surf_k->device_memory_usage()); }
    } else if (_execution == bdpt::Execution::staged) {
      const auto &quotes = quote_connect_memory();
      for (const auto &q : quotes) { acc.add_cold(q); }
    }
    acc.finish();
    return plan;
  }

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool) override {
    [[maybe_unused]] auto _hp = detail::host_profile_zone("psycles.bdpt.render");
    const std::uint32_t pixel_count = std::max(dispatch.pixel_count, 1u);
    const std::uint32_t total_samples = std::max(dispatch.samples, 1u);
    const auto shape = bdpt::Shape::for_render(
        _execution, pixel_count, total_samples, dispatch.parameters.max_bounces);
    LUISA_ASSERT(_prepared_depth == shape.depth, "BDPT dispatch depth was not prepared.");
    const auto max_verts = shape.max_vertices();
    _buffers.reserve(_scene->device, shape);
    const auto cam_params = build_bidir_camera_params(
        dispatch.parameters, _camera_projection, {dispatch.width, dispatch.height});

    if (_execution == bdpt::Execution::scalar) {
      _clear_values(stream, _buffers.splat_rgb, pixel_count * 3u);
      stream << (*_cpu_mega_k)(_buffers.splat_rgb, dispatch.combined, dispatch.sample_count,
                               dispatch.parameters, cam_params,
                               pixel_count, dispatch.sample_first, total_samples, max_verts)
                    .dispatch(pixel_count);
      stream << (*_cpu_add_splat_k)(_buffers.splat_rgb, dispatch.combined, pixel_count)
                    .dispatch(pixel_count);
      return;
    }

    const auto shadow_cap = shape.shadows();

    _clear_values(stream, _buffers.cam_rgb, pixel_count * 3u);
    _clear_values(stream, _buffers.cam_transparency, pixel_count);
    _clear_values(stream, _buffers.splat_rgb, pixel_count * 3u);

    scheduler::CommandBatch batch{stream, luisa::compute::CommandList{}};
    shape.waves.record(dispatch.sample_first, [&](scheduler::SampleWaves::Wave wave) {
        const auto [sample_first, p_off, p_cnt, num_lanes] = wave;

        // Both walks launch in stream order. The light walk inherits the
        // scratch arena, then hands its final RNG states to connections.
        const auto walk = [&](auto &vertices, auto &counts, auto &init, auto &step,
                              std::uint32_t from_light) {
          if (_walk_program) {
            _walk_program->dispatch(stream, num_lanes, vertices, counts,
                                    _buffers.cam_transparency, _buffers.cam_rgb, _buffers.walk_states,
                                    dispatch.parameters, cam_params, p_off, p_cnt,
                                    sample_first, num_lanes, max_verts, from_light);
            return;
          }
          auto &queue = _buffers.closest;
          if (from_light == 0u) {
            batch.submit(
                (*_clear_u32_k)(_buffers.counters, 4u).dispatch(4u),
                (*_init_cam_k)(vertices, counts, _buffers.cam_transparency, _buffers.walk_states,
                               queue.active_a, queue.trace_rays, _buffers.counters,
                               dispatch.parameters, cam_params, p_off, p_cnt, sample_first,
                               num_lanes, max_verts).dispatch(num_lanes));
          } else {
            batch.submit(
                (*_clear_u32_k)(_buffers.counters, 4u).dispatch(4u),
                (*_init_light_k)(vertices, counts, _buffers.walk_states,
                                 queue.active_a, queue.trace_rays, _buffers.counters,
                                 dispatch.parameters, cam_params, p_off, p_cnt, sample_first,
                                 num_lanes, max_verts).dispatch(num_lanes));
          }
          const std::uint32_t extra_steps =
              (_scene->may_have_transparent_surfaces() || bidir_scene_may_have_ray_portal(*_scene))
                  ? (dispatch.parameters.transparent_max_bounces + 8u)
                  : 0u;
          scheduler::record_wavefront_steps(
              queue.active_a, queue.active_b, {1u, max_verts + extra_steps},
              [&](std::uint32_t bounce, auto queues) {
                auto [input, output, src, dst] = queues;
                _tracer.trace_closest(stream, queue.trace_rays, queue.trace_hits, _buffers.counters, src, num_lanes, dst);
                if (from_light == 0u) {
                  batch.submit(
                      (*_walk_cam_k)(vertices, counts, _buffers.cam_transparency, _buffers.cam_rgb,
                                     _buffers.walk_states,
                                     input, queue.trace_hits, output, queue.trace_rays,
                                     _buffers.counters, src, dst, dispatch.parameters, cam_params,
                                     num_lanes, bounce, max_verts).dispatch(num_lanes));
                } else {
                  batch.submit(
                      (*_walk_light_k)(vertices, counts, _buffers.walk_states,
                                       input, queue.trace_hits, output, queue.trace_rays,
                                       _buffers.counters, src, dst, dispatch.parameters, cam_params,
                                       num_lanes, bounce, max_verts).dispatch(num_lanes));
                }
              });
          (void)init;
          (void)step;
        };
        walk(_buffers.cam_verts, _buffers.cam_counts, _init_cam_k, _walk_cam_k, 0u);
        walk(_buffers.light_verts, _buffers.light_counts, _init_light_k, _walk_light_k, 1u);

        // Bound the shadow queue by chunking connections without host sync.
        const std::uint32_t max_s_per_chunk = std::max(1u, shadow_cap / std::max(num_lanes, 1u));
        const std::uint32_t bounce_max_verts =
            std::min(max_verts, dispatch.parameters.max_bounces + 2u);
        for (std::uint32_t t = 1u; t <= bounce_max_verts; ++t) {
          if (_int_cfg.bdpt_debug_t >= 0 && static_cast<std::uint32_t>(_int_cfg.bdpt_debug_t) != t) {
            continue;
          }
          if (t >= 2u && (_int_cfg.bdpt_debug_s < 0 || _int_cfg.bdpt_debug_s == 0)) {
            batch.push((*_connect_emit_k)(
                _buffers.cam_verts, _buffers.cam_counts, _buffers.light_verts,
                _buffers.cam_rgb, dispatch.parameters, p_off, p_cnt, num_lanes, t)
                .dispatch(num_lanes));
          }
          const std::uint32_t s_max = bounce_max_verts - t;
          const std::uint32_t s_first = (t == 1u) ? 2u : 1u;
          for (std::uint32_t s_beg = s_first; s_beg <= s_max; s_beg += max_s_per_chunk) {
            const std::uint32_t s_end = std::min(s_max, s_beg + max_s_per_chunk - 1u);
            bool cleared_shadows = false;
            bool any_shadows = false;
            const auto ensure_shadow_clear = [&]() {
              if (!cleared_shadows) {
                batch.submit((*_clear_u32_k)(_buffers.counters.view(2u, 1u), 1u).dispatch(1u));
                cleared_shadows = true;
              }
            };
            std::uint32_t surf_s_beg = 0xffffffffu;
            std::uint32_t surf_s_end = 0u;
            for (std::uint32_t s = s_beg; s <= s_end; ++s) {
              if (_int_cfg.bdpt_debug_s >= 0 && static_cast<std::uint32_t>(_int_cfg.bdpt_debug_s) != s) {
                continue;
              }
              if (t == 1u) {
                ensure_shadow_clear();
                _connect_cam_k->dispatch(
                    batch, num_lanes, _buffers.cam_verts, _buffers.cam_counts,
                    _buffers.light_verts, _buffers.light_counts,
                    _buffers.shadow_items, _buffers.counters, shadow_cap,
                    dispatch.parameters, cam_params, p_off, p_cnt, sample_first, num_lanes, s);
                any_shadows = true;
              } else if (s == 1u) {
                ensure_shadow_clear();
                _connect_light_k->dispatch(
                    batch, num_lanes, _buffers.cam_verts, _buffers.cam_counts,
                    _buffers.light_verts, _buffers.light_counts, _buffers.walk_states,
                    _buffers.shadow_items, _buffers.counters, shadow_cap,
                    dispatch.parameters, cam_params, p_off, p_cnt, num_lanes, t);
                any_shadows = true;
              } else {
                surf_s_beg = std::min(surf_s_beg, s);
                surf_s_end = std::max(surf_s_end, s);
              }
            }
            if (surf_s_beg <= surf_s_end) {
              ensure_shadow_clear();
              _connect_surf_k->dispatch(
                  batch, num_lanes, _buffers.cam_verts, _buffers.cam_counts,
                  _buffers.light_verts, _buffers.light_counts,
                  _buffers.shadow_items, _buffers.counters, shadow_cap,
                  dispatch.parameters, cam_params, p_off, p_cnt, num_lanes, t,
                  surf_s_beg, surf_s_end);
              any_shadows = true;
            }
            batch.flush();
            if (any_shadows) {
              _tracer.trace_shadow(stream, _buffers.shadow_items, _buffers.counters, 2u,
                                   shadow_cap, _buffers.cam_rgb, _buffers.splat_rgb, dispatch.parameters);
            }
          }
          batch.flush();
        }
    });

    stream << (*_combine_k)(_buffers.cam_rgb, _buffers.cam_transparency, _buffers.splat_rgb,
                            dispatch.combined, dispatch.sample_count, pixel_count, dispatch.samples)
                  .dispatch(pixel_count);
  }

private:
  void compile_queue_walks(std::uint32_t block_sz, const ShaderOption &opt) {
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    {
      Kernel1D k = [scene, proj, light_meta, block_sz](
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferUInt cam_counts,
                       BufferFloat cam_transparency,
                       BufferVar<BdptWalkStateGpu> walk_states,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> trace_rays,
                       BufferUInt counters,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt p_off,
                       UInt p_cnt,
                       UInt sample_first,
                       UInt num_lanes,
                       UInt max_v) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if(lane < num_lanes) {
          Var<BdptWalkStateGpu> ws{};
          const bdpt::Walk path{scene, proj, light_meta, cam_verts, cam_counts, &cam_transparency, ws,
                                params, cam, lane, num_lanes, max_v};
          path.start_camera(p_off, p_cnt, sample_first, [&]() noexcept {
            enqueue_walk_ray(ws, lane, active_out, trace_rays, counters, 0u);
          });
          walk_states.write(lane, ws);
        };
      };
      k.function()->set_name("bdpt_wf_init_cam");
      _init_cam_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [scene, proj, light_meta, block_sz, surf_opts = _surf_opts,
                    record_primary = (_int_cfg.bdpt_debug_s <= 0) &&
                                     (_int_cfg.bdpt_debug_t < 0 || _int_cfg.bdpt_debug_t == 2)](
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferUInt cam_counts,
                       BufferFloat cam_transparency,
                       BufferFloat cam_rgb,
                       BufferVar<BdptWalkStateGpu> walk_states,
                       BufferUInt active_in,
                       BufferVar<WfTraceHitGpu> trace_hits,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> out_rays,
                       BufferUInt counters,
                       UInt in_cnt_off,
                       UInt out_cnt_off,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt num_lanes,
                       UInt cur_idx,
                       UInt max_v) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt active_n = min(counters.read(in_cnt_off), num_lanes);
        $if(tid < active_n) {
          const UInt lane = active_in.read(tid);
          const auto hit = trace_hits.read(tid);
          auto ws = walk_states.read(lane);
          const bdpt::Walk path{scene, proj, light_meta, cam_verts, cam_counts, &cam_transparency,
                                ws, params, cam, lane, num_lanes, max_v, &cam_rgb, record_primary,
                                surf_opts};
          const auto emit_fn = [&]() noexcept {
            Float next_t_max = Float{bidir::kInfDist};
            if (surf_opts.ambient_occlusion_bounce_approximation) {
              const SurfaceHistory nh{ws.history};
              next_t_max = bidir_ao_ray_tmax(
                  scene, params, bidir_is_ao_bounce(nh, params), ws.mis_origin_obj);
            }
            enqueue_walk_ray(ws, lane, active_out, out_rays, counters, out_cnt_off, next_t_max);
          };
          path.step_camera(cur_idx, hit, emit_fn, emit_fn);
          walk_states.write(lane, ws);
        };
      };
      k.function()->set_name("bdpt_wf_walk_cam");
      _walk_cam_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [scene, proj, light_meta, block_sz](
                       BufferVar<BidirVertexGpu> light_verts,
                       BufferUInt light_counts,
                       BufferVar<BdptWalkStateGpu> walk_states,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> trace_rays,
                       BufferUInt counters,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt p_off,
                       UInt p_cnt,
                       UInt sample_first,
                       UInt num_lanes,
                       UInt max_v) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if(lane < num_lanes) {
          Var<BdptWalkStateGpu> ws{};
          const bdpt::Walk path{scene, proj, light_meta, light_verts, light_counts, nullptr, ws,
                                params, cam, lane, num_lanes, max_v};
          path.start_light(p_off, p_cnt, sample_first, [&]() noexcept {
            enqueue_walk_ray(ws, lane, active_out, trace_rays, counters, 0u);
          });
          walk_states.write(lane, ws);
        };
      };
      k.function()->set_name("bdpt_wf_init_light");
      _init_light_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [scene, proj, light_meta, block_sz, surf_opts = _surf_opts.without_lod_telemetry()](
                       BufferVar<BidirVertexGpu> light_verts,
                       BufferUInt light_counts,
                       BufferVar<BdptWalkStateGpu> walk_states,
                       BufferUInt active_in,
                       BufferVar<WfTraceHitGpu> trace_hits,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> out_rays,
                       BufferUInt counters,
                       UInt in_cnt_off,
                       UInt out_cnt_off,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt num_lanes,
                       UInt cur_idx,
                       UInt max_v) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt active_n = min(counters.read(in_cnt_off), num_lanes);
        $if(tid < active_n) {
          const UInt lane = active_in.read(tid);
          const auto hit = trace_hits.read(tid);
          auto ws = walk_states.read(lane);
          const bdpt::Walk path{scene, proj, light_meta, light_verts, light_counts, nullptr, ws,
                                params, cam, lane, num_lanes, max_v, nullptr, true, surf_opts};
          const auto emit_fn = [&]() noexcept {
            enqueue_walk_ray(ws, lane, active_out, out_rays, counters, out_cnt_off);
          };
          path.step_light(cur_idx, hit, emit_fn, emit_fn);
          walk_states.write(lane, ws);
        };
      };
      k.function()->set_name("bdpt_wf_walk_light");
      _walk_light_k = _scene->device.compile(k, opt);
    }
  }

  static auto make_enqueue_seg(bool allow_signed) noexcept {
    return [allow_signed](const BufferVar<WfShadowItemGpu> &shadow_items,
                          const BufferUInt &counters,
                          UInt shadow_cap,
                          const ConnectionSegment &edge,
                          const Contribution &value,
                          const UInt &target,
                          bool splat) noexcept {
      const auto &v = edge.source;
      const UInt2 hist = select_history_bits(
          v.incident_history, SurfaceHistory::camera().bits, edge.camera_segment);
      wf_enqueue_shadow(shadow_items, counters, 2u, shadow_cap,
                        v.p, v.ng, v.inst_id, v.prim_id, edge.end, edge.instance,
                        edge.primitive, edge.infinite, target, Bool{splat}, value, hist,
                        edge.camera_segment, edge.preverified, allow_signed);
    };
  }

  auto make_connect_cam_recorder(const BidirSurfaceContextOptions &connect_surf_opts,
                                 bool debug_mode,
                                 bool allow_signed) const noexcept {
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const auto enqueue_seg = make_enqueue_seg(allow_signed);
    return [scene, proj, light_meta, debug_mode, enqueue_seg, connect_surf_opts, allow_signed](
               scheduler::ReplayStages residency) {
      return [scene, proj, light_meta = light_meta.with_residency(residency),
              debug_mode, enqueue_seg,
              connect_surf_opts = connect_surf_opts.with_residency(residency),
              allow_signed](
                 BufferVar<BidirVertexGpu> cam_verts,
                 BufferUInt cam_counts,
                 BufferVar<BidirVertexGpu> light_verts,
                 BufferUInt light_counts,
                 BufferVar<WfShadowItemGpu> shadow_items,
                 BufferUInt counters,
                 UInt shadow_cap,
                 Var<RenderKernelParameters> params,
                 Var<BidirCameraParams> cam,
                 UInt p_off,
                 UInt p_cnt,
                 UInt sample_first,
                 UInt num_lanes,
                 UInt s) noexcept {
        const UInt lane = dispatch_x();
        $if((lane < num_lanes) & (1u <= cam_counts.read(lane)) &
            (s <= connection_limit(light_meta, light_counts.read(lane)))) {
          const StridedVertices camera{cam_verts, lane, num_lanes};
          const StridedVertices light{light_verts, lane, num_lanes};
          BidirSurfaceContext surf_ctx{scene, params, proj, connect_surf_opts};
          const ConnectionRecorder<StridedVertices, true> connect{
              scene, surf_ctx, light_meta, params, cam, camera, light, !debug_mode};
          const UInt pix = p_off + (lane % p_cnt);
          const UInt sample_id = sample_first + (lane / p_cnt);
          auto crng = bdpt::camera_connect_rng(
              params.seed, sensors::full_raster_pixel(params, pix), sample_id, s);
          connect.camera(s, crng,
                         [&](const ConnectionSegment &edge, const Contribution &value, const auto &cw) {
            $if(!is_zero_radiance(value.rgb, allow_signed)) {
              const UInt target = cw.py * cam.window_w + cw.px;
              enqueue_seg(shadow_items, counters, shadow_cap, edge, value, target, true);
            };
          });
        };
      };
    };
  }

  auto make_connect_light_recorder(const BidirSurfaceContextOptions &connect_surf_opts,
                                   bool debug_mode,
                                   bool allow_signed) const noexcept {
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const auto enqueue_seg = make_enqueue_seg(allow_signed);
    return [scene, proj, light_meta, debug_mode, enqueue_seg, connect_surf_opts](
               scheduler::ReplayStages residency) {
      return [scene, proj, light_meta = light_meta.with_residency(residency),
              debug_mode, enqueue_seg,
              connect_surf_opts = connect_surf_opts.with_residency(residency)](
                 BufferVar<BidirVertexGpu> cam_verts,
                 BufferUInt cam_counts,
                 BufferVar<BidirVertexGpu> light_verts,
                 BufferUInt light_counts,
                 BufferVar<BdptWalkStateGpu> walk_states,
                 BufferVar<WfShadowItemGpu> shadow_items,
                 BufferUInt counters,
                 UInt shadow_cap,
                 Var<RenderKernelParameters> params,
                 Var<BidirCameraParams> cam,
                 UInt p_off,
                 UInt p_cnt,
                 UInt num_lanes,
                 UInt t) noexcept {
        const UInt lane = dispatch_x();
        $if((lane < num_lanes) & (t <= cam_counts.read(lane)) &
            (1u <= connection_limit(light_meta, light_counts.read(lane)))) {
          const StridedVertices camera{cam_verts, lane, num_lanes};
          const StridedVertices light{light_verts, lane, num_lanes};
          const auto pt = camera[t - 1u];
          $if((unpack_type(pt.packed_type_flags) == kVertSurface) & !has_flag(pt, kFlagDelta)) {
            auto ws = walk_states.read(lane);
            samplers::pcg::Stream rng{};
            rng.state = ws.rng_state;
            rng.inc = ws.rng_inc;
            BidirSurfaceContext surf_ctx{scene, params, proj, connect_surf_opts};
            const ConnectionRecorder<StridedVertices, true> connect{
                scene, surf_ctx, light_meta, params, cam, camera, light, !debug_mode};
            const auto prior = camera[t - 2u];
            const Float3 wi = safe_normalize(prior.p - pt.p);
            const UInt pix = p_off + (lane % p_cnt);
            connect.light(pt, prior, wi, t, rng,
                          [&](const ConnectionSegment &edge, const Contribution &value, const auto &) {
                            enqueue_seg(shadow_items, counters, shadow_cap, edge, value, pix, false);
                          });
            ws.rng_state = rng.state;
            walk_states.write(lane, ws);
          };
        };
      };
    };
  }

  auto make_connect_surf_recorder(const BidirSurfaceContextOptions &connect_surf_opts,
                                  bool debug_mode,
                                  bool allow_signed) const noexcept {
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const auto enqueue_seg = make_enqueue_seg(allow_signed);
    return [scene, proj, light_meta, debug_mode, enqueue_seg, connect_surf_opts](
               scheduler::ReplayStages residency) {
      return [scene, proj, light_meta = light_meta.with_residency(residency),
              debug_mode, enqueue_seg,
              connect_surf_opts = connect_surf_opts.with_residency(residency)](
                 BufferVar<BidirVertexGpu> cam_verts,
                 BufferUInt cam_counts,
                 BufferVar<BidirVertexGpu> light_verts,
                 BufferUInt light_counts,
                 BufferVar<WfShadowItemGpu> shadow_items,
                 BufferUInt counters,
                 UInt shadow_cap,
                 Var<RenderKernelParameters> params,
                 Var<BidirCameraParams> cam,
                 UInt p_off,
                 UInt p_cnt,
                 UInt num_lanes,
                 UInt t,
                 UInt s_beg,
                 UInt s_end) noexcept {
        const UInt lane = dispatch_x();
        $if((lane < num_lanes) & (t <= cam_counts.read(lane))) {
          const UInt s_lim = connection_limit(light_meta, light_counts.read(lane));
          const UInt s_hi = min(s_end, s_lim);
          $if(s_beg <= s_hi) {
            const StridedVertices camera{cam_verts, lane, num_lanes};
            const StridedVertices light{light_verts, lane, num_lanes};
            const auto pt = camera[t - 1u];
            $if((unpack_type(pt.packed_type_flags) == kVertSurface) & !has_flag(pt, kFlagDelta)) {
              BidirSurfaceContext surf_ctx{scene, params, proj, connect_surf_opts};
              const ConnectionRecorder<StridedVertices, true> connect{
                  scene, surf_ctx, light_meta, params, cam, camera, light, !debug_mode};
              const auto prior = camera[t - 2u];
              const Float3 wi = safe_normalize(prior.p - pt.p);
              const UInt pix = p_off + (lane % p_cnt);
              connect.surfaces_range<bdpt::Shape::vertex_limit>(
                  pt, prior, wi, s_beg, s_hi, t,
                  [&](const ConnectionSegment &edge, const Contribution &value) {
                    enqueue_seg(shadow_items, counters, shadow_cap, edge, value, pix, false);
                  });
            };
          };
        };
      };
    };
  }

  void compile_kernels() {
    if (!_clear_u32_k) {
      Kernel1D k = [](BufferUInt buf, UInt count) noexcept {
        set_block_size(64u);
        const UInt tid = dispatch_x();
        $if(tid < count) {
          buf.write(tid, 0u);
        };
      };
      k.function()->set_name("bdpt_wf_clear_u32_local");
      _clear_u32_k = _scene->device.compile(k, ShaderOption{.enable_cache = _enable_cache});
    }
    const auto scene = _scene;
    const auto light_meta = _light_meta;
    const std::uint32_t block_sz = 128u;
    const std::int32_t dbg_s = _int_cfg.bdpt_debug_s;
    const std::int32_t dbg_t = _int_cfg.bdpt_debug_t;
    const bool debug_mode = (dbg_s >= 0 || dbg_t >= 0);
    const ShaderOption opt{.enable_cache = _enable_cache};

    if (!_walk_program && !_init_cam_k) {
      compile_queue_walks(block_sz, opt);
    }

    const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);

    {
      Kernel1D k = [scene, light_meta, debug_mode, block_sz, allow_signed](
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferUInt cam_counts,
                       BufferVar<BidirVertexGpu> light_verts,
                       BufferFloat cam_rgb,
                       Var<RenderKernelParameters> params,
                       UInt p_off,
                       UInt p_cnt,
                       UInt num_lanes,
                       UInt t) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if((lane < num_lanes) & (t >= 2u) & (t <= cam_counts.read(lane))) {
          const StridedVertices camera{cam_verts, lane, num_lanes};
          const StridedVertices light{light_verts, lane, num_lanes};
          const auto pt = camera[t - 1u];
          $if(has_flag(pt, kFlagEmissive)) {
            const Float3 L_raw = sanitize_radiance(pt.emission * pt.beta, allow_signed);
            $if(!is_zero_radiance(L_raw, allow_signed)) {
              Float mis_w = 1.0f;
              if (!debug_mode) {
                $if(!has_flag(pt, kFlagPortalExit)) {
                  const auto pt_meta = bidir_light_vertex_meta(scene, pt);
                  Bool valid_mis = false;
                  Var<BidirVertexGpu> pt_mis{};
                  Int j = cast<int>(t) - 2;
                  $while(j > 0) {
                    const auto cand = camera[cast<luisa::uint>(j)];
                    $if(!has_flag(cand, kFlagTransparentPass)) {
                      pt_mis = cand;
                      valid_mis = true;
                      $break;
                    };
                    j -= 1;
                  };
                  const auto rcvr = make_shading_receiver_context(
                      pt_mis.p, pt_mis.ns, has_flag(pt_mis, kFlagHasTransmission),
                      bidir_instance_source_object(scene, pt_mis.inst_id),
                      UInt{0xffu}, valid_mis, Bool{false},
                      SurfaceHistory{pt.incident_history}.bounce())
                      .with_history(SurfaceHistory{pt.incident_history});
                  const auto pt_minus = camera[t - 2u];
                  const Float pt_rev = bidir_eval_light_origin_pdf(scene, light_meta, params, pt, pt_mis, &rcvr);
                  const Float pt_minus_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, params, pt, pt_minus, &rcvr);
                  const UInt cam_bounces = SurfaceHistory{pt.incident_history}.bounce();
                  $if((cam_bounces >= 1u) &
                      lighting::select_reached_max_bounces(cam_bounces - 1u, pt_meta.max_bounces)) {
                    $if(!unguided_camera_emission(light_meta, 0u, pt) & !has_flag(pt, kFlagDelta)) {
                      mis_w = select(1.0f, pt.pdf_fwd / max(pt.pdf_fwd + pt_rev, 1.0e-20f), pt_rev > 0.0f);
                    };
                  }
                  $else {
                    Var<BidirVertexGpu> dummy_end{};
                    mis_w = connection_weight(
                        light_meta, light, camera, dummy_end, 0u, t,
                        pt_rev, pt_minus_rev, 0.0f, 0.0f,
                        has_flag(pt, kFlagDelta), Bool{false});
                  };
                };
              }
              const UInt pix = p_off + (lane % p_cnt);
              const auto value = Contribution::emission(L_raw * mis_w, SurfaceHistory{pt.incident_history});
              wf_atomic_add_rgb3(cam_rgb, pix, value.resolve(params, allow_signed), allow_signed);
            };
          };
        };
      };
      k.function()->set_name("bdpt_wf_connect_emit");
      _connect_emit_k = _scene->device.compile(k, opt);
    }

    const auto connect_surf_opts = _surf_opts.without_lod_telemetry();
    const auto cam_domain = _scene->may_have_transparent_surfaces()
                                ? bidir::ResidencyDomain::rays_and_shading
                                : bidir::ResidencyDomain::shading_only;
    _connect_cam_k.emplace().compile(
        _scene, _exec_cfg, cam_domain,
        "bdpt_wf_connect_cam", block_sz,
        make_connect_cam_recorder(connect_surf_opts, debug_mode, allow_signed),
        65536u, opt);
    _connect_light_k.emplace().compile(
        _scene, _exec_cfg, bidir::ResidencyDomain::shading_only,
        "bdpt_wf_connect_light", block_sz,
        make_connect_light_recorder(connect_surf_opts, debug_mode, allow_signed),
        65536u, opt);
    _connect_surf_k.emplace().compile(
        _scene, _exec_cfg, bidir::ResidencyDomain::shading_only,
        "bdpt_wf_connect_surf", block_sz,
        make_connect_surf_recorder(connect_surf_opts, debug_mode, allow_signed),
        65536u, opt);

    {
      Kernel1D k = [block_sz](BufferFloat cam_rgb,
                              BufferFloat cam_transparency,
                              BufferFloat splat_rgb,
                              BufferFloat4 combined,
                              BufferUInt sample_count,
                              UInt pixel_count,
                              UInt samples) noexcept {
        set_block_size(block_sz);
        const UInt pix = dispatch_x();
        $if(pix < pixel_count) {
          const UInt b = pix * 3u;
          Float4 prev = combined.read(pix);
          prev.x += cam_rgb.read(b + 0u) + splat_rgb.read(b + 0u);
          prev.y += cam_rgb.read(b + 1u) + splat_rgb.read(b + 1u);
          prev.z += cam_rgb.read(b + 2u) + splat_rgb.read(b + 2u);
          const Float raw_t = cam_transparency.read(pix);
          prev.w += select(0.0f, max(raw_t, 0.0f), !isnan(raw_t) & !isinf(raw_t));
          combined.write(pix, prev);
          sample_count.write(pix, sample_count.read(pix) + samples);
        };
      };
      k.function()->set_name("bdpt_wf_combine");
      _combine_k = _scene->device.compile(k, opt);
    }
  }

  void compile_cpu_kernels(std::uint32_t max_depth) {
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const std::int32_t dbg_s = _int_cfg.bdpt_debug_s;
    const std::int32_t dbg_t = _int_cfg.bdpt_debug_t;
    const bool debug_mode = (dbg_s >= 0 || dbg_t >= 0);
    const ShaderOption opt{.enable_cache = _enable_cache};

    {
      Kernel1D k = [scene, proj, light_meta, max_depth, dbg_s, dbg_t, debug_mode, surf_opts = _surf_opts](
                       BufferFloat splat_rgb,
                       BufferFloat4 combined,
                       BufferUInt sample_count,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt pixel_count,
                       UInt sample_first,
                       UInt total_samples,
                       UInt max_v) noexcept {
        set_block_size(64u);
        const UInt pix = dispatch_x();
        $if(pix < pixel_count) {
          const UInt px = pix % cam.window_w;
          const UInt py = pix / cam.window_w;
          const UInt raster = sensors::full_raster_pixel(cam, px, py);
          BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts};
          Float3 cam_acc = make_float3(0.0f);
          Float trans_acc = 0.0f;

          LocalVertices cam_verts;
          LocalVertices light_verts;
          const SubpathRecorder walk{
              scene, surf_ctx, light_meta, params, cam, PathCoroutineCutPolicy::none};

          UInt s_i = 0u;
          $while(s_i < total_samples) {
            const UInt sample_id = sample_first + s_i;

            auto rng = bdpt::camera_rng(params.seed, raster, sample_id);
            const Float2 u_sub = rng.next_float2();
            Float2 u_lens = make_float2(0.0f);
            $if(cam.has_dof != 0u) {
              u_lens = rng.next_float2();
            };
            const auto cam_ray = bidir_camera_generate_ray(cam, px, py, u_sub, u_lens);
            Float trans_s = 0.0f;
            Float3 direct_al = make_float3(0.0f);
            const UInt cam_hash = params.seed ^ raster;
            const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
            const UInt cam_cnt = walk.camera(
                cam_verts, cam_ray, max_v, rng, &trans_s, &direct_al,
                cam_hash, sample_id, raster, true, true);
            if (dbg_s <= 0 && (dbg_t < 0 || dbg_t == 2)) {
              const auto al_v = Contribution::emission(
                  sanitize_radiance(direct_al, allow_signed),
                  SurfaceHistory::camera(params.max_bounces)).resolve(params, allow_signed);
              $if(!is_zero_radiance(al_v, allow_signed)) {
                cam_acc += al_v;
              };
            }
            trans_acc += trans_s;
            auto lrng = bdpt::light_rng(params.seed, raster, sample_id);
            const UInt light_cnt = walk.light(light_verts, max_v, lrng, cam_hash, sample_id, true);

            // Connect all valid strategies, preserving the light stream for NEE.
            const ConnectionRecorder<LocalVertices> connect{
                scene, surf_ctx, light_meta, params, cam, cam_verts, light_verts, !debug_mode};
            const auto accumulate = [&](const Contribution &value) {
              cam_acc += value.resolve(params, allow_signed);
            };
            const UInt bounce_limit = params.max_bounces + 2u;
            UInt t = 1u;
            $while((t <= cam_cnt) & (t <= bounce_limit)) {
              Bool t_ok = true;
              if (dbg_t >= 0) {
                t_ok = (t == static_cast<std::uint32_t>(dbg_t));
              }
              $if(t_ok) {
                const auto pt = cam_verts[t - 1u];
                const Bool pt_connectable =
                    (unpack_type(pt.packed_type_flags) == kVertSurface) & !has_flag(pt, kFlagDelta);
                const UInt s_lim = min(connection_limit(light_meta, light_cnt), bounce_limit - t);

                // s == 0 (camera hit emitter or environment)
                $if(t >= 2u) {
                  Bool s0_ok = true;
                  if (dbg_s >= 0) {
                    s0_ok = (dbg_s == 0);
                  }
                  $if(s0_ok & has_flag(pt, kFlagEmissive)) {
                    connect.emission(pt, t, accumulate);
                  };
                };

                // t == 1, s >= 2 (light subpath splat to camera)
                $if(t == 1u) {
                  UInt s = 2u;
                  $while(s <= s_lim) {
                    Bool s_ok = true;
                    if (dbg_s >= 0) {
                      s_ok = (s == static_cast<std::uint32_t>(dbg_s));
                    }
                    $if(s_ok) {
                      auto crng = bdpt::camera_connect_rng(params.seed, raster, sample_id, s);
                      connect.camera(s, crng, [&](const Contribution &value, const auto &cw) {
                        const Float3 contrib = value.resolve(params, allow_signed);
                        $if(!is_zero_radiance(contrib, allow_signed)) {
                          const UInt pix_idx = cw.py * cam.window_w + cw.px;
                          wf_atomic_add_rgb3(splat_rgb, pix_idx, contrib, allow_signed);
                        };
                      });
                    };
                    s += 1u;
                  };
                }
                // t >= 2, s >= 1 (NEE & surface-to-surface connections)
                $elif(pt_connectable & (s_lim >= 1u)) {
                  const auto pt_minus = cam_verts[t - 2u];
                  const Float3 dir_to_ptm = safe_normalize(pt_minus.p - pt.p);

                  // s == 1 (NEE)
                  {
                    Bool s1_ok = true;
                    if (dbg_s >= 0) {
                      s1_ok = (dbg_s == 1);
                    }
                    $if(s1_ok) {
                      connect.light(pt, pt_minus, dir_to_ptm, t, lrng,
                                    [&](const Contribution &value, const auto &) { accumulate(value); });
                    };
                  }

                  // s >= 2 (surface-to-surface)
                  UInt s = 2u;
                  $while(s <= s_lim) {
                    Bool s_ok = true;
                    if (dbg_s >= 0) {
                      s_ok = (s == static_cast<std::uint32_t>(dbg_s));
                    }
                    $if(s_ok) {
                      connect.surfaces(pt, pt_minus, dir_to_ptm, s, t, accumulate);
                    };
                    s += 1u;
                  };
                };
              };
              t += 1u;
            };

            s_i += 1u;
          };

          Float4 prev = combined.read(pix);
          prev.x += cam_acc.x;
          prev.y += cam_acc.y;
          prev.z += cam_acc.z;
          prev.w += select(0.0f, max(trans_acc, 0.0f), !isnan(trans_acc) & !isinf(trans_acc));
          combined.write(pix, prev);
          sample_count.write(pix, sample_count.read(pix) + total_samples);
        };
      };
      k.function()->set_name("bdpt_cpu_megakernel");
      _cpu_mega_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [](BufferFloat splat_rgb,
                      BufferFloat4 combined,
                      UInt pixel_count) noexcept {
        set_block_size(64u);
        const UInt pix = dispatch_x();
        $if(pix < pixel_count) {
          const UInt b = pix * 3u;
          Float4 prev = combined.read(pix);
          prev.x += splat_rgb.read(b + 0u);
          prev.y += splat_rgb.read(b + 1u);
          prev.z += splat_rgb.read(b + 2u);
          combined.write(pix, prev);
        };
      };
      k.function()->set_name("bdpt_cpu_add_splat");
      _cpu_add_splat_k = _scene->device.compile(k, opt);
    }
  }

  std::shared_ptr<SceneData> _scene;
  CameraProjection _camera_projection;
  bool _enable_cache{true};
  PathKernelExecutorConfig _exec_cfg{};
  scene::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  BidirSurfaceContextOptions _surf_opts;
  bdpt::Execution _execution;
  bdpt::Buffers _buffers;
  BidirWavefrontTracer _tracer;
  scheduler::BufferClear<float> _clear_values;
  std::optional<bdpt::WalkProgram> _walk_program;

  std::optional<Shader1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<float>, Buffer<BdptWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceRayGpu>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _init_cam_k;
  std::optional<Shader1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<float>, Buffer<float>, Buffer<BdptWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceHitGpu>, Buffer<luisa::uint>,
      Buffer<WfTraceRayGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t>> _walk_cam_k;
  std::optional<Shader1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BdptWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceRayGpu>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _init_light_k;
  std::optional<Shader1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BdptWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceHitGpu>, Buffer<luisa::uint>,
      Buffer<WfTraceRayGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t>> _walk_light_k;
  std::optional<Shader1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BidirVertexGpu>, Buffer<float>,
      RenderKernelParameters, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _connect_emit_k;
  using ConnectCamProg = bidir::ResidencyProgram1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<WfShadowItemGpu>, Buffer<luisa::uint>, std::uint32_t,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>;
  using ConnectLightProg = bidir::ResidencyProgram1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<BdptWalkStateGpu>,
      Buffer<WfShadowItemGpu>, Buffer<luisa::uint>, std::uint32_t,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>;
  using ConnectSurfProg = bidir::ResidencyProgram1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<WfShadowItemGpu>, Buffer<luisa::uint>, std::uint32_t,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
      std::uint32_t, std::uint32_t>;

  [[nodiscard]] const std::array<luisa::compute::coro::CoroSchedulerDeviceMemoryUsage, 3u> &
  quote_connect_memory() const noexcept {
    if (!_connect_quotes) {
      const auto connect_surf_opts = _surf_opts.without_lod_telemetry();
      const auto cam_domain = _scene->may_have_transparent_surfaces()
                                  ? bidir::ResidencyDomain::rays_and_shading
                                  : bidir::ResidencyDomain::shading_only;
      const bool debug_mode = (_int_cfg.bdpt_debug_s >= 0 || _int_cfg.bdpt_debug_t >= 0);
      const bool allow_signed = _scene && bidir_scene_may_have_ray_portal(*_scene);
      const ShaderOption opt{.enable_cache = _enable_cache};
      _connect_quotes.emplace(std::array{
          ConnectCamProg::quote_memory(
              _scene, _exec_cfg, cam_domain, 128u,
              make_connect_cam_recorder(connect_surf_opts, debug_mode, allow_signed), 65536u, opt),
          ConnectLightProg::quote_memory(
              _scene, _exec_cfg, bidir::ResidencyDomain::shading_only, 128u,
              make_connect_light_recorder(connect_surf_opts, debug_mode, allow_signed), 65536u, opt),
          ConnectSurfProg::quote_memory(
              _scene, _exec_cfg, bidir::ResidencyDomain::shading_only, 128u,
              make_connect_surf_recorder(connect_surf_opts, debug_mode, allow_signed), 65536u, opt)});
    }
    return *_connect_quotes;
  }

  std::optional<ConnectCamProg> _connect_cam_k;
  std::optional<ConnectLightProg> _connect_light_k;
  std::optional<ConnectSurfProg> _connect_surf_k;
  mutable std::optional<std::array<luisa::compute::coro::CoroSchedulerDeviceMemoryUsage, 3u>>
      _connect_quotes;
  std::optional<Shader1D<
      Buffer<float>, Buffer<float>, Buffer<float>, Buffer<luisa::float4>, Buffer<luisa::uint>,
      std::uint32_t, std::uint32_t>> _combine_k;
  std::optional<Shader1D<Buffer<luisa::uint>, std::uint32_t>> _clear_u32_k;
  std::optional<Shader1D<
      Buffer<float>, Buffer<luisa::float4>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _cpu_mega_k;
  std::optional<Shader1D<
      Buffer<float>, Buffer<luisa::float4>, std::uint32_t>> _cpu_add_splat_k;
  std::uint32_t _prepared_depth{};
};

class BdptIntegratorPlugin final : public RunnerPlugin<BdptRunner>,
                                   public BoundedWavefrontProvider,
                                   public AuxiliaryWavefrontProvider {
public:
  [[nodiscard]] std::uint32_t wavefront_lane_limit(
      const scene::IntegratorConfig &) const noexcept override {
    return bdpt::Shape::lane_limit;
  }

  [[nodiscard]] bool uses_wavefront_frames(
      const RenderMemoryRequest &request) const noexcept override {
    return select_execution(request.device, request.scheduler) == bdpt::Execution::staged;
  }

  [[nodiscard]] std::uint64_t auxiliary_wavefront_frames(
      const AuxiliaryWavefrontRequest &request) const noexcept override {
    if (select_execution(request.memory.device, request.memory.scheduler) !=
        bdpt::Execution::staged) {
      return 0ull;
    }
    const bool shadow_coro = request.has_transparent_surfaces
                                 ? request.residency.active()
                                 : request.residency.rays();
    const bool cam_coro = request.has_transparent_surfaces
                              ? request.residency.active()
                              : request.residency.textures;
    const std::uint64_t pools =
        (shadow_coro ? 1ull : 0ull) +
        (cam_coro ? 1ull : 0ull) +
        (request.residency.textures ? 2ull : 0ull);
    return pools * request.bounded_frames(65536u);
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    const auto execution = select_execution(request.device, request.scheduler);
    return bdpt::Buffers{}.plan(planned_shape(execution, request));
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_bdpt_integrator_plugin() noexcept {
  return std::make_shared<BdptIntegratorPlugin>();
}

} // namespace psycles::render::detail
