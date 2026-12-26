#include "../../schedule/queues/buffer_clear.h"
#include "../transport/bidir/connections.h"
#include "../../samplers/pcg.h"
#include "../transport/bidir/walk.h"
#include "../../schedule/sample_waves.h"
#include "../../schedule/coro/wavefront_step.h"
#include "../../schedule/queues/command_batch.h"
#include "../transport/bidir/wavefront_connect.h"
#include "program.h"
#include "sampling.h"
#include "../../sensors/pixel_index.h"
#include "buffers.h"

#include "../../schedule/builder.h"
#include "../../schedule/executor.h"
#include "../../schedule/host_profiler_hook.h"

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
                         public DepthSpecializedKernels {
public:
  static constexpr std::string_view key{"bdpt"};

  BdptRunner(const PathKernelConfig &config,
             const PathKernelExecutorConfig &exec_cfg,
             scene::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera.projection},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(*config.scene)},
        _execution{select_execution(_scene->device, exec_cfg.scheduler)} {
    _clear_values.compile(_scene->device, _enable_cache);
    if (_execution != bdpt::Execution::scalar) {
      _tracer.compile_shadow(_scene, _enable_cache);
      if (_execution == bdpt::Execution::staged) {
        _walk_program.emplace();
        bdpt::compile_walks(*_walk_program, exec_cfg, _scene, _camera_projection, _light_meta);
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
    } else {
      compile_kernels(depth);
    }
    _prepared_depth = depth;
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return _buffers.plan(planned_shape(_execution, request));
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
                                    _buffers.cam_transparency, _buffers.walk_states,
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
          scheduler::record_wavefront_steps(
              queue.active_a, queue.active_b, {1u, max_verts},
              [&](std::uint32_t bounce, auto queues) {
                auto [input, output, src, dst] = queues;
                _tracer.trace_closest(stream, queue.trace_rays, queue.trace_hits, _buffers.counters, src, num_lanes);
                if (from_light == 0u) {
                  batch.submit(
                      (*_clear_u32_k)(_buffers.counters.view(dst, 1u), 1u).dispatch(1u),
                      (*_walk_cam_k)(vertices, counts, _buffers.cam_transparency, _buffers.walk_states,
                                     input, queue.trace_hits, output, queue.trace_rays,
                                     _buffers.counters, src, dst, dispatch.parameters, cam_params,
                                     num_lanes, bounce, max_verts).dispatch(num_lanes));
                } else {
                  batch.submit(
                      (*_clear_u32_k)(_buffers.counters.view(dst, 1u), 1u).dispatch(1u),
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
        for (std::uint32_t t = 1u; t <= max_verts; ++t) {
          if (_int_cfg.bdpt_debug_t >= 0 && static_cast<std::uint32_t>(_int_cfg.bdpt_debug_t) != t) {
            continue;
          }
          const std::uint32_t s_max = max_verts - t;
          for (std::uint32_t s_beg = 0u; s_beg <= s_max; s_beg += max_s_per_chunk) {
            const std::uint32_t s_end = std::min(s_max, s_beg + max_s_per_chunk - 1u);
            batch.submit(
                (*_clear_u32_k)(_buffers.counters.view(2u, 1u), 1u).dispatch(1u),
                (*_connect_k)(_buffers.cam_verts, _buffers.cam_counts, _buffers.light_verts, _buffers.light_counts,
                              _buffers.walk_states, _buffers.cam_rgb,
                              _buffers.shadow_items, _buffers.counters, shadow_cap,
                              dispatch.parameters, cam_params,
                              p_off, p_cnt, num_lanes, t, s_beg, s_end)
                    .dispatch(num_lanes));
            _tracer.trace_shadow(stream, _buffers.shadow_items, _buffers.counters, 2u,
                                 shadow_cap, _buffers.cam_rgb, _buffers.splat_rgb, dispatch.parameters);
          }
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
      Kernel1D k = [scene, proj, light_meta, block_sz](
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferUInt cam_counts,
                       BufferFloat cam_transparency,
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
          const bdpt::Walk path{scene, proj, light_meta, cam_verts, cam_counts, &cam_transparency, ws,
                                params, cam, lane, num_lanes, max_v};
          path.step_camera(cur_idx, hit,
          [&]() noexcept {
            enqueue_walk_ray(ws, lane, active_out, out_rays, counters, out_cnt_off);
          });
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
      Kernel1D k = [scene, proj, light_meta, block_sz](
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
                                params, cam, lane, num_lanes, max_v};
          path.step_light(cur_idx, hit,
          [&]() noexcept {
            enqueue_walk_ray(ws, lane, active_out, out_rays, counters, out_cnt_off);
          });
          walk_states.write(lane, ws);
        };
      };
      k.function()->set_name("bdpt_wf_walk_light");
      _walk_light_k = _scene->device.compile(k, opt);
    }
  }

  void compile_kernels(std::uint32_t max_depth) {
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
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const std::uint32_t block_sz = 128u;
    const std::int32_t dbg_s = _int_cfg.bdpt_debug_s;
    const std::int32_t dbg_t = _int_cfg.bdpt_debug_t;
    const bool debug_mode = (dbg_s >= 0 || dbg_t >= 0);
    const ShaderOption opt{.enable_cache = _enable_cache};

    if (!_walk_program && !_init_cam_k) {
      compile_queue_walks(block_sz, opt);
    }

    {
      Kernel1D k = [scene, proj, light_meta, max_depth, dbg_s, debug_mode, block_sz](
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferUInt cam_counts,
                       BufferVar<BidirVertexGpu> light_verts,
                       BufferUInt light_counts,
                       BufferVar<BdptWalkStateGpu> walk_states,
                       BufferFloat cam_rgb,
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
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if((lane < num_lanes) & (t <= cam_counts.read(lane))) {
          const UInt n_light = light_counts.read(lane);
          const UInt pix = p_off + (lane % p_cnt);
          auto ws = walk_states.read(lane);
          samplers::pcg::Stream rng{};
          rng.state = ws.rng_state;
          rng.inc = ws.rng_inc;
          BidirSurfaceContext surf_ctx{scene, params, proj};

          UInt s = s_beg;
          const UInt s_lim = min(s_end, connection_limit(light_meta, n_light));
          $while(s <= s_lim) {
            Bool ok = (s + t >= 2u) & (s + t <= max_depth + 2u) & !((s == 1u) & (t == 1u));
            if (dbg_s >= 0) {
              ok &= (s == static_cast<std::uint32_t>(dbg_s));
            }
            $if(ok) {
              UInt spx = 0u, spy = 0u;
              Bool is_sp = false;
              bidir_connect_wf_enqueue(
                  scene, surf_ctx, light_meta, params, cam,
                  light_verts, lane, cam_verts, lane, num_lanes,
                  s, t, debug_mode, true, pix,
                  cam_rgb, shadow_items, counters, 2u, shadow_cap,
                  rng, spx, spy, is_sp);
            };
            s += 1u;
          };
          ws.rng_state = rng.state;
          walk_states.write(lane, ws);
        };
      };
      k.function()->set_name("bdpt_wf_connect");
      _connect_k = _scene->device.compile(k, opt);
    }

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
      Kernel1D k = [scene, proj, light_meta, max_depth, dbg_s, dbg_t, debug_mode](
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
          BidirSurfaceContext surf_ctx{scene, params, proj};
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
            const auto cam_ray = bidir_camera_generate_ray(cam, px, py, rng.next_float2());
            Float trans_s = 0.0f;
            const UInt cam_cnt = walk.camera(cam_verts, cam_ray, max_v, rng, &trans_s);
            trans_acc += trans_s;
            auto lrng = bdpt::light_rng(params.seed, raster, sample_id);
            const UInt light_cnt = walk.light(light_verts, max_v, lrng);

            // Connect all valid strategies, preserving the light stream for NEE.
            const ConnectionRecorder<LocalVertices> connect{
                scene, surf_ctx, light_meta, params, cam, cam_verts, light_verts, !debug_mode};
            const auto accumulate = [&](const Contribution &value) {
              cam_acc += value.resolve(params);
            };
            UInt t = 1u;
            $while(t <= cam_cnt) {
              Bool t_ok = true;
              if (dbg_t >= 0) {
                t_ok = (t == static_cast<std::uint32_t>(dbg_t));
              }
              $if(t_ok) {
                const auto pt = cam_verts[t - 1u];
                const Bool pt_connectable =
                    (unpack_type(pt.packed_type_flags) == kVertSurface) & !has_flag(pt, kFlagDelta);
                const UInt s_lim = min(connection_limit(light_meta, light_cnt), max_depth + 2u - t);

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
                      connect.camera(s, [&](const Contribution &value, const auto &cw) {
                        const Float3 contrib = value.resolve(params);
                        $if(!is_black(contrib)) {
                          const UInt pix_idx = cw.py * cam.window_w + cw.px;
                          wf_atomic_add_rgb3(splat_rgb, pix_idx, contrib);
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
  scene::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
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
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<float>, Buffer<BdptWalkStateGpu>,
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
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<BdptWalkStateGpu>, Buffer<float>,
      Buffer<WfShadowItemGpu>, Buffer<luisa::uint>, std::uint32_t,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t,
      std::uint32_t, std::uint32_t, std::uint32_t>> _connect_k;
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

class BdptIntegratorPlugin final : public RunnerPlugin<BdptRunner>, public BoundedWavefrontProvider {
public:
  [[nodiscard]] std::uint32_t wavefront_lane_limit(
      const scene::IntegratorConfig &) const noexcept override {
    return bdpt::Shape::lane_limit;
  }

  [[nodiscard]] bool uses_wavefront_frames(
      const RenderMemoryRequest &request) const noexcept override {
    return select_execution(request.device, request.scheduler) == bdpt::Execution::staged;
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
