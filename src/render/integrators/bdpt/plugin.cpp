#include "../transport/bidir/mis.h"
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

class BdptRunner final : public CustomIntegratorRunner, public RenderMemoryProvider {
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
    prepare_resident_subpath(config, exec_cfg);
    if (_execution == bdpt::Execution::staged) {
      _walk_program.emplace();
      bdpt::compile_walks(*_walk_program, exec_cfg, _scene, _camera_projection, _light_meta);
    }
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
    const auto max_depth = shape.depth;
    const auto max_verts = shape.max_vertices();
    _buffers.reserve(_scene->device, shape);
    const auto cam_params = build_bidir_camera_params(
        dispatch.parameters, _camera_projection, {dispatch.width, dispatch.height});

    if (_execution == bdpt::Execution::scalar) {
      ensure_cpu_kernels(max_depth, max_verts);
      _tracer.clear_f32(stream, _buffers.splat_rgb, pixel_count * 3u);
      stream << (*_cpu_mega_k)(_buffers.splat_rgb, dispatch.combined, dispatch.sample_count,
                               dispatch.parameters, cam_params,
                               pixel_count, dispatch.sample_first, total_samples, max_verts)
                    .dispatch(pixel_count);
      stream << (*_cpu_add_splat_k)(_buffers.splat_rgb, dispatch.combined, pixel_count)
                    .dispatch(pixel_count);
      return;
    }

    const auto shadow_cap = shape.shadows();
    _tracer.initialize(_scene, _enable_cache, _walk_program
        ? BidirWavefrontTracer::Tasks::shadows : BidirWavefrontTracer::Tasks::all);
    ensure_kernels(max_depth, max_verts);

    _tracer.clear_f32(stream, _buffers.cam_rgb, pixel_count * 3u);
    _tracer.clear_f32(stream, _buffers.splat_rgb, pixel_count * 3u);

    scheduler::CommandBatch batch{stream, luisa::compute::CommandList{}};
    shape.waves.record(dispatch.sample_first, [&](scheduler::SampleWaves::Wave wave) {
        const auto [sample_first, p_off, p_cnt, num_lanes] = wave;

        // Both walks launch in stream order. The light walk inherits the
        // scratch arena, then hands its final RNG states to connections.
        const auto walk = [&](auto &vertices, auto &counts, auto &init, auto &step,
                              std::uint32_t from_light) {
          if (_walk_program) {
            _walk_program->dispatch(stream, num_lanes, vertices, counts, _buffers.walk_states,
                                    dispatch.parameters, cam_params, p_off, p_cnt,
                                    sample_first, num_lanes, max_verts, from_light);
            return;
          }
          auto &queue = _buffers.closest;
          batch.submit(
              (*_clear_u32_k)(_buffers.counters, 4u).dispatch(4u),
              (*init)(vertices, counts, _buffers.walk_states, queue.active_a, queue.trace_rays, _buffers.counters,
                      dispatch.parameters, cam_params, p_off, p_cnt, sample_first,
                      num_lanes, max_verts).dispatch(num_lanes));
          scheduler::record_wavefront_steps(
              queue.active_a, queue.active_b, {1u, max_verts},
              [&](std::uint32_t bounce, auto queues) {
                auto [input, output, src, dst] = queues;
                _tracer.trace_closest(stream, queue.trace_rays, queue.trace_hits, _buffers.counters, src, num_lanes);
                batch.submit(
                    (*_clear_u32_k)(_buffers.counters.view(dst, 1u), 1u).dispatch(1u),
                    (*step)(vertices, counts, _buffers.walk_states, input, queue.trace_hits,
                            output, queue.trace_rays, _buffers.counters, src, dst,
                            dispatch.parameters, cam_params,
                            num_lanes, bounce, max_verts).dispatch(num_lanes));
              });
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
            _tracer.trace_shadow(stream, _buffers.shadow_items, _buffers.counters, 2u, shadow_cap, _buffers.cam_rgb, _buffers.splat_rgb);
          }
        }
    });

    stream << (*_combine_k)(_buffers.cam_rgb, _buffers.splat_rgb, dispatch.combined, dispatch.sample_count,
                            pixel_count, dispatch.samples)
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
          const bdpt::Walk path{scene, proj, light_meta, cam_verts, cam_counts, walk_states,
                                params, cam, lane, num_lanes, max_v};
          path.start_camera(p_off, p_cnt, sample_first, [&](const Var<WfTraceRayGpu> &ray) noexcept {
            const UInt slot = counters.atomic(0u).fetch_add(1u);
            active_out.write(slot, lane);
            trace_rays.write(slot, ray);
          });
        };
      };
      k.function()->set_name("bdpt_wf_init_cam");
      _init_cam_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [scene, proj, light_meta, block_sz](
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferUInt cam_counts,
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
          const bdpt::Walk path{scene, proj, light_meta, cam_verts, cam_counts, walk_states,
                                params, cam, lane, num_lanes, max_v};
          path.step_camera(cur_idx, hit, [&](const Var<WfTraceRayGpu> &ray) noexcept {
            const UInt slot = counters.atomic(out_cnt_off).fetch_add(1u);
            active_out.write(slot, lane);
            out_rays.write(slot, ray);
          });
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
          const bdpt::Walk path{scene, proj, light_meta, light_verts, light_counts, walk_states,
                                params, cam, lane, num_lanes, max_v};
          path.start_light(p_off, p_cnt, sample_first, [&](const Var<WfTraceRayGpu> &ray) noexcept {
            const UInt slot = counters.atomic(0u).fetch_add(1u);
            active_out.write(slot, lane);
            trace_rays.write(slot, ray);
          });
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
          const bdpt::Walk path{scene, proj, light_meta, light_verts, light_counts, walk_states,
                                params, cam, lane, num_lanes, max_v};
          path.step_light(cur_idx, hit, [&](const Var<WfTraceRayGpu> &ray) noexcept {
            const UInt slot = counters.atomic(out_cnt_off).fetch_add(1u);
            active_out.write(slot, lane);
            out_rays.write(slot, ray);
          });
        };
      };
      k.function()->set_name("bdpt_wf_walk_light");
      _walk_light_k = _scene->device.compile(k, opt);
    }
  }

  void ensure_kernels(std::uint32_t max_depth, std::uint32_t max_verts) {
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
    if (_connect_k && _compiled_max_verts == max_verts) {
      return;
    }
    _compiled_max_verts = max_verts;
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
          PcgRngDsl rng{};
          rng.state = ws.rng_state;
          rng.inc = ws.rng_inc;
          BidirSurfaceContext surf_ctx{scene, params, proj};

          UInt s = s_beg;
          const UInt s_lim = min(s_end, n_light);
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
                  s, t, Bool{debug_mode}, Bool{true}, pix,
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
          combined.write(pix, prev);
          sample_count.write(pix, sample_count.read(pix) + samples);
        };
      };
      k.function()->set_name("bdpt_wf_combine");
      _combine_k = _scene->device.compile(k, opt);
    }
  }

  void ensure_cpu_kernels(std::uint32_t max_depth, std::uint32_t max_verts) {
    _tracer.initialize(_scene, _enable_cache, BidirWavefrontTracer::Tasks::clear_only);
    if (_cpu_mega_k && _compiled_cpu_max_verts == max_verts) {
      return;
    }
    _compiled_cpu_max_verts = max_verts;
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

          LocalVertices cam_verts;
          LocalVertices light_verts;
          const SubpathRecorder walk{
              scene, surf_ctx, light_meta, params, cam, PathCoroutineCutPolicy::none};

          UInt s_i = 0u;
          $while(s_i < total_samples) {
            const UInt sample_id = sample_first + s_i;

            auto rng = bdpt::camera_rng(params.seed, raster, sample_id);
            const auto cam_ray = bidir_camera_generate_ray(cam, px, py, rng.next_float2());
            const UInt cam_cnt = walk.camera(cam_verts, cam_ray, max_v, rng);
            auto lrng = bdpt::light_rng(params.seed, raster, sample_id);
            const UInt light_cnt = walk.light(light_verts, max_v, lrng);

            // Connect all valid strategies, preserving the light stream for NEE.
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
                const UInt s_lim = min(light_cnt, max_depth + 2u - t);

                // s == 0 (camera hit emitter or environment)
                $if(t >= 2u) {
                  Bool s0_ok = true;
                  if (dbg_s >= 0) {
                    s0_ok = (dbg_s == 0);
                  }
                  $if(s0_ok & has_flag(pt, kFlagEmissive)) {
                    const Float3 L_raw = sanitize_radiance(
                        bidir_eval_vertex_emission(
                            scene, light_meta, pt.prim_id, pt.light_dist_idx, pt.ng, pt.wo,
                            has_flag(pt, kFlagInfiniteLight), has_flag(pt, kFlagTwoSidedLight)) * pt.beta);
                    $if(!is_black(L_raw)) {
                      Float mis_w = 1.0f;
                      if (!debug_mode) {
                        const auto pt_minus = cam_verts[t - 2u];
                        const Float pt_rev = bidir_eval_light_origin_pdf(scene, light_meta, pt, pt_minus);
                        const Float pt_minus_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, pt, pt_minus);
                        Var<BidirVertexGpu> dummy_end{};
                        mis_w = connection_weight(
                            light_meta, light_verts, cam_verts, dummy_end, 0u, t,
                            pt_rev, pt_minus_rev, 0.0f, 0.0f,
                            has_flag(pt, kFlagDelta), Bool{false});
                      }
                      cam_acc += sanitize_radiance(L_raw * mis_w);
                    };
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
                      const auto qs = light_verts[s - 1u];
                      $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta)) {
                        const auto cw = bidir_camera_sample_wi(cam, qs.p);
                        $if(cw.valid & (cw.dist > 1.0e-5f)) {
                          const Float3 wi_to_cam = -cw.wi_from_cam;
                          const auto qs_minus = light_verts[s - 2u];
                          const Float3 dir_to_qsm = safe_normalize(qs_minus.p - qs.p);
                          Float3 f_cos = make_float3(0.0f);
                          Float qs_minus_rev = 0.0f;
                          bidir_with_surface_svm_at(
                              scene, surf_ctx, params, qs.p, qs.inst_id, qs.prim_id, qs.bary, qs.wo,
                              [&](shaders::ShaderData &sd,
                                  const shaders::ClosurePool &pool,
                                  const shaders::TransformState &,
                                  const shaders::TriangleVertices &,
                                  const shaders::TriangleNormals &,
                                  Bool) noexcept {
                                const auto ev = bidir_bsdf_eval(
                                    surf_ctx, sd, pool, wi_to_cam, adjoint_importance);
                                f_cos = ev.f_cos;
                                $if(!is_black(f_cos)) {
                                  const auto saved_wi = sd.wi;
                                  sd.wi = wi_to_cam;
                                  const auto rev_ev = bidir_bsdf_eval(
                                      surf_ctx, sd, pool, dir_to_qsm, physical_radiance);
                                  sd.wi = saved_wi;
                                  qs_minus_rev = bidir_convert_pdf(rev_ev.pdf_w, qs, qs_minus);
                                };
                              });
                          $if(!is_black(f_cos)) {
                            const Float d2 = cw.dist * cw.dist;
                            const Float3 L_raw = sanitize_radiance(qs.beta * f_cos * (cw.we_splat / d2));
                            $if(!is_black(L_raw)) {
                              const Bool vis = bidir_test_visibility(
                                  scene, qs.p, qs.ng, qs.inst_id, qs.prim_id,
                                  cw.cam_pos, cam.cam_forward, kInvalidId, kInvalidId, Bool{false});
                              $if(vis) {
                                Float mis_w = 1.0f;
                                if (!debug_mode) {
                                  Var<BidirVertexGpu> sampled_end{};
                                  sampled_end.p = cw.cam_pos;
                                  sampled_end.ng = cam.cam_forward;
                                  sampled_end.ns = cam.cam_forward;
                                  sampled_end.inst_id = kInvalidId;
                                  sampled_end.prim_id = kInvalidId;
                                  sampled_end.packed_type_flags = pack_type_flags(kVertCamera, 0u);
                                  const Float qs_rev = bidir_eval_vertex_pdf_area(
                                      scene, surf_ctx, params, cam, sampled_end, make_float3(0.0f), qs, physical_radiance);
                                  mis_w = connection_weight(
                                      light_meta, light_verts, cam_verts, sampled_end, s, 1u,
                                      0.0f, 0.0f, qs_rev, qs_minus_rev,
                                      Bool{false}, Bool{false});
                                }
                                const Float3 contrib = sanitize_radiance(L_raw * mis_w);
                                $if(!is_black(contrib)) {
                                  const UInt pix_idx = cw.py * cam.window_w + cw.px;
                                  wf_atomic_add_rgb3(splat_rgb, pix_idx, contrib);
                                };
                              };
                            };
                          };
                        };
                      };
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
                      const Float u_light = lrng.next_float();
                      const Float2 u_2d = lrng.next_float2();
                      const auto li = bidir_light_sample_li(scene, light_meta, pt.p, u_light, u_2d);
                      $if(li.valid & (li.pdf_solid > 0.0f)) {
                        UInt lflags = kFlagEmissive;
                        $if(li.is_delta) { lflags |= kFlagDelta; };
                        $if(li.is_infinite) { lflags |= kFlagInfiniteLight; };
                        $if(li.two_sided) { lflags |= kFlagTwoSidedLight; };
                        Var<BidirVertexGpu> sampled_end{};
                        sampled_end.p = li.light_p;
                        sampled_end.ng = li.light_ng;
                        sampled_end.ns = li.light_ng;
                        sampled_end.pdf_fwd = select(li.pdf_pos, li.pdf_dir, li.is_infinite);
                        sampled_end.inst_id = kInvalidId;
                        sampled_end.prim_id = li.light_prim;
                        sampled_end.light_dist_idx = li.shader_id;
                        sampled_end.packed_type_flags = pack_type_flags(kVertLight, lflags);

                        Float3 f_cos = make_float3(0.0f);
                        Float qs_rev = 0.0f;
                        Float pt_minus_rev = 0.0f;
                        bidir_with_surface_svm_at(
                            scene, surf_ctx, params, pt.p, pt.inst_id, pt.prim_id, pt.bary, pt.wo,
                            [&](shaders::ShaderData &sd,
                                const shaders::ClosurePool &pool,
                                const shaders::TransformState &,
                                const shaders::TriangleVertices &,
                                const shaders::TriangleNormals &,
                                Bool) noexcept {
                              const auto ev = bidir_bsdf_eval(
                                  surf_ctx, sd, pool, li.wi, physical_radiance);
                              f_cos = ev.f_cos;
                              $if(!is_black(f_cos)) {
                                qs_rev = bidir_convert_pdf(ev.pdf_w, pt, sampled_end);
                                const auto saved_wi = sd.wi;
                                sd.wi = li.wi;
                                const auto rev_ev = bidir_bsdf_eval(
                                    surf_ctx, sd, pool, dir_to_ptm, adjoint_importance);
                                sd.wi = saved_wi;
                                pt_minus_rev = bidir_convert_pdf(rev_ev.pdf_w, pt, pt_minus);
                              };
                            });

                        $if(!is_black(f_cos)) {
                          const Float3 L_raw = sanitize_radiance(pt.beta * f_cos * li.Le / li.pdf_solid);
                          $if(!is_black(L_raw)) {
                            const UInt prim1 = select(li.light_prim, UInt{kInvalidId}, (li.light_prim & kAnalyticLightTag) != 0u);
                            const Bool vis = bidir_test_visibility(
                                scene, pt.p, pt.ng, pt.inst_id, pt.prim_id,
                                li.light_p, li.light_ng, kInvalidId, prim1, li.is_infinite);
                            $if(vis) {
                              Float mis_w = 1.0f;
                              if (!debug_mode) {
                                const Float pt_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, sampled_end, pt);
                                mis_w = connection_weight(
                                    light_meta, light_verts, cam_verts, sampled_end, 1u, t,
                                    pt_rev, pt_minus_rev, qs_rev, 0.0f,
                                    Bool{false}, has_flag(sampled_end, kFlagDelta));
                              }
                              cam_acc += sanitize_radiance(L_raw * mis_w);
                            };
                          };
                        };
                      };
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
                      const auto qs = light_verts[s - 1u];
                      $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta)) {
                        const Float3 d = qs.p - pt.p;
                        const Float d2 = dot(d, d);
                        $if(d2 > 1.0e-10f) {
                          const Float3 w_zy = d * rsqrt(d2);
                          const Float3 w_yz = -w_zy;
                          const auto qs_minus = light_verts[s - 2u];
                          const Float3 dir_to_qsm = safe_normalize(qs_minus.p - qs.p);

                          Float3 f_pt_cos = make_float3(0.0f);
                          Float qs_rev = 0.0f;
                          Float pt_minus_rev = 0.0f;
                          bidir_with_surface_svm_at(
                              scene, surf_ctx, params, pt.p, pt.inst_id, pt.prim_id, pt.bary, pt.wo,
                              [&](shaders::ShaderData &sd,
                                  const shaders::ClosurePool &pool,
                                  const shaders::TransformState &,
                                  const shaders::TriangleVertices &,
                                  const shaders::TriangleNormals &,
                                  Bool) noexcept {
                                const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, w_zy, physical_radiance);
                                f_pt_cos = ev.f_cos;
                                $if(!is_black(f_pt_cos)) {
                                  qs_rev = bidir_convert_pdf(ev.pdf_w, pt, qs);
                                  const auto saved_wi = sd.wi;
                                  sd.wi = w_zy;
                                  const auto rev_ev = bidir_bsdf_eval(surf_ctx, sd, pool, dir_to_ptm, adjoint_importance);
                                  sd.wi = saved_wi;
                                  pt_minus_rev = bidir_convert_pdf(rev_ev.pdf_w, pt, pt_minus);
                                };
                              });

                          $if(!is_black(f_pt_cos)) {
                            Float3 f_qs_cos = make_float3(0.0f);
                            Float pt_rev = 0.0f;
                            Float qs_minus_rev = 0.0f;
                            bidir_with_surface_svm_at(
                                scene, surf_ctx, params, qs.p, qs.inst_id, qs.prim_id, qs.bary, qs.wo,
                                [&](shaders::ShaderData &sd,
                                    const shaders::ClosurePool &pool,
                                    const shaders::TransformState &,
                                    const shaders::TriangleVertices &,
                                    const shaders::TriangleNormals &,
                                    Bool) noexcept {
                                  const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, w_yz, adjoint_importance);
                                  f_qs_cos = ev.f_cos;
                                  $if(!is_black(f_qs_cos)) {
                                    pt_rev = bidir_convert_pdf(ev.pdf_w, qs, pt);
                                    const auto saved_wi = sd.wi;
                                    sd.wi = w_yz;
                                    const auto rev_ev = bidir_bsdf_eval(surf_ctx, sd, pool, dir_to_qsm, physical_radiance);
                                    sd.wi = saved_wi;
                                    qs_minus_rev = bidir_convert_pdf(rev_ev.pdf_w, qs, qs_minus);
                                  };
                                });

                            $if(!is_black(f_qs_cos)) {
                              const Float3 L_raw = sanitize_radiance(pt.beta * f_pt_cos * f_qs_cos * qs.beta / d2);
                              $if(!is_black(L_raw)) {
                                const Bool vis = bidir_test_visibility(
                                    scene, pt.p, pt.ng, pt.inst_id, pt.prim_id,
                                    qs.p, qs.ng, qs.inst_id, qs.prim_id, Bool{false});
                                $if(vis) {
                                  Float mis_w = 1.0f;
                                  if (!debug_mode) {
                                    Var<BidirVertexGpu> dummy_end{};
                                    mis_w = connection_weight(
                                        light_meta, light_verts, cam_verts, dummy_end, s, t,
                                        pt_rev, pt_minus_rev, qs_rev, qs_minus_rev,
                                        Bool{false}, Bool{false});
                                  }
                                  cam_acc += sanitize_radiance(L_raw * mis_w);
                                };
                              };
                            };
                          };
                        };
                      };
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
  std::optional<bdpt::WalkProgram> _walk_program;

  std::optional<Shader1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BdptWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceRayGpu>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _init_cam_k;
  std::optional<Shader1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BdptWalkStateGpu>,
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
      Buffer<float>, Buffer<float>, Buffer<luisa::float4>, Buffer<luisa::uint>,
      std::uint32_t, std::uint32_t>> _combine_k;
  std::optional<Shader1D<Buffer<luisa::uint>, std::uint32_t>> _clear_u32_k;
  std::optional<Shader1D<
      Buffer<float>, Buffer<luisa::float4>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _cpu_mega_k;
  std::optional<Shader1D<
      Buffer<float>, Buffer<luisa::float4>, std::uint32_t>> _cpu_add_splat_k;
  std::uint32_t _compiled_max_verts{0u};
  std::uint32_t _compiled_cpu_max_verts{0u};
};

class BdptIntegratorPlugin final : public RunnerPlugin<BdptRunner>, public RenderMemoryProvider {
public:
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
