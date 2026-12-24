#include "../transport/bidir_light.h"
#include "../transport/bidir_wavefront.h"
#include "gdpt_bsdf.h"
#include "gdpt_cpu_megakernel.h"
#include "gdpt_poisson.h"
#include "gdpt_subsurface.h"
#include "gdpt_types.h"

#include "../curve_ribbon_component.h"
#include "../path_kernel_builder.h"
#include "../path_kernel_executor.h"
#include "../detail/host_profiler_hook.h"

#include <psycles/luisa/integrator.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace psycles::luisa_backend::detail {
namespace {

using namespace bidir;
using namespace gdpt;
using luisa::compute::isinf;
using luisa::compute::isnan;

[[nodiscard]] inline Float gdpt_rc_geom_jacobian(
    Float3 x_prev_p, Float3 x_k_p, Float3 x_k_ng,
    Float3 y_prev_p, Float3 dir_y, Float dist_y2) noexcept {
  const Float3 d_x = x_k_p - x_prev_p;
  const Float dist_x2 = dot(d_x, d_x);
  const Float cos_kx = abs(dot(x_k_ng, -d_x * rsqrt(max(dist_x2, 1.0e-20f))));
  const Float cos_ky = abs(dot(x_k_ng, -dir_y));
  const Float num = cos_ky * dist_x2;
  const Float den = max(dist_y2 * cos_kx, 1.0e-20f);
  return num / den;
}

[[nodiscard]] inline Bool gdpt_traverse_any_missed(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt skip_inst0,
    UInt skip_prim0,
    UInt skip_inst1,
    UInt skip_prim1) noexcept {
  const auto on_surface = [&](auto &candidate) noexcept {
    const auto h = candidate.hit();
    const Bool s0 = (h->inst == skip_inst0) & (h->prim == skip_prim0);
    const Bool s1 = (skip_prim1 != kInvalidId) & (h->prim == skip_prim1) &
                    ((skip_inst1 == kInvalidId) | (h->inst == skip_inst1));
    $if(!s0 & !s1) {
      candidate.commit();
    };
  };
  if (!scene->curve_geometries.empty()) {
    const auto ribbon = make_curve_ribbon_component();
    return scene->accel->traverse_any(ray, {.visibility_mask = 0xffu})
        .on_surface_candidate(on_surface)
        .on_procedural_candidate([&](auto &candidate) noexcept {
          bidir_handle_curve_procedural_candidate(
              scene, *ribbon, candidate,
              skip_inst0, skip_prim0, skip_inst1, skip_prim1);
        })
        .trace()
        ->miss();
  }
  return scene->accel->traverse_any(ray, {.visibility_mask = 0xffu})
      .on_surface_candidate(on_surface)
      .trace()
      ->miss();
}

[[nodiscard]] inline Var<GdptSssWalkItemGpu> gdpt_make_sss_item(
    Float3 entry_p, UInt entry_inst, Float3 entry_ng, UInt entry_prim, Float3 wi,
    const Var<GdptBsdfSample> &bs,
    Float3 beta, Float3 beta_sub,
    UInt lane_idx, UInt base_lane, UInt pixel_idx, UInt depth,
    UInt path_seed, UInt rc_state, UInt grad_idx, UInt grad_axis_and_sign) noexcept {
  Var<GdptSssWalkItemGpu> swi{};
  swi.entry_p = entry_p;
  swi.entry_inst = entry_inst;
  swi.entry_ng = entry_ng;
  swi.entry_prim = entry_prim;
  swi.wi = wi;
  swi.bssrdf_ior = bs.bssrdf_ior;
  swi.bssrdf_albedo = bs.bssrdf_albedo;
  swi.bssrdf_roughness = bs.bssrdf_roughness;
  swi.bssrdf_radius = bs.bssrdf_radius;
  swi.bssrdf_anisotropy = bs.bssrdf_anisotropy;
  swi.bssrdf_normal = bs.bssrdf_normal;
  swi.bssrdf_method = bs.bssrdf_method;
  swi.beta = beta;
  swi.lane_idx = lane_idx;
  swi.beta_sub = beta_sub;
  swi.base_lane = base_lane;
  swi.pixel_idx = pixel_idx;
  swi.depth = depth;
  swi.path_seed = path_seed;
  swi.rc_state = rc_state;
  swi.grad_idx = grad_idx;
  swi.grad_axis_and_sign = grad_axis_and_sign;
  return swi;
}

class GdptRunner final : public CustomIntegratorRunner {
public:
  GdptRunner(const PathKernelConfig &config,
             const PathKernelExecutorConfig &exec_cfg,
             contract::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera_projection},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(*config.scene)} {}

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool is_first_batch) override {
    [[maybe_unused]] auto _hp = detail::host_profile_zone("psycles.gdpt.render");
    const std::uint32_t width = std::max(dispatch.width, 1u);
    const std::uint32_t height = std::max(dispatch.height, 1u);
    const std::uint32_t pixel_count = std::max(dispatch.pixel_count, 1u);
    const std::uint32_t max_depth = std::clamp(dispatch.parameters.max_bounces, 1u, kGdptMaxDepth);
    const std::uint32_t stride_d = max_depth + 1u;
    const bool is_cpu = _scene->device.backend_name() == "fallback";
    const bool has_sss = _scene->subsurface_accel.has_value();

    const std::uint32_t total_samples = std::max(dispatch.samples, 1u);
    const PixelWindow win{.x = 0u, .y = 0u, .width = width, .height = height};
    const auto cam_params = build_bidir_camera_params(dispatch.parameters, _camera_projection, win);
    const float tau_r = std::clamp(_int_cfg.gdpt_roughness_threshold, 0.0f, 1.0f);
    const float d_min = std::max(_int_cfg.gdpt_min_distance, 0.0f);

    if (is_cpu) {
      ensure_cpu_buffers_and_kernel(pixel_count, has_sss);
      if (is_first_batch || _accum_samples == 0u) {
        _tracer.clear_f32(stream, _accum_primal, pixel_count * 3u);
        _tracer.clear_f32(stream, _accum_gx, pixel_count * 3u);
        _tracer.clear_f32(stream, _accum_gy, pixel_count * 3u);
        _accum_samples = 0u;
      }
      stream << (*_cpu_mega_k)(_accum_primal, _accum_gx, _accum_gy,
                               dispatch.parameters, cam_params,
                               pixel_count, dispatch.sample_first, total_samples,
                               max_depth, tau_r, d_min)
                    .dispatch(pixel_count);
      _accum_samples += total_samples;
      _poisson.solve(_scene->device, stream, _accum_primal, _accum_gx, _accum_gy,
                     dispatch.combined, dispatch.sample_count,
                     width, height, _accum_samples, _int_cfg);
      return;
    }

    const std::uint64_t total_lanes =
        static_cast<std::uint64_t>(pixel_count) * static_cast<std::uint64_t>(total_samples);
    const std::uint32_t base_wave_cap = 32768u;
    const std::uint32_t alloc_base = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(total_lanes, base_wave_cap));
    const std::uint32_t alloc_shift = alloc_base * kGdptNeighborCount;
    const std::uint32_t base_shadow_cap = has_sss ? (alloc_base * 2u) : alloc_base;
    const std::uint32_t grad_shadow_cap = has_sss ? (alloc_shift * 3u) : (alloc_shift * 2u);
    const std::uint32_t rc_vis_cap = alloc_shift;

    ensure_buffers(pixel_count, alloc_base, alloc_shift, stride_d,
                   base_shadow_cap, grad_shadow_cap, rc_vis_cap, has_sss);
    ensure_kernels(max_depth, stride_d, false, has_sss);

    if (is_first_batch || _accum_samples == 0u) {
      _tracer.clear_f32(stream, _accum_primal, pixel_count * 3u);
      _tracer.clear_f32(stream, _accum_gx, pixel_count * 3u);
      _tracer.clear_f32(stream, _accum_gy, pixel_count * 3u);
      _accum_samples = 0u;
    }

    for (std::uint32_t s_off = 0u; s_off < total_samples;) {
      const std::uint32_t max_s_this = std::max(1u, alloc_base / pixel_count);
      const std::uint32_t s_batch = std::min(max_s_this, total_samples - s_off);
      const std::uint32_t p_step =
          (s_batch == 1u && pixel_count > alloc_base) ? alloc_base : pixel_count;

      for (std::uint32_t p_off = 0u; p_off < pixel_count; p_off += p_step) {
        const std::uint32_t p_cnt = std::min(p_step, pixel_count - p_off);
        const std::uint32_t num_base = p_cnt * s_batch;
        const std::uint32_t num_shift = num_base * kGdptNeighborCount;

        // Clear per-wave scratch buffers
        _tracer.clear_f32(stream, _base_nee_replay_rgb, num_base * stride_d * 3u);
        if (has_sss) {
          _tracer.clear_f32(stream, _base_sss_nee_rgb, num_base * stride_d * 3u);
        } else {
          _tracer.clear_f32(stream, _base_sss_nee_rgb, 3u);
        }
        _tracer.clear_u32(stream, _base_rc_nee_vis, num_base);
        _tracer.clear_f32(stream, _rc_L_deeper, num_base * 3u);
        _tracer.clear_f32(stream, _rc_base_C_deeper, num_base * 3u);

        // Phase 1: Base path wavefront
        _tracer.clear_u32(stream, _counters, 5u);
        stream << (*_base_init_k)(_base_walks, _base_recs, _rc_recs,
                                  _active_a, _trace_rays, _counters,
                                  dispatch.parameters, cam_params,
                                  p_off, p_cnt, dispatch.sample_first + s_off,
                                  num_base, stride_d)
                      .dispatch(num_base);

        for (std::uint32_t d = 0u; d <= max_depth; ++d) {
          const bool flip = (d & 1u) != 0u;
          auto &in_idx = flip ? _active_b : _active_a;
          auto &out_idx = flip ? _active_a : _active_b;
          const std::uint32_t in_cnt_off = flip ? 1u : 0u;
          const std::uint32_t out_cnt_off = flip ? 0u : 1u;

          _tracer.trace_closest(stream, _trace_rays, _trace_hits, _counters, in_cnt_off, num_base);
          _tracer.clear_u32(stream, _counters.view(out_cnt_off, 1u), 1u);
          _tracer.clear_u32(stream, _counters.view(2u, 2u), 2u);
          stream << (*_base_bounce_k)(_base_walks, _base_recs, _rc_recs,
                                      _rc_L_deeper, _rc_base_C_deeper, _accum_primal,
                                      in_idx, _trace_hits, out_idx, _trace_rays,
                                      _base_shadows, _base_sss_items, _counters,
                                      in_cnt_off, out_cnt_off, base_shadow_cap, alloc_base,
                                      dispatch.parameters, cam_params,
                                      num_base, d, stride_d, max_depth, tau_r, d_min)
                        .dispatch(num_base);
          if (has_sss) {
            stream << (*_base_sss_k)(_base_sss_items, _counters, 3u, alloc_base,
                                     _base_walks, out_idx, _trace_rays,
                                     _base_shadows, out_cnt_off, base_shadow_cap,
                                     dispatch.parameters)
                          .dispatch(alloc_base);
          }
          stream << (*_base_shadow_k)(_base_shadows, _counters, 2u, base_shadow_cap,
                                      _accum_primal, _base_nee_replay_rgb,
                                      _base_sss_nee_rgb,
                                      _base_rc_nee_vis, _rc_L_deeper, _rc_base_C_deeper,
                                      stride_d)
                        .dispatch(base_shadow_cap);
        }

        // Phase 2: 4-neighbor hybrid shift wavefront
        _tracer.clear_u32(stream, _counters, 5u);
        stream << (*_shift_init_k)(_shift_walks, _active_a, _trace_rays, _counters,
                                   dispatch.parameters, cam_params,
                                   p_off, p_cnt, dispatch.sample_first + s_off,
                                   num_base, num_shift)
                      .dispatch(num_shift);

        for (std::uint32_t d = 0u; d <= max_depth; ++d) {
          const bool flip = (d & 1u) != 0u;
          auto &in_idx = flip ? _active_b : _active_a;
          auto &out_idx = flip ? _active_a : _active_b;
          const std::uint32_t in_cnt_off = flip ? 1u : 0u;
          const std::uint32_t out_cnt_off = flip ? 0u : 1u;

          _tracer.trace_closest(stream, _trace_rays, _trace_hits, _counters, in_cnt_off, num_shift);
          _tracer.clear_u32(stream, _counters.view(out_cnt_off, 1u), 1u);
          _tracer.clear_u32(stream, _counters.view(2u, 3u), 3u);
          stream << (*_shift_bounce_k)(_shift_walks, _base_recs, _base_nee_replay_rgb,
                                       _base_sss_nee_rgb,
                                       _rc_recs, _base_rc_nee_vis, _rc_base_C_deeper,
                                       _accum_gx, _accum_gy,
                                       in_idx, _trace_hits, out_idx, _trace_rays,
                                       _grad_shadows, _rc_vis_items, _shift_sss_items, _counters,
                                       in_cnt_off, out_cnt_off, grad_shadow_cap, rc_vis_cap, alloc_shift,
                                       dispatch.parameters, cam_params,
                                       num_shift, d, stride_d, max_depth, tau_r, d_min)
                        .dispatch(num_shift);
          if (has_sss) {
            stream << (*_shift_sss_k)(_shift_sss_items, _counters, 4u, alloc_shift,
                                      _shift_walks, out_idx, _trace_rays, _grad_shadows,
                                      _base_recs, _base_nee_replay_rgb, _base_sss_nee_rgb,
                                      _rc_recs, _base_rc_nee_vis, _rc_base_C_deeper,
                                      _accum_gx, _accum_gy,
                                      out_cnt_off, grad_shadow_cap, stride_d,
                                      dispatch.parameters)
                          .dispatch(alloc_shift);
          }
          stream << (*_grad_shadow_k)(_grad_shadows, _counters, 2u, grad_shadow_cap,
                                      _accum_gx, _accum_gy)
                        .dispatch(grad_shadow_cap);
          _tracer.clear_u32(stream, _counters.view(2u, 1u), 1u);
          stream << (*_rc_vis_k)(_rc_vis_items, _counters, 3u, 2u, rc_vis_cap,
                                 _rc_vis_passed, _rc_recs, _base_rc_nee_vis,
                                 _rc_base_C_deeper, _accum_gx, _accum_gy)
                        .dispatch(rc_vis_cap);
          stream << (*_rc_eval_xk_k)(_rc_vis_items, _rc_vis_passed, _counters, 2u, rc_vis_cap,
                                     _rc_recs, _base_rc_nee_vis, _rc_L_deeper, _rc_base_C_deeper,
                                     _accum_gx, _accum_gy,
                                     dispatch.parameters, tau_r)
                        .dispatch(rc_vis_cap);
        }
      }
      s_off += s_batch;
    }

    _accum_samples += total_samples;
    _poisson.solve(_scene->device, stream, _accum_primal, _accum_gx, _accum_gy,
                   dispatch.combined, dispatch.sample_count,
                   width, height, _accum_samples, _int_cfg);
  }

private:
  void ensure_cpu_buffers_and_kernel(std::uint32_t pixel_count, bool has_sss) {
    _tracer.initialize(_scene, _enable_cache);
    _poisson.initialize(_scene->device, _enable_cache);
    if (!_accum_primal || _accum_primal.size() < static_cast<std::size_t>(pixel_count) * 3u) {
      _accum_primal = _scene->device.create_buffer<float>(static_cast<std::size_t>(pixel_count) * 3u);
      _accum_gx = _scene->device.create_buffer<float>(static_cast<std::size_t>(pixel_count) * 3u);
      _accum_gy = _scene->device.create_buffer<float>(static_cast<std::size_t>(pixel_count) * 3u);
      _accum_samples = 0u;
    }
    if (!_cpu_mega_k) {
      const ShaderOption opt{.enable_cache = _enable_cache};
      _cpu_mega_k = gdpt_compile_cpu_megakernel(
          _scene, _camera_projection, _light_meta, has_sss, opt);
    }
  }

  void ensure_buffers(std::uint32_t pixel_count,
                      std::uint32_t alloc_base,
                      std::uint32_t alloc_shift,
                      std::uint32_t stride_d,
                      std::uint32_t base_shadow_cap,
                      std::uint32_t grad_shadow_cap,
                      std::uint32_t rc_vis_cap,
                      bool has_sss) {
    _tracer.initialize(_scene, _enable_cache);
    _poisson.initialize(_scene->device, _enable_cache);

    if (!_accum_primal || _accum_primal.size() < static_cast<std::size_t>(pixel_count) * 3u) {
      _accum_primal = _scene->device.create_buffer<float>(static_cast<std::size_t>(pixel_count) * 3u);
      _accum_gx = _scene->device.create_buffer<float>(static_cast<std::size_t>(pixel_count) * 3u);
      _accum_gy = _scene->device.create_buffer<float>(static_cast<std::size_t>(pixel_count) * 3u);
      _accum_samples = 0u;
    }
    if (!_counters || _counters.size() < 5u) {
      _counters = _scene->device.create_buffer<luisa::uint>(5u);
    }
    const std::size_t rec_sz = static_cast<std::size_t>(alloc_base) * stride_d;
    if (!_base_recs || _base_recs.size() < rec_sz) {
      _base_recs = _scene->device.create_buffer<GdptBaseBounceRecGpu>(rec_sz);
      _base_nee_replay_rgb = _scene->device.create_buffer<float>(rec_sz * 3u);
    }
    const std::size_t sss_nee_sz = has_sss ? (rec_sz * 3u) : 3u;
    if (!_base_sss_nee_rgb || _base_sss_nee_rgb.size() < sss_nee_sz) {
      _base_sss_nee_rgb = _scene->device.create_buffer<float>(sss_nee_sz);
    }
    if (!_base_walks || _base_walks.size() < alloc_base) {
      _base_walks = _scene->device.create_buffer<GdptBaseWalkGpu>(alloc_base);
      _rc_recs = _scene->device.create_buffer<GdptReconnectRecGpu>(alloc_base);
      _base_rc_nee_vis = _scene->device.create_buffer<luisa::uint>(alloc_base);
      _rc_L_deeper = _scene->device.create_buffer<float>(static_cast<std::size_t>(alloc_base) * 3u);
      _rc_base_C_deeper = _scene->device.create_buffer<float>(static_cast<std::size_t>(alloc_base) * 3u);
    }
    if (!_shift_walks || _shift_walks.size() < alloc_shift) {
      _shift_walks = _scene->device.create_buffer<GdptShiftWalkGpu>(alloc_shift);
      _active_a = _scene->device.create_buffer<luisa::uint>(alloc_shift);
      _active_b = _scene->device.create_buffer<luisa::uint>(alloc_shift);
      _trace_rays = _scene->device.create_buffer<WfTraceRayGpu>(alloc_shift);
      _trace_hits = _scene->device.create_buffer<WfTraceHitGpu>(alloc_shift);
    }
    if (!_base_shadows || _base_shadows.size() < base_shadow_cap) {
      _base_shadows = _scene->device.create_buffer<GdptBaseShadowItemGpu>(base_shadow_cap);
    }
    if (!_grad_shadows || _grad_shadows.size() < grad_shadow_cap) {
      _grad_shadows = _scene->device.create_buffer<GdptGradShadowItemGpu>(grad_shadow_cap);
    }
    if (!_rc_vis_items || _rc_vis_items.size() < rc_vis_cap) {
      _rc_vis_items = _scene->device.create_buffer<GdptRcVisItemGpu>(rc_vis_cap);
      _rc_vis_passed = _scene->device.create_buffer<luisa::uint>(rc_vis_cap);
    }
    const std::size_t base_sss_cap = has_sss ? alloc_base : 1u;
    const std::size_t shift_sss_cap = has_sss ? alloc_shift : 1u;
    if (!_base_sss_items || _base_sss_items.size() < base_sss_cap) {
      _base_sss_items = _scene->device.create_buffer<GdptSssWalkItemGpu>(base_sss_cap);
    }
    if (!_shift_sss_items || _shift_sss_items.size() < shift_sss_cap) {
      _shift_sss_items = _scene->device.create_buffer<GdptSssWalkItemGpu>(shift_sss_cap);
    }
  }

  void ensure_kernels(std::uint32_t max_depth, std::uint32_t stride_d, bool is_cpu, bool has_sss) {
    if (_rc_eval_xk_k && _compiled_stride_d == stride_d && (!has_sss || _shift_sss_k)) {
      return;
    }
    _compiled_stride_d = stride_d;
    (void)max_depth;
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const std::uint32_t block_sz = is_cpu ? 64u : 128u;
    const ShaderOption opt{.enable_cache = _enable_cache};

    // 1. Base init kernel
    {
      Kernel1D k = [block_sz](
                       BufferVar<GdptBaseWalkGpu> walks,
                       BufferVar<GdptBaseBounceRecGpu> recs,
                       BufferVar<GdptReconnectRecGpu> rc_recs,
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
          const UInt pix = p_off + (b % p_cnt);
          const UInt sample_id = sample_first + (b / p_cnt);
          const UInt px = pix % cam.window_w;
          const UInt py = pix / cam.window_w;
          const UInt seed = gdpt_path_seed(params.seed, pix, sample_id);

          Var<GdptReconnectRecGpu> rc0{};
          rc0.rc_depth = kGdptNoReconnect;
          rc0.base_max_d = 0u;
          rc0.flags = 0u;
          rc0.x_k_inst = kInvalidId;
          rc0.x_k_prim = kInvalidId;
          rc_recs.write(b, rc0);

          const UInt rbase = b * s_d;
          UInt i = 0u;
          $while(i < s_d) {
            Var<GdptBaseBounceRecGpu> empty_r{};
            empty_r.flags = 0u;
            empty_r.em_rc_inst = kInvalidId;
            empty_r.em_rc_prim = kInvalidId;
            recs.write(rbase + i, empty_r);
            i += 1u;
          };

          const Float2 sub_u = gdpt_rand_subpixel(seed);
          const auto cr = bidir_camera_generate_ray(cam, px, py, sub_u);
          $if(cr.valid) {
            Var<GdptBaseWalkGpu> ws{};
            ws.ray_o = cr.origin;
            ws.ray_d = cr.dir;
            ws.beta = make_float3(1.0f);
            ws.beta_sub = make_float3(1.0f);
            ws.prev_bsdf_pdf = 0.0f;
            ws.prev_p = cr.origin;
            ws.skip_inst = kInvalidId;
            ws.skip_prim = kInvalidId;
            ws.path_seed = seed;
            ws.pixel_idx = pix;
            ws.rc_state = 0u;
            ws.prev_flags = kGdptPrevDelta;
            walks.write(b, ws);

            const UInt slot = counters.atomic(0u).fetch_add(1u);
            active_out.write(slot, b);
            Var<WfTraceRayGpu> tr{};
            tr.origin = cr.origin;
            tr.dir = cr.dir;
            tr.t_max = kInfDist;
            tr.skip_inst = kInvalidId;
            tr.skip_prim = kInvalidId;
            trace_rays.write(slot, tr);
          };
        };
      };
      k.function()->set_name("gdpt_base_init");
      _base_init_k = _scene->device.compile(k, opt);
    }

    // 2. Base bounce kernel (1 SVM eval)
    {
      Kernel1D k = [scene, proj, light_meta, block_sz, has_sss](
                       BufferVar<GdptBaseWalkGpu> walks,
                       BufferVar<GdptBaseBounceRecGpu> recs,
                       BufferVar<GdptReconnectRecGpu> rc_recs,
                       BufferFloat rc_L_deeper,
                       BufferFloat rc_base_C_deeper,
                       BufferFloat accum_primal,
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
          const UInt rec_idx = b * s_d + depth;
          const Float3 ray_o = ws.ray_o;
          const Float3 ray_d = ws.ray_d;
          const Float3 beta = ws.beta;
          const Float3 beta_sub = ws.beta_sub;
          const Bool prev_is_delta = (ws.prev_flags & kGdptPrevDelta) != 0u;
          const Bool prev_is_rough = (ws.prev_flags & kGdptPrevRough) != 0u;
          const UInt rc_state = ws.rc_state;

          $if(rc_state == 0u) {
            auto rc = rc_recs.read(b);
            rc.base_max_d = depth;
            rc_recs.write(b, rc);
          };

          const Float tri_t = select(kInfDist, hit.t, hit.hit != 0u);
          const auto al_hit = bidir_intersect_analytic_area_light(
              scene, light_meta, ray_o, ray_d, tri_t);

          auto handle_emission_hit = [&](Float3 Le, Float l_pdf_w, Float3 hit_p,
                                         Float3 hit_ng, Float hit_t,
                                         UInt em_inst, UInt em_prim,
                                         Bool is_finite_em, Bool is_env,
                                         Bool two_sided, Float em_pdf_pos) noexcept {
            Float mis_w = 1.0f;
            $if(!prev_is_delta & (l_pdf_w > 0.0f)) {
              mis_w = ws.prev_bsdf_pdf / max(ws.prev_bsdf_pdf + l_pdf_w, 1.0e-12f);
            };
            const Float3 unit_em = sanitize_radiance(Le * mis_w);
            const Float3 C_em = sanitize_radiance(beta * unit_em);
            $if(!is_black(C_em)) {
              gdpt_atomic_add_signed_rgb3(accum_primal, ws.pixel_idx, C_em);
              $if(rc_state == 0u) {
                auto rec = recs.read(rec_idx);
                const Float cos_l = abs(dot(hit_ng, -ray_d));
                const Bool do_em_rc = is_finite_em & (depth >= 1u) & prev_is_rough &
                                      (hit_t >= d_min) & (cos_l > kGdptCosMin);
                $if(do_em_rc) {
                  rec.em_rc_p = hit_p;
                  rec.em_rc_ng = hit_ng;
                  rec.em_rc_Le = sanitize_radiance(Le);
                  rec.em_rc_prev_p = ws.prev_p;
                  rec.em_rc_base_C = C_em;
                  rec.em_rc_pdf_pos = em_pdf_pos;
                  rec.em_rc_prev_pdf = ws.prev_bsdf_pdf;
                  rec.em_rc_inst = em_inst;
                  rec.em_rc_prim = em_prim;
                  rec.flags |= kGdptBounceEmRcValid | select(0u, kGdptBounceEmRcTwoSided, two_sided);
                }
                $else {
                  rec.C_em_replay = C_em;
                  rec.flags |= kGdptBounceEmReplayValid | select(0u, kGdptBounceEmIsEnv, is_env);
                };
                recs.write(rec_idx, rec);
              }
              $elif(rc_state == 2u) {
                auto rc = rc_recs.read(b);
                rc.rc_next_em_Le = sanitize_radiance(Le);
                rc.rc_next_em_l_pdf_w = l_pdf_w;
                rc.rc_next_em_base_C = C_em;
                rc.flags |= kGdptRcNextEmValid;
                rc_recs.write(b, rc);
              }
              $else {
                gdpt_atomic_add_signed_rgb3(rc_base_C_deeper, b, C_em);
                gdpt_atomic_add_signed_rgb3(rc_L_deeper, b, sanitize_radiance(beta_sub * unit_em));
              };
            };
          };

          $if(al_hit.valid) {
            const Float cos_l = max(abs(dot(al_hit.ng, -ray_d)), 1.0e-6f);
            const Float l_pdf_w = al_hit.pdf_pos * (al_hit.t * al_hit.t) / cos_l;
            handle_emission_hit(al_hit.Le, l_pdf_w, al_hit.hit_p, al_hit.ng, al_hit.t,
                                kInvalidId, kInvalidId, Bool{true}, Bool{false}, Bool{false},
                                al_hit.pdf_pos);
          }
          $elif(hit.hit == 0u) {
            if (light_meta.has_background) {
              const Float3 env_L = bidir_eval_env_radiance(scene, light_meta, ray_d);
              const Float l_pdf_w = (light_meta.has_env_in_dist != 0u)
                                        ? (std::max(light_meta.light_selection_pdf, 0.0f) * kInv4Pi)
                                        : 0.0f;
              handle_emission_hit(env_L, l_pdf_w, ray_o, -ray_d, kInfDist,
                                  kInvalidId, kInvalidId, Bool{false}, Bool{true}, Bool{false},
                                  0.0f);
            }
          }
          $else {
            const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
            Float3 hit_p = ray_o + ray_d * hit.t;
            const Float3 wi = -ray_d;
            Float3 next_o = make_float3(0.0f);
            Float3 next_d = make_float3(0.0f);
            Float3 next_beta = make_float3(0.0f);
            Float3 next_beta_sub = beta_sub;
            Float next_pdf = 0.0f;
            UInt next_prev_flags = 0u;
            UInt next_rc_state = rc_state;
            Bool keep_going = false;

            BidirSurfaceContext surf_ctx{scene, params, proj};
            bidir_with_ray_hit_svm(
                scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary, hit.t,
                [&](cycles_svm::ShaderData &sd,
                    const cycles_svm::ClosurePool &pool,
                    const cycles_svm::TransformState &transforms,
                    const cycles_svm::TriangleVertices &verts,
                    const cycles_svm::TriangleNormals &norms,
                    Bool backfacing) noexcept {
                  const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                  hit_p = dg.p;
                  const Bool is_curve =
                      (sd.type & static_cast<unsigned>(compiler::cycles_svm::PRIMITIVE_CURVE)) != 0u;
                  const Float3 em = bidir_shader_emission_radiance(sd);
                  $if(!is_black(em)) {
                    const Float cos_l = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                    const Float l_pdf_w =
                        (light_meta.triangle_area_pdf > 0.0f)
                            ? (light_meta.triangle_area_pdf * (hit.t * hit.t) / cos_l)
                            : 0.0f;
                    handle_emission_hit(em, l_pdf_w, hit_p, dg.ng, hit.t,
                                        hit.inst, hit.prim, Bool{true}, Bool{false}, Bool{true},
                                        std::max(light_meta.triangle_area_pdf, 0.0f));
                  };

                  Bool has_bsdf = false;
                  Bool has_bssrdf = false;
                  Bool is_pure_rough = false;
                  gdpt_pool_classify_surface(pool, tau_r, has_bsdf, has_bssrdf, is_pure_rough);

                  const Bool do_rc = (rc_state == 0u) & (depth >= 1u) & prev_is_rough &
                                     is_pure_rough & !is_curve & (hit.t >= d_min) &
                                     (abs(dot(dg.ng, wi)) > kGdptCosMin);

                  $if(do_rc) {
                    auto rc = rc_recs.read(b);
                    rc.rc_depth = depth;
                    rc.x_k_inst = hit.inst;
                    rc.x_k_prim = hit.prim;
                    rc.x_k_p = hit_p;
                    rc.x_k_ng = dg.ng;
                    rc.x_k_bary = hit.bary;
                    rc.x_prev_p = ws.prev_p;
                    rc.prev_bsdf_pdf = ws.prev_bsdf_pdf;
                    rc.flags &= ~(kGdptRcHasBsdfCont | kGdptRcNeeIsDelta);

                    $if((depth < max_d) & (light_meta.light_dist_count > 0u)) {
                      const Float u_l = gdpt_rand_nee_light(ws.path_seed, depth);
                      const Float2 u_2d = gdpt_rand_nee_2d(ws.path_seed, depth);
                      const auto li = bidir_light_sample_li(scene, light_meta, hit_p, u_l, u_2d);
                      $if(li.valid & (li.pdf_solid > 0.0f)) {
                        const auto ev_r = gdpt_bsdf_eval_partition(
                            surf_ctx, sd, pool, li.wi, Bool{true}, tau_r);
                        $if(!is_black(ev_r.f_cos)) {
                          const Float mis_w = select(
                              li.pdf_solid / max(li.pdf_solid + ev_r.pdf_w, 1.0e-12f),
                              1.0f, li.is_delta);
                          const Float3 Le_over_pdf = sanitize_radiance(li.Le / li.pdf_solid);
                          const Float3 contrib_p = sanitize_radiance(beta * ev_r.f_cos * Le_over_pdf * mis_w);
                          $if(!is_black(contrib_p)) {
                            rc.rc_nee_wi = li.wi;
                            rc.rc_nee_Le_over_pdf = Le_over_pdf;
                            rc.rc_nee_pdf_solid = li.pdf_solid;
                            rc.rc_nee_base_C = contrib_p;
                            rc.flags |= select(0u, kGdptRcNeeIsDelta, li.is_delta);

                            const Float3 o = offset_ray_origin_dir(hit_p, dg.ng, li.wi);
                            const Float tmax = select(max(li.dist - 2.0f * kRayEps, 0.0f), kInfDist, li.is_infinite);
                            const UInt prim1 = select(li.light_prim, UInt{kInvalidId}, (li.light_prim & kAnalyticLightTag) != 0u);
                            const UInt slot = counters.atomic(2u).fetch_add(1u);
                            $if(slot < shadow_cap) {
                              Var<GdptBaseShadowItemGpu> si{};
                              si.origin = o;
                              si.t_max = tmax;
                              si.dir = li.wi;
                              si.skip_inst0 = hit.inst;
                              si.skip_prim0 = hit.prim;
                              si.skip_inst1 = kInvalidId;
                              si.skip_prim1 = prim1;
                              si.contrib_primal = contrib_p;
                              si.contrib_sub = make_float3(0.0f);
                              si.base_lane = b;
                              si.depth = depth;
                              si.pixel_idx = ws.pixel_idx;
                              si.target_mode = 1u;
                              shadow_items.write(slot, si);
                            };
                          };
                        };
                      };
                    };

                    $if(depth < max_d) {
                      const Float3 u3 = gdpt_rand_bsdf(ws.path_seed, depth);
                      const auto bs = gdpt_bsdf_sample(surf_ctx, sd, pool, u3, tau_r);
                      $if(bs.valid & (bs.pdf_w > 0.0f)) {
                        const Float3 cb = beta * bs.weight;
                        $if(is_finite3(cb) & !is_black(cb)) {
                          rc.x_k_wo = bs.wo;
                          rc.x_k_bsdf_pdf = bs.pdf_w;
                          rc.flags |= kGdptRcHasBsdfCont;
                          next_d = bs.wo;
                          next_o = offset_ray_origin_dir(hit_p, dg.ng, next_d);
                          next_beta = cb;
                          next_beta_sub = make_float3(1.0f);
                          next_pdf = bs.pdf_w;
                          next_prev_flags = select(0u, kGdptPrevDelta, bs.is_delta) |
                                            select(0u, kGdptPrevRough, bs.is_rough);
                          next_rc_state = 2u;
                          keep_going = true;
                        };
                      };
                    };
                    rc_recs.write(b, rc);
                  }
                  $elif((depth < max_d) & (has_bsdf | has_bssrdf)) {
                    if (light_meta.light_dist_count > 0u) {
                      $if(has_bsdf) {
                        const Float u_l = gdpt_rand_nee_light(ws.path_seed, depth);
                        const Float2 u_2d = gdpt_rand_nee_2d(ws.path_seed, depth);
                        const auto li = bidir_light_sample_li(scene, light_meta, hit_p, u_l, u_2d);
                        $if(li.valid & (li.pdf_solid > 0.0f)) {
                          const auto ev = gdpt_bsdf_eval_both(surf_ctx, sd, pool, li.wi, tau_r);
                          const Float mis_r = select(
                              li.pdf_solid / max(li.pdf_solid + ev.pdf_rough, 1.0e-12f),
                              1.0f, li.is_delta);
                          const Float mis_s = select(
                              li.pdf_solid / max(li.pdf_solid + ev.pdf_smooth, 1.0e-12f),
                              1.0f, li.is_delta);
                          const Float3 unit_nee = sanitize_radiance(
                              (ev.f_rough * mis_r + ev.f_smooth * mis_s) * (li.Le / li.pdf_solid));
                          const Float3 contrib_p = sanitize_radiance(beta * unit_nee);
                          $if(!is_black(contrib_p)) {
                            const Float3 o = offset_ray_origin_dir(hit_p, dg.ng, li.wi);
                            const Float tmax = select(max(li.dist - 2.0f * kRayEps, 0.0f), kInfDist, li.is_infinite);
                            const UInt prim1 = select(li.light_prim, UInt{kInvalidId}, (li.light_prim & kAnalyticLightTag) != 0u);
                            const UInt slot = counters.atomic(2u).fetch_add(1u);
                            $if(slot < shadow_cap) {
                              Var<GdptBaseShadowItemGpu> si{};
                              si.origin = o;
                              si.t_max = tmax;
                              si.dir = li.wi;
                              si.skip_inst0 = hit.inst;
                              si.skip_prim0 = hit.prim;
                              si.skip_inst1 = kInvalidId;
                              si.skip_prim1 = prim1;
                              si.contrib_primal = contrib_p;
                              si.contrib_sub = select(make_float3(0.0f), sanitize_radiance(beta_sub * unit_nee), rc_state >= 2u);
                              si.base_lane = b;
                              si.depth = depth;
                              si.pixel_idx = ws.pixel_idx;
                              si.target_mode = select(UInt{2u}, UInt{0u}, rc_state == 0u);
                              shadow_items.write(slot, si);
                            };
                          };
                        };
                      };
                    }

                    const Float3 u3 = gdpt_rand_bsdf(ws.path_seed, depth);
                    const auto bs = gdpt_bsdf_sample(surf_ctx, sd, pool, u3, tau_r);
                    $if(bs.valid) {
                      if (has_sss) {
                        $if(bs.is_bssrdf) {
                          const Float3 cb = beta * bs.weight;
                          $if(is_finite3(cb) & !is_black(cb)) {
                            $if(rc_state == 0u) {
                              auto rec = recs.read(rec_idx);
                              rec.flags |= kGdptBounceIsBssrdf;
                              recs.write(rec_idx, rec);
                            };
                            const UInt slot = counters.atomic(3u).fetch_add(1u);
                            $if(slot < sss_cap) {
                              sss_items.write(slot, gdpt_make_sss_item(
                                  hit_p, hit.inst, dg.ng, hit.prim, wi, bs,
                                  cb, select(beta_sub, beta_sub * bs.weight, rc_state >= 2u),
                                  b, b, ws.pixel_idx, depth, ws.path_seed, rc_state, 0u, 0u));
                            };
                          };
                        }
                        $elif(bs.pdf_w > 0.0f) {
                          const Float3 cb = beta * bs.weight;
                          $if(is_finite3(cb) & !is_black(cb)) {
                            next_d = bs.wo;
                            next_o = offset_ray_origin_dir(hit_p, dg.ng, next_d);
                            next_beta = cb;
                            next_beta_sub = select(beta_sub, beta_sub * bs.weight, rc_state >= 2u);
                            next_pdf = bs.pdf_w;
                            next_prev_flags = select(0u, kGdptPrevDelta, bs.is_delta) |
                                              select(0u, kGdptPrevRough, bs.is_rough);
                            next_rc_state = select(rc_state, UInt{3u}, rc_state == 2u);
                            keep_going = true;
                          };
                        };
                      } else {
                        $if(!bs.is_bssrdf & (bs.pdf_w > 0.0f)) {
                          const Float3 cb = beta * bs.weight;
                          $if(is_finite3(cb) & !is_black(cb)) {
                            next_d = bs.wo;
                            next_o = offset_ray_origin_dir(hit_p, dg.ng, next_d);
                            next_beta = cb;
                            next_beta_sub = select(beta_sub, beta_sub * bs.weight, rc_state >= 2u);
                            next_pdf = bs.pdf_w;
                            next_prev_flags = select(0u, kGdptPrevDelta, bs.is_delta) |
                                              select(0u, kGdptPrevRough, bs.is_rough);
                            next_rc_state = select(rc_state, UInt{3u}, rc_state == 2u);
                            keep_going = true;
                          };
                        };
                      }
                    };
                  };
                });

            $if(keep_going) {
              ws.ray_o = next_o;
              ws.ray_d = next_d;
              ws.beta = next_beta;
              ws.beta_sub = next_beta_sub;
              ws.prev_bsdf_pdf = next_pdf;
              ws.prev_p = hit_p;
              ws.skip_inst = hit.inst;
              ws.skip_prim = hit.prim;
              ws.rc_state = next_rc_state;
              ws.prev_flags = next_prev_flags;
              walks.write(b, ws);

              const UInt slot = counters.atomic(out_cnt_off).fetch_add(1u);
              active_out.write(slot, b);
              Var<WfTraceRayGpu> tr{};
              tr.origin = next_o;
              tr.dir = next_d;
              tr.t_max = kInfDist;
              tr.skip_inst = hit.inst;
              tr.skip_prim = hit.prim;
              out_rays.write(slot, tr);
            };
          };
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
                       UInt s_d) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt n = min(counters.read(count_off), max_cap);
        $if(tid < n) {
          const auto it = items.read(tid);
          const auto ray = make_ray(it.origin, it.dir, 0.0f, it.t_max);
          const Bool missed = gdpt_traverse_any_missed(
              scene, ray, it.skip_inst0, it.skip_prim0, it.skip_inst1, it.skip_prim1);
          $if(missed) {
            gdpt_atomic_add_signed_rgb3(accum_primal, it.pixel_idx, it.contrib_primal);
            $if(it.target_mode == 0u) {
              gdpt_write_rgb3(base_nee_replay_rgb, it.base_lane * s_d + it.depth, it.contrib_primal);
            }
            $elif(it.target_mode == 1u) {
              base_rc_nee_vis.write(it.base_lane, 1u);
            }
            $elif(it.target_mode == 3u) {
              gdpt_write_rgb3(base_sss_nee_rgb, it.base_lane * s_d + it.depth, it.contrib_primal);
            }
            $else {
              gdpt_atomic_add_signed_rgb3(rc_L_deeper, it.base_lane, it.contrib_sub);
              gdpt_atomic_add_signed_rgb3(rc_base_C_deeper, it.base_lane, it.contrib_primal);
            };
          };
        };
      };
      k.function()->set_name("gdpt_base_shadow");
      _base_shadow_k = _scene->device.compile(k, opt);
    }

    // 3b. Base BSSRDF random-walk kernel (RT-only, no SVM)
    if (has_sss) {
      _base_sss_k = gdpt_compile_base_sss_kernel(scene, proj, light_meta, block_sz, opt);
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
          const UInt b = s_lane / kGdptNeighborCount;
          const UInt n = s_lane % kGdptNeighborCount;
          $if(b < num_base) {
            const UInt pix = p_off + (b % p_cnt);
            const UInt sample_id = sample_first + (b / p_cnt);
            const Int px = cast<int>(pix % cam.window_w);
            const Int py = cast<int>(pix / cam.window_w);
            const Int W = cast<int>(cam.window_w);
            const Int H = cast<int>(cam.window_h);

            Int qx = px;
            Int qy = py;
            UInt grad_idx = 0u;
            UInt axis_and_sign = 0u;
            Bool valid = false;
            $if(n == 0u) {
              qx = px + 1;
              valid = qx < W;
              grad_idx = cast<luisa::uint>(py * W + px);
              axis_and_sign = 0u; // Gx, +1
            }
            $elif(n == 1u) {
              qx = px - 1;
              valid = qx >= 0;
              grad_idx = cast<luisa::uint>(py * W + max(qx, 0));
              axis_and_sign = 2u; // Gx, -1
            }
            $elif(n == 2u) {
              qy = py + 1;
              valid = qy < H;
              grad_idx = cast<luisa::uint>(py * W + px);
              axis_and_sign = 1u; // Gy, +1
            }
            $else {
              qy = py - 1;
              valid = qy >= 0;
              grad_idx = cast<luisa::uint>(max(qy, 0) * W + px);
              axis_and_sign = 3u; // Gy, -1
            };

            $if(valid) {
              const UInt seed = gdpt_path_seed(params.seed, pix, sample_id);
              const Float2 sub_u = gdpt_rand_subpixel(seed);
              const auto cr = bidir_camera_generate_ray(
                  cam, cast<luisa::uint>(qx), cast<luisa::uint>(qy), sub_u);
              $if(cr.valid) {
                Var<GdptShiftWalkGpu> sw{};
                sw.ray_o = cr.origin;
                sw.ray_d = cr.dir;
                sw.beta = make_float3(1.0f);
                sw.prev_bsdf_pdf = 0.0f;
                sw.prev_p = cr.origin;
                sw.skip_inst = kInvalidId;
                sw.skip_prim = kInvalidId;
                sw.base_lane = b;
                sw.grad_idx = grad_idx;
                sw.grad_axis_and_sign = axis_and_sign;
                sw.prev_flags = kGdptPrevDelta;
                sw.path_seed = seed;
                walks.write(s_lane, sw);

                const UInt slot = counters.atomic(0u).fetch_add(1u);
                active_out.write(slot, s_lane);
                Var<WfTraceRayGpu> tr{};
                tr.origin = cr.origin;
                tr.dir = cr.dir;
                tr.t_max = kInfDist;
                tr.skip_inst = kInvalidId;
                tr.skip_prim = kInvalidId;
                trace_rays.write(slot, tr);
              };
            };
          };
        };
      };
      k.function()->set_name("gdpt_shift_init");
      _shift_init_k = _scene->device.compile(k, opt);
    }

    // 5. Shift bounce kernel (1 SVM eval)
    {
      Kernel1D k = [scene, proj, light_meta, block_sz, has_sss](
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
          const UInt b = sw.base_lane;
          const UInt rbase = b * s_d;
          const auto rc_meta = rc_recs.read(b);
          const UInt base_max_d = rc_meta.base_max_d;
          const Bool prev_is_delta_y = (sw.prev_flags & kGdptPrevDelta) != 0u;
          const Bool prev_is_rough_y = (sw.prev_flags & kGdptPrevRough) != 0u;

          auto flush_failed_from = [&](UInt start_d, Bool inc_em_replay_start,
                                       Bool inc_nee_replay_start,
                                       Bool inc_sss_nee_start,
                                       Bool inc_em_rc_start_p1,
                                       UInt min_rc_d) noexcept {
            gdpt_flush_failed_from(
                base_recs, base_nee_replay_rgb, base_sss_nee_rgb,
                rc_meta, base_rc_nee_vis, rc_base_C_deeper,
                accum_gx, accum_gy, b, rbase, base_max_d,
                sw.grad_idx, sw.grad_axis_and_sign,
                start_d, inc_em_replay_start, inc_nee_replay_start,
                inc_sss_nee_start, inc_em_rc_start_p1, min_rc_d, has_sss);
          };

          const Float tri_t = select(kInfDist, hit.t, hit.hit != 0u);
          const auto al_hit = bidir_intersect_analytic_area_light(
              scene, light_meta, sw.ray_o, sw.ray_d, tri_t);
          const auto rec_d = base_recs.read(rbase + depth);
          const Bool has_em_replay = (rec_d.flags & kGdptBounceEmReplayValid) != 0u;

          auto emit_em_replay_delta = [&](Bool has_y_em, Float3 Le_y, Float l_pdf_w_y,
                                          Bool is_finite_y, Float hit_t_y, Float3 ng_y) noexcept {
            $if(has_em_replay) {
              const Bool blocked_by_rc = is_finite_y & (depth >= 1u) & prev_is_rough_y &
                                         (hit_t_y >= d_min) &
                                         (abs(dot(ng_y, -sw.ray_d)) > kGdptCosMin);
              Float3 C_em_y = make_float3(0.0f);
              $if(has_y_em & !blocked_by_rc) {
                Float mis_y = 1.0f;
                $if(!prev_is_delta_y & (l_pdf_w_y > 0.0f)) {
                  mis_y = sw.prev_bsdf_pdf / max(sw.prev_bsdf_pdf + l_pdf_w_y, 1.0e-12f);
                };
                C_em_y = sanitize_radiance(sw.beta * Le_y * mis_y);
              };
              $if(!is_black(C_em_y)) {
                gdpt_accum_grad(accum_gx, accum_gy, sw.grad_idx, sw.grad_axis_and_sign,
                                0.5f * (C_em_y - rec_d.C_em_replay));
              }
              $else {
                gdpt_accum_grad(accum_gx, accum_gy, sw.grad_idx, sw.grad_axis_and_sign,
                                -rec_d.C_em_replay);
              };
            };
          };

          $if(al_hit.valid) {
            const Float cos_l = max(abs(dot(al_hit.ng, -sw.ray_d)), 1.0e-6f);
            const Float l_pdf_w = al_hit.pdf_pos * (al_hit.t * al_hit.t) / cos_l;
            emit_em_replay_delta(Bool{true}, al_hit.Le, l_pdf_w, Bool{true}, al_hit.t, al_hit.ng);
            flush_failed_from(depth, Bool{false}, Bool{true}, Bool{true}, Bool{true}, depth + 1u);
          }
          $elif(hit.hit == 0u) {
            Float3 env_L = make_float3(0.0f);
            Float l_pdf_w = 0.0f;
            if (light_meta.has_background) {
              env_L = bidir_eval_env_radiance(scene, light_meta, sw.ray_d);
              l_pdf_w = (light_meta.has_env_in_dist != 0u)
                            ? (std::max(light_meta.light_selection_pdf, 0.0f) * kInv4Pi)
                            : 0.0f;
            }
            emit_em_replay_delta(Bool{light_meta.has_background}, env_L, l_pdf_w,
                                 Bool{false}, kInfDist, -sw.ray_d);
            flush_failed_from(depth, Bool{false}, Bool{true}, Bool{true}, Bool{true}, depth + 1u);
          }
          $else {
            const auto ray = make_ray(sw.ray_o, sw.ray_d, 0.0f, kInfDist);
            Float3 y_p = sw.ray_o + sw.ray_d * hit.t;
            const Float3 wi = -sw.ray_d;
            Bool advance = false;
            Var<GdptShiftWalkGpu> next_sw = sw;

            BidirSurfaceContext surf_ctx{scene, params, proj};
            bidir_with_ray_hit_svm(
                scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary, hit.t,
                [&](cycles_svm::ShaderData &sd,
                    const cycles_svm::ClosurePool &pool,
                    const cycles_svm::TransformState &transforms,
                    const cycles_svm::TriangleVertices &verts,
                    const cycles_svm::TriangleNormals &norms,
                    Bool backfacing) noexcept {
                  const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                  y_p = dg.p;
                  const Bool y_is_curve =
                      (sd.type & static_cast<unsigned>(compiler::cycles_svm::PRIMITIVE_CURVE)) != 0u;
                  const Float3 em = bidir_shader_emission_radiance(sd);
                  const Bool has_em = !is_black(em);
                  const Float cos_em = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                  const Float em_l_pdf_w =
                      (light_meta.triangle_area_pdf > 0.0f)
                          ? (light_meta.triangle_area_pdf * (hit.t * hit.t) / cos_em)
                          : 0.0f;
                  emit_em_replay_delta(has_em, em, em_l_pdf_w, has_em, hit.t, dg.ng);

                  Bool y_has_bsdf = false;
                  Bool y_has_bssrdf = false;
                  Bool y_is_pure_rough = false;
                  gdpt_pool_classify_surface(pool, tau_r, y_has_bsdf, y_has_bssrdf, y_is_pure_rough);

                  const Bool prefix_triggered_rc =
                      (depth >= 1u) & prev_is_rough_y & y_is_pure_rough & !y_is_curve &
                      (hit.t >= d_min) & (abs(dot(dg.ng, wi)) > kGdptCosMin);

                  $if(prefix_triggered_rc) {
                    flush_failed_from(depth, Bool{false}, Bool{true}, Bool{true}, Bool{true}, depth + 1u);
                  }
                  $else {
                    // 1. NEE Replay at depth d
                    const Float3 C_nee_x = gdpt_read_rgb3(base_nee_replay_rgb, rbase + depth);
                    $if(!is_black(C_nee_x)) {
                      Bool enqueued = false;
                      if (light_meta.light_dist_count > 0u) {
                        $if(y_has_bsdf) {
                          const Float u_l = gdpt_rand_nee_light(sw.path_seed, depth);
                          const Float2 u_2d = gdpt_rand_nee_2d(sw.path_seed, depth);
                          const auto li = bidir_light_sample_li(scene, light_meta, y_p, u_l, u_2d);
                          $if(li.valid & (li.pdf_solid > 0.0f)) {
                            const auto ev = gdpt_bsdf_eval_both(surf_ctx, sd, pool, li.wi, tau_r);
                            const Float mis_r = select(
                                li.pdf_solid / max(li.pdf_solid + ev.pdf_rough, 1.0e-12f),
                                1.0f, li.is_delta);
                            const Float mis_s = select(
                                li.pdf_solid / max(li.pdf_solid + ev.pdf_smooth, 1.0e-12f),
                                1.0f, li.is_delta);
                            const Float3 C_nee_y = sanitize_radiance(
                                sw.beta * (ev.f_rough * mis_r + ev.f_smooth * mis_s) *
                                (li.Le / li.pdf_solid));
                            $if(!is_black(C_nee_y)) {
                              const Float3 o = offset_ray_origin_dir(y_p, dg.ng, li.wi);
                              const Float tmax = select(max(li.dist - 2.0f * kRayEps, 0.0f), kInfDist, li.is_infinite);
                              const UInt prim1 = select(li.light_prim, UInt{kInvalidId}, (li.light_prim & kAnalyticLightTag) != 0u);
                              const UInt slot = counters.atomic(2u).fetch_add(1u);
                              $if(slot < grad_shadow_cap) {
                                Var<GdptGradShadowItemGpu> gi{};
                                gi.origin = o;
                                gi.t_max = tmax;
                                gi.dir = li.wi;
                                gi.skip_inst0 = hit.inst;
                                gi.skip_prim0 = hit.prim;
                                gi.skip_inst1 = kInvalidId;
                                gi.skip_prim1 = prim1;
                                gi.C_base = C_nee_x;
                                gi.C_off = C_nee_y;
                                gi.grad_idx = sw.grad_idx;
                                gi.grad_axis_and_sign = sw.grad_axis_and_sign;
                                gi.shift_w = 0.5f;
                                grad_shadows.write(slot, gi);
                              };
                              enqueued = true;
                            };
                          };
                        };
                      }
                      $if(!enqueued) {
                        gdpt_accum_grad(accum_gx, accum_gy, sw.grad_idx, sw.grad_axis_and_sign, -C_nee_x);
                      };
                    };

                    // 2. Finite-emitter reconnection em_rc at depth d + 1
                    $if(depth + 1u <= max_d) {
                      const auto rec_p1 = base_recs.read(rbase + depth + 1u);
                      $if((rec_p1.flags & kGdptBounceEmRcValid) != 0u) {
                        const Float3 d_vec = rec_p1.em_rc_p - y_p;
                        const Float dist_y2 = dot(d_vec, d_vec);
                        const Float inv_dist_y = rsqrt(max(dist_y2, 1.0e-20f));
                        const Float dist_y = dist_y2 * inv_dist_y;
                        const Float3 dir_y = d_vec * inv_dist_y;
                        const Float raw_cos = dot(rec_p1.em_rc_ng, -dir_y);
                        const Bool two_sided = (rec_p1.flags & kGdptBounceEmRcTwoSided) != 0u;
                        const Bool side_ok = two_sided | (raw_cos > kGdptCosMin);
                        const Float cos_ly = abs(raw_cos);
                        Bool enqueued = false;
                        $if((dist_y >= d_min) & side_ok & (cos_ly > kGdptCosMin) & (rec_p1.em_rc_prev_pdf > 0.0f)) {
                          const auto ev_r = gdpt_bsdf_eval_partition(
                              surf_ctx, sd, pool, dir_y, Bool{true}, tau_r);
                          $if((ev_r.pdf_w > 0.0f) & !is_black(ev_r.f_cos)) {
                            const Float J = gdpt_rc_geom_jacobian(
                                rec_p1.em_rc_prev_p, rec_p1.em_rc_p, rec_p1.em_rc_ng,
                                y_p, dir_y, dist_y2);
                            const Float l_pdf_w_y = select(
                                0.0f, rec_p1.em_rc_pdf_pos * dist_y2 / cos_ly,
                                rec_p1.em_rc_pdf_pos > 0.0f);
                            const Float mis_y = select(
                                ev_r.pdf_w / max(ev_r.pdf_w + l_pdf_w_y, 1.0e-12f),
                                1.0f, rec_p1.em_rc_pdf_pos <= 0.0f);
                            const Float inv_px = 1.0f / rec_p1.em_rc_prev_pdf;
                            const Float3 C_off = sanitize_radiance(
                                sw.beta * (ev_r.f_cos * (J * inv_px)) * rec_p1.em_rc_Le * mis_y);
                            const Float r = (ev_r.pdf_w * inv_px) * J;
                            $if(is_finite3(C_off) & !is_black(C_off) & !isnan(r) & !isinf(r) & (r >= 0.0f)) {
                              const Float w = 1.0f / (1.0f + r);
                              const Float3 o = offset_ray_origin_dir(y_p, dg.ng, dir_y);
                              const Float tmax = max(dist_y - 2.0f * kRayEps, 0.0f);
                              const UInt slot = counters.atomic(2u).fetch_add(1u);
                              $if(slot < grad_shadow_cap) {
                                Var<GdptGradShadowItemGpu> gi{};
                                gi.origin = o;
                                gi.t_max = tmax;
                                gi.dir = dir_y;
                                gi.skip_inst0 = hit.inst;
                                gi.skip_prim0 = hit.prim;
                                gi.skip_inst1 = rec_p1.em_rc_inst;
                                gi.skip_prim1 = rec_p1.em_rc_prim;
                                gi.C_base = rec_p1.em_rc_base_C;
                                gi.C_off = C_off;
                                gi.grad_idx = sw.grad_idx;
                                gi.grad_axis_and_sign = sw.grad_axis_and_sign;
                                gi.shift_w = w;
                                grad_shadows.write(slot, gi);
                              };
                              enqueued = true;
                            };
                          };
                        };
                        $if(!enqueued) {
                          gdpt_accum_grad(accum_gx, accum_gy, sw.grad_idx, sw.grad_axis_and_sign,
                                          -rec_p1.em_rc_base_C);
                        };
                      };
                    };

                    // 3. Scattering reconnection at rc_depth == depth + 1, OR continue replay
                    $if(rc_meta.rc_depth == depth + 1u) {
                      const Float3 d_vec = rc_meta.x_k_p - y_p;
                      const Float dist_y2 = dot(d_vec, d_vec);
                      const Float inv_dist_y = rsqrt(max(dist_y2, 1.0e-20f));
                      const Float dist_y = dist_y2 * inv_dist_y;
                      const Float3 dir_y = d_vec * inv_dist_y;
                      const Float cos_ky = abs(dot(rc_meta.x_k_ng, -dir_y));
                      Bool enqueued = false;
                      $if((dist_y >= d_min) & (cos_ky > kGdptCosMin) & (rc_meta.prev_bsdf_pdf > 0.0f)) {
                        const auto ev_r = gdpt_bsdf_eval_partition(
                            surf_ctx, sd, pool, dir_y, Bool{true}, tau_r);
                        $if((ev_r.pdf_w > 0.0f) & !is_black(ev_r.f_cos)) {
                          const Float J = gdpt_rc_geom_jacobian(
                              rc_meta.x_prev_p, rc_meta.x_k_p, rc_meta.x_k_ng,
                              y_p, dir_y, dist_y2);
                          const Float inv_px = 1.0f / rc_meta.prev_bsdf_pdf;
                          const Float3 pref = sanitize_radiance(sw.beta * (ev_r.f_cos * (J * inv_px)));
                          const Float r_prev = (ev_r.pdf_w * inv_px) * J;
                          $if(is_finite3(pref) & !is_black(pref) & !isnan(r_prev) & !isinf(r_prev) & (r_prev >= 0.0f)) {
                            const Float3 o = offset_ray_origin_dir(y_p, dg.ng, dir_y);
                            const Float tmax = max(dist_y - 2.0f * kRayEps, 0.0f);
                            const UInt slot = counters.atomic(3u).fetch_add(1u);
                            $if(slot < rc_vis_cap) {
                              Var<GdptRcVisItemGpu> vi{};
                              vi.origin = o;
                              vi.t_max = tmax;
                              vi.dir = dir_y;
                              vi.skip_inst0 = hit.inst;
                              vi.skip_prim0 = hit.prim;
                              vi.skip_inst1 = rc_meta.x_k_inst;
                              vi.skip_prim1 = rc_meta.x_k_prim;
                              vi.y_prev_p = y_p;
                              vi.y_prev_beta_f_over_pdf = pref;
                              vi.base_lane = b;
                              vi.grad_idx = sw.grad_idx;
                              vi.grad_axis_and_sign = sw.grad_axis_and_sign;
                              vi.r_prev = r_prev;
                              vi.J_geom = J;
                              rc_vis_items.write(slot, vi);
                            };
                            enqueued = true;
                          };
                        };
                      };
                      $if(!enqueued) {
                        gdpt_flush_rc_rec(rc_recs, base_rc_nee_vis, rc_base_C_deeper,
                                          accum_gx, accum_gy, b, sw.grad_idx, sw.grad_axis_and_sign);
                      };
                    }
                    $elif((depth + 1u <= base_max_d) | ((rec_d.flags & kGdptBounceIsBssrdf) != 0u)) {
                      const Bool base_was_bssrdf = (rec_d.flags & kGdptBounceIsBssrdf) != 0u;
                      Bool replayed = false;
                      $if((depth < max_d) & (y_has_bsdf | y_has_bssrdf)) {
                        const Float3 u3 = gdpt_rand_bsdf(sw.path_seed, depth);
                        const auto bs = gdpt_bsdf_sample(surf_ctx, sd, pool, u3, tau_r);
                        $if(bs.valid) {
                          if (has_sss) {
                            $if(base_was_bssrdf) {
                              $if(bs.is_bssrdf) {
                                const Float3 cb = sw.beta * bs.weight;
                                $if(is_finite3(cb) & !is_black(cb)) {
                                  const UInt slot = counters.atomic(4u).fetch_add(1u);
                                  $if(slot < shift_sss_cap) {
                                    shift_sss_items.write(slot, gdpt_make_sss_item(
                                        y_p, hit.inst, dg.ng, hit.prim, wi, bs,
                                        cb, make_float3(0.0f),
                                        s_lane, b, 0u, depth, sw.path_seed, 0u,
                                        sw.grad_idx, sw.grad_axis_and_sign));
                                  };
                                  replayed = true;
                                };
                              };
                            }
                            $elif(!bs.is_bssrdf & (bs.pdf_w > 0.0f)) {
                              const Float3 cb = sw.beta * bs.weight;
                              $if(is_finite3(cb) & !is_black(cb)) {
                                next_sw.ray_o = offset_ray_origin_dir(y_p, dg.ng, bs.wo);
                                next_sw.ray_d = bs.wo;
                                next_sw.beta = cb;
                                next_sw.prev_bsdf_pdf = bs.pdf_w;
                                next_sw.prev_p = y_p;
                                next_sw.skip_inst = hit.inst;
                                next_sw.skip_prim = hit.prim;
                                next_sw.prev_flags = select(0u, kGdptPrevDelta, bs.is_delta) |
                                                     select(0u, kGdptPrevRough, bs.is_rough);
                                advance = true;
                                replayed = true;
                              };
                            };
                          } else {
                            $if(!base_was_bssrdf & !bs.is_bssrdf & (bs.pdf_w > 0.0f)) {
                              const Float3 cb = sw.beta * bs.weight;
                              $if(is_finite3(cb) & !is_black(cb)) {
                                next_sw.ray_o = offset_ray_origin_dir(y_p, dg.ng, bs.wo);
                                next_sw.ray_d = bs.wo;
                                next_sw.beta = cb;
                                next_sw.prev_bsdf_pdf = bs.pdf_w;
                                next_sw.prev_p = y_p;
                                next_sw.skip_inst = hit.inst;
                                next_sw.skip_prim = hit.prim;
                                next_sw.prev_flags = select(0u, kGdptPrevDelta, bs.is_delta) |
                                                     select(0u, kGdptPrevRough, bs.is_rough);
                                advance = true;
                                replayed = true;
                              };
                            };
                          }
                        };
                      };
                      $if(!replayed) {
                        if (has_sss) {
                          $if(base_was_bssrdf) {
                            const Float3 C_sss_x = gdpt_read_rgb3(base_sss_nee_rgb, rbase + depth);
                            $if(!is_black(C_sss_x)) {
                              gdpt_accum_grad(accum_gx, accum_gy, sw.grad_idx, sw.grad_axis_and_sign, -C_sss_x);
                            };
                          };
                        }
                        flush_failed_from(depth + 1u, Bool{true}, Bool{true}, Bool{true}, Bool{true}, depth + 2u);
                      };
                    };
                  };
                });

            $if(advance) {
              walks.write(s_lane, next_sw);
              const UInt slot = counters.atomic(out_cnt_off).fetch_add(1u);
              active_out.write(slot, s_lane);
              Var<WfTraceRayGpu> tr{};
              tr.origin = next_sw.ray_o;
              tr.dir = next_sw.ray_d;
              tr.t_max = kInfDist;
              tr.skip_inst = next_sw.skip_inst;
              tr.skip_prim = next_sw.skip_prim;
              out_rays.write(slot, tr);
            };
          };
        };
      };
      k.function()->set_name("gdpt_shift_bounce");
      _shift_bounce_k = _scene->device.compile(k, opt);
    }

    // 5b. Shift BSSRDF random-walk kernel (RT-only, no SVM)
    if (has_sss) {
      _shift_sss_k = gdpt_compile_shift_sss_kernel(scene, proj, light_meta, block_sz, opt);
    }

    // 6. Gradient shadow kernel (RT-only)
    {
      Kernel1D k = [scene, block_sz](
                       BufferVar<GdptGradShadowItemGpu> items,
                       BufferUInt counters,
                       UInt count_off,
                       UInt max_cap,
                       BufferFloat accum_gx,
                       BufferFloat accum_gy) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt n = min(counters.read(count_off), max_cap);
        $if(tid < n) {
          const auto it = items.read(tid);
          const auto ray = make_ray(it.origin, it.dir, 0.0f, it.t_max);
          const Bool missed = gdpt_traverse_any_missed(
              scene, ray, it.skip_inst0, it.skip_prim0, it.skip_inst1, it.skip_prim1);
          const Float3 delta = select(
              -it.C_base,
              it.shift_w * (it.C_off - it.C_base),
              missed);
          gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign, delta);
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
          const auto ray = make_ray(it.origin, it.dir, 0.0f, it.t_max);
          const Bool missed = gdpt_traverse_any_missed(
              scene, ray, it.skip_inst0, it.skip_prim0, it.skip_inst1, it.skip_prim1);
          $if(missed) {
            const UInt slot = counters.atomic(out_count_off).fetch_add(1u);
            $if(slot < max_cap) {
              passed_out.write(slot, tid);
            };
          }
          $else {
            gdpt_flush_rc_rec(rc_recs, base_rc_nee_vis, rc_base_C_deeper,
                              accum_gx, accum_gy, it.base_lane,
                              it.grad_idx, it.grad_axis_and_sign);
          };
        };
      };
      k.function()->set_name("gdpt_rc_vis");
      _rc_vis_k = _scene->device.compile(k, opt);
    }

    // 8. Reconnection x_k evaluation kernel (1 SVM eval)
    {
      Kernel1D k = [scene, proj, block_sz](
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
          const UInt b = it.base_lane;
          const auto rc = rc_recs.read(b);
          const Float3 wi_world = safe_normalize(it.y_prev_p - rc.x_k_p);

          BidirSurfaceContext surf_ctx{scene, params, proj};
          bidir_with_surface_svm(
              scene, surf_ctx, params, rc.x_k_inst, rc.x_k_prim, rc.x_k_bary, wi_world,
              [&](cycles_svm::ShaderData &sd,
                  const cycles_svm::ClosurePool &pool,
                  const cycles_svm::TransformState &,
                  const cycles_svm::TriangleVertices &,
                  const cycles_svm::TriangleNormals &,
                  Bool) noexcept {
                // 1. rc_nee at x_k
                $if(base_rc_nee_vis.read(b) != 0u) {
                  const auto ev_nee = gdpt_bsdf_eval_partition(
                      surf_ctx, sd, pool, rc.rc_nee_wi, Bool{true}, tau_r);
                  const Bool is_delta_l = (rc.flags & kGdptRcNeeIsDelta) != 0u;
                  const Float mis_nee_y = select(
                      rc.rc_nee_pdf_solid / max(rc.rc_nee_pdf_solid + ev_nee.pdf_w, 1.0e-12f),
                      1.0f, is_delta_l);
                  const Float3 C_off_nee = sanitize_radiance(
                      it.y_prev_beta_f_over_pdf * ev_nee.f_cos * rc.rc_nee_Le_over_pdf * mis_nee_y);
                  $if((ev_nee.pdf_w > 0.0f) & !is_black(ev_nee.f_cos) &
                      is_finite3(C_off_nee) & !is_black(C_off_nee)) {
                    const Float w_nee = 1.0f / (1.0f + it.r_prev);
                    gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign,
                                    w_nee * (C_off_nee - rc.rc_nee_base_C));
                  }
                  $else {
                    gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign,
                                    -rc.rc_nee_base_C);
                  };
                };

                // 2. rc_next_em + L_rc_deeper
                $if((rc.flags & kGdptRcHasBsdfCont) != 0u) {
                  const Bool next_em_valid = (rc.flags & kGdptRcNextEmValid) != 0u;
                  const Float3 C_base_suf =
                      select(make_float3(0.0f), rc.rc_next_em_base_C, next_em_valid) +
                      gdpt_read_rgb3(rc_base_C_deeper, b);
                  $if(!is_black(C_base_suf)) {
                    const auto ev_k = gdpt_bsdf_eval_partition(
                        surf_ctx, sd, pool, rc.x_k_wo, Bool{true}, tau_r);
                    $if((ev_k.pdf_w > 0.0f) & (rc.x_k_bsdf_pdf > 0.0f) & !is_black(ev_k.f_cos)) {
                      const Float mis_next_y = select(
                          ev_k.pdf_w / max(ev_k.pdf_w + rc.rc_next_em_l_pdf_w, 1.0e-12f),
                          1.0f, rc.rc_next_em_l_pdf_w <= 0.0f);
                      const Float3 L_after_k =
                          select(make_float3(0.0f), rc.rc_next_em_Le * mis_next_y, next_em_valid) +
                          gdpt_read_rgb3(rc_L_deeper, b);
                      const Float ratio_k = ev_k.pdf_w / rc.x_k_bsdf_pdf;
                      const Float3 C_off_suf = sanitize_radiance(
                          it.y_prev_beta_f_over_pdf * (ev_k.f_cos / rc.x_k_bsdf_pdf) * L_after_k);
                      const Float r_tot = it.r_prev * ratio_k;
                      $if(is_finite3(C_off_suf) & !is_black(C_off_suf) &
                          !isnan(r_tot) & !isinf(r_tot) & (r_tot >= 0.0f)) {
                        const Float w_suf = 1.0f / (1.0f + r_tot);
                        gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign,
                                        w_suf * (C_off_suf - C_base_suf));
                      }
                      $else {
                        gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign,
                                        -C_base_suf);
                      };
                    }
                    $else {
                      gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign,
                                      -C_base_suf);
                    };
                  };
                };
              });
        };
      };
      k.function()->set_name("gdpt_rc_eval_xk");
      _rc_eval_xk_k = _scene->device.compile(k, opt);
    }
  }

  std::shared_ptr<LuisaSceneData> _scene;
  CameraProjection _camera_projection;
  bool _enable_cache{true};
  contract::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  BidirWavefrontTracer _tracer;
  GdptPoissonSolver _poisson;

  std::uint32_t _accum_samples{0u};
  std::uint32_t _compiled_stride_d{0u};

  Buffer<float> _accum_primal;
  Buffer<float> _accum_gx;
  Buffer<float> _accum_gy;
  Buffer<luisa::uint> _counters;

  Buffer<GdptBaseWalkGpu> _base_walks;
  Buffer<GdptBaseBounceRecGpu> _base_recs;
  Buffer<float> _base_nee_replay_rgb;
  Buffer<float> _base_sss_nee_rgb;
  Buffer<GdptReconnectRecGpu> _rc_recs;
  Buffer<luisa::uint> _base_rc_nee_vis;
  Buffer<float> _rc_L_deeper;
  Buffer<float> _rc_base_C_deeper;

  Buffer<GdptShiftWalkGpu> _shift_walks;
  Buffer<luisa::uint> _active_a;
  Buffer<luisa::uint> _active_b;
  Buffer<WfTraceRayGpu> _trace_rays;
  Buffer<WfTraceHitGpu> _trace_hits;
  Buffer<GdptBaseShadowItemGpu> _base_shadows;
  Buffer<GdptGradShadowItemGpu> _grad_shadows;
  Buffer<GdptRcVisItemGpu> _rc_vis_items;
  Buffer<luisa::uint> _rc_vis_passed;
  Buffer<GdptSssWalkItemGpu> _base_sss_items;
  Buffer<GdptSssWalkItemGpu> _shift_sss_items;

  std::optional<Shader1D<
      Buffer<GdptBaseWalkGpu>, Buffer<GdptBaseBounceRecGpu>, Buffer<GdptReconnectRecGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceRayGpu>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _base_init_k;

  std::optional<Shader1D<
      Buffer<GdptBaseWalkGpu>, Buffer<GdptBaseBounceRecGpu>, Buffer<GdptReconnectRecGpu>,
      Buffer<float>, Buffer<float>, Buffer<float>,
      Buffer<luisa::uint>, Buffer<WfTraceHitGpu>, Buffer<luisa::uint>, Buffer<WfTraceRayGpu>,
      Buffer<GdptBaseShadowItemGpu>, Buffer<GdptSssWalkItemGpu>, Buffer<luisa::uint>,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, float, float>> _base_bounce_k;

  std::optional<Shader1D<
      Buffer<GdptBaseShadowItemGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
      Buffer<float>, Buffer<float>, Buffer<float>, Buffer<luisa::uint>, Buffer<float>, Buffer<float>,
      std::uint32_t>> _base_shadow_k;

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
      Buffer<float>, Buffer<float>>> _grad_shadow_k;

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

class GdptIntegratorInstance final : public IntegratorInstance {
public:
  explicit GdptIntegratorInstance(contract::IntegratorConfig config) noexcept
      : _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override { return "gdpt"; }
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
    return std::make_shared<GdptRunner>(config, executor_config, _config);
  }

private:
  contract::IntegratorConfig _config;
};

class GdptIntegratorPlugin final : public IntegratorPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override { return "gdpt"; }
  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const contract::IntegratorConfig &config) const override {
    return std::make_shared<GdptIntegratorInstance>(config);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_gdpt_integrator_plugin() noexcept {
  return std::make_shared<GdptIntegratorPlugin>();
}

} // namespace psycles::luisa_backend::detail
