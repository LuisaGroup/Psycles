#include "bidir_wavefront.h"
#include "bidir_surface.h"

#include <psycles/platform/device_execution.h>

#include "../world/geometry/curve_ribbon_component.h"

namespace psycles::luisa_backend::detail::bidir {

Var<WfTraceHitGpu> intersect_closest_task(
    const std::shared_ptr<LuisaSceneData> &sc,
    const Var<WfTraceRayGpu> &r) noexcept {
  const auto ray = make_ray(r.origin, r.dir, 0.0f, r.t_max);
  const auto q = bidir_trace_closest(sc, ray, r.skip_inst, r.skip_prim);
  Var<WfTraceHitGpu> out{};
  $if(q->miss()) {
    out.hit = 0u;
    out.t = kInfDist;
    out.inst = kInvalidId;
    out.prim = kInvalidId;
  }
  $else {
    out.hit = 1u;
    out.t = q->committed_ray_t;
    out.bary = q.bary;
    out.inst = q.inst;
    out.prim = q.prim;
  };
  return out;
}

Bool shadow_task_visible(const std::shared_ptr<LuisaSceneData> &sc,
                         const Var<WfShadowItemGpu> &it) noexcept {
  Bool vis = true;
  $if(it.t_max > 0.0f) {
    const auto ray = make_ray(it.origin, it.dir, 0.0f, it.t_max);
    const auto on_surface = [&](auto &candidate) noexcept {
      const auto ch = candidate.hit();
      const Bool s0 = (ch->inst == it.skip_inst0) & (ch->prim == it.skip_prim0);
      const Bool s1 = (it.skip_prim1 != kInvalidId) & (ch->prim == it.skip_prim1) &
                      ((it.skip_inst1 == kInvalidId) | (ch->inst == it.skip_inst1));
      $if(!s0 & !s1) {
        candidate.commit();
      };
    };
    if (!sc->curve_geometries.empty()) {
      const auto ribbon = make_curve_ribbon_component();
      const auto h = sc->accel->traverse_any(ray, {.visibility_mask = 0xffu})
                         .on_surface_candidate(on_surface)
                         .on_procedural_candidate([&](auto &candidate) noexcept {
                           bidir_handle_curve_procedural_candidate(
                               sc, *ribbon, candidate,
                               it.skip_inst0, it.skip_prim0,
                               it.skip_inst1, it.skip_prim1);
                         })
                         .trace();
      vis = h->miss();
    } else {
      const auto h = sc->accel->traverse_any(ray, {.visibility_mask = 0xffu})
                         .on_surface_candidate(on_surface)
                         .trace();
      vis = h->miss();
    }
  };
  return vis;
}

void BidirWavefrontTracer::initialize(std::shared_ptr<LuisaSceneData> scene,
                                       bool enable_cache, Tasks tasks) {
  if (_initialized) {
    return;
  }
  _scene = std::move(scene);
  const bool is_cpu = execution_policy(_scene->device).is_scalar_cpu();
  const std::uint32_t block_sz = is_cpu ? 64u : 128u;
  const ShaderOption opt{.enable_cache = enable_cache};

  if (tasks == Tasks::all) {
    const auto sc = _scene;
    Kernel1D k = [sc, block_sz](
                     BufferVar<WfTraceRayGpu> rays,
                     BufferVar<WfTraceHitGpu> hits,
                     BufferUInt count_buf,
                     UInt count_offset,
                     UInt max_dispatch) noexcept {
      set_block_size(block_sz);
      const UInt tid = dispatch_x();
      const UInt n = min(count_buf.read(count_offset), max_dispatch);
      $if(tid < n) {
        hits.write(tid, intersect_closest_task(sc, rays.read(tid)));
      };
    };
    k.function()->set_name("bidir_wf_trace_closest");
    _trace_closest_kernel = _scene->device.compile(k, opt);
  }

  if (tasks != Tasks::clear_only) {
    const auto sc = _scene;
    Kernel1D k = [sc, block_sz](
                     BufferVar<WfShadowItemGpu> items,
                     BufferUInt count_buf,
                     UInt count_offset,
                     UInt max_dispatch,
                     BufferFloat cam_rgb,
                     BufferFloat splat_rgb) noexcept {
      set_block_size(block_sz);
      const UInt tid = dispatch_x();
      const UInt n = min(count_buf.read(count_offset), max_dispatch);
      $if(tid < n) {
        const auto it = items.read(tid);
        $if(shadow_task_visible(sc, it)) {
          const UInt target = it.target_and_flag & kWfTargetMask;
          const Bool is_splat = (it.target_and_flag & kWfSplatFlag) != 0u;
          $if(is_splat) {
            wf_atomic_add_rgb3(splat_rgb, target, it.contrib);
          }
          $else {
            wf_atomic_add_rgb3(cam_rgb, target, it.contrib);
          };
        };
      };
    };
    k.function()->set_name("bidir_wf_trace_shadow");
    _trace_shadow_kernel = _scene->device.compile(k, opt);
  }

  {
    Kernel1D k = [](BufferUInt buf, UInt count) noexcept {
      set_block_size(64u);
      const UInt tid = dispatch_x();
      $if(tid < count) {
        buf.write(tid, 0u);
      };
    };
    k.function()->set_name("bidir_wf_clear_u32");
    _clear_u32_kernel = _scene->device.compile(k, opt);
  }

  {
    Kernel1D k = [](BufferFloat buf, UInt count) noexcept {
      set_block_size(128u);
      const UInt tid = dispatch_x();
      $if(tid < count) {
        buf.write(tid, 0.0f);
      };
    };
    k.function()->set_name("bidir_wf_clear_f32");
    _clear_f32_kernel = _scene->device.compile(k, opt);
  }

  _initialized = true;
}

void BidirWavefrontTracer::clear_u32(Stream &stream, BufferView<luisa::uint> buf, std::uint32_t count) {
  if (count == 0u) {
    return;
  }
  stream << (*_clear_u32_kernel)(buf, count).dispatch(count);
}

void BidirWavefrontTracer::clear_f32(Stream &stream, BufferView<float> buf, std::uint32_t count) {
  if (count == 0u) {
    return;
  }
  stream << (*_clear_f32_kernel)(buf, count).dispatch(count);
}

void BidirWavefrontTracer::trace_closest(Stream &stream,
                                         const Buffer<WfTraceRayGpu> &rays,
                                         Buffer<WfTraceHitGpu> &hits,
                                         const Buffer<luisa::uint> &count_buf,
                                         std::uint32_t count_offset,
                                         std::uint32_t max_dispatch) {
  if (max_dispatch == 0u) {
    return;
  }
  stream << (*_trace_closest_kernel)(rays, hits, count_buf, count_offset, max_dispatch)
                .dispatch(max_dispatch);
}

void BidirWavefrontTracer::trace_shadow(Stream &stream,
                                        const Buffer<WfShadowItemGpu> &items,
                                        const Buffer<luisa::uint> &count_buf,
                                        std::uint32_t count_offset,
                                        std::uint32_t max_dispatch,
                                        Buffer<float> &cam_rgb,
                                        Buffer<float> &splat_rgb) {
  if (max_dispatch == 0u) {
    return;
  }
  stream << (*_trace_shadow_kernel)(items, count_buf, count_offset, max_dispatch, cam_rgb, splat_rgb)
                .dispatch(max_dispatch);
}

} // namespace psycles::luisa_backend::detail::bidir
