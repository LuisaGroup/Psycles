#include "traversal.h"
#include "wavefront.h"
#include "shadow.h"

#include <psycles/platform/device_execution.h>

namespace psycles::render::detail::bidir {

Var<WfTraceHitGpu> intersect_closest_task(
    const std::shared_ptr<SceneData> &sc,
    const Var<WfTraceRayGpu> &r) noexcept {
  const auto ray = make_ray(r.origin, r.dir, 0.0f, r.t_max);
  const auto visibility = SurfaceHistory{r.history}.traversal_visibility();
  const auto q = bidir_trace_closest(sc, ray, r.skip_inst, r.skip_prim, visibility);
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

Bool resolve_shadow_task(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    Var<WfShadowItemGpu> &item) noexcept {
  $if(item.t_max > 0.0f) {
    const auto ray = make_ray(item.origin, item.dir, 0.0f, item.t_max);
    item.contrib *= connection_transmittance(
        scene, params, ray, item.skip_inst0, item.skip_prim0, item.skip_inst1,
        item.skip_prim1, SurfaceHistory{item.history});
  };
  item.contrib = Contribution{item.contrib, item.depth}.resolve(params);
  return !is_black(item.contrib);
}

void BidirWavefrontTracer::initialize(std::shared_ptr<SceneData> scene,
                                       bool enable_cache, Tasks tasks) {
  if (_initialized) {
    return;
  }
  _scene = std::move(scene);
  const bool is_cpu = platform::execution_policy(_scene->device).is_scalar_cpu();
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
                     BufferFloat splat_rgb, Var<RenderKernelParameters> params) noexcept {
      set_block_size(block_sz);
      const UInt tid = dispatch_x();
      const UInt n = min(count_buf.read(count_offset), max_dispatch);
      $if(tid < n) {
        auto it = items.read(tid);
        $if(resolve_shadow_task(sc, params, it)) {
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
                                        Buffer<float> &splat_rgb,
                                        const RenderKernelParameters &params) {
  if (max_dispatch == 0u) {
    return;
  }
  stream << (*_trace_shadow_kernel)(items, count_buf, count_offset, max_dispatch, cam_rgb, splat_rgb, params)
                .dispatch(max_dispatch);
}

} // namespace psycles::render::detail::bidir
