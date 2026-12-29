#include "traversal.h"
#include "wavefront.h"
#include "shadow.h"
#include "surface.h"

#include <psycles/platform/device_execution.h>

namespace psycles::render::detail::bidir {

namespace {

inline void accumulate_shadow_item(
    const Var<WfShadowItemGpu> &it,
    const BufferVar<float> &cam_rgb,
    const BufferVar<float> &splat_rgb,
    bool allow_signed) noexcept {
  const UInt target = it.target_and_flag & kWfTargetMask;
  const Bool is_splat = (it.target_and_flag & kWfSplatFlag) != 0u;
  $if(is_splat) {
    wf_atomic_add_rgb3(splat_rgb, target, it.contrib, allow_signed);
  }
  $else {
    wf_atomic_add_rgb3(cam_rgb, target, it.contrib, allow_signed);
  };
}

} // namespace

Var<WfTraceHitGpu> intersect_closest_task(
    const std::shared_ptr<SceneData> &sc,
    const Var<WfTraceRayGpu> &r,
    scheduler::ReplayStages residency) noexcept {
  const auto ray = make_ray(r.origin, r.dir, 0.0f, r.t_max);
  const auto visibility = SurfaceHistory{r.history}.traversal_visibility();
  const auto q = bidir_trace_closest(sc, ray, r.skip_inst, r.skip_prim, visibility, residency);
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

namespace {

template<typename Ray>
[[nodiscard]] Float3 evaluate_visibility(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    const Ray &item, const Bool &camera, Float3 rgb, UInt depth,
    scheduler::ReplayStages residency) noexcept {
  const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
  $if(item.t_max > 0.0f) {
    const auto ray = make_ray(item.origin, item.dir, 0.0f, item.t_max);
    $if(camera) {
      if (bidir_scene_may_have_transparent_surface(*scene) &&
          bidir_can_defer_camera_segment_transparency(*scene)) {
        // Camera segments always point from the lens to the surface.
        rgb *= connection_transmittance_with_visibility(
            scene, params, ray, item.skip_inst0, item.skip_prim0,
            item.skip_inst1, item.skip_prim1, SurfaceHistory::camera(params.max_bounces),
            scene::visibility_bit(scene::RayVisibility::camera), residency);
      } else {
        const Bool visible = segment_visible(
            scene, ray, item.skip_inst0, item.skip_prim0, item.skip_inst1, item.skip_prim1,
            UInt{scene::visibility_bit(scene::RayVisibility::camera)}, residency);
        $if(!visible) {
          rgb = make_float3(0.0f);
        };
      }
    }
    $else {
      rgb *= connection_transmittance(
          scene, params, ray, item.skip_inst0, item.skip_prim0, item.skip_inst1,
          item.skip_prim1, SurfaceHistory{item.history}, residency);
    };
  };
  return Contribution{rgb, depth}.resolve(params, allow_signed);
}

} // namespace

Float3 resolve_visibility(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    const Var<VisibilityRay> &ray, Float3 rgb, UInt depth,
    scheduler::ReplayStages residency) noexcept {
  return evaluate_visibility(scene, params, ray, ray.camera, rgb, depth, residency);
}

Bool resolve_shadow_task(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    Var<WfShadowItemGpu> &item,
    scheduler::ReplayStages residency) noexcept {
  const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
  item.contrib = evaluate_visibility(
      scene, params, item, (item.target_and_flag & kWfCameraSegmentFlag) != 0u,
      item.contrib, item.depth, residency);
  return !is_zero_radiance(item.contrib, allow_signed);
}

void BidirWavefrontTracer::compile_closest(const std::shared_ptr<SceneData> &sc, bool enable_cache) {
  const bool is_cpu = platform::execution_policy(sc->device).is_scalar_cpu();
  const std::uint32_t block_sz = is_cpu ? 64u : 128u;
  Kernel1D k = [sc, block_sz](
                   BufferVar<WfTraceRayGpu> rays,
                   BufferVar<WfTraceHitGpu> hits,
                   BufferUInt count_buf,
                   UInt count_offset,
                   UInt max_dispatch,
                   UInt clear_offset0,
                   UInt clear_offset1,
                   UInt clear_offset2) noexcept {
    set_block_size(block_sz);
    const UInt tid = dispatch_x();
    $if(tid == 0u) {
      $if(clear_offset0 != kInvalidId) {
        count_buf.write(clear_offset0, 0u);
      };
      $if(clear_offset1 != kInvalidId) {
        count_buf.write(clear_offset1, 0u);
      };
      $if(clear_offset2 != kInvalidId) {
        count_buf.write(clear_offset2, 0u);
      };
    };
    const UInt n = min(count_buf.read(count_offset), max_dispatch);
    $if(tid < n) {
      hits.write(tid, intersect_closest_task(sc, rays.read(tid)));
    };
  };
  k.function()->set_name("bidir_wf_trace_closest");
  _trace_closest_kernel = sc->device.compile(k, ShaderOption{.enable_cache = enable_cache});
}

void BidirWavefrontTracer::compile_shadow(
    const std::shared_ptr<SceneData> &sc,
    const PathKernelExecutorConfig &exec_cfg) {
  const bool is_cpu = platform::execution_policy(sc->device).is_scalar_cpu();
  const std::uint32_t block_sz = is_cpu ? 64u : 128u;
  const auto domain = sc->has_transparent_shadow_materials
                          ? ResidencyDomain::rays_and_shading
                          : ResidencyDomain::rays_only;
  auto &prog = _trace_shadow_kernel.emplace();
  prog.compile(
      sc, exec_cfg, domain, "bidir_wf_trace_shadow", block_sz,
      [sc](scheduler::ReplayStages residency) {
        return [sc, residency](BufferVar<WfShadowItemGpu> items,
                               BufferUInt count_buf,
                               UInt count_offset,
                               UInt max_dispatch,
                               BufferFloat cam_rgb,
                               BufferFloat splat_rgb,
                               Var<RenderKernelParameters> params) noexcept {
          const UInt tid = dispatch_x();
          const UInt n = min(count_buf.read(count_offset), max_dispatch);
          $if(tid < n) {
            auto it = items.read(tid);
            const bool allow_signed = sc && bidir_scene_may_have_ray_portal(*sc);
            $if(resolve_shadow_task(sc, params, it, residency)) {
              accumulate_shadow_item(it, cam_rgb, splat_rgb, allow_signed);
            };
          };
        };
      });
}

void BidirWavefrontTracer::compile_shadow(const std::shared_ptr<SceneData> &sc, bool enable_cache) {
  PathKernelExecutorConfig cfg{};
  cfg.scheduler = PathScheduler::megakernel;
  cfg.shader_option.enable_cache = enable_cache;
  compile_shadow(sc, cfg);
}

void BidirWavefrontTracer::trace_closest(Stream &stream,
                                         const Buffer<WfTraceRayGpu> &rays,
                                         Buffer<WfTraceHitGpu> &hits,
                                         const Buffer<luisa::uint> &count_buf,
                                         std::uint32_t count_offset,
                                         std::uint32_t max_dispatch,
                                         std::uint32_t clear_offset0,
                                         std::uint32_t clear_offset1,
                                         std::uint32_t clear_offset2) {
  if (max_dispatch == 0u) {
    return;
  }
  stream << (*_trace_closest_kernel)(rays, hits, count_buf, count_offset, max_dispatch,
                                     clear_offset0, clear_offset1, clear_offset2)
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
  _trace_shadow_kernel->dispatch(stream, max_dispatch, items, count_buf, count_offset,
                                  max_dispatch, cam_rgb, splat_rgb, params);
}

} // namespace psycles::render::detail::bidir
