// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "connections.h"
#include "wavefront.h"

namespace psycles::render::detail::bidir {

template<typename SamplerT>
inline void bidir_connect_wf_enqueue(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<BidirVertexGpu> &light_verts,
    UInt light_base,
    const BufferVar<BidirVertexGpu> &cam_verts,
    UInt cam_base,
    UInt vert_stride,
    UInt s,
    UInt t,
    bool disable_mis,
    bool use_pixel_splat,
    UInt cam_target_idx,
    const BufferVar<float> &out_cam_rgb,
    const BufferVar<WfShadowItemGpu> &shadow_items,
    const BufferVar<luisa::uint> &shadow_count,
    UInt shadow_count_off,
    UInt shadow_cap,
    SamplerT &sampler,
    UInt &out_splat_px,
    UInt &out_splat_py,
    Bool &out_is_splat) noexcept {
  const StridedVertices camera{cam_verts, cam_base, vert_stride};
  const StridedVertices light{light_verts, light_base, vert_stride};
  const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
  const ConnectionRecorder<StridedVertices, true> connect{
      scene, surf_ctx, light_meta, params, cam, camera, light, !disable_mis};
  const auto enqueue = [&](const ConnectionSegment &edge, const Contribution &value,
                           const UInt &target, bool splat) {
    const auto &v = edge.source;
    const UInt2 hist = select_history_bits(
        v.incident_history, SurfaceHistory::camera(params.max_bounces).bits, edge.camera_segment);
    wf_enqueue_shadow(shadow_items, shadow_count, shadow_count_off, shadow_cap,
                      v.p, v.ng, v.inst_id, v.prim_id, edge.end, edge.instance,
                      edge.primitive, edge.infinite, target, Bool{splat}, value, hist,
                      edge.camera_segment, edge.preverified, allow_signed);
  };
  out_is_splat = false;
  $if((t == 1u) & (s >= 2u)) {
    connect.camera(s, sampler,
                   [&](const ConnectionSegment &edge, const Contribution &value, const auto &cw) {
      $if(!is_zero_radiance(value.rgb, allow_signed)) {
        out_splat_px = cw.px;
        out_splat_py = cw.py;
        out_is_splat = true;
        const UInt target = use_pixel_splat ? UInt{cw.py * cam.window_w + cw.px} : cam_target_idx;
        enqueue(edge, value, target, use_pixel_splat);
      };
    });
  }
  $elif(t >= 2u) {
    const auto pt = camera[t - 1u];
    $if(s == 0u) {
      $if(has_flag(pt, kFlagEmissive)) {
        connect.emission(pt, t, [&](const Contribution &value) {
          wf_atomic_add_rgb3(out_cam_rgb, cam_target_idx, value.resolve(params, allow_signed), allow_signed);
        });
      };
    }
    $elif((unpack_type(pt.packed_type_flags) == kVertSurface) & !has_flag(pt, kFlagDelta)) {
      const auto prior = camera[t - 2u];
      const Float3 wi = safe_normalize(prior.p - pt.p);
      $if(s == 1u) {
        connect.light(pt, prior, wi, t, sampler,
                      [&](const ConnectionSegment &edge, const Contribution &value, const auto &) {
                        enqueue(edge, value, cam_target_idx, false);
                      });
      }
      $else {
        connect.surfaces(pt, prior, wi, s, t, [&](const ConnectionSegment &edge, const Contribution &value) {
          enqueue(edge, value, cam_target_idx, false);
        });
      };
    };
  };
}

} // namespace psycles::render::detail::bidir
