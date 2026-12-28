// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../transport/bidir/wavefront.h"
#include "../../schedule/queues/subpath_tasks.h"
#include "subsurface.h"

namespace psycles::render::detail::gdpt {

// The reference scheduler stores one successor and one trace per live lane.
// The staged scheduler keeps the same walk payload in its continuation.
template<typename Walk>
struct QueuedSuccessor {
  const BufferVar<Walk> &walks;
  const BufferUInt &active;
  const BufferVar<bidir::WfTraceRayGpu> &rays;
  const BufferUInt &counters;
  UInt index;
  UInt lane;

  void operator()(const Var<Walk> &state, Float t_max = Float{bidir::kInfDist}) const noexcept {
    walks.write(lane, state);
    const UInt slot = counters.atomic(index).fetch_add(1u);
    active.write(slot, lane);
    rays.write(slot, bidir::walk_ray(state, state.history, t_max));
  }
};

using GdptBaseSssShader = Shader1D<
    Buffer<GdptSssWalkItemGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
    Buffer<GdptBaseWalkGpu>, Buffer<luisa::uint>, Buffer<bidir::WfTraceRayGpu>,
    Buffer<GdptBaseShadowItemGpu>, std::uint32_t, std::uint32_t,
    RenderKernelParameters>;

using GdptShiftSssShader = Shader1D<
    Buffer<GdptSssWalkItemGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
    Buffer<GdptShiftWalkGpu>, Buffer<luisa::uint>, Buffer<bidir::WfTraceRayGpu>,
    Buffer<GdptGradShadowItemGpu>,
    Buffer<GdptBaseBounceRecGpu>, Buffer<float>, Buffer<float>,
    Buffer<GdptReconnectRecGpu>, Buffer<luisa::uint>, Buffer<float>,
    Buffer<float>, Buffer<float>,
    std::uint32_t, std::uint32_t, std::uint32_t,
    RenderKernelParameters>;

[[nodiscard]] inline GdptBaseSssShader gdpt_compile_base_sss_kernel(
    const std::shared_ptr<SceneData> &scene,
    CameraProjection proj,
    const bidir::BidirLightMeta &light_meta,
    std::uint32_t block_sz,
    const ShaderOption &opt,
    const bidir::BidirSurfaceContextOptions &surf_opts = {}) {
  Kernel1D k = [scene, proj, light_meta, block_sz, surf_opts](
                   BufferVar<GdptSssWalkItemGpu> items,
                   BufferUInt counters,
                   UInt in_cnt_off,
                   UInt sss_cap,
                   BufferVar<GdptBaseWalkGpu> walks,
                   BufferUInt active_out,
                   BufferVar<bidir::WfTraceRayGpu> out_rays,
                   BufferVar<GdptBaseShadowItemGpu> shadow_items,
                   UInt out_cnt_off,
                   UInt shadow_cap,
                   Var<RenderKernelParameters> params) noexcept {
    set_block_size(block_sz);
    const UInt tid = dispatch_x();
    const UInt n = min(counters.read(in_cnt_off), sss_cap);
    $if(tid < n) {
      const auto it = items.read(tid);
      scatter_base(scene, proj, light_meta, params, it,
                   QueuedSuccessor{walks, active_out, out_rays, counters, out_cnt_off, it.lane_idx},
                   scheduler::TaskWriter{shadow_items, counters, 2u, shadow_cap},
                   surf_opts);
    };
  };
  k.function()->set_name("gdpt_base_sss");
  return scene->device.compile(k, opt);
}

[[nodiscard]] inline GdptShiftSssShader gdpt_compile_shift_sss_kernel(
    const std::shared_ptr<SceneData> &scene,
    CameraProjection proj,
    const bidir::BidirLightMeta &light_meta,
    std::uint32_t block_sz,
    const ShaderOption &opt,
    const bidir::BidirSurfaceContextOptions &surf_opts = {}) {
  Kernel1D k = [scene, proj, light_meta, block_sz, surf_opts = surf_opts.without_lod_telemetry()](
                   BufferVar<GdptSssWalkItemGpu> items,
                   BufferUInt counters,
                   UInt in_cnt_off,
                   UInt sss_cap,
                   BufferVar<GdptShiftWalkGpu> walks,
                   BufferUInt active_out,
                   BufferVar<bidir::WfTraceRayGpu> out_rays,
                   BufferVar<GdptGradShadowItemGpu> grad_shadows,
                   BufferVar<GdptBaseBounceRecGpu> base_recs,
                   BufferFloat base_nee_replay_rgb,
                   BufferFloat base_sss_nee_rgb,
                   BufferVar<GdptReconnectRecGpu> rc_recs,
                   BufferUInt base_rc_nee_vis,
                   BufferFloat rc_base_C_deeper,
                   BufferFloat accum_gx,
                   BufferFloat accum_gy,
                   UInt out_cnt_off,
                   UInt grad_shadow_cap,
                   UInt s_d,
                   Var<RenderKernelParameters> params) noexcept {
    set_block_size(block_sz);
    const UInt tid = dispatch_x();
    const UInt n = min(counters.read(in_cnt_off), sss_cap);
    $if(tid < n) {
      const auto it = items.read(tid);
      scatter_shift(scene, proj, light_meta, params, base_recs, base_nee_replay_rgb,
                    base_sss_nee_rgb, rc_recs, base_rc_nee_vis, rc_base_C_deeper,
                    accum_gx, accum_gy, it, s_d,
                    QueuedSuccessor{walks, active_out, out_rays, counters, out_cnt_off, it.lane_idx},
                    scheduler::TaskWriter{grad_shadows, counters, 2u, grad_shadow_cap},
                    surf_opts);
    };
  };
  k.function()->set_name("gdpt_shift_sss");
  return scene->device.compile(k, opt);
}

} // namespace psycles::render::detail::gdpt
