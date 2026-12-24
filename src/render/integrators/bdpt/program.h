#pragma once

#include "walk.h"
#include "../../schedule/coro/subpath_program.h"
#include "../../schedule/coro/subpath_walk.h"

namespace psycles::luisa_backend::detail::bdpt {

// Camera and light launches reuse a single scheduler and frame arena.
// The second launch runs only after the first finishes on this stream.
using WalkProgram = scheduler::SubpathProgram<
    Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BdptWalkStateGpu>,
    RenderKernelParameters, BidirCameraParams,
    luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint>;

inline void compile_walks(WalkProgram &program, const PathKernelExecutorConfig &execution,
                          const std::shared_ptr<LuisaSceneData> &scene,
                          CameraProjection proj, const BidirLightMeta &light_meta) {
  program.compile(scene->device, [&](PathCoroutineCutPolicy cuts) {
    return [scene, proj, light_meta, cuts](
               BufferVar<BidirVertexGpu> vertices, BufferUInt counts,
               BufferVar<BdptWalkStateGpu> walk_states,
               Var<RenderKernelParameters> params, Var<BidirCameraParams> cam,
               UInt p_off, UInt p_cnt, UInt sample_first, UInt num_lanes,
               UInt max_v, UInt from_light) noexcept {
      const UInt lane = dispatch_id().x;
      $if(lane >= num_lanes) { $return(); };
      const Walk path{scene, proj, light_meta, vertices, counts, walk_states,
                      params, cam, lane, num_lanes, max_v};
      scheduler::record_subpath_walk<WfTraceRayGpu>(
          cuts, 1u, max_v,
          [&](const auto &emit) noexcept {
            $if(from_light != 0u) { path.start_light(p_off, p_cnt, sample_first, emit); }
            $else { path.start_camera(p_off, p_cnt, sample_first, emit); };
          },
          [&](const Var<WfTraceRayGpu> &ray) noexcept {
            return intersect_closest_task(scene, ray);
          },
          [&](UInt depth, const Var<WfTraceHitGpu> &hit, const auto &emit) noexcept {
            $if(from_light != 0u) { path.step_light(depth, hit, emit); }
            $else { path.step_camera(depth, hit, emit); };
          });
    };
  }, "bdpt_subpaths", execution);
}

} // namespace psycles::luisa_backend::detail::bdpt
