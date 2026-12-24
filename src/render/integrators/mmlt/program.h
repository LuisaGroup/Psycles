#pragma once

#include "walk.h"
#include "../../schedule/coro/subpath_mode.h"
#include "../../schedule/coro/subpath_program.h"
#include "../../schedule/coro/subpath_walk.h"

namespace psycles::luisa_backend::detail::mmlt {

using WalkProgram = scheduler::SubpathProgram<
    Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>, Buffer<luisa::uint>, Buffer<luisa::uint>,
    Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<MmltWalkStateGpu>,
    RenderKernelParameters, BidirCameraParams, luisa::uint, luisa::uint, luisa::uint,
    luisa::uint, luisa::uint, luisa::uint>;

// The two launches share a frame arena. Camera strategy selection must
// finish before light replay starts, and both walks must precede connection.
inline void compile_walks(WalkProgram &program, PathKernelExecutorConfig execution,
                          const std::shared_ptr<LuisaSceneData> &scene,
                          CameraProjection proj, const BidirLightMeta &lights,
                          const contract::IntegratorConfig &config) {
  if (scheduler::select_subpath_mode(scene->device, execution.scheduler) ==
      scheduler::SubpathMode::scalar) {
    execution.scheduler = LuisaPathScheduler::megakernel;
  }
  const float probability = std::clamp(config.mlt_large_step_prob, 0.0f, 1.0f);
  const float sigma = std::max(config.mlt_sigma, 1.0e-5f);
  program.compile(scene->device, [&](PathCoroutineCutPolicy cuts) {
    return [scene, proj, lights, probability, sigma, cuts](
               BufferVar<PrimarySampleGpu> pss, BufferVar<MmltChainStateGpu> chains,
               BufferUInt seeds, BufferUInt depths, BufferVar<BidirVertexGpu> vertices,
               BufferUInt counts, BufferVar<MmltWalkStateGpu> walks,
               Var<RenderKernelParameters> params, Var<BidirCameraParams> camera,
               UInt lanes, UInt phase, UInt offset, UInt batch_seed, UInt max_verts,
               UInt from_camera) noexcept {
      const UInt lane = dispatch_x();
      $if(lane >= lanes) { $return(); };
      const Walk path{pss, chains, vertices, counts, walks, lane, lanes, sigma};
      scheduler::record_subpath_walk<WfTraceRayGpu>(
          cuts, 1u, max_verts,
          [&](const auto &emit) noexcept {
            $if(from_camera != 0u) {
              path.start_camera(seeds, depths, camera, max_verts, probability,
                                phase, offset, batch_seed, emit);
            }
            $else {
              path.start_light(scene, lights, seeds, max_verts, phase, offset, batch_seed, emit);
            };
          },
          [&](const Var<WfTraceRayGpu> &ray) noexcept {
            return intersect_closest_task(scene, ray);
          },
          [&](UInt index, const Var<WfTraceHitGpu> &hit, const auto &emit) noexcept {
            const auto step = [&](bool camera_path) noexcept {
              path.shade(camera_path, scene, proj, lights, params, camera, index,
                         phase != 2u, phase != 0u, hit, emit);
            };
            $if(from_camera != 0u) { step(true); }
            $else { step(false); };
          });
    };
  }, "mmlt_subpaths", execution);
}

} // namespace psycles::luisa_backend::detail::mmlt
