#pragma once

#include "walk.h"
#include "../../schedule/coro/subpath_mode.h"
#include "../../schedule/coro/subpath_program.h"
#include "../../schedule/coro/subpath_walk.h"

namespace psycles::render::detail::pssmlt {

using WalkProgram = scheduler::SubpathProgram<
    Buffer<PrimarySampleGpu>, Buffer<PssmltChainStateGpu>, Buffer<luisa::uint>,
    Buffer<float>, RenderKernelParameters, BidirCameraParams,
    luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint>;

inline void compile_walk(WalkProgram &program, PathKernelExecutorConfig execution,
                         const std::shared_ptr<SceneData> &scene,
                         CameraProjection proj, const BidirLightMeta &lights,
                         const scene::IntegratorConfig &config) {
  if (scheduler::select_subpath_mode(scene->device, execution.scheduler) ==
      scheduler::SubpathMode::scalar) {
    execution.scheduler = PathScheduler::megakernel;
  }
  const float probability = std::clamp(config.mlt_large_step_prob, 0.0f, 1.0f);
  const float sigma = std::max(config.mlt_sigma, 1.0e-5f);
  program.compile(scene->device, [&](PathCoroutineCutPolicy cuts) {
    return [scene, proj, lights, probability, sigma, cuts](
               BufferVar<PrimarySampleGpu> pss, BufferVar<PssmltChainStateGpu> chains,
               BufferUInt seeds, BufferFloat radiance,
               Var<RenderKernelParameters> params, Var<BidirCameraParams> camera,
               UInt count, UInt phase, UInt offset, UInt batch_seed, UInt max_depth) noexcept {
      const UInt lane = dispatch_x();
      $if(lane >= count) { $return(); };
      Var<PssmltWalkStateGpu> ws{};
      const Walk path{pss, chains, ws, radiance, lane, count, sigma};
      scheduler::record_subpath_walk(
          cuts, 0u, max_depth + 1u,
          [&](const auto &emit) noexcept {
            path.start(probability, seeds, camera, phase, offset, batch_seed, emit);
          },
          [&] { return intersect_closest_task(scene, walk_ray(ws)); },
          [&](UInt depth, const Var<WfTraceHitGpu> &hit, const auto &emit) noexcept {
            scheduler::record_shadow_step<WfShadowItemGpu>(
                cuts,
                [&](const auto &shadow) noexcept {
                  path.shade(scene, proj, lights, params, depth, max_depth, phase != 2u,
                             phase != 0u, hit, emit, shadow);
                },
                [&](auto &item) noexcept { return resolve_shadow_task(scene, params, item); },
                [&](const auto &item) noexcept {
                  wf_atomic_add_rgb3(radiance, item.target_and_flag & kWfTargetMask, item.contrib);
                });
          });
    };
  }, "pssmlt_subpath", execution);
}

} // namespace psycles::render::detail::pssmlt
