#pragma once

#include "walk.h"
#include "../transport/bidir/residency.h"
#include "../../schedule/coro/subpath_mode.h"
#include "../../schedule/coro/subpath_program.h"
#include "../../schedule/coro/subpath_walk.h"

namespace psycles::render::detail::pssmlt {

using WalkProgram = scheduler::SubpathProgram<
    Buffer<PrimarySampleGpu>, Buffer<PssmltChainStateGpu>, Buffer<luisa::uint>,
    Buffer<float>, RenderKernelParameters, BidirCameraParams,
    luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint>;

inline void compile_walk(WalkProgram &program, PathKernelExecutorConfig execution,
                         const std::shared_ptr<SceneData> &scene,
                         CameraProjection proj, const BidirLightMeta &lights,
                         const scene::IntegratorConfig &config,
                         BidirSurfaceContextOptions surf_opts = {}) {
  if (scheduler::select_subpath_mode(scene->device, execution.scheduler) ==
      scheduler::SubpathMode::scalar) {
    execution.scheduler = PathScheduler::megakernel;
  }
  const float probability = std::clamp(config.mlt_large_step_prob, 0.0f, 1.0f);
  const float sigma = std::max(config.mlt_sigma, 1.0e-5f);
  bidir::compile_staged_subpath(
      program, scene, execution, "pssmlt_subpath",
      [scene, proj, lights, probability, sigma, surf_opts](PathCoroutineCutPolicy cuts) {
        return [scene, proj, lights, probability, sigma, surf_opts, cuts](
               BufferVar<PrimarySampleGpu> pss, BufferVar<PssmltChainStateGpu> chains,
               BufferUInt seeds, BufferFloat radiance,
               Var<RenderKernelParameters> params, Var<BidirCameraParams> camera,
               UInt count, UInt phase, UInt offset, UInt batch_seed,
               UInt max_depth, UInt sample_iter) noexcept {
      const UInt lane = dispatch_x();
      $if(lane >= count) { $return(); };
      const Bool is_replay = scheduler::pin_coro_predicate(phase != 2u);
      const Bool write_pss = scheduler::pin_coro_predicate(phase != 0u);
      Var<PssmltWalkStateGpu> ws{};
      const Walk path{pss, chains, ws, radiance, lane, count, sigma, surf_opts};
      scheduler::record_subpath_walk(
          cuts, 0u, max_depth + 1u,
          [&](const auto &emit) noexcept {
            path.start(probability, seeds, camera, phase, offset, batch_seed, sample_iter, emit);
          },
          [&] { return intersect_closest_task(scene, walk_ray(ws)); },
          [&](UInt depth, const Var<WfTraceHitGpu> &hit, const auto &emit) noexcept {
            scheduler::record_shadow_step<WfShadowItemGpu>(
                cuts,
                [&](const auto &shadow) noexcept {
                  path.shade(scene, proj, lights, params, depth, max_depth, is_replay,
                             write_pss, hit, emit, shadow);
                },
                [&](auto &item) noexcept { return resolve_shadow_task(scene, params, item); },
                [&](const auto &item) noexcept {
                  wf_atomic_add_rgb3(radiance, item.target_and_flag & kWfTargetMask, item.contrib);
                });
          });
    };
  });
}

} // namespace psycles::render::detail::pssmlt
