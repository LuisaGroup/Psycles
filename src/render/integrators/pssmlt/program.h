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
      [scene, proj, lights, probability, sigma, surf_opts](
          PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
        return [scene, proj, lights = lights.with_residency(residency), probability, sigma,
                surf_opts = surf_opts.with_residency(residency), cuts, residency](
               BufferVar<PrimarySampleGpu> pss, BufferVar<PssmltChainStateGpu> chains,
               BufferUInt seeds, BufferFloat radiance,
               Var<RenderKernelParameters> params, Var<BidirCameraParams> camera,
               UInt count, UInt phase, UInt offset, UInt batch_seed,
               UInt max_depth, UInt sample_iter) noexcept {
      const UInt lane = dispatch_x();
      $if(lane >= count) { $return(); };
      const Bool is_replay = phase != 2u;
      const Bool write_pss = phase != 0u;
      Var<PssmltWalkStateGpu> ws{};
      const Walk path{pss, chains, ws, radiance, lane, count, sigma, surf_opts};
      const bool allow_signed = scene && bidir::bidir_scene_may_have_ray_portal(*scene);
      const UInt ao_max_extra =
          (scene->may_have_transparent_surfaces() || bidir::bidir_scene_may_have_ray_portal(*scene))
              ? (params.transparent_max_bounces + 8u)
              : UInt{0u};
      scheduler::record_subpath_walk(
          cuts, 0u, max_depth + 1u,
          [&](const auto &emit) noexcept {
            path.start(probability, seeds, camera, params.max_bounces, phase, offset, batch_seed,
                       sample_iter, emit);
          },
          [&] {
            Float t_max = Float{bidir::kInfDist};
            if (surf_opts.ambient_occlusion_bounce_approximation) {
              const bidir::SurfaceHistory hist{ws.history};
              t_max = bidir::bidir_ao_ray_tmax(
                  scene, params, bidir::bidir_is_ao_bounce(hist, params), ws.mis_receiver_obj);
            }
            return intersect_closest_task(scene, walk_ray(ws, ws.history, t_max), residency);
          },
          [&](UInt depth, const Var<WfTraceHitGpu> &hit,
              const auto &emit, const auto &emit_same) noexcept {
            scheduler::record_shadow_step<WfShadowItemGpu>(
                cuts,
                [&](const auto &shadow) noexcept {
                  path.shade(scene, proj, lights, params, depth, max_depth, is_replay,
                             write_pss, hit, emit, emit_same, shadow);
                },
                [&](auto &item) noexcept {
                  return resolve_shadow_task(scene, params, item, residency);
                },
                [&](const auto &item) noexcept {
                  wf_atomic_add_rgb3(
                      radiance, item.target_and_flag & kWfTargetMask, item.contrib, allow_signed);
                });
          },
          path_transition::intersect_closest, ao_max_extra);
    };
  });
}

} // namespace psycles::render::detail::pssmlt
