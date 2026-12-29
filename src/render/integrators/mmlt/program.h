#pragma once

#include "walk.h"
#include "../transport/bidir/residency.h"
#include "../../schedule/coro/subpath_mode.h"
#include "../../schedule/coro/subpath_program.h"
#include "../../schedule/coro/subpath_walk.h"

namespace psycles::render::detail::mmlt {

using WalkProgram = scheduler::SubpathProgram<
    Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>, Buffer<luisa::uint>, Buffer<luisa::uint>,
    Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
    RenderKernelParameters, BidirCameraParams, luisa::uint, luisa::uint, luisa::uint,
    luisa::uint, luisa::uint, luisa::uint, luisa::uint>;

// The two launches share a frame arena. Camera strategy selection must
// finish before light replay starts, and both walks must precede connection.
inline void compile_walks(WalkProgram &program, PathKernelExecutorConfig execution,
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
      program, scene, execution, "mmlt_subpaths",
      [scene, proj, lights, probability, sigma, surf_opts](
          PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
        return [scene, proj, lights = lights.with_residency(residency), probability, sigma,
                surf_opts = surf_opts.with_residency(residency), cuts, residency](
               BufferVar<PrimarySampleGpu> pss, BufferVar<MmltChainStateGpu> chains,
               BufferUInt seeds, BufferUInt depths, BufferVar<BidirVertexGpu> vertices,
               BufferUInt counts,
               Var<RenderKernelParameters> params, Var<BidirCameraParams> camera,
               UInt lanes, UInt phase, UInt offset, UInt batch_seed, UInt max_verts,
               UInt from_camera, UInt sample_iter) noexcept {
      const UInt lane = dispatch_x();
      $if(lane >= lanes) { $return(); };
      const Bool is_cam = from_camera != 0u;
      const Bool is_replay = phase != 2u;
      const Bool write_pss = phase != 0u;
      Var<MmltWalkStateGpu> ws{};
      const Walk path{pss, chains, vertices, counts, ws, lane, lanes, sigma, surf_opts};
      const UInt ao_max_extra =
          (scene->may_have_transparent_surfaces() || bidir::bidir_scene_may_have_ray_portal(*scene))
              ? (params.transparent_max_bounces + 8u)
              : UInt{0u};
      scheduler::record_subpath_walk(
          cuts, 1u, max_verts,
          [&](const auto &emit) noexcept {
            $if(is_cam) {
              path.start_camera(seeds, depths, params, camera, max_verts, probability,
                                phase, offset, batch_seed, sample_iter, emit);
            }
            $else {
              path.start_light(scene, lights, params, seeds, max_verts, phase,
                               offset, batch_seed, sample_iter, emit);
            };
          },
          [&] {
            Float t_max = Float{bidir::kInfDist};
            if (surf_opts.ambient_occlusion_bounce_approximation) {
              $if(is_cam) {
                const bidir::SurfaceHistory hist{ws.history};
                const Bool ao_b = bidir::bidir_is_ao_bounce(hist, params);
                t_max = bidir::bidir_ao_ray_tmax(scene, params, ao_b, ws.mis_origin_obj);
              };
            }
            return intersect_closest_task(scene, walk_ray(ws, ws.history, t_max), residency);
          },
          [&](UInt index, const Var<WfTraceHitGpu> &hit,
              const auto &emit, const auto &emit_same) noexcept {
            const auto step = [&](bool camera_path) noexcept {
              path.shade(camera_path, scene, proj, lights, params, camera, index,
                         is_replay, write_pss, hit, emit, emit_same);
            };
            $if(is_cam) { step(true); }
            $else { step(false); };
          },
          path_transition::intersect_closest, ao_max_extra);
    };
  });
}

} // namespace psycles::render::detail::mmlt
