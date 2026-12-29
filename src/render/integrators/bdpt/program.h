#pragma once

#include "walk.h"
#include "../transport/bidir/residency.h"
#include "../../schedule/coro/subpath_program.h"
#include "../../schedule/coro/subpath_walk.h"

namespace psycles::render::detail::bdpt {

// Camera and light launches reuse a single scheduler and frame arena.
// The second launch runs only after the first finishes on this stream.
using WalkProgram = scheduler::SubpathProgram<
    Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<float>, Buffer<float>, Buffer<BdptWalkStateGpu>,
    RenderKernelParameters, BidirCameraParams,
    luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint>;

inline void compile_walks(WalkProgram &program, const PathKernelExecutorConfig &execution,
                          const std::shared_ptr<SceneData> &scene,
                          CameraProjection proj, const BidirLightMeta &light_meta,
                          bool record_primary_direct = true,
                          BidirSurfaceContextOptions surf_opts = {}) {
  bidir::compile_staged_subpath(
      program, scene, execution, "bdpt_subpaths",
      [scene, proj, light_meta, record_primary_direct, surf_opts](
          PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
        return [scene, proj, light_meta = light_meta.with_residency(residency),
                record_primary_direct, surf_opts = surf_opts.with_residency(residency),
                cuts, residency](
               BufferVar<BidirVertexGpu> vertices, BufferUInt counts,
               BufferFloat cam_transparency, BufferFloat cam_rgb, BufferVar<BdptWalkStateGpu> walk_states,
               Var<RenderKernelParameters> params, Var<BidirCameraParams> cam,
               UInt p_off, UInt p_cnt, UInt sample_first, UInt num_lanes,
               UInt max_v, UInt from_light) noexcept {
      const UInt lane = dispatch_id().x;
      $if(lane >= num_lanes) { $return(); };
      Var<BdptWalkStateGpu> ws{};
      const Walk path{scene, proj, light_meta, vertices, counts, &cam_transparency,
                      ws, params, cam, lane, num_lanes, max_v, &cam_rgb, record_primary_direct,
                      surf_opts};
      const UInt ao_max_extra =
          (scene->may_have_transparent_surfaces() || bidir::bidir_scene_may_have_ray_portal(*scene))
              ? (params.transparent_max_bounces + 8u)
              : UInt{0u};
      scheduler::record_subpath_walk(
          cuts, 1u, max_v,
          [&](const auto &emit) noexcept {
            $if(from_light != 0u) { path.start_light(p_off, p_cnt, sample_first, emit); }
            $else { path.start_camera(p_off, p_cnt, sample_first, emit); };
          },
          [&] {
            Float t_max = Float{bidir::kInfDist};
            if (surf_opts.ambient_occlusion_bounce_approximation) {
              $if(from_light == 0u) {
                const bidir::SurfaceHistory hist{ws.history};
                const Bool ao_b = bidir::bidir_is_ao_bounce(hist, params);
                t_max = bidir::bidir_ao_ray_tmax(scene, params, ao_b, ws.mis_origin_obj);
              };
            }
            return intersect_closest_task(scene, walk_ray(ws, ws.history, t_max), residency);
          },
          [&](UInt depth, const Var<WfTraceHitGpu> &hit,
              const auto &emit, const auto &emit_same) noexcept {
            $if(from_light != 0u) { path.step_light(depth, hit, emit, emit_same); }
            $else { path.step_camera(depth, hit, emit, emit_same); };
          },
          path_transition::intersect_closest, ao_max_extra);
      // The connection pass continues the emitter RNG after the entire walk.
      $if(from_light != 0u) { walk_states.write(lane, ws); };
    };
  });
}

} // namespace psycles::render::detail::bdpt
