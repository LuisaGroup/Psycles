// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "base.h"
#include "shift.h"
#include "buffers.h"
#include "../transport/bidir/residency.h"
#include "../../schedule/coro/subpath_program.h"
#include "../../schedule/coro/subpath_walk.h"
#include "../../schedule/coro/lane_tasks.h"

namespace psycles::render::detail::gdpt {

// Both phases use one physical frame pool. The base launch publishes the
// replay records consumed by four independent neighbor lanes in the next
// launch. These records must survive frame reuse and queue compaction.
using WalkProgram = scheduler::SubpathProgram<
    Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
    Buffer<GdptBaseBounceRecGpu>, Buffer<float>, Buffer<float>,
    Buffer<GdptReconnectRecGpu>, Buffer<luisa::uint>, Buffer<float>, Buffer<float>,
    Buffer<GdptBaseShadowItemGpu>, Buffer<GdptGradShadowItemGpu>,
    Buffer<GdptRcVisItemGpu>, Buffer<GdptSssWalkItemGpu>,
    RenderKernelParameters, bidir::BidirCameraParams,
    luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint, float, float, luisa::uint>;

inline void compile_walks(
    WalkProgram &program, const PathKernelExecutorConfig &execution,
    const std::shared_ptr<SceneData> &scene, CameraProjection proj,
    const bidir::BidirLightMeta &light_meta, bool has_sss,
    bidir::BidirSurfaceContextOptions surf_opts = {}) {
  using namespace path_transition;
  const auto shift_surf_opts = surf_opts.without_lod_telemetry();
  bidir::compile_staged_subpath(
      program, scene, execution, "gdpt_subpaths",
      [&](PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
        const auto base_surf_opts = surf_opts.with_residency(residency);
        const auto shift_res_opts = shift_surf_opts.with_residency(residency);
        const auto replay_lights = light_meta.with_residency(residency);
        return [scene, proj, light_meta = replay_lights, has_sss,
                surf_opts = base_surf_opts, shift_surf_opts = shift_res_opts,
                cuts, residency](
               BufferFloat primal, BufferFloat gx, BufferFloat gy,
               BufferFloat transparency,
               BufferVar<GdptBaseBounceRecGpu> recs,
               BufferFloat nee, BufferFloat sss_nee,
               BufferVar<GdptReconnectRecGpu> rc, BufferUInt rc_vis,
               BufferFloat deeper, BufferFloat base_deeper,
               BufferVar<GdptBaseShadowItemGpu> base_shadows,
               BufferVar<GdptGradShadowItemGpu> gradient_shadows,
               BufferVar<GdptRcVisItemGpu> connections,
               BufferVar<GdptSssWalkItemGpu> scatter,
               Var<RenderKernelParameters> params, Var<bidir::BidirCameraParams> cam,
               UInt p_off, UInt p_cnt, UInt sample_first, UInt num_base,
               UInt max_d, Float tau_r, Float d_min, UInt shifted) noexcept {
      const UInt lane = dispatch_id().x;
      const UInt stride = max_d + 1u;
      const UInt runtime_extra =
          (bidir::bidir_scene_may_have_transparent_surface(*scene) ||
           bidir::bidir_scene_may_have_ray_portal(*scene))
              ? params.transparent_max_bounces + 16u
              : UInt{0u};
      $if(shifted == 0u) {
        $if(lane >= num_base) { $return(); };
        Var<GdptBaseWalkGpu> walk{};
        Float next_tmax = bidir::kInfDist;
        scheduler::record_subpath_walk(
            cuts, 0u, stride,
            [&](const auto &emit) {
              start_base(params, cam, p_off, p_cnt, sample_first, recs, rc, transparency,
                         lane, stride,
                         [&](const auto &start) { walk = start; emit(); });
            },
            [&] {
              return bidir::intersect_closest_task(
                  scene, bidir::walk_ray(walk, walk.history, next_tmax), residency);
            },
            [&](UInt depth, const auto &hit, const auto &emit, const auto &emit_same) {
              scheduler::LaneTasks shadows{base_shadows, lane, num_base, Shape::base_slots(has_sss)};
              const auto shadow = [&](const auto &item) { shadows.append(item); };
              Bool pending = false;
              step_base(scene, proj, light_meta, params, recs, rc, deeper, base_deeper,
                        primal, transparency, walk, hit, lane, depth, stride, max_d,
                        tau_r, d_min, has_sss,
                        [&](const auto &, Float tmax) { next_tmax = tmax; emit(); },
                        [&](const auto &, Float tmax) { next_tmax = tmax; emit_same(); },
                        shadow,
                        [&](const auto &item) { scatter.write(lane, item); pending = true; },
                        surf_opts);

              // Never suspend with a material closure pool live. The optional
              // exit may add a second shadow for this same bounce.
              if (has_sss) {
                $if(pending) {
                  maybe_suspend(cuts, gdpt_base_subsurface);
                  scatter_base(scene, proj, light_meta, params, scatter.read(lane),
                               [&](const auto &next, Float tmax) {
                                 walk = next;
                                 next_tmax = tmax;
                                 emit();
                               },
                               shadow, surf_opts);
                };
              }
              shadows.drain(cuts, gdpt_base_shadow, [&](const auto &task) {
                resolve_base_shadow(scene, params, task, primal, nee, sss_nee, rc_vis, deeper,
                                    base_deeper, stride, rc, residency);
              });
            }, gdpt_base_closest, runtime_extra);
      }
      $else {
        const UInt num_shift = num_base * kGdptNeighborCount;
        $if(lane >= num_shift) { $return(); };
        Var<GdptShiftWalkGpu> walk{};
        Float next_tmax = bidir::kInfDist;
        scheduler::record_subpath_walk(
            cuts, 0u, stride,
            [&](const auto &emit) {
              start_shift(params, cam, p_off, p_cnt, sample_first, lane, num_base,
                          [&](const auto &start) { walk = start; emit(); });
            },
            [&] {
              return bidir::intersect_closest_task(
                  scene, bidir::walk_ray(walk, walk.history, next_tmax), residency);
            },
            [&](UInt depth, const auto &hit, const auto &emit, const auto &emit_same) {
              scheduler::LaneTasks shadows{gradient_shadows, lane, num_shift, Shape::shift_slots(has_sss)};
              const auto shadow = [&](const auto &item) { shadows.append(item); };
              const auto advance = [&](const auto &next, Float tmax) {
                walk = next;
                next_tmax = tmax;
                emit();
              };
              const auto advance_same = [&](const auto &next, Float tmax) {
                walk = next;
                next_tmax = tmax;
                emit_same();
              };
              Bool pending = false;
              Bool reconnect = false;
              step_shift(scene, proj, light_meta, params, recs, nee, sss_nee, rc, rc_vis,
                         base_deeper, gx, gy, walk, hit, lane, depth, stride, max_d,
                         tau_r, d_min, has_sss, advance, advance_same, shadow,
                         [&](const auto &item) { scatter.write(lane, item); pending = true; },
                         [&](const auto &item) { connections.write(lane, item); reconnect = true; },
                         shift_surf_opts);
              if (has_sss) {
                $if(pending) {
                  maybe_suspend(cuts, gdpt_shift_subsurface);
                  scatter_shift(scene, proj, light_meta, params, recs, nee, sss_nee, rc, rc_vis,
                                base_deeper, gx, gy, scatter.read(lane), stride, advance, shadow,
                                shift_surf_opts);
                };
              }
              shadows.drain(cuts, gdpt_shift_shadow, [&](const auto &task) {
                resolve_shift_shadow(scene, params, task, gx, gy, residency);
              });
              $if(reconnect) {
                maybe_suspend(cuts, gdpt_reconnect_visibility);
                Bool visible = false;
                check_reconnection(scene, connections.read(lane), rc, rc_vis, base_deeper,
                                   gx, gy, [&] { visible = true; }, residency);
                $if(visible) {
                  maybe_suspend(cuts, gdpt_reconnect_surface);
                  evaluate_reconnection(scene, proj, params, connections.read(lane), rc,
                                        rc_vis, deeper, base_deeper, gx, gy, tau_r,
                                        shift_surf_opts);
                };
              };
            }, gdpt_shift_closest, runtime_extra);
      };
    };
  }, {gdpt_base_closest, gdpt_shift_closest});
}

} // namespace psycles::render::detail::gdpt
