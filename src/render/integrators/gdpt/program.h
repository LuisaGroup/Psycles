// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "base.h"
#include "shift.h"
#include "buffers.h"
#include "../transport/bidir/residency.h"
#include "../../schedule/coro/subpath_program.h"
#include "../../schedule/coro/subpath_walk.h"
#include "../../schedule/coro/tasks.h"

#include <array>

namespace psycles::render::detail::gdpt {

// The parent publishes a replay prefix, then four independent shifts return
// their gradients. The global reconstruction runs after the dispatch drains.
using WalkProgram = scheduler::SubpathProgram<
    Buffer<float>, Buffer<float>, Buffer<float>,
    Buffer<GdptBaseBounceRecGpu>, Buffer<float>, Buffer<float>,
    Buffer<GdptReconnectRecGpu>, Buffer<luisa::uint>, Buffer<float>, Buffer<float>,
    RenderKernelParameters, bidir::BidirCameraParams,
    luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint, float, float>;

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
               BufferFloat primal, BufferFloat gradients, BufferFloat transparency,
               BufferVar<GdptBaseBounceRecGpu> recs,
               BufferFloat nee, BufferFloat sss_nee,
               BufferVar<GdptReconnectRecGpu> rc, BufferUInt rc_vis,
               BufferFloat deeper, BufferFloat base_deeper,
               Var<RenderKernelParameters> params, Var<bidir::BidirCameraParams> cam,
               UInt p_off, UInt p_cnt, UInt sample_first, UInt num_base,
               UInt max_d, Float tau_r, Float d_min) noexcept {

          const UInt base = dispatch_x();
          $if(base >= num_base) { $return(); };
          const UInt stride = max_d + 1u;
          // The four shifts replay the same incident sample as the base path.
          const auto edge_address = [&]() -> bidir::EdgeAddress {
            if (!surf_opts.media) { return {0u, 0u}; }
            return {sensors::full_raster_pixel(params, p_off + base % p_cnt),
                    sample_first + base / p_cnt};
          };
          const UInt runtime_extra =
              (bidir::bidir_scene_may_have_transparent_surface(*scene) ||
               bidir::bidir_scene_may_have_ray_portal(*scene))
                  ? params.transparent_max_bounces + 16u
                  : UInt{0u};

          Callable<luisa::float3(GdptBaseShadowItemGpu)> direct =
              [&](Var<GdptBaseShadowItemGpu> segment) {
                maybe_suspend(cuts, gdpt_base_shadow);
                return resolve_base_shadow(scene, params, segment, primal, nee, sss_nee,
                                           rc_vis, deeper, base_deeper, stride, surf_opts, edge_address());
              };
          gdpt_write_rgb3(primal, base, make_float3(0.0f));
          transparency.write(base, 0.0f);
          rc_vis.write(base, 0u);
          gdpt_write_rgb3(deeper, base, make_float3(0.0f));
          gdpt_write_rgb3(base_deeper, base, make_float3(0.0f));
          std::optional<MediumTrack> base_track;
          if (surf_opts.media) { base_track.emplace(surf_opts.media->stack_size()); }
          Var<GdptBaseWalkGpu> camera{};
          Float t_max = bidir::kInfDist;
          scheduler::record_subpath_walk(
              cuts, 0u, stride,
              [&](const auto &emit) {
                start_base(params, cam, p_off, p_cnt, sample_first, recs, rc, transparency,
                           base, stride,
                           [&](UInt slot) {
                             gdpt_write_rgb3(nee, slot, make_float3(0.0f));
                             if (has_sss) { gdpt_write_rgb3(sss_nee, slot, make_float3(0.0f)); }
                           },
                           [&](const auto &start) { camera = start; emit(); });
              },
              [&] {
                return bidir::intersect_closest_task(
                    scene, bidir::walk_ray(camera, t_max), residency);
              },
              [&](UInt depth, const auto &hit, const auto &emit, const auto &emit_same) {
                auto shadow = [&](const auto &segment) { return direct(segment); };
                step_base(
                    scene, proj, light_meta, params, recs, rc, deeper, base_deeper,
                    primal, transparency, camera, hit, base, depth, stride, max_d,
                    tau_r, d_min, has_sss,
                    [&](const auto &, Float limit) { t_max = limit; emit(); },
                    [&](const auto &, Float limit) { t_max = limit; emit_same(); },
                    shadow,
                    [&](const auto &entry) {
                      maybe_suspend(cuts, gdpt_base_subsurface);
                      scatter_base(scene, proj, light_meta, params, entry,
                                   [&](const auto &next, Float limit) {
                                     camera = next;
                                     t_max = limit;
                                     emit();
                                   },
                                   shadow, surf_opts);
                    },
                    base_track ? &*base_track : nullptr, sample_first + base / p_cnt, surf_opts);
              },
              gdpt_base_closest, runtime_extra);

          // The base prefix, reconnect record and NEE visibility are complete.
          // Siblings can read them in parallel. Each returns one private edge.
          Callable<void(GdptGradShadowItemGpu, luisa::float3 &)> gradient_shadow =
              [&](Var<GdptGradShadowItemGpu> segment, Float3 &sum) {
                maybe_suspend(cuts, gdpt_shift_shadow);
                resolve_shift_shadow(scene, params, segment, sum, shift_surf_opts, edge_address());
              };
          Callable<void(luisa::uint, luisa::float3 &)> shift_path =
              [&](UInt direction, Float3 &edge) {
                std::optional<MediumTrack> shift_track;
                std::optional<Float3> pending;
                if (shift_surf_opts.media) {
                  shift_track.emplace(shift_surf_opts.media->stack_size());
                  pending.emplace(make_float3(0.0f));
                }
                Var<GdptShiftWalkGpu> walk{};
                Float next_tmax = bidir::kInfDist;
                Float3 gradient = make_float3(0.0f);
                scheduler::record_subpath_walk(
                    cuts, 0u, stride,
                    [&](const auto &emit) {
                      start_shift(params, cam, p_off, p_cnt, sample_first, base, direction,
                                  [&](const auto &start) {
                                    walk = start;
                                    emit();
                                  });
                    },
                    [&] {
                      return bidir::intersect_closest_task(
                          scene, bidir::walk_ray(walk, next_tmax), residency);
                    },
                    [&](UInt depth, const auto &hit, const auto &emit, const auto &emit_same) {
                      const auto advance = [&](const auto &next, Float limit) {
                        walk = next;
                        next_tmax = limit;
                        emit();
                      };
                      const auto advance_same = [&](const auto &next, Float limit) {
                        walk = next;
                        next_tmax = limit;
                        emit_same();
                      };
                      const auto shadow = [&](const auto &segment) { gradient_shadow(segment, gradient); };
                      step_shift(
                          scene, proj, light_meta, params, recs, nee, sss_nee, rc, rc_vis,
                          base_deeper, gradient, walk, hit, depth, stride, max_d,
                          tau_r, d_min, has_sss, advance, advance_same, shadow,
                          [&](const auto &entry) {
                            maybe_suspend(cuts, gdpt_shift_subsurface);
                            scatter_shift(scene, proj, light_meta, params, recs, nee, sss_nee,
                                          rc, rc_vis, base_deeper, gradient, entry, stride,
                                          advance, shadow, shift_surf_opts);
                          },
                          [&](auto &segment, const auto &history) {
                            maybe_suspend(cuts, gdpt_reconnect_visibility);
                            check_reconnection(scene, params, segment, history, rc, rc_vis,
                                               base_deeper, gradient, [&] {
                              maybe_suspend(cuts, gdpt_reconnect_surface);
                              evaluate_reconnection(scene, proj, params, segment, rc, rc_vis, deeper,
                                                    base_deeper, gradient, tau_r, shift_surf_opts);
                            }, shift_surf_opts, edge_address());
                          },
                          shift_track ? &*shift_track : nullptr, sample_first + base / p_cnt,
                          pending ? &*pending : nullptr, shift_surf_opts);
                    },
                    gdpt_shift_closest, runtime_extra);
                // Invalidating the complete directional sample preserves the
                // estimator when two signed terms cancel or overflow.
                edge = select(make_float3(0.0f), gradient, bidir::is_finite3(gradient));
              };

          std::array<Float3, kGdptNeighborCount> edges{};
          scheduler::await_tasks(cuts, [&](auto &&task) {
            for (auto i = 0u; i < kGdptNeighborCount; ++i) {
              task(luisa::format("shift_{}", i), [&, i] {
                shift_path(i, edges[i]);
              });
            }
          });
          for (auto i = 0u; i < kGdptNeighborCount; ++i) {
            gdpt_write_rgb3(gradients, base * kGdptNeighborCount + i, edges[i]);
          }
        };
      }, {gdpt_base_closest});
}

} // namespace psycles::render::detail::gdpt
