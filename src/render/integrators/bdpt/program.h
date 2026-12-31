#pragma once

#include "../transport/bidir/visibility.h"

#include "walk.h"
#include "buffers.h"
#include "../transport/bidir/connections.h"
#include "../transport/bidir/residency.h"
#include "../../schedule/coro/tasks.h"
#include "../../schedule/coro/subpath_program.h"
#include "../../schedule/coro/subpath_walk.h"
#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/sugar.h>

namespace psycles::render::detail::bdpt {

using WalkProgram = scheduler::SubpathProgram<
    Buffer<BidirVertexGpu>, Buffer<BidirVertexGpu>,
    Buffer<float>, Buffer<float>, Buffer<float>,
    RenderKernelParameters, BidirCameraParams,
    luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint>;

inline auto record_paths(const std::shared_ptr<SceneData> &scene, CameraProjection proj,
                         const BidirLightMeta &light_meta, const scene::IntegratorConfig &config,
                         BidirSurfaceContextOptions surf_opts) {
  return [scene, proj, light_meta, config, surf_opts](
             PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
    return [scene, proj, light_meta = light_meta.with_residency(residency),
            config, surf_opts = surf_opts.with_residency(residency), cuts, residency](
               BufferVar<BidirVertexGpu> cam_verts, BufferVar<BidirVertexGpu> light_verts,
               BufferFloat cam_transparency, BufferFloat cam_rgb, BufferFloat splat_rgb,
               Var<RenderKernelParameters> params, Var<BidirCameraParams> cam,
               UInt p_off, UInt p_cnt, UInt sample_first, UInt num_lanes, UInt max_v) noexcept {
      const UInt lane = dispatch_x();
      $if(lane >= num_lanes) { $return(); };
      const bool record_primary = config.bdpt_debug_s <= 0 &&
                                  (config.bdpt_debug_t < 0 || config.bdpt_debug_t == 2);

      // The two paths use separate full-raster random streams. The connection
      // strategy at s = 1 continues the final light state in increasing t.
      const auto walk = [&]<bool FromLight>(UInt index, UInt &count,
                                            UInt2 *stream = nullptr) noexcept {
        Var<BdptWalkStateGpu> state{};
        const auto &media = surf_opts.media;
        std::optional<MediumTrack> track;
        if (media) { track.emplace(media->stack_size()); }
        const Walk path{scene, proj, light_meta, FromLight ? light_verts : cam_verts, count,
                        FromLight ? nullptr : &cam_transparency, state, params, cam, index,
                        num_lanes, max_v, FromLight ? nullptr : &cam_rgb, record_primary,
                        surf_opts, track ? &*track : nullptr};
        const UInt extra =
            (scene->may_have_transparent_surfaces() || bidir::bidir_scene_may_have_ray_portal(*scene))
                ? (params.transparent_max_bounces + 8u)
                : UInt{0u};
        scheduler::record_subpath_walk(
            cuts, 1u, max_v,
            [&](const auto &emit) noexcept {
              if constexpr (FromLight) {
                path.start_light(p_off, p_cnt, sample_first, emit);
              } else {
                path.start_camera(p_off, p_cnt, sample_first, emit);
              }
            },
            [&] {
              Float t_max = Float{bidir::kInfDist};
              if (!FromLight && surf_opts.ambient_occlusion_bounce_approximation) {
                const bidir::SurfaceHistory hist{state.history};
                const Bool ao = bidir::bidir_is_ao_bounce(hist, params);
                t_max = bidir::bidir_ao_ray_tmax(scene, params, ao, state.mis_origin_obj);
              }
              return intersect_closest_task(scene, walk_ray(state, t_max), residency);
            },
            [&](UInt depth, const Var<SubpathHit> &hit,
                const auto &emit, const auto &same) noexcept {
              if constexpr (FromLight) {
                path.step_light(depth, hit, emit, same);
              } else {
                path.step_camera(depth, hit, emit, same);
              }
            },
            FromLight ? path_transition::intersect_light_subpath
                      : path_transition::intersect_camera_subpath,
            extra);
        if constexpr (FromLight) { *stream = make_uint2(state.rng_state, state.rng_inc); }
      };
      UInt cam_count = 0u;
      UInt light_count = 0u;
      UInt2 light_stream = make_uint2(0u);
      Callable<void(luisa::uint, luisa::uint &)> camera_path = [&](UInt i, UInt &n) {
        walk.template operator()<false>(i, n);
      };
      Callable<void(luisa::uint, luisa::uint &, luisa::uint2 &)> light_path =
          [&](UInt i, UInt &n, UInt2 &stream) {
            walk.template operator()<true>(i, n, &stream);
          };
      scheduler::await_tasks(cuts, [&](auto &&task) noexcept {
        task("camera_path", [&] { camera_path(lane, cam_count); });
        task("light_path", [&] { light_path(lane, light_count, light_stream); });
      });

      // The join above publishes both vertex counts and the final light RNG.
      const bool allow_signed = bidir_scene_may_have_ray_portal(*scene);
      const bool debug = config.bdpt_debug_s >= 0 || config.bdpt_debug_t >= 0;
      const UInt pix = p_off + lane % p_cnt;
      const UInt sample_id = sample_first + lane / p_cnt;
      const UInt raster = sensors::full_raster_pixel(params, pix);
      const StridedVertices camera{cam_verts, lane, num_lanes};
      const StridedVertices light{light_verts, lane, num_lanes};
      BidirSurfaceContext surface{scene, params, proj, surf_opts.without_lod_telemetry()};
      const ConnectionRecorder<StridedVertices, true> connect{
          scene, surface, light_meta, params, cam, camera, light, !debug, {raster, sample_id}};
      samplers::pcg::Stream lrng{};
      lrng.state = light_stream.x;
      lrng.inc = light_stream.y;

      Callable<luisa::float3(VisibilityRay, luisa::float3, luisa::uint)> visibility =
          [&](Var<VisibilityRay> ray, Float3 rgb, UInt depth) {
            maybe_suspend(cuts, path_transition::intersect_shadow);
            return resolve_visibility(scene, params, ray, rgb, depth, surf_opts,
                                        connect.address);
          };
      const auto submit = [&](const ConnectionSegment &edge, const Contribution &value,
                              const UInt &target, bool splat) {
        record_visibility(edge, value, allow_signed, [&](const auto &ray, Float3 rgb, UInt depth) {
          scheduler::await_task(cuts, "visibility", [&] {
            const Float3 result = visibility(ray, rgb, depth);
            atomic_splat_rgb(splat ? splat_rgb : cam_rgb, target, result, allow_signed);
          });
        });
      };
      const UInt limit = min(max_v, params.max_bounces + 2u);
      const UInt light_limit = connection_limit(light_meta, light_count);
      const auto first = [](int user, unsigned minimum) {
        return user < 0 ? minimum : std::max(minimum, static_cast<unsigned>(user));
      };
      const auto last = [](int user, const UInt &hi) -> UInt {
        if (user < 0) { return hi; }
        return min(hi, static_cast<unsigned>(user));
      };
      const auto select_s = config.bdpt_debug_s;
      const auto select_t = config.bdpt_debug_t;
      if (select_t < 0 || select_t == 1) {
        $if(cam_count != 0u) {
          UInt s = first(select_s, 2u);
          const UInt end = last(select_s, min(limit - 1u, light_limit));
          $while(s <= end) {
            auto rng = camera_connect_rng(params.seed, raster, sample_id, s);
            connect.camera(s, rng, [&](const ConnectionSegment &edge, const Contribution &value,
                                       const auto &sensor) {
              const UInt target = sensor.py * cam.window_w + sensor.px;
              submit(edge, value, target, true);
            });
            s += 1u;
          };
        };
      }
      UInt t = first(select_t, 2u);
      const UInt t_last = last(select_t, min(cam_count, limit));
      $while(t <= t_last) {
        const auto pt = camera[t - 1u];
        if (select_s < 0 || select_s == 0) {
          connect.emission(pt, t, [&](const Contribution &c) {
            atomic_splat_rgb(cam_rgb, pix, c.resolve(params, allow_signed), allow_signed);
          });
        }
        const UInt s_end = last(select_s, min(light_limit, limit - t));
        $if((s_end >= 1u) & (unpack_type(pt.packed_type_flags) == kVertSurface) &
            !has_flag(pt, kFlagDelta)) {
          const auto prior = camera[t - 2u];
          const Float3 wi = safe_normalize(prior.p - pt.p);
          if (select_s < 0 || select_s == 1) {
            connect.light(pt, prior, wi, t, lrng,
                          [&](const ConnectionSegment &edge, const Contribution &value, const auto &) {
                            submit(edge, value, pix, false);
                          });
          }
          const UInt s_begin = first(select_s, 2u);
          $if(s_begin <= s_end) {
            connect.surfaces_range<Shape::vertex_limit>(
                pt, prior, wi, s_begin, s_end, t,
                [&](const ConnectionSegment &edge, const Contribution &value) {
                  submit(edge, value, pix, false);
                });
          };
        };
        t += 1u;
      };
    };
  };
}

} // namespace psycles::render::detail::bdpt
