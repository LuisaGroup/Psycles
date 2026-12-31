// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../transport/bidir/visibility.h"

#include "walk.h"
#include "../transport/mlt/metropolis.h"
#include "../transport/bidir/connections.h"
#include "../transport/bidir/residency.h"
#include "../../schedule/coro/subpath_walk.h"
#include "../../schedule/coro/tasks.h"

namespace psycles::render::detail::mmlt {

using WalkProgram = scheduler::SubpathProgram<
    Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>, Buffer<luisa::uint>, Buffer<luisa::uint>,
    Buffer<BidirVertexGpu>, Buffer<BidirVertexGpu>, Buffer<float>, Buffer<float>,
    RenderKernelParameters, BidirCameraParams, luisa::uint, luisa::uint, luisa::uint,
    luisa::uint, luisa::uint, luisa::uint, luisa::uint, float>;

inline void compile_walks(WalkProgram &program, const PathKernelExecutorConfig &execution,
                          const std::shared_ptr<SceneData> &scene,
                          CameraProjection proj, const BidirLightMeta &lights,
                          const scene::IntegratorConfig &config,
                          BidirSurfaceContextOptions surf_opts) {
  const float probability = std::clamp(config.mlt_large_step_prob, 0.0f, 1.0f);
  const float sigma = std::max(config.mlt_sigma, 1.0e-5f);
  bidir::compile_staged_subpath(
      program, scene, execution, "mmlt_subpaths",
      [scene, proj, lights, probability, sigma, surf_opts](
          PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
        return [scene, proj, lights = lights.with_residency(residency), probability, sigma,
                surf_opts = surf_opts.with_residency(residency), cuts, residency](
               BufferVar<PrimarySampleGpu> pss, BufferVar<MmltChainStateGpu> chains,
               BufferUInt seeds, BufferUInt depths, BufferVar<BidirVertexGpu> cam_verts,
               BufferVar<BidirVertexGpu> light_verts, BufferFloat boot_weights, BufferFloat splat,
               Var<RenderKernelParameters> params, Var<BidirCameraParams> cam,
               UInt lanes, UInt phase, UInt offset, UInt batch_seed, UInt max_verts,
               UInt num_depths, UInt steps, Float normalization) noexcept {
      const UInt lane = dispatch_x();
      $if(lane >= lanes) { $return(); };
      const Bool is_replay = phase != mlt::Range::mutate;
      const Bool write_pss = phase != mlt::Range::bootstrap;
      const bool allow_signed = bidir_scene_may_have_ray_portal(*scene);
      UInt step = 0u;
      $while(step < steps) {
        const UInt sample_iter = select(offset + step, 0u, is_replay);
        const auto walk = [&]<bool Camera>(UInt index, UInt &count,
                                           Var<MediumTerms> *terms = nullptr) noexcept {
          std::optional<MediumTrack> track;
          if (surf_opts.media) { track.emplace(surf_opts.media->stack_size()); }
          Var<MmltWalkStateGpu> state{};
          const Walk path{pss, chains, Camera ? cam_verts : light_verts, count, state,
                          index, lanes, sigma, surf_opts, track ? &*track : nullptr, terms};
          const UInt extra =
              (scene->may_have_transparent_surfaces() || bidir_scene_may_have_ray_portal(*scene))
                  ? (params.transparent_max_bounces + 8u)
                  : UInt{0u};
          scheduler::record_subpath_walk(
              cuts, 1u, max_verts,
              [&](const auto &emit) noexcept {
                if constexpr (Camera) {
                  path.start_camera(seeds, depths, params, cam, max_verts, probability,
                                    phase, offset, batch_seed, sample_iter, emit);
                } else {
                  path.start_light(scene, lights, params, seeds, max_verts, phase,
                                   offset, batch_seed, sample_iter, emit);
                }
              },
              [&] {
                Float t_max = Float{bidir::kInfDist};
                if (Camera && surf_opts.ambient_occlusion_bounce_approximation) {
                  const bidir::SurfaceHistory hist{state.history};
                  t_max = bidir::bidir_ao_ray_tmax(
                      scene, params, bidir::bidir_is_ao_bounce(hist, params), state.mis_origin_obj);
                }
                return intersect_closest_task(scene, walk_ray(state, t_max), residency);
              },
              [&](UInt depth, const Var<SubpathHit> &hit,
                  const auto &emit, const auto &same) noexcept {
                path.shade(Camera, scene, proj, lights, params, cam, depth,
                           is_replay, write_pss, hit, emit, same);
              },
              path_transition::intersect_closest, extra);
        };
        Callable<void(luisa::uint, luisa::uint &)> light_path = [&](UInt i, UInt &n) {
          walk.template operator()<false>(i, n);
        };
        UInt cam_count = 0u;
        UInt light_count = 0u;
        const auto launch = [&](auto &&camera_path) {
          // Bootstrap replays independent primary dimensions without touching
          // chain state. A mutation consumes the camera's strategy and RNG state.
          $if(write_pss) {
            camera_path(lane, cam_count);
            light_path(lane, light_count);
          }
          $else {
            scheduler::await_tasks(cuts, [&](auto &&task) noexcept {
              task("camera_path", [&] { camera_path(lane, cam_count); });
              task("light_path", [&] { light_path(lane, light_count); });
            });
          };
        };
        // Bootstrap evaluates several path lengths in one walk. Emission
        // between vertices belongs only to the camera strategy at that depth.
        std::optional<Var<MediumTerms>> terms;
        if (surf_opts.media) {
          terms.emplace();
          Callable<void(luisa::uint, luisa::uint &, MediumTerms &)> camera_path =
              [&](UInt i, UInt &n, Var<MediumTerms> &values) {
            for (auto d = 0u; d < kMaxSubpathVerts; ++d) { values[d] = make_float3(0.f); }
            walk.template operator()<true>(i, n, &values);
          };
          launch([&](const UInt &i, UInt &n) { camera_path(i, n, *terms); });
        } else {
          Callable<void(luisa::uint, luisa::uint &)> camera_path = [&](UInt i, UInt &n) {
            walk.template operator()<true>(i, n);
          };
          launch(camera_path);
        }

        const StridedVertices camera{cam_verts, lane, lanes};
        const StridedVertices light{light_verts, lane, lanes};
        const UInt light_limit = connection_limit(lights, light_count);
        BidirSurfaceContext surface{scene, params, proj, surf_opts.without_lod_telemetry()};
        Var<MmltChainStateGpu> chain{};
        const ConnectionRecorder<StridedVertices, true> connect{
            scene, surface, lights, params, cam, camera, light, true, {chain.replay_seed, sample_iter}};
        Callable<luisa::float3(VisibilityRay, luisa::float3, luisa::uint)> visibility =
            [&](Var<VisibilityRay> ray, Float3 rgb, UInt depth) {
              maybe_suspend(cuts, path_transition::intersect_shadow);
              return resolve_visibility(scene, params, ray, rgb, depth, surf_opts,
                                          connect.address);
            };
        Float strategy = 0.f;
        $if(write_pss) {
          chain = chains.read(lane);
        }
        $else {
          chain.replay_seed = mlt_boot_seed(batch_seed, offset + lane);
          MltReplayStreamAdapter primary{chain.replay_seed, 0u, kMMLTStreams, 0u};
          (void)primary.next_float();
          (void)primary.next_float();
          strategy = primary.next_float();
        };
        UInt d = 0u;
        const UInt count = select(num_depths, 1u, write_pss);
        $while(d < count) {
          const UInt strategies = mlt_mmlt_num_strategies(d);
          const UInt s_boot = min(cast<luisa::uint>(strategy * cast<float>(strategies)), strategies - 1u);
          const UInt s = select(s_boot, chain.strat_s, write_pss);
          const UInt t = select(d + 2u - s_boot, chain.strat_t, write_pss);
          Float3 value = make_float3(0.f);
          $if((write_pss | (d <= params.max_bounces)) & (t <= cam_count) & (s <= light_limit)) {
            samplers::pcg::Stream rng{};
            rng.state = chain.rng_state;
            rng.inc = ((lane + 1u) << 1u) | 1u;
            PssSamplerDsl sampler{pss, lane, lanes, chain.current_iter, chain.last_large_iter,
                                  chain.max_used_dim, chain.large_step != 0u, is_replay,
                                  chain.replay_seed, &rng, sigma};
            UInt cursor = 0u;
            MltWalkStream connection{sampler, write_pss, cursor, 3u, kMMLTStreams};
            const auto submit = [&](const ConnectionSegment &edge, const Contribution &c) {
              record_visibility(edge, c, allow_signed, [&](const auto &ray, Float3 rgb, UInt depth) {
                scheduler::await_task(cuts, "visibility", [&] {
                  value = visibility(ray, rgb, depth);
                });
              });
            };
            $if((t == 1u) & (s >= 2u)) {
              connect.camera(s, connection, [&](const ConnectionSegment &edge, const Contribution &c,
                                                const auto &sensor) {
                $if(!is_zero_radiance(c.rgb, allow_signed)) {
                  chain.prop_px = sensor.px;
                  chain.prop_py = sensor.py;
                  submit(edge, c);
                };
              });
            }
            $elif(t >= 2u) {
              const auto pt = camera[t - 1u];
              $if(s == 0u) {
                connect.emission(pt, t, [&](const Contribution &c) {
                  value = c.resolve(params, allow_signed);
                });
              }
              $elif((unpack_type(pt.packed_type_flags) == kVertSurface) & !has_flag(pt, kFlagDelta)) {
                const auto prior = camera[t - 2u];
                const Float3 wi = safe_normalize(prior.p - pt.p);
                $if(s == 1u) {
                  connect.light(pt, prior, wi, t, connection,
                                [&](const ConnectionSegment &edge, const Contribution &c, const auto &) {
                                  submit(edge, c);
                                });
                }
                $else {
                  connect.surfaces(pt, prior, wi, s, t, submit);
                };
              };
            };
            $if(write_pss) {
              chain.rng_state = rng.state;
              chain.max_used_dim = sampler.max_used_dim;
              chains.write(lane, chain);
            };
          };
          if (terms) {
            // A black or absent background does not produce a terminal vertex.
            // The preceding segment may nevertheless have emitted light.
            $if((s == 0u) & (t >= 2u) & (t <= kMaxSubpathVerts) &
                (t <= cam_count + 1u) & (t <= params.max_bounces + 2u)) {
              value += (*terms)[t - 1u];
            };
          }
          $if(write_pss) {
            finish_proposal(splat, pss, chains, cam, lane, lanes, phase, normalization,
                            value, sigma, allow_signed, [](const auto &state, const Float3 &raw) {
                              return raw * cast<float>(mlt_mmlt_num_strategies(state.depth));
                            });
          }
          $else {
            const Float weight = max(0.f, luminance(allow_signed ? abs(value) : value)) *
                                 cast<float>(strategies);
            boot_weights.write((offset + lane) * num_depths + d,
                               select(0.f, weight, !isnan(weight) & !isinf(weight)));
          };
          d += 1u;
        };
        step += 1u;
      };
    };
  });
}

} // namespace psycles::render::detail::mmlt
