#pragma once

#include "../transport/bidir/visibility.h"

#include "walk.h"
#include "../transport/mlt/metropolis.h"
#include "../transport/bidir/residency.h"
#include "../../schedule/coro/tasks.h"
#include "../../schedule/coro/subpath_program.h"
#include "../../schedule/coro/subpath_walk.h"

namespace psycles::render::detail::pssmlt {

using WalkProgram = scheduler::SubpathProgram<
    Buffer<PrimarySampleGpu>, Buffer<PssmltChainStateGpu>, Buffer<luisa::uint>,
    Buffer<float>, Buffer<float>, RenderKernelParameters, BidirCameraParams,
    luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint, float>;

inline void compile_walk(WalkProgram &program, const PathKernelExecutorConfig &execution,
                         const std::shared_ptr<SceneData> &scene,
                         CameraProjection proj, const BidirLightMeta &lights,
                         const scene::IntegratorConfig &config,
                         BidirSurfaceContextOptions surf_opts = {}) {
  const float probability = std::clamp(config.mlt_large_step_prob, 0.0f, 1.0f);
  const float sigma = std::max(config.mlt_sigma, 1.0e-5f);
  bidir::compile_staged_subpath(
      program, scene, execution, "pssmlt_subpath",
      [scene, proj, lights, probability, sigma, surf_opts](
          PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
        return [scene, proj, lights = lights.with_residency(residency), probability, sigma,
                surf_opts = surf_opts.with_residency(residency), cuts, residency](
               BufferVar<PrimarySampleGpu> pss, BufferVar<PssmltChainStateGpu> chains,
               BufferUInt seeds, BufferFloat boot_weights, BufferFloat splat,
               Var<RenderKernelParameters> params, Var<BidirCameraParams> camera,
               UInt count, UInt phase, UInt offset, UInt batch_seed,
               UInt max_depth, UInt steps, Float normalization) noexcept {
      const UInt lane = dispatch_x();
      $if(lane >= count) { $return(); };
      const Bool is_replay = phase != mlt::Range::mutate;
      const Bool write_pss = phase != mlt::Range::bootstrap;
      UInt step = 0u;
      $while(step < steps) {
        const UInt sample_iter = select(offset + step, 0u, is_replay);
        Float3 radiance = make_float3(0.f);
        Var<PssmltWalkStateGpu> ws{};
        std::optional<MediumTrack> track;
        if (surf_opts.media) { track.emplace(surf_opts.media->stack_size()); }
        const Walk path{pss, chains, ws, radiance, lane, count, sigma, surf_opts,
                        track ? &*track : nullptr};
        const bool allow_signed = scene && bidir::bidir_scene_may_have_ray_portal(*scene);
        const UInt ao_max_extra =
            (scene->may_have_transparent_surfaces() || bidir::bidir_scene_may_have_ray_portal(*scene))
                ? (params.transparent_max_bounces + 8u)
                : UInt{0u};
        Callable<luisa::float3(VisibilityRay, luisa::float3, luisa::uint)> visibility =
            [&](Var<VisibilityRay> ray, Float3 rgb, UInt depth) {
              maybe_suspend(cuts, path_transition::intersect_shadow);
              return resolve_visibility(scene, params, ray, rgb, depth, surf_opts,
                                          {ws.replay_seed, sample_iter});
            };
        // A proposal can only be accepted after every visible contribution
        // has been committed. The task never reads the chain or advances its RNG.
        const auto direct = [&](const auto &ray, Float3 rgb, UInt depth) {
          scheduler::await_task(cuts, "visibility", [&] {
            const Float3 value = visibility(ray, rgb, depth);
            radiance += sanitize_radiance(value, allow_signed);
          });
        };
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
              return intersect_closest_task(scene, walk_ray(ws, t_max), residency);
            },
            [&](UInt depth, const Var<SubpathHit> &hit,
                const auto &emit, const auto &emit_same) noexcept {
              path.shade(scene, proj, lights, params, depth, max_depth, is_replay,
                         write_pss, hit, emit, emit_same, cuts, direct);
            },
            path_transition::intersect_closest, ao_max_extra);
        $if(write_pss) {
          finish_proposal(splat, pss, chains, camera, lane, count, phase, normalization,
                          radiance, sigma, allow_signed, [](const auto &, const Float3 &raw) { return raw; });
        }
        $else {
          const Float w = max(0.f, luminance(allow_signed ? abs(radiance) : radiance));
          boot_weights.write(offset + lane, select(0.f, w, !isnan(w) & !isinf(w)));
        };
        step += 1u;
      };
    };
  });
}

} // namespace psycles::render::detail::pssmlt
