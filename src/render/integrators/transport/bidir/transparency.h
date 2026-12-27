#pragma once

#include "common.h"
#include "history.h"
#include "light.h"
#include "residency.h"
#include "surface.h"
#include "traversal.h"
#include "../../../schedule/coro/coro_transitions.h"
#include "../../../schedule/executor.h"
#include "../../../samplers/pcg.h"
#include "../../../sensors/pixel_index.h"

#include <psycles/platform/device_execution.h>
#include <psycles/render/sensors/filter_sampling.h>

#include <algorithm>
#include <memory>
#include <optional>

namespace psycles::render::detail::bidir {

// Computes per-sample camera background transparency into film.combined.w
// matching Cycles' `1 - c.w / count` convention without perturbing RGB or
// sample_count. Skips GPU work completely on opaque full-frame renders.
class BidirTransparencyPass {
public:
  BidirTransparencyPass() = default;

  void prepare(const std::shared_ptr<SceneData> &scene,
               CameraProjection projection,
               const BidirLightMeta &light_meta,
               const PathKernelExecutorConfig &exec_cfg,
               bool needed = true) {
    if (!needed) {
      return;
    }
    ensure_compiled(scene, projection, light_meta, exec_cfg);
  }

  void prepare(const std::shared_ptr<SceneData> &scene,
               CameraProjection projection,
               const BidirLightMeta &light_meta,
               bool enable_shader_cache,
               bool needed = true) {
    PathKernelExecutorConfig cfg{};
    cfg.scheduler = PathScheduler::megakernel;
    cfg.shader_option.enable_cache = enable_shader_cache;
    prepare(scene, projection, light_meta, cfg, needed);
  }

  void accumulate(Stream &stream,
                  const std::shared_ptr<SceneData> &scene,
                  CameraProjection projection,
                  const BidirLightMeta &light_meta,
                  const PathKernelDispatch &dispatch,
                  const BidirCameraParams &cam_params,
                  const PathKernelExecutorConfig &exec_cfg) {
    const bool transparent_bg = dispatch.parameters.transparent_background != 0u;
    const bool window_outside =
        (cam_params.window_x + cam_params.window_w > cam_params.full_width) ||
        (cam_params.window_y + cam_params.window_h > cam_params.full_height);
    const bool may_holdout = bidir_scene_may_have_holdout(*scene);
    if (!transparent_bg && !window_outside && !may_holdout) {
      return;
    }

    ensure_compiled(scene, projection, light_meta, exec_cfg);
    const std::uint32_t pixel_count = std::max(dispatch.pixel_count, 1u);
    const std::uint32_t total_samples = std::max(dispatch.samples, 1u);
    const std::uint32_t max_bounces =
        std::min(dispatch.parameters.max_bounces, kMaxSubpathVerts);
    const std::uint32_t has_filter = dispatch.has_pixel_filter() ? 1u : 0u;
    _kernel->dispatch(stream, pixel_count, dispatch.combined, dispatch.filter_table, has_filter,
                      dispatch.parameters, cam_params, pixel_count,
                      dispatch.sample_first, total_samples, max_bounces);
  }

  void accumulate(Stream &stream,
                  const std::shared_ptr<SceneData> &scene,
                  CameraProjection projection,
                  const BidirLightMeta &light_meta,
                  const PathKernelDispatch &dispatch,
                  const BidirCameraParams &cam_params,
                  bool enable_shader_cache) {
    PathKernelExecutorConfig cfg{};
    cfg.scheduler = PathScheduler::megakernel;
    cfg.shader_option.enable_cache = enable_shader_cache;
    accumulate(stream, scene, projection, light_meta, dispatch, cam_params, cfg);
  }

  [[nodiscard]] bool is_compiled() const noexcept { return _kernel.has_value(); }
  [[nodiscard]] scheduler::ReplayStages bound_residency() const noexcept {
    return _kernel ? _kernel->bound_residency() : scheduler::ReplayStages{};
  }
  [[nodiscard]] std::uint64_t live_frame_bytes() const noexcept {
    return _kernel ? _kernel->live_frame_bytes() : 0ull;
  }

private:
  void ensure_compiled(const std::shared_ptr<SceneData> &scene,
                       CameraProjection projection,
                       const BidirLightMeta &light_meta,
                       const PathKernelExecutorConfig &exec_cfg) {
    if (_kernel && *_kernel) {
      return;
    }
    const bool is_cpu = platform::execution_policy(scene->device).is_scalar_cpu();
    const std::uint32_t block_sz = is_cpu ? 64u : 128u;
    ShaderOption opt{};
    opt.enable_cache = exec_cfg.shader_option.enable_cache;
    auto &prog = _kernel.emplace();
    prog.compile(
        scene, exec_cfg, ResidencyDomain::rays_and_shading,
        "bidir_transparency_pass", block_sz,
        [scene, projection, light_meta](PathCoroutineCutPolicy cuts) {
          return [scene, projection, light_meta, cuts](
              BufferFloat4 combined,
              BufferFloat filter_table,
              UInt has_filter,
              Var<RenderKernelParameters> params,
              Var<BidirCameraParams> cam,
              UInt pixel_count,
              UInt sample_first,
              UInt total_samples,
              UInt max_bounces) noexcept {
      const UInt pix = dispatch_x();
      $if(pix < pixel_count) {
        const UInt px = pix % cam.window_w;
        const UInt py = pix / cam.window_w;
        const UInt raster = sensors::full_raster_pixel(cam, px, py);
        BidirSurfaceContext surf_ctx{scene, params, projection};
        Float trans_acc = 0.0f;

        UInt s_i = 0u;
        const Bool use_filter = scheduler::pin_coro_predicate(has_filter != 0u);
        const Bool transparent_bg = scheduler::pin_coro_predicate(params.transparent_background != 0u);
        $while(s_i < total_samples) {
          maybe_suspend(cuts, "bidir_transparency_sample");
          const UInt sample_id = sample_first + s_i;
          samplers::pcg::Stream rng{
              samplers::pcg::mix(params.seed ^ (raster * 0x9e3779b9u + 31u),
                                 sample_id + 1u),
              raster + 3u};
          Float2 u_sub = rng.next_float2();
          $if(use_filter) {
            const Float jx = sensors::film::filter::sample(filter_table, u_sub.x);
            const Float jy = sensors::film::filter::sample(filter_table, u_sub.y);
            u_sub = make_float2(jx, 1.0f - jy);
          };
          Float2 u_lens = make_float2(0.0f);
          $if(cam.has_dof != 0u) {
            u_lens = rng.next_float2();
          };
          const auto cam_ray = bidir_camera_generate_ray(cam, px, py, u_sub, u_lens);
          $if(!cam_ray.valid) {
            trans_acc += 1.0f;
          }
          $else {
            const UInt sample_rng_hash = samplers::pcg::mix(
                params.seed ^ (raster * 0x9e3779b9u + 31u), sample_id + 1u);
            Float3 ray_o = cam_ray.origin;
            Float3 ray_d = cam_ray.dir;
            Float ray_dP = cam_ray.dP;
            Float ray_dD = cam_ray.dD;
            Float3 beta = make_float3(1.0f);
            UInt skip_inst = kInvalidId;
            UInt skip_prim = kInvalidId;
            SurfaceHistory history = SurfaceHistory::camera();
            UInt step = 0u;
            Bool active = step <= max_bounces;
            $while(active) {
              maybe_suspend(cuts, "bidir_transparency_bounce");
              const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
              const auto hit = bidir_trace_closest(
                  scene, ray, skip_inst, skip_prim, history.traversal_visibility());
              const Float tri_t = select(kInfDist, hit->committed_ray_t, !hit->miss());
              $if(bidir_analytic_light_occludes_camera(
                      scene, light_meta, ray_o, ray_d, tri_t, history)) {
                active = false;
              }
              $elif(!!hit->miss()) {
                $if(transparent_bg) {
                  trans_acc += average_transparency(beta);
                };
                active = false;
              }
              $else {
                Float3 next_o = make_float3(0.0f);
                Float3 next_d = make_float3(0.0f);
                Float3 next_beta = make_float3(0.0f);
                Float next_dP = ray_dP;
                Float next_dD = ray_dD;
                SurfaceHistory next_history{0u};
                Bool cont = false;
                const Float hit_t = hit->committed_ray_t;
                BidirSurfaceEvalInput eval_in{};
                eval_in.ray_dP = ray_dP;
                eval_in.ray_dD = ray_dD;
                eval_in.has_ray_differentials = true;
                eval_in.ray_time = kBidirDefaultRayTime;
                eval_in.rng_hash = sample_rng_hash;
                eval_in.rng_offset = history.rng_offset();
                eval_in.sample_index = sample_id;
                eval_in.has_rng = true;
                eval_in.record_lod_telemetry = false;
                visit_surface_hit(
                    scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary,
                    hit_t, history,
                    [&](shaders::ShaderData &sd,
                        const shaders::ClosurePool &pool,
                        const shaders::TransformState &transforms,
                        const shaders::TriangleVertices &verts,
                        const shaders::TriangleNormals &norms,
                        Bool backfacing) noexcept {
                      const auto holdout =
                          bidir_apply_surface_holdout(*scene, sd, history, beta);
                      $if(holdout.transparency_add > 0.0f) {
                        trans_acc += holdout.transparency_add;
                      };
                      $if(!holdout.terminated) {
                        const auto dg = bidir_build_diff_geom(
                            sd, transforms, verts, norms, backfacing);
                        const auto bs = bidir_bsdf_sample(
                            surf_ctx, sd, pool, rng.next_float3(), physical_radiance);
                        $if(bs.valid & (bs.pdf_w > 0.0f)) {
                          const auto nh = history.scatter(bs.label, sd.flag);
                          $if(nh.transparent_background()) {
                            const Float3 wb = sanitize_radiance(beta * bs.weight);
                            $if(!is_black(wb)) {
                              next_d = bs.wo;
                              next_o = offset_ray_origin_dir(dg.p, dg.ng, next_d);
                              next_beta = wb;
                              next_history = nh;
                              advance_bidir_ray_cone(
                                  ray_dP, ray_dD, hit_t, bs.roughness_sq,
                                  (bs.label & shaders::closure::label_transparent) != 0u,
                                  bs.is_delta, next_dP, next_dD);
                              cont = true;
                            };
                          };
                        };
                      };
                    },
                    eval_in);
                $if(!cont) {
                  active = false;
                }
                $else {
                  ray_o = next_o;
                  ray_d = next_d;
                  ray_dP = next_dP;
                  ray_dD = next_dD;
                  beta = next_beta;
                  skip_inst = hit.inst;
                  skip_prim = hit.prim;
                  history = next_history;
                  step += 1u;
                  active = step <= max_bounces;
                };
              };
            };
          };
          s_i += 1u;
        };

        $if(trans_acc > 0.0f) {
          Float4 c = combined.read(pix);
          c.w += select(0.0f, max(trans_acc, 0.0f), !isnan(trans_acc) & !isinf(trans_acc));
          combined.write(pix, c);
        };
      };
          };
        },
        65536u, opt);
  }

  std::optional<ResidencyProgram1D<
      Buffer<luisa::float4>, Buffer<float>, luisa::uint,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _kernel;
};

} // namespace psycles::render::detail::bidir
