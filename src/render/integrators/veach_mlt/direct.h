#pragma once

#include "../../samplers/pcg.h"
#include "../../sensors/pixel_index.h"
#include "../transport/bidir/shadow.h"
#include "../transport/bidir/traversal.h"
#include "path.h"
#include "../../schedule/coro/residency.h"
#include "../../schedule/coro/subpath_walk.h"

#include <algorithm>

namespace psycles::render::detail::bidir {

// Unbiased direct-lighting pass covering ALL paths of length len == 2 (directly visible emitters/sky)
// and len == 3 (1-bounce NEE + 1-bounce BSDF emitter hit with balance-heuristic MIS).
// Pairs cleanly with indirect-only Veach MLT (len >= 4) for an exact partition of path space.
inline Float3 veach_trace_direct_sample(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    UInt px,
    UInt py,
    Bool allow_bounce1,
    Bool opaque_bg,
    bool may_have_emissive_mesh,
    UInt rng_hash,
    UInt sample_id,
    UInt full_pixel_idx,
    samplers::pcg::Stream &rng, PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none) noexcept {
  Float3 L = make_float3(0.0f);
  const Float2 u_sub = rng.next_float2();
  Float2 u_lens = make_float2(0.0f);
  $if(cam.has_dof != 0u) {
    u_lens = rng.next_float2();
  };
  const auto cam_ray = bidir_camera_generate_ray(cam, px, py, u_sub, u_lens);
  $if(cam_ray.valid) {
    const Float3 ray_o = cam_ray.origin;
    const Float3 ray_d = cam_ray.dir;
    const auto camera_history = SurfaceHistory::camera();
    const auto ray0 = make_ray(ray_o, ray_d, 0.0f, kInfDist);
    const auto hit0 = scheduler::record_intersection(
        cuts, path_transition::intersect_closest, [&] {
          return bidir_trace_closest(scene, ray0, UInt{kInvalidId}, UInt{kInvalidId},
                                     camera_history.traversal_visibility());
        });
    const Float tri_t0 = select(kInfDist, hit0->committed_ray_t, !hit0->miss());
    const auto al0 = bidir_accumulate_forward_analytic_lights(
        scene, light_meta, params, ray_o, ray_d, tri_t0, camera_history);
    L += sanitize_radiance(al0.radiance);

    $if(!al0.terminated) {
    $if(!!hit0->miss()) {
      if (light_meta.has_background) {
        $if(opaque_bg) {
          const UInt env_lcg0 = bidir_shader_lcg_state(
              rng_hash, camera_history.rng_offset(), sample_id);
          L += sanitize_radiance(bidir_eval_env_radiance(
              scene, light_meta, params, ray_o, ray_d, camera_history,
              BackgroundEvaluation::forward, nullptr, cam_ray.dD, env_lcg0));
        };
      }
    }
    $else {
      const Float hit_t0 = hit0->committed_ray_t;
      const Float3 hit_p0 = ray_o + ray_d * hit_t0;
      const UInt inst0 = hit0.inst;
      const UInt prim0 = hit0.prim;
      const Float2 bary0 = hit0.bary;

      Float3 next_o = make_float3(0.0f);
      Float3 next_d = make_float3(0.0f);
      Float3 next_beta = make_float3(0.0f);
      Float next_pdf = 0.0f;
      Float next_dP = cam_ray.dP;
      Float next_dD = cam_ray.dD;
      Bool next_is_delta = false;
      Bool next_is_trans = false;
      Bool do_bsdf_cont = false;
      Bool has_trans0 = false;
      Float3 hit0_ns = make_float3(0.0f, 0.0f, 1.0f);
      UInt hit0_obj = kInvalidId;
      UInt cont_skip_inst = inst0;
      UInt cont_skip_prim = prim0;
      Float3 hit0_rcvr_p = hit_p0;
      BidirSubsurfaceRequest sss_req{};

      SurfaceHistory bounce_history{0u};
      Bool has_nee = false;
      Var<BidirLightLiSample> nee_li{};
      Float3 nee_f_cos = make_float3(0.0f);
      Float nee_pdf_w = 0.0f;
      Float3 nee_ng = make_float3(0.0f);
      const BidirSurfaceEvalInput hit0_eval{
          .ray_dP = cam_ray.dP,
          .ray_dD = cam_ray.dD,
          .has_ray_differentials = true,
          .dP_is_at_hit = false,
          .ray_time = kBidirDefaultRayTime,
          .rng_hash = rng_hash,
          .rng_offset = camera_history.rng_offset(),
          .sample_index = sample_id,
          .has_rng = true,
          .full_pixel_idx = full_pixel_idx,
          .record_lod_telemetry = true,
      };
      visit_surface_hit(
          scene, surf_ctx, params, ray0, inst0, prim0, bary0, hit_t0, camera_history,
          [&](shaders::ShaderData &sd,
              const shaders::ClosurePool &pool,
              const shaders::TransformState &transforms,
              const shaders::TriangleVertices &verts,
              const shaders::TriangleNormals &norms,
              Bool backfacing) noexcept {
            const auto holdout =
                bidir_apply_surface_holdout(*scene, sd, camera_history, make_float3(1.0f));
            $if(!holdout.terminated) {
            const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
            const UInt obj0 = bidir_instance_source_object(scene, inst0);
            const auto hs0 = camera_history.shader_state();
            // len == 2: directly visible emissive surface
            const Bool em_vis0 = bidir_forward_emission_visible(
                *scene, sd.shader, obj0, hs0.visibility, hs0.flag, nullptr);
            const Float3 em0 = bidir_shader_emission_radiance(sd) *
                               bidir_apply_forward_light_contribution(
                                   *scene, obj0, hs0.visibility, hs0.flag);
            $if(em_vis0 & !is_black(em0)) {
              L += sanitize_radiance(em0);
            };

            const Bool ht0 = bidir_pool_has_transmission(pool);
            has_trans0 = ht0;
            hit0_ns = dg.ns;
            hit0_obj = obj0;

            $if(allow_bounce1) {
              // len == 3 (s == 1, t == 2): NEE direct lighting with MIS (trace outside closure scope)
              if (light_meta.light_dist_count > 0u) {
                $if(bidir_pool_has_connectable_bsdf(pool)) {
                  const Float u_l = rng.next_float();
                  const Float2 u_2d = rng.next_float2();
                  const auto rcvr0 = make_shading_receiver_context(
                      hit_p0, dg.ns, ht0, obj0, camera_history.traversal_visibility(),
                      Bool{true}, Bool{true}, UInt{0u});
                  const auto li = bidir_light_sample_li(
                      scene, light_meta, params, hit_p0, u_l, u_2d, nullptr, &rcvr0);
                  $if(li.valid & (li.pdf_solid > 0.0f)) {
                    const auto ev = bidir_bsdf_eval(
                        surf_ctx, sd, pool, li.wi, physical_radiance,
                        li.shader_flags, li.light_obj);
                    $if(!is_black(ev.f_cos)) {
                      has_nee = true;
                      nee_li = li;
                      nee_f_cos = ev.f_cos;
                      nee_pdf_w = ev.pdf_w;
                      nee_ng = dg.ng;
                    };
                  };
                };
              }

              // len == 3 (s == 0, t == 3): BSDF sample or subsurface transport
              $if(pool.count() > 0u) {
                const Float3 u3 = rng.next_float3();
                if (bidir_scene_has_subsurface(*scene)) {
                  const auto pick = bsdf::pick_closure(sd, u3, physical_radiance.domain);
                  sss_req = bidir_extract_picked_subsurface(
                      *scene, sd, pool, pick, hit_p0, dg.ng, dg.ns, -ray_d,
                      inst0, prim0, backfacing, camera_history.bits, rng_hash, sample_id);
                  $if(!sss_req.active) {
                    const auto bs = bidir_bsdf_sample_picked(
                        surf_ctx, sd, pool, pick, physical_radiance);
                    $if(bs.valid & (bs.pdf_w > 0.0f) & is_finite3(bs.weight) & !is_black(bs.weight)) {
                      next_d = bs.wo;
                      next_o = offset_ray_origin_dir(hit_p0, dg.ng, next_d);
                      next_beta = bs.weight;
                      next_pdf = bs.pdf_w;
                      next_is_delta = bs.is_delta;
                      next_is_trans =
                          bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
                      advance_bidir_ray_cone(cam_ray.dP, cam_ray.dD, hit_t0, bs.roughness_sq,
                                             next_is_trans, bs.is_delta, next_dP, next_dD);
                      bounce_history = camera_history.scatter(bs.label, sd.flag);
                      do_bsdf_cont = true;
                    };
                  };
                } else {
                  const auto bs = bidir_bsdf_sample(
                      surf_ctx, sd, pool, u3, physical_radiance);
                  $if(bs.valid & (bs.pdf_w > 0.0f) & is_finite3(bs.weight) & !is_black(bs.weight)) {
                    next_d = bs.wo;
                    next_o = offset_ray_origin_dir(hit_p0, dg.ng, next_d);
                    next_beta = bs.weight;
                    next_pdf = bs.pdf_w;
                    next_is_delta = bs.is_delta;
                    next_is_trans =
                        bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
                    advance_bidir_ray_cone(cam_ray.dP, cam_ray.dD, hit_t0, bs.roughness_sq,
                                           next_is_trans, bs.is_delta, next_dP, next_dD);
                    bounce_history = camera_history.scatter(bs.label, sd.flag);
                    do_bsdf_cont = true;
                  };
                }
              };
            };
            };
          },
          hit0_eval);

      $if(has_nee) {
        const auto weight = connection_transmittance(
            scene, params, hit_p0, nee_ng, inst0, prim0, nee_li.light_p,
            nee_li.shadow_inst, nee_li.shadow_prim, nee_li.is_infinite, camera_history);
        $if(!is_black(weight)) {
          const Float mis_w = select(
              nee_li.pdf_solid / max(nee_li.pdf_solid + nee_pdf_w, 1.0e-12f),
              1.0f, nee_li.is_delta | !nee_li.use_mis);
          L += sanitize_radiance(nee_f_cos * nee_li.Le * (mis_w / nee_li.pdf_solid) * weight);
        };
      };

      if (bidir_scene_has_subsurface(*scene)) {
        $if(sss_req.active) {
          const Float2 u_entry = rng.next_float2();
          const Float u_res = rng.next_float();
          const UInt lcg = rng.next_uint();
          const auto exit = bidir_run_subsurface_transport(
              scene, surf_ctx, params, sss_req, u_entry, u_res, lcg,
              [&](UInt, UInt) noexcept { return rng.next_float(); });
          $if(exit.valid) {
            const Float3 exit_beta = sanitize_radiance(sss_req.entry_weight * exit.walk_throughput);
            const SurfaceHistory exit_hist = camera_history.subsurface_exit();
            const UInt exit_vis = exit_hist.traversal_visibility();
            const UInt exit_obj = bidir_instance_source_object(scene, exit.inst);
            if (light_meta.light_dist_count > 0u) {
              $if(!is_black(exit_beta)) {
                const Float u_l = rng.next_float();
                const Float2 u_2d = rng.next_float2();
                const auto rcvr_sss = make_shading_receiver_context(
                    exit.p, exit.normal, Bool{false}, exit_obj,
                    exit_vis, Bool{true}, Bool{true}, exit_hist.bounce());
                const auto li = bidir_light_sample_li(
                    scene, light_meta, params, exit.p, u_l, u_2d, nullptr, &rcvr_sss);
                $if(li.valid & (li.pdf_solid > 0.0f) & (dot(exit.ng, li.wi) > 0.0f)) {
                  const auto ev = bidir_eval_subsurface_exit(
                      surf_ctx, exit.p, exit.ng, exit.ns, exit.normal,
                      exit.bump_map_correction, exit.diffusion_table, exit.walk_dir,
                      li.wi, physical_radiance, li.shader_flags, li.light_obj);
                  $if(!is_black(ev.f_cos) & (ev.pdf_w > 0.0f)) {
                    const auto weight = connection_transmittance(
                        scene, params, exit.p, exit.ng, exit.inst, exit.prim, li.light_p,
                        li.shadow_inst, li.shadow_prim, li.is_infinite, exit_hist);
                    $if(!is_black(weight)) {
                      const Float mis_w = select(
                          li.pdf_solid / max(li.pdf_solid + ev.pdf_w, 1.0e-12f),
                          1.0f, li.is_delta | !li.use_mis);
                      L += sanitize_radiance(
                          exit_beta * ev.f_cos * li.Le * (mis_w / li.pdf_solid) * weight);
                    };
                  };
                };
              };
            }
            const auto bs_exit = bidir_sample_subsurface_exit(
                surf_ctx, exit, rng.next_float2(), physical_radiance);
            const Float3 cb = sanitize_radiance(exit_beta * bs_exit.weight);
            $if(bs_exit.valid & (bs_exit.pdf_w > 0.0f) & !is_black(cb)) {
              next_d = bs_exit.wo;
              next_o = offset_ray_origin_dir(exit.p, exit.ng, next_d);
              next_beta = cb;
              next_pdf = bs_exit.pdf_w;
              next_is_delta = false;
              next_is_trans = false;
              advance_bidir_ray_cone(cam_ray.dP, cam_ray.dD, hit_t0, 1.0f,
                                     Bool{false}, Bool{false}, next_dP, next_dD);
              bounce_history = exit_hist.scatter(bs_exit.label, UInt{0u});
              cont_skip_inst = exit.inst;
              cont_skip_prim = exit.prim;
              hit0_rcvr_p = exit.p;
              hit0_ns = exit.normal;
              has_trans0 = false;
              hit0_obj = exit_obj;
              do_bsdf_cont = true;
            };
          };
        };
      }

      $if(do_bsdf_cont) {
        const auto ray1 = make_ray(next_o, next_d, 0.0f, kInfDist);
        const auto hit1 = scheduler::record_intersection(
            cuts, path_transition::intersect_bsdf, [&] {
              return bidir_trace_closest(
                  scene, ray1, cont_skip_inst, cont_skip_prim, bounce_history.traversal_visibility());
            });
        const auto fwd_rcvr1 = make_forward_receiver_context(
            !next_is_trans, hit0_rcvr_p, hit0_ns, has_trans0, hit0_obj,
            bounce_history.traversal_visibility(), next_is_trans);
        const Float tri_t1 = select(kInfDist, hit1->committed_ray_t, !hit1->miss());
        const auto al_hit1 = bidir_intersect_analytic_area_light(
            scene, light_meta, params, next_o, next_d, tri_t1, bounce_history, has_trans0, &fwd_rcvr1);
        $if(al_hit1.valid) {
          Float mis_w = 1.0f;
          $if(!next_is_delta & al_hit1.use_mis & (al_hit1.pdf_pos > 0.0f)) {
            const Float cos_l = max(abs(dot(al_hit1.ng, -next_d)), 1.0e-6f);
            const Float l_pdf_w = al_hit1.pdf_pos * (al_hit1.t * al_hit1.t) / cos_l;
            mis_w = next_pdf / max(next_pdf + l_pdf_w, 1.0e-12f);
          };
          L += sanitize_radiance(next_beta * al_hit1.Le * mis_w);
        }
        $elif(!!hit1->miss()) {
          const auto dist_hit1 = bidir_intersect_distant_light(
              scene, light_meta, params, next_o, next_d, bounce_history, &fwd_rcvr1);
          $if(dist_hit1.valid) {
            Float mis_w = 1.0f;
            $if(!next_is_delta & dist_hit1.use_mis & (dist_hit1.pdf_dir > 0.0f)) {
              mis_w = next_pdf / max(next_pdf + dist_hit1.pdf_dir, 1.0e-12f);
            };
            L += sanitize_radiance(next_beta * dist_hit1.Le * mis_w);
          };
          if (light_meta.has_background) {
            $if(opaque_bg | !bounce_history.transparent_background()) {
              const UInt env_lcg1 = bidir_shader_lcg_state(
                  rng_hash, bounce_history.rng_offset(), sample_id);
              const Float3 env_L = bidir_eval_env_radiance(
                  scene, light_meta, params, next_o, next_d, bounce_history,
                  BackgroundEvaluation::forward, &fwd_rcvr1, next_dD, env_lcg1);
              Float mis_w = 1.0f;
              const Bool env_linked =
                  scene->has_shadow_links
                      ? uses_linked_shadows(*scene, UInt{scene->source_background_object_index})
                      : Bool{false};
              $if(!next_is_delta & (light_meta.has_env_in_dist != 0u) &
                  ((scene->background_shader_flags & shaders::shader_use_mis) != 0u) &
                  !env_linked) {
                const Float l_pdf = bidir_env_forward_pdf_dir(
                    scene, light_meta, params, next_o, next_d, &fwd_rcvr1);
                $if(l_pdf > 0.0f) {
                  mis_w = next_pdf / max(next_pdf + l_pdf, 1.0e-12f);
                };
              };
              L += sanitize_radiance(next_beta * env_L * mis_w);
            };
          }
        }
        $else {
          if (may_have_emissive_mesh) {
            const Float hit_t1 = hit1->committed_ray_t;
            const BidirSurfaceEvalInput hit1_eval{
                .ray_dP = next_dP,
                .ray_dD = next_dD,
                .has_ray_differentials = true,
                .dP_is_at_hit = false,
                .ray_time = kBidirDefaultRayTime,
                .rng_hash = rng_hash,
                .rng_offset = bounce_history.rng_offset(),
                .sample_index = sample_id,
                .has_rng = true,
                .full_pixel_idx = full_pixel_idx,
                .record_lod_telemetry = true,
            };
            visit_surface_hit(
                scene, surf_ctx, params, ray1, hit1.inst, hit1.prim, hit1.bary, hit_t1, bounce_history,
                [&](shaders::ShaderData &sd,
                    const shaders::ClosurePool &,
                    const shaders::TransformState &transforms,
                    const shaders::TriangleVertices &verts,
                    const shaders::TriangleNormals &norms,
                    Bool backfacing) noexcept {
                  const auto holdout1 = bidir_apply_surface_holdout(
                      *scene, sd, bounce_history, next_beta);
                  $if(!holdout1.terminated) {
                  const auto hs1 = bounce_history.shader_state();
                  const UInt obj1 = bidir_instance_source_object(scene, hit1.inst);
                  const Bool em_vis1 = bidir_forward_emission_visible(
                      *scene, sd.shader, obj1, hs1.visibility, hs1.flag, &fwd_rcvr1);
                  const Float3 em1 = bidir_shader_emission_radiance(sd) *
                                     bidir_apply_forward_light_contribution(
                                         *scene, obj1, hs1.visibility, hs1.flag);
                  $if(em_vis1 & !is_black(em1)) {
                    const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                    Float mis_w = 1.0f;
                    const auto faces = sampled_faces(scene, sd, hit1.inst);
                    const Bool tri_linked =
                        scene->has_shadow_links ? uses_linked_shadows(*scene, obj1) : Bool{false};
                    $if(!next_is_delta & faces.samples(backfacing) & !tri_linked) {
                      const Float tri_area_p = bidir_emissive_triangle_area_pdf(
                          scene, light_meta, hit1.inst, hit1.prim, &fwd_rcvr1);
                      $if(tri_area_p > 0.0f) {
                        const Float cos_l = max(abs(dot(dg.ng, -next_d)), 1.0e-6f);
                        const Float l_pdf_w = tri_area_p * (hit_t1 * hit_t1) / cos_l;
                        mis_w = next_pdf / max(next_pdf + l_pdf_w, 1.0e-12f);
                      };
                    };
                    L += sanitize_radiance(next_beta * em1 * mis_w);
                  };
                  };
                },
                hit1_eval);
          }
        };
      };
    };
    }; // $if(!al0.terminated)
  };
  return sanitize_radiance(L);
}

inline void veach_direct_pixel(
    const std::shared_ptr<SceneData> &scene, CameraProjection proj,
    const BidirLightMeta &light_meta, const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam, const BufferFloat4 &combined,
    UInt pix, UInt sample_first, UInt total_samples, UInt max_depth,
    PathCoroutineCutPolicy cuts,
    BidirSurfaceContextOptions surf_opts = {}) noexcept {
  const bool may_have_emissive_mesh =
      std::any_of(scene->material_bindings.begin(), scene->material_bindings.end(),
                  [](const auto &entry) { return (entry.second.flags & material_flag_may_emit) != 0u; });
  const UInt px = pix % cam.window_w;
  const UInt py = pix / cam.window_w;
  const UInt raster = sensors::full_raster_pixel(cam, px, py);
  const UInt rng_hash = params.seed ^ raster;
  BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts};
  const Bool opaque_bg = scheduler::pin_coro_predicate(params.transparent_background == 0u);
  const Bool allow_bounce1 = scheduler::pin_coro_predicate(max_depth >= 1u);
  Float3 acc = make_float3(0.0f);
  UInt s_i = 0u;
  $while(s_i < total_samples) {
    const UInt sample_id = sample_first + s_i;
    samplers::pcg::Stream rng{samplers::pcg::mix(params.seed ^ (pix * 0x9e3779b9u + 31u), sample_id + 1u), pix + 3u};
    acc += veach_trace_direct_sample(
        scene, surf_ctx, light_meta, params, cam, px, py,
        allow_bounce1, opaque_bg, may_have_emissive_mesh,
        rng_hash, sample_id, raster, rng, cuts);
    s_i += 1u;
  };
  Float4 prev = combined.read(pix);
  prev.x += acc.x;
  prev.y += acc.y;
  prev.z += acc.z;
  combined.write(pix, prev);
}

} // namespace psycles::render::detail::bidir
