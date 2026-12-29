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
    const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
    const Bool allow_portals = Bool{allow_signed};
    const auto limits = bidir_state_limits(params, surf_ctx.options.surface_reflection_limit);
    Float3 ray_o = cam_ray.origin;
    Float3 ray_d = cam_ray.dir;
    Float cur_dP = cam_ray.dP;
    Float cur_dD = cam_ray.dD;
    Float3 cur_beta = make_float3(1.0f);
    Float cur_min_bsdf_pdf = std::numeric_limits<float>::max();
    UInt skip_inst0 = kInvalidId;
    UInt skip_prim0 = kInvalidId;
    SurfaceHistory camera_history = SurfaceHistory::camera(params.max_bounces);

    Float3 next_o = make_float3(0.0f);
    Float3 next_d = make_float3(0.0f);
    Float3 next_beta = make_float3(0.0f);
    Float next_pdf = 0.0f;
    Float next_dP = cam_ray.dP;
    Float next_dD = cam_ray.dD;
    Float next_min_bsdf_pdf = std::numeric_limits<float>::max();
    Bool next_is_delta = false;
    Bool next_is_trans = false;
    Bool do_bsdf_cont = false;
    Bool has_trans0 = false;
    Float3 hit0_ns = make_float3(0.0f, 0.0f, 1.0f);
    UInt hit0_obj = kInvalidId;
    UInt cont_skip_inst = kInvalidId;
    UInt cont_skip_prim = kInvalidId;
    Float3 hit0_rcvr_p = ray_o;
    UInt sss_inst0 = kInvalidId;
    UInt sss_prim0 = kInvalidId;
    Float hit_t0_sss = 0.0f;
    BidirSubsurfaceRequest sss_req{};
    SurfaceHistory bounce_history{make_uint2(0u, 0u)};

    Bool active0 = true;
    UInt step0 = 0u;
    const UInt step0_cap = params.transparent_max_bounces + 8u;
    $while(active0 & (step0 < step0_cap)) {
      step0 += 1u;
      maybe_suspend(cuts, path_transition::intersect_closest);
      const Bool is_primary0 =
          (camera_history.transparent_bounce() == 0u) & (camera_history.portal_bounce() == 0u);
      const Bool ao_bounce0 =
          surf_ctx.options.ambient_occlusion_bounce_approximation
              ? bidir_is_ao_bounce(camera_history, params)
              : Bool{false};
      const Float ray_tmax0 =
          surf_ctx.options.ambient_occlusion_bounce_approximation
              ? bidir_ao_ray_tmax(scene, params, ao_bounce0, kInvalidId)
              : Float{kInfDist};
      const auto ray0 = make_ray(ray_o, ray_d, 0.0f, ray_tmax0);
      const auto hit0 = bidir_trace_closest(
          scene, ray0, skip_inst0, skip_prim0, camera_history.traversal_visibility(),
          surf_ctx.options.residency);
      const Float tri_t0 = select(ray_tmax0, hit0->committed_ray_t, !hit0->miss());
      Bool terminated0 = false;
      $if(!ao_bounce0) {
        $if(is_primary0) {
          const auto al0 = bidir_accumulate_forward_analytic_lights(
              scene, light_meta, params, ray_o, ray_d, tri_t0, camera_history);
          L += sanitize_radiance(cur_beta * al0.radiance, allow_signed);
          terminated0 = al0.terminated;
        }
        $else {
          const auto al_hit0 = bidir_intersect_analytic_area_light(
              scene, light_meta, params, ray_o, ray_d, tri_t0, camera_history);
          $if(al_hit0.valid) {
            L += sanitize_radiance(cur_beta * al_hit0.Le, allow_signed);
            terminated0 = true;
          };
        };
      };
      $if(terminated0) {
        active0 = false;
      }
      $elif(!!hit0->miss()) {
        Var<BidirDistantLightHit> dist0{};
        dist0.valid = false;
        $if(!ao_bounce0) {
          dist0 = bidir_intersect_distant_light(
              scene, light_meta, params, ray_o, ray_d, camera_history);
        };
        $if(dist0.valid) {
          L += sanitize_radiance(cur_beta * dist0.Le, allow_signed);
        }
        $elif(opaque_bg | !camera_history.transparent_background()) {
          if (light_meta.has_background) {
            const UInt env_lcg0 = bidir_shader_lcg_state(
                rng_hash, camera_history.rng_offset(), sample_id);
            Float3 env_L0 = bidir_eval_env_radiance(
                scene, light_meta, params, ray_o, ray_d, camera_history,
                BackgroundEvaluation::forward, nullptr, cur_dD, env_lcg0);
            $if(ao_bounce0) {
              env_L0 *= params.ambient_occlusion_factor;
            };
            L += sanitize_radiance(cur_beta * env_L0, allow_signed);
          }
        };
        active0 = false;
      }
      $else {
        Bool ao_term0 = false;
        UInt ao_def0 = 0u;
        if (surf_ctx.options.ambient_occlusion_bounce_approximation) {
          $if(ao_bounce0) {
            bidir_ao_surface_decision(
                scene, ao_bounce0, hit0.inst, hit0.prim, ao_term0, ao_def0);
          };
        }
        $if(ao_term0) {
          active0 = false;
        }
        $else {
          const SurfaceHistory eval_hist0 =
              surf_ctx.options.ambient_occlusion_bounce_approximation
                  ? camera_history.with_flags(ao_def0)
                  : camera_history;
          const Float hit_t0 = hit0->committed_ray_t;
          const Float3 hit_p0 = ray_o + ray_d * hit_t0;
          const UInt inst0 = hit0.inst;
          const UInt prim0 = hit0.prim;
          const Float2 bary0 = hit0.bary;
          Bool passed_through = false;
          Bool has_nee0 = false;
          Var<BidirLightLiSample> nee_li0{};
          Float3 nee_f_cos0 = make_float3(0.0f);
          Float nee_pdf_w0 = 0.0f;
          Float3 nee_ng0 = make_float3(0.0f);
          const Float3 nee_beta0 = cur_beta;
          const BidirSurfaceEvalInput hit0_eval{
              .ray_dP = cur_dP,
              .ray_dD = cur_dD,
              .has_ray_differentials = true,
              .dP_is_at_hit = false,
              .ray_time = kBidirDefaultRayTime,
              .rng_hash = rng_hash,
              .rng_offset = eval_hist0.rng_offset(),
              .sample_index = sample_id,
              .has_rng = true,
              .full_pixel_idx = full_pixel_idx,
              .record_lod_telemetry = true,
              .minimum_bsdf_pdf = cur_min_bsdf_pdf,
          };
          visit_surface_hit(
              scene, surf_ctx, params, ray0, inst0, prim0, bary0, hit_t0, eval_hist0,
              [&](shaders::ShaderData &sd,
                  const shaders::ClosurePool &pool,
                  const shaders::TransformState &transforms,
                  const shaders::TriangleVertices &verts,
                  const shaders::TriangleNormals &norms,
                  Bool backfacing) noexcept {
                const auto holdout =
                    bidir_apply_surface_holdout(*scene, sd, eval_hist0, cur_beta);
                $if(!holdout.terminated) {
                const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                const UInt obj0 = bidir_instance_source_object(scene, inst0);
                const auto hs0 = eval_hist0.shader_state();
                const Bool em_vis0 = bidir_forward_emission_visible(
                    *scene, sd.shader, obj0, hs0.visibility, hs0.flag, nullptr);
                const Float3 em0 = bidir_shader_emission_radiance(sd) *
                                   bidir_apply_forward_light_contribution(
                                       *scene, obj0, hs0.visibility, hs0.flag);
                $if(em_vis0 & !is_zero_radiance(em0, allow_signed)) {
                  L += sanitize_radiance(cur_beta * em0, allow_signed);
                };

                const Bool ht0 = bidir_pool_has_transmission(pool);
                const Bool term_on_next = eval_hist0.terminate_on_next_surface();
                const Bool term_after_trans = eval_hist0.terminate_after_transparent();
                const Bool can_advance0 =
                    allow_bounce1 & !term_on_next & !term_after_trans &
                    (eval_hist0.bounce() < params.max_bounces);
                const Bool can_pass0 =
                    !term_on_next & (bidir_pool_has_transparent(pool) | allow_portals);

                $if(can_advance0) {
                  if (light_meta.light_dist_count > 0u) {
                    $if(bidir_pool_has_connectable_bsdf(pool)) {
                      const Float u_l = rng.next_float();
                      const Float2 u_2d = rng.next_float2();
                      const auto rcvr0 = make_shading_receiver_context(
                          hit_p0, dg.ns, ht0, obj0, eval_hist0.traversal_visibility(),
                          Bool{true}, is_primary0, eval_hist0.bounce())
                          .with_history(eval_hist0);
                      const auto li = bidir_light_sample_li(
                          scene, light_meta, params, hit_p0, u_l, u_2d, nullptr, &rcvr0);
                      $if(li.valid & (li.pdf_solid > 0.0f)) {
                        const auto ev = bidir_bsdf_eval(
                            surf_ctx, sd, pool, li.wi, physical_radiance,
                            li.shader_flags, li.light_obj);
                        $if(!is_zero_radiance(ev.f_cos, allow_signed)) {
                          has_nee0 = true;
                          nee_li0 = li;
                          nee_f_cos0 = ev.f_cos;
                          nee_pdf_w0 = ev.pdf_w;
                          nee_ng0 = dg.ng;
                        };
                      };
                    };
                  }
                };

                $if((pool.count() > 0u) & (can_advance0 | can_pass0)) {
                  const auto handle_bs = [&](const Var<BidirBsdfSample> &bs, Float p_B) noexcept {
                    const Float3 cb = sanitize_radiance(cur_beta * bs.weight, allow_signed);
                    $if(bs.valid & (bs.pdf_w > 0.0f) & is_finite3(cb) &
                        !is_zero_radiance(cb, allow_signed)) {
                      const Bool is_tr =
                          bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
                      const Bool non_adv = is_tr | bs.is_portal;
                      const SurfaceHistory nh = eval_hist0.scatter(bs.label, sd.flag, limits);
                      const Float n_min_pdf = select(
                          cur_min_bsdf_pdf, min(cur_min_bsdf_pdf, bs.pdf_w),
                          !bs.is_delta & (bs.pdf_w > 0.0f));
                      $if(non_adv) {
                        ray_o = select(
                            offset_ray_origin_dir(hit_p0, dg.ng, bs.wo),
                            bs.portal_p, bs.is_portal);
                        ray_d = bs.wo;
                        cur_beta = cb;
                        advance_bidir_ray_cone(
                            cur_dP, cur_dD, hit_t0, bs.roughness_sq,
                            Bool{true}, bs.is_delta, cur_dP, cur_dD);
                        skip_inst0 = select(inst0, UInt{kInvalidId}, bs.is_portal & bs.portal_teleported);
                        skip_prim0 = select(prim0, UInt{kInvalidId}, bs.is_portal & bs.portal_teleported);
                        cur_min_bsdf_pdf = n_min_pdf;
                        camera_history = nh;
                        passed_through = true;
                      }
                      $elif(can_advance0) {
                        next_d = bs.wo;
                        next_o = offset_ray_origin_dir(hit_p0, dg.ng, next_d);
                        next_beta = cb;
                        next_pdf = select(bs.pdf_w / max(p_B, 1.0e-6f), bs.pdf_w, bs.is_delta);
                        next_is_delta = bs.is_delta;
                        next_is_trans = false;
                        next_min_bsdf_pdf = n_min_pdf;
                        advance_bidir_ray_cone(
                            cur_dP, cur_dD, hit_t0, bs.roughness_sq,
                            Bool{false}, bs.is_delta, next_dP, next_dD);
                        bounce_history = nh;
                        has_trans0 = ht0;
                        hit0_ns = dg.ns;
                        hit0_obj = obj0;
                        cont_skip_inst = inst0;
                        cont_skip_prim = prim0;
                        hit0_rcvr_p = hit_p0;
                        do_bsdf_cont = true;
                      };
                    };
                  };

                  if (bidir_scene_has_subsurface(*scene)) {
                    $if(can_advance0 & bidir_pool_has_bssrdf(*scene, pool)) {
                      const Float3 u3 = rng.next_float3();
                      const auto pick = bsdf::pick_closure(sd, u3, physical_radiance.domain);
                      sss_req = bidir_extract_picked_subsurface(
                          *scene, sd, pool, pick, hit_p0, dg.ng, dg.ns, -ray_d,
                          inst0, prim0, backfacing, eval_hist0.bits, rng_hash, sample_id);
                      $if(sss_req.active) {
                        sss_inst0 = inst0;
                        sss_prim0 = prim0;
                        hit_t0_sss = hit_t0;
                        hit0_obj = obj0;
                      }
                      $else {
                        const Float p_B = bidir_pool_bsdf_selection_prob(*scene, sd, pool);
                        $if(p_B > 1.0e-6f) {
                          const auto bs = bidir_bsdf_sample_picked(
                              surf_ctx, sd, pool, pick, physical_radiance, &transforms);
                          handle_bs(bs, p_B);
                        };
                      };
                    }
                    $else {
                      const Float3 u3 = rng.next_float3();
                      const auto bs = bidir_bsdf_sample(
                          surf_ctx, sd, pool, u3, physical_radiance, &transforms);
                      handle_bs(bs, Float{1.0f});
                    };
                  } else {
                    const Float3 u3 = rng.next_float3();
                    const auto bs = bidir_bsdf_sample(
                        surf_ctx, sd, pool, u3, physical_radiance, &transforms);
                    handle_bs(bs, Float{1.0f});
                  }
                };
                };
              },
              hit0_eval);
          $if(has_nee0) {
            const auto weight = connection_transmittance(
                scene, params, hit_p0, nee_ng0, inst0, prim0, nee_li0.light_p,
                nee_li0.shadow_inst, nee_li0.shadow_prim, nee_li0.is_infinite, eval_hist0,
                surf_ctx.options.residency);
            $if(!is_zero_radiance(weight, allow_signed)) {
              const Float mis_w = select(
                  nee_li0.pdf_solid / max(nee_li0.pdf_solid + nee_pdf_w0, 1.0e-12f),
                  1.0f, nee_li0.is_delta | !nee_li0.use_mis);
              L += sanitize_radiance(
                  nee_beta0 * nee_f_cos0 * nee_li0.Le * (mis_w / nee_li0.pdf_solid) * weight,
                  allow_signed);
            };
          };
          $if(!passed_through) {
            active0 = false;
          };
        };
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
          const Float3 exit_beta = sanitize_radiance(
              cur_beta * sss_req.entry_weight * exit.walk_throughput, allow_signed);
          const SurfaceHistory exit_hist = camera_history.subsurface_exit();
          const UInt exit_vis = exit_hist.traversal_visibility();
          const UInt exit_obj = bidir_instance_source_object(scene, exit.inst);
          if (light_meta.light_dist_count > 0u) {
            $if(!is_zero_radiance(exit_beta, allow_signed)) {
              const Float u_l = rng.next_float();
              const Float2 u_2d = rng.next_float2();
              const auto rcvr_sss = make_shading_receiver_context(
                  exit.p, exit.normal, Bool{false}, exit_obj,
                  exit_vis, Bool{true}, Bool{true}, exit_hist.bounce())
                  .with_history(exit_hist);
              const auto li = bidir_light_sample_li(
                  scene, light_meta, params, exit.p, u_l, u_2d, nullptr, &rcvr_sss);
              $if(li.valid & (li.pdf_solid > 0.0f) & (dot(exit.ng, li.wi) > 0.0f)) {
                const auto ev = bidir_eval_subsurface_exit(
                    surf_ctx, exit.p, exit.ng, exit.ns, exit.normal,
                    exit.bump_map_correction, exit.diffusion_table, exit.walk_dir,
                    li.wi, physical_radiance, li.shader_flags, li.light_obj);
                $if(!is_zero_radiance(ev.f_cos, allow_signed) & (ev.pdf_w > 0.0f)) {
                  const auto weight = connection_transmittance(
                      scene, params, exit.p, exit.ng, exit.inst, exit.prim, li.light_p,
                      li.shadow_inst, li.shadow_prim, li.is_infinite, exit_hist,
                      surf_ctx.options.residency);
                  $if(!is_zero_radiance(weight, allow_signed)) {
                    const Float mis_w = select(
                        li.pdf_solid / max(li.pdf_solid + ev.pdf_w, 1.0e-12f),
                        1.0f, li.is_delta | !li.use_mis);
                    L += sanitize_radiance(
                        exit_beta * ev.f_cos * li.Le * (mis_w / li.pdf_solid) * weight,
                        allow_signed);
                  };
                };
              };
            };
          }
          const auto bs_exit = bidir_sample_subsurface_exit(
              surf_ctx, exit, rng.next_float2(), physical_radiance);
          const Float3 cb = sanitize_radiance(exit_beta * bs_exit.weight, allow_signed);
          $if(bs_exit.valid & (bs_exit.pdf_w > 0.0f) & !is_zero_radiance(cb, allow_signed)) {
            next_d = bs_exit.wo;
            next_o = offset_ray_origin_dir(exit.p, exit.ng, next_d);
            next_beta = cb;
            next_pdf = bs_exit.pdf_w;
            next_is_delta = false;
            next_is_trans = false;
            next_min_bsdf_pdf = min(cur_min_bsdf_pdf, bs_exit.pdf_w);
            advance_bidir_ray_cone(cur_dP, cur_dD, hit_t0_sss, 1.0f,
                                   Bool{false}, Bool{false}, next_dP, next_dD);
            bounce_history = exit_hist.scatter(bs_exit.label, UInt{0u}, limits);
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

    Bool active1 = do_bsdf_cont;
    UInt step1 = 0u;
    const UInt step1_cap = params.transparent_max_bounces + 8u;
    $while(active1 & (step1 < step1_cap)) {
      step1 += 1u;
      maybe_suspend(cuts, path_transition::intersect_bsdf);
      const Bool ao_bounce1 =
          surf_ctx.options.ambient_occlusion_bounce_approximation
              ? bidir_is_ao_bounce(bounce_history, params)
              : Bool{false};
      const Float ray_tmax1 =
          surf_ctx.options.ambient_occlusion_bounce_approximation
              ? bidir_ao_ray_tmax(scene, params, ao_bounce1, hit0_obj)
              : Float{kInfDist};
      const auto ray1 = make_ray(next_o, next_d, 0.0f, ray_tmax1);
      const auto hit1 = bidir_trace_closest(
          scene, ray1, cont_skip_inst, cont_skip_prim, bounce_history.traversal_visibility(),
          surf_ctx.options.residency);
      const auto fwd_rcvr1 = make_forward_receiver_context(
          !next_is_trans, hit0_rcvr_p, hit0_ns, has_trans0, hit0_obj,
          bounce_history.traversal_visibility(), next_is_trans)
          .with_history(bounce_history);
      const Float tri_t1 = select(ray_tmax1, hit1->committed_ray_t, !hit1->miss());
      Bool terminated1 = false;
      $if(!ao_bounce1) {
        const auto al_hit1 = bidir_intersect_analytic_area_light(
            scene, light_meta, params, next_o, next_d, tri_t1, bounce_history, has_trans0, &fwd_rcvr1);
        $if(al_hit1.valid) {
          Float mis_w = 1.0f;
          $if(!next_is_delta & al_hit1.use_mis & (al_hit1.pdf_pos > 0.0f)) {
            const Float cos_l = max(abs(dot(al_hit1.ng, -next_d)), 1.0e-6f);
            const Float3 d_al = al_hit1.hit_p - hit0_rcvr_p;
            const Float dist_sq = max(dot(d_al, d_al), 1.0e-12f);
            const Float l_pdf_w = al_hit1.pdf_pos * dist_sq / cos_l;
            mis_w = next_pdf / max(next_pdf + l_pdf_w, 1.0e-12f);
          };
          L += sanitize_radiance(next_beta * al_hit1.Le * mis_w, allow_signed);
          terminated1 = true;
        };
      };
      $if(terminated1) {
        active1 = false;
      }
      $elif(!!hit1->miss()) {
        Var<BidirDistantLightHit> dist_hit1{};
        dist_hit1.valid = false;
        $if(!ao_bounce1) {
          dist_hit1 = bidir_intersect_distant_light(
              scene, light_meta, params, next_o, next_d, bounce_history, &fwd_rcvr1);
        };
        $if(dist_hit1.valid) {
          Float mis_w = 1.0f;
          $if(!next_is_delta & dist_hit1.use_mis & (dist_hit1.pdf_dir > 0.0f)) {
            mis_w = next_pdf / max(next_pdf + dist_hit1.pdf_dir, 1.0e-12f);
          };
          L += sanitize_radiance(next_beta * dist_hit1.Le * mis_w, allow_signed);
        }
        $elif(opaque_bg | !bounce_history.transparent_background()) {
          if (light_meta.has_background) {
            const UInt env_lcg1 = bidir_shader_lcg_state(
                rng_hash, bounce_history.rng_offset(), sample_id);
            Float3 env_L = bidir_eval_env_radiance(
                scene, light_meta, params, next_o, next_d, bounce_history,
                BackgroundEvaluation::forward, &fwd_rcvr1, next_dD, env_lcg1);
            $if(ao_bounce1) {
              env_L *= params.ambient_occlusion_factor;
            };
            Float mis_w = 1.0f;
            const Bool env_linked =
                scene->has_shadow_links
                    ? uses_linked_shadows(*scene, UInt{scene->source_background_object_index})
                    : Bool{false};
            $if(!ao_bounce1 & !next_is_delta & (light_meta.has_env_in_dist != 0u) &
                ((scene->background_shader_flags & shaders::shader_use_mis) != 0u) &
                !env_linked) {
              const Float l_pdf = bidir_env_forward_pdf_dir(
                  scene, light_meta, params, next_o, next_d, &fwd_rcvr1);
              $if(l_pdf > 0.0f) {
                mis_w = next_pdf / max(next_pdf + l_pdf, 1.0e-12f);
              };
            };
            L += sanitize_radiance(next_beta * env_L * mis_w, allow_signed);
          }
        };
        active1 = false;
      }
      $else {
        Bool ao_term1 = false;
        UInt ao_def1 = 0u;
        if (surf_ctx.options.ambient_occlusion_bounce_approximation) {
          $if(ao_bounce1) {
            bidir_ao_surface_decision(
                scene, ao_bounce1, hit1.inst, hit1.prim, ao_term1, ao_def1);
          };
        }
        $if(ao_term1) {
          active1 = false;
        }
        $else {
          const SurfaceHistory eval_hist1 =
              surf_ctx.options.ambient_occlusion_bounce_approximation
                  ? bounce_history.with_flags(ao_def1)
                  : bounce_history;
          const Float hit_t1 = hit1->committed_ray_t;
          Bool cont1 = false;
          const BidirSurfaceEvalInput hit1_eval{
              .ray_dP = next_dP,
              .ray_dD = next_dD,
              .has_ray_differentials = true,
              .dP_is_at_hit = false,
              .ray_time = kBidirDefaultRayTime,
              .rng_hash = rng_hash,
              .rng_offset = eval_hist1.rng_offset(),
              .sample_index = sample_id,
              .has_rng = true,
              .full_pixel_idx = full_pixel_idx,
              .record_lod_telemetry = true,
              .minimum_bsdf_pdf = next_min_bsdf_pdf,
          };
          visit_surface_hit(
              scene, surf_ctx, params, ray1, hit1.inst, hit1.prim, hit1.bary, hit_t1, eval_hist1,
              [&](shaders::ShaderData &sd,
                  const shaders::ClosurePool &pool,
                  const shaders::TransformState &transforms,
                  const shaders::TriangleVertices &verts,
                  const shaders::TriangleNormals &norms,
                  Bool backfacing) noexcept {
                const auto holdout1 = bidir_apply_surface_holdout(
                    *scene, sd, eval_hist1, next_beta);
                $if(!holdout1.terminated) {
                const auto hs1 = eval_hist1.shader_state();
                const UInt obj1 = bidir_instance_source_object(scene, hit1.inst);
                const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                if (may_have_emissive_mesh) {
                  const Bool em_vis1 = bidir_forward_emission_visible(
                      *scene, sd.shader, obj1, hs1.visibility, hs1.flag, &fwd_rcvr1);
                  const Float3 em1 = bidir_shader_emission_radiance(sd) *
                                     bidir_apply_forward_light_contribution(
                                         *scene, obj1, hs1.visibility, hs1.flag);
                  $if(em_vis1 & !is_zero_radiance(em1, allow_signed)) {
                    Float mis_w = 1.0f;
                    const auto faces = sampled_faces(scene, sd, hit1.inst);
                    const Bool tri_linked =
                        scene->has_shadow_links ? uses_linked_shadows(*scene, obj1) : Bool{false};
                    $if(!next_is_delta & faces.samples(backfacing) & !tri_linked) {
                      const Float tri_area_p = bidir_emissive_triangle_area_pdf(
                          scene, light_meta, hit1.inst, hit1.prim, &fwd_rcvr1);
                      $if(tri_area_p > 0.0f) {
                        const Float cos_l = max(abs(dot(dg.ng, -next_d)), 1.0e-6f);
                        const Float3 d_tri = dg.p - hit0_rcvr_p;
                        const Float dist_sq = max(dot(d_tri, d_tri), 1.0e-12f);
                        const Float l_pdf_w = tri_area_p * dist_sq / cos_l;
                        mis_w = next_pdf / max(next_pdf + l_pdf_w, 1.0e-12f);
                      };
                    };
                    L += sanitize_radiance(next_beta * em1 * mis_w, allow_signed);
                  };
                }
                const Bool can_pass1 =
                    !eval_hist1.terminate_on_next_surface() &
                    (bidir_pool_has_transparent(pool) | allow_portals);
                $if(can_pass1 & (pool.count() > 0u)) {
                  const Float3 u3 = rng.next_float3();
                  const auto bs = bidir_bsdf_sample(
                      surf_ctx, sd, pool, u3, physical_radiance, &transforms);
                  const Bool is_tr =
                      bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
                  const Bool non_adv = is_tr | bs.is_portal;
                  const Float3 cb = sanitize_radiance(next_beta * bs.weight, allow_signed);
                  $if(bs.valid & non_adv & (bs.pdf_w > 0.0f) &
                      is_finite3(cb) & !is_zero_radiance(cb, allow_signed)) {
                    const SurfaceHistory nh1 = eval_hist1.scatter(bs.label, sd.flag, limits);
                    const Bool portal_skip =
                        bs.is_portal | (nh1.portal_bounce() > eval_hist1.portal_bounce());
                    next_d = bs.wo;
                    next_o = select(
                        offset_ray_origin_dir(next_o + next_d * hit_t1, dg.ng, next_d),
                        bs.portal_p, bs.is_portal);
                    next_beta = cb;
                    next_pdf = select(
                        0.0f, next_pdf * bs.pdf_w, !portal_skip & !next_is_delta);
                    next_is_delta = next_is_delta | portal_skip;
                    cont_skip_inst = select(
                        hit1.inst, UInt{kInvalidId}, bs.is_portal & bs.portal_teleported);
                    cont_skip_prim = select(
                        hit1.prim, UInt{kInvalidId}, bs.is_portal & bs.portal_teleported);
                    advance_bidir_ray_cone(
                        next_dP, next_dD, hit_t1, bs.roughness_sq,
                        Bool{true}, bs.is_delta, next_dP, next_dD);
                    bounce_history = nh1;
                    cont1 = true;
                  };
                };
                };
              },
              hit1_eval);
          $if(!cont1) {
            active1 = false;
          };
        };
      };
    };
  };
  return sanitize_radiance(L, scene && bidir_scene_may_have_ray_portal(*scene));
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
  const Bool opaque_bg = params.transparent_background == 0u;
  const Bool allow_bounce1 = (max_depth >= 1u) & (params.max_bounces >= 1u);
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

inline void veach_direct_wave_lane(
    const std::shared_ptr<SceneData> &scene, CameraProjection proj,
    const BidirLightMeta &light_meta, const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam, const BufferVar<float> &splat_rgb,
    UInt first_pixel, UInt pixel_count, UInt first_sample, UInt num_lanes, UInt max_depth,
    PathCoroutineCutPolicy cuts,
    BidirSurfaceContextOptions surf_opts = {}) noexcept {
  const UInt lane = dispatch_x();
  $if(lane >= num_lanes) { $return(); };
  const bool may_have_emissive_mesh =
      std::any_of(scene->material_bindings.begin(), scene->material_bindings.end(),
                  [](const auto &entry) { return (entry.second.flags & material_flag_may_emit) != 0u; });
  const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
  const UInt pix = first_pixel + (lane % pixel_count);
  const UInt sample_id = first_sample + (lane / pixel_count);
  const UInt px = pix % cam.window_w;
  const UInt py = pix / cam.window_w;
  const UInt raster = sensors::full_raster_pixel(cam, px, py);
  const UInt rng_hash = params.seed ^ raster;
  BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts};
  const Bool opaque_bg = params.transparent_background == 0u;
  const Bool allow_bounce1 = (max_depth >= 1u) & (params.max_bounces >= 1u);
  samplers::pcg::Stream rng{
      samplers::pcg::mix(params.seed ^ (pix * 0x9e3779b9u + 31u), sample_id + 1u),
      pix + 3u};
  const Float3 L = veach_trace_direct_sample(
      scene, surf_ctx, light_meta, params, cam, px, py,
      allow_bounce1, opaque_bg, may_have_emissive_mesh,
      rng_hash, sample_id, raster, rng, cuts);
  atomic_splat_rgb(splat_rgb, px, py, cam.window_w, cam.window_h, L, allow_signed);
}

} // namespace psycles::render::detail::bidir
