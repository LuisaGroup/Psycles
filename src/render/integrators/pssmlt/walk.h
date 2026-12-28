#pragma once

#include "../../samplers/dimensions.h"
#include "../../samplers/pcg.h"
#include "../../sensors/pixel_index.h"
#include "state.h"
#include "../../schedule/coro/residency.h"
#include "../transport/bidir/pdf.h"
#include "../transport/bidir/contribution.h"
#include "../transport/bidir/subsurface.h"

namespace psycles::render::detail::pssmlt {

using namespace bidir;

// The lane identifies a bootstrap path or a Markov chain. Its primary
// samples and replay cursor must survive compaction and shadow suspension.
struct Walk {
  const BufferVar<PrimarySampleGpu> &pss;
  const BufferVar<PssmltChainStateGpu> &chains;
  Var<PssmltWalkStateGpu> &ws;
  const BufferFloat &prop_L;
  const UInt &lane;
  const UInt &count;
  float sigma;
  BidirSurfaceContextOptions surf_opts{};

  template<typename Emit>
  void start(float large_prob, const BufferUInt &chain_seeds, const Var<BidirCameraParams> &cam,
             UInt max_bounces, UInt mode, UInt boot_off, UInt batch_seed, UInt sample_iter,
             Emit &&emit) const noexcept {
    prop_L.write(lane * 3u + 0u, 0.0f);
    prop_L.write(lane * 3u + 1u, 0.0f);
    prop_L.write(lane * 3u + 2u, 0.0f);

    Float ux = 0.0f;
    Float uy = 0.0f;
    Float2 lens_u = make_float2(0.0f);
    UInt rseed = 0u;
    $if(mode == 0u) {
      rseed = mlt_boot_seed(batch_seed, boot_off + lane);
      MltReplayStreamAdapter s0{rseed, 0u, kPSSMLTStreams, 0u};
      ux = s0.next_float();
      uy = s0.next_float();
      $if(cam.has_dof != 0u) {
        lens_u = s0.next_float2();
      };
    }
    $elif(mode == 1u) {
      rseed = chain_seeds.read(lane);
      samplers::pcg::Stream rng{samplers::pcg::mix(batch_seed, lane + 0x517cc1b7u), lane + 1u};
      Var<PssmltChainStateGpu> ch{};
      ch.rng_state = rng.state;
      ch.replay_seed = rseed;
      ch.current_iter = 0u;
      ch.last_large_iter = 0u;
      ch.max_used_dim = 0u;
      PssSamplerDsl sampler{pss, lane, count, 0u, 0u, 0u, false, true, rseed, &rng, sigma};
      sampler.reset_samples();
      ch.current_iter = sampler.current_iter;
      ch.last_large_iter = sampler.last_large_step_iter;
      MltStreamAdapter s0{&sampler, 0u, kPSSMLTStreams, 0u};
      ux = s0.next_float();
      uy = s0.next_float();
      $if(cam.has_dof != 0u) {
        lens_u = s0.next_float2();
      };
      ch.max_used_dim = sampler.max_used_dim;
      chains.write(lane, ch);
    }
    $else {
      auto ch = chains.read(lane);
      samplers::pcg::Stream rng{};
      rng.state = ch.rng_state;
      rng.inc = ((lane + 1u) << 1u) | 1u;
      const Bool is_large = rng.next_float() < large_prob;
      PssSamplerDsl sampler{pss, lane, count, ch.current_iter, ch.last_large_iter,
                            ch.max_used_dim, is_large, false, ch.replay_seed, &rng, sigma};
      sampler.start_iteration(is_large);
      MltStreamAdapter s0{&sampler, 0u, kPSSMLTStreams, 0u};
      ux = s0.next_float();
      uy = s0.next_float();
      $if(cam.has_dof != 0u) {
        lens_u = s0.next_float2();
      };
      ch.rng_state = rng.state;
      ch.current_iter = sampler.current_iter;
      ch.last_large_iter = sampler.last_large_step_iter;
      ch.max_used_dim = sampler.max_used_dim;
      ch.large_step = select(0u, 1u, is_large);
      rseed = ch.replay_seed;
      chains.write(lane, ch);
    };

    UInt px = 0u, py = 0u;
    Float2 sub_u = make_float2(0.0f);
    mlt_sample_pixel(cam, ux, uy, px, py, sub_u);
    $if(mode != 0u) {
      auto ch = chains.read(lane);
      ch.prop_px = px;
      ch.prop_py = py;
      chains.write(lane, ch);
    };

    const auto cr = bidir_camera_generate_ray(cam, px, py, sub_u, lens_u);
    $if(cr.valid) {
      ws.ray_o = cr.origin;
      ws.ray_d = cr.dir;
      ws.beta = make_float3(1.0f);
      ws.prev_bsdf_pdf = 0.0f;
      ws.skip_inst = kInvalidId;
      ws.skip_prim = kInvalidId;
      ws.s1_cursor = 0u;
      ws.replay_seed = rseed;
      ws.spec_bounce = 1u;
      ws.history = SurfaceHistory::camera(max_bounces).bits;
      ws.mis_origin_p = make_float3(0.0f);
      ws.packed_mis_ns = 0u;
      ws.mis_receiver_obj = kInvalidId;
      ws.prev_flags = 0u;
      ws.ray_dP = cr.dP;
      ws.ray_dD = cr.dD;
      ws.sample_iter = sample_iter;
      ws.full_pixel_idx = sensors::full_raster_pixel(cam, px, py);
      ws.min_bsdf_pdf = std::numeric_limits<float>::max();
      emit();
    };
  }

  template<typename Emit, typename EmitSame, typename Shadow, typename EmitSss = std::nullptr_t>
  void shade(const std::shared_ptr<SceneData> &scene, CameraProjection proj,
             const BidirLightMeta &light_meta, const Var<RenderKernelParameters> &params,
             UInt depth, UInt /*max_depth*/, Bool is_replay, Bool write_pss,
             const Var<WfTraceHitGpu> &hit, Emit &&emit, EmitSame &&emit_same,
             Shadow &&emit_shadow, EmitSss &&emit_sss = nullptr) const noexcept {
    const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
    const Float3 ray_o = ws.ray_o;
    const Float3 ray_d = ws.ray_d;
    const Float3 beta = ws.beta;
    const Bool spec_bounce = ws.spec_bounce != 0u;
    const SurfaceHistory history{ws.history};
    const Bool is_primary_cam =
        (depth == 0u) & (history.transparent_bounce() == 0u) & (history.portal_bounce() == 0u);
    const Bool ao_bounce =
        surf_opts.ambient_occlusion_bounce_approximation
            ? bidir_is_ao_bounce(history, params)
            : Bool{false};
    const Float ray_tmax =
        surf_opts.ambient_occlusion_bounce_approximation
            ? bidir_ao_ray_tmax(scene, params, ao_bounce, ws.mis_receiver_obj)
            : Float{kInfDist};
    const Bool opaque_bg = params.transparent_background == 0u;
    const Bool prev_valid_mis = (ws.prev_flags & 1u) != 0u;
    const Bool prev_has_trans = (ws.prev_flags & 2u) != 0u;
    const auto fwd_rcvr = make_forward_receiver_context(
        prev_valid_mis, ws.mis_origin_p, bidir_unpack_octahedral_normal(ws.packed_mis_ns),
        prev_has_trans, ws.mis_receiver_obj, history.traversal_visibility(), is_primary_cam)
        .with_history(history);
    const auto hit_light = [&](const Float3 &value) {
      const Float3 sv = sanitize_radiance(value, allow_signed);
      const auto contribution = Contribution::emission(sv, history);
      wf_atomic_add_rgb3(prop_L, lane, contribution.resolve(params, allow_signed), allow_signed);
    };

    const Float tri_t = select(ray_tmax, hit.t, hit.hit != 0u);
    Bool terminated_by_analytic = false;
    $if(!ao_bounce) {
      $if(is_primary_cam) {
        const auto al = bidir_accumulate_forward_analytic_lights(
            scene, light_meta, params, ray_o, ray_d, tri_t, history, Bool{false}, &fwd_rcvr);
        $if(!is_zero_radiance(al.radiance, allow_signed)) {
          hit_light(beta * al.radiance);
        };
        terminated_by_analytic = al.terminated;
      }
      $else {
        const auto al_hit = bidir_intersect_analytic_area_light(
            scene, light_meta, params, ray_o, ray_d, tri_t, history, prev_has_trans, &fwd_rcvr);
        $if(al_hit.valid) {
          Float mis_w = 1.0f;
          $if(!spec_bounce & al_hit.use_mis & (al_hit.pdf_pos > 0.0f)) {
            const Float cos_l = max(abs(dot(al_hit.ng, -ray_d)), 1.0e-6f);
            const Float3 d_al = al_hit.hit_p - ws.mis_origin_p;
            const Float dist_sq = select(
                al_hit.t * al_hit.t, max(dot(d_al, d_al), 1.0e-12f), prev_valid_mis);
            const Float l_pdf_w = al_hit.pdf_pos * dist_sq / cos_l;
            mis_w = ws.prev_bsdf_pdf / max(ws.prev_bsdf_pdf + l_pdf_w, 1.0e-12f);
          };
          hit_light(beta * al_hit.Le * mis_w);
          terminated_by_analytic = true;
        };
      };
    };
    $if(!terminated_by_analytic) {
      $if(hit.hit == 0u) {
      Var<BidirDistantLightHit> dist_hit{};
      dist_hit.valid = false;
      $if(!ao_bounce) {
        dist_hit = bidir_intersect_distant_light(
            scene, light_meta, params, ray_o, ray_d, history, &fwd_rcvr);
      };
      $if(dist_hit.valid) {
        Float mis_w = 1.0f;
        $if(!spec_bounce & dist_hit.use_mis & (dist_hit.pdf_dir > 0.0f)) {
          mis_w = ws.prev_bsdf_pdf / max(ws.prev_bsdf_pdf + dist_hit.pdf_dir, 1.0e-12f);
        };
        hit_light(beta * dist_hit.Le * mis_w);
      }
      $elif(opaque_bg | !history.transparent_background()) {
        if (light_meta.has_background) {
          const UInt env_lcg = bidir_shader_lcg_state(
              ws.replay_seed, history.rng_offset(), ws.sample_iter);
          Float3 env_L = bidir_eval_env_radiance(
              scene, light_meta, params, ray_o, ray_d, history,
              BackgroundEvaluation::forward, &fwd_rcvr, ws.ray_dD, env_lcg);
          $if(ao_bounce) {
            env_L *= params.ambient_occlusion_factor;
          };
          $if(!is_zero_radiance(env_L, allow_signed)) {
            Float mis_w = 1.0f;
            const Bool env_linked =
                scene->has_shadow_links
                    ? uses_linked_shadows(*scene, UInt{scene->source_background_object_index})
                    : Bool{false};
            const Bool env_use_mis =
                Bool{(light_meta.has_env_in_dist != 0u) &&
                     ((scene->background_shader_flags & shaders::shader_use_mis) != 0u)} &
                !env_linked;
            $if(!ao_bounce & !spec_bounce & env_use_mis) {
              const Float l_pdf = bidir_env_forward_pdf_dir(
                  scene, light_meta, params, ray_o, ray_d, &fwd_rcvr);
              $if(l_pdf > 0.0f) {
                mis_w = ws.prev_bsdf_pdf / max(ws.prev_bsdf_pdf + l_pdf, 1.0e-12f);
              };
            };
            hit_light(beta * env_L * mis_w);
          };
        }
      };
    }
    $else {
      Bool ao_term_imm = false;
      UInt ao_def_flags = 0u;
      if (surf_opts.ambient_occlusion_bounce_approximation) {
        $if(ao_bounce) {
          bidir_ao_surface_decision(
              scene, ao_bounce, hit.inst, hit.prim, ao_term_imm, ao_def_flags);
        };
      }
      $if(!ao_term_imm) {
      const SurfaceHistory eval_hist =
          surf_opts.ambient_occlusion_bounce_approximation
              ? history.with_flags(ao_def_flags)
              : history;
      samplers::pcg::Stream rng{};
      UInt cur_iter = 0u, last_large = 0u, max_dim = 0u;
      Bool is_large = false;
      $if(write_pss) {
        const auto ch = chains.read(lane);
        rng.state = ch.rng_state;
        rng.inc = ((lane + 1u) << 1u) | 1u;
        cur_iter = ch.current_iter;
        last_large = ch.last_large_iter;
        max_dim = ch.max_used_dim;
        is_large = ch.large_step != 0u;
      };
      PssSamplerDsl sampler{pss, lane, count, cur_iter, last_large, max_dim,
                            is_large, is_replay, ws.replay_seed, &rng, sigma};
      const MltWalkStream next_rand{sampler, write_pss, ws.s1_cursor, 1u, kPSSMLTStreams};

      const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
      const Float3 hit_p = ray_o + ray_d * hit.t;
      const Float3 wi = -ray_d;
      Float3 next_o = make_float3(0.0f);
      Float3 next_d = make_float3(0.0f);
      Float3 next_beta = make_float3(0.0f);
      Float next_pdf = 0.0f;
      Bool next_spec = false;
      Bool next_same_depth = false;
      Bool keep_going = false;
      Float next_min_bsdf_pdf = ws.min_bsdf_pdf;
      UInt2 next_history = eval_hist.bits;
      Float3 next_mis_p = ws.mis_origin_p;
      UInt next_mis_ns = ws.packed_mis_ns;
      UInt next_mis_obj = ws.mis_receiver_obj;
      UInt next_prev_flags = ws.prev_flags;
      Float next_dP = ws.ray_dP;
      Float next_dD = ws.ray_dD;
      UInt next_skip_inst = hit.inst;
      UInt next_skip_prim = hit.prim;
      BidirSubsurfaceRequest sss_req{};

      BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts};
      const BidirSurfaceEvalInput surf_eval{
          .ray_dP = ws.ray_dP,
          .ray_dD = ws.ray_dD,
          .has_ray_differentials = true,
          .dP_is_at_hit = false,
          .ray_time = kBidirDefaultRayTime,
          .rng_hash = ws.replay_seed,
          .rng_offset = eval_hist.rng_offset(),
          .sample_index = UInt{0u},
          .has_rng = true,
          .full_pixel_idx = ws.full_pixel_idx,
          .record_lod_telemetry = true,
          .lod_telemetry_active = !is_replay,
          .minimum_bsdf_pdf = ws.min_bsdf_pdf,
      };
      const auto limits = bidir_state_limits(params, surf_opts.surface_reflection_limit);
      const Bool allow_portals = Bool{scene && bidir_scene_may_have_ray_portal(*scene)};
      visit_surface_hit(
          scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary, hit.t, eval_hist,
          [&](shaders::ShaderData &sd,
              const shaders::ClosurePool &pool,
              const shaders::TransformState &transforms,
              const shaders::TriangleVertices &verts,
              const shaders::TriangleNormals &norms,
              Bool backfacing) noexcept {
            const auto holdout = bidir_apply_surface_holdout(*scene, sd, eval_hist, beta);
            $if(!holdout.terminated) {
            const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
            const UInt hit_obj = bidir_instance_source_object(scene, hit.inst);
            const Bool has_trans = bidir_pool_has_transmission(pool);
            const auto hs = eval_hist.shader_state();
            const Bool em_vis = bidir_forward_emission_visible(
                *scene, sd.shader, hit_obj, hs.visibility, hs.flag, &fwd_rcvr);
            const Float3 em = bidir_shader_emission_radiance(sd) *
                              bidir_apply_forward_light_contribution(
                                  *scene, hit_obj, hs.visibility, hs.flag);
            $if(em_vis & !is_zero_radiance(em, allow_signed)) {
              Float mis_w = 1.0f;
              const auto faces = sampled_faces(scene, sd, hit.inst);
              const Bool tri_linked =
                  scene->has_shadow_links ? uses_linked_shadows(*scene, hit_obj) : Bool{false};
              const Bool tri_use_mis = faces.samples(backfacing) & !tri_linked;
              $if(!spec_bounce & tri_use_mis) {
                const Float tri_area_p = bidir_emissive_triangle_area_pdf(
                    scene, light_meta, hit.inst, hit.prim, &fwd_rcvr);
                $if(tri_area_p > 0.0f) {
                  const Float cos_l = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                  const Float3 d_tri = dg.p - ws.mis_origin_p;
                  const Float dist_sq = select(
                      hit.t * hit.t, max(dot(d_tri, d_tri), 1.0e-12f), prev_valid_mis);
                  const Float l_pdf_w = tri_area_p * dist_sq / cos_l;
                  mis_w = ws.prev_bsdf_pdf / max(ws.prev_bsdf_pdf + l_pdf_w, 1.0e-12f);
                };
              };
              hit_light(beta * em * mis_w);
            };

            const Bool term_on_next = eval_hist.terminate_on_next_surface();
            const Bool term_after_trans = eval_hist.terminate_after_transparent();
            const Bool can_advance =
                !term_on_next & !term_after_trans & (eval_hist.bounce() < params.max_bounces);
            const Bool can_pass_through =
                !term_on_next & (bidir_pool_has_transparent(pool) | allow_portals);
            const auto record_bsdf_step = [&](const Var<BidirBsdfSample> &bs, Float p_B) noexcept {
              $if(bs.valid & (bs.pdf_w > 0.0f)) {
                const Float3 cb = sanitize_radiance(beta * bs.weight, allow_signed);
                $if(is_finite3(cb) & !is_zero_radiance(cb, allow_signed)) {
                  const Bool is_trans_pass =
                      bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
                  const Bool non_advancing_pass = is_trans_pass | bs.is_portal;
                  $if(can_advance | non_advancing_pass) {
                    const auto next_hist = eval_hist.scatter(bs.label, sd.flag, limits);
                    const Bool portal_skip =
                        bs.is_portal | (next_hist.portal_bounce() > eval_hist.portal_bounce());
                    next_d = bs.wo;
                    next_o = select(
                        offset_ray_origin_dir(hit_p, dg.ng, next_d),
                        bs.portal_p, bs.is_portal);
                    next_beta = cb;
                    next_same_depth = non_advancing_pass;
                    next_min_bsdf_pdf = select(
                        ws.min_bsdf_pdf, min(ws.min_bsdf_pdf, bs.pdf_w),
                        !bs.is_delta & (bs.pdf_w > 0.0f));
                    next_history = next_hist.bits;
                    $if(bs.is_portal & bs.portal_teleported) {
                      next_skip_inst = kInvalidId;
                      next_skip_prim = kInvalidId;
                    };
                    advance_bidir_ray_cone(ws.ray_dP, ws.ray_dD, hit.t, bs.roughness_sq,
                                           non_advancing_pass, bs.is_delta, next_dP, next_dD);
                    $if(non_advancing_pass) {
                      $if(portal_skip) {
                        next_pdf = 0.0f;
                        next_spec = true;
                        next_mis_p = make_float3(0.0f);
                        next_mis_ns = 0u;
                        next_mis_obj = kInvalidId;
                        next_prev_flags = 0u;
                      }
                      $else {
                        next_pdf = select(0.0f, ws.prev_bsdf_pdf * bs.pdf_w, !spec_bounce);
                        next_spec = spec_bounce;
                      };
                    }
                    $else {
                      next_pdf = select(bs.pdf_w / max(p_B, 1.0e-6f), bs.pdf_w, bs.is_delta);
                      next_spec = bs.is_delta;
                      next_mis_p = hit_p;
                      next_mis_ns = bidir_pack_octahedral_normal(dg.ns);
                      next_mis_obj = hit_obj;
                      next_prev_flags = 1u | select(0u, 2u, has_trans);
                    };
                    keep_going = true;
                  };
                };
              };
            };
            $if((pool.count() > 0u) & (can_advance | can_pass_through)) {
              if (bidir_scene_has_subsurface(*scene)) {
                $if(can_advance & bidir_pool_has_bssrdf(*scene, pool)) {
                  const Float3 u3 = samplers::draw_zyx(next_rand);
                  const auto pick = bsdf::pick_closure(sd, u3, physical_radiance.domain);
                  sss_req = bidir_extract_picked_subsurface(
                      *scene, sd, pool, pick, hit_p, dg.ng, dg.ns, wi, hit.inst, hit.prim,
                      backfacing, eval_hist.bits, ws.replay_seed, UInt{0u});
                  $if(!sss_req.active) {
                    const Float p_B = bidir_pool_bsdf_selection_prob(*scene, sd, pool);
                    $if(p_B > 1.0e-6f) {
                      $if(bidir_pool_has_connectable_bsdf(pool) & (light_meta.light_dist_count > 0u)) {
                        const Float u_l = next_rand();
                        const Float2 u_2d = samplers::draw_yx(next_rand);
                        const auto rcvr = make_shading_receiver_context(
                            hit_p, dg.ns, has_trans, hit_obj, eval_hist.traversal_visibility(),
                            Bool{true}, is_primary_cam, eval_hist.bounce())
                            .with_history(eval_hist);
                        const auto li = bidir_light_sample_li(
                            scene, light_meta, params, hit_p, u_l, u_2d, nullptr, &rcvr);
                        $if(li.valid & (li.pdf_solid > 0.0f)) {
                          const auto ev = bidir_bsdf_eval(
                              surf_ctx, sd, pool, li.wi, physical_radiance, li.shader_flags, li.light_obj);
                          $if(!is_zero_radiance(ev.f_cos, allow_signed)) {
                            const Float cond_ev_pdf = ev.pdf_w / p_B;
                            const Float mis_w = select(
                                li.pdf_solid / max(li.pdf_solid + cond_ev_pdf, 1.0e-12f),
                                1.0f, li.is_delta | !li.use_mis);
                            const Float3 contrib = sanitize_radiance(
                                (beta / p_B) * ev.f_cos * li.Le * (mis_w / li.pdf_solid), allow_signed);
                            record_shadow_direction(
                                emit_shadow,
                                hit_p, dg.ng, hit.inst, hit.prim,
                                li.wi, li.dist, li.shadow_inst, li.shadow_prim, li.is_infinite,
                                lane, Bool{false}, Contribution{contrib, eval_hist.bounce()},
                                eval_hist.bits, allow_signed);
                          };
                        };
                      };
                      const auto bs = bidir_bsdf_sample_picked(
                          surf_ctx, sd, pool, pick, physical_radiance, &transforms);
                      record_bsdf_step(bs, p_B);
                    };
                  };
                }
                $else {
                  $if(can_advance & bidir_pool_has_connectable_bsdf(pool) &
                      (light_meta.light_dist_count > 0u)) {
                    const Float u_l = next_rand();
                    const Float2 u_2d = samplers::draw_yx(next_rand);
                    const auto rcvr = make_shading_receiver_context(
                        hit_p, dg.ns, has_trans, hit_obj, eval_hist.traversal_visibility(),
                        Bool{true}, is_primary_cam, eval_hist.bounce())
                        .with_history(eval_hist);
                    const auto li = bidir_light_sample_li(
                        scene, light_meta, params, hit_p, u_l, u_2d, nullptr, &rcvr);
                    $if(li.valid & (li.pdf_solid > 0.0f)) {
                      const auto ev = bidir_bsdf_eval(
                          surf_ctx, sd, pool, li.wi, physical_radiance, li.shader_flags, li.light_obj);
                      $if(!is_zero_radiance(ev.f_cos, allow_signed)) {
                        const Float mis_w = select(
                            li.pdf_solid / max(li.pdf_solid + ev.pdf_w, 1.0e-12f),
                            1.0f, li.is_delta | !li.use_mis);
                        const Float3 contrib = sanitize_radiance(
                            beta * ev.f_cos * li.Le * (mis_w / li.pdf_solid), allow_signed);
                        record_shadow_direction(
                            emit_shadow,
                            hit_p, dg.ng, hit.inst, hit.prim,
                            li.wi, li.dist, li.shadow_inst, li.shadow_prim, li.is_infinite,
                            lane, Bool{false}, Contribution{contrib, eval_hist.bounce()},
                            eval_hist.bits, allow_signed);
                      };
                    };
                  };
                  const Float3 u3 = samplers::draw_zyx(next_rand);
                  const auto bs = bidir_bsdf_sample(
                      surf_ctx, sd, pool, u3, physical_radiance, &transforms);
                  record_bsdf_step(bs, Float{1.0f});
                };
              } else {
                $if(can_advance & bidir_pool_has_connectable_bsdf(pool) &
                    (light_meta.light_dist_count > 0u)) {
                  const Float u_l = next_rand();
                  const Float2 u_2d = samplers::draw_yx(next_rand);
                  const auto rcvr = make_shading_receiver_context(
                      hit_p, dg.ns, has_trans, hit_obj, eval_hist.traversal_visibility(),
                      Bool{true}, is_primary_cam, eval_hist.bounce())
                      .with_history(eval_hist);
                  const auto li = bidir_light_sample_li(
                      scene, light_meta, params, hit_p, u_l, u_2d, nullptr, &rcvr);
                  $if(li.valid & (li.pdf_solid > 0.0f)) {
                    const auto ev = bidir_bsdf_eval(
                        surf_ctx, sd, pool, li.wi, physical_radiance, li.shader_flags, li.light_obj);
                    $if(!is_zero_radiance(ev.f_cos, allow_signed)) {
                      const Float mis_w = select(
                          li.pdf_solid / max(li.pdf_solid + ev.pdf_w, 1.0e-12f),
                          1.0f, li.is_delta | !li.use_mis);
                      const Float3 contrib = sanitize_radiance(
                          beta * ev.f_cos * li.Le * (mis_w / li.pdf_solid), allow_signed);
                      record_shadow_direction(
                          emit_shadow,
                          hit_p, dg.ng, hit.inst, hit.prim,
                          li.wi, li.dist, li.shadow_inst, li.shadow_prim, li.is_infinite,
                          lane, Bool{false}, Contribution{contrib, eval_hist.bounce()},
                          eval_hist.bits, allow_signed);
                    };
                  };
                };
                const Float3 u3 = samplers::draw_zyx(next_rand);
                const auto bs = bidir_bsdf_sample(
                    surf_ctx, sd, pool, u3, physical_radiance, &transforms);
                record_bsdf_step(bs, Float{1.0f});
              }
            };
            };
          },
          surf_eval);

      if (bidir_scene_has_subsurface(*scene)) {
        if constexpr (!std::is_same_v<std::decay_t<EmitSss>, std::nullptr_t>) {
          $if(sss_req.active) {
            Var<PssmltSubsurfaceItemGpu> item{};
            item.entry_p = sss_req.entry_p;
            item.hit_t = hit.t;
            item.entry_ng = sss_req.entry_ng;
            item.ior = sss_req.ior;
            item.entry_ns = sss_req.entry_ns;
            item.roughness = sss_req.roughness;
            item.wi = sss_req.wi;
            item.anisotropy = sss_req.anisotropy;
            item.entry_weight = sss_req.entry_weight;
            item.lane = lane;
            item.albedo = sss_req.albedo;
            item.entry_inst = sss_req.entry_inst;
            item.radius = sss_req.radius;
            item.entry_prim = sss_req.entry_prim;
            item.bssrdf_normal = sss_req.bssrdf_normal;
            item.packed_meta = (sss_req.method & 0xffu) |
                               ((sss_req.diffusion_table & 0xffffu) << 8u) |
                               select(0u, 1u << 24u, sss_req.backfacing);
            item.u_entry = samplers::draw_2d(next_rand);
            item.u_res = next_rand();
            item.u_nee_l = next_rand();
            item.u_nee_2d = samplers::draw_yx(next_rand);
            item.u_exit_bsdf = samplers::draw_2d(next_rand);
            item.replay_seed = ws.replay_seed;
            item.history_bits = eval_hist.bits;
            item.min_bsdf_pdf = ws.min_bsdf_pdf;
            emit_sss(item);
          };
        } else {
        $if(sss_req.active) {
          const Float2 u_entry = samplers::draw_2d(next_rand);
          const Float u_res = next_rand();
          const Float u_nee_l = next_rand();
          const Float2 u_nee_2d = samplers::draw_yx(next_rand);
          const Float2 u_exit_bsdf = samplers::draw_2d(next_rand);
          // Overflow dimensions are always >= kMaxPSSDims: mutations draw
          // directly from step_rng while bootstrap/replay hash replay_seed.
          const auto draw_ov = [&](UInt ov_dim) noexcept -> Float {
            Float u = 0.0f;
            $if(write_pss & !is_replay) { u = rng.next_float(); }
            $else { u = samplers::pcg::sample(ws.replay_seed, ov_dim); };
            return u;
          };
          const UInt ov_base = kMaxPSSDims + depth * 1540u;
          const UInt lcg_seed =
              cast<luisa::uint>(draw_ov(ov_base) * 16777216.0f) ^ (depth * 0x9e3779b9u);
          const auto exit = bidir_run_subsurface_transport(
              scene, surf_ctx, params, sss_req, u_entry, u_res, lcg_seed,
              [&](UInt step, UInt slot) noexcept {
                return draw_ov(ov_base + 1u + step * 6u + slot);
              });
          $if(exit.valid) {
            const Float3 exit_beta = sanitize_radiance(
                beta * sss_req.entry_weight * exit.walk_throughput, allow_signed);
            const SurfaceHistory exit_hist = eval_hist.subsurface_exit();
            const UInt exit_vis = exit_hist.traversal_visibility();
            const UInt exit_obj = bidir_instance_source_object(scene, exit.inst);
            if (light_meta.light_dist_count > 0u) {
              $if(!is_zero_radiance(exit_beta, allow_signed)) {
                const auto rcvr = make_shading_receiver_context(
                    exit.p, exit.normal, Bool{false}, exit_obj,
                    exit_vis, Bool{true}, is_primary_cam, exit_hist.bounce())
                    .with_history(exit_hist);
                const auto li = bidir_light_sample_li(
                    scene, light_meta, params, exit.p, u_nee_l, u_nee_2d, nullptr, &rcvr);
                $if(li.valid & (li.pdf_solid > 0.0f) & (dot(exit.ng, li.wi) > 0.0f)) {
                  const auto ev = bidir_eval_subsurface_exit(
                      surf_ctx, exit.p, exit.ng, exit.ns, exit.normal,
                      exit.bump_map_correction, exit.diffusion_table, exit.walk_dir,
                      li.wi, physical_radiance, li.shader_flags, li.light_obj);
                  $if(!is_zero_radiance(ev.f_cos, allow_signed) & (ev.pdf_w > 0.0f)) {
                    const Float mis_w = select(
                        li.pdf_solid / max(li.pdf_solid + ev.pdf_w, 1.0e-12f),
                        1.0f, li.is_delta | !li.use_mis);
                    const Float3 contrib = sanitize_radiance(
                        exit_beta * ev.f_cos * li.Le * (mis_w / li.pdf_solid), allow_signed);
                    $if(!is_zero_radiance(contrib, allow_signed)) {
                      record_shadow_direction(
                          emit_shadow,
                          exit.p, exit.ng, exit.inst, exit.prim,
                          li.wi, li.dist, li.shadow_inst, li.shadow_prim, li.is_infinite,
                          lane, Bool{false}, Contribution{contrib, exit_hist.bounce()},
                          exit_hist.bits, allow_signed);
                    };
                  };
                };
              };
            }
            const auto bs_exit = bidir_sample_subsurface_exit(
                surf_ctx, exit, u_exit_bsdf, physical_radiance);
            const Float3 cb = sanitize_radiance(exit_beta * bs_exit.weight, allow_signed);
            $if(bs_exit.valid & (bs_exit.pdf_w > 0.0f) & !is_zero_radiance(cb, allow_signed)) {
              next_d = bs_exit.wo;
              next_o = offset_ray_origin_dir(exit.p, exit.ng, next_d);
              next_beta = cb;
              next_pdf = bs_exit.pdf_w;
              next_spec = false;
              next_same_depth = false;
              next_skip_inst = exit.inst;
              next_skip_prim = exit.prim;
              next_min_bsdf_pdf = min(ws.min_bsdf_pdf, bs_exit.pdf_w);
              next_history = exit_hist.scatter(bs_exit.label, UInt{0u}, limits).bits;
              advance_bidir_ray_cone(
                  ws.ray_dP, ws.ray_dD, hit.t, 1.0f,
                  Bool{false}, Bool{false}, next_dP, next_dD);
              next_mis_p = exit.p;
              next_mis_ns = bidir_pack_octahedral_normal(exit.normal);
              next_mis_obj = exit_obj;
              next_prev_flags = 1u;
              keep_going = true;
            };
          };
        };
        }
      }

      $if(keep_going) {
        const SurfaceHistory next_hist_s{next_history};
        $if(next_same_depth) {
          ws.ray_o = next_o;
          ws.ray_d = next_d;
          ws.beta = next_beta;
          ws.prev_bsdf_pdf = next_pdf;
          ws.spec_bounce = select(0u, 1u, next_spec);
          ws.skip_inst = next_skip_inst;
          ws.skip_prim = next_skip_prim;
          ws.history = next_history;
          ws.min_bsdf_pdf = next_min_bsdf_pdf;
          ws.mis_origin_p = next_mis_p;
          ws.packed_mis_ns = next_mis_ns;
          ws.mis_receiver_obj = next_mis_obj;
          ws.prev_flags = next_prev_flags;
          ws.ray_dP = next_dP;
          ws.ray_dD = next_dD;
          emit_same();
        }
        $elif(next_hist_s.bounce() <= params.max_bounces) {
          Bool alive = true;
          $if(depth >= 3u) {
            const Float q = min(
                0.95f,
                max(0.05f, max_component(abs(next_beta)) / max(max_component(abs(beta)), 1.0e-6f)));
            $if(next_rand() > q) { alive = false; }
            $else { next_beta /= q; };
          };
          $if(alive) {
            ws.ray_o = next_o;
            ws.ray_d = next_d;
            ws.beta = next_beta;
            ws.prev_bsdf_pdf = next_pdf;
            ws.spec_bounce = select(0u, 1u, next_spec);
            ws.skip_inst = next_skip_inst;
            ws.skip_prim = next_skip_prim;
            ws.history = next_history;
            ws.min_bsdf_pdf = next_min_bsdf_pdf;
            ws.mis_origin_p = next_mis_p;
            ws.packed_mis_ns = next_mis_ns;
            ws.mis_receiver_obj = next_mis_obj;
            ws.prev_flags = next_prev_flags;
            ws.ray_dP = next_dP;
            ws.ray_dD = next_dD;
            emit();
          };
        };
      };

      $if(write_pss) {
        auto ch = chains.read(lane);
        ch.rng_state = rng.state;
        ch.max_used_dim = sampler.max_used_dim;
        chains.write(lane, ch);
      };
      }; // $if(!ao_term_imm)
    };
    }; // $if(!terminated_by_analytic)
  }

  // Pure OptiX subsurface ray transport (zero SVM, zero PSS buffer, zero light_meta).
  [[nodiscard]] static Var<PssmltSubsurfaceExitGpu> trace_subsurface(
      const std::shared_ptr<SceneData> &scene,
      BufferVar<PssmltChainStateGpu> &chains,
      const Var<PssmltSubsurfaceItemGpu> &item,
      UInt depth, Bool is_replay, Bool write_pss) noexcept {
    const UInt lane = item.lane;
    samplers::pcg::Stream rng{};
    const Bool use_step_rng = write_pss & !is_replay;
    $if(use_step_rng) {
      const auto ch = chains.read(lane);
      rng.state = ch.rng_state;
      rng.inc = ((lane + 1u) << 1u) | 1u;
    };

    BidirSubsurfaceRequest sss_req{};
    sss_req.active = true;
    sss_req.entry_p = item.entry_p;
    sss_req.entry_ng = item.entry_ng;
    sss_req.entry_ns = item.entry_ns;
    sss_req.wi = item.wi;
    sss_req.entry_inst = item.entry_inst;
    sss_req.entry_prim = item.entry_prim;
    sss_req.backfacing = (item.packed_meta & (1u << 24u)) != 0u;
    sss_req.entry_weight = item.entry_weight;
    sss_req.albedo = item.albedo;
    sss_req.radius = item.radius;
    sss_req.bssrdf_normal = item.bssrdf_normal;
    sss_req.ior = item.ior;
    sss_req.roughness = item.roughness;
    sss_req.anisotropy = item.anisotropy;
    sss_req.method = item.packed_meta & 0xffu;
    sss_req.diffusion_table = (item.packed_meta >> 8u) & 0xffffu;
    sss_req.history_bits = item.history_bits;
    sss_req.rng_hash = item.replay_seed;
    sss_req.sample_index = UInt{0u};

    const auto draw_ov = [&](UInt ov_dim) noexcept -> Float {
      Float u = 0.0f;
      $if(use_step_rng) { u = rng.next_float(); }
      $else { u = samplers::pcg::sample(item.replay_seed, ov_dim); };
      return u;
    };
    const UInt ov_base = kMaxPSSDims + depth * 1540u;
    const UInt lcg_seed =
        cast<luisa::uint>(draw_ov(ov_base) * 16777216.0f) ^ (depth * 0x9e3779b9u);
    const auto raw = bidir_trace_subsurface_transport(
        scene, sss_req, item.u_entry, item.u_res, lcg_seed,
        [&](UInt step, UInt slot) noexcept {
          return draw_ov(ov_base + 1u + step * 6u + slot);
        });

    $if(use_step_rng) {
      auto ch = chains.read(lane);
      ch.rng_state = rng.state;
      chains.write(lane, ch);
    };

    Var<PssmltSubsurfaceExitGpu> out{};
    out.thr = raw.thr;
    out.inst = select(UInt{kInvalidId}, raw.inst, raw.hit);
    out.ray_o = raw.ray_o;
    out.prim = raw.prim;
    out.ray_d = raw.ray_d;
    out.ray_t = raw.ray_t;
    out.bary = raw.bary;
    return out;
  }

  // Pure Compute subsurface exit finalization (BSSRDF bump SVM + NEE + exit BSDF + RR).
  template<typename Emit, typename Shadow>
  void shade_subsurface_exit(const std::shared_ptr<SceneData> &scene, CameraProjection proj,
                             const BidirLightMeta &light_meta, const Var<RenderKernelParameters> &params,
                             UInt depth, Bool is_replay, Bool write_pss,
                             const Var<PssmltSubsurfaceItemGpu> &item,
                             const Var<PssmltSubsurfaceExitGpu> &raw_gpu,
                             Emit &&emit, Shadow &&emit_shadow) const noexcept {
    const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
    const Float3 beta = ws.beta;
    const SurfaceHistory eval_hist{item.history_bits};
    const Bool is_primary_cam =
        (depth == 0u) & (eval_hist.transparent_bounce() == 0u) & (eval_hist.portal_bounce() == 0u);
    BidirSubsurfaceRawExit raw{};
    raw.hit = raw_gpu.inst != kInvalidId;
    raw.inst = raw_gpu.inst;
    raw.prim = raw_gpu.prim;
    raw.bary = raw_gpu.bary;
    raw.thr = raw_gpu.thr;
    raw.ray_o = raw_gpu.ray_o;
    raw.ray_d = raw_gpu.ray_d;
    raw.ray_t = raw_gpu.ray_t;

    BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts};
    const auto limits = bidir_state_limits(params, surf_opts.surface_reflection_limit);
    const UInt diffusion_table = (item.packed_meta >> 8u) & 0xffffu;
    const auto exit = bidir_finalize_subsurface_exit(
        scene, surf_ctx, params, raw, item.history_bits, item.replay_seed,
        UInt{0u}, diffusion_table);
    $if(exit.valid) {
      const Float3 exit_beta = sanitize_radiance(
          beta * item.entry_weight * exit.walk_throughput, allow_signed);
      const SurfaceHistory exit_hist = eval_hist.subsurface_exit();
      const UInt exit_vis = exit_hist.traversal_visibility();
      const UInt exit_obj = bidir_instance_source_object(scene, exit.inst);
      if (light_meta.light_dist_count > 0u) {
        $if(!is_zero_radiance(exit_beta, allow_signed)) {
          const auto rcvr = make_shading_receiver_context(
              exit.p, exit.normal, Bool{false}, exit_obj,
              exit_vis, Bool{true}, is_primary_cam, exit_hist.bounce())
              .with_history(exit_hist);
          const auto li = bidir_light_sample_li(
              scene, light_meta, params, exit.p, item.u_nee_l, item.u_nee_2d, nullptr, &rcvr);
          $if(li.valid & (li.pdf_solid > 0.0f) & (dot(exit.ng, li.wi) > 0.0f)) {
            const auto ev = bidir_eval_subsurface_exit(
                surf_ctx, exit.p, exit.ng, exit.ns, exit.normal,
                exit.bump_map_correction, exit.diffusion_table, exit.walk_dir,
                li.wi, physical_radiance, li.shader_flags, li.light_obj);
            $if(!is_zero_radiance(ev.f_cos, allow_signed) & (ev.pdf_w > 0.0f)) {
              const Float mis_w = select(
                  li.pdf_solid / max(li.pdf_solid + ev.pdf_w, 1.0e-12f),
                  1.0f, li.is_delta | !li.use_mis);
              const Float3 contrib = sanitize_radiance(
                  exit_beta * ev.f_cos * li.Le * (mis_w / li.pdf_solid), allow_signed);
              $if(!is_zero_radiance(contrib, allow_signed)) {
                record_shadow_direction(
                    emit_shadow,
                    exit.p, exit.ng, exit.inst, exit.prim,
                    li.wi, li.dist, li.shadow_inst, li.shadow_prim, li.is_infinite,
                    lane, Bool{false}, Contribution{contrib, exit_hist.bounce()},
                    exit_hist.bits, allow_signed);
              };
            };
          };
        };
      }
      const auto bs_exit = bidir_sample_subsurface_exit(
          surf_ctx, exit, item.u_exit_bsdf, physical_radiance);
      Float3 next_beta = sanitize_radiance(exit_beta * bs_exit.weight, allow_signed);
      $if(bs_exit.valid & (bs_exit.pdf_w > 0.0f) & !is_zero_radiance(next_beta, allow_signed)) {
        const SurfaceHistory next_hist = exit_hist.scatter(bs_exit.label, UInt{0u}, limits);
        $if(next_hist.bounce() <= params.max_bounces) {
          Bool alive = true;
          $if(depth >= 3u) {
            samplers::pcg::Stream rng{};
            UInt cur_iter = 0u, last_large = 0u, max_dim = 0u;
            Bool is_large = false;
            $if(write_pss) {
              const auto ch = chains.read(lane);
              rng.state = ch.rng_state;
              rng.inc = ((lane + 1u) << 1u) | 1u;
              cur_iter = ch.current_iter;
              last_large = ch.last_large_iter;
              max_dim = ch.max_used_dim;
              is_large = ch.large_step != 0u;
            };
            PssSamplerDsl sampler{pss, lane, count, cur_iter, last_large, max_dim,
                                  is_large, is_replay, ws.replay_seed, &rng, sigma};
            const MltWalkStream next_rand{sampler, write_pss, ws.s1_cursor, 1u, kPSSMLTStreams};
            const Float q = min(
                0.95f,
                max(0.05f, max_component(abs(next_beta)) / max(max_component(abs(beta)), 1.0e-6f)));
            $if(next_rand() > q) { alive = false; }
            $else { next_beta /= q; };
            $if(write_pss) {
              auto ch = chains.read(lane);
              ch.rng_state = rng.state;
              ch.max_used_dim = sampler.max_used_dim;
              chains.write(lane, ch);
            };
          };
          $if(alive) {
            Float next_dP = ws.ray_dP;
            Float next_dD = ws.ray_dD;
            advance_bidir_ray_cone(
                ws.ray_dP, ws.ray_dD, item.hit_t, 1.0f,
                Bool{false}, Bool{false}, next_dP, next_dD);
            ws.ray_d = bs_exit.wo;
            ws.ray_o = offset_ray_origin_dir(exit.p, exit.ng, bs_exit.wo);
            ws.beta = next_beta;
            ws.prev_bsdf_pdf = bs_exit.pdf_w;
            ws.spec_bounce = 0u;
            ws.skip_inst = exit.inst;
            ws.skip_prim = exit.prim;
            ws.history = next_hist.bits;
            ws.min_bsdf_pdf = min(item.min_bsdf_pdf, bs_exit.pdf_w);
            ws.mis_origin_p = exit.p;
            ws.packed_mis_ns = bidir_pack_octahedral_normal(exit.normal);
            ws.mis_receiver_obj = exit_obj;
            ws.prev_flags = 1u;
            ws.ray_dP = next_dP;
            ws.ray_dD = next_dD;
            emit();
          };
        };
      };
    };
  }
};

} // namespace psycles::render::detail::pssmlt
