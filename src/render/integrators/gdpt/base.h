// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../sensors/pixel_index.h"
#include "../../schedule/coro/residency.h"
#include "../transport/bidir/traversal.h"
#include "../transport/bidir/wavefront.h"
#include "subsurface.h"
#include "../transport/shift/measure.h"

#include <limits>

namespace psycles::render::detail::gdpt {

using luisa::compute::isinf;
using luisa::compute::isnan;

template<typename Emit>
inline void start_base(
    const Var<RenderKernelParameters> &params, const Var<bidir::BidirCameraParams> &cam,
    UInt p_off, UInt p_cnt, UInt sample_first,
    const BufferVar<GdptBaseBounceRecGpu> &recs, const BufferVar<GdptReconnectRecGpu> &rc_recs,
    const BufferFloat &accum_transparency,
    UInt b, UInt s_d, Emit emit) noexcept {
  using namespace bidir;
  const UInt pix = p_off + (b % p_cnt);
  const UInt sample_id = sample_first + (b / p_cnt);
  const UInt px = pix % cam.window_w;
  const UInt py = pix / cam.window_w;
  const UInt raster = sensors::full_raster_pixel(cam, px, py);
  const UInt seed = gdpt_path_seed(params.seed, raster, sample_id);

  Var<GdptReconnectRecGpu> rc0{};
  rc0.rc_depth = kGdptNoReconnect;
  rc0.base_max_d = 0u;
  rc0.flags = 0u;
  rc0.x_k_inst = kInvalidId;
  rc0.x_k_prim = kInvalidId;
  rc0.rc_nee_shader_flags = shaders::shader_use_mis;
  rc0.rc_nee_light_obj = kInvalidId;
  rc_recs.write(b, rc0);

  const UInt rbase = b * s_d;
  UInt i = 0u;
  $while(i < s_d) {
    Var<GdptBaseBounceRecGpu> empty_r{};
    empty_r.flags = 0u;
    empty_r.em_rc_inst = kInvalidId;
    empty_r.em_rc_prim = kInvalidId;
    empty_r.em_rc_shader_flags = shaders::shader_use_mis;
    empty_r.em_rc_light_obj = kInvalidId;
    recs.write(rbase + i, empty_r);
    i += 1u;
  };

  const Float2 sub_u = gdpt_rand_subpixel(seed);
  Float2 lens_u = make_float2(0.0f);
  $if(cam.has_dof != 0u) {
    lens_u = gdpt_rand_lens(seed);
  };
  const auto cr = bidir_camera_generate_ray(cam, px, py, sub_u, lens_u);
  $if(!cr.valid) {
    accum_transparency.atomic(pix).fetch_add(1.0f);
  }
  $else {
    Var<GdptBaseWalkGpu> ws{};
    ws.ray_o = cr.origin;
    ws.ray_d = cr.dir;
    ws.beta = make_float3(1.0f);
    ws.beta_sub = make_float3(1.0f);
    ws.prev_bsdf_pdf = 0.0f;
    ws.prev_p = cr.origin;
    ws.skip_inst = kInvalidId;
    ws.skip_prim = kInvalidId;
    ws.path_seed = seed;
    ws.pixel_idx = pix;
    ws.rc_state = 0u;
    ws.prev_flags = kGdptPrevDelta | kGdptPrevTransBg;
    ws.history = SurfaceHistory::camera(params.max_bounces).bits;
    ws.mis_receiver_obj = kInvalidId;
    ws.ray_dP = cr.dP;
    ws.ray_dD = cr.dD;
    ws.full_pixel_idx = raster;
    ws.min_bsdf_pdf = std::numeric_limits<float>::max();
    emit(ws);
  };
}

template<typename Emit, typename EmitSame, typename Shadow, typename Subsurface>
inline void step_base(
    const std::shared_ptr<SceneData> &scene, CameraProjection proj,
    const bidir::BidirLightMeta &light_meta, const Var<RenderKernelParameters> &params,
    const BufferVar<GdptBaseBounceRecGpu> &recs, const BufferVar<GdptReconnectRecGpu> &rc_recs,
    const BufferFloat &rc_L_deeper, const BufferFloat &rc_base_C_deeper,
    const BufferFloat &accum_primal, const BufferFloat &accum_transparency,
    Var<GdptBaseWalkGpu> &ws,
    const Var<bidir::WfTraceHitGpu> &hit, UInt b, UInt depth, UInt s_d, UInt max_d,
    Float tau_r, Float d_min, bool has_sss, Emit emit, EmitSame emit_same, Shadow shadow, Subsurface subsurface,
    bidir::BidirSurfaceContextOptions surf_opts = {}) noexcept {
  using namespace bidir;
  const UInt rec_idx = b * s_d + depth;
  const Float3 ray_o = ws.ray_o;
  const Float3 ray_d = ws.ray_d;
  const Float3 beta = ws.beta;
  const Float3 beta_sub = ws.beta_sub;
  const Bool prev_is_delta = (ws.prev_flags & kGdptPrevDelta) != 0u;
  const Bool prev_is_rough = (ws.prev_flags & kGdptPrevRough) != 0u;
  const Bool prev_has_trans = (ws.prev_flags & kGdptPrevHasTrans) != 0u;
  const Bool prev_valid_mis = (ws.prev_flags & kGdptPrevValidMis) != 0u;
  const SurfaceHistory cur_history{ws.history};
  const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
  const auto limits = bidir_state_limits(params, surf_opts.surface_reflection_limit);
  const Bool ao_bounce =
      surf_opts.ambient_occlusion_bounce_approximation
          ? bidir_is_ao_bounce(cur_history, params)
          : Bool{false};
  const Bool is_primary_cam =
      (depth == 0u) & (cur_history.transparent_bounce() == 0u) &
      (cur_history.portal_bounce() == 0u);
  const Bool prev_trans_bg = cur_history.transparent_background();
  const UInt rc_state = ws.rc_state;
  const Bool opaque_bg = params.transparent_background == 0u;
  const auto fwd_rcvr = make_forward_receiver_context(
      prev_valid_mis, ws.mis_origin_p, bidir_unpack_octahedral_normal(ws.packed_mis_ns),
      prev_has_trans, ws.mis_receiver_obj, cur_history.traversal_visibility(), is_primary_cam)
      .with_history(cur_history);

  $if(rc_state == 0u) {
    auto rc = rc_recs.read(b);
    rc.base_max_d = depth;
    rc_recs.write(b, rc);
  };

  const Float tri_t = select(kInfDist, hit.t, hit.hit != 0u);
  Var<BidirAnalyticAreaHit> al_hit{};
  al_hit.valid = false;
  Bool terminated_by_analytic = false;
  $if(depth == 0u) {
    const auto al = bidir_accumulate_forward_analytic_lights(
        scene, light_meta, params, ray_o, ray_d, tri_t, cur_history, Bool{false}, &fwd_rcvr);
    const Float3 C_al = sanitize_radiance(beta * al.radiance, allow_signed);
    $if(!is_zero_radiance(C_al, allow_signed)) {
      gdpt_atomic_add_signed_rgb3(accum_primal, ws.pixel_idx, C_al);
      $if(rc_state == 0u) {
        auto rec = recs.read(rec_idx);
        rec.C_em_replay += C_al;
        rec.flags |= kGdptBounceEmReplayValid;
        recs.write(rec_idx, rec);
      };
    };
    terminated_by_analytic = al.terminated;
  }
  $else {
    al_hit = bidir_intersect_analytic_area_light(
        scene, light_meta, params, ray_o, ray_d, tri_t, cur_history, prev_has_trans, &fwd_rcvr);
  };

  auto handle_emission_hit = [&](Float3 Le, Float l_pdf_w, Float3 hit_p,
                                 Float3 hit_ng, Float hit_t,
                                 UInt em_inst, UInt em_prim,
                                 Bool is_finite_em, Bool is_env,
                                 Bool two_sided, Float em_pdf_pos,
                                 UInt em_shader_flags = UInt{shaders::shader_use_mis},
                                 UInt em_light_obj = UInt{kInvalidId}) noexcept {
    Float mis_w = 1.0f;
    $if(!prev_is_delta & (l_pdf_w > 0.0f)) {
      mis_w = ws.prev_bsdf_pdf / max(ws.prev_bsdf_pdf + l_pdf_w, 1.0e-12f);
    };
    const Float3 unit_em = sanitize_radiance(Le * mis_w, allow_signed);
    const Float3 C_em = sanitize_radiance(beta * unit_em, allow_signed);
    $if(!is_zero_radiance(C_em, allow_signed)) {
      gdpt_atomic_add_signed_rgb3(accum_primal, ws.pixel_idx, C_em);
      $if(rc_state == 0u) {
        auto rec = recs.read(rec_idx);
        const Float cos_l = abs(dot(hit_ng, -ray_d));
        const Bool do_em_rc = is_finite_em & (depth >= 1u) & prev_is_rough &
                              shift::accepts(hit_t, cos_l, d_min);
        $if(do_em_rc) {
          rec.em_rc_p = hit_p;
          rec.em_rc_ng = hit_ng;
          rec.em_rc_Le = sanitize_radiance(Le, allow_signed);
          rec.em_rc_prev_p = ws.prev_p;
          rec.em_rc_base_C = C_em;
          rec.em_rc_pdf_pos = em_pdf_pos;
          rec.em_rc_prev_pdf = ws.prev_bsdf_pdf;
          rec.em_rc_inst = em_inst;
          rec.em_rc_prim = em_prim;
          rec.em_rc_shader_flags = em_shader_flags;
          rec.em_rc_light_obj = em_light_obj;
          rec.flags |= kGdptBounceEmRcValid | select(0u, kGdptBounceEmRcTwoSided, two_sided);
        }
        $else {
          rec.C_em_replay += C_em;
          rec.flags |= kGdptBounceEmReplayValid | select(0u, kGdptBounceEmIsEnv, is_env);
        };
        recs.write(rec_idx, rec);
      }
      $elif(rc_state == 2u) {
        auto rc = rc_recs.read(b);
        rc.rc_next_em_Le = sanitize_radiance(Le, allow_signed);
        rc.rc_next_em_l_pdf_w = l_pdf_w;
        rc.rc_next_em_base_C = C_em;
        rc.flags |= kGdptRcNextEmValid;
        rc_recs.write(b, rc);
      }
      $else {
        gdpt_atomic_add_signed_rgb3(rc_base_C_deeper, b, C_em);
        gdpt_atomic_add_signed_rgb3(rc_L_deeper, b, sanitize_radiance(beta_sub * unit_em, allow_signed));
      };
    };
  };

  $if(terminated_by_analytic) {
  }
  $elif(al_hit.valid) {
    const Float cos_l = max(abs(dot(al_hit.ng, -ray_d)), 1.0e-6f);
    const Float3 d_al = al_hit.hit_p - ws.mis_origin_p;
    const Float mis_dist_sq = select(
        al_hit.t * al_hit.t, max(dot(d_al, d_al), 1.0e-12f), prev_valid_mis);
    const Float l_pdf_w = select(
        0.0f, al_hit.pdf_pos * mis_dist_sq / cos_l, al_hit.use_mis);
    const UInt em_prim = select(
        kInvalidId, kAnalyticLightTag | al_hit.light_idx,
        bidir_analytic_light_is_constant_emission(scene, light_meta, al_hit.light_idx));
    UInt al_shader_flags = UInt{shaders::shader_use_mis};
    UInt al_light_obj = UInt{kInvalidId};
    if (scene->light_count > 0u) {
      const auto al_light = scene->light_buffer->read(min(al_hit.light_idx, scene->light_count - 1u));
      al_shader_flags = al_light.source_shader_flags;
      al_light_obj = al_light.source_object_index;
    }
    handle_emission_hit(al_hit.Le, l_pdf_w, al_hit.hit_p, al_hit.ng, al_hit.t,
                        kInvalidId, em_prim, Bool{true}, Bool{false}, Bool{false},
                        select(0.0f, al_hit.pdf_pos, al_hit.use_mis),
                        al_shader_flags, al_light_obj);
  }
  $elif(hit.hit == 0u) {
    $if(!opaque_bg & prev_trans_bg) {
      accum_transparency.atomic(ws.pixel_idx).fetch_add(average_transparency(beta));
    };
    Var<BidirDistantLightHit> dist_hit{};
    $if(!ao_bounce) {
      dist_hit = bidir_intersect_distant_light(
          scene, light_meta, params, ray_o, ray_d, cur_history, &fwd_rcvr);
    };
    $if(dist_hit.valid) {
      handle_emission_hit(dist_hit.Le, select(0.0f, dist_hit.pdf_dir, dist_hit.use_mis),
                          ray_o, -ray_d, kInfDist,
                          kInvalidId, kInvalidId, Bool{false}, Bool{true}, Bool{false},
                          0.0f);
    }
    $elif(opaque_bg | !prev_trans_bg) {
      if (light_meta.has_background) {
        const UInt env_lcg = bidir_shader_lcg_state(
            ws.path_seed, cur_history.rng_offset(), UInt{0u});
        Float3 env_L = bidir_eval_env_radiance(
            scene, light_meta, params, ray_o, ray_d, cur_history,
            BackgroundEvaluation::forward, &fwd_rcvr, ws.ray_dD, env_lcg);
        $if(ao_bounce) {
          env_L = sanitize_radiance(env_L * params.ambient_occlusion_factor, allow_signed);
        };
        const Bool env_linked =
            scene->has_shadow_links
                ? uses_linked_shadows(*scene, UInt{scene->source_background_object_index})
                : Bool{false};
        const Bool env_use_mis =
            Bool{(light_meta.has_env_in_dist != 0u) &&
                 ((scene->background_shader_flags & shaders::shader_use_mis) != 0u)} &
            !env_linked & !ao_bounce;
        const Float l_pdf_w = select(
            0.0f, bidir_env_forward_pdf_dir(scene, light_meta, params, ray_o, ray_d, &fwd_rcvr),
            env_use_mis);
        handle_emission_hit(env_L, l_pdf_w, ray_o, -ray_d, kInfDist,
                            kInvalidId, kInvalidId, Bool{false}, Bool{true}, Bool{false},
                            0.0f);
      }
    };
  }
  $else {
    Bool ao_term_imm = false;
    UInt ao_def_flags = 0u;
    if (surf_opts.ambient_occlusion_bounce_approximation) {
      bidir_ao_surface_decision(scene, ao_bounce, hit.inst, hit.prim, ao_term_imm, ao_def_flags);
    }
    const SurfaceHistory eval_hist =
        surf_opts.ambient_occlusion_bounce_approximation
            ? cur_history.with_flags(ao_def_flags)
            : cur_history;
    const Bool term_on_next = eval_hist.terminate_on_next_surface();
    const Bool term_after_trans = eval_hist.terminate_after_transparent();
    $if(!ao_term_imm) {
    const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
    Float3 hit_p = ray_o + ray_d * hit.t;
    const Float3 wi = -ray_d;
    Float3 next_o = make_float3(0.0f);
    Float3 next_d = make_float3(0.0f);
    Float3 next_beta = make_float3(0.0f);
    Float3 next_beta_sub = beta_sub;
    Float next_pdf = 0.0f;
    Float next_min_pdf = ws.min_bsdf_pdf;
    UInt next_skip_inst = hit.inst;
    UInt next_skip_prim = hit.prim;
    UInt next_prev_flags = 0u;
    UInt next_rc_state = rc_state;
    UInt2 next_history = eval_hist.bits;
    Float3 next_mis_p = ws.mis_origin_p;
    UInt next_mis_ns = ws.packed_mis_ns;
    UInt next_mis_obj = ws.mis_receiver_obj;
    Float next_dP = ws.ray_dP;
    Float next_dD = ws.ray_dD;
    Bool next_same_depth = false;
    Bool keep_going = false;

    BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts};
    const BidirSurfaceEvalInput base_eval{
        .ray_dP = ws.ray_dP,
        .ray_dD = ws.ray_dD,
        .has_ray_differentials = true,
        .dP_is_at_hit = false,
        .ray_time = kBidirDefaultRayTime,
        .rng_hash = ws.path_seed,
        .rng_offset = eval_hist.rng_offset(),
        .sample_index = 0u,
        .has_rng = true,
        .full_pixel_idx = ws.full_pixel_idx,
        .record_lod_telemetry = true,
        .minimum_bsdf_pdf = ws.min_bsdf_pdf,
    };
    visit_surface_hit(
        scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary, hit.t, eval_hist,
        [&](shaders::ShaderData &sd,
            const shaders::ClosurePool &pool,
            const shaders::TransformState &transforms,
            const shaders::TriangleVertices &verts,
            const shaders::TriangleNormals &norms,
            Bool backfacing) noexcept {
          const auto holdout = bidir_apply_surface_holdout(*scene, sd, eval_hist, beta);
          $if(holdout.transparency_add > 0.0f) {
            accum_transparency.atomic(ws.pixel_idx).fetch_add(holdout.transparency_add);
          };
          $if(!holdout.terminated) {
          const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
          hit_p = dg.p;
          const Bool is_curve =
              (sd.type & static_cast<unsigned>(compiler::svm::PRIMITIVE_CURVE)) != 0u;
          const UInt hit_obj = bidir_instance_source_object(scene, hit.inst);
          const Bool has_trans = bidir_pool_has_transmission(pool);
          const auto hs = eval_hist.shader_state();
          const Bool em_vis = bidir_forward_emission_visible(
              *scene, sd.shader, hit_obj, hs.visibility, hs.flag, &fwd_rcvr);
          const Float3 em = bidir_shader_emission_radiance(sd) *
                            bidir_apply_forward_light_contribution(
                                *scene, hit_obj, hs.visibility, hs.flag);
          $if(em_vis & !is_zero_radiance(em, allow_signed)) {
            const auto faces = sampled_faces(scene, sd, hit.inst);
            const Bool tri_linked =
                scene->has_shadow_links ? uses_linked_shadows(*scene, hit_obj) : Bool{false};
            const Bool tri_use_mis = faces.samples(backfacing) & !tri_linked;
            const Float tri_area_p = select(
                0.0f,
                bidir_emissive_triangle_area_pdf(scene, light_meta, hit.inst, hit.prim, &fwd_rcvr),
                tri_use_mis);
            const Float cos_l = max(abs(dot(dg.ng, wi)), 1.0e-6f);
            const Float3 d_tri = hit_p - ws.mis_origin_p;
            const Float mis_dist_sq = select(
                hit.t * hit.t, max(dot(d_tri, d_tri), 1.0e-12f), prev_valid_mis);
            const Float l_pdf_w = tri_area_p * mis_dist_sq / cos_l;
            const UInt em_shader_flags =
                bidir_surface_emissive_shader_flags(scene, hit.inst, sd.shader, tri_use_mis);
            handle_emission_hit(em, l_pdf_w, hit_p, dg.ng, hit.t,
                                hit.inst, hit.prim, Bool{true}, Bool{false},
                                faces.front & faces.back, tri_area_p, em_shader_flags, hit_obj);
          };

          Bool has_bsdf = false;
          Bool has_bssrdf = false;
          Bool is_pure_rough = false;
          partitioned_bsdf::classify(pool, tau_r, has_bsdf, has_bssrdf, is_pure_rough);

          const auto rcvr = make_shading_receiver_context(
              hit_p, dg.ns, has_trans, hit_obj, eval_hist.traversal_visibility(),
              Bool{true}, is_primary_cam, eval_hist.bounce())
              .with_history(eval_hist);

          const auto record_mis_step = [&](const Var<partitioned_bsdf::Sample> &bs,
                                           Bool is_non_adv,
                                           Bool portal_skip,
                                           const SurfaceHistory &nh,
                                           UInt &out_flags,
                                           Float3 &out_p, UInt &out_ns, UInt &out_obj) noexcept {
            const Bool is_trans_pass =
                bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
            advance_bidir_ray_cone(ws.ray_dP, ws.ray_dD, hit.t, bs.roughness_sq,
                                   is_trans_pass | bs.is_portal, bs.is_delta, next_dP, next_dD);
            $if(is_non_adv) {
              $if(portal_skip) {
                out_flags = kGdptPrevDelta | kGdptPrevSameDepth |
                            select(0u, kGdptPrevTransBg, nh.transparent_background());
                out_p = make_float3(0.0f);
                out_ns = 0u;
                out_obj = kInvalidId;
              }
              $else {
                out_flags = select(0u, kGdptPrevDelta, prev_is_delta) |
                            select(0u, kGdptPrevRough, prev_is_rough) |
                            select(0u, kGdptPrevTransBg, nh.transparent_background()) |
                            select(0u, kGdptPrevHasTrans, prev_has_trans) |
                            select(0u, kGdptPrevValidMis, prev_valid_mis) |
                            kGdptPrevSameDepth;
              };
            }
            $else {
              out_flags = select(0u, kGdptPrevDelta, bs.is_delta) |
                          select(0u, kGdptPrevRough, bs.is_rough) |
                          select(0u, kGdptPrevTransBg, nh.transparent_background()) |
                          kGdptPrevValidMis | select(0u, kGdptPrevHasTrans, has_trans);
              out_p = hit_p;
              out_ns = bidir_pack_octahedral_normal(dg.ns);
              out_obj = hit_obj;
            };
          };

          const UInt cur_rng_depth =
              depth + eval_hist.transparent_bounce() * 17u + eval_hist.portal_bounce() * 31u;
          const Bool can_advance = !term_on_next & !term_after_trans & (depth < max_d);
          const Bool can_pass_through =
              !term_on_next & (bidir_pool_has_transparent(pool) | Bool{allow_signed});

          const Bool do_rc = (rc_state == 0u) & (depth >= 1u) & !term_on_next &
                             shift::reconnect_surface(prev_is_rough, is_pure_rough, is_curve,
                                                      hit.t, abs(dot(dg.ng, wi)), d_min);

          $if(do_rc) {
            auto rc = rc_recs.read(b);
            rc.rc_depth = depth;
            rc.x_k_inst = hit.inst;
            rc.x_k_prim = hit.prim;
            rc.x_k_p = hit_p;
            rc.x_k_ng = dg.ng;
            rc.x_k_bary = hit.bary;
            rc.x_prev_p = ws.prev_p;
            rc.prev_bsdf_pdf = ws.prev_bsdf_pdf;
            rc.rc_nee_shader_flags = shaders::shader_use_mis;
            rc.rc_nee_light_obj = kInvalidId;
            rc.flags &= ~(kGdptRcHasBsdfCont | kGdptRcNeeIsDelta);

            $if(can_advance & (light_meta.light_dist_count > 0u)) {
              const Float u_l = gdpt_rand_nee_light(ws.path_seed, cur_rng_depth);
              const Float2 u_2d = gdpt_rand_nee_2d(ws.path_seed, cur_rng_depth);
              const auto li = bidir_light_sample_li(
                  scene, light_meta, params, hit_p, u_l, u_2d, nullptr, &rcvr);
              $if(li.valid & (li.pdf_solid > 0.0f)) {
                const auto ev_r = partitioned_bsdf::evaluate_partition(
                    surf_ctx, sd, pool, li.wi, Bool{true}, tau_r,
                    li.shader_flags, li.light_obj);
                $if(!is_zero_radiance(ev_r.f_cos, allow_signed)) {
                  const Float mis_w = select(
                      li.pdf_solid / max(li.pdf_solid + ev_r.pdf_w, 1.0e-12f),
                      1.0f, li.is_delta | !li.use_mis);
                  const Float3 Le_over_pdf = sanitize_radiance(li.Le / li.pdf_solid, allow_signed);
                  const Float3 contrib_p = sanitize_radiance(beta * ev_r.f_cos * Le_over_pdf * mis_w, allow_signed);
                  $if(!is_zero_radiance(contrib_p, allow_signed)) {
                    rc.rc_nee_wi = li.wi;
                    rc.rc_nee_Le_over_pdf = Le_over_pdf;
                    rc.rc_nee_pdf_solid = li.pdf_solid;
                    rc.rc_nee_base_C = contrib_p;
                    rc.rc_nee_shader_flags = li.shader_flags;
                    rc.rc_nee_light_obj = li.light_obj;
                    rc.flags |= select(0u, kGdptRcNeeIsDelta, li.is_delta | !li.use_mis);

                    const Float3 o = offset_ray_origin_dir(hit_p, dg.ng, li.wi);
                    const Float tmax = select(max(li.dist - 2.0f * kRayEps, 0.0f), kInfDist, li.is_infinite);
                    Var<GdptBaseShadowItemGpu> si{};
                    si.origin = o;
                    si.t_max = tmax;
                    si.dir = li.wi;
                    si.skip_inst0 = hit.inst;
                    si.skip_prim0 = hit.prim;
                    si.skip_inst1 = li.shadow_inst;
                    si.skip_prim1 = li.shadow_prim;
                    si.contrib_primal = contrib_p;
                    si.contrib_sub = make_float3(0.0f);
                    si.base_lane = b;
                    si.depth = depth;
                    si.pixel_idx = ws.pixel_idx;
                    si.target_mode = 1u;
                    si.history = eval_hist.bits;
                    shadow(si);
                  };
                };
              };
            };

            $if(can_advance) {
              const Float3 u3 = gdpt_rand_bsdf(ws.path_seed, cur_rng_depth);
              const auto bs = partitioned_bsdf::sample(surf_ctx, sd, pool, u3, tau_r, &transforms);
              $if(bs.valid & (bs.pdf_w > 0.0f)) {
                const Float3 cb = sanitize_radiance(beta * bs.weight, allow_signed);
                $if(is_finite3(cb) & !is_zero_radiance(cb, allow_signed)) {
                  rc.x_k_wo = bs.wo;
                  rc.x_k_bsdf_pdf = bs.pdf_w;
                  rc.flags |= kGdptRcHasBsdfCont;
                  next_d = bs.wo;
                  next_o = offset_ray_origin_dir(hit_p, dg.ng, next_d);
                  next_beta = cb;
                  next_beta_sub = make_float3(1.0f);
                  next_pdf = bs.pdf_w;
                  next_min_pdf = min(ws.min_bsdf_pdf, bs.pdf_w);
                  const auto nh = eval_hist.scatter(bs.label, sd.flag, limits);
                  next_prev_flags = select(0u, kGdptPrevDelta, bs.is_delta) |
                                    select(0u, kGdptPrevRough, bs.is_rough) |
                                    select(0u, kGdptPrevTransBg, nh.transparent_background());
                  record_mis_step(bs, Bool{false}, Bool{false}, nh, next_prev_flags, next_mis_p, next_mis_ns, next_mis_obj);
                  next_history = nh.bits;
                  next_rc_state = 2u;
                  keep_going = true;
                };
              };
            };
            rc_recs.write(b, rc);
          }
          $elif((can_advance | can_pass_through) & (has_bsdf | has_bssrdf)) {
            if (light_meta.light_dist_count > 0u) {
              $if(can_advance & has_bsdf) {
                const Float u_l = gdpt_rand_nee_light(ws.path_seed, cur_rng_depth);
                const Float2 u_2d = gdpt_rand_nee_2d(ws.path_seed, cur_rng_depth);
                const auto li = bidir_light_sample_li(
                    scene, light_meta, params, hit_p, u_l, u_2d, nullptr, &rcvr);
                $if(li.valid & (li.pdf_solid > 0.0f)) {
                  const auto ev = partitioned_bsdf::evaluate_both(
                      surf_ctx, sd, pool, li.wi, tau_r, li.shader_flags, li.light_obj);
                  const Float mis_r = select(
                      li.pdf_solid / max(li.pdf_solid + ev.pdf_rough, 1.0e-12f),
                      1.0f, li.is_delta | !li.use_mis);
                  const Float mis_s = select(
                      li.pdf_solid / max(li.pdf_solid + ev.pdf_smooth, 1.0e-12f),
                      1.0f, li.is_delta | !li.use_mis);
                  const Float3 unit_nee = sanitize_radiance(
                      (ev.f_rough * mis_r + ev.f_smooth * mis_s) * (li.Le / li.pdf_solid), allow_signed);
                  const Float3 contrib_p = sanitize_radiance(beta * unit_nee, allow_signed);
                  $if(!is_zero_radiance(contrib_p, allow_signed)) {
                    const Float3 o = offset_ray_origin_dir(hit_p, dg.ng, li.wi);
                    const Float tmax = select(max(li.dist - 2.0f * kRayEps, 0.0f), kInfDist, li.is_infinite);
                    Var<GdptBaseShadowItemGpu> si{};
                    si.origin = o;
                    si.t_max = tmax;
                    si.dir = li.wi;
                    si.skip_inst0 = hit.inst;
                    si.skip_prim0 = hit.prim;
                    si.skip_inst1 = li.shadow_inst;
                    si.skip_prim1 = li.shadow_prim;
                    si.contrib_primal = contrib_p;
                    si.contrib_sub = select(make_float3(0.0f), sanitize_radiance(beta_sub * unit_nee, allow_signed), rc_state >= 2u);
                    si.base_lane = b;
                    si.depth = depth;
                    si.pixel_idx = ws.pixel_idx;
                    si.target_mode = select(UInt{2u}, UInt{0u}, rc_state == 0u);
                    si.history = eval_hist.bits;
                    shadow(si);
                  };
                };
              };
            }

            const Float3 u3 = gdpt_rand_bsdf(ws.path_seed, cur_rng_depth);
            const auto bs = partitioned_bsdf::sample(surf_ctx, sd, pool, u3, tau_r, &transforms);
            $if(bs.valid) {
              const Bool is_trans_pass =
                  bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
              const Bool is_non_adv = is_trans_pass | bs.is_portal;
              const auto emit_bsdf_cont = [&]() noexcept {
                $if((can_advance | is_non_adv) & (bs.pdf_w > 0.0f)) {
                  const Float3 cb = sanitize_radiance(beta * bs.weight, allow_signed);
                  $if(is_finite3(cb) & !is_zero_radiance(cb, allow_signed)) {
                    next_d = bs.wo;
                    $if(bs.is_portal) {
                      next_o = bs.portal_p;
                      $if(bs.portal_teleported) {
                        next_skip_inst = kInvalidId;
                        next_skip_prim = kInvalidId;
                      };
                    }
                    $else {
                      next_o = offset_ray_origin_dir(hit_p, dg.ng, next_d);
                    };
                    next_beta = cb;
                    next_beta_sub = select(
                        beta_sub,
                        select(beta_sub, sanitize_radiance(beta_sub * bs.weight, allow_signed), rc_state >= 2u),
                        !is_non_adv);
                    const auto nh = eval_hist.scatter(bs.label, sd.flag, limits);
                    const Bool portal_skip =
                        bs.is_portal | (nh.portal_bounce() > eval_hist.portal_bounce());
                    next_pdf = select(
                        bs.pdf_w,
                        select(0.0f, ws.prev_bsdf_pdf * bs.pdf_w, !portal_skip & !prev_is_delta),
                        is_non_adv);
                    next_min_pdf = select(ws.min_bsdf_pdf, min(ws.min_bsdf_pdf, bs.pdf_w), !is_non_adv);
                    record_mis_step(bs, is_non_adv, portal_skip, nh, next_prev_flags, next_mis_p, next_mis_ns, next_mis_obj);
                    next_history = nh.bits;
                    next_rc_state = select(select(rc_state, UInt{3u}, rc_state == 2u), rc_state, is_non_adv);
                    next_same_depth = is_non_adv;
                    keep_going = true;
                  };
                };
              };
              if (has_sss) {
                $if(can_advance & bs.is_bssrdf) {
                  const Float3 cb = sanitize_radiance(beta * bs.weight, allow_signed);
                  $if(is_finite3(cb) & !is_zero_radiance(cb, allow_signed)) {
                    $if(rc_state == 0u) {
                      auto rec = recs.read(rec_idx);
                      rec.flags |= kGdptBounceIsBssrdf;
                      recs.write(rec_idx, rec);
                    };
                    subsurface(make_path_sss_item(
                        hit_p, hit.inst, dg.ng, dg.ns, hit.prim, wi, backfacing, bs,
                        cb, select(beta_sub, sanitize_radiance(beta_sub * bs.weight, allow_signed), rc_state >= 2u),
                        b, b, ws.pixel_idx, depth, ws.path_seed, rc_state, 0u, 0u,
                        eval_hist.bits, ws.min_bsdf_pdf));
                  };
                }
                $else {
                  emit_bsdf_cont();
                };
              } else {
                $if(!bs.is_bssrdf) {
                  emit_bsdf_cont();
                };
              }
            };
          };
          };
        },
        base_eval);

    $if(keep_going) {
      ws.ray_o = next_o;
      ws.ray_d = next_d;
      ws.beta = next_beta;
      ws.beta_sub = next_beta_sub;
      ws.prev_bsdf_pdf = next_pdf;
      ws.min_bsdf_pdf = next_min_pdf;
      ws.prev_p = select(hit_p, ws.prev_p, next_same_depth);
      ws.skip_inst = next_skip_inst;
      ws.skip_prim = next_skip_prim;
      ws.rc_state = next_rc_state;
      ws.prev_flags = next_prev_flags;
      ws.history = next_history;
      ws.mis_origin_p = next_mis_p;
      ws.packed_mis_ns = next_mis_ns;
      ws.mis_receiver_obj = next_mis_obj;
      ws.ray_dP = next_dP;
      ws.ray_dD = next_dD;
      const Float next_tmax =
          surf_opts.ambient_occlusion_bounce_approximation
              ? bidir_ao_ray_tmax(
                    scene, params, bidir_is_ao_bounce(SurfaceHistory{next_history}, params), next_mis_obj)
              : Float{kInfDist};
      $if(next_same_depth) {
        emit_same(ws, next_tmax);
      }
      $else {
        emit(ws, next_tmax);
      };
    };
    };
  };
}

inline void resolve_base_shadow(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    const Var<GdptBaseShadowItemGpu> &it,
    const BufferFloat &accum_primal, const BufferFloat &base_nee_replay_rgb,
    const BufferFloat &base_sss_nee_rgb, const BufferUInt &base_rc_nee_vis,
    const BufferFloat &rc_L_deeper, const BufferFloat &rc_base_C_deeper, UInt s_d,
    const BufferVar<GdptReconnectRecGpu> &rc_recs,
    scheduler::ReplayStages residency = {}) noexcept {
  const auto ray = make_ray(it.origin, it.dir, 0.0f, it.t_max);
  Float3 tr = make_float3(1.0f);
  Bool missed = false;
  if (scene->has_transparent_shadow_materials) {
    tr = bidir::connection_transmittance(
        scene, params, ray, it.skip_inst0, it.skip_prim0, it.skip_inst1, it.skip_prim1,
        bidir::SurfaceHistory{it.history}, residency);
    missed = !bidir::is_black(tr);
  } else {
    missed = bidir::segment_visible(
        scene, ray, it.skip_inst0, it.skip_prim0, it.skip_inst1, it.skip_prim1,
        UInt{kGdptShadowVisibility}, residency);
  }
  $if(missed) {
    const Float3 primal_vis = it.contrib_primal * tr;
    const Float3 sub_vis = it.contrib_sub * tr;
    gdpt_atomic_add_signed_rgb3(accum_primal, it.pixel_idx, primal_vis);
    $if(it.target_mode == 0u) {
      gdpt_write_rgb3(base_nee_replay_rgb, it.base_lane * s_d + it.depth, primal_vis);
    }
    $elif(it.target_mode == 1u) {
      if (scene->has_transparent_shadow_materials) {
        auto rc = rc_recs.read(it.base_lane);
        rc.rc_nee_Le_over_pdf = bidir::sanitize_radiance(
            rc.rc_nee_Le_over_pdf * tr,
            scene && bidir::bidir_scene_may_have_ray_portal(*scene));
        rc.rc_nee_base_C = primal_vis;
        rc_recs.write(it.base_lane, rc);
      }
      base_rc_nee_vis.write(it.base_lane, 1u);
    }
    $elif(it.target_mode == 3u) {
      gdpt_write_rgb3(base_sss_nee_rgb, it.base_lane * s_d + it.depth, primal_vis);
    }
    $else {
      gdpt_atomic_add_signed_rgb3(rc_L_deeper, it.base_lane, sub_vis);
      gdpt_atomic_add_signed_rgb3(rc_base_C_deeper, it.base_lane, primal_vis);
    };
  };
}

} // namespace psycles::render::detail::gdpt
