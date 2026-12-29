// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../sensors/pixel_index.h"
#include "../transport/bidir/traversal.h"
#include "../transport/bidir/wavefront.h"
#include "subsurface.h"
#include "../transport/shift/visibility.h"

namespace psycles::render::detail::gdpt {

using luisa::compute::isinf;
using luisa::compute::isnan;

template<typename Emit>
inline void start_shift(
    const Var<RenderKernelParameters> &params, const Var<bidir::BidirCameraParams> &cam,
    UInt p_off, UInt p_cnt, UInt sample_first,
    UInt s_lane, UInt num_base, Emit emit) noexcept {
  using namespace bidir;
  const UInt b = s_lane / kGdptNeighborCount;
  const UInt n = s_lane % kGdptNeighborCount;
  $if(b < num_base) {
    const UInt pix = p_off + (b % p_cnt);
    const UInt sample_id = sample_first + (b / p_cnt);
    const Int px = cast<int>(pix % cam.window_w);
    const Int py = cast<int>(pix / cam.window_w);
    const Int W = cast<int>(cam.window_w);
    const Int H = cast<int>(cam.window_h);

    Int qx = px;
    Int qy = py;
    UInt grad_idx = 0u;
    UInt axis_and_sign = 0u;
    Bool valid = false;
    $if(n == 0u) {
      qx = px + 1;
      valid = qx < W;
      grad_idx = cast<luisa::uint>(py * W + px);
      axis_and_sign = 0u; // Gx, +1
    }
    $elif(n == 1u) {
      qx = px - 1;
      valid = qx >= 0;
      grad_idx = cast<luisa::uint>(py * W + max(qx, 0));
      axis_and_sign = 2u; // Gx, -1
    }
    $elif(n == 2u) {
      qy = py + 1;
      valid = qy < H;
      grad_idx = cast<luisa::uint>(py * W + px);
      axis_and_sign = 1u; // Gy, +1
    }
    $else {
      qy = py - 1;
      valid = qy >= 0;
      grad_idx = cast<luisa::uint>(max(qy, 0) * W + px);
      axis_and_sign = 3u; // Gy, -1
    };

    $if(valid) {
      // Replay the base sample's dimensions at the shifted position.
      const UInt raster = sensors::full_raster_pixel(
          cam, cast<luisa::uint>(px), cast<luisa::uint>(py));
      const UInt seed = gdpt_path_seed(params.seed, raster, sample_id);
      const Float2 sub_u = gdpt_rand_subpixel(seed);
      Float2 lens_u = make_float2(0.0f);
      $if(cam.has_dof != 0u) {
        lens_u = gdpt_rand_lens(seed);
      };
      const auto cr = bidir_camera_generate_ray(
          cam, cast<luisa::uint>(qx), cast<luisa::uint>(qy), sub_u, lens_u);
      $if(cr.valid) {
        Var<GdptShiftWalkGpu> sw{};
        sw.ray_o = cr.origin;
        sw.ray_d = cr.dir;
        sw.beta = make_float3(1.0f);
        sw.prev_bsdf_pdf = 0.0f;
        sw.prev_p = cr.origin;
        sw.skip_inst = kInvalidId;
        sw.skip_prim = kInvalidId;
        sw.base_lane = b;
        sw.grad_idx = grad_idx;
        sw.grad_axis_and_sign = axis_and_sign;
        sw.prev_flags = kGdptPrevDelta | kGdptPrevTransBg;
        sw.path_seed = seed;
        sw.history = SurfaceHistory::camera(params.max_bounces).bits;
        sw.mis_receiver_obj = kInvalidId;
        sw.ray_dP = cr.dP;
        sw.ray_dD = cr.dD;
        sw.min_bsdf_pdf = std::numeric_limits<float>::max();
        emit(sw);
      };
    };
  };
}

template<typename Emit, typename EmitSame, typename Shadow, typename Subsurface, typename Reconnect>
inline void step_shift(
    const std::shared_ptr<SceneData> &scene, CameraProjection proj,
    const bidir::BidirLightMeta &light_meta, const Var<RenderKernelParameters> &params,
    const BufferVar<GdptBaseBounceRecGpu> &base_recs,
    const BufferFloat &base_nee_replay_rgb, const BufferFloat &base_sss_nee_rgb,
    const BufferVar<GdptReconnectRecGpu> &rc_recs, const BufferUInt &base_rc_nee_vis,
    const BufferFloat &rc_base_C_deeper, const BufferFloat &accum_gx, const BufferFloat &accum_gy,
    const Var<GdptShiftWalkGpu> &sw, const Var<bidir::WfTraceHitGpu> &hit,
    UInt s_lane, UInt depth, UInt s_d, UInt max_d, Float tau_r, Float d_min,
    bool has_sss, Emit emit, EmitSame emit_same, Shadow shadow, Subsurface subsurface, Reconnect reconnect,
    bidir::BidirSurfaceContextOptions surf_opts = {}) noexcept {
  using namespace bidir;
  const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
  const auto limits = bidir_state_limits(params, surf_opts.surface_reflection_limit);
  const UInt b = sw.base_lane;
  const UInt rbase = b * s_d;
  const auto rc_meta = rc_recs.read(b);
  const UInt base_max_d = rc_meta.base_max_d;
  const Bool prev_is_delta_y = (sw.prev_flags & kGdptPrevDelta) != 0u;
  const Bool prev_is_rough_y = (sw.prev_flags & kGdptPrevRough) != 0u;
  const Bool prev_has_trans_y = (sw.prev_flags & kGdptPrevHasTrans) != 0u;
  const Bool prev_valid_mis_y = (sw.prev_flags & kGdptPrevValidMis) != 0u;
  const Bool prev_same_depth = (sw.prev_flags & kGdptPrevSameDepth) != 0u;
  const SurfaceHistory cur_history{sw.history};
  const Bool prev_trans_bg_y = cur_history.transparent_background();
  const Bool term_on_next = cur_history.terminate_on_next_surface();
  const Bool term_after_trans = cur_history.terminate_after_transparent();
  const Bool is_primary_cam =
      (depth == 0u) & (cur_history.transparent_bounce() == 0u) & (cur_history.portal_bounce() == 0u);
  const auto fwd_rcvr = make_forward_receiver_context(
      prev_valid_mis_y, sw.mis_origin_p, bidir_unpack_octahedral_normal(sw.packed_mis_ns),
      prev_has_trans_y, sw.mis_receiver_obj, cur_history.traversal_visibility(), is_primary_cam)
      .with_history(cur_history);
  const Bool ao_bounce =
      surf_opts.ambient_occlusion_bounce_approximation
          ? bidir_is_ao_bounce(cur_history, params)
          : Bool{false};
  const Float ray_tmax =
      surf_opts.ambient_occlusion_bounce_approximation
          ? bidir_ao_ray_tmax(scene, params, ao_bounce, sw.mis_receiver_obj)
          : Float{kInfDist};

  auto flush_failed_from = [&](UInt start_d, Bool inc_em_replay_start,
                               Bool inc_nee_replay_start,
                               Bool inc_sss_nee_start,
                               Bool inc_em_rc_start_p1,
                               UInt min_rc_d) noexcept {
    gdpt_flush_failed_from(
        base_recs, base_nee_replay_rgb, base_sss_nee_rgb,
        rc_meta, base_rc_nee_vis, rc_base_C_deeper,
        accum_gx, accum_gy, b, rbase, base_max_d,
        sw.grad_idx, sw.grad_axis_and_sign,
        start_d, inc_em_replay_start, inc_nee_replay_start,
        inc_sss_nee_start, inc_em_rc_start_p1, min_rc_d, has_sss, allow_signed);
  };

  const Float tri_t = select(ray_tmax, hit.t, hit.hit != 0u);
  Var<BidirAnalyticAreaHit> al_hit{};
  al_hit.valid = false;
  Float3 C_al_y = make_float3(0.0f);
  Bool terminated_by_analytic = false;
  $if(!ao_bounce) {
    $if(is_primary_cam) {
      const auto al = bidir_accumulate_forward_analytic_lights(
          scene, light_meta, params, sw.ray_o, sw.ray_d, tri_t, cur_history, Bool{false}, &fwd_rcvr);
      C_al_y = sanitize_radiance(sw.beta * al.radiance, allow_signed);
      terminated_by_analytic = al.terminated;
    }
    $else {
      al_hit = bidir_intersect_analytic_area_light(
          scene, light_meta, params, sw.ray_o, sw.ray_d, tri_t, cur_history, prev_has_trans_y, &fwd_rcvr);
    };
  };
  const auto rec_d = base_recs.read(rbase + depth);
  const Bool has_em_replay = (rec_d.flags & kGdptBounceEmReplayValid) != 0u;

  auto emit_em_replay_delta = [&](Bool has_y_em, Float3 Le_y, Float l_pdf_w_y,
                                  Bool is_finite_y, Float hit_t_y, Float3 ng_y) noexcept {
    $if(has_em_replay) {
      const Bool blocked_by_rc = is_finite_y & (depth >= 1u) & prev_is_rough_y &
                                 shift::accepts(hit_t_y, abs(dot(ng_y, -sw.ray_d)), d_min);
      Float3 C_em_y = C_al_y;
      $if(has_y_em & !blocked_by_rc) {
        Float mis_y = 1.0f;
        $if(!prev_is_delta_y & (l_pdf_w_y > 0.0f)) {
          mis_y = sw.prev_bsdf_pdf / max(sw.prev_bsdf_pdf + l_pdf_w_y, 1.0e-12f);
        };
        C_em_y += sanitize_radiance(sw.beta * Le_y * mis_y, allow_signed);
      };
      $if(!is_zero_radiance(C_em_y, allow_signed)) {
        gdpt_accum_grad(accum_gx, accum_gy, sw.grad_idx, sw.grad_axis_and_sign,
                        0.5f * (C_em_y - rec_d.C_em_replay));
      }
      $else {
        gdpt_accum_grad(accum_gx, accum_gy, sw.grad_idx, sw.grad_axis_and_sign,
                        -rec_d.C_em_replay);
      };
    };
  };

  $if(terminated_by_analytic) {
    emit_em_replay_delta(Bool{false}, make_float3(0.0f), 0.0f, Bool{false}, kInfDist, -sw.ray_d);
    flush_failed_from(depth, Bool{false}, Bool{true}, Bool{true}, Bool{true}, depth + 1u);
  }
  $elif(al_hit.valid) {
    const Float cos_l = max(abs(dot(al_hit.ng, -sw.ray_d)), 1.0e-6f);
    const Float3 d_al = al_hit.hit_p - sw.mis_origin_p;
    const Float mis_dist_sq = select(
        al_hit.t * al_hit.t, max(dot(d_al, d_al), 1.0e-12f), prev_valid_mis_y);
    const Float l_pdf_w = select(
        0.0f, al_hit.pdf_pos * mis_dist_sq / cos_l, al_hit.use_mis);
    emit_em_replay_delta(Bool{true}, al_hit.Le, l_pdf_w, Bool{true}, al_hit.t, al_hit.ng);
    flush_failed_from(depth, Bool{false}, Bool{true}, Bool{true}, Bool{true}, depth + 1u);
  }
  $elif(hit.hit == 0u) {
    const Bool suppress_env = (params.transparent_background != 0u) & prev_trans_bg_y;
    Var<BidirDistantLightHit> dist_hit{};
    $if(!ao_bounce) {
      dist_hit = bidir_intersect_distant_light(
          scene, light_meta, params, sw.ray_o, sw.ray_d, cur_history, &fwd_rcvr);
    };
    Bool has_y_em = dist_hit.valid;
    Float3 env_L = dist_hit.Le;
    Float l_pdf_w = select(0.0f, dist_hit.pdf_dir, dist_hit.use_mis);
    if (light_meta.has_background) {
      $if(!dist_hit.valid & !suppress_env) {
        has_y_em = true;
        const UInt env_lcg = bidir_shader_lcg_state(
            sw.path_seed, cur_history.rng_offset(), UInt{0u});
        env_L = bidir_eval_env_radiance(
            scene, light_meta, params, sw.ray_o, sw.ray_d, cur_history,
            BackgroundEvaluation::forward, &fwd_rcvr, sw.ray_dD, env_lcg);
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
        l_pdf_w = select(
            0.0f, bidir_env_forward_pdf_dir(scene, light_meta, params, sw.ray_o, sw.ray_d, &fwd_rcvr),
            env_use_mis);
      };
    }
    emit_em_replay_delta(has_y_em, env_L, l_pdf_w,
                         Bool{false}, kInfDist, -sw.ray_d);
    flush_failed_from(depth, Bool{false}, Bool{true}, Bool{true}, Bool{true}, depth + 1u);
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
    Bool advance = false;
    Bool next_same_depth = false;
    Var<GdptShiftWalkGpu> next_sw = sw;
    $if(ao_term_imm) {
      emit_em_replay_delta(Bool{false}, make_float3(0.0f), 0.0f, Bool{false}, kInfDist, -sw.ray_d);
      flush_failed_from(depth, Bool{false}, Bool{true}, Bool{true}, Bool{true}, depth + 1u);
    }
    $else {
    const auto ray = make_ray(sw.ray_o, sw.ray_d, 0.0f, kInfDist);
    Float3 y_p = sw.ray_o + sw.ray_d * hit.t;
    const Float3 wi = -sw.ray_d;

    BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts.without_lod_telemetry()};
    const BidirSurfaceEvalInput shift_eval{
        .ray_dP = sw.ray_dP,
        .ray_dD = sw.ray_dD,
        .has_ray_differentials = true,
        .dP_is_at_hit = false,
        .ray_time = kBidirDefaultRayTime,
        .rng_hash = sw.path_seed,
        .rng_offset = eval_hist.rng_offset(),
        .sample_index = 0u,
        .has_rng = true,
        .record_lod_telemetry = false,
        .minimum_bsdf_pdf = sw.min_bsdf_pdf,
    };
    visit_surface_hit(
        scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary, hit.t, eval_hist,
        [&](shaders::ShaderData &sd,
            const shaders::ClosurePool &pool,
            const shaders::TransformState &transforms,
            const shaders::TriangleVertices &verts,
            const shaders::TriangleNormals &norms,
            Bool backfacing) noexcept {
          const auto holdout = bidir_apply_surface_holdout(*scene, sd, eval_hist, sw.beta);
          $if(holdout.terminated) {
            flush_failed_from(depth, Bool{true}, Bool{true}, Bool{true}, Bool{true}, depth + 1u);
          }
          $else {
          const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
          y_p = dg.p;
          const Bool y_is_curve =
              (sd.type & static_cast<unsigned>(compiler::svm::PRIMITIVE_CURVE)) != 0u;
          const UInt y_obj = bidir_instance_source_object(scene, hit.inst);
          const Bool has_trans_y = bidir_pool_has_transmission(pool);
          const auto hs_y = eval_hist.shader_state();
          const Bool em_vis_y = bidir_forward_emission_visible(
              *scene, sd.shader, y_obj, hs_y.visibility, hs_y.flag, &fwd_rcvr);
          const Float3 em = bidir_shader_emission_radiance(sd) *
                            bidir_apply_forward_light_contribution(
                                *scene, y_obj, hs_y.visibility, hs_y.flag);
          const Bool has_em = em_vis_y & !is_zero_radiance(em, allow_signed);
          Float em_l_pdf_w = 0.0f;
          $if(has_em) {
            const auto faces = sampled_faces(scene, sd, hit.inst);
            const Bool tri_linked =
                scene->has_shadow_links ? uses_linked_shadows(*scene, y_obj) : Bool{false};
            $if(faces.samples(backfacing) & !tri_linked) {
              const Float cos_em = max(abs(dot(dg.ng, wi)), 1.0e-6f);
              const Float area_p = bidir_emissive_triangle_area_pdf(
                  scene, light_meta, hit.inst, hit.prim, &fwd_rcvr);
              $if(area_p > 0.0f) {
                const Float3 d_tri = y_p - sw.mis_origin_p;
                const Float mis_dist_sq = select(
                    hit.t * hit.t, max(dot(d_tri, d_tri), 1.0e-12f), prev_valid_mis_y);
                em_l_pdf_w = area_p * mis_dist_sq / cos_em;
              };
            };
          };

          const auto y_rcvr = make_shading_receiver_context(
              y_p, dg.ns, has_trans_y, y_obj, eval_hist.traversal_visibility(),
              Bool{true}, is_primary_cam, eval_hist.bounce())
              .with_history(eval_hist);

          Bool y_has_bsdf = false;
          Bool y_has_bssrdf = false;
          Bool y_is_pure_rough = false;
          partitioned_bsdf::classify(pool, tau_r, y_has_bsdf, y_has_bssrdf, y_is_pure_rough);

          const UInt cur_rng_depth =
              depth + eval_hist.transparent_bounce() * 17u + eval_hist.portal_bounce() * 31u;
          const Bool can_advance = !term_on_next & !term_after_trans & (depth < max_d);
          const Bool can_pass_through =
              !term_on_next & (bidir_pool_has_transparent(pool) | Bool{allow_signed});

          const Bool prefix_triggered_rc =
              (depth >= 1u) & !term_on_next &
              shift::reconnect_surface(prev_is_rough_y, y_is_pure_rough, y_is_curve,
                                       hit.t, abs(dot(dg.ng, wi)), d_min);

          $if(prefix_triggered_rc) {
            emit_em_replay_delta(has_em, em, em_l_pdf_w, has_em, hit.t, dg.ng);
            flush_failed_from(depth, Bool{false}, Bool{true}, Bool{true}, Bool{true}, depth + 1u);
          }
          $else {
            Bool did_emit_em_delta = false;
            // Same-depth transparent/portal pass-through keeps accumulating into `depth`,
            // while base/shift reconnection & NEE at `depth` wait until the final hit of `depth`.
            const auto record_shift_step = [&](const Var<partitioned_bsdf::Sample> &bs,
                                               Bool is_non_adv,
                                               const SurfaceHistory &nh) noexcept {
              $if(bs.is_portal) {
                next_sw.ray_o = bs.portal_p;
                $if(bs.portal_teleported) {
                  next_sw.skip_inst = kInvalidId;
                  next_sw.skip_prim = kInvalidId;
                }
                $else {
                  next_sw.skip_inst = hit.inst;
                  next_sw.skip_prim = hit.prim;
                };
              }
              $else {
                next_sw.ray_o = offset_ray_origin_dir(y_p, dg.ng, bs.wo);
                next_sw.skip_inst = hit.inst;
                next_sw.skip_prim = hit.prim;
              };
              const Bool portal_skip =
                  bs.is_portal | (nh.portal_bounce() > eval_hist.portal_bounce());
              next_sw.ray_d = bs.wo;
              next_sw.beta = sanitize_radiance(sw.beta * bs.weight, allow_signed);
              next_sw.prev_bsdf_pdf = select(
                  bs.pdf_w,
                  select(0.0f, sw.prev_bsdf_pdf * bs.pdf_w, !portal_skip & !prev_is_delta_y),
                  is_non_adv);
              next_sw.min_bsdf_pdf = select(sw.min_bsdf_pdf, min(sw.min_bsdf_pdf, bs.pdf_w), !is_non_adv);
              next_sw.prev_p = select(y_p, sw.prev_p, is_non_adv);
              const Bool is_trans_pass =
                  bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
              advance_bidir_ray_cone(sw.ray_dP, sw.ray_dD, hit.t, bs.roughness_sq,
                                     is_trans_pass | bs.is_portal, bs.is_delta,
                                     next_sw.ray_dP, next_sw.ray_dD);
              UInt pf = 0u;
              $if(is_non_adv) {
                $if(portal_skip) {
                  pf = kGdptPrevDelta | kGdptPrevSameDepth |
                       select(0u, kGdptPrevTransBg, nh.transparent_background());
                  next_sw.mis_origin_p = make_float3(0.0f);
                  next_sw.packed_mis_ns = 0u;
                  next_sw.mis_receiver_obj = kInvalidId;
                }
                $else {
                  pf = select(0u, kGdptPrevDelta, prev_is_delta_y) |
                       select(0u, kGdptPrevRough, prev_is_rough_y) |
                       select(0u, kGdptPrevTransBg, nh.transparent_background()) |
                       select(0u, kGdptPrevHasTrans, prev_has_trans_y) |
                       select(0u, kGdptPrevValidMis, prev_valid_mis_y) |
                       kGdptPrevSameDepth;
                };
              }
              $else {
                pf = select(0u, kGdptPrevDelta, bs.is_delta) |
                     select(0u, kGdptPrevRough, bs.is_rough) |
                     select(0u, kGdptPrevTransBg, nh.transparent_background()) |
                     kGdptPrevValidMis | select(0u, kGdptPrevHasTrans, has_trans_y);
                next_sw.mis_origin_p = y_p;
                next_sw.packed_mis_ns = bidir_pack_octahedral_normal(dg.ns);
                next_sw.mis_receiver_obj = y_obj;
              };
              next_sw.prev_flags = pf;
              next_sw.history = nh.bits;
              next_same_depth = is_non_adv;
              advance = true;
            };

            // Fast check for non-advancing transparent/portal pass-through before replay emission delta.
            Var<partitioned_bsdf::Sample> early_bs{};
            Bool sampled_early_bs = false;
            $if(can_pass_through & !can_advance & (y_has_bsdf | y_has_bssrdf)) {
              const Float3 u3 = gdpt_rand_bsdf(sw.path_seed, cur_rng_depth);
              early_bs = partitioned_bsdf::sample(surf_ctx, sd, pool, u3, tau_r, &transforms);
              sampled_early_bs = true;
              const Bool is_trans_pass =
                  early_bs.is_delta & ((early_bs.label & shaders::closure::label_transparent) != 0u);
              const Bool is_non_adv = early_bs.valid & (is_trans_pass | early_bs.is_portal) & (early_bs.pdf_w > 0.0f);
              $if(is_non_adv) {
                const Float3 cb = sanitize_radiance(sw.beta * early_bs.weight, allow_signed);
                $if(is_finite3(cb) & !is_zero_radiance(cb, allow_signed)) {
                  const auto nh = eval_hist.scatter(early_bs.label, sd.flag, limits);
                  record_shift_step(early_bs, Bool{true}, nh);
                  did_emit_em_delta = true;
                };
              };
            };

            $if(!advance & !sampled_early_bs & can_pass_through & (rc_meta.rc_depth != depth + 1u) &
                (y_has_bsdf | y_has_bssrdf)) {
              // Sample BSDF upfront when the surface may transmit transparently or teleport via portal,
              // so transparent windows inside `depth <= base_max_d` stay transparent without emitting NEE/flush.
              const Float3 u3 = gdpt_rand_bsdf(sw.path_seed, cur_rng_depth);
              early_bs = partitioned_bsdf::sample(surf_ctx, sd, pool, u3, tau_r, &transforms);
              sampled_early_bs = true;
              const Bool is_trans_pass =
                  early_bs.is_delta & ((early_bs.label & shaders::closure::label_transparent) != 0u);
              const Bool is_non_adv = early_bs.valid & (is_trans_pass | early_bs.is_portal) & (early_bs.pdf_w > 0.0f);
              $if(is_non_adv) {
                const Float3 cb = sanitize_radiance(sw.beta * early_bs.weight, allow_signed);
                $if(is_finite3(cb) & !is_zero_radiance(cb, allow_signed)) {
                  const auto nh = eval_hist.scatter(early_bs.label, sd.flag, limits);
                  record_shift_step(early_bs, Bool{true}, nh);
                  did_emit_em_delta = true;
                };
              };
            };

            $if(!did_emit_em_delta) {
              emit_em_replay_delta(has_em, em, em_l_pdf_w, has_em, hit.t, dg.ng);

              // 1. NEE Replay at depth d
              const Float3 C_nee_x = gdpt_read_rgb3(base_nee_replay_rgb, rbase + depth);
              $if(!is_zero_radiance(C_nee_x, allow_signed)) {
                Bool enqueued = false;
                if (light_meta.light_dist_count > 0u) {
                  $if(can_advance & y_has_bsdf) {
                    const Float u_l = gdpt_rand_nee_light(sw.path_seed, cur_rng_depth);
                    const Float2 u_2d = gdpt_rand_nee_2d(sw.path_seed, cur_rng_depth);
                    const auto li = bidir_light_sample_li(
                        scene, light_meta, params, y_p, u_l, u_2d, nullptr, &y_rcvr);
                    $if(li.valid & (li.pdf_solid > 0.0f)) {
                      const auto ev = partitioned_bsdf::evaluate_both(
                          surf_ctx, sd, pool, li.wi, tau_r, li.shader_flags, li.light_obj);
                      const Float mis_r = select(
                          li.pdf_solid / max(li.pdf_solid + ev.pdf_rough, 1.0e-12f),
                          1.0f, li.is_delta | !li.use_mis);
                      const Float mis_s = select(
                          li.pdf_solid / max(li.pdf_solid + ev.pdf_smooth, 1.0e-12f),
                          1.0f, li.is_delta | !li.use_mis);
                      const Float3 C_nee_y = sanitize_radiance(
                          sw.beta * (ev.f_rough * mis_r + ev.f_smooth * mis_s) *
                          (li.Le / li.pdf_solid), allow_signed);
                      $if(!is_zero_radiance(C_nee_y, allow_signed)) {
                        const Float3 o = offset_ray_origin_dir(y_p, dg.ng, li.wi);
                        const Float tmax = select(max(li.dist - 2.0f * kRayEps, 0.0f), kInfDist, li.is_infinite);
                        Var<GdptGradShadowItemGpu> gi{};
                        gi.origin = o;
                        gi.t_max = tmax;
                        gi.dir = li.wi;
                        gi.skip_inst0 = hit.inst;
                        gi.skip_prim0 = hit.prim;
                        gi.skip_inst1 = li.shadow_inst;
                        gi.skip_prim1 = li.shadow_prim;
                        gi.C_base = C_nee_x;
                        gi.C_off = C_nee_y;
                        gi.grad_idx = sw.grad_idx;
                        gi.grad_axis_and_sign = sw.grad_axis_and_sign;
                        gi.shift_w = 0.5f;
                        gi.vis_mask = kGdptShadowVisibility;
                        gi.history = eval_hist.bits;
                        shadow(gi);
                        enqueued = true;
                      };
                    };
                  };
                }
                $if(!enqueued) {
                  gdpt_accum_grad(accum_gx, accum_gy, sw.grad_idx, sw.grad_axis_and_sign, -C_nee_x);
                };
              };

              // 2. Finite-emitter reconnection em_rc at depth d + 1
              $if(depth + 1u <= max_d) {
                const auto rec_p1 = base_recs.read(rbase + depth + 1u);
                $if((rec_p1.flags & kGdptBounceEmRcValid) != 0u) {
                  const auto edge = shift::Reconnection::project(
                      y_p, rec_p1.em_rc_p, rec_p1.em_rc_ng, (rec_p1.flags & kGdptBounceEmRcTwoSided) != 0u);
                  const Float3 dir_y = edge.direction;
                  Bool enqueued = false;
                  $if(can_advance &
                      bidir_receiver_allows_light(*scene, rec_p1.em_rc_light_obj, &y_rcvr) &
                      edge.supported(d_min, rec_p1.em_rc_prev_pdf)) {
                    const UInt rc_light_obj = select(
                        UInt{kInvalidId}, rec_p1.em_rc_light_obj,
                        (rec_p1.em_rc_prim != kInvalidId) &
                            ((rec_p1.em_rc_prim & kAnalyticLightTag) != 0u));
                    const auto ev_r = partitioned_bsdf::evaluate_partition(
                        surf_ctx, sd, pool, dir_y, Bool{true}, tau_r,
                        rec_p1.em_rc_shader_flags, rc_light_obj);
                    $if((ev_r.pdf_w > 0.0f) & !is_zero_radiance(ev_r.f_cos, allow_signed)) {
                      const Float J = edge.jacobian_from(rec_p1.em_rc_prev_p, rec_p1.em_rc_p, rec_p1.em_rc_ng);
                      Float3 em_Le_y = rec_p1.em_rc_Le;
                      Float em_pdf_pos_y = rec_p1.em_rc_pdf_pos;
                      $if((rec_p1.em_rc_prim != kInvalidId) & ((rec_p1.em_rc_prim & kAnalyticLightTag) != 0u)) {
                        em_Le_y = sanitize_radiance(bidir_eval_finite_vertex_emission(
                            scene, light_meta, rec_p1.em_rc_prim, kInvalidId,
                            rec_p1.em_rc_ng, -dir_y,
                            (rec_p1.flags & kGdptBounceEmRcTwoSided) != 0u, &y_p), allow_signed);
                        Var<BidirVertexGpu> v_em{};
                        v_em.p = rec_p1.em_rc_p;
                        v_em.ng = rec_p1.em_rc_ng;
                        v_em.inst_id = kInvalidId;
                        v_em.prim_id = rec_p1.em_rc_prim;
                        v_em.packed_type_flags = pack_type_flags(kVertLight, kFlagEmissive);
                        em_pdf_pos_y = select(
                            0.0f,
                            bidir_light_pdf_le(scene, light_meta, params, v_em, -dir_y, &y_p, &y_rcvr).pdf_pos,
                            rec_p1.em_rc_pdf_pos > 0.0f);
                      }
                      $elif(Bool{light_meta.use_light_tree} & (rec_p1.em_rc_inst != kInvalidId) &
                            (rec_p1.em_rc_pdf_pos > 0.0f)) {
                        em_pdf_pos_y = bidir_emissive_triangle_area_pdf(
                            scene, light_meta, rec_p1.em_rc_inst, rec_p1.em_rc_prim, &y_rcvr);
                      };
                      const Float l_pdf_w_y = select(
                          0.0f, shift::solid_angle_pdf(em_pdf_pos_y, edge.cosine, edge.distance_squared),
                          em_pdf_pos_y > 0.0f);
                      const Float mis_y = select(
                          ev_r.pdf_w / max(ev_r.pdf_w + l_pdf_w_y, 1.0e-12f),
                          1.0f, rec_p1.em_rc_pdf_pos <= 0.0f);
                      const Float inv_px = 1.0f / rec_p1.em_rc_prev_pdf;
                      const Float3 C_off = sanitize_radiance(
                          sw.beta * (ev_r.f_cos * (J * inv_px)) * em_Le_y * mis_y, allow_signed);
                      const Float r = (ev_r.pdf_w * inv_px) * J;
                      $if(is_finite3(C_off) & !is_zero_radiance(C_off, allow_signed) &
                          !isnan(r) & !isinf(r) & (r >= 0.0f)) {
                        const Float w = 1.0f / (1.0f + r);
                        const auto segment = shift::trimmed_segment(y_p, dg.ng, dir_y, edge.distance, Bool{false});
                        const Float3 o = segment.origin;
                        const Float tmax = segment.maximum;
                        Var<GdptGradShadowItemGpu> gi{};
                        gi.origin = o;
                        gi.t_max = tmax;
                        gi.dir = dir_y;
                        gi.skip_inst0 = hit.inst;
                        gi.skip_prim0 = hit.prim;
                        gi.skip_inst1 = rec_p1.em_rc_inst;
                        gi.skip_prim1 = select(
                            rec_p1.em_rc_prim, rec_p1.em_rc_light_obj, rec_p1.em_rc_inst == kInvalidId);
                        gi.C_base = rec_p1.em_rc_base_C;
                        gi.C_off = C_off;
                        gi.grad_idx = sw.grad_idx;
                        gi.grad_axis_and_sign = sw.grad_axis_and_sign;
                        gi.shift_w = w;
                        gi.vis_mask = select(
                            ev_r.traversal_visibility,
                            UInt{kGdptRoughScatterVisibility},
                            ev_r.traversal_visibility == 0u);
                        gi.history = eval_hist.bits;
                        shadow(gi);
                        enqueued = true;
                      };
                    };
                  };
                  $if(!enqueued) {
                    gdpt_accum_grad(accum_gx, accum_gy, sw.grad_idx, sw.grad_axis_and_sign,
                                    -rec_p1.em_rc_base_C);
                  };
                };
              };

              // 3. Scattering reconnection at rc_depth == depth + 1, OR continue replay
              $if(rc_meta.rc_depth == depth + 1u) {
                const auto edge = shift::Reconnection::project(
                    y_p, rc_meta.x_k_p, rc_meta.x_k_ng, Bool{true});
                const Float3 dir_y = edge.direction;
                Bool enqueued = false;
                $if(can_advance & edge.supported(d_min, rc_meta.prev_bsdf_pdf)) {
                  const auto ev_r = partitioned_bsdf::evaluate_partition(
                      surf_ctx, sd, pool, dir_y, Bool{true}, tau_r,
                      UInt{shaders::shader_use_mis}, UInt{kInvalidId}, &eval_hist, &limits);
                  $if((ev_r.pdf_w > 0.0f) & !is_zero_radiance(ev_r.f_cos, allow_signed)) {
                    const Float J = edge.jacobian_from(rc_meta.x_prev_p, rc_meta.x_k_p, rc_meta.x_k_ng);
                    const Float inv_px = 1.0f / rc_meta.prev_bsdf_pdf;
                    const Float3 pref = sanitize_radiance(sw.beta * (ev_r.f_cos * (J * inv_px)), allow_signed);
                    const Float r_prev = (ev_r.pdf_w * inv_px) * J;
                    $if(is_finite3(pref) & !is_zero_radiance(pref, allow_signed) &
                        !isnan(r_prev) & !isinf(r_prev) & (r_prev >= 0.0f)) {
                      const auto segment = shift::trimmed_segment(y_p, dg.ng, dir_y, edge.distance, Bool{false});
                      const Float3 o = segment.origin;
                      const Float tmax = segment.maximum;
                      Var<GdptRcVisItemGpu> vi{};
                      vi.origin = o;
                      vi.t_max = tmax;
                      vi.dir = dir_y;
                      vi.skip_inst0 = hit.inst;
                      vi.skip_prim0 = hit.prim;
                      vi.skip_inst1 = rc_meta.x_k_inst;
                      vi.skip_prim1 = rc_meta.x_k_prim;
                      vi.y_prev_p = y_p;
                      vi.y_prev_beta_f_over_pdf = pref;
                      vi.base_lane = b;
                      vi.grad_idx = sw.grad_idx;
                      vi.grad_axis_and_sign = sw.grad_axis_and_sign;
                      vi.r_prev = r_prev;
                      vi.J_geom = J;
                      vi.vis_mask = select(
                          ev_r.traversal_visibility,
                          UInt{kGdptRoughScatterVisibility},
                          ev_r.traversal_visibility == 0u);
                      vi.min_bsdf_pdf = min(sw.min_bsdf_pdf, ev_r.pdf_w);
                      reconnect(vi);
                      enqueued = true;
                    };
                  };
                };
                $if(!enqueued) {
                  gdpt_flush_rc_rec(rc_recs, base_rc_nee_vis, rc_base_C_deeper,
                                    accum_gx, accum_gy, b, sw.grad_idx, sw.grad_axis_and_sign,
                                    allow_signed);
                };
              }
              $elif((depth + 1u <= base_max_d) | ((rec_d.flags & kGdptBounceIsBssrdf) != 0u)) {
                const Bool base_was_bssrdf = (rec_d.flags & kGdptBounceIsBssrdf) != 0u;
                Bool replayed = false;
                $if(can_advance & (y_has_bsdf | y_has_bssrdf)) {
                  Var<partitioned_bsdf::Sample> bs = early_bs;
                  $if(!sampled_early_bs) {
                    const Float3 u3 = gdpt_rand_bsdf(sw.path_seed, cur_rng_depth);
                    bs = partitioned_bsdf::sample(surf_ctx, sd, pool, u3, tau_r, &transforms);
                  };
                  $if(bs.valid) {
                    const Bool is_trans_pass =
                        bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
                    const Bool is_non_adv = is_trans_pass | bs.is_portal;
                    if (has_sss) {
                      $if(base_was_bssrdf) {
                        $if(bs.is_bssrdf) {
                          const Float3 cb = sanitize_radiance(sw.beta * bs.weight, allow_signed);
                          $if(is_finite3(cb) & !is_zero_radiance(cb, allow_signed)) {
                            subsurface(make_path_sss_item(
                                y_p, hit.inst, dg.ng, dg.ns, hit.prim, wi, backfacing, bs,
                                cb, make_float3(0.0f),
                                s_lane, b, 0u, depth, sw.path_seed, 0u,
                                sw.grad_idx, sw.grad_axis_and_sign, eval_hist.bits, sw.min_bsdf_pdf));
                            replayed = true;
                          };
                        };
                      }
                      $elif(!bs.is_bssrdf & (bs.pdf_w > 0.0f)) {
                        const Float3 cb = sanitize_radiance(sw.beta * bs.weight, allow_signed);
                        $if(is_finite3(cb) & !is_zero_radiance(cb, allow_signed)) {
                          const auto nh = eval_hist.scatter(bs.label, sd.flag, limits);
                          record_shift_step(bs, is_non_adv, nh);
                          replayed = true;
                        };
                      };
                    } else {
                      $if(!base_was_bssrdf & !bs.is_bssrdf & (bs.pdf_w > 0.0f)) {
                        const Float3 cb = sanitize_radiance(sw.beta * bs.weight, allow_signed);
                        $if(is_finite3(cb) & !is_zero_radiance(cb, allow_signed)) {
                          const auto nh = eval_hist.scatter(bs.label, sd.flag, limits);
                          record_shift_step(bs, is_non_adv, nh);
                          replayed = true;
                        };
                      };
                    }
                  };
                };
                $if(!replayed) {
                  if (has_sss) {
                    $if(base_was_bssrdf) {
                      const Float3 C_sss_x = gdpt_read_rgb3(base_sss_nee_rgb, rbase + depth);
                      $if(!is_zero_radiance(C_sss_x, allow_signed)) {
                        gdpt_accum_grad(accum_gx, accum_gy, sw.grad_idx, sw.grad_axis_and_sign, -C_sss_x);
                      };
                    };
                  }
                  flush_failed_from(depth + 1u, Bool{true}, Bool{true}, Bool{true}, Bool{true}, depth + 2u);
                };
              };
            };
          };
          };
        },
        shift_eval);

    $if(advance) {
      const Float next_tmax =
          surf_opts.ambient_occlusion_bounce_approximation
              ? bidir_ao_ray_tmax(
                    scene, params, bidir_is_ao_bounce(SurfaceHistory{next_sw.history}, params),
                    next_sw.mis_receiver_obj)
              : Float{kInfDist};
      $if(next_same_depth) {
        emit_same(next_sw, next_tmax);
      }
      $else {
        emit(next_sw, next_tmax);
      };
    };
    };
  };
}

inline void resolve_shift_shadow(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    const Var<GdptGradShadowItemGpu> &it,
    const BufferFloat &accum_gx, const BufferFloat &accum_gy,
    scheduler::ReplayStages residency = {}) noexcept {
  const auto ray = make_ray(it.origin, it.dir, 0.0f, it.t_max);
  Float3 tr = make_float3(1.0f);
  Bool missed = false;
  if (scene->has_transparent_shadow_materials) {
    $if(it.vis_mask == kGdptShadowVisibility) {
      tr = bidir::connection_transmittance(
          scene, params, ray, it.skip_inst0, it.skip_prim0, it.skip_inst1, it.skip_prim1,
          bidir::SurfaceHistory{it.history}, residency);
      missed = !bidir::is_black(tr);
    }
    $else {
      missed = bidir::segment_visible(
          scene, ray, it.skip_inst0, it.skip_prim0, it.skip_inst1, it.skip_prim1,
          it.vis_mask, residency);
    };
  } else {
    missed = bidir::segment_visible(
        scene, ray, it.skip_inst0, it.skip_prim0, it.skip_inst1, it.skip_prim1,
        it.vis_mask, residency);
  }
  const Float3 delta = select(
      -it.C_base,
      it.shift_w * (it.C_off * tr - it.C_base),
      missed);
  gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign, delta);
}

template<typename Visible>
inline void check_reconnection(
    const std::shared_ptr<SceneData> &scene, const Var<GdptRcVisItemGpu> &it,
    const BufferVar<GdptReconnectRecGpu> &rc_recs, const BufferUInt &base_rc_nee_vis,
    const BufferFloat &rc_base_C_deeper, const BufferFloat &accum_gx,
    const BufferFloat &accum_gy, Visible visible,
    scheduler::ReplayStages residency = {}) noexcept {
  const auto ray = make_ray(it.origin, it.dir, 0.0f, it.t_max);
  const Bool missed = bidir::segment_visible(
      scene, ray, it.skip_inst0, it.skip_prim0, it.skip_inst1, it.skip_prim1,
      select(it.vis_mask, UInt{kGdptRoughScatterVisibility}, it.vis_mask == 0u),
      residency);
  $if(missed) {
    visible();
  }
  $else {
    gdpt_flush_rc_rec(rc_recs, base_rc_nee_vis, rc_base_C_deeper,
                      accum_gx, accum_gy, it.base_lane,
                      it.grad_idx, it.grad_axis_and_sign,
                      scene && bidir::bidir_scene_may_have_ray_portal(*scene));
  };
}

inline void evaluate_reconnection(
    const std::shared_ptr<SceneData> &scene, CameraProjection proj,
    const Var<RenderKernelParameters> &params, const Var<GdptRcVisItemGpu> &it,
    const BufferVar<GdptReconnectRecGpu> &rc_recs, const BufferUInt &base_rc_nee_vis,
    const BufferFloat &rc_L_deeper, const BufferFloat &rc_base_C_deeper,
    const BufferFloat &accum_gx, const BufferFloat &accum_gy, Float tau_r,
    bidir::BidirSurfaceContextOptions surf_opts = {}) noexcept {
  using namespace bidir;
  const UInt b = it.base_lane;
  const auto rc = rc_recs.read(b);
  const Float3 wi_world = safe_normalize(it.y_prev_p - rc.x_k_p);

  const bool allow_signed = scene && bidir::bidir_scene_may_have_ray_portal(*scene);
  const auto limits = bidir::bidir_state_limits(params, surf_opts.surface_reflection_limit);
  BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts.without_lod_telemetry()};
  const BidirSurfaceEvalInput xk_eval{
      .has_ray_differentials = false,
      .ray_time = kBidirDefaultRayTime,
      .rng_hash = 0u,
      .rng_offset = 0u,
      .sample_index = 0u,
      .has_rng = false,
      .record_lod_telemetry = false,
      .minimum_bsdf_pdf = it.min_bsdf_pdf,
  };
  bidir_with_surface_svm(
      scene, surf_ctx, params, rc.x_k_inst, rc.x_k_prim, rc.x_k_bary, wi_world,
      [&](shaders::ShaderData &sd,
          const shaders::ClosurePool &pool,
          const shaders::TransformState &,
          const shaders::TriangleVertices &,
          const shaders::TriangleNormals &,
          Bool) noexcept {
        // 1. rc_nee at x_k
        $if(base_rc_nee_vis.read(b) != 0u) {
          const auto ev_nee = partitioned_bsdf::evaluate_partition(
              surf_ctx, sd, pool, rc.rc_nee_wi, Bool{true}, tau_r,
              rc.rc_nee_shader_flags, rc.rc_nee_light_obj, nullptr, &limits);
          const Bool is_delta_l = (rc.flags & kGdptRcNeeIsDelta) != 0u;
          const Float mis_nee_y = select(
              rc.rc_nee_pdf_solid / max(rc.rc_nee_pdf_solid + ev_nee.pdf_w, 1.0e-12f),
              1.0f, is_delta_l);
          const Float3 C_off_nee = sanitize_radiance(
              it.y_prev_beta_f_over_pdf * ev_nee.f_cos * rc.rc_nee_Le_over_pdf * mis_nee_y,
              allow_signed);
          $if((ev_nee.pdf_w > 0.0f) & !is_zero_radiance(ev_nee.f_cos, allow_signed) &
              is_finite3(C_off_nee) & !is_zero_radiance(C_off_nee, allow_signed)) {
            const Float w_nee = 1.0f / (1.0f + it.r_prev);
            gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign,
                            w_nee * (C_off_nee - rc.rc_nee_base_C));
          }
          $else {
            gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign,
                            -rc.rc_nee_base_C);
          };
        };

        // 2. rc_next_em + L_rc_deeper
        $if((rc.flags & kGdptRcHasBsdfCont) != 0u) {
          const Bool next_em_valid = (rc.flags & kGdptRcNextEmValid) != 0u;
          const Float3 C_base_suf =
              select(make_float3(0.0f), rc.rc_next_em_base_C, next_em_valid) +
              gdpt_read_rgb3(rc_base_C_deeper, b);
          $if(!is_zero_radiance(C_base_suf, allow_signed)) {
            const auto ev_k = partitioned_bsdf::evaluate_partition(
                surf_ctx, sd, pool, rc.x_k_wo, Bool{true}, tau_r,
                UInt{shaders::shader_use_mis}, UInt{kInvalidId}, nullptr, &limits);
            $if((ev_k.pdf_w > 0.0f) & (rc.x_k_bsdf_pdf > 0.0f) & !is_zero_radiance(ev_k.f_cos, allow_signed)) {
              const Float mis_next_y = select(
                  ev_k.pdf_w / max(ev_k.pdf_w + rc.rc_next_em_l_pdf_w, 1.0e-12f),
                  1.0f, rc.rc_next_em_l_pdf_w <= 0.0f);
              const Float3 L_after_k =
                  select(make_float3(0.0f), rc.rc_next_em_Le * mis_next_y, next_em_valid) +
                  gdpt_read_rgb3(rc_L_deeper, b);
              const Float ratio_k = ev_k.pdf_w / rc.x_k_bsdf_pdf;
              const Float3 C_off_suf = sanitize_radiance(
                  it.y_prev_beta_f_over_pdf * (ev_k.f_cos / rc.x_k_bsdf_pdf) * L_after_k,
                  allow_signed);
              const Float r_tot = it.r_prev * ratio_k;
              $if(is_finite3(C_off_suf) & !is_zero_radiance(C_off_suf, allow_signed) &
                  !isnan(r_tot) & !isinf(r_tot) & (r_tot >= 0.0f)) {
                const Float w_suf = 1.0f / (1.0f + r_tot);
                gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign,
                                w_suf * (C_off_suf - C_base_suf));
              }
              $else {
                gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign,
                                -C_base_suf);
              };
            }
            $else {
              gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign,
                              -C_base_suf);
            };
          };
        };
      },
      xk_eval);
}

} // namespace psycles::render::detail::gdpt
