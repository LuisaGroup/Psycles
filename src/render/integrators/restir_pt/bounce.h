#pragma once

#include "../../samplers/pcg.h"
#include "../../sensors/raster_layout.h"
#include "../../schedule/coro/residency.h"
#include "../transport/bidir/subsurface.h"
#include "../transport/ris/candidate.h"
#include "../transport/ris/shift.h"
#include "../transport/shift/visibility.h"

#include <psycles/compiler/svm/types.h>
#include <psycles/render/shaders/closures/closure.h>

#include <algorithm>
#include <optional>

namespace psycles::render::detail::restir_pt::recording {

using namespace bidir;
using namespace ris;
using luisa::compute::isinf;
using luisa::compute::isnan;

// A recording-time view of one bounce. The estimator owns light selection,
// path weights and reconnection. Its caller owns the successor and the one
// smooth visibility task, including their storage and scheduling.
struct IndirectBounce {
  BufferFloat4 &prim_ng_depth;
  BufferFloat4 &prim_p_flags;
  BufferFloat4 &prim_ns_scale;
  BufferFloat4 &prim_alb;
  BufferFloat4 &prim_beta;
  BufferFloat4 &prim_wi_bu;
  BufferUInt4 &prim_ip_bv;
  BufferUInt &prim_fb;
  BufferFloat2 &m_pair;
  BufferFloat &direct_emit;
  BufferFloat &pass_transparency;
  BufferFloat4 &di_em_fw;
  BufferVar<RestirDiGeomGpu> &di_em_geom;
  BufferFloat4 &gi_fw;
  BufferVar<RestirGiGeomGpu> &gi_geom;
  BufferFloat &gi_init_wsum;
  BufferUInt &gi_init_rng;
  BufferVar<RestirRcMetaGpu> &rc_meta;
  BufferUInt &rc_meta_valid;
  BufferFloat &rc_sum_F;
  BufferFloat &rc_sum_Ltail;
  BufferVar<RestirShadowRayGpu> &deep_nee_rays;
  BufferVar<RestirDeepNeePayloadGpu> &deep_nee_payloads;
  BufferVar<RestirShadowRayGpu> &delayed_di_rays;
  BufferFloat4 &delayed_di_fw_pl;
  BufferVar<RestirDiGeomGpu> &delayed_di_geom_pl;
  BufferUInt &counters;
  UInt &deep_cap;
  UInt &di_cap;
  Var<RenderKernelParameters> &params;
  UInt &max_depth;
  UInt &pass_id;
  Float &tau_r;
  Float &d_min;
  BidirSurfaceContextOptions surf_opts{};

  void shade(const std::shared_ptr<SceneData> &scene, scene::CameraProjection proj,
             const BidirLightMeta &light_meta,
             bool delayed_di, const auto &emit_di_nee_at_primary, UInt pix,
             UInt /*step_idx*/, const Var<WfTraceHitGpu> &hit, Var<RestirInitWalkGpu> &ws,
             const auto &enqueue_smooth, const auto &resume,
             const auto &resume_same) const noexcept {
    const std::uint32_t m_gi_cands = 1u;
    const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
    const auto limits = bidir_state_limits(params, surf_opts.surface_reflection_limit);
    const UInt packed_state = ws.bounce_flags_pad.x;
    const UInt rc_bounce = restir_walk_rc_bounce(packed_state);
    const UInt prim_bounce = restir_walk_prim_bounce(packed_state);
    const UInt prev_flags = restir_walk_prev_flags(packed_state);
    const UInt init_rc_flags = restir_walk_rc_flags(packed_state);
    const Float cur_dP = ws.mis_origin_pad.w;
    const Float cur_dD = ws.bary_flags_dist.z;
    const SurfaceHistory cur_hist{
        make_uint2(ws.bounce_flags_pad.w, ws.hist_min_pdf_pad.x)};
    const Float cur_min_bsdf_pdf = as<float>(ws.hist_min_pdf_pad.y);
    const UInt depth = cur_hist.bounce() + 1u;
    const UInt cur_rng_depth =
        depth + cur_hist.transparent_bounce() * 17u + cur_hist.portal_bounce() * 31u;
    const UInt path_seed = as<luisa::uint>(ws.beta_after_rc_seed.w);
    const Bool prev_is_delta = (prev_flags & kWalkPrevDelta) != 0u;
    const Bool prev_is_rough = (prev_flags & kWalkPrevRough) != 0u;
    const Bool prev_has_trans = (prev_flags & kWalkPrevHasTrans) != 0u;
    const Bool prev_valid_mis = (prev_flags & kWalkPrevValidMis) != 0u;
    const Bool crossed_sss = (prev_flags & kWalkCrossedSubsurface) != 0u;
    const Bool prev_trans_bg = cur_hist.transparent_background();
    const Bool opaque_bg = params.transparent_background == 0u;
    const Bool is_primary_cam =
        (cur_hist.bounce() == 0u) & !crossed_sss & (cur_hist.portal_bounce() == 0u);
    const Bool ao_bounce =
        surf_opts.ambient_occlusion_bounce_approximation
            ? bidir_is_ao_bounce(cur_hist, params)
            : Bool{false};
    const Float ray_tmax =
        surf_opts.ambient_occlusion_bounce_approximation
            ? bidir_ao_ray_tmax(scene, params, ao_bounce, ws.bounce_flags_pad.z)
            : Float{kInfDist};
    const auto fwd_rcvr = make_forward_receiver_context(
        prev_valid_mis, ws.mis_origin_pad.xyz(),
        bidir_unpack_octahedral_normal(ws.bounce_flags_pad.y),
        prev_has_trans, ws.bounce_flags_pad.z, cur_hist.traversal_visibility(),
        is_primary_cam)
        .with_history(cur_hist);

    const Float tri_t = select(ray_tmax, hit.t, hit.hit != 0u);
    Bool terminated_primary = false;
    Var<BidirAnalyticAreaHit> al_hit{};
    al_hit.valid = false;
    $if(!ao_bounce) {
      $if(is_primary_cam) {
        const auto al = bidir_accumulate_forward_analytic_lights(
            scene, light_meta, params, ws.ray_o_pdf.xyz(), ws.ray_d_skip_inst.xyz(), tri_t,
            cur_hist, Bool{false}, &fwd_rcvr);
        const Float3 al_rad = sanitize_radiance(ws.beta_skip_prim.xyz() * al.radiance, allow_signed);
        $if(!is_zero_radiance(al_rad, allow_signed)) {
          wf_atomic_add_rgb3(direct_emit, pix, al_rad, allow_signed);
        };
        terminated_primary = al.terminated;
      }
      $else {
        al_hit = bidir_intersect_analytic_area_light(
            scene, light_meta, params, ws.ray_o_pdf.xyz(), ws.ray_d_skip_inst.xyz(), tri_t,
            cur_hist, prev_has_trans, &fwd_rcvr);
      };
    };

    auto handle_em_hit = [&](Float3 Le, Float l_pdf_w, Float3 hp, Float3 hng, Float ht,
                             UInt em_inst, UInt em_prim,
                             Bool is_env, Bool two_sided, Float em_pdf_pos,
                             Bool em_use_mis, UInt analytic_prim,
                             UInt em_shader_flags = UInt{shaders::shader_use_mis},
                             UInt em_light_obj = UInt{kInvalidId}) noexcept {
      Float mis_w = 1.0f;
      $if(!prev_is_delta & em_use_mis & (l_pdf_w > 0.0f)) {
        mis_w = ws.ray_o_pdf.w / max(ws.ray_o_pdf.w + l_pdf_w, 1.0e-20f);
      };
      const Float3 F_em = sanitize_radiance(ws.beta_skip_prim.xyz() * Le * mis_w, allow_signed);
      $if(!is_zero_radiance(F_em, allow_signed)) {
        $if((prim_bounce == 0u) | (crossed_sss & (rc_bounce == 0u))) {
          // Primary specular chain or post-BSSRDF path before any reconnection.
          wf_atomic_add_rgb3(direct_emit, pix, F_em, allow_signed);
        }
        $elif(depth == prim_bounce + 1u) {
          // First rough bounce emission hit -> merge into ReSTIR DI for spatial reuse!
          const Float cos_l = abs(dot(hng, -ws.ray_d_skip_inst.xyz()));
          const Bool to_di = prev_is_rough & (is_env | ((ht > 1.0e-4f) & (cos_l > shift::min_cosine)));
          $if(to_di) {
            di_em_fw.write(pix, make_float4(F_em, 1.0f));
            Float3 em_rc_p;
            Float em_pdf = 0.0f;
            Float3 em_lt;
            $if(is_env) {
              em_rc_p = ws.ray_d_skip_inst.xyz();
              em_pdf = l_pdf_w;
              em_lt = sanitize_radiance(Le / max(ws.ray_o_pdf.w, 1.0e-20f), allow_signed);
            }
            $else {
              const Float3 d_mis = hp - ws.mis_origin_pad.xyz();
              const Float dist_sq = select(
                  max(ht * ht, 1.0e-20f), max(dot(d_mis, d_mis), 1.0e-20f), prev_valid_mis);
              const Float q0 = ws.ray_o_pdf.w * cos_l / dist_sq;
              em_rc_p = hp;
              em_pdf = em_pdf_pos;
              em_lt = select(
                  sanitize_radiance(Le / max(q0, 1.0e-20f), allow_signed),
                  make_float3(1.0f / max(q0, 1.0e-20f)),
                  analytic_prim != kInvalidId);
            };
            Var<RestirDiGeomGpu> dg_em{};
            dg_em.rc_p_pdf = make_float4(em_rc_p, em_pdf);
            dg_em.rc_ng_inst = make_float4(hng, as<float>(em_inst));
            dg_em.L_tail_prim = make_float4(
                em_lt, as<float>(select(em_prim, em_light_obj, em_inst == kInvalidId)));
            dg_em.flags_pad = make_uint4(
                select(0u, kRcFlagIsInfinite, is_env) |
                    select(0u, kRcFlagTwoSided, two_sided) |
                    select(0u, kRcFlagNoMis, !em_use_mis),
                select(UInt{kInvalidId}, analytic_prim, !is_env),
                em_shader_flags, em_light_obj);
            di_em_geom.write(pix, dg_em);
          }
          $else {
            wf_atomic_add_rgb3(direct_emit, pix, F_em, allow_signed);
          };
        }
        $else {
          $if(rc_bounce == 0u) {
            Float4 gfw = gi_fw.read(pix);
            Float wsum = gi_init_wsum.read(pix);
            UInt grng = gi_init_rng.read(pix);
            auto gg = gi_geom.read(pix);
            Bool won = false;
            const UInt meta = restir_pack_meta(kRcPureReplay, 0u, depth - 1u);
            const UInt flags = select(0u, kRcFlagTargetIsEnv, is_env);
            restir_init_ris_update_soa(
                gfw, wsum, grng, gg, F_em, make_float3(0.0f), make_float3(0.0f),
                make_float3(0.0f), make_float3(0.0f), make_float2(0.0f), 0.0f,
                kInvalidId, kInvalidId, flags, meta, path_seed, won, allow_signed);
            gi_init_wsum.write(pix, wsum);
            gi_init_rng.write(pix, grng);
            $if(won) {
              gi_fw.write(pix, gfw);
              gi_geom.write(pix, gg);
            };
          }
          $else {
            const UInt ws_rc_flags = init_rc_flags;
            const Bool is_lamb = (ws_rc_flags & kRcFlagX2Lambert) != 0u;
            const Bool one_after_rc = (depth == rc_bounce + 1u);
            $if(one_after_rc & !is_lamb & (l_pdf_w > 0.0f) &
                ((em_shader_flags & shaders::shader_exclude_any) == 0u) &
                !Bool{scene->light_contributions.has_value()}) {
              Float4 gfw = gi_fw.read(pix);
              Float wsum = gi_init_wsum.read(pix);
              UInt grng = gi_init_rng.read(pix);
              auto gg = gi_geom.read(pix);
              Bool won = false;
              const Float3 lt = sanitize_radiance(Le / max(ws.rc_p_q0.w, 1.0e-20f), allow_signed);
              restir_init_ris_update_soa(
                  gfw, wsum, grng, gg, F_em, lt,
                  ws.rc_p_q0.xyz(), ws.rc_ng_inst.xyz(), ws.rc_wo_prim.xyz(), ws.bary_flags_dist.xy(),
                  l_pdf_w, as<luisa::uint>(ws.rc_ng_inst.w), as<luisa::uint>(ws.rc_wo_prim.w),
                  ws_rc_flags | kRcFlagX2NextBsdfLight,
                  restir_pack_meta(kRcDirectSurface, rc_bounce, 0u), path_seed, won, allow_signed);
              gi_init_wsum.write(pix, wsum);
              gi_init_rng.write(pix, grng);
              $if(won) {
                gi_fw.write(pix, gfw);
                gi_geom.write(pix, gg);
              };
            }
            $else {
              const Float3 lt = sanitize_radiance(
                  ws.beta_after_rc_seed.xyz() * Le * mis_w / max(ws.rc_p_q0.w, 1.0e-20f),
                  allow_signed);
              wf_atomic_add_rgb3(rc_sum_F, pix, F_em, allow_signed);
              wf_atomic_add_rgb3(rc_sum_Ltail, pix, lt, allow_signed);
            };
          };
        };
      };
    };

    $if(!terminated_primary) {
    $if(al_hit.valid) {
      const Float cos_l = max(abs(dot(al_hit.ng, -ws.ray_d_skip_inst.xyz())), 1.0e-6f);
      const Float3 d_mis = al_hit.hit_p - ws.mis_origin_pad.xyz();
      const Float mis_dist_sq = select(
          al_hit.t * al_hit.t, max(dot(d_mis, d_mis), 1.0e-12f), prev_valid_mis);
      const Float canon_pdf_pos = select(
          0.0f,
          bidir_analytic_light_canonical_area_pdf(
              scene, light_meta, al_hit.light_idx, ws.ray_o_pdf.xyz(),
              al_hit.hit_p, al_hit.ng),
          al_hit.pdf_solid > 0.0f);
      const Float l_pdf_w = select(
          0.0f, shift::solid_angle_pdf(canon_pdf_pos, cos_l, mis_dist_sq),
          al_hit.use_mis);
      const UInt analytic_prim = select(
          kInvalidId, kAnalyticLightTag | al_hit.light_idx,
          bidir_analytic_light_is_constant_emission(scene, light_meta, al_hit.light_idx));
      UInt al_shader_flags = UInt{shaders::shader_use_mis};
      UInt al_light_obj = UInt{kInvalidId};
      if (scene->light_count > 0u) {
        const auto al_light =
            scene->light_buffer->read(min(al_hit.light_idx, scene->light_count - 1u));
        al_shader_flags = al_light.source_shader_flags;
        al_light_obj = al_light.source_object_index;
      }
      handle_em_hit(al_hit.Le, l_pdf_w, al_hit.hit_p, al_hit.ng, al_hit.t,
                    kInvalidId, kInvalidId, Bool{false}, Bool{false},
                    select(0.0f, canon_pdf_pos, al_hit.use_mis),
                    al_hit.use_mis, analytic_prim, al_shader_flags, al_light_obj);
    }
    $elif(hit.hit == 0u) {
      $if(!opaque_bg & prev_trans_bg) {
        pass_transparency.write(
            pix, pass_transparency.read(pix) + average_transparency(ws.beta_skip_prim.xyz()));
      };
      Var<BidirDistantLightHit> dist_hit{};
      dist_hit.valid = false;
      $if(!ao_bounce) {
        dist_hit = bidir_intersect_distant_light(
            scene, light_meta, params, ws.ray_o_pdf.xyz(), ws.ray_d_skip_inst.xyz(),
            cur_hist, &fwd_rcvr);
      };
      $if(dist_hit.valid) {
        UInt dist_flags = dist_hit.shader_id;
        UInt dist_obj = UInt{kInvalidId};
        if (scene->light_count > 0u) {
          const auto dl =
              scene->light_buffer->read(min(dist_hit.light_idx, scene->light_count - 1u));
          dist_flags = dl.source_shader_flags;
          dist_obj = dl.source_object_index;
        }
        const Float dist_l_pdf_w = select(0.0f, dist_hit.unif_pdf_dir, dist_hit.use_mis);
        handle_em_hit(dist_hit.Le, dist_l_pdf_w, ws.ray_o_pdf.xyz(),
                      -ws.ray_d_skip_inst.xyz(), kInfDist,
                      kInvalidId, kInvalidId, Bool{true}, Bool{false}, 0.0f,
                      dist_hit.use_mis, kInvalidId, dist_flags, dist_obj);
      }
      $elif(opaque_bg | !prev_trans_bg) {
        if (light_meta.has_background) {
          const UInt env_lcg = bidir_shader_lcg_state(
              path_seed, cur_hist.rng_offset(), pass_id);
          Float3 env_L = bidir_eval_env_radiance(
              scene, light_meta, params, ws.ray_o_pdf.xyz(), ws.ray_d_skip_inst.xyz(),
              cur_hist, BackgroundEvaluation::forward, &fwd_rcvr, cur_dD, env_lcg);
          $if(ao_bounce) {
            env_L = sanitize_radiance(env_L * params.ambient_occlusion_factor, allow_signed);
          };
          const UInt env_obj = UInt{scene->source_background_object_index};
          const UInt env_flags = UInt{scene->background_shader_flags};
          const Bool env_linked =
              scene->has_shadow_links ? uses_linked_shadows(*scene, env_obj) : Bool{false};
          const Bool env_use_mis =
              !ao_bounce &
              Bool{(light_meta.has_env_in_dist != 0u) &&
                   ((scene->background_shader_flags & shaders::shader_use_mis) != 0u)} &
              !env_linked;
          const Float env_sel = std::max(light_meta.light_selection_pdf, 0.0f);
          // Match NEE `unif_pdf_solid` canonical measure on position-independent shifts
          // whenever portals make NEE position-dependent.
          const Float pos_pdf = bidir_env_pdf_dir(
              scene, light_meta, params, ws.ray_o_pdf.xyz(), ws.ray_d_skip_inst.xyz(), env_sel);
          const Float l_pdf_w = select(
              0.0f,
              (scene->background_portal_weight > 0.0f)
                  ? select(0.0f,
                           bidir_env_pdf_dir_infinite(scene, light_meta, params,
                                                      ws.ray_d_skip_inst.xyz(), env_sel),
                           pos_pdf > 0.0f)
                  : pos_pdf,
              env_use_mis);
          handle_em_hit(env_L, l_pdf_w, ws.ray_o_pdf.xyz(), -ws.ray_d_skip_inst.xyz(), kInfDist,
                        kInvalidId, kInvalidId, Bool{true}, Bool{false}, 0.0f,
                        env_use_mis, kInvalidId, env_flags, env_obj);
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
              ? cur_hist.with_flags(ao_def_flags)
              : cur_hist;
      const Bool eval_term_on_next = eval_hist.terminate_on_next_surface();
      const Bool eval_term_after_trans = eval_hist.terminate_after_transparent();
      const Float3 wi = -ws.ray_d_skip_inst.xyz();
      BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts};
      const UInt full_px = sensors::full_raster_pixel(params, pix);
      const BidirSurfaceEvalInput bounce_eval{
          .ray_dP = cur_dP,
          .ray_dD = cur_dD,
          .has_ray_differentials = true,
          .dP_is_at_hit = false,
          .ray_time = kBidirDefaultRayTime,
          .rng_hash = path_seed,
          .rng_offset = eval_hist.rng_offset(),
          .sample_index = pass_id,
          .has_rng = true,
          .is_primary_camera_ray = is_primary_cam,
          .has_primary_override = true,
          .full_pixel_idx = full_px,
          .record_lod_telemetry = true,
          .minimum_bsdf_pdf = cur_min_bsdf_pdf,
      };
      BidirSubsurfaceRequest sss_req{};
      const Float3 sss_entry_beta = ws.beta_skip_prim.xyz();
      visit_surface_hit(
          scene, surf_ctx, params,
          make_ray(ws.ray_o_pdf.xyz(), ws.ray_d_skip_inst.xyz(), 0.0f, ray_tmax),
          hit.inst, hit.prim, hit.bary, hit.t, eval_hist,
          [&](shaders::ShaderData &sd,
              const shaders::ClosurePool &pool,
              const shaders::TransformState &transforms,
              const shaders::TriangleVertices &verts,
              const shaders::TriangleNormals &norms,
              Bool backfacing) noexcept {
            const auto holdout =
                bidir_apply_surface_holdout(*scene, sd, eval_hist, ws.beta_skip_prim.xyz());
            $if(holdout.transparency_add > 0.0f) {
              pass_transparency.write(
                  pix, pass_transparency.read(pix) + holdout.transparency_add);
            };
            $if(!holdout.terminated) {
            const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
            const Float3 sp = dg.p;
            const Bool is_curve =
                (sd.type & static_cast<unsigned>(compiler::svm::PRIMITIVE_CURVE)) != 0u;
            const UInt hit_obj = bidir_instance_source_object(scene, hit.inst);
            const auto hs = eval_hist.shader_state();
            const Bool em_vis = bidir_forward_emission_visible(
                *scene, sd.shader, hit_obj, hs.visibility, hs.flag, &fwd_rcvr);
            const Float3 em = bidir_shader_emission_radiance(sd) *
                              bidir_apply_forward_light_contribution(
                                  *scene, hit_obj, hs.visibility, hs.flag);
            $if(em_vis & !is_black(em)) {
              const auto faces = sampled_faces(scene, sd, hit.inst);
              const Bool tri_linked =
                  scene->has_shadow_links ? uses_linked_shadows(*scene, hit_obj) : Bool{false};
              const Bool tri_use_mis = faces.samples(backfacing) & !tri_linked;
              const Float cos_l = max(abs(dot(dg.ng, wi)), 1.0e-6f);
              const Float3 d_mis = sp - ws.mis_origin_pad.xyz();
              const Float mis_dist_sq = select(
                  hit.t * hit.t, max(dot(d_mis, d_mis), 1.0e-12f), prev_valid_mis);
              const Float l_pdf_w = select(
                  0.0f,
                  (light_meta.triangle_area_pdf > 0.0f)
                      ? (light_meta.triangle_area_pdf * mis_dist_sq / cos_l)
                      : 0.0f,
                  tri_use_mis);
              const UInt em_shader_flags =
                  bidir_surface_emissive_shader_flags(scene, hit.inst, sd.shader, tri_use_mis);
              handle_em_hit(em, l_pdf_w, sp, dg.ng, hit.t,
                            hit.inst, hit.prim, Bool{false}, faces.front & faces.back,
                            select(0.0f, std::max(light_meta.triangle_area_pdf, 0.0f), tri_use_mis),
                            tri_use_mis, kInvalidId, em_shader_flags, hit_obj);
            };

            const Bool can_advance =
                !eval_term_on_next & !eval_term_after_trans & !ao_bounce &
                (eval_hist.bounce() < params.max_bounces) & (depth <= max_depth);
            const Bool can_pass_through =
                !eval_term_on_next & (bidir_pool_has_transparent(pool) | Bool{allow_signed});
            $if(can_advance | can_pass_through) {
              Bool has_bsdf = false;
              Bool has_bssrdf = false;
              Bool is_pure_rough = false;
              partitioned_bsdf::classify(pool, tau_r, has_bsdf, has_bssrdf, is_pure_rough);
              const Bool has_trans_cur = bidir_pool_has_transmission(pool);

              Bool has_rough = is_pure_rough;
              $if(!has_rough & has_bsdf) {
                UInt ci = 0u;
                $while(ci < pool.count()) {
                  $if(partitioned_bsdf::closure_is_rough(pool, ci, tau_r)) {
                    has_rough = true;
                  };
                  ci += 1u;
                };
              };

              Bool landing_primary = false;
              Bool trigger_surf_rc = false;
              $if(can_advance & has_bsdf) {
                // ---- Case A: Primary Specular Chain Landing (d == 2..3 behind MistBox/Water/Glass!) ----
                landing_primary =
                    (prim_bounce == 0u) & !crossed_sss &
                    (depth <= kRestirMaxPrimBounce) & has_rough;
                $if(landing_primary) {
                  Bool is_rough_diff = false;
                  Float3 diff_albedo = make_float3(0.0f);
                  Float diff_pdf_scale = 0.0f;
                  restir_detect_rough_diffuse(
                      pool, dg.ng, dg.ns, tau_r, is_rough_diff, diff_albedo, diff_pdf_scale);
                  const UInt pflags = kPrimValid |
                                      select(0u, kPrimPureLambert, is_rough_diff) |
                                      kPrimHasRough |
                                      select(0u, kPrimPureRough, is_pure_rough) |
                                      select(0u, kPrimIsCurve, is_curve);
                  const UInt fb = restir_pack_prim_fb(pflags, depth);
                  const Float cum_d = ws.bary_flags_dist.w + hit.t;
                  prim_ng_depth.write(pix, make_float4(dg.ng, cum_d));
                  prim_p_flags.write(pix, make_float4(sp, 0.0f));
                  prim_ns_scale.write(pix, make_float4(dg.ns, diff_pdf_scale));
                  prim_alb.write(pix, make_float4(diff_albedo, 0.0f));
                  prim_beta.write(pix, make_float4(ws.beta_skip_prim.xyz(), 0.0f));
                  prim_wi_bu.write(pix, make_float4(wi, hit.bary.x));
                  prim_ip_bv.write(pix, make_uint4(hit.inst, hit.prim, as<luisa::uint>(hit.bary.y), fb));
                  prim_fb.write(pix, fb);
                  m_pair.write(pix, make_float2(1.0f, 1.0f));

                  if (delayed_di) {
                    emit_di_nee_at_primary(
                        light_meta,
                        surf_ctx, sd, pool, sp, dg.ng, dg.ns, hit.inst, hit.prim,
                        ws.beta_skip_prim.xyz(), is_rough_diff, is_pure_rough, diff_albedo, diff_pdf_scale,
                        eval_hist, pix, eval_hist.bounce(), path_seed, pass_id, params, tau_r,
                        delayed_di_rays, delayed_di_fw_pl, delayed_di_geom_pl,
                        counters, 4u, di_cap);
                  }

                  ws.bounce_flags_pad.x =
                      restir_walk_set_prim_bounce(ws.bounce_flags_pad.x, depth); // prim_bounce = depth
                }
                $else {
                  // ---- Case B: Standard Indirect GI Bounce ----
                  Bool is_pure_lambert = false;
                  Float3 lambert_albedo = make_float3(0.0f);
                  restir_detect_pure_lambert(pool, dg.ng, dg.ns, is_pure_lambert, lambert_albedo);

                  trigger_surf_rc =
                      !crossed_sss & !has_bssrdf &
                      (prim_bounce > 0u) & (depth == prim_bounce + 1u) &
                      (rc_bounce == 0u) & shift::reconnect_surface(
                          prev_is_rough, has_rough, is_curve, hit.t, abs(dot(dg.ng, wi)), d_min);
                  const Float cos_kx = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                  const Float q0_xk = shift::area_pdf(ws.ray_o_pdf.w, cos_kx, max(hit.t * hit.t, 1.0e-20f));

                  // Light-Tree / Fast-proxy M_gi pre-shadow RIS + 1 exact BSDF eval
                  const auto rcvr = make_shading_receiver_context(
                      sp, dg.ns, has_trans_cur, hit_obj, eval_hist.traversal_visibility(),
                      Bool{true}, is_primary_cam, eval_hist.bounce())
                      .with_history(eval_hist);
                  const Bool use_multi_nee =
                      (m_gi_cands > 1u) & ((rc_bounce > 0u) | trigger_surf_rc);
                  const UInt n_cands = select(1u, m_gi_cands, use_multi_nee);
                  UInt nee_rng = samplers::pcg::mix(path_seed ^ (cur_rng_depth * 0x9e3779b9u), 71u);
                  Float nee_wsum = 0.0f;
                  Float best_q = 0.0f;
                  Float best_unif_pdf_s = 0.0f;
                  Var<BidirLightLiSample> best_li{};
                  best_li.valid = false;

                  $if(!use_multi_nee) {
                    const Float u_l = restir_rand_nee_light(path_seed, cur_rng_depth);
                    const Float2 u_2d = restir_rand_nee_2d(path_seed, cur_rng_depth);
                    Float unif_ps = 0.0f;
                    const auto li = bidir_light_sample_li(
                        scene, light_meta, params, sp, u_l, u_2d, &unif_ps, &rcvr);
                    $if(li.valid & (li.pdf_solid > 0.0f)) {
                      best_li = li;
                      best_unif_pdf_s = unif_ps;
                      best_q = 1.0f;
                      nee_wsum = 1.0f;
                    };
                  }
                  $else {
                    UInt mi = 0u;
                    $while(mi < n_cands) {
                      const Float u_l = restir_next_u(nee_rng);
                      const Float2 u_2d = make_float2(restir_next_u(nee_rng), restir_next_u(nee_rng));
                      Float unif_ps = 0.0f;
                      const auto li = bidir_light_sample_li(
                          scene, light_meta, params, sp, u_l, u_2d, &unif_ps, &rcvr);
                      $if(li.valid & (li.pdf_solid > 0.0f)) {
                        const Float ndl = dot(dg.ns, li.wi);
                        const Float cos_p = select(max(ndl, 0.05f), max(ndl, 0.0f), is_pure_lambert);
                        const Float q = cos_p * restir_target_pdf(li.Le, allow_signed) / max(li.pdf_solid, 1.0e-20f);
                        $if(q > 0.0f) {
                          $if(stream_candidate(nee_wsum, q, nee_rng)) {
                            best_li = li;
                            best_unif_pdf_s = unif_ps;
                            best_q = q;
                          };
                        };
                      };
                      mi += 1u;
                    };
                  };

                  $if(best_li.valid & (best_q > 0.0f)) {
                    const Float W_nee = select(
                        1.0f,
                        (nee_wsum / cast<float>(n_cands)) / max(best_q, 1.0e-20f),
                        use_multi_nee);
                    const Float unif_p = max(best_unif_pdf_s, 1.0e-20f);
                    Float3 f_r = make_float3(0.0f);
                    Float pdf_r = 0.0f;
                    Float3 f_s = make_float3(0.0f);
                    Float pdf_s = 0.0f;
                    $if(is_pure_lambert) {
                      const Float cos_o = max(dot(dg.ns, best_li.wi), 0.0f);
                      const Float diff_scale = bidir_diffuse_light_scale(
                          *scene, best_li.shader_flags, best_li.light_obj);
                      f_r = lambert_albedo * (kInvPi * cos_o * diff_scale);
                      pdf_r = cos_o * kInvPi;
                    }
                    $else {
                      const auto ev_b = partitioned_bsdf::evaluate_both(
                          surf_ctx, sd, pool, best_li.wi, tau_r,
                          best_li.shader_flags, best_li.light_obj);
                      f_r = ev_b.f_rough;
                      pdf_r = ev_b.pdf_rough;
                      f_s = ev_b.f_smooth;
                      pdf_s = ev_b.pdf_smooth;
                    };
                    const Float mis_r = select(
                        unif_p / max(unif_p + pdf_r, 1.0e-20f),
                        1.0f, best_li.is_delta | !best_li.use_mis);
                    const Float mis_s = select(
                        unif_p / max(unif_p + pdf_s, 1.0e-20f),
                        1.0f, best_li.is_delta | !best_li.use_mis);
                    const Float3 beta_v = ws.beta_skip_prim.xyz();
                    const Float3 F_r = sanitize_radiance(
                        beta_v * f_r * (best_li.Le * mis_r * W_nee / best_li.pdf_solid), allow_signed);
                    const Float3 F_s = sanitize_radiance(
                        beta_v * f_s * (best_li.Le * mis_s * W_nee / best_li.pdf_solid), allow_signed);
                    const Bool ok_r = !is_zero_radiance(F_r, allow_signed);
                    const Bool ok_s = !is_zero_radiance(F_s, allow_signed);

                    $if(ok_r | ok_s) {
                      Float3 sr_ro = offset_ray_origin_dir(sp, dg.ng, best_li.wi);
                      Float3 sr_rd = best_li.wi;
                      Float sr_tmax = kInfDist;
                      $if(!best_li.is_infinite) {
                        const auto ray = shift::offset_segment(
                            sp, dg.ng, best_li.light_p, best_li.light_ng, !best_li.is_delta);
                        sr_ro = ray.origin;
                        sr_rd = ray.direction;
                        sr_tmax = ray.maximum;
                      };
                      Var<RestirShadowRayGpu> sr{};
                      sr.origin_tmax = make_float4(sr_ro, sr_tmax);
                      sr.dir_pix = make_float4(sr_rd, as<float>(pix));
                      sr.skip = make_uint4(hit.inst, hit.prim, best_li.shadow_inst, best_li.shadow_prim);
                      sr.history_pad = make_uint4(eval_hist.bits.x, eval_hist.bits.y, 0u, 0u);

                      $if(rc_bounce > 0u) {
                        Var<RestirDeepNeePayloadGpu> pl{};
                        const Float3 unit_L = sanitize_radiance(
                            (f_r * mis_r + f_s * mis_s) *
                            (best_li.Le * W_nee / best_li.pdf_solid), allow_signed);
                        const Float3 lt = sanitize_radiance(
                            ws.beta_after_rc_seed.xyz() * unit_L / max(ws.rc_p_q0.w, 1.0e-20f),
                            allow_signed);
                        pl.F0_pdf = make_float4(sanitize_radiance(F_r + F_s, allow_signed), 0.0f);
                        pl.L_tail_mode = make_float4(lt, as<float>(kInitNeeToGiSum));
                        pl.wo_seed = make_float4(0.0f);
                        const UInt nslot = counters.atomic(3u).fetch_add(1u);
                        $if(nslot < deep_cap) {
                          deep_nee_rays.write(nslot, sr);
                          deep_nee_payloads.write(nslot, pl);
                        };
                      }
                      $elif(trigger_surf_rc) {
                        $if(ok_r) {
                          Var<RestirDeepNeePayloadGpu> pl{};
                          const Bool sum_only_rc =
                              is_pure_lambert |
                              ((best_li.shader_flags & shaders::shader_exclude_any) != 0u) |
                              Bool{scene->light_contributions.has_value()};
                          $if(sum_only_rc) {
                            const Float3 lt = sanitize_radiance(
                                (f_r * mis_r * best_li.Le * W_nee) /
                                max(q0_xk * best_li.pdf_solid, 1.0e-20f), allow_signed);
                            pl.F0_pdf = make_float4(F_r, 0.0f);
                            pl.L_tail_mode = make_float4(lt, as<float>(kInitNeeToGiSum));
                            pl.wo_seed = make_float4(0.0f);
                          }
                          $else {
                            const Float3 lt = sanitize_radiance(
                                (best_li.Le * W_nee) / max(q0_xk * best_li.pdf_solid, 1.0e-20f),
                                allow_signed);
                            pl.F0_pdf = make_float4(F_r, unif_p);
                            pl.L_tail_mode = make_float4(
                                lt, as<float>(kInitNeeToX2Nee |
                                              ((1u | select(0u, 2u, best_li.is_delta | !best_li.use_mis)) << 4u)));
                            pl.wo_seed = make_float4(best_li.wi, 0.0f);
                          };
                          const UInt nslot = counters.atomic(3u).fetch_add(1u);
                          $if(nslot < deep_cap) {
                            deep_nee_rays.write(nslot, sr);
                            deep_nee_payloads.write(nslot, pl);
                          };
                        };
                        $if(ok_s) {
                          Var<RestirDeepNeePayloadGpu> pl{};
                          pl.F0_pdf = make_float4(F_s, 0.0f);
                          pl.L_tail_mode = make_float4(
                              make_float3(0.0f),
                              as<float>(kInitNeeToGiRes | (kRcFlagTargetIsNee << 4u)));
                          pl.wo_seed = make_float4(
                              make_float3(0.0f),
                              as<float>(restir_pack_meta(kRcPureReplay, 0u, depth)));
                          enqueue_smooth(sr, pl);
                        };
                      }
                      $else {
                        $if((prim_bounce == 0u) | crossed_sss) {
                          // Primary specular chain or post-BSSRDF pre-reconnection -> direct_emit!
                          Var<RestirDeepNeePayloadGpu> pl{};
                          pl.F0_pdf = make_float4(sanitize_radiance(F_r + F_s, allow_signed), 0.0f);
                          pl.L_tail_mode = make_float4(
                              make_float3(0.0f), as<float>(kInitNeeToDirectEmit));
                          pl.wo_seed = make_float4(0.0f);
                          const UInt nslot = counters.atomic(3u).fetch_add(1u);
                          $if(nslot < deep_cap) {
                            deep_nee_rays.write(nslot, sr);
                            deep_nee_payloads.write(nslot, pl);
                          };
                        }
                        $else {
                          Var<RestirDeepNeePayloadGpu> pl{};
                          pl.F0_pdf = make_float4(sanitize_radiance(F_r + F_s, allow_signed), 0.0f);
                          pl.L_tail_mode = make_float4(
                              make_float3(0.0f),
                              as<float>(kInitNeeToGiRes | (kRcFlagTargetIsNee << 4u)));
                          pl.wo_seed = make_float4(
                              make_float3(0.0f),
                              as<float>(restir_pack_meta(kRcPureReplay, 0u, depth)));
                          enqueue_smooth(sr, pl);
                        };
                      };
                    };
                  };

                  // Record rc_meta ONCE deterministically when trigger_surf_rc fires!
                  $if(trigger_surf_rc) {
                    Var<RestirRcMetaGpu> rm{};
                    rm.rc_p_inst = make_float4(sp, as<float>(hit.inst));
                    rm.rc_ng_prim = make_float4(dg.ng, as<float>(hit.prim));
                    rm.rc_wo_meta = make_float4(
                        make_float3(0.0f),
                        as<float>(restir_pack_meta(kRcDirectSurface, depth, 0u)));
                    rm.bary_flags_seed = make_float4(
                        hit.bary, as<float>(select(0u, kRcFlagX2Lambert, is_pure_lambert)),
                        as<float>(path_seed | 1u));
                    rc_meta.write(pix, rm);
                    rc_meta_valid.write(pix, 1u);
                  };
                };
              };

              $if(has_bsdf | has_bssrdf) {
                // ---- BSDF / BSSRDF continuation ----
                const auto bs = partitioned_bsdf::sample(
                    surf_ctx, sd, pool, restir_rand_bsdf(path_seed, cur_rng_depth), tau_r,
                    &transforms);
                if (bidir_scene_has_subsurface(*scene)) {
                  $if(can_advance & bs.valid & bs.is_bssrdf) {
                    const Float3 bw = sanitize_radiance(bs.weight, allow_signed);
                    $if(!is_zero_radiance(bw, allow_signed)) {
                      sss_req.active = true;
                      sss_req.entry_p = sp;
                      sss_req.entry_ng = dg.ng;
                      sss_req.entry_ns = dg.ns;
                      sss_req.wi = wi;
                      sss_req.entry_inst = hit.inst;
                      sss_req.entry_prim = hit.prim;
                      sss_req.backfacing = backfacing;
                      sss_req.entry_weight = bw;
                      sss_req.albedo = bs.bssrdf_albedo;
                      sss_req.radius = bs.bssrdf_radius;
                      sss_req.bssrdf_normal = bs.bssrdf_normal;
                      sss_req.ior = bs.bssrdf_ior;
                      sss_req.roughness = bs.bssrdf_roughness;
                      sss_req.anisotropy = bs.bssrdf_anisotropy;
                      sss_req.method = bs.bssrdf_method;
                      sss_req.diffusion_table = bs.bssrdf_table;
                      sss_req.history_bits = eval_hist.bits;
                      sss_req.rng_hash = path_seed;
                      sss_req.sample_index = pass_id;
                    };
                  };
                }
                const Bool is_trans_pass =
                    bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
                const Bool is_non_adv = is_trans_pass | bs.is_portal;
                $if((can_advance | is_non_adv) & bs.valid & !bs.is_bssrdf & (bs.pdf_w > 0.0f)) {
                  // Use live bounce_flags_pad values: landing_primary may update prim_bounce above.
                  const UInt cur_prim_bounce = restir_walk_prim_bounce(ws.bounce_flags_pad.x);
                  const UInt cur_rc_bounce = rc_bounce;
                  const Bool trigger_surf_rc_cont =
                      can_advance & !is_non_adv & !landing_primary & !crossed_sss & !has_bssrdf &
                      (cur_prim_bounce > 0u) &
                      (depth == cur_prim_bounce + 1u) & (cur_rc_bounce == 0u) &
                      shift::reconnect_surface(prev_is_rough, has_rough, is_curve,
                                               hit.t, abs(dot(dg.ng, wi)), d_min) & bs.is_rough;

                  Float3 nb = sanitize_radiance(ws.beta_skip_prim.xyz() * bs.weight, allow_signed);
                  Float3 nb_after = ws.beta_after_rc_seed.xyz();
                  UInt next_rc_bounce = cur_rc_bounce;
                  UInt next_rc_flags = init_rc_flags;
                  Float3 next_rc_p = ws.rc_p_q0.xyz();
                  Float3 next_rc_ng = ws.rc_ng_inst.xyz();
                  Float3 next_rc_wo = ws.rc_wo_prim.xyz();
                  Float2 next_rc_bary = ws.bary_flags_dist.xy();
                  UInt next_rc_inst = as<luisa::uint>(ws.rc_ng_inst.w);
                  UInt next_rc_prim = as<luisa::uint>(ws.rc_wo_prim.w);
                  Float next_rc_q0p = ws.rc_p_q0.w;

                  $if(trigger_surf_rc_cont) {
                    Bool is_pl = false;
                    Float3 pl_alb = make_float3(0.0f);
                    restir_detect_pure_lambert(pool, dg.ng, dg.ns, is_pl, pl_alb);
                    const Float cos_kx = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                    const Float q0_xk = shift::area_pdf(ws.ray_o_pdf.w, cos_kx, max(hit.t * hit.t, 1.0e-20f));
                    next_rc_bounce = depth;
                    next_rc_p = sp;
                    next_rc_ng = dg.ng;
                    next_rc_wo = bs.wo;
                    next_rc_bary = hit.bary;
                    next_rc_inst = hit.inst;
                    next_rc_prim = hit.prim;
                    next_rc_q0p = q0_xk * bs.pdf_w;
                    auto rm = rc_meta.read(pix);
                    rm.rc_wo_meta = make_float4(bs.wo, rm.rc_wo_meta.w);
                    rc_meta.write(pix, rm);
                    $if(is_pl) {
                      next_rc_flags = kRcFlagX2Lambert;
                      nb_after = bs.f_cos;
                    }
                    $else {
                      next_rc_flags = 0u;
                      nb_after = make_float3(1.0f);
                    };
                  }
                  $elif(cur_rc_bounce > 0u) {
                    nb_after = sanitize_radiance(nb_after * bs.weight, allow_signed);
                  };

                  Bool alive = !is_zero_radiance(nb, allow_signed);
                  $if(alive & !is_non_adv & (depth >= 3u) & (cur_prim_bounce > 0u)) {
                    const Float q_rr = clamp(
                        max(abs(nb.x), max(abs(nb.y), abs(nb.z))), 0.1f, 0.95f);
                    $if(restir_rand_rr(path_seed, cur_rng_depth) < q_rr) {
                      nb = nb / q_rr;
                      $if(next_rc_bounce > 0u) {
                        nb_after = nb_after / q_rr;
                      };
                    }
                    $else {
                      alive = false;
                    };
                  };

                  $if(alive) {
                    const Float prev_ray_pdf = ws.ray_o_pdf.w;
                    Float3 no = offset_ray_origin_dir(sp, dg.ng, bs.wo);
                    UInt next_skip_inst = hit.inst;
                    UInt next_skip_prim = hit.prim;
                    $if(bs.is_portal) {
                      no = bs.portal_p;
                      $if(bs.portal_teleported) {
                        next_skip_inst = kInvalidId;
                        next_skip_prim = kInvalidId;
                      };
                    };
                    const auto next_hist = eval_hist.scatter(bs.label, sd.flag, limits);
                    const Bool portal_skip =
                        bs.is_portal | (next_hist.portal_bounce() > eval_hist.portal_bounce());
                    store_continuation(ws, no, bs, nb, hit);
                    ws.ray_o_pdf.w = select(
                        bs.pdf_w, select(prev_ray_pdf * bs.pdf_w, 0.0f, portal_skip), is_non_adv);
                    ws.ray_d_skip_inst.w = as<float>(next_skip_inst);
                    ws.beta_skip_prim.w = as<float>(next_skip_prim);
                    ws.beta_after_rc_seed = make_float4(nb_after, ws.beta_after_rc_seed.w);
                    ws.rc_p_q0 = make_float4(next_rc_p, next_rc_q0p);
                    ws.rc_ng_inst = make_float4(next_rc_ng, as<float>(next_rc_inst));
                    ws.rc_wo_prim = make_float4(next_rc_wo, as<float>(next_rc_prim));
                    Float next_dP = cur_dP;
                    Float next_dD = cur_dD;
                    advance_bidir_ray_cone(cur_dP, cur_dD, hit.t, bs.roughness_sq,
                                           is_non_adv, bs.is_delta, next_dP, next_dD);
                    ws.bary_flags_dist = make_float4(
                        next_rc_bary, next_dD, ws.bary_flags_dist.w + hit.t);
                    const Bool next_has_trans = select(
                        has_trans_cur, select(prev_has_trans, Bool{false}, portal_skip), is_non_adv);
                    const Bool next_valid_mis = select(
                        Bool{true}, select(prev_valid_mis, Bool{false}, portal_skip), is_non_adv);
                    $if(!is_non_adv) {
                      ws.mis_origin_pad = make_float4(sp, next_dP);
                    }
                    $elif(portal_skip) {
                      ws.mis_origin_pad = make_float4(0.0f, 0.0f, 0.0f, next_dP);
                    }
                    $else {
                      ws.mis_origin_pad.w = next_dP;
                    };
                    const UInt next_mis_ns = select(
                        bidir_pack_octahedral_normal(dg.ns),
                        select(ws.bounce_flags_pad.y, UInt{0u}, portal_skip), is_non_adv);
                    const UInt next_mis_obj = select(
                        hit_obj,
                        select(ws.bounce_flags_pad.z, UInt{kInvalidId}, portal_skip), is_non_adv);
                    const Bool next_prev_delta = select(
                        bs.is_delta, select(prev_is_delta, Bool{true}, portal_skip), is_non_adv);
                    const Bool next_prev_rough = select(
                        bs.is_rough, select(prev_is_rough, Bool{false}, portal_skip), is_non_adv);
                    const UInt next_prev_flags =
                        select(0u, kWalkPrevDelta, next_prev_delta) |
                        select(0u, kWalkPrevRough, next_prev_rough) |
                        select(0u, kWalkPrevTransBg, next_hist.transparent_background()) |
                        select(0u, kWalkPrevHasTrans, next_has_trans) |
                        select(0u, kWalkPrevValidMis, next_valid_mis) |
                        select(0u, kWalkCrossedSubsurface, crossed_sss) |
                        select(0u, kWalkPrevSameDepth, is_non_adv);
                    const Float next_min_pdf = select(
                        cur_min_bsdf_pdf, min(cur_min_bsdf_pdf, bs.pdf_w),
                        !is_non_adv & (bs.pdf_w > 0.0f));
                    const Float next_tmax =
                        surf_opts.ambient_occlusion_bounce_approximation
                            ? bidir_ao_ray_tmax(
                                  scene, params, bidir_is_ao_bounce(next_hist, params), next_mis_obj)
                            : Float{kInfDist};
                    ws.bounce_flags_pad = make_uint4(
                        restir_walk_pack_state(
                            next_rc_bounce, cur_prim_bounce, next_prev_flags, next_rc_flags),
                        next_mis_ns, next_mis_obj, next_hist.bits.x);
                    ws.hist_min_pdf_pad = make_uint4(
                        next_hist.bits.y, as<luisa::uint>(next_min_pdf), as<luisa::uint>(next_tmax), 0u);
                    $if(is_non_adv) {
                      resume_same(ws);
                    }
                    $else {
                      resume(ws);
                    };
                  };
                };
              };
            };
            };
          },
          bounce_eval);

      if (bidir_scene_has_subsurface(*scene)) {
        $if(sss_req.active) {
          const UInt cur_prim_bounce = restir_walk_prim_bounce(ws.bounce_flags_pad.x);
          const UInt sss_seed = restir_sss_seed(path_seed, cur_rng_depth);
          const auto exit = bidir_run_subsurface_transport(
              scene, surf_ctx, params, sss_req,
              restir_rand_sss_entry(sss_seed), restir_rand_sss_resample(sss_seed), sss_seed,
              [&](UInt step, UInt slot) noexcept {
                return restir_rand_sss_step(sss_seed, step, slot);
              });
          $if(exit.valid) {
            const Float3 walk_w = sanitize_radiance(sss_req.entry_weight * exit.walk_throughput, allow_signed);
            const Float3 exit_beta = sanitize_radiance(sss_entry_beta * walk_w, allow_signed);
            const SurfaceHistory exit_hist = SurfaceHistory{sss_req.history_bits}.subsurface_exit();
            const Bool exit_can_adv =
                !exit_hist.terminate_on_next_surface() &
                !exit_hist.terminate_after_transparent() &
                (exit_hist.bounce() < params.max_bounces);
            const UInt exit_vis = exit_hist.traversal_visibility();
            const UInt exit_obj = bidir_instance_source_object(scene, exit.inst);

            if (light_meta.light_dist_count > 0u) {
              $if(exit_can_adv & !is_zero_radiance(exit_beta, allow_signed)) {
                const auto rcvr = make_shading_receiver_context(
                    exit.p, exit.normal, Bool{false}, exit_obj,
                    exit_vis, Bool{true}, Bool{false}, exit_hist.bounce())
                    .with_history(exit_hist);
                const auto li = bidir_light_sample_li(
                    scene, light_meta, params, exit.p,
                    restir_rand_sss_nee_light(sss_seed),
                    restir_rand_sss_nee_2d(sss_seed), nullptr, &rcvr);
                $if(li.valid & (li.pdf_solid > 0.0f) & (dot(exit.ng, li.wi) > 0.0f)) {
                  const auto ev = bidir_eval_subsurface_exit(
                      surf_ctx, exit.p, exit.ng, exit.ns, exit.normal,
                      exit.bump_map_correction, exit.diffusion_table, exit.walk_dir,
                      li.wi, physical_radiance, li.shader_flags, li.light_obj);
                  $if(!is_black(ev.f_cos) & (ev.pdf_w > 0.0f)) {
                    const Float mis_w = select(
                        li.pdf_solid / max(li.pdf_solid + ev.pdf_w, 1.0e-20f),
                        1.0f, li.is_delta | !li.use_mis);
                    const Float3 unit_L = sanitize_radiance(
                        ev.f_cos * (li.Le / max(li.pdf_solid, 1.0e-20f)) * mis_w, allow_signed);
                    const Float3 F_sss = sanitize_radiance(exit_beta * unit_L, allow_signed);
                    $if(!is_zero_radiance(F_sss, allow_signed)) {
                      Float3 sr_ro = offset_ray_origin_dir(exit.p, exit.ng, li.wi);
                      Float3 sr_rd = li.wi;
                      Float sr_tmax = kInfDist;
                      $if(!li.is_infinite) {
                        const auto seg = shift::offset_segment(
                            exit.p, exit.ng, li.light_p, li.light_ng, !li.is_delta);
                        sr_ro = seg.origin;
                        sr_rd = seg.direction;
                        sr_tmax = seg.maximum;
                      };
                      Var<RestirShadowRayGpu> sr{};
                      sr.origin_tmax = make_float4(sr_ro, sr_tmax);
                      sr.dir_pix = make_float4(sr_rd, as<float>(pix));
                      sr.skip = make_uint4(exit.inst, exit.prim, li.shadow_inst, li.shadow_prim);
                      sr.history_pad = make_uint4(exit_hist.bits.x, exit_hist.bits.y, 0u, 0u);
                      Var<RestirDeepNeePayloadGpu> pl{};
                      $if(rc_bounce > 0u) {
                        const Float3 lt = sanitize_radiance(
                            ws.beta_after_rc_seed.xyz() * walk_w * unit_L /
                            max(ws.rc_p_q0.w, 1.0e-20f), allow_signed);
                        pl.F0_pdf = make_float4(F_sss, 0.0f);
                        pl.L_tail_mode = make_float4(lt, as<float>(kInitNeeToGiSum));
                        pl.wo_seed = make_float4(0.0f);
                      }
                      $else {
                        pl.F0_pdf = make_float4(F_sss, 0.0f);
                        pl.L_tail_mode = make_float4(make_float3(0.0f), as<float>(kInitNeeToDirectEmit));
                        pl.wo_seed = make_float4(0.0f);
                      };
                      const UInt nslot = counters.atomic(3u).fetch_add(1u);
                      $if(nslot < deep_cap) {
                        deep_nee_rays.write(nslot, sr);
                        deep_nee_payloads.write(nslot, pl);
                      };
                    };
                  };
                };
              };
            }

            $if(exit_can_adv) {
            const auto bs_exit = bidir_sample_subsurface_exit(
                surf_ctx, exit, restir_rand_sss_exit_bsdf(sss_seed), physical_radiance);
            Float3 nb = sanitize_radiance(exit_beta * bs_exit.weight, allow_signed);
            Float3 nb_after = select(
                ws.beta_after_rc_seed.xyz(),
                sanitize_radiance(ws.beta_after_rc_seed.xyz() * walk_w * bs_exit.weight, allow_signed),
                rc_bounce > 0u);
            $if(bs_exit.valid & (bs_exit.pdf_w > 0.0f) & !is_zero_radiance(nb, allow_signed)) {
              Bool alive = true;
              $if((depth >= 3u) & (cur_prim_bounce > 0u)) {
                const Float q_rr = clamp(
                    max(abs(nb.x), max(abs(nb.y), abs(nb.z))), 0.1f, 0.95f);
                $if(restir_rand_rr(path_seed, cur_rng_depth) < q_rr) {
                  nb = nb / q_rr;
                  $if(rc_bounce > 0u) {
                    nb_after = nb_after / q_rr;
                  };
                }
                $else {
                  alive = false;
                };
              };
              $if(alive) {
                const Float3 no = offset_ray_origin_dir(exit.p, exit.ng, bs_exit.wo);
                ws.ray_o_pdf = make_float4(no, bs_exit.pdf_w);
                ws.ray_d_skip_inst = make_float4(bs_exit.wo, as<float>(exit.inst));
                ws.beta_skip_prim = make_float4(nb, as<float>(exit.prim));
                ws.beta_after_rc_seed = make_float4(nb_after, ws.beta_after_rc_seed.w);
                const auto next_hist = exit_hist.scatter(bs_exit.label, UInt{0u}, limits);
                Float next_dP = cur_dP;
                Float next_dD = cur_dD;
                advance_bidir_ray_cone(cur_dP, cur_dD, hit.t, 1.0f,
                                       Bool{false}, Bool{false}, next_dP, next_dD);
                ws.bary_flags_dist = make_float4(
                    ws.bary_flags_dist.xy(), next_dD, ws.bary_flags_dist.w + hit.t);
                ws.mis_origin_pad = make_float4(exit.p, next_dP);
                const UInt next_prev_flags =
                    kWalkPrevValidMis |
                    kWalkCrossedSubsurface |
                    select(0u, kWalkPrevTransBg, next_hist.transparent_background());
                const Float next_tmax =
                    surf_opts.ambient_occlusion_bounce_approximation
                        ? bidir_ao_ray_tmax(
                              scene, params, bidir_is_ao_bounce(next_hist, params), exit_obj)
                        : Float{kInfDist};
                ws.bounce_flags_pad = make_uint4(
                    restir_walk_pack_state(
                        rc_bounce, cur_prim_bounce, next_prev_flags, init_rc_flags),
                    bidir_pack_octahedral_normal(exit.normal),
                    exit_obj,
                    next_hist.bits.x);
                const Float next_min_pdf = select(
                    cur_min_bsdf_pdf, min(cur_min_bsdf_pdf, bs_exit.pdf_w), bs_exit.pdf_w > 0.0f);
                ws.hist_min_pdf_pad = make_uint4(
                    next_hist.bits.y, as<luisa::uint>(next_min_pdf),
                    as<luisa::uint>(next_tmax), 0u);
                resume(ws);
              };
            };
            };
          };
        };
      }
      }; // $if(!ao_term_imm)
    };
    }; // $if(!terminated_primary)
  }
};

} // namespace psycles::render::detail::restir_pt::recording
