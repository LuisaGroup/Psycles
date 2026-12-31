#pragma once

#include "../transport/shift/measure.h"

#include "../../samplers/pcg.h"
#include "../transport/bidir/traversal.h"
#include "../transport/bidir/walk.h"
#include "path.h"
#include "../../schedule/coro/residency.h"
#include "../../schedule/coro/subpath_walk.h"

namespace psycles::render::detail::bidir {

// ---------- Full-Path Bidirectional Mutation (uniform new_len in [2, max_len]) ----------

[[nodiscard]] inline Bool veach_bidir_split_allowed_full(UInt len, UInt s_add) noexcept {
  return (s_add < len) & !((len == 2u) & (s_add == 1u));
}

[[nodiscard]] inline Var<BidirVertexGpu> veach_to_bidir_light(
    const Var<VeachVertexGpu> &v) noexcept {
  Var<BidirVertexGpu> b{};
  b.p = v.p;
  b.ng = v.ng;
  b.ns = v.ns;
  b.inst_id = v.inst_id;
  b.prim_id = v.prim_id;
  b.light_dist_idx = v.light_dist_idx;
  b.packed_type_flags = v.packed_type_flags;
  return b;
}

// Per-vertex factors cached once per R_gen evaluation so that all splits sp share
// the same O(L) SVM evaluations instead of re-running SVM O(L^2) times per mutation.
struct VeachFullSplitCache {
  ArrayVar<float3, kVeachMaxVerts> step_C_w;
  ArrayVar<luisa::uint, kVeachMaxVerts> step_C_ok;
  ArrayVar<float3, kVeachMaxVerts> f_cam_cos;
  ArrayVar<float3, kVeachMaxVerts> step_L_w;
  ArrayVar<luisa::uint, kVeachMaxVerts> step_L_ok;
  ArrayVar<float3, kVeachMaxVerts> f_light_cos;
  Bool v0_emissive{};
  Bool cam_ok{};
  Float3 Le_s0{};
  Bool ok_l_base{};
  Float3 beta_L_base{};
  Bool t1_cw_ok{};
  Float3 f_y_cos_t1{};
  Float t1_scale{};
  Float3 total_seg_beta{};
  UInt max_s_add{};
  UInt2 v1_incident_history_bits{};
};

// Exact full-path strategy evaluation C_full(s_add) using precomputed per-vertex tables (no SVM here).
[[nodiscard]] inline Float3 veach_eval_full_C_from_cache(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    UInt len,
    UInt s_add,
    const VeachFullSplitCache &cache,
    Bool &out_pdf_pos,
    bool ao_approx = false) noexcept {
  out_pdf_pos = false;
  Float3 result = make_float3(0.0f);
  const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
  const Int ilen = cast<int>(len);
  $if((len >= 2u) & ((len - 2u) <= params.max_bounces) &
      (!Bool{ao_approx} | ((len - 2u) <= params.ambient_occlusion_bounces)) &
      veach_bidir_split_allowed_full(len, s_add) & (s_add <= cache.max_s_add)) {
    const UInt t_add = len - s_add;
    const auto v0 = verts.read(base + 0u);
    const auto v0_meta = bidir_light_vertex_meta(
        scene, v0.packed_type_flags, v0.inst_id, v0.prim_id, v0.light_dist_idx);

    // 1. Direct camera walk hit on v[0]: s_add == 0
    $if(s_add == 0u) {
      Bool ok = cache.v0_emissive & !veach_is_delta(v0) &
                ((len == 2u) | !veach_has_flag(v0, kFlagCameraOnlyEmission)) & cache.cam_ok;
      Float3 beta_C = make_float3(1.0f);
      Int i = ilen - 2;
      $while((i >= 1) & ok) {
        const UInt ui = cast<luisa::uint>(i);
        beta_C *= cache.step_C_w[ui];
        beta_C = sanitize_radiance(beta_C, allow_signed);
        $if((cache.step_C_ok[ui] == 0u) | is_zero_radiance(beta_C, allow_signed)) { ok = false; };
        i -= 1;
      };

      $if(ok) {
        result = sanitize_radiance(beta_C * cache.Le_s0 * cache.total_seg_beta, allow_signed);
        out_pdf_pos = !is_zero_radiance(result, allow_signed);
      };
    }
    // 2. General case with connection between i_L = s_add - 1 and i_C = s_add
    $else {
      const Int i_L = cast<int>(s_add) - 1;
      const Int i_C = cast<int>(s_add);

      Bool ok = cache.v0_emissive;
      $if(ok) {
        const auto v1_rcvr = verts.read(base + 1u);
        const UInt bounce_chk = select(UInt{0u}, len - 3u, len >= 3u);
        $if(lighting::select_reached_max_bounces(bounce_chk, v0_meta.max_bounces)) {
          ok = false;
        };
        if (scene->has_receiver_links) {
          $if(excludes_light_path(
                  *scene, v0_meta.light_obj,
                  bidir_instance_source_object(scene, v1_rcvr.inst_id), false)) {
            ok = false;
          };
        }
        if (scene->has_shadow_links) {
          $if((s_add >= 2u) & uses_linked_shadows(*scene, v0_meta.light_obj)) {
            ok = false;
          };
        }
        $if(ok) {
          $if(s_add == 1u) {
            ok = (unpack_type(v1_rcvr.packed_type_flags) == kVertSurface) & !veach_is_delta(v1_rcvr);
          }
          $elif(t_add == 1u) {
            const auto qs = verts.read(base + len - 2u);
            ok = (unpack_type(qs.packed_type_flags) == kVertSurface) & !veach_is_delta(qs);
          }
          $else {
            const auto qs = verts.read(base + cast<luisa::uint>(i_L));
            const auto pt = verts.read(base + cast<luisa::uint>(i_C));
            ok = (unpack_type(qs.packed_type_flags) == kVertSurface) & !veach_is_delta(qs) &
                 (unpack_type(pt.packed_type_flags) == kVertSurface) & !veach_is_delta(pt);
          };
        };
      };

      // Light-side walk beta_L up to i_L (s_add >= 2)
      Float3 beta_L = make_float3(1.0f);
      $if(ok & (s_add >= 2u)) {
        $if(!cache.ok_l_base) {
          ok = false;
        }
        $else {
          beta_L = cache.beta_L_base;
          Int i = 1;
          $while((i < i_L) & ok) {
            const UInt ui = cast<luisa::uint>(i);
            beta_L *= cache.step_L_w[ui];
            beta_L = sanitize_radiance(beta_L, allow_signed);
            $if((cache.step_L_ok[ui] == 0u) | is_zero_radiance(beta_L, allow_signed)) { ok = false; };
            i += 1;
          };
        };
      };

      // Camera-side walk beta_C down to i_C (t_add >= 2)
      Float3 beta_C = make_float3(1.0f);
      $if(ok & (t_add >= 2u)) {
        $if(!cache.cam_ok) {
          ok = false;
        }
        $else {
          Int i = ilen - 2;
          $while((i > i_C) & ok) {
            const UInt ui = cast<luisa::uint>(i);
            beta_C *= cache.step_C_w[ui];
            beta_C = sanitize_radiance(beta_C, allow_signed);
            $if((cache.step_C_ok[ui] == 0u) | is_zero_radiance(beta_C, allow_signed)) { ok = false; };
            i -= 1;
          };
        };
      };

      // Connection across (i_L, i_C)
      $if(ok) {
        $if(s_add == 1u) {
          const auto v1 = verts.read(base + 1u);
          const Float3 w_1_0 = veach_dir_between(v1, v0);
          const Float d2 = veach_dist2_between(v1, v0);
          const auto rcvr1 = make_shading_receiver_context(
              v1.p, v1.ns, veach_has_flag(v1, kFlagHasTransmission),
              bidir_instance_source_object(scene, v1.inst_id),
              UInt{0xffu}, Bool{true}, Bool{false},
              select(UInt{0u}, len - 3u, len >= 3u))
              .with_history(SurfaceHistory{cache.v1_incident_history_bits});
          const auto lp = bidir_light_pdf_le(
              scene, light_meta, params, veach_to_bidir_light(v0), -w_1_0, &v1.p, &rcvr1);
          Float3 Le_over_pdf = make_float3(0.0f);
          Bool l_ok = false;
          $if(veach_is_infinite(v0)) {
            $if(lp.pdf_dir > 1.0e-12f) {
              Le_over_pdf = cache.Le_s0 / lp.pdf_dir;
              l_ok = !is_zero_radiance(Le_over_pdf, allow_signed);
            };
          }
          $elif(veach_is_delta(v0)) {
            $if((lp.pdf_pos > 1.0e-12f) & (d2 > 1.0e-12f)) {
              Le_over_pdf = cache.Le_s0 / (d2 * lp.pdf_pos);
              l_ok = !is_zero_radiance(Le_over_pdf, allow_signed);
            };
          }
          $else {
            const Float cos0 = select(max(0.0f, dot(v0.ng, -w_1_0)), abs(dot(v0.ng, -w_1_0)),
                                      veach_has_flag(v0, kFlagTwoSidedLight));
            $if((cos0 > 1.0e-8f) & (d2 > 1.0e-12f) & (lp.pdf_pos > 1.0e-18f)) {
              const Float pdf_solid = shift::solid_angle_pdf(lp.pdf_pos, cos0, d2);
              $if(pdf_solid > 1.0e-12f) {
                Le_over_pdf = cache.Le_s0 / pdf_solid;
                l_ok = !is_zero_radiance(Le_over_pdf, allow_signed);
              };
            };
          };
          $if(l_ok) {
            result = sanitize_radiance(
                Le_over_pdf * cache.f_cam_cos[1u] * beta_C * cache.total_seg_beta, allow_signed);
            out_pdf_pos = !is_zero_radiance(result, allow_signed);
          };
        }
        $elif(t_add == 1u) {
          $if(cache.t1_cw_ok) {
            result = sanitize_radiance(
                beta_L * cache.f_y_cos_t1 * cache.t1_scale * cache.total_seg_beta, allow_signed);
            out_pdf_pos = !is_zero_radiance(result, allow_signed);
          };
        }
        $else {
          const UInt uL = cast<luisa::uint>(i_L);
          const UInt uC = cast<luisa::uint>(i_C);
          const auto qs = verts.read(base + uL);
          const auto pt = verts.read(base + uC);
          const Float d2 = veach_dist2_between(qs, pt);
          $if(d2 > 1.0e-12f) {
            result = sanitize_radiance(
                beta_L * cache.f_light_cos[uL] * cache.f_cam_cos[uC] * beta_C *
                    cache.total_seg_beta / d2,
                allow_signed);
            out_pdf_pos = !is_zero_radiance(result, allow_signed);
          };
        };
      };
    };
  };
  return result;
}

// Compute exact I(path) / T_gen(path) over all allowed full-path splits s' in [0, len - 1].
[[nodiscard]] inline Float veach_eval_full_R_gen(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    UInt len,
    UInt target_s,
    Float3 &out_color_for_target,
    PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none) noexcept {
  out_color_for_target = make_float3(0.0f);
  Float R = 0.0f;
  const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
  const auto limits = bidir_state_limits(params, surf_ctx.options.surface_reflection_limit);
  $if((len >= 2u) & ((len - 2u) <= params.max_bounces) &
      (!Bool{surf_ctx.options.ambient_occlusion_bounce_approximation} |
       ((len - 2u) <= params.ambient_occlusion_bounces))) {
    const UInt num_splits = select(len, UInt{1u}, len == 2u);
    const Float p_split = 1.0f / cast<float>(num_splits);

    // Precompute split-independent endpoint terms and per-vertex BSDF factors once.
    VeachFullSplitCache cache{};
    cache.max_s_add = len - 1u;
    cache.total_seg_beta = make_float3(1.0f);
    {
      UInt se = 0u;
      $while(se + 1u < len) {
        cache.total_seg_beta *= verts.read(base + se).portal_seg_beta;
        se += 1u;
      };
      cache.total_seg_beta = sanitize_radiance(cache.total_seg_beta, allow_signed);
    }
    cache.v0_emissive = veach_has_flag(verts.read(base + 0u), kFlagEmissive);
    $if(veach_has_flag(verts.read(base + 0u), kFlagPortalExit)) {
      cache.max_s_add = 0u;
    };
    const auto vcam = verts.read(base + len - 1u);
    const auto vcam_prev = verts.read(base + len - 2u);
    cache.cam_ok = veach_has_flag(vcam_prev, kFlagSubsurfaceExit | kFlagPortalExit) |
                   veach_camera_edge_valid(cam, vcam, vcam_prev);

    const auto v0_meta = [&] {
      const auto v0 = verts.read(base + 0u);
      return bidir_light_vertex_meta(
          scene, v0.packed_type_flags, v0.inst_id, v0.prim_id, v0.light_dist_idx);
    }();

    // Camera-splat (t_add == 1) vertex BSDF factor: independent of the split index.
    cache.t1_cw_ok = false;
    cache.f_y_cos_t1 = make_float3(0.0f);
    cache.t1_scale = 0.0f;
    $if(len >= 3u) {
      const auto qs = verts.read(base + len - 2u);
      const auto cw = bidir_camera_eval_wi_at_pupil(cam, qs.p, vcam.p);
      $if(!veach_has_flag(qs, kFlagSubsurfaceExit) &
          !veach_has_flag(qs, kFlagPortalExit) &
          cw.valid & (cw.dist > 1.0e-5f) & bidir_instance_camera_visible(scene, qs.inst_id)) {
        $if(!bidir_analytic_light_occludes_camera(
                scene, light_meta, cw.cam_pos, cw.wi_from_cam,
                max(cw.dist - kRayEps, 0.0f))) {
          const Float3 w_light_q = veach_dir_between(qs, verts.read(base + len - 3u));
          const Float3 wi_to_cam = -cw.wi_from_cam;
          const auto cam_hist = SurfaceHistory::camera(params.max_bounces);
          Bool t1_holdout = false;
          if (scene && bidir_scene_may_have_holdout(*scene)) {
            maybe_suspend(cuts, "veach_full_rgen_t1_holdout");
            t1_holdout = bidir_vertex_is_camera_holdout(
                scene, surf_ctx, params, cw.cam_pos, cw.wi_from_cam, cw.dist,
                qs.inst_id, qs.prim_id, qs.bary, cam_hist);
          }
          $if(!t1_holdout) {
            maybe_suspend(cuts, "veach_full_rgen_t1_eval");
            BidirCausticsScope t1_caustics{surf_ctx.kg, Bool{true}, Bool{true}};
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, qs.p, qs.inst_id, qs.prim_id, qs.bary, w_light_q,
                [&](shaders::ShaderData &sd,
                    const shaders::ClosurePool &pool,
                    const shaders::TransformState &,
                    const shaders::TriangleVertices &,
                    const shaders::TriangleNormals &,
                    Bool) noexcept {
                  const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, len == 3u);
                  const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, len == 3u);
                  const auto ev = bidir_bsdf_eval(
                      surf_ctx, sd, pool, wi_to_cam, adjoint_importance, l_flags, l_obj);
                  const Float3 d_c = ev.diffuse_f_cos;
                  const Float3 g_c = ev.glossy_f_cos;
                  const Float3 t_c = max(ev.f_cos - d_c - g_c, make_float3(0.0f));
                  Float3 eff = ev.f_cos;
                  $if(len >= 4u) {
                    const Bool refl_1_ok =
                        (limits.surface_reflection_limit == 0u)
                            ? Bool{true}
                            : Bool{1u < limits.surface_reflection_limit};
                    eff -= select(make_float3(0.0f), d_c,
                                  !((1u < limits.maximum_diffuse) & refl_1_ok));
                    eff -= select(make_float3(0.0f), g_c,
                                  !((1u < limits.maximum_glossy) & refl_1_ok));
                    eff -= select(make_float3(0.0f), t_c,
                                  !(1u < limits.maximum_transmission));
                  };
                  cache.f_y_cos_t1 = eff;
                });
            const Float d2 = cw.dist * cw.dist;
            cache.t1_scale = cw.we_splat / d2;
            cache.t1_cw_ok = !is_zero_radiance(cache.f_y_cos_t1, allow_signed);
          };
        };
      };
    };

    // Walk interior vertices camera-to-light (iu = len - 2 .. 1) to track exact
    // camera SurfaceHistory, minimum_bsdf_pdf, reflection/lobe limits, and kFlagPortalExit.
    SurfaceHistory cam_hist = SurfaceHistory::camera(params.max_bounces);
    cache.v1_incident_history_bits = cam_hist.bits;
    Float cam_min_pdf = std::numeric_limits<float>::max();
    Int iu = min(cast<int>(len) - 2, static_cast<int>(kVeachMaxVerts) - 1);
    $while(iu >= 1) {
      maybe_suspend(cuts, "veach_full_rgen_vertex");
      const UInt u = cast<luisa::uint>(iu);
      const auto vi = verts.read(base + u);
      const auto vp = verts.read(base + u + 1u);
      const auto vn = verts.read(base + u - 1u);
      $if(veach_has_flag(vi, kVeachFlagFromCamera)) {
        cam_hist.bits = vi.incident_history;
      };
      $if(u == 1u) {
        cache.v1_incident_history_bits = cam_hist.bits;
      };
      const Float3 w_cam = select(
          veach_dir_between(vi, vp), safe_normalize(vi.sss_walk_dir),
          veach_has_flag(vi, kFlagPortalExit));
      const Float3 w_light = select(
          veach_dir_between(vi, vn), safe_normalize(vn.pre_portal_dir),
          veach_has_flag(vn, kFlagPortalExit));

      cache.step_C_w[u] = make_float3(1.0f);
      cache.step_C_ok[u] = 1u;
      cache.f_cam_cos[u] = make_float3(0.0f);
      cache.step_L_w[u] = make_float3(1.0f);
      cache.step_L_ok[u] = 1u;
      cache.f_light_cos[u] = make_float3(0.0f);

      $if(veach_has_flag(vi, kFlagPortalExit)) {
        cache.max_s_add = min(cache.max_s_add, u);
      };

      Bool is_sss_exit_u = false;
      if (bidir_scene_has_subsurface(*scene)) {
        is_sss_exit_u = veach_has_flag(vi, kFlagSubsurfaceExit);
      }
      $if(is_sss_exit_u) {
        cache.max_s_add = min(cache.max_s_add, u);
        cache.step_L_ok[u] = 0u;
        Bool exit_ok = true;
        if (scene->has_receiver_links) {
          $if((u == 1u) & excludes_light_path(
                             *scene, v0_meta.light_obj,
                             bidir_instance_source_object(scene, vi.inst_id), false)) {
            cache.step_C_ok[u] = 0u;
            exit_ok = false;
          };
        }
        $if(exit_ok) {
          const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, u == 1u);
          const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, u == 1u);
          const auto ev = bidir_eval_subsurface_exit(
              surf_ctx, vi.p, vi.ng, vi.sss_exit_ns, vi.ns,
              veach_has_flag(vi, kFlagBumpMapCorrection), vi.diffusion_table,
              vi.sss_walk_dir, w_light, physical_radiance, l_flags, l_obj);
          cache.f_cam_cos[u] = sanitize_radiance(vi.sss_weight * ev.f_cos, allow_signed);
          $if((ev.pdf_w <= 1.0e-12f) | is_zero_radiance(cache.f_cam_cos[u], allow_signed)) {
            cache.step_C_ok[u] = 0u;
          }
          $else {
            cache.step_C_w[u] = cache.f_cam_cos[u] / ev.pdf_w;
          };
        };
        cam_hist = cam_hist.subsurface_exit().scatter(
            UInt{shaders::closure::label_diffuse | shaders::closure::label_reflect}, UInt{0u}, limits);
        cam_min_pdf = std::numeric_limits<float>::max();
      }
      $else {
      const Bool is_cam_vertex = (u == len - 2u);
      const Bool cam_vis_ok = !is_cam_vertex | bidir_instance_camera_visible(scene, vi.inst_id);
      const Bool term_u =
          cam_hist.terminate_on_next_surface() | cam_hist.terminate_after_transparent();
      UInt step_label = UInt{shaders::closure::label_diffuse | shaders::closure::label_reflect};
      UInt step_sd_flag = 0u;
      Float step_pdf = 0.0f;
      const Bool is_interior_u = (u > 1u);
      const Bool prev_cam_diff = cam_hist.diffuse_bounce() > 0u;
      const auto mask = veach_cam_lobe_mask(surf_ctx, cam_hist, limits, is_interior_u);
      const Bool d_ok = mask.diffuse_ok;
      const Bool g_ok = mask.glossy_ok;
      const Bool t_ok = mask.transmit_ok;
      const auto filter_lobe = [&](const Var<BidirBsdfEval> &ev, Float3 &out_f, UInt &out_lbl) noexcept {
        veach_filter_bsdf_lobes(ev, mask, out_f, out_lbl);
      };

      BidirSurfaceEvalInput cam_eval_u{};
      cam_eval_u.minimum_bsdf_pdf = cam_min_pdf;
      $if(!cam_vis_ok | term_u) {
        cache.step_C_ok[u] = 0u;
        cache.step_L_ok[u] = 0u;
      }
      $else {
        const Float3 wc = safe_normalize(w_cam);
        const Float c_dist = max(length(verts.read(base + u + 1u).p - vi.p), 1.0f);
        const auto c_ray = make_ray(vi.p + wc * c_dist, -wc, 0.0f, kInfDist);
        visit_surface_hit(
            scene, surf_ctx, params, c_ray, vi.inst_id, vi.prim_id, vi.bary, c_dist, cam_hist,
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &,
                const shaders::TriangleVertices &,
                const shaders::TriangleNormals &,
                Bool) noexcept {
              step_sd_flag = sd.flag;
              Bool held_out = false;
              if (bidir_scene_may_have_holdout(*scene)) {
                $if(is_cam_vertex) {
                  const auto h = bidir_apply_surface_holdout(
                      *scene, sd, cam_hist, make_float3(1.0f));
                  held_out = h.terminated |
                             (((sd.object_flag &
                                unsigned(compiler::svm::SD_OBJECT_HOLDOUT_MASK)) != 0u) &
                              cam_hist.transparent_background());
                };
              }
              if (surf_ctx.options.has_filter_glossy) {
                const Float blur_pdf = params.filter_glossy * cam_min_pdf;
                $if((params.filter_glossy < std::numeric_limits<float>::max()) &
                    (cam_min_pdf < 1.0e30f) & (blur_pdf < 1.0f) &
                    bidir_pool_has_glossy_or_transmission(pool)) {
                  cache.max_s_add = min(cache.max_s_add, u);
                };
              }
              $if(held_out) {
                cache.step_C_ok[u] = 0u;
              }
              $elif(veach_is_delta(vi)) {
                const auto sp = bidir_bsdf_eval_specular_existing(
                    surf_ctx, sd, pool, w_light, physical_radiance);
                step_label = sp.label;
                step_pdf = sp.pdf_w;
                const Bool delta_diff = (sp.label & shaders::closure::label_diffuse) != 0u;
                const Bool delta_glos = (sp.label & shaders::closure::label_glossy) != 0u;
                const Bool delta_tran = (sp.label & shaders::closure::label_transmit) != 0u;
                const Bool lobe_ok =
                    (!delta_diff | d_ok) & (!delta_glos | g_ok) & (!delta_tran | t_ok);
                $if(!sp.valid | (sp.pdf_w <= 1.0e-12f) | !lobe_ok) { cache.step_C_ok[u] = 0u; }
                $else {
                  Float lc = 1.0f;
                  $if(u == 1u) {
                    const auto sh = cam_hist.scatter(sp.label, sd.flag, limits).shader_state();
                    $if(!light_shader_visible(v0_meta.shader_flags, sh.visibility, sh.flag)) {
                      cache.step_C_ok[u] = 0u;
                    };
                    lc = bidir_apply_forward_light_contribution(
                        *scene, v0_meta.light_obj, sh.visibility, sh.flag);
                  };
                  cache.step_C_w[u] = sp.weight * lc;
                };
              }
              $else {
                const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, u == 1u);
                const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, u == 1u);
                const auto ev = bidir_bsdf_eval(
                    surf_ctx, sd, pool, w_light, physical_radiance, l_flags, l_obj);
                Float3 eff_f = make_float3(0.0f);
                filter_lobe(ev, eff_f, step_label);
                step_pdf = ev.pdf_w;
                if (bidir_scene_has_subsurface(*scene)) {
                  const Float p_B = bidir_pool_bsdf_selection_prob(*scene, sd, pool);
                  cache.f_cam_cos[u] = select(
                      make_float3(0.0f), eff_f / max(p_B, 1.0e-6f), p_B > 1.0e-6f);
                } else {
                  cache.f_cam_cos[u] = eff_f;
                }
                $if((ev.pdf_w <= 1.0e-12f) | is_zero_radiance(eff_f, allow_signed)) {
                  cache.step_C_ok[u] = 0u;
                }
                $else { cache.step_C_w[u] = eff_f / ev.pdf_w; };
              };
            },
            cam_eval_u);
      };

      if (scene->has_receiver_links) {
        $if((u == 1u) & excludes_light_path(
                           *scene, v0_meta.light_obj,
                           bidir_instance_source_object(scene, vi.inst_id), false)) {
          cache.step_C_ok[u] = 0u;
          cache.step_L_ok[u] = 0u;
        };
      }
      $if(!term_u) {
        maybe_suspend(cuts, "veach_full_rgen_vertex_light");
        BidirCausticsScope light_side_caustics{
            surf_ctx.kg,
            Bool{surf_ctx.options.reflective_caustics} | !prev_cam_diff,
            Bool{surf_ctx.options.refractive_caustics} | !prev_cam_diff};
        bidir_with_surface_svm_at(
            scene, surf_ctx, params, vi.p, vi.inst_id, vi.prim_id, vi.bary, w_light,
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &,
                const shaders::TriangleVertices &,
                const shaders::TriangleNormals &,
                Bool) noexcept {
              $if(veach_is_delta(vi)) {
                const auto sp = bidir_bsdf_eval_specular_existing(
                    surf_ctx, sd, pool, w_cam, adjoint_importance);
                const Bool delta_diff = (sp.label & shaders::closure::label_diffuse) != 0u;
                const Bool delta_glos = (sp.label & shaders::closure::label_glossy) != 0u;
                const Bool delta_tran = (sp.label & shaders::closure::label_transmit) != 0u;
                const Bool lobe_ok =
                    (!delta_diff | d_ok) & (!delta_glos | g_ok) & (!delta_tran | t_ok);
                $if(!sp.valid | (sp.pdf_w <= 1.0e-12f) | !lobe_ok) { cache.step_L_ok[u] = 0u; }
                $else {
                  Float lc = 1.0f;
                  $if(u == 1u) {
                    const auto sh = cam_hist.scatter(sp.label, sd.flag, limits).shader_state();
                    $if(!light_shader_visible(v0_meta.shader_flags, sh.visibility, sh.flag)) {
                      cache.step_L_ok[u] = 0u;
                    };
                    lc = bidir_apply_forward_light_contribution(
                        *scene, v0_meta.light_obj, sh.visibility, sh.flag);
                  };
                  cache.step_L_w[u] = sp.weight * lc;
                };
              }
              $else {
                const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, u == 1u);
                const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, u == 1u);
                const auto ev = bidir_bsdf_eval(
                    surf_ctx, sd, pool, w_cam, adjoint_importance, l_flags, l_obj);
                Float3 eff_f = make_float3(0.0f);
                UInt unused_lbl = 0u;
                filter_lobe(ev, eff_f, unused_lbl);
                cache.f_light_cos[u] = eff_f;
                $if((ev.pdf_w <= 1.0e-12f) | is_zero_radiance(eff_f, allow_signed)) {
                  cache.step_L_ok[u] = 0u;
                }
                $else { cache.step_L_w[u] = eff_f / ev.pdf_w; };
              };
            },
            cam_eval_u);
      };
      cam_hist = cam_hist.scatter(step_label, step_sd_flag, limits);
      cam_min_pdf = select(
          cam_min_pdf, min(cam_min_pdf, step_pdf),
          !veach_is_delta(vi) & (step_pdf > 0.0f));
      };
      iu -= 1;
    };

    maybe_suspend(cuts, "veach_full_rgen_v0");
    {
      const auto v0 = verts.read(base + 0u);
      const auto v1_0 = verts.read(base + 1u);
      const Float3 w0 = select(
          veach_dir_between(v0, v1_0), safe_normalize(v0.sss_walk_dir),
          veach_has_flag(v0, kFlagPortalExit));
      UInt2 v0_rcvr_bits = v0.incident_history;
      $if(len >= 3u) {
        v0_rcvr_bits = select(
            cache.v1_incident_history_bits,
            make_uint2((cache.v1_incident_history_bits.x & 0xffffu) |
                           (v0.incident_history.x & 0xffff0000u),
                       (cache.v1_incident_history_bits.y & 0x00ffffffu) |
                           (v0.incident_history.y & 0xff000000u)),
            veach_has_flag(v0, kFlagPortalExit));
      };
      const SurfaceHistory v0_rcvr_hist{v0_rcvr_bits};
      const auto rcvr_v0 = make_shading_receiver_context(
          v1_0.p, v1_0.ns, veach_has_flag(v1_0, kFlagHasTransmission),
          select(UInt{kInvalidId}, bidir_instance_source_object(scene, v1_0.inst_id), len >= 3u),
          UInt{0xffu}, len >= 3u, Bool{false}, v0_rcvr_hist.bounce())
          .with_history(v0_rcvr_hist);
      cache.Le_s0 = bidir_eval_vertex_emission(
          scene, light_meta, params, v0.prim_id, v0.light_dist_idx,
          v1_0.p, v0.ng, w0, veach_is_infinite(v0), veach_has_flag(v0, kFlagTwoSidedLight),
          &rcvr_v0, v0.inst_id);

      cache.beta_L_base = make_float3(1.0f);
      cache.ok_l_base = true;
      // s_add >= 2 starts from unpositioned walk.light (receiver = nullptr).
      const auto lp = bidir_light_pdf_le(
          scene, light_meta, params, veach_to_bidir_light(v0), w0, nullptr, nullptr);
      $if((lp.pdf_pos <= 1.0e-18f) | (lp.pdf_dir <= 1.0e-18f)) {
        cache.ok_l_base = false;
      }
      $else {
        $if(veach_is_infinite(v0)) {
          cache.beta_L_base = cache.Le_s0 / (lp.pdf_pos * lp.pdf_dir);
        }
        $elif(veach_is_delta(v0)) {
          cache.beta_L_base = cache.Le_s0 / (lp.pdf_pos * lp.pdf_dir);
        }
        $else {
          const Float cos0 = select(max(0.0f, dot(v0.ng, w0)), abs(dot(v0.ng, w0)),
                                    veach_has_flag(v0, kFlagTwoSidedLight));
          $if(cos0 <= 1.0e-8f) { cache.ok_l_base = false; }
          $else {
            cache.beta_L_base = cache.Le_s0 * (cos0 / (lp.pdf_pos * lp.pdf_dir));
          };
        };
        cache.beta_L_base = sanitize_radiance(cache.beta_L_base, allow_signed);
        $if(is_zero_radiance(cache.beta_L_base, allow_signed)) { cache.ok_l_base = false; };
      };
    }

    maybe_suspend(cuts, "veach_full_rgen_reduce");
    Float inv_R_sum = 0.0f;
    UInt pos_count = 0u;
    UInt sp = 0u;
    $while(sp < len) {
      $if(veach_bidir_split_allowed_full(len, sp)) {
        Bool pdf_pos = false;
        const Float3 C_s = veach_eval_full_C_from_cache(
            scene, light_meta, params, verts, base, len, sp, cache, pdf_pos,
            surf_ctx.options.ambient_occlusion_bounce_approximation);
        $if(pdf_pos) {
          const Float lum_s = luminance(allow_signed ? abs(C_s) : C_s);
          $if((lum_s > 1.0e-30f) & !isnan(lum_s) & !isinf(lum_s)) {
            pos_count += 1u;
            inv_R_sum += p_split / lum_s;
            $if(sp == target_s) {
              out_color_for_target = C_s;
            };
          };
        };
      };
      sp += 1u;
    };
    $if((pos_count > 0u) & (inv_R_sum > 0.0f) & !isinf(inv_R_sum) & !isnan(inv_R_sum)) {
      R = 1.0f / inv_R_sum;
    };
  };
  return R;
}

// Full-path bidirectional mutation (uniform new_len in [min_len, max_len], uniform allowed split s_add).
// Also outputs `out_norm_est = len_cnt * R_y` (0 on invalid proposal), an exact unbiased estimator of the
// global normalization factor b = integral_{len >= min_len} I(x) dmu(x) over the MLT path domain.
inline Float veach_mutate_bidir_full(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const scene::IntegratorConfig &cfg,
    UInt min_len,
    UInt max_verts,
    const BufferVar<BidirVertexGpu> &bidir_cam,
    const BufferVar<BidirVertexGpu> &bidir_light,
    UInt bidir_base,
    const BufferVar<VeachVertexGpu> &cur_verts,
    UInt cur_base,
    const Var<VeachPathHeaderGpu> &cur_hdr,
    const BufferVar<VeachVertexGpu> &prop_verts,
    UInt prop_base,
    Var<VeachPathHeaderGpu> &prop_hdr,
    Float &out_norm_est,
    samplers::pcg::Stream &rng, PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none) noexcept {
  Float acc = 0.0f;
  out_norm_est = 0.0f;
  prop_hdr.len = 0u;
  prop_hdr.lum = 0.0f;
  prop_hdr.radiance = make_float3(0.0f);

  const UInt max_len = min(max_verts, UInt{kVeachMaxVerts});
  const UInt eff_min_len = max(min_len, UInt{2u});
  const UInt cur_len = cur_hdr.len;
  $if((max_len >= eff_min_len) & (cur_len >= eff_min_len)) {
    const UInt len_cnt = max_len - eff_min_len + 1u;
    const UInt new_len = eff_min_len + min(cast<luisa::uint>(rng.next_float() * cast<float>(len_cnt)), len_cnt - 1u);
    const UInt s_add = select(
        min(cast<luisa::uint>(rng.next_float() * cast<float>(new_len)), new_len - 1u),
        UInt{0u}, new_len == 2u);
    const UInt t_add = new_len - s_add;
    Bool ok = true;

    const UInt prop_hash = rng.state;
    const SubpathRecorder walk{
        scene, surf_ctx, light_meta, params, cam, cuts, false,
        path_transition::intersect_proposal_camera, path_transition::intersect_proposal_light};
    // A mutation samples the light prefix first. A failed proposal must
    // leave the camera draws untouched.
    $if(s_add >= 2u) {
      BufferedVertices vertices{bidir_light, bidir_base};
      const UInt nl = walk.light(vertices, s_add, rng, prop_hash ^ 0x85ebca6bu, UInt{0u}, true);
      maybe_suspend(cuts, "veach_proposal_after_light");
      $if(nl < s_add) { ok = false; }
      $else {
        UInt k = 0u;
        $while(k < s_add) {
          auto v = veach_from_bidir(vertices[k]);
          v.portal_seg_beta = select(
              make_float3(1.0f),
              vertices[min(k + 1u, s_add - 1u)].portal_seg_beta,
              k + 1u < s_add);
          prop_verts.write(prop_base + k, v);
          k += 1u;
        };
      };
    };

    // 2. Generate camera subpath (t_add >= 1).
    Float2 cam_pixel = cur_hdr.pixel;
    $if(ok & (t_add >= 2u)) {
      const Float fx = rng.next_float() * cast<float>(cam.window_w);
      const Float fy = rng.next_float() * cast<float>(cam.window_h);
      const UInt cam_px = min(cast<luisa::uint>(fx), cam.window_w - 1u);
      const UInt cam_py = min(cast<luisa::uint>(fy), cam.window_h - 1u);
      const Float2 sub_u = make_float2(
          clamp(fx - cast<float>(cam_px), 0.0f, 0.99999994f),
          clamp(fy - cast<float>(cam_py), 0.0f, 0.99999994f));
      cam_pixel = make_float2(fx, fy);
      Float2 u_lens = make_float2(0.0f);
      $if(cam.has_dof != 0u) {
        u_lens = rng.next_float2();
      };
      const auto ray = bidir_camera_generate_ray(cam, cam_px, cam_py, sub_u, u_lens);
      BufferedVertices vertices{bidir_cam, bidir_base};
      const UInt nc = walk.camera(
          vertices, ray, t_add, rng, nullptr, nullptr,
          prop_hash ^ 0x9e3779b9u, UInt{0u}, UInt{0u}, false, true);
      maybe_suspend(cuts, "veach_proposal_after_camera");
      $if(nc < t_add) { ok = false; }
      $else {
        UInt k = 0u;
        $while(k < t_add) {
          prop_verts.write(prop_base + new_len - 1u - k,
                           veach_from_bidir_camera(vertices[k]));
          k += 1u;
        };
      };
    };

    // 3. Special endpoints (s_add==0, NEE s_add==1, camera splat t_add==1) & connection visibility.
    Bool need_conn_vis = false;
    Bool conn_is_cam_seg = false;
    Float3 conn_p0 = make_float3(0.0f);
    Float3 conn_ng0 = make_float3(0.0f);
    Float3 conn_p1 = make_float3(0.0f);
    Float3 conn_ng1 = make_float3(0.0f);
    UInt conn_i0 = kInvalidId;
    UInt conn_pr0 = kInvalidId;
    UInt conn_i1 = kInvalidId;
    UInt conn_pr1 = kInvalidId;
    Bool conn_inf = false;
    UInt2 conn_hist_bits{};
    Float3 t1_cam_pos = make_float3(0.0f);
    Float3 t1_wi_from_cam = make_float3(0.0f);
    Float t1_dist = 0.0f;
    $if(ok) {
      maybe_suspend(cuts, path_transition::veach_proposal_connect);
      $if(s_add == 0u) {
        const auto v0_p = prop_verts.read(prop_base + 0u);
        $if(!veach_has_flag(v0_p, kFlagEmissive) | veach_is_delta(v0_p) |
            ((new_len > 2u) & veach_has_flag(v0_p, kFlagCameraOnlyEmission))) {
          ok = false;
        }
        $else {
          prop_hdr.pixel = cam_pixel;
        };
      }
      $elif(s_add == 1u) {
        const auto v1_p = prop_verts.read(prop_base + 1u);
        $if((unpack_type(v1_p.packed_type_flags) != kVertSurface) | veach_is_delta(v1_p) |
            veach_has_flag(v1_p, kFlagTerminal)) {
          ok = false;
        }
        $else {
          const UInt2 v1_hist_bits = v1_p.incident_history;
          const auto rcvr1 = make_shading_receiver_context(
              v1_p.p, v1_p.ns, veach_has_flag(v1_p, kFlagHasTransmission),
              bidir_instance_source_object(scene, v1_p.inst_id),
              UInt{0xffu}, Bool{true}, Bool{false},
              select(UInt{0u}, new_len - 3u, new_len >= 3u))
              .with_history(SurfaceHistory{v1_hist_bits});
          const auto li = bidir_light_sample_li(
              scene, light_meta, params, v1_p.p, rng.next_float(), rng.next_float2(),
              nullptr, &rcvr1);
          $if(!li.valid | (li.pdf_solid <= 0.0f) | is_black(li.Le)) {
            ok = false;
          }
          $else {
            UInt lflags = kFlagEmissive;
            $if(li.is_delta) { lflags |= kFlagDelta; };
            $if(li.is_infinite) { lflags |= kFlagInfiniteLight; };
            $if(li.two_sided) { lflags |= kFlagTwoSidedLight; };
            $if(!li.use_mis) { lflags |= kFlagCameraOnlyEmission; };
            Var<VeachVertexGpu> v0{};
            v0.p = li.light_p;
            v0.ng = li.light_ng;
            v0.ns = li.light_ng;
            v0.inst_id = li.shadow_inst;
            v0.prim_id = select(li.light_prim, li.shadow_prim, li.shadow_inst != kInvalidId);
            v0.light_dist_idx = select(
                li.shader_flags,
                (li.shader_id & UInt{shaders::shader_mask}) |
                    (li.shader_flags & UInt{~shaders::shader_mask}),
                li.shader_id != kInvalidId);
            v0.spec_eta = 1.0f;
            v0.incident_history = v1_hist_bits;
            v0.portal_seg_beta = make_float3(1.0f);
            v0.packed_type_flags = pack_type_flags(kVertLight, lflags);
            veach_set_flag(v0, kVeachFlagFromCamera, true);
            prop_verts.write(prop_base + 0u, v0);
            prop_hdr.pixel = cam_pixel;
            need_conn_vis = true;
            conn_p0 = v1_p.p;
            conn_ng0 = v1_p.ng;
            conn_i0 = v1_p.inst_id;
            conn_pr0 = v1_p.prim_id;
            conn_p1 = li.light_p;
            conn_ng1 = li.light_ng;
            conn_i1 = li.shadow_inst;
            conn_pr1 = li.shadow_prim;
            conn_inf = li.is_infinite;
            conn_hist_bits = v1_hist_bits;
          };
        };
      }
      $elif(t_add == 1u) {
        const auto qs = prop_verts.read(prop_base + new_len - 2u);
        $if((unpack_type(qs.packed_type_flags) != kVertSurface) | veach_is_delta(qs) |
            !bidir_instance_camera_visible(scene, qs.inst_id)) {
          ok = false;
        }
        $else {
          Float2 u_lens = make_float2(0.0f);
          $if(cam.has_dof != 0u) {
            u_lens = rng.next_float2();
          };
          const auto cw = bidir_camera_sample_wi(cam, qs.p, u_lens);
          $if(!cw.valid | (cw.dist <= 1.0e-5f)) { ok = false; }
          $else {
            const auto al_hit = bidir_intersect_analytic_area_light(
                scene, light_meta, params, cw.cam_pos, cw.wi_from_cam,
                max(cw.dist - kRayEps, 0.0f));
            $if(al_hit.valid) { ok = false; }
            $else {
              Var<VeachVertexGpu> vc{};
              vc.p = cw.cam_pos;
              vc.ng = cam.cam_forward;
              vc.ns = cam.cam_forward;
              vc.inst_id = kInvalidId;
              vc.prim_id = kInvalidId;
              vc.light_dist_idx = kInvalidId;
              vc.spec_eta = 1.0f;
              vc.portal_seg_beta = make_float3(1.0f);
              vc.packed_type_flags = pack_type_flags(kVertCamera, 0u);
              prop_verts.write(prop_base + new_len - 1u, vc);
              prop_hdr.pixel = cw.pixel;
              need_conn_vis = true;
              conn_is_cam_seg = true;
              t1_cam_pos = cw.cam_pos;
              t1_wi_from_cam = cw.wi_from_cam;
              t1_dist = cw.dist;
              if (scene && scene->may_have_transparent_surfaces()) {
                conn_p0 = cw.cam_pos;
                conn_ng0 = cam.cam_forward;
                conn_i0 = kInvalidId;
                conn_pr0 = kInvalidId;
                conn_p1 = qs.p;
                conn_ng1 = qs.ng;
                conn_i1 = qs.inst_id;
                conn_pr1 = qs.prim_id;
                conn_inf = false;
                conn_hist_bits = SurfaceHistory::camera(params.max_bounces).bits;
              } else {
                conn_p0 = qs.p;
                conn_ng0 = qs.ng;
                conn_i0 = qs.inst_id;
                conn_pr0 = qs.prim_id;
                conn_p1 = cw.cam_pos;
                conn_ng1 = cam.cam_forward;
                conn_i1 = kInvalidId;
                conn_pr1 = kInvalidId;
                conn_inf = false;
              }
            };
          };
        };
      }
      $else {
        const UInt uL = s_add - 1u;
        const UInt uC = s_add;
        const auto qs = prop_verts.read(prop_base + uL);
        const auto pt = prop_verts.read(prop_base + uC);
        $if((unpack_type(qs.packed_type_flags) != kVertSurface) | veach_is_delta(qs) |
            (unpack_type(pt.packed_type_flags) != kVertSurface) | veach_is_delta(pt) |
            veach_has_flag(pt, kFlagTerminal)) {
          ok = false;
        }
        $else {
          prop_hdr.pixel = cam_pixel;
          need_conn_vis = true;
          conn_p0 = pt.p;
          conn_ng0 = pt.ng;
          conn_i0 = pt.inst_id;
          conn_pr0 = pt.prim_id;
          conn_p1 = qs.p;
          conn_ng1 = qs.ng;
          conn_i1 = qs.inst_id;
          conn_pr1 = qs.prim_id;
          conn_inf = false;
          conn_hist_bits = pt.incident_history;
        };
      };
    };

    $if(ok & need_conn_vis) {
      maybe_suspend(cuts, "veach_proposal_shadow");
      Float3 conn_tr = make_float3(1.0f);
      Bool vis = true;
      if (scene && (scene->may_have_transparent_surfaces() || surf_ctx.options.media)) {
        conn_tr = connection_transmittance(
            scene, params, conn_p0, conn_ng0, conn_i0, conn_pr0,
            conn_p1, conn_i1, conn_pr1, conn_inf,
            SurfaceHistory{conn_hist_bits}, surf_ctx.options, {prop_hash, 0u});
        vis = !is_black(conn_tr);
      } else {
        const UInt vis_mask = select(
            UInt{0xffu},
            UInt{scene::visibility_bit(scene::RayVisibility::camera)},
            conn_is_cam_seg);
        vis = bidir_test_visibility(
            scene, conn_p0, conn_ng0, conn_i0, conn_pr0,
            conn_p1, conn_ng1, conn_i1, conn_pr1, conn_inf, vis_mask,
            surf_ctx.options.residency);
      }
      $if(!vis) {
        ok = false;
      }
      $else {
        const UInt store_idx = prop_base + (s_add - 1u);
        auto v_mod = prop_verts.read(store_idx);
        v_mod.portal_seg_beta = conn_tr;
        prop_verts.write(store_idx, v_mod);
      };
    };
    if (scene && bidir_scene_may_have_holdout(*scene)) {
      $if(ok & (t_add == 1u)) {
        maybe_suspend(cuts, "veach_proposal_holdout");
        const auto qs_h = prop_verts.read(prop_base + new_len - 2u);
        $if(bidir_vertex_is_camera_holdout(
                scene, surf_ctx, params, t1_cam_pos, t1_wi_from_cam,
                t1_dist, qs_h.inst_id, qs_h.prim_id, qs_h.bary,
                SurfaceHistory::camera())) {
          ok = false;
        };
      };
    }

    // 4. Evaluate exact bidirectional R_gen ratio in a 2-pass loop.
    $if(ok) {
      maybe_suspend(cuts, path_transition::veach_proposal_density);
      prop_hdr.len = new_len;
      Float3 C_y = make_float3(0.0f);
      Float R_y = 0.0f;
      Float R_x = 0.0f;
      UInt pass = 0u;
      Bool run_pass = true;
      $while((pass < 2u) & run_pass) {
        maybe_suspend(cuts, "veach_full_rgen_pass");
        const UInt r_base = select(cur_base, prop_base, pass == 0u);
        const UInt r_len = select(cur_len, new_len, pass == 0u);
        const UInt r_target = select(UInt{kInvalidId}, s_add, pass == 0u);
        Float3 C_tmp = make_float3(0.0f);
        const Float R_tmp = veach_eval_full_R_gen(
            scene, surf_ctx, light_meta, params, cam, prop_verts, r_base, r_len,
            r_target, C_tmp, cuts);
      $if(pass == 0u) {
        R_y = R_tmp;
        C_y = C_tmp;
        $if((R_y <= 0.0f) | is_zero_radiance(C_y, scene && bidir_scene_may_have_ray_portal(*scene))) {
          run_pass = false;
        };
      }
      $else {
        R_x = R_tmp;
      };
      pass += 1u;
    };
    const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
    $if((R_y > 0.0f) & !is_zero_radiance(C_y, allow_signed)) {
      maybe_suspend(cuts, "veach_proposal_accept_ratio");
      const Float lum_y = luminance(allow_signed ? abs(C_y) : C_y);
        $if((lum_y > 0.0f) & !isnan(lum_y) & !isinf(lum_y)) {
          const Float norm_cand = cast<float>(len_cnt) * R_y;
          out_norm_est = select(0.0f, norm_cand, !isnan(norm_cand) & !isinf(norm_cand) & (norm_cand > 0.0f));
          prop_hdr.radiance = C_y;
          prop_hdr.lum = lum_y;
          $if(R_x <= 0.0f) {
            acc = select(0.0f, 1.0f, cur_hdr.lum <= 0.0f);
          }
          $else {
            const auto px = veach_mutation_probs(cur_verts, cur_base, cur_len, cfg);
            const auto py = veach_mutation_probs(prop_verts, prop_base, new_len, cfg);
            $if((px.p0 > 0.0f) & (py.p0 > 0.0f)) {
              const Float num = R_y * py.p0;
              const Float den = R_x * px.p0;
              $if((den > 0.0f) & !isnan(num) & !isinf(num) & !isnan(den) & !isinf(den)) {
                acc = min(1.0f, num / den);
              };
            };
          };
        };
      };
    };
  };
  return acc;
}

} // namespace psycles::render::detail::bidir
