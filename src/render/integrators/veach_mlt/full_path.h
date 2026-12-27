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
  UInt max_s_add{};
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
    Bool &out_pdf_pos) noexcept {
  out_pdf_pos = false;
  Float3 result = make_float3(0.0f);
  const Int ilen = cast<int>(len);
  $if((len >= 2u) & veach_bidir_split_allowed_full(len, s_add) & (s_add <= cache.max_s_add)) {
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
        beta_C = sanitize_radiance(beta_C);
        $if((cache.step_C_ok[ui] == 0u) | is_black(beta_C)) { ok = false; };
        i -= 1;
      };

      $if(ok) {
        result = sanitize_radiance(beta_C * cache.Le_s0);
        out_pdf_pos = !is_black(result);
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
            beta_L = sanitize_radiance(beta_L);
            $if((cache.step_L_ok[ui] == 0u) | is_black(beta_L)) { ok = false; };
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
            beta_C = sanitize_radiance(beta_C);
            $if((cache.step_C_ok[ui] == 0u) | is_black(beta_C)) { ok = false; };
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
              select(UInt{0u}, len - 3u, len >= 3u));
          const auto lp = bidir_light_pdf_le(
              scene, light_meta, params, veach_to_bidir_light(v0), -w_1_0, &v1.p, &rcvr1);
          Float3 Le_over_pdf = make_float3(0.0f);
          Bool l_ok = false;
          $if(veach_is_infinite(v0)) {
            $if(lp.pdf_dir > 1.0e-12f) {
              Le_over_pdf = cache.Le_s0 / lp.pdf_dir;
              l_ok = !is_black(Le_over_pdf);
            };
          }
          $elif(veach_is_delta(v0)) {
            $if((lp.pdf_pos > 1.0e-12f) & (d2 > 1.0e-12f)) {
              Le_over_pdf = cache.Le_s0 / (d2 * lp.pdf_pos);
              l_ok = !is_black(Le_over_pdf);
            };
          }
          $else {
            const Float cos0 = select(max(0.0f, dot(v0.ng, -w_1_0)), abs(dot(v0.ng, -w_1_0)),
                                      veach_has_flag(v0, kFlagTwoSidedLight));
            $if((cos0 > 1.0e-8f) & (d2 > 1.0e-12f) & (lp.pdf_pos > 1.0e-18f)) {
              const Float pdf_solid = shift::solid_angle_pdf(lp.pdf_pos, cos0, d2);
              $if(pdf_solid > 1.0e-12f) {
                Le_over_pdf = cache.Le_s0 / pdf_solid;
                l_ok = !is_black(Le_over_pdf);
              };
            };
          };
          $if(l_ok) {
            result = sanitize_radiance(Le_over_pdf * cache.f_cam_cos[1u] * beta_C);
            out_pdf_pos = !is_black(result);
          };
        }
        $elif(t_add == 1u) {
          $if(cache.t1_cw_ok) {
            result = sanitize_radiance(beta_L * cache.f_y_cos_t1 * cache.t1_scale);
            out_pdf_pos = !is_black(result);
          };
        }
        $else {
          const UInt uL = cast<luisa::uint>(i_L);
          const UInt uC = cast<luisa::uint>(i_C);
          const auto qs = verts.read(base + uL);
          const auto pt = verts.read(base + uC);
          const Float d2 = veach_dist2_between(qs, pt);
          $if(d2 > 1.0e-12f) {
            result = sanitize_radiance(beta_L * cache.f_light_cos[uL] * cache.f_cam_cos[uC] * beta_C / d2);
            out_pdf_pos = !is_black(result);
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
  $if(len >= 2u) {
    const UInt num_splits = select(len, UInt{1u}, len == 2u);
    const Float p_split = 1.0f / cast<float>(num_splits);

    // Precompute split-independent endpoint terms and per-vertex BSDF factors once.
    VeachFullSplitCache cache{};
    cache.max_s_add = len - 1u;
    cache.v0_emissive = veach_has_flag(verts.read(base + 0u), kFlagEmissive);
    const auto vcam = verts.read(base + len - 1u);
    const auto vcam_prev = verts.read(base + len - 2u);
    cache.cam_ok = veach_has_flag(vcam_prev, kFlagSubsurfaceExit) |
                   veach_camera_edge_valid(cam, vcam, vcam_prev);

    const auto v0_meta = [&] {
      const auto v0 = verts.read(base + 0u);
      return bidir_light_vertex_meta(
          scene, v0.packed_type_flags, v0.inst_id, v0.prim_id, v0.light_dist_idx);
    }();
    {
      const auto v0 = verts.read(base + 0u);
      const auto v1_0 = verts.read(base + 1u);
      const Float3 w0 = veach_dir_between(v0, v1_0);
      cache.Le_s0 = bidir_eval_vertex_emission(
          scene, light_meta, params, v0.prim_id, v0.light_dist_idx,
          v1_0.p, v0.ng, w0, veach_is_infinite(v0), veach_has_flag(v0, kFlagTwoSidedLight));

      cache.beta_L_base = make_float3(1.0f);
      cache.ok_l_base = true;
      const auto lp = bidir_light_pdf_le(
          scene, light_meta, params, veach_to_bidir_light(v0), w0, nullptr);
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
        cache.beta_L_base = sanitize_radiance(cache.beta_L_base);
        $if(is_black(cache.beta_L_base)) { cache.ok_l_base = false; };
      };
    }

    // Camera-splat (t_add == 1) vertex BSDF factor: independent of the split index.
    cache.t1_cw_ok = false;
    cache.f_y_cos_t1 = make_float3(0.0f);
    cache.t1_scale = 0.0f;
    $if(len >= 3u) {
      const auto qs = verts.read(base + len - 2u);
      const auto cw = bidir_camera_eval_wi_at_pupil(cam, qs.p, vcam.p);
      $if(!veach_has_flag(qs, kFlagSubsurfaceExit) &
          cw.valid & (cw.dist > 1.0e-5f) & bidir_instance_camera_visible(scene, qs.inst_id)) {
        $if(!bidir_analytic_light_occludes_camera(
                scene, light_meta, cw.cam_pos, cw.wi_from_cam,
                max(cw.dist - kRayEps, 0.0f))) {
          const Float3 w_light_q = veach_dir_between(qs, verts.read(base + len - 3u));
          const Float3 wi_to_cam = -cw.wi_from_cam;
          const auto cam_hist = SurfaceHistory::camera();
          $if(!bidir_vertex_is_camera_holdout(
                  scene, surf_ctx, params, cw.cam_pos, cw.wi_from_cam, cw.dist,
                  qs.inst_id, qs.prim_id, qs.bary, cam_hist)) {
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
                  cache.f_y_cos_t1 = bidir_bsdf_eval(
                      surf_ctx, sd, pool, wi_to_cam, adjoint_importance, l_flags, l_obj).f_cos;
                });
            const Float d2 = cw.dist * cw.dist;
            cache.t1_scale = cw.we_splat / d2;
            cache.t1_cw_ok = true;
          };
        };
      };
    };

    // Interior vertices u = 1 .. len - 2: one camera-mode SVM evaluation (sd.wi = w_cam,
    // physical_radiance) and one light-mode SVM evaluation (sd.wi = w_light, adjoint_importance).
    // Both also provide the non-delta connection f_cos at u (f_cam_cos for u = s_add / v1,
    // f_light_cos for u = s_add - 1), matching veach_eval_full_C_mid exactly.
    UInt u = 1u;
    $while(u < min(len - 1u, UInt{kVeachMaxVerts})) {
      maybe_suspend(cuts, "veach_full_rgen_vertex");
      const auto vi = verts.read(base + u);
      const Float3 w_cam = veach_dir_between(vi, verts.read(base + u + 1u));
      const Float3 w_light = veach_dir_between(vi, verts.read(base + u - 1u));

      cache.step_C_w[u] = make_float3(1.0f);
      cache.step_C_ok[u] = 1u;
      cache.f_cam_cos[u] = make_float3(0.0f);
      cache.step_L_w[u] = make_float3(1.0f);
      cache.step_L_ok[u] = 1u;
      cache.f_light_cos[u] = make_float3(0.0f);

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
          cache.f_cam_cos[u] = sanitize_radiance(vi.sss_weight * ev.f_cos);
          $if((ev.pdf_w <= 1.0e-12f) | is_black(cache.f_cam_cos[u])) {
            cache.step_C_ok[u] = 0u;
          }
          $else {
            cache.step_C_w[u] = cache.f_cam_cos[u] / ev.pdf_w;
          };
        };
      }
      $else {
      const Bool is_cam_vertex = (u == len - 2u);
      const Bool cam_vis_ok = !is_cam_vertex | bidir_instance_camera_visible(scene, vi.inst_id);
      $if(!cam_vis_ok) {
        cache.step_C_ok[u] = 0u;
      }
      $else {
        const Float3 wc = safe_normalize(w_cam);
        const Float c_dist = max(length(verts.read(base + u + 1u).p - vi.p), 1.0f);
        const auto c_ray = make_ray(vi.p + wc * c_dist, -wc, 0.0f, kInfDist);
        const SurfaceHistory c_hist{
            select(UInt{0x100fu}, SurfaceHistory::camera().bits, is_cam_vertex)};
        visit_surface_hit(
            scene, surf_ctx, params, c_ray, vi.inst_id, vi.prim_id, vi.bary, c_dist, c_hist,
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &,
                const shaders::TriangleVertices &,
                const shaders::TriangleNormals &,
                Bool) noexcept {
              Bool held_out = false;
              if (bidir_scene_may_have_holdout(*scene)) {
                $if(is_cam_vertex) {
                  const auto h = bidir_apply_surface_holdout(
                      *scene, sd, c_hist, make_float3(1.0f));
                  held_out = h.terminated |
                             (((sd.object_flag &
                                unsigned(compiler::svm::SD_OBJECT_HOLDOUT_MASK)) != 0u) &
                              c_hist.transparent_background());
                };
              }
              $if(held_out) {
                cache.step_C_ok[u] = 0u;
              }
              $elif(veach_is_delta(vi)) {
                const auto sp = bidir_bsdf_eval_specular_existing(
                    surf_ctx, sd, pool, w_light, physical_radiance);
                $if(!sp.valid | (sp.pdf_w <= 1.0e-12f)) { cache.step_C_ok[u] = 0u; }
                $else {
                  Float lc = 1.0f;
                  $if(u == 1u) {
                    const auto sh = SurfaceHistory::camera().scatter(sp.label, sd.flag).shader_state();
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
                if (bidir_scene_has_subsurface(*scene)) {
                  const Float p_B = bidir_pool_bsdf_selection_prob(*scene, sd, pool);
                  cache.f_cam_cos[u] = select(
                      make_float3(0.0f), ev.f_cos / max(p_B, 1.0e-6f), p_B > 1.0e-6f);
                } else {
                  cache.f_cam_cos[u] = ev.f_cos;
                }
                $if((ev.pdf_w <= 1.0e-12f) | is_black(ev.f_cos)) { cache.step_C_ok[u] = 0u; }
                $else { cache.step_C_w[u] = ev.f_cos / ev.pdf_w; };
              };
            });
      };

      if (scene->has_receiver_links) {
        $if((u == 1u) & excludes_light_path(
                           *scene, v0_meta.light_obj,
                           bidir_instance_source_object(scene, vi.inst_id), false)) {
          cache.step_C_ok[u] = 0u;
          cache.step_L_ok[u] = 0u;
        };
      }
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
              $if(!sp.valid | (sp.pdf_w <= 1.0e-12f)) { cache.step_L_ok[u] = 0u; }
              $else {
                Float lc = 1.0f;
                $if(u == 1u) {
                  const auto sh = SurfaceHistory::camera().scatter(sp.label, sd.flag).shader_state();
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
              cache.f_light_cos[u] = ev.f_cos;
              $if((ev.pdf_w <= 1.0e-12f) | is_black(ev.f_cos)) { cache.step_L_ok[u] = 0u; }
              $else { cache.step_L_w[u] = ev.f_cos / ev.pdf_w; };
            };
          });
      };
      u += 1u;
    };

    Float inv_R_sum = 0.0f;
    UInt pos_count = 0u;
    UInt sp = 0u;
    $while(sp < len) {
      $if(veach_bidir_split_allowed_full(len, sp)) {
        Bool pdf_pos = false;
        const Float3 C_s = veach_eval_full_C_from_cache(
            scene, light_meta, params, verts, base, len, sp, cache, pdf_pos);
        $if(pdf_pos) {
          const Float lum_s = luminance(C_s);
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
  $if(scheduler::pin_coro_predicate((max_len >= eff_min_len) & (cur_len >= eff_min_len))) {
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
      $if(nl < s_add) { ok = false; }
      $else {
        UInt k = 0u;
        $while(k < s_add) {
          prop_verts.write(prop_base + k, veach_from_bidir(vertices[k]));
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
      $if(nc < t_add) { ok = false; }
      $else {
        UInt k = 0u;
        $while(k < t_add) {
          prop_verts.write(prop_base + new_len - 1u - k,
                           veach_from_bidir(vertices[k]));
          k += 1u;
        };
      };
    };

    // 3. Special endpoints (s_add==0, NEE s_add==1, camera splat t_add==1) & connection visibility.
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
        $if((unpack_type(v1_p.packed_type_flags) != kVertSurface) | veach_is_delta(v1_p)) {
          ok = false;
        }
        $else {
          const auto rcvr1 = make_shading_receiver_context(
              v1_p.p, v1_p.ns, veach_has_flag(v1_p, kFlagHasTransmission),
              bidir_instance_source_object(scene, v1_p.inst_id),
              UInt{0xffu}, Bool{true}, Bool{false},
              select(UInt{0u}, new_len - 3u, new_len >= 3u));
          const auto li = bidir_light_sample_li(
              scene, light_meta, params, v1_p.p, rng.next_float(), rng.next_float2(),
              nullptr, &rcvr1);
          $if(!li.valid | (li.pdf_solid <= 0.0f) | is_black(li.Le)) {
            ok = false;
          }
          $else {
            const Bool vis = bidir_test_visibility(
                scene, v1_p.p, v1_p.ng, v1_p.inst_id, v1_p.prim_id,
                li.light_p, li.light_ng, li.shadow_inst, li.shadow_prim, li.is_infinite);
            $if(!vis) { ok = false; }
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
              v0.packed_type_flags = pack_type_flags(kVertLight, lflags);
              prop_verts.write(prop_base + 0u, v0);
              prop_hdr.pixel = cam_pixel;
            };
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
              const Bool vis = bidir_test_visibility(
                  scene, qs.p, qs.ng, qs.inst_id, qs.prim_id,
                  cw.cam_pos, cam.cam_forward, kInvalidId, kInvalidId, false,
                  UInt{scene::visibility_bit(scene::RayVisibility::camera)});
              $if(!vis | bidir_vertex_is_camera_holdout(
                             scene, surf_ctx, params, cw.cam_pos, cw.wi_from_cam,
                             cw.dist, qs.inst_id, qs.prim_id, qs.bary,
                             SurfaceHistory::camera())) {
                ok = false;
              }
              $else {
                Var<VeachVertexGpu> vc{};
                vc.p = cw.cam_pos;
                vc.ng = cam.cam_forward;
                vc.ns = cam.cam_forward;
                vc.inst_id = kInvalidId;
                vc.prim_id = kInvalidId;
                vc.light_dist_idx = kInvalidId;
                vc.spec_eta = 1.0f;
                vc.packed_type_flags = pack_type_flags(kVertCamera, 0u);
                prop_verts.write(prop_base + new_len - 1u, vc);
                prop_hdr.pixel = cw.pixel;
              };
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
            (unpack_type(pt.packed_type_flags) != kVertSurface) | veach_is_delta(pt)) {
          ok = false;
        }
        $else {
          const Bool vis = bidir_test_visibility(
              scene, pt.p, pt.ng, pt.inst_id, pt.prim_id,
              qs.p, qs.ng, qs.inst_id, qs.prim_id, false);
          $if(!vis) { ok = false; }
          $else { prop_hdr.pixel = cam_pixel; };
        };
      };
    };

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
          $if((R_y <= 0.0f) | is_black(C_y)) { run_pass = false; };
        }
        $else {
          R_x = R_tmp;
        };
        pass += 1u;
      };
      $if((R_y > 0.0f) & !is_black(C_y)) {
        const Float lum_y = luminance(C_y);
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
