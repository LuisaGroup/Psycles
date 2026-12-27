#pragma once

#include "../transport/shift/measure.h"

#include "../../samplers/pcg.h"
#include "../transport/bidir/traversal.h"
#include "../transport/bidir/walk.h"
#include "manifold.h"
#include "../../schedule/coro/subpath_walk.h"

namespace psycles::render::detail::bidir {

inline void veach_perturb_pixel_offset(
    const Var<BidirCameraParams> &cam,
    const scene::IntegratorConfig &cfg,
    samplers::pcg::Stream &rng,
    Float &out_dx,
    Float &out_dy) noexcept {
  const Float r1 = std::max(cfg.veach_lens_r1, 1.0e-3f);
  const Float min_dim = cast<float>(min(cam.window_w, cam.window_h));
  const Float r2 = max(r1 * 1.001f, cfg.veach_lens_r2 * min_dim);
  const Float u1 = rng.next_float();
  const Float u2 = rng.next_float();
  const Float r = r2 * exp(-log(r2 / r1) * u1);
  const Float phi = kTwoPi * u2;
  out_dx = r * cos(phi);
  out_dy = r * sin(phi);
}

inline Float3 veach_perturb_direction(
    Float3 dir,
    const Var<BidirCameraParams> &cam,
    const scene::IntegratorConfig &cfg,
    samplers::pcg::Stream &rng,
    Float r1_cfg,
    Float r2_cfg) noexcept {
  const Float h = max(cast<float>(cam.window_h), 1.0f);
  const Float pixel_rad = 1.0f / h;
  const Float theta1 = max(r1_cfg * pixel_rad, 1.0e-5f);
  const Float theta2 = max(theta1 * 1.001f, r2_cfg * 0.5f);
  const Float u1 = rng.next_float();
  const Float u2 = rng.next_float();
  const Float theta = theta2 * exp(-log(theta2 / theta1) * u1);
  const Float phi = kTwoPi * u2;
  const Float3 n_dir = safe_normalize(dir);
  Float3 s = make_float3(1.0f, 0.0f, 0.0f);
  Float3 t = make_float3(0.0f, 1.0f, 0.0f);
  build_onb(n_dir, s, t);
  const Float sin_t = sin(theta);
  return safe_normalize(sin_t * (cos(phi) * s + sin(phi) * t) + cos(theta) * n_dir);
}

// Evaluate Q_lens such that S_unchanged(a-1, len) * Q_lens = path_contrib / p_cam_walk(v[a] | pixel).
[[nodiscard]] inline Float3 veach_eval_lens_Q(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    UInt len,
    Int a,
    Bool &out_ok,
    PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none) noexcept {
  out_ok = false;
  Float3 Q = make_float3(1.0f);
  $if((a >= 0) & (a <= cast<int>(len) - 2)) {
    const auto vcam = verts.read(base + len - 1u);
    const auto vprev = verts.read(base + len - 2u);
    $if(veach_camera_edge_valid(cam, vcam, vprev)) {
      Bool ok = true;
      Int i = cast<int>(len) - 2;
      $while((i > a) & ok) {
        maybe_suspend(cuts, "veach_lens_q_spec");
        const auto vi = verts.read(base + cast<luisa::uint>(i));
        const Float3 w_in = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i + 1)));
        const Float3 w_out = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i - 1)));
        bidir_with_surface_svm_at(
            scene, surf_ctx, params, vi.p, vi.inst_id, vi.prim_id, vi.bary, w_in,
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &,
                const shaders::TriangleVertices &,
                const shaders::TriangleNormals &,
                Bool) noexcept {
              const auto sp = bidir_bsdf_eval_specular_existing(
                  surf_ctx, sd, pool, w_out, physical_radiance);
              $if(!sp.valid) { ok = false; }
              $else { Q *= sp.weight * sp.pdf_w; };
            });
        i -= 1;
      };

      Float3 Le_v0 = make_float3(0.0f);
      $if(ok & (a <= 1)) {
        const auto v0 = verts.read(base + 0u);
        const auto v1 = verts.read(base + 1u);
        const Float3 w0 = veach_dir_between(v0, v1);
        Le_v0 = bidir_eval_vertex_emission(
            scene, light_meta, params, v0.prim_id, v0.light_dist_idx, v1.p,
            v0.ng, w0, veach_is_infinite(v0), veach_has_flag(v0, kFlagTwoSidedLight));
      };

      $if(ok) {
        $if(a == 0) {
          $if(is_black(Le_v0)) { ok = false; }
          $else { Q *= Le_v0; };
        }
        $else {
          const auto va = verts.read(base + cast<luisa::uint>(a));
          const auto vp = verts.read(base + cast<luisa::uint>(a - 1));
          const Float d2 = veach_dist2_between(va, vp);
          $if(!veach_is_infinite(vp) & (d2 <= 1.0e-12f)) {
            ok = false;
          }
          $else {
            const auto v0 = verts.read(base + 0u);
            const auto v0_meta = bidir_light_vertex_meta(
                scene, v0.packed_type_flags, v0.inst_id, v0.prim_id, v0.light_dist_idx);
            const UInt bounce_chk = select(UInt{0u}, len - 3u, len >= 3u);
            if (scene->has_receiver_links) {
              $if((a == 1) & excludes_light_path(
                                 *scene, v0_meta.light_obj,
                                 bidir_instance_source_object(scene, va.inst_id), false)) {
                ok = false;
              };
            }
            $if((a >= 1) & lighting::select_reached_max_bounces(bounce_chk, v0_meta.max_bounces)) {
              ok = false;
            };
            const Float3 w_to_cam = veach_dir_between(va, verts.read(base + cast<luisa::uint>(a + 1)));
            const Float3 w_to_prev = veach_dir_between(va, vp);
            Float3 f_a_cos = make_float3(0.0f);
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, va.p, va.inst_id, va.prim_id, va.bary, w_to_cam,
                [&](shaders::ShaderData &sd,
                    const shaders::ClosurePool &pool,
                    const shaders::TransformState &,
                    const shaders::TriangleVertices &,
                    const shaders::TriangleNormals &,
                    Bool) noexcept {
                  // physical_radiance already includes |dot(w_to_prev, ns_a)|!
                  const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, a == 1);
                  const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, a == 1);
                  f_a_cos = bidir_bsdf_eval(
                      surf_ctx, sd, pool, w_to_prev, physical_radiance, l_flags, l_obj).f_cos;
                });
            $if(is_black(f_a_cos)) { ok = false; }
            $else {
              Float3 conn_prev = make_float3(0.0f);
              $if(a == 1) {
                $if(veach_is_infinite(vp)) {
                  conn_prev = Le_v0;
                }
                $elif(veach_is_delta(vp)) {
                  conn_prev = Le_v0 / d2;
                }
                $else {
                  const Float cos0 = select(max(0.0f, dot(vp.ng, -w_to_prev)),
                                            abs(dot(vp.ng, -w_to_prev)),
                                            veach_has_flag(vp, kFlagTwoSidedLight));
                  $if(cos0 <= 1.0e-8f) { ok = false; }
                  $else {
                    conn_prev = Le_v0 * (cos0 / d2);
                  };
                };
              }
              $else {
                const Float3 w_pp = veach_dir_between(vp, verts.read(base + cast<luisa::uint>(a - 2)));
                const Float wo_ng = max(abs(dot(w_pp, vp.ng)), 1.0e-8f);
                bidir_with_surface_svm_at(
                    scene, surf_ctx, params, vp.p, vp.inst_id, vp.prim_id, vp.bary, w_pp,
                    [&](shaders::ShaderData &sd,
                        const shaders::ClosurePool &pool,
                        const shaders::TransformState &,
                        const shaders::TriangleVertices &,
                        const shaders::TriangleNormals &,
                        Bool) noexcept {
                      // adjoint_importance already includes |dot(-w_to_prev, ng_p)|!
                      const auto ev = bidir_bsdf_eval(
                          surf_ctx, sd, pool, -w_to_prev, adjoint_importance);
                      conn_prev = ev.f_cos / (wo_ng * d2);
                    });
              };
              Q *= f_a_cos * conn_prev;
            };
          };
        };
      };

      Q = sanitize_radiance(Q);
      $if(ok & !is_black(Q)) { out_ok = true; };
    };
  };
  return Q;
}

// Evaluate Q_caustic such that S_unchanged(a, len) * Q_caustic = path_contrib / p_omega_walk(w_a -> v[len-2]).
[[nodiscard]] inline Float3 veach_eval_caustic_Q(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    UInt len,
    Int a,
    Bool &out_ok,
    PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none) noexcept {
  out_ok = false;
  Float3 Q = make_float3(1.0f);
  $if((len >= 4u) & (a >= 0) & (a <= cast<int>(len) - 3)) {
    Bool ok = true;
    const auto va = verts.read(base + cast<luisa::uint>(a));
    const auto va_next = verts.read(base + cast<luisa::uint>(a + 1));
    const auto v0_ca = verts.read(base + 0u);
    const auto v0_meta = bidir_light_vertex_meta(
        scene, v0_ca.packed_type_flags, v0_ca.inst_id, v0_ca.prim_id, v0_ca.light_dist_idx);
    const auto v1_ca = verts.read(base + 1u);
    const UInt bounce_chk = select(UInt{0u}, len - 3u, len >= 3u);
    $if(lighting::select_reached_max_bounces(bounce_chk, v0_meta.max_bounces)) {
      ok = false;
    };
    if (scene->has_receiver_links) {
      $if(excludes_light_path(
              *scene, v0_meta.light_obj,
              bidir_instance_source_object(scene, v1_ca.inst_id), false)) {
        ok = false;
      };
    }
    const Float3 w_a = veach_dir_between(va, va_next);

    $if(!ok) {
    }
    $elif(a == 0) {
      $if(veach_is_infinite(va)) { ok = false; }
      $elif(veach_is_delta(va)) {
        Q = bidir_eval_finite_vertex_emission(
            scene, light_meta, va.prim_id, va.light_dist_idx,
            va.ng, w_a, Bool{false}, &va_next.p);
      }
      $else {
        const Float cos0 = select(max(0.0f, dot(va.ng, w_a)), abs(dot(va.ng, w_a)),
                                  veach_has_flag(va, kFlagTwoSidedLight));
        $if(cos0 <= 1.0e-8f) { ok = false; }
        $else {
          const Float3 Le = bidir_eval_finite_vertex_emission(
              scene, light_meta, va.prim_id, va.light_dist_idx,
              va.ng, w_a, veach_has_flag(va, kFlagTwoSidedLight), &va_next.p);
          Q = Le * cos0;
        };
      };
    }
    $else {
      const Float3 w_prev = veach_dir_between(va, verts.read(base + cast<luisa::uint>(a - 1)));
      const Float wo_ng = max(abs(dot(w_prev, va.ng)), 1.0e-8f);
      bidir_with_surface_svm_at(
          scene, surf_ctx, params, va.p, va.inst_id, va.prim_id, va.bary, w_prev,
          [&](shaders::ShaderData &sd,
              const shaders::ClosurePool &pool,
              const shaders::TransformState &,
              const shaders::TriangleVertices &,
              const shaders::TriangleNormals &,
              Bool) noexcept {
            // adjoint_importance already includes |dot(w_a, ng_a)|!
            const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, a == 1);
            const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, a == 1);
            const auto ev = bidir_bsdf_eval(
                surf_ctx, sd, pool, w_a, adjoint_importance, l_flags, l_obj);
            Q = ev.f_cos / wo_ng;
          });
    };

    $if(ok & !is_black(Q)) {
      Int i = a + 1;
      $while((i <= cast<int>(len) - 3) & ok) {
        maybe_suspend(cuts, "veach_caustic_q_spec");
        const auto vi = verts.read(base + cast<luisa::uint>(i));
        const Float3 w_in = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i - 1)));
        const Float3 w_out = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i + 1)));
        bidir_with_surface_svm_at(
            scene, surf_ctx, params, vi.p, vi.inst_id, vi.prim_id, vi.bary, w_in,
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &,
                const shaders::TriangleVertices &,
                const shaders::TriangleNormals &,
                Bool) noexcept {
              const auto sp = bidir_bsdf_eval_specular_existing(
                  surf_ctx, sd, pool, w_out, adjoint_importance);
              $if(!sp.valid) { ok = false; }
              $else {
                Float lc = 1.0f;
                $if(i == 1) {
                  const auto sh = SurfaceHistory::camera().scatter(sp.label, sd.flag).shader_state();
                  $if(!light_shader_visible(v0_meta.shader_flags, sh.visibility, sh.flag)) {
                    ok = false;
                  };
                  lc = bidir_apply_forward_light_contribution(
                      *scene, v0_meta.light_obj, sh.visibility, sh.flag);
                };
                Q *= sp.weight * sp.pdf_w * lc;
              };
            });
        i += 1;
      };
    }
    $else {
      ok = false;
    };

    $if(ok) {
      const auto vr = verts.read(base + len - 2u);
      const auto vcam = verts.read(base + len - 1u);
      const auto cw = bidir_camera_eval_wi_at_pupil(cam, vr.p, vcam.p);
      $if(!cw.valid | (cw.dist <= 1.0e-5f) | !bidir_instance_camera_visible(scene, vr.inst_id)) {
        ok = false;
      }
      $else {
        $if(bidir_analytic_light_occludes_camera(
                scene, light_meta, cw.cam_pos, cw.wi_from_cam,
                max(cw.dist - kRayEps, 0.0f)) |
            bidir_vertex_is_camera_holdout(
                               scene, surf_ctx, params, cw.cam_pos, cw.wi_from_cam,
                               cw.dist, vr.inst_id, vr.prim_id, vr.bary,
                               SurfaceHistory::camera())) {
          ok = false;
        }
        $else {
          const Float3 w_in_r = veach_dir_between(vr, verts.read(base + len - 3u));
          const Float3 w_to_cam = -cw.wi_from_cam;
          const Float wo_ng_r = max(abs(dot(w_in_r, vr.ng)), 1.0e-8f);
          Float3 fr_cos = make_float3(0.0f);
          bidir_with_surface_svm_at(
              scene, surf_ctx, params, vr.p, vr.inst_id, vr.prim_id, vr.bary, w_in_r,
              [&](shaders::ShaderData &sd,
                  const shaders::ClosurePool &pool,
                  const shaders::TransformState &,
                  const shaders::TriangleVertices &,
                  const shaders::TriangleNormals &,
                  Bool) noexcept {
                const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, len == 4u);
                const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, len == 4u);
                fr_cos = bidir_bsdf_eval(
                    surf_ctx, sd, pool, w_to_cam, adjoint_importance, l_flags, l_obj).f_cos;
              });
          const Float d2 = cw.dist * cw.dist;
          // adjoint_importance fr_cos already includes |cos_in_ns|/|cos_in_ng| * |cos_to_cam_ng|.
          Q *= fr_cos * (cw.we_splat / d2);
          (void)wo_ng_r;
        };
      };
    };

    Q = sanitize_radiance(Q);
    $if(ok & !is_black(Q)) { out_ok = true; };
  };
  return Q;
}

// Re-trace camera specular chain E S* onto vertex `target_idx` (e.g., lens `a` or manifold `b`).
inline void veach_retrace_camera_chain(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<VeachVertexGpu> &cur_verts,
    UInt cur_base,
    const BufferVar<VeachVertexGpu> &prop_verts,
    UInt prop_base,
    UInt len,
    UInt target_idx,
    Float2 new_pix,
    Bool &out_ok,
    PathCoroutineCutPolicy cuts, const char *ray_stage) noexcept {
  out_ok = false;
  $if((new_pix.x >= 0.0f) & (new_pix.x < cast<float>(cam.window_w)) &
      (new_pix.y >= 0.0f) & (new_pix.y < cast<float>(cam.window_h))) {
    const UInt px = min(cast<luisa::uint>(new_pix.x), cam.window_w - 1u);
    const UInt py = min(cast<luisa::uint>(new_pix.y), cam.window_h - 1u);
    const Float2 sub_u = make_float2(
        clamp(new_pix.x - cast<float>(px), 0.0f, 0.99999994f),
        clamp(new_pix.y - cast<float>(py), 0.0f, 0.99999994f));
    const auto cur_vcam = cur_verts.read(cur_base + len - 1u);
    const auto cam_ray = bidir_camera_ray_from_pupil(cam, px, py, sub_u, cur_vcam.p);
    $if(cam_ray.valid) {
      Float3 ray_o = cam_ray.origin;
      Float3 ray_d = cam_ray.dir;
      UInt skip_inst = kInvalidId;
      UInt skip_prim = kInvalidId;
      SurfaceHistory cam_hist = SurfaceHistory::camera();
      Bool has_mis_origin = false;
      Float3 mis_origin_p = make_float3(0.0f);
      Float3 mis_origin_ns = make_float3(0.0f, 0.0f, 1.0f);
      Bool mis_origin_has_trans = false;
      UInt mis_origin_obj = kInvalidId;

      Var<VeachVertexGpu> vcam = cur_vcam;
      vcam.p = cam_ray.lens_pos;
      prop_verts.write(prop_base + len - 1u, vcam);

      Bool ok = true;
      Bool done = false;
      Int vi_idx = cast<int>(len) - 2;
      $while((vi_idx >= cast<int>(target_idx)) & ok & !done) {
        maybe_suspend(cuts, ray_stage);
        const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
        const auto hit = bidir_trace_closest(
            scene, ray, skip_inst, skip_prim, cam_hist.traversal_visibility());
        const auto fwd_rcvr = make_forward_receiver_context(
            has_mis_origin, mis_origin_p, mis_origin_ns,
            mis_origin_has_trans, mis_origin_obj,
            cam_hist.traversal_visibility(), vi_idx == (cast<int>(len) - 2));
        const Float tri_t = select(kInfDist, hit->committed_ray_t, !hit->miss());
        const Bool cam_primary = vi_idx == (cast<int>(len) - 2);
        Bool al_handled = false;
        $if(cam_primary) {
          $if(bidir_analytic_light_occludes_camera(scene, light_meta, ray_o, ray_d, tri_t, cam_hist)) {
            ok = false;
            done = true;
            al_handled = true;
          };
        }
        $else {
          const auto al_hit = bidir_intersect_analytic_area_light(
              scene, light_meta, params, ray_o, ray_d, tri_t, cam_hist,
              mis_origin_has_trans, &fwd_rcvr);
          $if(al_hit.valid) {
            $if((vi_idx == 0) & (target_idx == 0u)) {
              Var<VeachVertexGpu> vl{};
              vl.p = al_hit.hit_p;
              vl.ng = al_hit.ng;
              vl.ns = al_hit.ng;
              vl.inst_id = kInvalidId;
              vl.prim_id = kAnalyticLightTag | al_hit.light_idx;
              vl.light_dist_idx = al_hit.shader_id;
              vl.spec_eta = 1.0f;
              vl.packed_type_flags = pack_type_flags(
                  kVertLight, kFlagEmissive | select(0u, kFlagCameraOnlyEmission, !al_hit.use_mis));
              prop_verts.write(prop_base + 0u, vl);
            }
            $else {
              ok = false;
            };
            done = true;
            al_handled = true;
          };
        };
        $if(!al_handled) {
        $if(!!hit->miss()) {
          const auto dist_hit = bidir_intersect_distant_light(
              scene, light_meta, params, ray_o, ray_d, cam_hist, &fwd_rcvr);
          $if((vi_idx == 0) & (target_idx == 0u) & dist_hit.valid) {
            Var<VeachVertexGpu> vdist{};
            vdist.p = ray_o + ray_d * (light_meta.scene_radius * 2.0f);
            vdist.ng = -ray_d;
            vdist.ns = -ray_d;
            vdist.inst_id = kInvalidId;
            vdist.prim_id = kAnalyticLightTag | dist_hit.light_idx;
            vdist.light_dist_idx = dist_hit.shader_id;
            vdist.spec_eta = 1.0f;
            vdist.packed_type_flags = pack_type_flags(
                kVertLight,
                kFlagInfiniteLight | kFlagEmissive | select(0u, kFlagCameraOnlyEmission, !dist_hit.use_mis));
            prop_verts.write(prop_base + 0u, vdist);
          }
          $elif((vi_idx == 0) & (target_idx == 0u) & Bool{light_meta.has_background}) {
            const auto hs = cam_hist.shader_state();
            const Bool env_vis =
                ((UInt{scene->world_visibility_mask} & cam_hist.traversal_visibility()) != 0u) &
                bidir_forward_emission_visible(
                    *scene, UInt{scene->background_shader_flags},
                    UInt{scene->source_background_object_index},
                    hs.visibility, hs.flag, &fwd_rcvr);
            $if(!env_vis) {
              ok = false;
            }
            $else {
              UInt env_mis_flag =
                  ((scene->background_shader_flags & shaders::shader_use_mis) == 0u)
                      ? UInt{kFlagCameraOnlyEmission}
                      : UInt{0u};
              if (scene->has_shadow_links) {
                $if(uses_linked_shadows(*scene, UInt{scene->source_background_object_index})) {
                  env_mis_flag |= kFlagCameraOnlyEmission;
                };
              }
              Var<VeachVertexGpu> venv{};
              venv.p = ray_o + ray_d * (light_meta.scene_radius * 2.0f);
              venv.ng = -ray_d;
              venv.ns = -ray_d;
              venv.inst_id = kInvalidId;
              venv.prim_id = kInvalidId;
              venv.light_dist_idx = 0u;
              venv.spec_eta = 1.0f;
              venv.packed_type_flags = pack_type_flags(
                  kVertLight, UInt{kFlagInfiniteLight | kFlagEmissive} | env_mis_flag);
              prop_verts.write(prop_base + 0u, venv);
            };
          }
          $else {
            ok = false;
          };
          done = true;
        }
        $else {
          Bool is_d = false;
          Float eta = 1.0f;
          Bool holdout_term = false;
          Var<VeachVertexGpu> vh = veach_vertex_from_hit(
              scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary,
              hit->committed_ray_t, cam_hist, is_d, eta, holdout_term);
          $if(holdout_term | veach_has_flag(vh, kFlagBssrdfEntryBsdfBranch)) {
            ok = false;
          }
          $elif(vi_idx > cast<int>(target_idx)) {
            $if(!is_d) {
              ok = false;
            }
            $else {
              const auto cur_vi = cur_verts.read(cur_base + cast<luisa::uint>(vi_idx));
              const Bool want_tr = veach_is_spec_transmission(cur_vi);
              veach_set_flag(vh, kVeachFlagSpecTransmit, want_tr);

              // Sample matching specular branch across all closures.
              Bool branch_ok = false;
              Float3 next_d = make_float3(0.0f);
              UInt next_label = 0u;
              UInt next_flag = 0u;
              visit_surface_hit(
                  scene, surf_ctx, params, ray, vh.inst_id, vh.prim_id, vh.bary,
                  hit->committed_ray_t, cam_hist,
                  [&](shaders::ShaderData &sd,
                      const shaders::ClosurePool &pool,
                      const shaders::TransformState &,
                      const shaders::TriangleVertices &,
                      const shaders::TriangleNormals &,
                      Bool) noexcept {
                    const auto bs = bidir_bsdf_sample_specular_branch(
                        surf_ctx, sd, pool, want_tr, physical_radiance);
                    $if(bs.valid) {
                      next_d = bs.wo;
                      vh.spec_eta = bs.eta;
                      next_label = bs.label;
                      next_flag = sd.flag;
                      branch_ok = true;
                    };
                  });
              $if(!branch_ok) {
                ok = false;
              }
              $else {
                $if((next_label & shaders::closure::label_transparent) == 0u) {
                  has_mis_origin = true;
                  mis_origin_p = vh.p;
                  mis_origin_ns = vh.ns;
                  mis_origin_has_trans = veach_has_flag(vh, kFlagHasTransmission);
                  mis_origin_obj = bidir_instance_source_object(scene, hit.inst);
                };
                prop_verts.write(prop_base + cast<luisa::uint>(vi_idx), vh);
                cam_hist = cam_hist.scatter(next_label, next_flag);
                ray_d = next_d;
                ray_o = offset_ray_origin_dir(vh.p, vh.ng, ray_d);
                skip_inst = hit.inst;
                skip_prim = hit.prim;
              };
            };
          }
          $else {
            $if((target_idx > 0u) & is_d) {
              ok = false;
            }
            $elif((target_idx == 0u) & !veach_has_flag(vh, kFlagEmissive)) {
              ok = false;
            }
            $else {
              prop_verts.write(prop_base + target_idx, vh);
            };
          };
          }; // $if(!al_handled)
          $if(ok) {
            vi_idx -= 1;
          };
        };
      };
      out_ok = ok;
    };
  };
}

// A finite analytic emitter has no triangle to skip. An infinite emitter
// retains its direction and uses the same visibility segment in both mutations.
[[nodiscard]] inline Bool veach_reconnect_prefix(
    const std::shared_ptr<SceneData> &scene, const BufferVar<VeachVertexGpu> &vertices,
    UInt base, Int endpoint, PathCoroutineCutPolicy cuts, const char *stage) noexcept {
  Bool visible = true;
  $if(endpoint >= 1) {
    visible = scheduler::record_intersection(cuts, stage, [&] {
      const auto vp = vertices.read(base + cast<luisa::uint>(endpoint - 1));
      const auto v = vertices.read(base + cast<luisa::uint>(endpoint));
      Bool link_ok = true;
      const auto vp_meta = bidir_light_vertex_meta(
          scene, vp.packed_type_flags, vp.inst_id, vp.prim_id, vp.light_dist_idx);
      if (scene->has_receiver_links) {
        $if((endpoint == 1) & excludes_light_path(
                                  *scene, vp_meta.light_obj,
                                  bidir_instance_source_object(scene, v.inst_id), false)) {
          link_ok = false;
        };
      }
      Bool vis = false;
      $if(link_ok) {
        const Bool infinite = veach_is_infinite(vp);
        const Bool analytic = (vp.prim_id != kInvalidId) & ((vp.prim_id & kAnalyticLightTag) != 0u);
        const Float3 target = select(vp.p, v.p + safe_normalize(-vp.ng) * 100.0f, infinite);
        const UInt inst = select(vp.inst_id, UInt{kInvalidId}, infinite | analytic);
        UInt prim = select(vp.prim_id, UInt{kInvalidId}, infinite | analytic);
        $if((endpoint == 1) & (infinite | analytic)) {
          prim = vp_meta.light_obj;
        };
        vis = bidir_test_visibility(scene, v.p, v.ng, v.inst_id, v.prim_id,
                                    target, vp.ng, inst, prim, infinite);
      };
      return vis;
    });
  };
  return visible;
}

// 1. Lens Perturbation
inline Float veach_mutate_lens(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const scene::IntegratorConfig &cfg,
    const BufferVar<VeachVertexGpu> &cur_verts,
    UInt cur_base,
    const Var<VeachPathHeaderGpu> &cur_hdr,
    const BufferVar<VeachVertexGpu> &prop_verts,
    UInt prop_base,
    Var<VeachPathHeaderGpu> &prop_hdr,
    Int a,
    samplers::pcg::Stream &rng,
    PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none) noexcept {
  Float acc = 0.0f;
  const UInt len = cur_hdr.len;
  Float dx = 0.0f, dy = 0.0f;
  veach_perturb_pixel_offset(cam, cfg, rng, dx, dy);
  const Float2 new_pix = cur_hdr.pixel + make_float2(dx, dy);

  veach_copy_path(prop_verts, prop_base, cur_verts, cur_base, len);
  prop_hdr.len = len;
  prop_hdr.pixel = new_pix;

  Bool trace_ok = false;
  veach_retrace_camera_chain(scene, surf_ctx, light_meta, params, cam, cur_verts, cur_base,
                             prop_verts, prop_base, len, cast<luisa::uint>(a),
                             new_pix, trace_ok, cuts, path_transition::veach_lens_ray);
  $if(trace_ok) {
    const Bool vis_ok = veach_reconnect_prefix(
        scene, prop_verts, prop_base, a, cuts, path_transition::veach_lens_connect);
    $if(vis_ok) {
      Float3 S_unch = make_float3(1.0f);
      $if(a > 0) {
        S_unch = veach_eval_unchanged_spectrum(scene, surf_ctx, light_meta, params, cam,
                                               prop_verts, prop_base, len, a - 1, cast<int>(len), cuts);
      };
      $if(!is_black(S_unch)) {
        Bool qy_ok = false, qx_ok = false;
        Float3 Q_y = make_float3(0.0f);
        Float3 Q_x = make_float3(0.0f);
        UInt pass = 0u;
        $while(pass < 2u) {
          maybe_suspend(cuts, path_transition::veach_lens_eval);
          Bool q_ok = false;
          const UInt q_base = select(cur_base, prop_base, pass == 0u);
          const Float3 q_val = veach_eval_lens_Q(
              scene, surf_ctx, light_meta, params, cam, prop_verts, q_base, len, a, q_ok, cuts);
          $if(pass == 0u) {
            Q_y = q_val;
            qy_ok = q_ok;
          }
          $else {
            Q_x = q_val;
            qx_ok = q_ok;
          };
          pass += 1u;
        };
        $if(qy_ok & qx_ok) {
          const Float3 est_y = sanitize_radiance(S_unch * Q_y);
          const Float3 est_x = sanitize_radiance(S_unch * Q_x);
          const Float I_y = luminance(est_y);
          const Float I_x = luminance(est_x);
          $if((I_y > 0.0f) & (I_x > 0.0f)) {
            const auto px = veach_mutation_probs(cur_verts, cur_base, len, cfg);
            const auto py = veach_mutation_probs(prop_verts, prop_base, len, cfg);
            $if(px.p1 > 0.0f) {
              prop_hdr.radiance = est_y;
              prop_hdr.lum = I_y;
              acc = min(1.0f, (I_y * py.p1) / (I_x * px.p1));
            };
          };
        };
      };
    };
  };
  return acc;
}

// 2. Caustic Perturbation
inline Float veach_mutate_caustic(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const scene::IntegratorConfig &cfg,
    const BufferVar<VeachVertexGpu> &cur_verts,
    UInt cur_base,
    const Var<VeachPathHeaderGpu> &cur_hdr,
    const BufferVar<VeachVertexGpu> &prop_verts,
    UInt prop_base,
    Var<VeachPathHeaderGpu> &prop_hdr,
    Int a,
    samplers::pcg::Stream &rng,
    PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none) noexcept {
  Float acc = 0.0f;
  const UInt len = cur_hdr.len;
  veach_copy_path(prop_verts, prop_base, cur_verts, cur_base, len);
  prop_hdr.len = len;

  const auto va = cur_verts.read(cur_base + cast<luisa::uint>(a));
  const Float3 old_dir = veach_dir_between(va, cur_verts.read(cur_base + cast<luisa::uint>(a + 1)));
  Float3 ray_d = veach_perturb_direction(old_dir, cam, cfg, rng, cfg.veach_caustic_r1, cfg.veach_caustic_r2);
  Float3 ray_o = offset_ray_origin_dir(va.p, va.ng, ray_d);
  UInt skip_inst = va.inst_id;
  UInt skip_prim = va.prim_id;

  Bool ok = true;
  Int vi_idx = a + 1;
  $while((vi_idx <= cast<int>(len) - 2) & ok) {
    maybe_suspend(cuts, path_transition::veach_caustic_ray);
    const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
    const auto hit = bidir_trace_closest(scene, ray, skip_inst, skip_prim);
    $if(!!hit->miss()) {
      ok = false;
    }
    $else {
      Bool is_d = false;
      Float eta = 1.0f;
      Var<VeachVertexGpu> vh = veach_vertex_from_hit(
          scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary,
          hit->committed_ray_t, is_d, eta);

      $if(veach_has_flag(vh, kFlagBssrdfEntryBsdfBranch)) {
        ok = false;
      }
      $elif(vi_idx < cast<int>(len) - 2) {
        $if(!is_d) {
          ok = false;
        }
        $else {
          const auto cur_vi = cur_verts.read(cur_base + cast<luisa::uint>(vi_idx));
          const Bool want_tr = veach_is_spec_transmission(cur_vi);
          veach_set_flag(vh, kVeachFlagSpecTransmit, want_tr);

          Bool branch_ok = false;
          Float3 next_d = make_float3(0.0f);
          bidir_with_surface_svm_at(
              scene, surf_ctx, params, vh.p, vh.inst_id, vh.prim_id, vh.bary, -ray_d,
              [&](shaders::ShaderData &sd,
                  const shaders::ClosurePool &pool,
                  const shaders::TransformState &,
                  const shaders::TriangleVertices &,
                  const shaders::TriangleNormals &,
                  Bool) noexcept {
                    const auto bs = bidir_bsdf_sample_specular_branch(
                        surf_ctx, sd, pool, want_tr, adjoint_importance);
                    $if(bs.valid) {
                      next_d = bs.wo;
                      vh.spec_eta = bs.eta;
                      branch_ok = true;
                    };
              });
          $if(!branch_ok) {
            ok = false;
          }
          $else {
            prop_verts.write(prop_base + cast<luisa::uint>(vi_idx), vh);
            ray_d = next_d;
            ray_o = offset_ray_origin_dir(vh.p, vh.ng, ray_d);
            skip_inst = hit.inst;
            skip_prim = hit.prim;
          };
        };
      }
      $else {
        $if(is_d) {
          ok = false;
        }
        $else {
          prop_verts.write(prop_base + cast<luisa::uint>(vi_idx), vh);
        };
      };
      $if(ok) {
        vi_idx += 1;
      };
    };
  };

  $if(ok) {
    maybe_suspend(cuts, path_transition::veach_caustic_connect);
    const auto vr = prop_verts.read(prop_base + len - 2u);
    const auto vcam = prop_verts.read(prop_base + len - 1u);
    const auto cw = bidir_camera_eval_wi_at_pupil(cam, vr.p, vcam.p);
    $if(cw.valid & (cw.dist > 1.0e-5f) & bidir_instance_camera_visible(scene, vr.inst_id)) {
      $if(!bidir_analytic_light_occludes_camera(
              scene, light_meta, cw.cam_pos, cw.wi_from_cam,
              max(cw.dist - kRayEps, 0.0f)) &
          !bidir_vertex_is_camera_holdout(
                              scene, surf_ctx, params, cw.cam_pos, cw.wi_from_cam,
                              cw.dist, vr.inst_id, vr.prim_id, vr.bary,
                              SurfaceHistory::camera())) {
        const Bool vis = bidir_test_visibility(
            scene, vr.p, vr.ng, vr.inst_id, vr.prim_id,
            cw.cam_pos, cam.cam_forward, kInvalidId, kInvalidId, false,
            UInt{scene::visibility_bit(scene::RayVisibility::camera)});
        $if(vis) {
          prop_hdr.pixel = cw.pixel;
          const Float3 S_unch = veach_eval_unchanged_spectrum(
              scene, surf_ctx, light_meta, params, cam, prop_verts, prop_base, len, a, cast<int>(len), cuts);
          $if(!is_black(S_unch)) {
            Bool qy_ok = false, qx_ok = false;
            Float3 Q_y = make_float3(0.0f);
            Float3 Q_x = make_float3(0.0f);
            UInt pass = 0u;
            $while(pass < 2u) {
              maybe_suspend(cuts, path_transition::veach_caustic_eval);
              Bool q_ok = false;
              const UInt q_base = select(cur_base, prop_base, pass == 0u);
              const Float3 q_val = veach_eval_caustic_Q(
                  scene, surf_ctx, light_meta, params, cam, prop_verts, q_base, len, a, q_ok, cuts);
              $if(pass == 0u) {
                Q_y = q_val;
                qy_ok = q_ok;
              }
              $else {
                Q_x = q_val;
                qx_ok = q_ok;
              };
              pass += 1u;
            };
            $if(qy_ok & qx_ok) {
              const Float3 est_y = sanitize_radiance(S_unch * Q_y);
              const Float3 est_x = sanitize_radiance(S_unch * Q_x);
              const Float I_y = luminance(est_y);
              const Float I_x = luminance(est_x);
              $if((I_y > 0.0f) & (I_x > 0.0f)) {
                const auto px = veach_mutation_probs(cur_verts, cur_base, len, cfg);
                const auto py = veach_mutation_probs(prop_verts, prop_base, len, cfg);
                $if(px.p2 > 0.0f) {
                  prop_hdr.radiance = est_y;
                  prop_hdr.lum = I_y;
                  acc = min(1.0f, (I_y * py.p2) / (I_x * px.p2));
                };
              };
            };
          };
        };
      };
    };
  };
  return acc;
}

// 3. Multi-Chain Perturbation Q evaluator: E S_1^+ D_1 S_2^+ ... v[b] -> v[b-1].
[[nodiscard]] inline Float3 veach_eval_multichain_Q(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    UInt len,
    Int b,
    Bool &out_ok,
    PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none) noexcept {
  out_ok = false;
  Float3 Q = make_float3(1.0f);
  $if((b >= 0) & (b <= cast<int>(len) - 3)) {
    const auto vcam = verts.read(base + len - 1u);
    const auto vprev = verts.read(base + len - 2u);
    $if(veach_camera_edge_valid(cam, vcam, vprev)) {
      Bool ok = true;
      Int i = cast<int>(len) - 2;
      $while((i > b) & ok) {
        maybe_suspend(cuts, "veach_multichain_q_step");
        const auto vi = verts.read(base + cast<luisa::uint>(i));
        const Float3 w_in = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i + 1)));
        const Float3 w_out = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i - 1)));
        bidir_with_surface_svm_at(
            scene, surf_ctx, params, vi.p, vi.inst_id, vi.prim_id, vi.bary, w_in,
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &,
                const shaders::TriangleVertices &,
                const shaders::TriangleNormals &,
                Bool) noexcept {
              const auto v0_mc = verts.read(base + 0u);
              const auto v0_meta_mc = bidir_light_vertex_meta(
                  scene, v0_mc.packed_type_flags, v0_mc.inst_id, v0_mc.prim_id, v0_mc.light_dist_idx);
              $if(veach_is_delta(vi)) {
                const auto sp = bidir_bsdf_eval_specular_existing(
                    surf_ctx, sd, pool, w_out, physical_radiance);
                $if(!sp.valid) { ok = false; }
                $else {
                  Float lc = 1.0f;
                  $if(i == 1) {
                    const auto sh = SurfaceHistory::camera().scatter(sp.label, sd.flag).shader_state();
                    $if(!light_shader_visible(v0_meta_mc.shader_flags, sh.visibility, sh.flag)) {
                      ok = false;
                    };
                    lc = bidir_apply_forward_light_contribution(
                        *scene, v0_meta_mc.light_obj, sh.visibility, sh.flag);
                  };
                  Q *= sp.weight * sp.pdf_w * lc;
                };
              }
              $else {
                const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta_mc.shader_flags, i == 1);
                const UInt l_obj = select(UInt{kInvalidId}, v0_meta_mc.light_obj, i == 1);
                const auto ev = bidir_bsdf_eval(
                    surf_ctx, sd, pool, w_out, physical_radiance, l_flags, l_obj);
                $if(is_black(ev.f_cos)) { ok = false; }
                $else { Q *= ev.f_cos; };
              };
            });
        Q = sanitize_radiance(Q);
        $if(is_black(Q)) { ok = false; };
        i -= 1;
      };

      Float3 Le_v0 = make_float3(0.0f);
      $if(ok & (b <= 1)) {
        const auto v0 = verts.read(base + 0u);
        const auto v1 = verts.read(base + 1u);
        const Float3 w0 = veach_dir_between(v0, v1);
        Le_v0 = bidir_eval_vertex_emission(
            scene, light_meta, params, v0.prim_id, v0.light_dist_idx, v1.p,
            v0.ng, w0, veach_is_infinite(v0), veach_has_flag(v0, kFlagTwoSidedLight));
      };

      $if(ok) {
        $if(b == 0) {
          const auto v0 = verts.read(base + 0u);
          const auto v1 = verts.read(base + 1u);
          const Float3 w0 = veach_dir_between(v0, v1);
          const Bool front_ok = veach_is_infinite(v0) | veach_has_flag(v0, kFlagTwoSidedLight) |
                                (dot(v0.ng, w0) > 1.0e-8f);
          $if(!front_ok | veach_is_delta(v0)) { ok = false; }
          $else {
            $if(is_black(Le_v0)) { ok = false; }
            $else { Q *= Le_v0; };
          };
        }
        $else {
          const auto vb = verts.read(base + cast<luisa::uint>(b));
          const auto vp = verts.read(base + cast<luisa::uint>(b - 1));
          const auto v0_mc = verts.read(base + 0u);
          const auto v0_meta = bidir_light_vertex_meta(
              scene, v0_mc.packed_type_flags, v0_mc.inst_id, v0_mc.prim_id, v0_mc.light_dist_idx);
          const UInt bounce_chk = select(UInt{0u}, len - 3u, len >= 3u);
          $if(lighting::select_reached_max_bounces(bounce_chk, v0_meta.max_bounces)) {
            ok = false;
          };
          if (scene->has_receiver_links) {
            $if((b == 1) & excludes_light_path(
                               *scene, v0_meta.light_obj,
                               bidir_instance_source_object(scene, vb.inst_id), false)) {
              ok = false;
            };
          }
          const Float d2 = veach_dist2_between(vb, vp);
          $if(!ok | (!veach_is_infinite(vp) & (d2 <= 1.0e-12f))) {
            ok = false;
          }
          $else {
            const Float3 w_to_cam = veach_dir_between(vb, verts.read(base + cast<luisa::uint>(b + 1)));
            const Float3 w_to_prev = veach_dir_between(vb, vp);
            Float3 f_b_cos = make_float3(0.0f);
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, vb.p, vb.inst_id, vb.prim_id, vb.bary, w_to_cam,
                [&](shaders::ShaderData &sd,
                    const shaders::ClosurePool &pool,
                    const shaders::TransformState &,
                    const shaders::TriangleVertices &,
                    const shaders::TriangleNormals &,
                    Bool) noexcept {
                  const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, b == 1);
                  const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, b == 1);
                  f_b_cos = bidir_bsdf_eval(
                      surf_ctx, sd, pool, w_to_prev, physical_radiance, l_flags, l_obj).f_cos;
                });
            $if(is_black(f_b_cos)) { ok = false; }
            $else {
              Float3 conn_prev = make_float3(0.0f);
              $if(b == 1) {
                $if(veach_is_infinite(vp)) {
                  conn_prev = Le_v0;
                }
                $elif(veach_is_delta(vp)) {
                  conn_prev = Le_v0 / d2;
                }
                $else {
                  const Float cos0 = select(max(0.0f, dot(vp.ng, -w_to_prev)),
                                            abs(dot(vp.ng, -w_to_prev)),
                                            veach_has_flag(vp, kFlagTwoSidedLight));
                  $if(cos0 <= 1.0e-8f) { ok = false; }
                  $else {
                    conn_prev = Le_v0 * (cos0 / d2);
                  };
                };
              }
              $else {
                const Float3 w_pp = veach_dir_between(vp, verts.read(base + cast<luisa::uint>(b - 2)));
                const Float wo_ng = max(abs(dot(w_pp, vp.ng)), 1.0e-8f);
                bidir_with_surface_svm_at(
                    scene, surf_ctx, params, vp.p, vp.inst_id, vp.prim_id, vp.bary, w_pp,
                    [&](shaders::ShaderData &sd,
                        const shaders::ClosurePool &pool,
                        const shaders::TransformState &,
                        const shaders::TriangleVertices &,
                        const shaders::TriangleNormals &,
                        Bool) noexcept {
                      const auto ev = bidir_bsdf_eval(
                          surf_ctx, sd, pool, -w_to_prev, adjoint_importance);
                      conn_prev = ev.f_cos / (wo_ng * d2);
                    });
              };
              Q *= f_b_cos * conn_prev;
            };
          };
        };
      };

      Q = sanitize_radiance(Q);
      $if(ok & !is_black(Q)) { out_ok = true; };
    };
  };
  return Q;
}

// 3. Multi-Chain Perturbation (matching rrender_ref:3301-3450).
inline Float veach_mutate_multichain(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const scene::IntegratorConfig &cfg,
    const BufferVar<VeachVertexGpu> &cur_verts,
    UInt cur_base,
    const Var<VeachPathHeaderGpu> &cur_hdr,
    const BufferVar<VeachVertexGpu> &prop_verts,
    UInt prop_base,
    Var<VeachPathHeaderGpu> &prop_hdr,
    Int b,
    samplers::pcg::Stream &rng,
    PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none) noexcept {
  Float acc = 0.0f;
  const UInt len = cur_hdr.len;
  $if((b >= 0) & (b <= cast<int>(len) - 3)) {
    Float dx = 0.0f, dy = 0.0f;
    veach_perturb_pixel_offset(cam, cfg, rng, dx, dy);
    const Float2 new_pix = cur_hdr.pixel + make_float2(dx, dy);

    veach_copy_path(prop_verts, prop_base, cur_verts, cur_base, len);
    prop_hdr.len = len;
    prop_hdr.pixel = new_pix;

    $if((new_pix.x >= 0.0f) & (new_pix.x < cast<float>(cam.window_w)) &
        (new_pix.y >= 0.0f) & (new_pix.y < cast<float>(cam.window_h))) {
      const UInt px = min(cast<luisa::uint>(new_pix.x), cam.window_w - 1u);
      const UInt py = min(cast<luisa::uint>(new_pix.y), cam.window_h - 1u);
      const Float2 sub_u = make_float2(
          clamp(new_pix.x - cast<float>(px), 0.0f, 0.99999994f),
          clamp(new_pix.y - cast<float>(py), 0.0f, 0.99999994f));
      const auto cur_vcam = cur_verts.read(cur_base + len - 1u);
      const auto cam_ray = bidir_camera_ray_from_pupil(cam, px, py, sub_u, cur_vcam.p);
      $if(cam_ray.valid) {
        Float3 ray_o = cam_ray.origin;
        Float3 ray_d = cam_ray.dir;
        UInt skip_inst = kInvalidId;
        UInt skip_prim = kInvalidId;
        SurfaceHistory cam_hist = SurfaceHistory::camera();
        Bool has_mis_origin = false;
        Float3 mis_origin_p = make_float3(0.0f);
        Float3 mis_origin_ns = make_float3(0.0f, 0.0f, 1.0f);
        Bool mis_origin_has_trans = false;
        UInt mis_origin_obj = kInvalidId;

        Var<VeachVertexGpu> vcam = cur_vcam;
        vcam.p = cam_ray.lens_pos;
        prop_verts.write(prop_base + len - 1u, vcam);

        Bool ok = true;
        Bool done = false;
        Int vi_idx = cast<int>(len) - 2;
        $while((vi_idx >= b) & ok & !done) {
          maybe_suspend(cuts, path_transition::veach_multichain_ray);
          const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
          const auto hit = bidir_trace_closest(
              scene, ray, skip_inst, skip_prim, cam_hist.traversal_visibility());
          const auto fwd_rcvr = make_forward_receiver_context(
              has_mis_origin, mis_origin_p, mis_origin_ns,
              mis_origin_has_trans, mis_origin_obj,
              cam_hist.traversal_visibility(), vi_idx == (cast<int>(len) - 2));
          const Float tri_t = select(kInfDist, hit->committed_ray_t, !hit->miss());
          const Bool cam_primary = vi_idx == (cast<int>(len) - 2);
          Bool al_handled = false;
          $if(cam_primary) {
            $if(bidir_analytic_light_occludes_camera(scene, light_meta, ray_o, ray_d, tri_t, cam_hist)) {
              ok = false;
              done = true;
              al_handled = true;
            };
          }
          $else {
            const auto al_hit = bidir_intersect_analytic_area_light(
                scene, light_meta, params, ray_o, ray_d, tri_t, cam_hist,
                mis_origin_has_trans, &fwd_rcvr);
            $if(al_hit.valid) {
              $if((vi_idx == 0) & (b == 0)) {
                Var<VeachVertexGpu> vl{};
                vl.p = al_hit.hit_p;
                vl.ng = al_hit.ng;
                vl.ns = al_hit.ng;
                vl.inst_id = kInvalidId;
                vl.prim_id = kAnalyticLightTag | al_hit.light_idx;
                vl.light_dist_idx = al_hit.shader_id;
                vl.spec_eta = 1.0f;
                vl.packed_type_flags = pack_type_flags(
                    kVertLight, kFlagEmissive | select(0u, kFlagCameraOnlyEmission, !al_hit.use_mis));
                prop_verts.write(prop_base + 0u, vl);
              }
              $else {
                ok = false;
              };
              done = true;
              al_handled = true;
            };
          };
          $if(!al_handled) {
          $if(!!hit->miss()) {
            const auto dist_hit = bidir_intersect_distant_light(
                scene, light_meta, params, ray_o, ray_d, cam_hist, &fwd_rcvr);
            $if((vi_idx == 0) & (b == 0) & dist_hit.valid) {
              Var<VeachVertexGpu> vdist{};
              vdist.p = ray_o + ray_d * (light_meta.scene_radius * 2.0f);
              vdist.ng = -ray_d;
              vdist.ns = -ray_d;
              vdist.inst_id = kInvalidId;
              vdist.prim_id = kAnalyticLightTag | dist_hit.light_idx;
              vdist.light_dist_idx = dist_hit.shader_id;
              vdist.spec_eta = 1.0f;
              vdist.packed_type_flags = pack_type_flags(
                  kVertLight,
                  kFlagInfiniteLight | kFlagEmissive | select(0u, kFlagCameraOnlyEmission, !dist_hit.use_mis));
              prop_verts.write(prop_base + 0u, vdist);
            }
            $elif((vi_idx == 0) & (b == 0) & Bool{light_meta.has_background}) {
              const auto hs = cam_hist.shader_state();
              const Bool env_vis =
                  ((UInt{scene->world_visibility_mask} & cam_hist.traversal_visibility()) != 0u) &
                  bidir_forward_emission_visible(
                      *scene, UInt{scene->background_shader_flags},
                      UInt{scene->source_background_object_index},
                      hs.visibility, hs.flag, &fwd_rcvr);
              $if(!env_vis) {
                ok = false;
              }
              $else {
                UInt env_mis_flag =
                    ((scene->background_shader_flags & shaders::shader_use_mis) == 0u)
                        ? UInt{kFlagCameraOnlyEmission}
                        : UInt{0u};
                if (scene->has_shadow_links) {
                  $if(uses_linked_shadows(*scene, UInt{scene->source_background_object_index})) {
                    env_mis_flag |= kFlagCameraOnlyEmission;
                  };
                }
                Var<VeachVertexGpu> venv{};
                venv.p = ray_o + ray_d * (light_meta.scene_radius * 2.0f);
                venv.ng = -ray_d;
                venv.ns = -ray_d;
                venv.inst_id = kInvalidId;
                venv.prim_id = kInvalidId;
                venv.light_dist_idx = 0u;
                venv.spec_eta = 1.0f;
                venv.packed_type_flags = pack_type_flags(
                    kVertLight, UInt{kFlagInfiniteLight | kFlagEmissive} | env_mis_flag);
                prop_verts.write(prop_base + 0u, venv);
              };
            }
            $else {
              ok = false;
            };
            done = true;
          }
          $else {
            Bool is_d = false;
            Float eta = 1.0f;
            Bool holdout_term = false;
            Var<VeachVertexGpu> vh = veach_vertex_from_hit(
                scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary,
                hit->committed_ray_t, cam_hist, is_d, eta, holdout_term);
            $if(holdout_term | veach_has_flag(vh, kFlagBssrdfEntryBsdfBranch)) {
              ok = false;
            }
            $elif(vi_idx > b) {
              const auto cur_vi = cur_verts.read(cur_base + cast<luisa::uint>(vi_idx));
              $if(veach_is_delta(cur_vi)) {
                $if(!is_d) {
                  ok = false;
                }
                $else {
                  const Bool want_tr = veach_is_spec_transmission(cur_vi);
                  veach_set_flag(vh, kVeachFlagSpecTransmit, want_tr);
                  Bool branch_ok = false;
                  Float3 next_d = make_float3(0.0f);
                  UInt next_label = 0u;
                  UInt next_flag = 0u;
                  visit_surface_hit(
                      scene, surf_ctx, params, ray, vh.inst_id, vh.prim_id, vh.bary,
                      hit->committed_ray_t, cam_hist,
                      [&](shaders::ShaderData &sd,
                          const shaders::ClosurePool &pool,
                          const shaders::TransformState &,
                          const shaders::TriangleVertices &,
                          const shaders::TriangleNormals &,
                          Bool) noexcept {
                        const auto bs = bidir_bsdf_sample_specular_branch(
                            surf_ctx, sd, pool, want_tr, physical_radiance);
                        $if(bs.valid) {
                          next_d = bs.wo;
                          vh.spec_eta = bs.eta;
                          next_label = bs.label;
                          next_flag = sd.flag;
                          branch_ok = true;
                        };
                      });
                  $if(!branch_ok) {
                    ok = false;
                  }
                  $else {
                    $if((next_label & shaders::closure::label_transparent) == 0u) {
                      has_mis_origin = true;
                      mis_origin_p = vh.p;
                      mis_origin_ns = vh.ns;
                      mis_origin_has_trans = veach_has_flag(vh, kFlagHasTransmission);
                      mis_origin_obj = bidir_instance_source_object(scene, hit.inst);
                    };
                    prop_verts.write(prop_base + cast<luisa::uint>(vi_idx), vh);
                    cam_hist = cam_hist.scatter(next_label, next_flag);
                    ray_d = next_d;
                    ray_o = offset_ray_origin_dir(vh.p, vh.ng, ray_d);
                    skip_inst = hit.inst;
                    skip_prim = hit.prim;
                  };
                };
              }
              $else {
                $if(is_d) {
                  ok = false;
                }
                $else {
                  const Float3 old_out = veach_dir_between(
                      cur_vi, cur_verts.read(cur_base + cast<luisa::uint>(vi_idx - 1)));
                  const Float3 w_out = veach_perturb_direction(
                      old_out, cam, cfg, rng, cfg.veach_lens_r1, cfg.veach_lens_r2);
                  const Bool is_tr_mc = dot(vh.ng, -ray_d) * dot(vh.ng, w_out) < 0.0f;
                  const UInt mc_lbl = select(
                      UInt{shaders::closure::label_diffuse | shaders::closure::label_glossy |
                           shaders::closure::label_reflect},
                      UInt{shaders::closure::label_diffuse | shaders::closure::label_transmit},
                      is_tr_mc);
                  has_mis_origin = true;
                  mis_origin_p = vh.p;
                  mis_origin_ns = vh.ns;
                  mis_origin_has_trans = veach_has_flag(vh, kFlagHasTransmission);
                  mis_origin_obj = bidir_instance_source_object(scene, hit.inst);
                  prop_verts.write(prop_base + cast<luisa::uint>(vi_idx), vh);
                  cam_hist = cam_hist.scatter(mc_lbl, UInt{0u});
                  ray_d = w_out;
                  ray_o = offset_ray_origin_dir(vh.p, vh.ng, ray_d);
                  skip_inst = hit.inst;
                  skip_prim = hit.prim;
                };
              };
            }
            $else {
              $if((b > 0) & is_d) {
                ok = false;
              }
              $elif((b == 0) & !veach_has_flag(vh, kFlagEmissive)) {
                ok = false;
              }
              $else {
                prop_verts.write(prop_base + cast<luisa::uint>(b), vh);
              };
            };
            }; // $if(!al_handled)
            $if(ok) {
              vi_idx -= 1;
            };
          };
        };

        $if(ok) {
          const Bool vis_ok = veach_reconnect_prefix(
              scene, prop_verts, prop_base, b, cuts, path_transition::veach_multichain_connect);
          $if(vis_ok) {
            Float3 S_unch = make_float3(1.0f);
            $if(b > 0) {
              S_unch = veach_eval_unchanged_spectrum(
                  scene, surf_ctx, light_meta, params, cam, prop_verts, prop_base, len, b - 1, cast<int>(len), cuts);
            };
            $if(!is_black(S_unch)) {
              Bool qy_ok = false, qx_ok = false;
              Float3 Q_y = make_float3(0.0f);
              Float3 Q_x = make_float3(0.0f);
              UInt pass = 0u;
              $while(pass < 2u) {
                maybe_suspend(cuts, path_transition::veach_multichain_eval);
                Bool q_ok = false;
                const UInt q_base = select(cur_base, prop_base, pass == 0u);
                const Float3 q_val = veach_eval_multichain_Q(
                    scene, surf_ctx, light_meta, params, cam, prop_verts, q_base, len, b, q_ok, cuts);
                $if(pass == 0u) {
                  Q_y = q_val;
                  qy_ok = q_ok;
                }
                $else {
                  Q_x = q_val;
                  qx_ok = q_ok;
                };
                pass += 1u;
              };
              $if(qy_ok & qx_ok) {
                const Float3 est_y = sanitize_radiance(S_unch * Q_y);
                const Float3 est_x = sanitize_radiance(S_unch * Q_x);
                const Float I_y = luminance(est_y);
                const Float I_x = luminance(est_x);
                $if((I_y > 0.0f) & (I_x > 0.0f)) {
                  const auto pa_y = veach_analyze_path(prop_verts, prop_base, len);
                  $if(pa_y.mc_b == b) {
                    const auto px = veach_mutation_probs(cur_verts, cur_base, len, cfg);
                    const auto py = veach_mutation_probs(pa_y, cfg);
                    $if(px.p3 > 0.0f) {
                      prop_hdr.radiance = est_y;
                      prop_hdr.lum = I_y;
                      acc = min(1.0f, (I_y * py.p3) / (I_x * px.p3));
                    };
                  };
                };
              };
            };
          };
        };
      };
    };
  };
  return acc;
}

// 4. Manifold Exploration Perturbation (Jakob & Marschner 2012) with strict two-way reversibility!
inline Float veach_mutate_manifold(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const scene::IntegratorConfig &cfg,
    const BufferVar<VeachVertexGpu> &cur_verts,
    UInt cur_base,
    const Var<VeachPathHeaderGpu> &cur_hdr,
    const BufferVar<VeachVertexGpu> &prop_verts,
    UInt prop_base,
    Var<VeachPathHeaderGpu> &prop_hdr,
    const BufferVar<VeachVertexGpu> &work_buf,
    UInt work_base,
    Int c,
    Int b,
    samplers::pcg::Stream &rng,
    PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none) noexcept {
  Float acc = 0.0f;
  const UInt len = cur_hdr.len;
  const Int m_spec = b - c - 1;
  $if((c >= 0) & (b >= 2) & (b <= cast<int>(len) - 2) &
      (m_spec >= 1) & (m_spec <= static_cast<int>(kMaxManifoldChain))) {
    const UInt uc = cast<luisa::uint>(c);
    const UInt ub = cast<luisa::uint>(b);
    const UInt um = cast<luisa::uint>(m_spec);

    Float dx = 0.0f, dy = 0.0f;
    veach_perturb_pixel_offset(cam, cfg, rng, dx, dy);
    const Float2 new_pix = cur_hdr.pixel + make_float2(dx, dy);

    veach_copy_path(prop_verts, prop_base, cur_verts, cur_base, len);
    prop_hdr.len = len;
    prop_hdr.pixel = new_pix;

    // 1. Re-trace camera subwalk E S* -> prop.v[b]
    Bool trace_ok = false;
    veach_retrace_camera_chain(scene, surf_ctx, light_meta, params, cam, cur_verts, cur_base,
                               prop_verts, prop_base, len, ub, new_pix, trace_ok, cuts, path_transition::veach_manifold_ray);
    $if(trace_ok) {
      maybe_suspend(cuts, path_transition::veach_manifold_forward);
      // 2. Forward manifold walk from cur.v[c+1..b-1] onto prop.v[b]
      UInt zi = 0u;
      $while(zi <= um + 1u) {
        work_buf.write(work_base + zi, cur_verts.read(cur_base + uc + zi));
        zi += 1u;
      };
      work_buf.write(work_base + um + 1u, prop_verts.read(prop_base + ub));

      const UInt max_iters = std::max(1u, cfg.veach_manifold_max_iters);
      const Float conv_tol = std::max(1.0e-7f, cfg.veach_manifold_tol);
      const Float step_scale = cfg.veach_manifold_step_scale;
      const Float verify_tol = 1.0e-3f * std::max(light_meta.scene_radius, 1.0f);

      Bool fwd_ok = false;
      mf_walk(scene, surf_ctx, params, work_buf, work_base, um,
              max_iters, conv_tol, step_scale, Bool{true}, verify_tol, fwd_ok,
              cuts, "veach_mf_fwd_iter", "veach_mf_fwd_sys", "veach_mf_fwd_proj");

      $if(fwd_ok) {
        UInt j = 1u;
        $while(j <= um) {
          prop_verts.write(prop_base + uc + j, work_buf.read(work_base + j));
          j += 1u;
        };

        // 3. Verify anchor edge visibility (v[c], v[c+1])
        maybe_suspend(cuts, path_transition::veach_manifold_connect);
        const auto vc = prop_verts.read(prop_base + uc);
        const auto vc1 = prop_verts.read(prop_base + uc + 1u);
        const auto vc_meta = bidir_light_vertex_meta(
            scene, vc.packed_type_flags, vc.inst_id, vc.prim_id, vc.light_dist_idx);
        Bool anchor_link_ok = true;
        if (scene->has_receiver_links) {
          $if((uc == 0u) & excludes_light_path(
                               *scene, vc_meta.light_obj,
                               bidir_instance_source_object(scene, vc1.inst_id), false)) {
            anchor_link_ok = false;
          };
        }
        const UInt vc_prim1 = select(
            vc.prim_id, vc_meta.light_obj, (uc == 0u) & (vc.inst_id == kInvalidId));
        const Bool vis_ca =
            anchor_link_ok &
            bidir_test_visibility(
                scene, vc1.p, vc1.ng, vc1.inst_id, vc1.prim_id,
                vc.p, vc.ng, vc.inst_id, vc_prim1, false);
        $if(vis_ca) {
          maybe_suspend(cuts, path_transition::veach_manifold_reverse);
          // 4. Two-way reversibility check: reverse manifold walk back to cur.v[b]
          work_buf.write(work_base + 0u, cur_verts.read(cur_base + uc));
          j = 1u;
          $while(j <= um) {
            work_buf.write(work_base + j, prop_verts.read(prop_base + uc + j));
            j += 1u;
          };
          work_buf.write(work_base + um + 1u, cur_verts.read(cur_base + ub));

          Bool rev_ok = false;
          mf_walk(scene, surf_ctx, params, work_buf, work_base, um,
                  max_iters, conv_tol, step_scale, Bool{false}, verify_tol, rev_ok,
                  cuts, "veach_mf_rev_iter", "veach_mf_rev_sys", "veach_mf_rev_proj");
          $if(rev_ok) {
            j = 1u;
            $while(j <= um) {
              const Float3 diff = work_buf.read(work_base + j).p - cur_verts.read(cur_base + uc + j).p;
              $if(dot(diff, diff) > verify_tol * verify_tol) {
                rev_ok = false;
                $break;
              };
              j += 1u;
            };
          };

          // 5. Symmetric Metropolis acceptance ratio with analytical Jacobian determinant
          $if(rev_ok) {
            maybe_suspend(cuts, path_transition::veach_manifold_unchanged);
            Float3 S_unch = make_float3(1.0f);
            $if(c > 0) {
              S_unch = veach_eval_unchanged_spectrum(scene, surf_ctx, light_meta, params, cam,
                                                     prop_verts, prop_base, len, c, cast<int>(len), cuts);
            };
            $if(!is_black(S_unch)) {
              Bool qy_ok = false, qx_ok = false;
              Float3 Q_y = make_float3(0.0f);
              Float3 Q_x = make_float3(0.0f);
              UInt pass = 0u;
              $while(pass < 2u) {
                maybe_suspend(cuts, path_transition::veach_manifold_eval);
                Bool q_ok = false;
                const UInt q_base = select(cur_base, prop_base, pass == 0u);
                const Float3 q_val = mf_eval_Q(
                    scene, surf_ctx, light_meta, params, cam,
                    prop_verts, q_base, work_buf, work_base, len, uc, ub, q_ok, cuts);
                $if(pass == 0u) {
                  Q_y = q_val;
                  qy_ok = q_ok;
                }
                $else {
                  Q_x = q_val;
                  qx_ok = q_ok;
                };
                pass += 1u;
              };
              $if(qy_ok & qx_ok) {
                const Float3 est_y = sanitize_radiance(S_unch * Q_y);
                const Float3 est_x = sanitize_radiance(S_unch * Q_x);
                const Float I_y = luminance(est_y);
                const Float I_x = luminance(est_x);
                $if((I_y > 0.0f) & (I_x > 0.0f)) {
                  const auto px = veach_mutation_probs(cur_verts, cur_base, len, cfg);
                  const auto py = veach_mutation_probs(prop_verts, prop_base, len, cfg);
                  $if(px.p4 > 0.0f) {
                    prop_hdr.radiance = est_y;
                    prop_hdr.lum = I_y;
                    acc = min(1.0f, (I_y * py.p4) / (I_x * px.p4));
                  };
                };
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
