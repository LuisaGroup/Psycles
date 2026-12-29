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
      const auto limits = bidir_state_limits(params, surf_ctx.options.surface_reflection_limit);
      SurfaceHistory cam_hist = SurfaceHistory::camera(params.max_bounces);
      Float cam_min_pdf = std::numeric_limits<float>::max();
      const auto v0_l = verts.read(base + 0u);
      const auto v0_meta = bidir_light_vertex_meta(
          scene, v0_l.packed_type_flags, v0_l.inst_id, v0_l.prim_id, v0_l.light_dist_idx);
      Int i = cast<int>(len) - 2;
      $while((i > a) & ok) {
        maybe_suspend(cuts, "veach_lens_q_spec");
        $if(cam_hist.terminate_on_next_surface() | cam_hist.terminate_after_transparent()) {
          ok = false;
        }
        $else {
          const auto vi = verts.read(base + cast<luisa::uint>(i));
          const Float3 w_in = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i + 1)));
          const Float3 w_out = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i - 1)));
          const auto mask_i = veach_cam_lobe_mask(surf_ctx, cam_hist, limits, Bool{i > 1});
          BidirSurfaceEvalInput eval_i{};
          eval_i.minimum_bsdf_pdf = cam_min_pdf;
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
                $if(!sp.valid | !veach_delta_lobe_allowed(sp.label, mask_i)) { ok = false; }
                $else {
                  cam_hist = cam_hist.scatter(sp.label, sd.flag, limits);
                  $if((cam_hist.bounce() > limits.maximum) |
                      (cam_hist.diffuse_bounce() > limits.maximum_diffuse) |
                      (cam_hist.glossy_bounce() > limits.maximum_glossy) |
                      (cam_hist.transmission_bounce() > limits.maximum_transmission)) {
                    ok = false;
                  };
                  Float lc = 1.0f;
                  $if(ok & (i == 1)) {
                    const auto sh = cam_hist.shader_state();
                    $if(!light_shader_visible(v0_meta.shader_flags, sh.visibility, sh.flag)) {
                      ok = false;
                    };
                    lc = bidir_apply_forward_light_contribution(
                        *scene, v0_meta.light_obj, sh.visibility, sh.flag);
                  };
                  Q *= sp.weight * sp.pdf_w * lc;
                };
              },
              eval_i);
        };
        i -= 1;
      };

      Float3 Le_v0 = make_float3(0.0f);
      $if(ok & (a <= 1)) {
        maybe_suspend(cuts, "veach_lens_q_end");
        const auto v0 = verts.read(base + 0u);
        const auto v1 = verts.read(base + 1u);
        const Float3 w0 = veach_dir_between(v0, v1);
        Le_v0 = bidir_eval_vertex_emission(
            scene, light_meta, params, v0.prim_id, v0.light_dist_idx, v1.p,
            v0.ng, w0, veach_is_infinite(v0), veach_has_flag(v0, kFlagTwoSidedLight),
            nullptr, v0.inst_id);
      };

      $if(ok) {
        $if(a == 0) {
          $if(cam_hist.terminate_after_transparent() |
              (cam_hist.bounce() > limits.maximum) |
              is_black(Le_v0)) {
            ok = false;
          }
          $else { Q *= Le_v0; };
        }
        $else {
          $if(cam_hist.terminate_on_next_surface() | cam_hist.terminate_after_transparent()) {
            ok = false;
          };
          const auto va = verts.read(base + cast<luisa::uint>(a));
          const auto vp = verts.read(base + cast<luisa::uint>(a - 1));
          const Float d2 = veach_dist2_between(va, vp);
          $if(!ok | (!veach_is_infinite(vp) & (d2 <= 1.0e-12f))) {
            ok = false;
          }
          $else {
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
            UInt va_lbl = UInt{shaders::closure::label_diffuse | shaders::closure::label_reflect};
            UInt va_flag = 0u;
            Float va_pdf = 0.0f;
            const auto mask_a = veach_cam_lobe_mask(surf_ctx, cam_hist, limits, Bool{a > 1});
            BidirSurfaceEvalInput eval_a{};
            eval_a.minimum_bsdf_pdf = cam_min_pdf;
            maybe_suspend(cuts, "veach_lens_q_va");
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, va.p, va.inst_id, va.prim_id, va.bary, w_to_cam,
                [&](shaders::ShaderData &sd,
                    const shaders::ClosurePool &pool,
                    const shaders::TransformState &,
                    const shaders::TriangleVertices &,
                    const shaders::TriangleNormals &,
                    Bool) noexcept {
                  va_flag = sd.flag;
                  // physical_radiance already includes |dot(w_to_prev, ns_a)|!
                  const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, a == 1);
                  const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, a == 1);
                  const auto ev = bidir_bsdf_eval(
                      surf_ctx, sd, pool, w_to_prev, physical_radiance, l_flags, l_obj);
                  veach_filter_bsdf_lobes(ev, mask_a, f_a_cos, va_lbl);
                  va_pdf = ev.pdf_w;
                },
                eval_a);
            cam_hist = cam_hist.scatter(va_lbl, va_flag, limits);
            cam_min_pdf = select(cam_min_pdf, min(cam_min_pdf, va_pdf), va_pdf > 0.0f);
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
                $if(cam_hist.terminate_on_next_surface() | cam_hist.terminate_after_transparent()) {
                  ok = false;
                }
                $else {
                  const Float3 w_pp = veach_dir_between(vp, verts.read(base + cast<luisa::uint>(a - 2)));
                  const Float wo_ng = max(abs(dot(w_pp, vp.ng)), 1.0e-8f);
                  const auto mask_p = veach_cam_lobe_mask(surf_ctx, cam_hist, limits, Bool{a > 2});
                  const Bool prev_cam_diff_p = cam_hist.diffuse_bounce() > 0u;
                  BidirCausticsScope vp_caustics{
                      surf_ctx.kg,
                      Bool{surf_ctx.options.reflective_caustics} | !prev_cam_diff_p,
                      Bool{surf_ctx.options.refractive_caustics} | !prev_cam_diff_p};
                  BidirSurfaceEvalInput eval_p{};
                  eval_p.minimum_bsdf_pdf = cam_min_pdf;
                  UInt vp_lbl = UInt{shaders::closure::label_diffuse | shaders::closure::label_reflect};
                  UInt vp_flag = 0u;
                  Float vp_pdf = 0.0f;
                  maybe_suspend(cuts, "veach_lens_q_vp");
                  bidir_with_surface_svm_at(
                      scene, surf_ctx, params, vp.p, vp.inst_id, vp.prim_id, vp.bary, w_pp,
                      [&](shaders::ShaderData &sd,
                          const shaders::ClosurePool &pool,
                          const shaders::TransformState &,
                          const shaders::TriangleVertices &,
                          const shaders::TriangleNormals &,
                          Bool) noexcept {
                        vp_flag = sd.flag;
                        // adjoint_importance already includes |dot(-w_to_prev, ng_p)|!
                        const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, a == 2);
                        const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, a == 2);
                        const auto ev = bidir_bsdf_eval(
                            surf_ctx, sd, pool, -w_to_prev, adjoint_importance, l_flags, l_obj);
                        Float3 eff_p = make_float3(0.0f);
                        veach_filter_bsdf_lobes(ev, mask_p, eff_p, vp_lbl);
                        vp_pdf = ev.pdf_w;
                        conn_prev = eff_p / (wo_ng * d2);
                      },
                      eval_p);
                  cam_hist = cam_hist.scatter(vp_lbl, vp_flag, limits);
                  cam_min_pdf = select(cam_min_pdf, min(cam_min_pdf, vp_pdf), vp_pdf > 0.0f);
                  $if((cam_hist.bounce() > limits.maximum) |
                      (cam_hist.diffuse_bounce() > limits.maximum_diffuse) |
                      (cam_hist.glossy_bounce() > limits.maximum_glossy) |
                      (cam_hist.transmission_bounce() > limits.maximum_transmission)) {
                    ok = false;
                  };
                  $if(ok & (a > 2)) {
                    veach_validate_prefix_limits(
                        scene, surf_ctx, params, verts, base, v0_meta, limits,
                        a - 2, cam_hist, cam_min_pdf, ok, cuts);
                  };
                };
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
  const auto limits = bidir_state_limits(params, surf_ctx.options.surface_reflection_limit);
  $if((len >= 4u) & (a >= 0) & (a <= cast<int>(len) - 3) & (params.max_bounces > 0u)) {
    Bool ok = true;
    SurfaceHistory cam_hist = SurfaceHistory::camera(params.max_bounces);
    Float cam_min_pdf = std::numeric_limits<float>::max();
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

    // Evaluate camera-side vertex vr = v[len - 2] first so cam_hist and cam_min_pdf
    // propagate strictly camera-to-light down the specular chain to va.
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
                max(cw.dist - kRayEps, 0.0f))) {
          ok = false;
        };
        if (scene && bidir_scene_may_have_holdout(*scene)) {
          $if(ok) {
            maybe_suspend(cuts, "veach_caustic_q_holdout");
            $if(bidir_vertex_is_camera_holdout(
                    scene, surf_ctx, params, cw.cam_pos, cw.wi_from_cam,
                    cw.dist, vr.inst_id, vr.prim_id, vr.bary, cam_hist)) {
              ok = false;
            };
          };
        }
        $if(ok) {
          maybe_suspend(cuts, "veach_caustic_q_vr");
          const Float3 w_in_r = veach_dir_between(vr, verts.read(base + len - 3u));
          const Float3 w_to_cam = -cw.wi_from_cam;
          const auto mask_r = veach_cam_lobe_mask(surf_ctx, cam_hist, limits, Bool{true});
          Float3 fr_cos = make_float3(0.0f);
          UInt vr_lbl = UInt{shaders::closure::label_diffuse | shaders::closure::label_reflect};
          UInt vr_flag = 0u;
          Float vr_pdf = 0.0f;
          bidir_with_surface_svm_at(
              scene, surf_ctx, params, vr.p, vr.inst_id, vr.prim_id, vr.bary, w_in_r,
              [&](shaders::ShaderData &sd,
                  const shaders::ClosurePool &pool,
                  const shaders::TransformState &,
                  const shaders::TriangleVertices &,
                  const shaders::TriangleNormals &,
                  Bool) noexcept {
                vr_flag = sd.flag;
                const auto ev = bidir_bsdf_eval(
                    surf_ctx, sd, pool, w_to_cam, adjoint_importance,
                    UInt{shaders::shader_use_mis}, UInt{kInvalidId});
                veach_filter_bsdf_lobes(ev, mask_r, fr_cos, vr_lbl);
                vr_pdf = ev.pdf_w;
              });
          cam_hist = cam_hist.scatter(vr_lbl, vr_flag, limits);
          cam_min_pdf = select(cam_min_pdf, min(cam_min_pdf, vr_pdf), vr_pdf > 0.0f);
          const Float d2 = cw.dist * cw.dist;
          Q *= fr_cos * (cw.we_splat / d2);
          $if(is_zero_radiance(Q, scene && bidir_scene_may_have_ray_portal(*scene))) {
            ok = false;
          };
        };
      };
    };

    $if(ok) {
      Int i = cast<int>(len) - 3;
      $while((i >= a + 1) & ok) {
        maybe_suspend(cuts, "veach_caustic_q_spec");
        $if(cam_hist.terminate_on_next_surface() | cam_hist.terminate_after_transparent()) {
          ok = false;
        }
        $else {
          const auto vi = verts.read(base + cast<luisa::uint>(i));
          const Float3 w_in = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i - 1)));
          const Float3 w_out = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i + 1)));
          const auto mask_i = veach_cam_lobe_mask(surf_ctx, cam_hist, limits, Bool{i > 1});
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
                $if(!sp.valid | !veach_delta_lobe_allowed(sp.label, mask_i)) { ok = false; }
                $else {
                  cam_hist = cam_hist.scatter(sp.label, sd.flag, limits);
                  $if((cam_hist.bounce() > limits.maximum) |
                      (cam_hist.diffuse_bounce() > limits.maximum_diffuse) |
                      (cam_hist.glossy_bounce() > limits.maximum_glossy) |
                      (cam_hist.transmission_bounce() > limits.maximum_transmission)) {
                    ok = false;
                  };
                  Float lc = 1.0f;
                  $if(ok & (i == 1)) {
                    const auto sh = cam_hist.shader_state();
                    $if(!light_shader_visible(v0_meta.shader_flags, sh.visibility, sh.flag)) {
                      ok = false;
                    };
                    lc = bidir_apply_forward_light_contribution(
                        *scene, v0_meta.light_obj, sh.visibility, sh.flag);
                  };
                  Q *= sp.weight * sp.pdf_w * lc;
                };
              });
        };
        i -= 1;
      };
    };

    $if(ok) {
      maybe_suspend(cuts, "veach_caustic_q_va");
      $if(cam_hist.terminate_on_next_surface() | cam_hist.terminate_after_transparent()) {
        ok = false;
      }
      $else {
        const Float3 w_a = veach_dir_between(va, va_next);
        $if(a == 0) {
          $if(veach_is_infinite(va)) { ok = false; }
          $elif(veach_is_delta(va)) {
            Q *= bidir_eval_finite_vertex_emission(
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
              Q *= Le * cos0;
            };
          };
        }
        $else {
          const Float3 w_prev = veach_dir_between(va, verts.read(base + cast<luisa::uint>(a - 1)));
          const Float wo_ng = max(abs(dot(w_prev, va.ng)), 1.0e-8f);
          const auto mask_a = veach_cam_lobe_mask(surf_ctx, cam_hist, limits, Bool{a > 1});
          const Bool prev_cam_diff_a = cam_hist.diffuse_bounce() > 0u;
          BidirCausticsScope va_caustics{
              surf_ctx.kg,
              Bool{surf_ctx.options.reflective_caustics} | !prev_cam_diff_a,
              Bool{surf_ctx.options.refractive_caustics} | !prev_cam_diff_a};
          BidirSurfaceEvalInput eval_a{};
          eval_a.minimum_bsdf_pdf = cam_min_pdf;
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
                Float3 eff_a = make_float3(0.0f);
                UInt unused_lbl = 0u;
                veach_filter_bsdf_lobes(ev, mask_a, eff_a, unused_lbl);
                Q *= eff_a / wo_ng;
              },
              eval_a);
        };
      };
    };

    Q = sanitize_radiance(Q, scene && bidir_scene_may_have_ray_portal(*scene));
    $if(ok & !is_zero_radiance(Q, scene && bidir_scene_may_have_ray_portal(*scene))) { out_ok = true; };
  };
  return Q;
}

// Preserve the camera's aperture sample across pixel perturbations; orthographic
// pupils translate with the pixel plane in camera space.
[[nodiscard]] inline Var<BidirCameraRay> veach_perturbed_camera_ray(
    const Var<BidirCameraParams> &cam,
    Float2 cur_pix,
    UInt new_px,
    UInt new_py,
    Float2 new_sub_u,
    Float3 cur_pupil_world) noexcept {
  Float3 pupil_world = cur_pupil_world;
  $if(cam.is_ortho != 0u) {
    const UInt cur_px = min(cast<luisa::uint>(max(cur_pix.x, 0.0f)), max(cam.window_w, 1u) - 1u);
    const UInt cur_py = min(cast<luisa::uint>(max(cur_pix.y, 0.0f)), max(cam.window_h, 1u) - 1u);
    const Float2 cur_sub_u = make_float2(
        clamp(cur_pix.x - cast<float>(cur_px), 0.0f, 0.99999994f),
        clamp(cur_pix.y - cast<float>(cur_py), 0.0f, 0.99999994f));
    const auto to_p_cam = [&](UInt x, UInt y, Float2 su) noexcept -> Float3 {
      const UInt full_x = cam.window_x + x;
      const UInt full_y = cam.window_y + y;
      const Bool in_full = (full_x < cam.full_width) & (full_y < cam.full_height);
      const Float film_y = cast<float>(select(0u, cam.full_height - 1u - full_y, in_full));
      const Float raster_x = cast<float>(full_x) + su.x;
      const Float raster_y = film_y + (1.0f - su.y);
      return core::transform::perspective(
          cam.raster_to_cam, make_float3(raster_x, raster_y, 0.0f));
    };
    const Float3 cur_p_cam = to_p_cam(cur_px, cur_py, cur_sub_u);
    const Float3 new_p_cam = to_p_cam(new_px, new_py, new_sub_u);
    const Float3 pupil_offset = select(
        make_float3(0.0f),
        core::transform::point(cam.world_to_cam, cur_pupil_world) - cur_p_cam,
        cam.has_dof != 0u);
    pupil_world = core::transform::point(cam.cam_to_world, new_p_cam + pupil_offset);
  };
  return bidir_camera_ray_from_pupil(cam, new_px, new_py, new_sub_u, pupil_world);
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
    Float2 cur_pix,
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
    const auto cam_ray = veach_perturbed_camera_ray(cam, cur_pix, px, py, sub_u, cur_vcam.p);
    $if(cam_ray.valid) {
      Float3 ray_o = cam_ray.origin;
      Float3 ray_d = cam_ray.dir;
      UInt skip_inst = kInvalidId;
      UInt skip_prim = kInvalidId;
      const auto limits = bidir_state_limits(params, surf_ctx.options.surface_reflection_limit);
      SurfaceHistory cam_hist = SurfaceHistory::camera(params.max_bounces);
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
            scene, ray, skip_inst, skip_prim, cam_hist.traversal_visibility(),
            surf_ctx.options.residency);
        const auto fwd_rcvr = make_forward_receiver_context(
            has_mis_origin, mis_origin_p, mis_origin_ns,
            mis_origin_has_trans, mis_origin_obj,
            cam_hist.traversal_visibility(), vi_idx == (cast<int>(len) - 2))
            .with_history(cam_hist);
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
              vl.portal_seg_beta = make_float3(1.0f);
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
            vdist.portal_seg_beta = make_float3(1.0f);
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
              venv.portal_seg_beta = make_float3(1.0f);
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
          $if(holdout_term | ((vi_idx > 0) & cam_hist.terminate_on_next_surface()) |
              (((vi_idx > cast<int>(target_idx)) | (vi_idx > 0)) &
               cam_hist.terminate_after_transparent()) |
              veach_has_flag(vh, kFlagBssrdfEntryBsdfBranch)) {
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
                vh.incident_history = cam_hist.bits;
                veach_set_flag(vh, kVeachFlagFromCamera, true);
                prop_verts.write(prop_base + cast<luisa::uint>(vi_idx), vh);
                cam_hist = cam_hist.scatter(next_label, next_flag, limits);
                $if((cam_hist.bounce() > limits.maximum) |
                    (cam_hist.diffuse_bounce() > limits.maximum_diffuse) |
                    (cam_hist.glossy_bounce() > limits.maximum_glossy) |
                    (cam_hist.transmission_bounce() > limits.maximum_transmission)) {
                  ok = false;
                };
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
              vh.incident_history = cam_hist.bits;
              veach_set_flag(vh, kVeachFlagFromCamera, true);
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
    UInt base, Int endpoint, PathCoroutineCutPolicy cuts, const char *stage,
    scheduler::ReplayStages residency = {}) noexcept {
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
                                    target, vp.ng, inst, prim, infinite, 0xffu, residency);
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
  veach_clear_from_camera_prefix(prop_verts, prop_base, cast<luisa::uint>(a));
  prop_hdr.len = len;
  prop_hdr.pixel = new_pix;

  Bool trace_ok = false;
  veach_retrace_camera_chain(scene, surf_ctx, light_meta, params, cam, cur_verts, cur_base,
                             prop_verts, prop_base, len, cast<luisa::uint>(a),
                             cur_hdr.pixel, new_pix, trace_ok, cuts, path_transition::veach_lens_ray);
  $if(trace_ok) {
    const Bool vis_ok = veach_reconnect_prefix(
        scene, prop_verts, prop_base, a, cuts, path_transition::veach_lens_connect,
        surf_ctx.options.residency);
    $if(vis_ok) {
      Float3 S_unch = make_float3(1.0f);
      $if(a > 0) {
        S_unch = veach_eval_unchanged_spectrum(scene, surf_ctx, light_meta, params, cam,
                                               prop_verts, prop_base, len, a - 1, cast<int>(len), cuts);
      };
      const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
      $if(!is_zero_radiance(S_unch, allow_signed)) {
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
          maybe_suspend(cuts, "veach_lens_accept_ratio");
          const Float3 est_y = sanitize_radiance(S_unch * Q_y, allow_signed);
          const Float3 est_x = sanitize_radiance(S_unch * Q_x, allow_signed);
          const Float I_y = luminance(allow_signed ? abs(est_y) : est_y);
          const Float I_x = luminance(allow_signed ? abs(est_x) : est_x);
          $if((I_y > 0.0f) & (I_x > 0.0f)) {
            const auto pa_y = veach_analyze_path(prop_verts, prop_base, len);
            $if(pa_y.lens_a == a) {
              const auto px = veach_mutation_probs(cur_verts, cur_base, len, cfg);
              const auto py = veach_mutation_probs(pa_y, cfg);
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
  veach_clear_from_camera_prefix(prop_verts, prop_base, cast<luisa::uint>(a));
  prop_hdr.len = len;

  const auto va = cur_verts.read(cur_base + cast<luisa::uint>(a));
  const Float3 old_dir = veach_dir_between(va, cur_verts.read(cur_base + cast<luisa::uint>(a + 1)));
  Float3 ray_d = veach_perturb_direction(old_dir, cam, cfg, rng, cfg.veach_caustic_r1, cfg.veach_caustic_r2);
  Float3 ray_o = offset_ray_origin_dir(va.p, va.ng, ray_d);
  UInt skip_inst = va.inst_id;
  UInt skip_prim = va.prim_id;

  Bool ok = params.max_bounces > 0u;
  Int vi_idx = a + 1;
  $while((vi_idx <= cast<int>(len) - 2) & ok) {
    maybe_suspend(cuts, path_transition::veach_caustic_ray);
    const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
    const auto hit = bidir_trace_closest(
        scene, ray, skip_inst, skip_prim, 0xffu, surf_ctx.options.residency);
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
      Bool cam_clear = !bidir_analytic_light_occludes_camera(
          scene, light_meta, cw.cam_pos, cw.wi_from_cam,
          max(cw.dist - kRayEps, 0.0f));
      if (scene && bidir_scene_may_have_holdout(*scene)) {
        $if(cam_clear) {
          maybe_suspend(cuts, "veach_caustic_holdout");
          $if(bidir_vertex_is_camera_holdout(
                  scene, surf_ctx, params, cw.cam_pos, cw.wi_from_cam,
                  cw.dist, vr.inst_id, vr.prim_id, vr.bary,
                  SurfaceHistory::camera(params.max_bounces))) {
            cam_clear = false;
          };
        };
      }
      $if(cam_clear) {
        maybe_suspend(cuts, "veach_caustic_connect_vis");
        const Bool vis = bidir_test_visibility(
            scene, vr.p, vr.ng, vr.inst_id, vr.prim_id,
            cw.cam_pos, cam.cam_forward, kInvalidId, kInvalidId, false,
            UInt{scene::visibility_bit(scene::RayVisibility::camera)},
            surf_ctx.options.residency);
        $if(vis) {
          prop_hdr.pixel = cw.pixel;
          const Float3 S_unch = veach_eval_unchanged_spectrum(
              scene, surf_ctx, light_meta, params, cam, prop_verts, prop_base, len, a, cast<int>(len), cuts);
          const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
          $if(!is_zero_radiance(S_unch, allow_signed)) {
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
              maybe_suspend(cuts, "veach_caustic_accept_ratio");
              const Float3 est_y = sanitize_radiance(S_unch * Q_y, allow_signed);
              const Float3 est_x = sanitize_radiance(S_unch * Q_x, allow_signed);
              const Float I_y = luminance(allow_signed ? abs(est_y) : est_y);
              const Float I_x = luminance(allow_signed ? abs(est_x) : est_x);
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
      const auto limits = bidir_state_limits(params, surf_ctx.options.surface_reflection_limit);
      SurfaceHistory cam_hist = SurfaceHistory::camera(params.max_bounces);
      Float cam_min_pdf = std::numeric_limits<float>::max();
      Int i = cast<int>(len) - 2;
      $while((i > b) & ok) {
        maybe_suspend(cuts, "veach_multichain_q_step");
        $if(cam_hist.terminate_on_next_surface() | cam_hist.terminate_after_transparent()) {
          ok = false;
        }
        $else {
          const auto vi = verts.read(base + cast<luisa::uint>(i));
          const Float3 w_in = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i + 1)));
          const Float3 w_out = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i - 1)));
          const auto mask_i = veach_cam_lobe_mask(surf_ctx, cam_hist, limits, Bool{i > 1});
          BidirSurfaceEvalInput eval_i{};
          eval_i.minimum_bsdf_pdf = cam_min_pdf;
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
                  $if(!sp.valid | !veach_delta_lobe_allowed(sp.label, mask_i)) { ok = false; }
                  $else {
                    cam_hist = cam_hist.scatter(sp.label, sd.flag, limits);
                    $if((cam_hist.bounce() > limits.maximum) |
                        (cam_hist.diffuse_bounce() > limits.maximum_diffuse) |
                        (cam_hist.glossy_bounce() > limits.maximum_glossy) |
                        (cam_hist.transmission_bounce() > limits.maximum_transmission)) {
                      ok = false;
                    };
                    Float lc = 1.0f;
                    $if(ok & (i == 1)) {
                      const auto sh = cam_hist.shader_state();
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
                  Float3 eff_f = make_float3(0.0f);
                  UInt step_lbl = UInt{shaders::closure::label_diffuse | shaders::closure::label_reflect};
                  veach_filter_bsdf_lobes(ev, mask_i, eff_f, step_lbl);
                  $if(is_black(eff_f)) { ok = false; }
                  $else {
                    cam_hist = cam_hist.scatter(step_lbl, sd.flag, limits);
                    cam_min_pdf = select(
                        cam_min_pdf, min(cam_min_pdf, ev.pdf_w), ev.pdf_w > 0.0f);
                    $if((cam_hist.bounce() > limits.maximum) |
                        (cam_hist.diffuse_bounce() > limits.maximum_diffuse) |
                        (cam_hist.glossy_bounce() > limits.maximum_glossy) |
                        (cam_hist.transmission_bounce() > limits.maximum_transmission)) {
                      ok = false;
                    };
                    Q *= eff_f;
                  };
                };
              },
              eval_i);
          Q = sanitize_radiance(Q);
          $if(is_black(Q)) { ok = false; };
        };
        i -= 1;
      };

      Float3 Le_v0 = make_float3(0.0f);
      $if(ok & (b <= 1)) {
        maybe_suspend(cuts, "veach_mc_q_end");
        const auto v0 = verts.read(base + 0u);
        const auto v1 = verts.read(base + 1u);
        const Float3 w0 = veach_dir_between(v0, v1);
        Le_v0 = bidir_eval_vertex_emission(
            scene, light_meta, params, v0.prim_id, v0.light_dist_idx, v1.p,
            v0.ng, w0, veach_is_infinite(v0), veach_has_flag(v0, kFlagTwoSidedLight),
            nullptr, v0.inst_id);
      };

      $if(ok) {
        $if(b == 0) {
          const auto v0 = verts.read(base + 0u);
          const auto v1 = verts.read(base + 1u);
          const Float3 w0 = veach_dir_between(v0, v1);
          const Bool front_ok = veach_is_infinite(v0) | veach_has_flag(v0, kFlagTwoSidedLight) |
                                (dot(v0.ng, w0) > 1.0e-8f);
          $if(cam_hist.terminate_after_transparent() |
              (cam_hist.bounce() > limits.maximum) |
              !front_ok | veach_is_delta(v0)) { ok = false; }
          $else {
            $if(is_black(Le_v0)) { ok = false; }
            $else { Q *= Le_v0; };
          };
        }
        $else {
          $if(cam_hist.terminate_on_next_surface() | cam_hist.terminate_after_transparent()) {
            ok = false;
          };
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
            UInt vb_lbl = UInt{shaders::closure::label_diffuse | shaders::closure::label_reflect};
            UInt vb_flag = 0u;
            Float vb_pdf = 0.0f;
            const auto mask_b = veach_cam_lobe_mask(surf_ctx, cam_hist, limits, Bool{b > 1});
            BidirSurfaceEvalInput eval_b{};
            eval_b.minimum_bsdf_pdf = cam_min_pdf;
            maybe_suspend(cuts, "veach_mc_q_vb");
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, vb.p, vb.inst_id, vb.prim_id, vb.bary, w_to_cam,
                [&](shaders::ShaderData &sd,
                    const shaders::ClosurePool &pool,
                    const shaders::TransformState &,
                    const shaders::TriangleVertices &,
                    const shaders::TriangleNormals &,
                    Bool) noexcept {
                  vb_flag = sd.flag;
                  const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, b == 1);
                  const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, b == 1);
                  const auto ev = bidir_bsdf_eval(
                      surf_ctx, sd, pool, w_to_prev, physical_radiance, l_flags, l_obj);
                  veach_filter_bsdf_lobes(ev, mask_b, f_b_cos, vb_lbl);
                  vb_pdf = ev.pdf_w;
                },
                eval_b);
            cam_hist = cam_hist.scatter(vb_lbl, vb_flag, limits);
            cam_min_pdf = select(cam_min_pdf, min(cam_min_pdf, vb_pdf), vb_pdf > 0.0f);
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
                $if(cam_hist.terminate_on_next_surface() | cam_hist.terminate_after_transparent()) {
                  ok = false;
                }
                $else {
                  const Float3 w_pp = veach_dir_between(vp, verts.read(base + cast<luisa::uint>(b - 2)));
                  const Float wo_ng = max(abs(dot(w_pp, vp.ng)), 1.0e-8f);
                  const auto mask_p = veach_cam_lobe_mask(surf_ctx, cam_hist, limits, Bool{b > 2});
                  const Bool prev_cam_diff_p = cam_hist.diffuse_bounce() > 0u;
                  BidirCausticsScope vp_caustics{
                      surf_ctx.kg,
                      Bool{surf_ctx.options.reflective_caustics} | !prev_cam_diff_p,
                      Bool{surf_ctx.options.refractive_caustics} | !prev_cam_diff_p};
                  BidirSurfaceEvalInput eval_p{};
                  eval_p.minimum_bsdf_pdf = cam_min_pdf;
                  UInt vp_lbl = UInt{shaders::closure::label_diffuse | shaders::closure::label_reflect};
                  UInt vp_flag = 0u;
                  Float vp_pdf = 0.0f;
                  maybe_suspend(cuts, "veach_mc_q_vp");
                  bidir_with_surface_svm_at(
                      scene, surf_ctx, params, vp.p, vp.inst_id, vp.prim_id, vp.bary, w_pp,
                      [&](shaders::ShaderData &sd,
                          const shaders::ClosurePool &pool,
                          const shaders::TransformState &,
                          const shaders::TriangleVertices &,
                          const shaders::TriangleNormals &,
                          Bool) noexcept {
                        vp_flag = sd.flag;
                        const UInt l_flags = select(UInt{shaders::shader_use_mis}, v0_meta.shader_flags, b == 2);
                        const UInt l_obj = select(UInt{kInvalidId}, v0_meta.light_obj, b == 2);
                        const auto ev = bidir_bsdf_eval(
                            surf_ctx, sd, pool, -w_to_prev, adjoint_importance, l_flags, l_obj);
                        Float3 eff_p = make_float3(0.0f);
                        veach_filter_bsdf_lobes(ev, mask_p, eff_p, vp_lbl);
                        vp_pdf = ev.pdf_w;
                        conn_prev = eff_p / (wo_ng * d2);
                      },
                      eval_p);
                  cam_hist = cam_hist.scatter(vp_lbl, vp_flag, limits);
                  cam_min_pdf = select(cam_min_pdf, min(cam_min_pdf, vp_pdf), vp_pdf > 0.0f);
                  $if((cam_hist.bounce() > limits.maximum) |
                      (cam_hist.diffuse_bounce() > limits.maximum_diffuse) |
                      (cam_hist.glossy_bounce() > limits.maximum_glossy) |
                      (cam_hist.transmission_bounce() > limits.maximum_transmission)) {
                    ok = false;
                  };
                  $if(ok & (b > 2)) {
                    veach_validate_prefix_limits(
                        scene, surf_ctx, params, verts, base, v0_meta, limits,
                        b - 2, cam_hist, cam_min_pdf, ok, cuts);
                  };
                };
              };
              Q *= f_b_cos * conn_prev;
            };
          };
        };
      };

      Q = sanitize_radiance(Q, scene && bidir_scene_may_have_ray_portal(*scene));
      $if(ok & !is_zero_radiance(Q, scene && bidir_scene_may_have_ray_portal(*scene))) { out_ok = true; };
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
    veach_clear_from_camera_prefix(prop_verts, prop_base, cast<luisa::uint>(b));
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
      const auto cam_ray = veach_perturbed_camera_ray(cam, cur_hdr.pixel, px, py, sub_u, cur_vcam.p);
      $if(cam_ray.valid) {
        Float3 ray_o = cam_ray.origin;
        Float3 ray_d = cam_ray.dir;
        UInt skip_inst = kInvalidId;
        UInt skip_prim = kInvalidId;
        const auto limits = bidir_state_limits(params, surf_ctx.options.surface_reflection_limit);
        SurfaceHistory cam_hist = SurfaceHistory::camera(params.max_bounces);
        Float cam_min_pdf = std::numeric_limits<float>::max();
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
              scene, ray, skip_inst, skip_prim, cam_hist.traversal_visibility(),
              surf_ctx.options.residency);
          const auto fwd_rcvr = make_forward_receiver_context(
              has_mis_origin, mis_origin_p, mis_origin_ns,
              mis_origin_has_trans, mis_origin_obj,
              cam_hist.traversal_visibility(), vi_idx == (cast<int>(len) - 2))
              .with_history(cam_hist);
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
                vl.portal_seg_beta = make_float3(1.0f);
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
              vdist.portal_seg_beta = make_float3(1.0f);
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
                venv.portal_seg_beta = make_float3(1.0f);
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
            $if(holdout_term | ((vi_idx > 0) & cam_hist.terminate_on_next_surface()) |
                (((vi_idx > b) | (vi_idx > 0)) & cam_hist.terminate_after_transparent()) |
                veach_has_flag(vh, kFlagBssrdfEntryBsdfBranch)) {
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
                    vh.incident_history = cam_hist.bits;
                    veach_set_flag(vh, kVeachFlagFromCamera, true);
                    prop_verts.write(prop_base + cast<luisa::uint>(vi_idx), vh);
                    cam_hist = cam_hist.scatter(next_label, next_flag, limits);
                    $if((cam_hist.bounce() > limits.maximum) |
                        (cam_hist.diffuse_bounce() > limits.maximum_diffuse) |
                        (cam_hist.glossy_bounce() > limits.maximum_glossy) |
                        (cam_hist.transmission_bounce() > limits.maximum_transmission)) {
                      ok = false;
                    };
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
                  UInt mc_lbl = UInt{shaders::closure::label_diffuse | shaders::closure::label_reflect};
                  UInt mc_flag = 0u;
                  Float mc_pdf = 0.0f;
                  Bool mc_ok = false;
                  const auto mask_mc = veach_cam_lobe_mask(
                      surf_ctx, cam_hist, limits, Bool{vi_idx > 1});
                  BidirSurfaceEvalInput eval_mc{};
                  eval_mc.minimum_bsdf_pdf = cam_min_pdf;
                  bidir_with_surface_svm_at(
                      scene, surf_ctx, params, vh.p, vh.inst_id, vh.prim_id, vh.bary, -ray_d,
                      [&](shaders::ShaderData &sd,
                          const shaders::ClosurePool &pool,
                          const shaders::TransformState &,
                          const shaders::TriangleVertices &,
                          const shaders::TriangleNormals &,
                          Bool) noexcept {
                        mc_flag = sd.flag;
                        const auto ev = bidir_bsdf_eval(
                            surf_ctx, sd, pool, w_out, physical_radiance,
                            UInt{shaders::shader_use_mis}, UInt{kInvalidId});
                        Float3 eff_mc = make_float3(0.0f);
                        veach_filter_bsdf_lobes(ev, mask_mc, eff_mc, mc_lbl);
                        mc_pdf = ev.pdf_w;
                        mc_ok = !is_black(eff_mc) & (mc_pdf > 0.0f);
                      },
                      eval_mc);
                  $if(!mc_ok) {
                    ok = false;
                  }
                  $else {
                    has_mis_origin = true;
                    mis_origin_p = vh.p;
                    mis_origin_ns = vh.ns;
                    mis_origin_has_trans = veach_has_flag(vh, kFlagHasTransmission);
                    mis_origin_obj = bidir_instance_source_object(scene, hit.inst);
                    vh.incident_history = cam_hist.bits;
                    veach_set_flag(vh, kVeachFlagFromCamera, true);
                    prop_verts.write(prop_base + cast<luisa::uint>(vi_idx), vh);
                    cam_hist = cam_hist.scatter(mc_lbl, mc_flag, limits);
                    cam_min_pdf = select(cam_min_pdf, min(cam_min_pdf, mc_pdf), mc_pdf > 0.0f);
                    $if((cam_hist.bounce() > limits.maximum) |
                        (cam_hist.diffuse_bounce() > limits.maximum_diffuse) |
                        (cam_hist.glossy_bounce() > limits.maximum_glossy) |
                        (cam_hist.transmission_bounce() > limits.maximum_transmission)) {
                      ok = false;
                    };
                    ray_d = w_out;
                    ray_o = offset_ray_origin_dir(vh.p, vh.ng, ray_d);
                    skip_inst = hit.inst;
                    skip_prim = hit.prim;
                  };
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
                vh.incident_history = cam_hist.bits;
                veach_set_flag(vh, kVeachFlagFromCamera, true);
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
              scene, prop_verts, prop_base, b, cuts, path_transition::veach_multichain_connect,
              surf_ctx.options.residency);
          $if(vis_ok) {
            Float3 S_unch = make_float3(1.0f);
            $if(b > 0) {
              S_unch = veach_eval_unchanged_spectrum(
                  scene, surf_ctx, light_meta, params, cam, prop_verts, prop_base, len, b - 1, cast<int>(len), cuts);
            };
            const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
            $if(!is_zero_radiance(S_unch, allow_signed)) {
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
                maybe_suspend(cuts, "veach_mc_accept_ratio");
                const Float3 est_y = sanitize_radiance(S_unch * Q_y, allow_signed);
                const Float3 est_x = sanitize_radiance(S_unch * Q_x, allow_signed);
                const Float I_y = luminance(allow_signed ? abs(est_y) : est_y);
                const Float I_x = luminance(allow_signed ? abs(est_x) : est_x);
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
                               prop_verts, prop_base, len, ub, cur_hdr.pixel, new_pix, trace_ok, cuts, path_transition::veach_manifold_ray);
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
                vc.p, vc.ng, vc.inst_id, vc_prim1, false, 0xffu,
                surf_ctx.options.residency);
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
            const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
            $if(!is_zero_radiance(S_unch, allow_signed)) {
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
                maybe_suspend(cuts, "veach_mf_accept_ratio");
                const Float3 est_y = sanitize_radiance(S_unch * Q_y, allow_signed);
                const Float3 est_x = sanitize_radiance(S_unch * Q_x, allow_signed);
                const Float I_y = luminance(allow_signed ? abs(est_y) : est_y);
                const Float I_x = luminance(allow_signed ? abs(est_x) : est_x);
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
