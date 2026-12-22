#pragma once

#include "veach_mlt_manifold.h"

namespace psycles::luisa_backend::detail::bidir {

inline void veach_perturb_pixel_offset(
    const Var<BidirCameraParams> &cam,
    const contract::IntegratorConfig &cfg,
    PcgRngDsl &rng,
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
    const contract::IntegratorConfig &cfg,
    PcgRngDsl &rng,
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
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    UInt len,
    Int a,
    Bool &out_ok) noexcept {
  out_ok = false;
  Float3 Q = make_float3(1.0f);
  $if((a >= 0) & (a <= cast<int>(len) - 2)) {
    const auto vcam = verts.read(base + len - 1u);
    const auto vprev = verts.read(base + len - 2u);
    $if(bidir_camera_pdf_we_dir(cam, veach_dir_between(vcam, vprev)) > 0.0f) {
      Bool ok = true;
      Int i = cast<int>(len) - 2;
      $while((i > a) & ok) {
        const auto vi = verts.read(base + cast<luisa::uint>(i));
        const Float3 w_in = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i + 1)));
        const Float3 w_out = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i - 1)));
        bidir_with_surface_svm_at(
            scene, surf_ctx, params, vi.p, vi.inst_id, vi.prim_id, vi.bary, w_in,
            [&](cycles_svm::ShaderData &sd,
                const cycles_svm::ClosurePool &pool,
                const cycles_svm::TransformState &,
                const cycles_svm::TriangleVertices &,
                const cycles_svm::TriangleNormals &,
                Bool) noexcept {
              const auto sp = bidir_bsdf_eval_specular_existing(
                  surf_ctx, sd, pool, w_out, physical_radiance);
              $if(!sp.valid) { ok = false; }
              $else { Q *= sp.weight * sp.pdf_w; };
            });
        i -= 1;
      };

      $if(ok) {
        $if(a == 0) {
          const auto v0 = verts.read(base + 0u);
          const Float3 w0 = veach_dir_between(v0, verts.read(base + 1u));
          const Float3 Le = bidir_eval_vertex_emission(
              scene, light_meta, v0.prim_id, v0.light_dist_idx, v0.ng, w0,
              veach_is_infinite(v0), veach_has_flag(v0, kFlagTwoSidedLight));
          $if(is_black(Le)) { ok = false; }
          $else { Q *= Le; };
        }
        $else {
          const auto va = verts.read(base + cast<luisa::uint>(a));
          const auto vp = verts.read(base + cast<luisa::uint>(a - 1));
          const Float d2 = veach_dist2_between(va, vp);
          $if(!veach_is_infinite(vp) & (d2 <= 1.0e-12f)) {
            ok = false;
          }
          $else {
            const Float3 w_to_cam = veach_dir_between(va, verts.read(base + cast<luisa::uint>(a + 1)));
            const Float3 w_to_prev = veach_dir_between(va, vp);
            Float3 f_a_cos = make_float3(0.0f);
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, va.p, va.inst_id, va.prim_id, va.bary, w_to_cam,
                [&](cycles_svm::ShaderData &sd,
                    const cycles_svm::ClosurePool &pool,
                    const cycles_svm::TransformState &,
                    const cycles_svm::TriangleVertices &,
                    const cycles_svm::TriangleNormals &,
                    Bool) noexcept {
                  // physical_radiance already includes |dot(w_to_prev, ns_a)|!
                  f_a_cos = bidir_bsdf_eval(
                      surf_ctx, sd, pool, w_to_prev, physical_radiance).f_cos;
                });
            $if(is_black(f_a_cos)) { ok = false; }
            $else {
              Float3 conn_prev = make_float3(0.0f);
              $if(a == 1) {
                $if(veach_is_infinite(vp)) {
                  conn_prev = bidir_eval_vertex_emission(
                      scene, light_meta, vp.prim_id, vp.light_dist_idx, vp.ng, -w_to_prev,
                      Bool{true}, Bool{false});
                }
                $elif(veach_is_delta(vp)) {
                  const Float3 Le = bidir_eval_vertex_emission(
                      scene, light_meta, vp.prim_id, vp.light_dist_idx, vp.ng, -w_to_prev,
                      Bool{false}, Bool{false});
                  conn_prev = Le / d2;
                }
                $else {
                  const Float cos0 = select(max(0.0f, dot(vp.ng, -w_to_prev)),
                                            abs(dot(vp.ng, -w_to_prev)),
                                            veach_has_flag(vp, kFlagTwoSidedLight));
                  $if(cos0 <= 1.0e-8f) { ok = false; }
                  $else {
                    const Float3 Le = bidir_eval_vertex_emission(
                        scene, light_meta, vp.prim_id, vp.light_dist_idx, vp.ng, -w_to_prev,
                        Bool{false}, veach_has_flag(vp, kFlagTwoSidedLight));
                    conn_prev = Le * (cos0 / d2);
                  };
                };
              }
              $else {
                const Float3 w_pp = veach_dir_between(vp, verts.read(base + cast<luisa::uint>(a - 2)));
                const Float wo_ng = max(abs(dot(w_pp, vp.ng)), 1.0e-8f);
                bidir_with_surface_svm_at(
                    scene, surf_ctx, params, vp.p, vp.inst_id, vp.prim_id, vp.bary, w_pp,
                    [&](cycles_svm::ShaderData &sd,
                        const cycles_svm::ClosurePool &pool,
                        const cycles_svm::TransformState &,
                        const cycles_svm::TriangleVertices &,
                        const cycles_svm::TriangleNormals &,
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
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    UInt len,
    Int a,
    Bool &out_ok) noexcept {
  out_ok = false;
  Float3 Q = make_float3(1.0f);
  $if((len >= 4u) & (a >= 0) & (a <= cast<int>(len) - 3)) {
    Bool ok = true;
    const auto va = verts.read(base + cast<luisa::uint>(a));
    const Float3 w_a = veach_dir_between(va, verts.read(base + cast<luisa::uint>(a + 1)));

    $if(a == 0) {
      $if(veach_is_infinite(va)) { ok = false; }
      $elif(veach_is_delta(va)) {
        Q = bidir_eval_vertex_emission(
            scene, light_meta, va.prim_id, va.light_dist_idx, va.ng, w_a,
            Bool{false}, Bool{false});
      }
      $else {
        const Float cos0 = select(max(0.0f, dot(va.ng, w_a)), abs(dot(va.ng, w_a)),
                                  veach_has_flag(va, kFlagTwoSidedLight));
        $if(cos0 <= 1.0e-8f) { ok = false; }
        $else {
          const Float3 Le = bidir_eval_vertex_emission(
              scene, light_meta, va.prim_id, va.light_dist_idx, va.ng, w_a,
              Bool{false}, veach_has_flag(va, kFlagTwoSidedLight));
          Q = Le * cos0;
        };
      };
    }
    $else {
      const Float3 w_prev = veach_dir_between(va, verts.read(base + cast<luisa::uint>(a - 1)));
      const Float wo_ng = max(abs(dot(w_prev, va.ng)), 1.0e-8f);
      bidir_with_surface_svm_at(
          scene, surf_ctx, params, va.p, va.inst_id, va.prim_id, va.bary, w_prev,
          [&](cycles_svm::ShaderData &sd,
              const cycles_svm::ClosurePool &pool,
              const cycles_svm::TransformState &,
              const cycles_svm::TriangleVertices &,
              const cycles_svm::TriangleNormals &,
              Bool) noexcept {
            // adjoint_importance already includes |dot(w_a, ng_a)|!
            const auto ev = bidir_bsdf_eval(
                surf_ctx, sd, pool, w_a, adjoint_importance);
            Q = ev.f_cos / wo_ng;
          });
    };

    $if(ok & !is_black(Q)) {
      Int i = a + 1;
      $while((i <= cast<int>(len) - 3) & ok) {
        const auto vi = verts.read(base + cast<luisa::uint>(i));
        const Float3 w_in = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i - 1)));
        const Float3 w_out = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i + 1)));
        bidir_with_surface_svm_at(
            scene, surf_ctx, params, vi.p, vi.inst_id, vi.prim_id, vi.bary, w_in,
            [&](cycles_svm::ShaderData &sd,
                const cycles_svm::ClosurePool &pool,
                const cycles_svm::TransformState &,
                const cycles_svm::TriangleVertices &,
                const cycles_svm::TriangleNormals &,
                Bool) noexcept {
              const auto sp = bidir_bsdf_eval_specular_existing(
                  surf_ctx, sd, pool, w_out, adjoint_importance);
              $if(!sp.valid) { ok = false; }
              $else { Q *= sp.weight * sp.pdf_w; };
            });
        i += 1;
      };
    }
    $else {
      ok = false;
    };

    $if(ok) {
      const auto vr = verts.read(base + len - 2u);
      const auto cw = bidir_camera_sample_wi(cam, vr.p);
      $if(!cw.valid | (cw.dist <= 1.0e-5f)) { ok = false; }
      $else {
        const Float3 w_in_r = veach_dir_between(vr, verts.read(base + len - 3u));
        const Float3 w_to_cam = -cw.wi_from_cam;
        const Float wo_ng_r = max(abs(dot(w_in_r, vr.ng)), 1.0e-8f);
        Float3 fr_cos = make_float3(0.0f);
        bidir_with_surface_svm_at(
            scene, surf_ctx, params, vr.p, vr.inst_id, vr.prim_id, vr.bary, w_in_r,
            [&](cycles_svm::ShaderData &sd,
                const cycles_svm::ClosurePool &pool,
                const cycles_svm::TransformState &,
                const cycles_svm::TriangleVertices &,
                const cycles_svm::TriangleNormals &,
                Bool) noexcept {
              fr_cos = bidir_bsdf_eval(
                  surf_ctx, sd, pool, w_to_cam, adjoint_importance).f_cos;
            });
        const Float d2 = cw.dist * cw.dist;
        // adjoint_importance fr_cos already includes |cos_in_ns|/|cos_in_ng| * |cos_to_cam_ng|.
        Q *= fr_cos * (cw.we_splat / d2);
        (void)wo_ng_r;
      };
    };

    Q = sanitize_radiance(Q);
    $if(ok & !is_black(Q)) { out_ok = true; };
  };
  return Q;
}

// Re-trace camera specular chain E S* onto vertex `target_idx` (e.g., lens `a` or manifold `b`).
inline void veach_retrace_camera_chain(
    const std::shared_ptr<LuisaSceneData> &scene,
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
    Bool &out_ok) noexcept {
  out_ok = false;
  $if((new_pix.x >= 0.0f) & (new_pix.x < cast<float>(cam.window_w)) &
      (new_pix.y >= 0.0f) & (new_pix.y < cast<float>(cam.window_h))) {
    const UInt px = min(cast<luisa::uint>(new_pix.x), cam.window_w - 1u);
    const UInt py = min(cast<luisa::uint>(new_pix.y), cam.window_h - 1u);
    const Float2 sub_u = make_float2(
        clamp(new_pix.x - cast<float>(px), 0.0f, 0.99999994f),
        clamp(new_pix.y - cast<float>(py), 0.0f, 0.99999994f));
    const auto cam_ray = bidir_camera_generate_ray(cam, px, py, sub_u);
    $if(cam_ray.valid) {
      Float3 ray_o = cam_ray.origin;
      Float3 ray_d = cam_ray.dir;
      UInt skip_inst = kInvalidId;
      UInt skip_prim = kInvalidId;

      Var<VeachVertexGpu> vcam = cur_verts.read(cur_base + len - 1u);
      vcam.p = cam_ray.origin;
      prop_verts.write(prop_base + len - 1u, vcam);

      Bool ok = true;
      Int vi_idx = cast<int>(len) - 2;
      $while((vi_idx >= cast<int>(target_idx)) & ok) {
        const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
        const auto hit = bidir_trace_closest(scene, ray, skip_inst, skip_prim);
        const Float tri_t = select(kInfDist, hit->committed_ray_t, !hit->miss());
        const auto al_hit = bidir_intersect_analytic_area_light(
            scene, light_meta, ray_o, ray_d, tri_t);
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
            vl.packed_type_flags = pack_type_flags(kVertLight, kFlagEmissive);
            prop_verts.write(prop_base + 0u, vl);
          }
          $else {
            ok = false;
          };
          $break;
        };
        $if(!!hit->miss()) {
          $if((vi_idx == 0) & (target_idx == 0u) & Bool{light_meta.has_background}) {
            Var<VeachVertexGpu> venv{};
            venv.p = ray_o + ray_d * (light_meta.scene_radius * 2.0f);
            venv.ng = -ray_d;
            venv.ns = -ray_d;
            venv.inst_id = kInvalidId;
            venv.prim_id = kInvalidId;
            venv.light_dist_idx = 0u;
            venv.spec_eta = 1.0f;
            venv.packed_type_flags = pack_type_flags(kVertLight, kFlagInfiniteLight | kFlagEmissive);
            prop_verts.write(prop_base + 0u, venv);
          }
          $else {
            ok = false;
          };
          $break;
        };

        Bool is_d = false;
        Float eta = 1.0f;
        Var<VeachVertexGpu> vh = veach_vertex_from_hit(
            scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary,
            hit->committed_ray_t, is_d, eta);

        $if(vi_idx > cast<int>(target_idx)) {
          $if(!is_d) { ok = false; $break; };
          const auto cur_vi = cur_verts.read(cur_base + cast<luisa::uint>(vi_idx));
          const Bool want_tr = veach_is_spec_transmission(cur_vi);
          veach_set_flag(vh, kVeachFlagSpecTransmit, want_tr);

          // Sample matching specular branch across all closures.
          Bool branch_ok = false;
          Float3 next_d = make_float3(0.0f);
          bidir_with_surface_svm_at(
              scene, surf_ctx, params, vh.p, vh.inst_id, vh.prim_id, vh.bary, -ray_d,
              [&](cycles_svm::ShaderData &sd,
                  const cycles_svm::ClosurePool &pool,
                  const cycles_svm::TransformState &,
                  const cycles_svm::TriangleVertices &,
                  const cycles_svm::TriangleNormals &,
                  Bool) noexcept {
                const auto bs = bidir_bsdf_sample_specular_branch(
                    surf_ctx, sd, pool, want_tr, physical_radiance);
                $if(bs.valid) {
                  next_d = bs.wo;
                  vh.spec_eta = bs.eta;
                  branch_ok = true;
                };
              });
          $if(!branch_ok) { ok = false; $break; };
          prop_verts.write(prop_base + cast<luisa::uint>(vi_idx), vh);
          ray_d = next_d;
          ray_o = offset_ray_origin_dir(vh.p, vh.ng, ray_d);
          skip_inst = hit.inst;
          skip_prim = hit.prim;
        }
        $else {
          $if((target_idx > 0u) & is_d) { ok = false; $break; };
          $if((target_idx == 0u) & !veach_has_flag(vh, kFlagEmissive)) { ok = false; $break; };
          prop_verts.write(prop_base + target_idx, vh);
        };
        vi_idx -= 1;
      };
      out_ok = ok;
    };
  };
}

// 1. Lens Perturbation
inline Float veach_mutate_lens(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const contract::IntegratorConfig &cfg,
    const BufferVar<VeachVertexGpu> &cur_verts,
    UInt cur_base,
    const Var<VeachPathHeaderGpu> &cur_hdr,
    const BufferVar<VeachVertexGpu> &prop_verts,
    UInt prop_base,
    Var<VeachPathHeaderGpu> &prop_hdr,
    Int a,
    PcgRngDsl &rng) noexcept {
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
                             new_pix, trace_ok);
  $if(trace_ok) {
    Bool vis_ok = true;
    $if(a >= 1) {
      const auto vp = prop_verts.read(prop_base + cast<luisa::uint>(a - 1));
      const auto va = prop_verts.read(prop_base + cast<luisa::uint>(a));
      const Bool vp_inf = veach_is_infinite(vp);
      const Bool vp_analytic = (vp.prim_id != kInvalidId) & ((vp.prim_id & kAnalyticLightTag) != 0u);
      const Float3 vp_p = select(vp.p, va.p + safe_normalize(-vp.ng) * 100.0f, vp_inf);
      const UInt vp_inst = select(vp.inst_id, UInt{kInvalidId}, vp_inf | vp_analytic);
      const UInt vp_prim = select(vp.prim_id, UInt{kInvalidId}, vp_inf | vp_analytic);
      vis_ok = bidir_test_visibility(
          scene, va.p, va.ng, va.inst_id, va.prim_id,
          vp_p, vp.ng, vp_inst, vp_prim, vp_inf);
    };
    $if(vis_ok) {
      Float3 S_unch = make_float3(1.0f);
      $if(a > 0) {
        S_unch = veach_eval_unchanged_spectrum(scene, surf_ctx, light_meta, params, cam,
                                               prop_verts, prop_base, len, a - 1, cast<int>(len));
      };
      $if(!is_black(S_unch)) {
        Bool qy_ok = false, qx_ok = false;
        Float3 Q_y = make_float3(0.0f);
        Float3 Q_x = make_float3(0.0f);
        UInt pass = 0u;
        $while(pass < 2u) {
          Bool q_ok = false;
          const UInt q_base = select(cur_base, prop_base, pass == 0u);
          const Float3 q_val = veach_eval_lens_Q(
              scene, surf_ctx, light_meta, params, cam, prop_verts, q_base, len, a, q_ok);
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
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const contract::IntegratorConfig &cfg,
    const BufferVar<VeachVertexGpu> &cur_verts,
    UInt cur_base,
    const Var<VeachPathHeaderGpu> &cur_hdr,
    const BufferVar<VeachVertexGpu> &prop_verts,
    UInt prop_base,
    Var<VeachPathHeaderGpu> &prop_hdr,
    Int a,
    PcgRngDsl &rng) noexcept {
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
    const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
    const auto hit = bidir_trace_closest(scene, ray, skip_inst, skip_prim);
    $if(!!hit->miss()) { ok = false; $break; };

    Bool is_d = false;
    Float eta = 1.0f;
    Var<VeachVertexGpu> vh = veach_vertex_from_hit(
        scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary,
        hit->committed_ray_t, is_d, eta);

    $if(vi_idx < cast<int>(len) - 2) {
      $if(!is_d) { ok = false; $break; };
      const auto cur_vi = cur_verts.read(cur_base + cast<luisa::uint>(vi_idx));
      const Bool want_tr = veach_is_spec_transmission(cur_vi);
      veach_set_flag(vh, kVeachFlagSpecTransmit, want_tr);

      Bool branch_ok = false;
      Float3 next_d = make_float3(0.0f);
      bidir_with_surface_svm_at(
          scene, surf_ctx, params, vh.p, vh.inst_id, vh.prim_id, vh.bary, -ray_d,
          [&](cycles_svm::ShaderData &sd,
              const cycles_svm::ClosurePool &pool,
              const cycles_svm::TransformState &,
              const cycles_svm::TriangleVertices &,
              const cycles_svm::TriangleNormals &,
              Bool) noexcept {
                const auto bs = bidir_bsdf_sample_specular_branch(
                    surf_ctx, sd, pool, want_tr, adjoint_importance);
                $if(bs.valid) {
                  next_d = bs.wo;
                  vh.spec_eta = bs.eta;
                  branch_ok = true;
                };
          });
      $if(!branch_ok) { ok = false; $break; };
      prop_verts.write(prop_base + cast<luisa::uint>(vi_idx), vh);
      ray_d = next_d;
      ray_o = offset_ray_origin_dir(vh.p, vh.ng, ray_d);
      skip_inst = hit.inst;
      skip_prim = hit.prim;
    }
    $else {
      $if(is_d) { ok = false; $break; };
      prop_verts.write(prop_base + cast<luisa::uint>(vi_idx), vh);
    };
    vi_idx += 1;
  };

  $if(ok) {
    const auto vr = prop_verts.read(prop_base + len - 2u);
    const auto cw = bidir_camera_sample_wi(cam, vr.p);
    $if(cw.valid & (cw.dist > 1.0e-5f)) {
      const Bool vis = bidir_test_visibility(
          scene, vr.p, vr.ng, vr.inst_id, vr.prim_id,
          cw.cam_pos, cam.cam_forward, kInvalidId, kInvalidId, false);
      $if(vis) {
        prop_hdr.pixel = cw.pixel;
        const Float3 S_unch = veach_eval_unchanged_spectrum(
            scene, surf_ctx, light_meta, params, cam, prop_verts, prop_base, len, a, cast<int>(len));
        $if(!is_black(S_unch)) {
          Bool qy_ok = false, qx_ok = false;
          Float3 Q_y = make_float3(0.0f);
          Float3 Q_x = make_float3(0.0f);
          UInt pass = 0u;
          $while(pass < 2u) {
            Bool q_ok = false;
            const UInt q_base = select(cur_base, prop_base, pass == 0u);
            const Float3 q_val = veach_eval_caustic_Q(
                scene, surf_ctx, light_meta, params, cam, prop_verts, q_base, len, a, q_ok);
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
  return acc;
}

// 3. Multi-Chain Perturbation Q evaluator: E S_1^+ D_1 S_2^+ ... v[b] -> v[b-1].
[[nodiscard]] inline Float3 veach_eval_multichain_Q(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    UInt len,
    Int b,
    Bool &out_ok) noexcept {
  out_ok = false;
  Float3 Q = make_float3(1.0f);
  $if((b >= 0) & (b <= cast<int>(len) - 3)) {
    const auto vcam = verts.read(base + len - 1u);
    const auto vprev = verts.read(base + len - 2u);
    $if(bidir_camera_pdf_we_dir(cam, veach_dir_between(vcam, vprev)) > 0.0f) {
      Bool ok = true;
      Int i = cast<int>(len) - 2;
      $while((i > b) & ok) {
        const auto vi = verts.read(base + cast<luisa::uint>(i));
        const Float3 w_in = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i + 1)));
        const Float3 w_out = veach_dir_between(vi, verts.read(base + cast<luisa::uint>(i - 1)));
        bidir_with_surface_svm_at(
            scene, surf_ctx, params, vi.p, vi.inst_id, vi.prim_id, vi.bary, w_in,
            [&](cycles_svm::ShaderData &sd,
                const cycles_svm::ClosurePool &pool,
                const cycles_svm::TransformState &,
                const cycles_svm::TriangleVertices &,
                const cycles_svm::TriangleNormals &,
                Bool) noexcept {
              $if(veach_is_delta(vi)) {
                const auto sp = bidir_bsdf_eval_specular_existing(
                    surf_ctx, sd, pool, w_out, physical_radiance);
                $if(!sp.valid) { ok = false; }
                $else { Q *= sp.weight * sp.pdf_w; };
              }
              $else {
                const auto ev = bidir_bsdf_eval(
                    surf_ctx, sd, pool, w_out, physical_radiance);
                $if(is_black(ev.f_cos)) { ok = false; }
                $else { Q *= ev.f_cos; };
              };
            });
        Q = sanitize_radiance(Q);
        $if(is_black(Q)) { ok = false; };
        i -= 1;
      };

      $if(ok) {
        $if(b == 0) {
          const auto v0 = verts.read(base + 0u);
          const Float3 w0 = veach_dir_between(v0, verts.read(base + 1u));
          const Bool front_ok = veach_is_infinite(v0) | veach_has_flag(v0, kFlagTwoSidedLight) |
                                (dot(v0.ng, w0) > 1.0e-8f);
          $if(!front_ok | veach_is_delta(v0)) { ok = false; }
          $else {
            const Float3 Le = bidir_eval_vertex_emission(
                scene, light_meta, v0.prim_id, v0.light_dist_idx, v0.ng, w0,
                veach_is_infinite(v0), veach_has_flag(v0, kFlagTwoSidedLight));
            $if(is_black(Le)) { ok = false; }
            $else { Q *= Le; };
          };
        }
        $else {
          const auto vb = verts.read(base + cast<luisa::uint>(b));
          const auto vp = verts.read(base + cast<luisa::uint>(b - 1));
          const Float d2 = veach_dist2_between(vb, vp);
          $if(!veach_is_infinite(vp) & (d2 <= 1.0e-12f)) {
            ok = false;
          }
          $else {
            const Float3 w_to_cam = veach_dir_between(vb, verts.read(base + cast<luisa::uint>(b + 1)));
            const Float3 w_to_prev = veach_dir_between(vb, vp);
            Float3 f_b_cos = make_float3(0.0f);
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, vb.p, vb.inst_id, vb.prim_id, vb.bary, w_to_cam,
                [&](cycles_svm::ShaderData &sd,
                    const cycles_svm::ClosurePool &pool,
                    const cycles_svm::TransformState &,
                    const cycles_svm::TriangleVertices &,
                    const cycles_svm::TriangleNormals &,
                    Bool) noexcept {
                  f_b_cos = bidir_bsdf_eval(
                      surf_ctx, sd, pool, w_to_prev, physical_radiance).f_cos;
                });
            $if(is_black(f_b_cos)) { ok = false; }
            $else {
              Float3 conn_prev = make_float3(0.0f);
              $if(b == 1) {
                $if(veach_is_infinite(vp)) {
                  conn_prev = bidir_eval_vertex_emission(
                      scene, light_meta, vp.prim_id, vp.light_dist_idx, vp.ng, -w_to_prev,
                      Bool{true}, Bool{false});
                }
                $elif(veach_is_delta(vp)) {
                  conn_prev = bidir_eval_vertex_emission(
                      scene, light_meta, vp.prim_id, vp.light_dist_idx, vp.ng, -w_to_prev,
                      Bool{false}, Bool{false}) / d2;
                }
                $else {
                  const Float cos0 = select(max(0.0f, dot(vp.ng, -w_to_prev)),
                                            abs(dot(vp.ng, -w_to_prev)),
                                            veach_has_flag(vp, kFlagTwoSidedLight));
                  $if(cos0 <= 1.0e-8f) { ok = false; }
                  $else {
                    conn_prev = bidir_eval_vertex_emission(
                        scene, light_meta, vp.prim_id, vp.light_dist_idx, vp.ng, -w_to_prev,
                        Bool{false}, veach_has_flag(vp, kFlagTwoSidedLight)) * (cos0 / d2);
                  };
                };
              }
              $else {
                const Float3 w_pp = veach_dir_between(vp, verts.read(base + cast<luisa::uint>(b - 2)));
                const Float wo_ng = max(abs(dot(w_pp, vp.ng)), 1.0e-8f);
                bidir_with_surface_svm_at(
                    scene, surf_ctx, params, vp.p, vp.inst_id, vp.prim_id, vp.bary, w_pp,
                    [&](cycles_svm::ShaderData &sd,
                        const cycles_svm::ClosurePool &pool,
                        const cycles_svm::TransformState &,
                        const cycles_svm::TriangleVertices &,
                        const cycles_svm::TriangleNormals &,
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
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const contract::IntegratorConfig &cfg,
    const BufferVar<VeachVertexGpu> &cur_verts,
    UInt cur_base,
    const Var<VeachPathHeaderGpu> &cur_hdr,
    const BufferVar<VeachVertexGpu> &prop_verts,
    UInt prop_base,
    Var<VeachPathHeaderGpu> &prop_hdr,
    Int b,
    PcgRngDsl &rng) noexcept {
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
      const auto cam_ray = bidir_camera_generate_ray(cam, px, py, sub_u);
      $if(cam_ray.valid) {
        Float3 ray_o = cam_ray.origin;
        Float3 ray_d = cam_ray.dir;
        UInt skip_inst = kInvalidId;
        UInt skip_prim = kInvalidId;

        Var<VeachVertexGpu> vcam = cur_verts.read(cur_base + len - 1u);
        vcam.p = cam_ray.origin;
        prop_verts.write(prop_base + len - 1u, vcam);

        Bool ok = true;
        Int vi_idx = cast<int>(len) - 2;
        $while((vi_idx >= b) & ok) {
          const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
          const auto hit = bidir_trace_closest(scene, ray, skip_inst, skip_prim);
          const Float tri_t = select(kInfDist, hit->committed_ray_t, !hit->miss());
          const auto al_hit = bidir_intersect_analytic_area_light(
              scene, light_meta, ray_o, ray_d, tri_t);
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
              vl.packed_type_flags = pack_type_flags(kVertLight, kFlagEmissive);
              prop_verts.write(prop_base + 0u, vl);
            }
            $else {
              ok = false;
            };
            $break;
          };
          $if(!!hit->miss()) {
            $if((vi_idx == 0) & (b == 0) & Bool{light_meta.has_background}) {
              Var<VeachVertexGpu> venv{};
              venv.p = ray_o + ray_d * (light_meta.scene_radius * 2.0f);
              venv.ng = -ray_d;
              venv.ns = -ray_d;
              venv.inst_id = kInvalidId;
              venv.prim_id = kInvalidId;
              venv.light_dist_idx = 0u;
              venv.spec_eta = 1.0f;
              venv.packed_type_flags = pack_type_flags(kVertLight, kFlagInfiniteLight | kFlagEmissive);
              prop_verts.write(prop_base + 0u, venv);
            }
            $else {
              ok = false;
            };
            $break;
          };

          Bool is_d = false;
          Float eta = 1.0f;
          Var<VeachVertexGpu> vh = veach_vertex_from_hit(
              scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary,
              hit->committed_ray_t, is_d, eta);

          $if(vi_idx > b) {
            const auto cur_vi = cur_verts.read(cur_base + cast<luisa::uint>(vi_idx));
            $if(veach_is_delta(cur_vi)) {
              $if(!is_d) { ok = false; $break; };
              const Bool want_tr = veach_is_spec_transmission(cur_vi);
              veach_set_flag(vh, kVeachFlagSpecTransmit, want_tr);
              Bool branch_ok = false;
              Float3 next_d = make_float3(0.0f);
              bidir_with_surface_svm_at(
                  scene, surf_ctx, params, vh.p, vh.inst_id, vh.prim_id, vh.bary, -ray_d,
                  [&](cycles_svm::ShaderData &sd,
                      const cycles_svm::ClosurePool &pool,
                      const cycles_svm::TransformState &,
                      const cycles_svm::TriangleVertices &,
                      const cycles_svm::TriangleNormals &,
                      Bool) noexcept {
                    const auto bs = bidir_bsdf_sample_specular_branch(
                        surf_ctx, sd, pool, want_tr, physical_radiance);
                    $if(bs.valid) {
                      next_d = bs.wo;
                      vh.spec_eta = bs.eta;
                      branch_ok = true;
                    };
                  });
              $if(!branch_ok) { ok = false; $break; };
              prop_verts.write(prop_base + cast<luisa::uint>(vi_idx), vh);
              ray_d = next_d;
              ray_o = offset_ray_origin_dir(vh.p, vh.ng, ray_d);
              skip_inst = hit.inst;
              skip_prim = hit.prim;
            }
            $else {
              $if(is_d) { ok = false; $break; };
              const Float3 old_out = veach_dir_between(
                  cur_vi, cur_verts.read(cur_base + cast<luisa::uint>(vi_idx - 1)));
              const Float3 w_out = veach_perturb_direction(
                  old_out, cam, cfg, rng, cfg.veach_lens_r1, cfg.veach_lens_r2);
              prop_verts.write(prop_base + cast<luisa::uint>(vi_idx), vh);
              ray_d = w_out;
              ray_o = offset_ray_origin_dir(vh.p, vh.ng, ray_d);
              skip_inst = hit.inst;
              skip_prim = hit.prim;
            };
          }
          $else {
            $if((b > 0) & is_d) { ok = false; $break; };
            $if((b == 0) & !veach_has_flag(vh, kFlagEmissive)) { ok = false; $break; };
            prop_verts.write(prop_base + cast<luisa::uint>(b), vh);
          };
          vi_idx -= 1;
        };

        $if(ok) {
          Bool vis_ok = true;
          $if(b >= 1) {
            const auto vp = prop_verts.read(prop_base + cast<luisa::uint>(b - 1));
            const auto vb = prop_verts.read(prop_base + cast<luisa::uint>(b));
            const Bool vp_inf = veach_is_infinite(vp);
            const Bool vp_analytic = (vp.prim_id != kInvalidId) & ((vp.prim_id & kAnalyticLightTag) != 0u);
            const Float3 vp_p = select(vp.p, vb.p + safe_normalize(-vp.ng) * 100.0f, vp_inf);
            const UInt vp_inst = select(vp.inst_id, UInt{kInvalidId}, vp_inf | vp_analytic);
            const UInt vp_prim = select(vp.prim_id, UInt{kInvalidId}, vp_inf | vp_analytic);
            vis_ok = bidir_test_visibility(
                scene, vb.p, vb.ng, vb.inst_id, vb.prim_id,
                vp_p, vp.ng, vp_inst, vp_prim, vp_inf);
          };
          $if(vis_ok) {
            Float3 S_unch = make_float3(1.0f);
            $if(b > 0) {
              S_unch = veach_eval_unchanged_spectrum(
                  scene, surf_ctx, light_meta, params, cam, prop_verts, prop_base, len, b - 1, cast<int>(len));
            };
            $if(!is_black(S_unch)) {
              Bool qy_ok = false, qx_ok = false;
              Float3 Q_y = make_float3(0.0f);
              Float3 Q_x = make_float3(0.0f);
              UInt pass = 0u;
              $while(pass < 2u) {
                Bool q_ok = false;
                const UInt q_base = select(cur_base, prop_base, pass == 0u);
                const Float3 q_val = veach_eval_multichain_Q(
                    scene, surf_ctx, light_meta, params, cam, prop_verts, q_base, len, b, q_ok);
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
                    const auto py = veach_mutation_probs(prop_verts, prop_base, len, cfg);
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
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const contract::IntegratorConfig &cfg,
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
    PcgRngDsl &rng) noexcept {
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
                               prop_verts, prop_base, len, ub, new_pix, trace_ok);
    $if(trace_ok) {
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
              max_iters, conv_tol, step_scale, Bool{true}, verify_tol, fwd_ok);

      $if(fwd_ok) {
        UInt j = 1u;
        $while(j <= um) {
          prop_verts.write(prop_base + uc + j, work_buf.read(work_base + j));
          j += 1u;
        };

        // 3. Verify anchor edge visibility (v[c], v[c+1])
        const auto vc = prop_verts.read(prop_base + uc);
        const auto vc1 = prop_verts.read(prop_base + uc + 1u);
        const Bool vis_ca = bidir_test_visibility(
            scene, vc.p, vc.ng, vc.inst_id, vc.prim_id,
            vc1.p, vc1.ng, vc1.inst_id, vc1.prim_id, false);
        $if(vis_ca) {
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
                  max_iters, conv_tol, step_scale, Bool{false}, verify_tol, rev_ok);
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
            Float3 S_unch = make_float3(1.0f);
            $if(c > 0) {
              S_unch = veach_eval_unchanged_spectrum(scene, surf_ctx, light_meta, params, cam,
                                                     prop_verts, prop_base, len, c, cast<int>(len));
            };
            $if(!is_black(S_unch)) {
              Bool qy_ok = false, qx_ok = false;
              Float3 Q_y = make_float3(0.0f);
              Float3 Q_x = make_float3(0.0f);
              UInt pass = 0u;
              $while(pass < 2u) {
                Bool q_ok = false;
                const UInt q_base = select(cur_base, prop_base, pass == 0u);
                const Float3 q_val = mf_eval_Q(
                    scene, surf_ctx, light_meta, params, cam,
                    prop_verts, q_base, work_buf, work_base, len, uc, ub, q_ok);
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
  b.prim_id = v.prim_id;
  b.light_dist_idx = v.light_dist_idx;
  b.packed_type_flags = v.packed_type_flags;
  return b;
}

// Exact full-path strategy evaluation C_full(s_add) matching rrender_ref:919-1578 (no RR).
[[nodiscard]] inline Float3 veach_eval_full_C_mid(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    UInt len,
    UInt s_add,
    Bool &out_pdf_pos) noexcept {
  out_pdf_pos = false;
  Float3 result = make_float3(0.0f);
  const Int ilen = cast<int>(len);
  $if((len >= 2u) & veach_bidir_split_allowed_full(len, s_add)) {
    const UInt t_add = len - s_add;
    const auto v0 = verts.read(base + 0u);
    Bool ok = veach_has_flag(v0, kFlagEmissive);

    // 1. Direct camera walk hit on v[0]: s_add == 0
    $if(s_add == 0u) {
      $if(ok & !veach_is_delta(v0)) {
        const auto vcam = verts.read(base + len - 1u);
        ok = bidir_camera_pdf_we_dir(cam, veach_dir_between(vcam, verts.read(base + len - 2u))) > 0.0f;
        Float3 beta_C = make_float3(1.0f);
        Int i = ilen - 2;
        $while((i >= 1) & ok) {
          const UInt ui = cast<luisa::uint>(i);
          const auto vi = verts.read(base + ui);
          const Float3 w_cam = veach_dir_between(vi, verts.read(base + ui + 1u));
          const Float3 w_light = veach_dir_between(vi, verts.read(base + ui - 1u));
          bidir_with_surface_svm_at(
              scene, surf_ctx, params, vi.p, vi.inst_id, vi.prim_id, vi.bary, w_cam,
              [&](cycles_svm::ShaderData &sd,
                  const cycles_svm::ClosurePool &pool,
                  const cycles_svm::TransformState &,
                  const cycles_svm::TriangleVertices &,
                  const cycles_svm::TriangleNormals &,
                  Bool) noexcept {
                $if(veach_is_delta(vi)) {
                  const auto sp = bidir_bsdf_eval_specular_existing(
                      surf_ctx, sd, pool, w_light, physical_radiance);
                  $if(!sp.valid | (sp.pdf_w <= 1.0e-12f)) { ok = false; }
                  $else { beta_C *= sp.weight; };
                }
                $else {
                  const auto ev = bidir_bsdf_eval(
                      surf_ctx, sd, pool, w_light, physical_radiance);
                  $if((ev.pdf_w <= 1.0e-12f) | is_black(ev.f_cos)) { ok = false; }
                  $else { beta_C *= ev.f_cos / ev.pdf_w; };
                };
              });
          beta_C = sanitize_radiance(beta_C);
          $if(is_black(beta_C)) { ok = false; };
          i -= 1;
        };

        $if(ok) {
          const Float3 w0 = veach_dir_between(v0, verts.read(base + 1u));
          const Float3 Le = bidir_eval_vertex_emission(
              scene, light_meta, v0.prim_id, v0.light_dist_idx, v0.ng, w0,
              veach_is_infinite(v0), veach_has_flag(v0, kFlagTwoSidedLight));
          result = sanitize_radiance(beta_C * Le);
          out_pdf_pos = !is_black(result);
        };
      };
    }
    // 2. General case with connection between i_L = s_add - 1 and i_C = s_add
    $else {
      const Int i_L = cast<int>(s_add) - 1;
      const Int i_C = cast<int>(s_add);

      $if(ok) {
        $if(s_add == 1u) {
          const auto v1 = verts.read(base + 1u);
          ok = (unpack_type(v1.packed_type_flags) == kVertSurface) & !veach_is_delta(v1);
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

      // Light-side walk beta_L up to i_L (s_add >= 2)
      Float3 beta_L = make_float3(1.0f);
      $if(ok & (s_add >= 2u)) {
        const Float3 w0 = veach_dir_between(v0, verts.read(base + 1u));
        const auto lp = bidir_light_pdf_le(scene, light_meta, veach_to_bidir_light(v0), w0);
        $if((lp.pdf_pos <= 1.0e-18f) | (lp.pdf_dir <= 1.0e-18f)) {
          ok = false;
        }
        $else {
          $if(veach_is_infinite(v0)) {
            const Float3 Le = bidir_eval_vertex_emission(
                scene, light_meta, v0.prim_id, v0.light_dist_idx, v0.ng, w0,
                Bool{true}, Bool{false});
            beta_L = Le / (lp.pdf_pos * lp.pdf_dir);
          }
          $elif(veach_is_delta(v0)) {
            const Float3 Le = bidir_eval_vertex_emission(
                scene, light_meta, v0.prim_id, v0.light_dist_idx, v0.ng, w0,
                Bool{false}, Bool{false});
            beta_L = Le / (lp.pdf_pos * lp.pdf_dir);
          }
          $else {
            const Float cos0 = select(max(0.0f, dot(v0.ng, w0)), abs(dot(v0.ng, w0)),
                                      veach_has_flag(v0, kFlagTwoSidedLight));
            $if(cos0 <= 1.0e-8f) { ok = false; }
            $else {
              const Float3 Le = bidir_eval_vertex_emission(
                  scene, light_meta, v0.prim_id, v0.light_dist_idx, v0.ng, w0,
                  Bool{false}, veach_has_flag(v0, kFlagTwoSidedLight));
              beta_L = Le * (cos0 / (lp.pdf_pos * lp.pdf_dir));
            };
          };
          beta_L = sanitize_radiance(beta_L);
          $if(is_black(beta_L)) { ok = false; };
        };
        Int i = 1;
        $while((i < i_L) & ok) {
          const UInt ui = cast<luisa::uint>(i);
          const auto vi = verts.read(base + ui);
          const Float3 w_light = veach_dir_between(vi, verts.read(base + ui - 1u));
          const Float3 w_cam = veach_dir_between(vi, verts.read(base + ui + 1u));
          bidir_with_surface_svm_at(
              scene, surf_ctx, params, vi.p, vi.inst_id, vi.prim_id, vi.bary, w_light,
              [&](cycles_svm::ShaderData &sd,
                  const cycles_svm::ClosurePool &pool,
                  const cycles_svm::TransformState &,
                  const cycles_svm::TriangleVertices &,
                  const cycles_svm::TriangleNormals &,
                  Bool) noexcept {
                $if(veach_is_delta(vi)) {
                  const auto sp = bidir_bsdf_eval_specular_existing(
                      surf_ctx, sd, pool, w_cam, adjoint_importance);
                  $if(!sp.valid | (sp.pdf_w <= 1.0e-12f)) { ok = false; }
                  $else { beta_L *= sp.weight; };
                }
                $else {
                  const auto ev = bidir_bsdf_eval(
                      surf_ctx, sd, pool, w_cam, adjoint_importance);
                  $if((ev.pdf_w <= 1.0e-12f) | is_black(ev.f_cos)) { ok = false; }
                  $else { beta_L *= ev.f_cos / ev.pdf_w; };
                };
              });
          beta_L = sanitize_radiance(beta_L);
          $if(is_black(beta_L)) { ok = false; };
          i += 1;
        };
      };

      // Camera-side walk beta_C down to i_C (t_add >= 2)
      Float3 beta_C = make_float3(1.0f);
      $if(ok & (t_add >= 2u)) {
        const auto vcam = verts.read(base + len - 1u);
        $if(bidir_camera_pdf_we_dir(cam, veach_dir_between(vcam, verts.read(base + len - 2u))) <= 0.0f) {
          ok = false;
        };
        Int i = ilen - 2;
        $while((i > i_C) & ok) {
          const UInt ui = cast<luisa::uint>(i);
          const auto vi = verts.read(base + ui);
          const Float3 w_cam = veach_dir_between(vi, verts.read(base + ui + 1u));
          const Float3 w_light = veach_dir_between(vi, verts.read(base + ui - 1u));
          bidir_with_surface_svm_at(
              scene, surf_ctx, params, vi.p, vi.inst_id, vi.prim_id, vi.bary, w_cam,
              [&](cycles_svm::ShaderData &sd,
                  const cycles_svm::ClosurePool &pool,
                  const cycles_svm::TransformState &,
                  const cycles_svm::TriangleVertices &,
                  const cycles_svm::TriangleNormals &,
                  Bool) noexcept {
                $if(veach_is_delta(vi)) {
                  const auto sp = bidir_bsdf_eval_specular_existing(
                      surf_ctx, sd, pool, w_light, physical_radiance);
                  $if(!sp.valid | (sp.pdf_w <= 1.0e-12f)) { ok = false; }
                  $else { beta_C *= sp.weight; };
                }
                $else {
                  const auto ev = bidir_bsdf_eval(
                      surf_ctx, sd, pool, w_light, physical_radiance);
                  $if((ev.pdf_w <= 1.0e-12f) | is_black(ev.f_cos)) { ok = false; }
                  $else { beta_C *= ev.f_cos / ev.pdf_w; };
                };
              });
          beta_C = sanitize_radiance(beta_C);
          $if(is_black(beta_C)) { ok = false; };
          i -= 1;
        };
      };

      // Connection across (i_L, i_C)
      $if(ok) {
        $if(s_add == 1u) {
          const auto v1 = verts.read(base + 1u);
          const Float3 w_1_0 = veach_dir_between(v1, v0);
          const Float3 w_1_2 = veach_dir_between(v1, verts.read(base + 2u));
          const Float d2 = veach_dist2_between(v1, v0);
          const auto lp = bidir_light_pdf_le(scene, light_meta, veach_to_bidir_light(v0), -w_1_0);
          Float3 Le_over_pdf = make_float3(0.0f);
          Bool l_ok = false;
          $if(veach_is_infinite(v0)) {
            $if(lp.pdf_dir > 1.0e-12f) {
              Le_over_pdf = bidir_eval_vertex_emission(
                  scene, light_meta, v0.prim_id, v0.light_dist_idx, v0.ng, -w_1_0,
                  Bool{true}, Bool{false}) / lp.pdf_dir;
              l_ok = !is_black(Le_over_pdf);
            };
          }
          $elif(veach_is_delta(v0)) {
            $if((lp.pdf_pos > 1.0e-12f) & (d2 > 1.0e-12f)) {
              Le_over_pdf = bidir_eval_vertex_emission(
                  scene, light_meta, v0.prim_id, v0.light_dist_idx, v0.ng, -w_1_0,
                  Bool{false}, Bool{false}) / (d2 * lp.pdf_pos);
              l_ok = !is_black(Le_over_pdf);
            };
          }
          $else {
            const Float cos0 = select(max(0.0f, dot(v0.ng, -w_1_0)), abs(dot(v0.ng, -w_1_0)),
                                      veach_has_flag(v0, kFlagTwoSidedLight));
            $if((cos0 > 1.0e-8f) & (d2 > 1.0e-12f) & (lp.pdf_pos > 1.0e-18f)) {
              const Float pdf_solid = lp.pdf_pos * d2 / cos0;
              $if(pdf_solid > 1.0e-12f) {
                Le_over_pdf = bidir_eval_vertex_emission(
                    scene, light_meta, v0.prim_id, v0.light_dist_idx, v0.ng, -w_1_0,
                    Bool{false}, veach_has_flag(v0, kFlagTwoSidedLight)) / pdf_solid;
                l_ok = !is_black(Le_over_pdf);
              };
            };
          };
          $if(l_ok) {
            Float3 f_z_cos = make_float3(0.0f);
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, v1.p, v1.inst_id, v1.prim_id, v1.bary, w_1_2,
                [&](cycles_svm::ShaderData &sd,
                    const cycles_svm::ClosurePool &pool,
                    const cycles_svm::TransformState &,
                    const cycles_svm::TriangleVertices &,
                    const cycles_svm::TriangleNormals &,
                    Bool) noexcept {
                  f_z_cos = bidir_bsdf_eval(surf_ctx, sd, pool, w_1_0, physical_radiance).f_cos;
                });
            result = sanitize_radiance(Le_over_pdf * f_z_cos * beta_C);
            out_pdf_pos = !is_black(result);
          };
        }
        $elif(t_add == 1u) {
          const auto qs = verts.read(base + len - 2u);
          const auto cw = bidir_camera_sample_wi(cam, qs.p);
          $if(cw.valid & (cw.dist > 1.0e-5f)) {
            const Float3 w_light_q = veach_dir_between(qs, verts.read(base + len - 3u));
            const Float3 wi_to_cam = -cw.wi_from_cam;
            Float3 f_y_cos = make_float3(0.0f);
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, qs.p, qs.inst_id, qs.prim_id, qs.bary, w_light_q,
                [&](cycles_svm::ShaderData &sd,
                    const cycles_svm::ClosurePool &pool,
                    const cycles_svm::TransformState &,
                    const cycles_svm::TriangleVertices &,
                    const cycles_svm::TriangleNormals &,
                    Bool) noexcept {
                  f_y_cos = bidir_bsdf_eval(surf_ctx, sd, pool, wi_to_cam, adjoint_importance).f_cos;
                });
            const Float d2 = cw.dist * cw.dist;
            result = sanitize_radiance(beta_L * f_y_cos * (cw.we_splat / d2));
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
            const Float3 dir_L_C = veach_dir_between(qs, pt);
            const Float3 dir_C_L = -dir_L_C;
            const Float3 w_L_prev = veach_dir_between(qs, verts.read(base + uL - 1u));
            const Float3 w_C_prev = veach_dir_between(pt, verts.read(base + uC + 1u));
            Float3 f_L_cos = make_float3(0.0f);
            Float3 f_C_cos = make_float3(0.0f);
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, qs.p, qs.inst_id, qs.prim_id, qs.bary, w_L_prev,
                [&](cycles_svm::ShaderData &sd,
                    const cycles_svm::ClosurePool &pool,
                    const cycles_svm::TransformState &,
                    const cycles_svm::TriangleVertices &,
                    const cycles_svm::TriangleNormals &,
                    Bool) noexcept {
                  f_L_cos = bidir_bsdf_eval(surf_ctx, sd, pool, dir_L_C, adjoint_importance).f_cos;
                });
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, pt.p, pt.inst_id, pt.prim_id, pt.bary, w_C_prev,
                [&](cycles_svm::ShaderData &sd,
                    const cycles_svm::ClosurePool &pool,
                    const cycles_svm::TransformState &,
                    const cycles_svm::TriangleVertices &,
                    const cycles_svm::TriangleNormals &,
                    Bool) noexcept {
                  f_C_cos = bidir_bsdf_eval(surf_ctx, sd, pool, dir_C_L, physical_radiance).f_cos;
                });
            result = sanitize_radiance(beta_L * f_L_cos * f_C_cos * beta_C / d2);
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
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<VeachVertexGpu> &verts,
    UInt base,
    UInt len,
    UInt target_s,
    Float3 &out_color_for_target) noexcept {
  out_color_for_target = make_float3(0.0f);
  Float R = 0.0f;
  $if(len >= 2u) {
    const UInt num_splits = select(len, UInt{1u}, len == 2u);
    const Float p_split = 1.0f / cast<float>(num_splits);
    Float inv_R_sum = 0.0f;
    UInt pos_count = 0u;
    UInt sp = 0u;
    $while(sp < len) {
      $if(veach_bidir_split_allowed_full(len, sp)) {
        Bool pdf_pos = false;
        const Float3 C_s = veach_eval_full_C_mid(
            scene, surf_ctx, light_meta, params, cam, verts, base, len, sp, pdf_pos);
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
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const contract::IntegratorConfig &cfg,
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
    PcgRngDsl &rng) noexcept {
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

    // 1. Generate light subpath if s_add >= 2.
    $if(s_add >= 2u) {
      const UInt nl = bidir_generate_light_subpath(
          scene, surf_ctx, light_meta, params, s_add, bidir_light, bidir_base, rng, true);
      $if(nl < s_add) { ok = false; }
      $else {
        UInt k = 0u;
        $while(k < s_add) {
          prop_verts.write(prop_base + k, veach_from_bidir(bidir_light.read(bidir_base + k)));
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
      const UInt nc = bidir_generate_camera_subpath(
          scene, surf_ctx, light_meta, params, cam, cam_px, cam_py, sub_u,
          t_add, bidir_cam, bidir_base, rng, true);
      $if(nc < t_add) { ok = false; }
      $else {
        UInt k = 0u;
        $while(k < t_add) {
          prop_verts.write(prop_base + new_len - 1u - k,
                           veach_from_bidir(bidir_cam.read(bidir_base + k)));
          k += 1u;
        };
      };
    };

    // 3. Special endpoints (s_add==0, NEE s_add==1, camera splat t_add==1) & connection visibility.
    $if(ok) {
      $if(s_add == 0u) {
        const auto v0_p = prop_verts.read(prop_base + 0u);
        $if(!veach_has_flag(v0_p, kFlagEmissive) | veach_is_delta(v0_p)) {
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
          const auto li = bidir_light_sample_li(scene, light_meta, v1_p.p, rng.next_float(), rng.next_float2());
          $if(!li.valid | (li.pdf_solid <= 0.0f) | is_black(li.Le)) {
            ok = false;
          }
          $else {
            const UInt prim1 = select(li.light_prim, UInt{kInvalidId}, (li.light_prim & kAnalyticLightTag) != 0u);
            const Bool vis = bidir_test_visibility(
                scene, v1_p.p, v1_p.ng, v1_p.inst_id, v1_p.prim_id,
                li.light_p, li.light_ng, kInvalidId, prim1, li.is_infinite);
            $if(!vis) { ok = false; }
            $else {
              UInt lflags = kFlagEmissive;
              $if(li.is_delta) { lflags |= kFlagDelta; };
              $if(li.is_infinite) { lflags |= kFlagInfiniteLight; };
              $if(li.two_sided) { lflags |= kFlagTwoSidedLight; };
              Var<VeachVertexGpu> v0{};
              v0.p = li.light_p;
              v0.ng = li.light_ng;
              v0.ns = li.light_ng;
              v0.inst_id = kInvalidId;
              v0.prim_id = li.light_prim;
              v0.light_dist_idx = li.shader_id;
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
        $if((unpack_type(qs.packed_type_flags) != kVertSurface) | veach_is_delta(qs)) {
          ok = false;
        }
        $else {
          const auto cw = bidir_camera_sample_wi(cam, qs.p);
          $if(!cw.valid | (cw.dist <= 1.0e-5f)) { ok = false; }
          $else {
            const Bool vis = bidir_test_visibility(
                scene, qs.p, qs.ng, qs.inst_id, qs.prim_id,
                cw.cam_pos, cam.cam_forward, kInvalidId, kInvalidId, false);
            $if(!vis) { ok = false; }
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
      prop_hdr.len = new_len;
      Float3 C_y = make_float3(0.0f);
      Float R_y = 0.0f;
      Float R_x = 0.0f;
      UInt pass = 0u;
      $while(pass < 2u) {
        const UInt r_base = select(cur_base, prop_base, pass == 0u);
        const UInt r_len = select(cur_len, new_len, pass == 0u);
        const UInt r_target = select(UInt{kInvalidId}, s_add, pass == 0u);
        Float3 C_tmp = make_float3(0.0f);
        const Float R_tmp = veach_eval_full_R_gen(
            scene, surf_ctx, light_meta, params, cam, prop_verts, r_base, r_len,
            r_target, C_tmp);
        $if(pass == 0u) {
          R_y = R_tmp;
          C_y = C_tmp;
          $if((R_y <= 0.0f) | is_black(C_y)) { $break; };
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

// Helper: build a full Veach path from BDPT subpaths using reservoir sampling over all (s, t) strategies.
inline void veach_sample_bdpt_path(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    UInt max_depth,
    UInt max_verts,
    const BufferVar<BidirVertexGpu> &cam_verts,
    const BufferVar<BidirVertexGpu> &light_verts,
    UInt bidir_base,
    const BufferVar<VeachVertexGpu> &out_verts,
    UInt out_base,
    Var<VeachPathHeaderGpu> &out_hdr,
    Float &out_total_w,
    PcgRngDsl &rng) noexcept {
  out_total_w = 0.0f;
  out_hdr.len = 0u;
  out_hdr.lum = 0.0f;
  out_hdr.radiance = make_float3(0.0f);

  const Float ux = rng.next_float();
  const Float uy = rng.next_float();
  const Float fx = ux * cast<float>(cam.window_w);
  const Float fy = uy * cast<float>(cam.window_h);
  const UInt cam_px = min(cast<luisa::uint>(fx), cam.window_w - 1u);
  const UInt cam_py = min(cast<luisa::uint>(fy), cam.window_h - 1u);
  const Float2 sub_u = make_float2(
      clamp(fx - cast<float>(cam_px), 0.0f, 0.99999994f),
      clamp(fy - cast<float>(cam_py), 0.0f, 0.99999994f));

  const UInt n_cam = bidir_generate_camera_subpath(
      scene, surf_ctx, light_meta, params, cam, cam_px, cam_py, sub_u,
      max_verts, cam_verts, bidir_base, rng);
  const UInt n_light = bidir_generate_light_subpath(
      scene, surf_ctx, light_meta, params,
      max_verts, light_verts, bidir_base, rng);

  UInt t = 1u;
  $while(t <= n_cam) {
    UInt s = 0u;
    $while(s <= n_light) {
      const UInt total_len = s + t;
      $if((total_len >= 2u) & (total_len <= max_depth + 2u) & (total_len <= kVeachMaxVerts) &
          !((s == 1u) & (t == 1u))) {
        const auto cr = bidir_connect(
            scene, surf_ctx, light_meta, params, cam,
            light_verts, bidir_base, cam_verts, bidir_base, s, t, Bool{false}, rng);
        Float3 contrib = select(cr.L, select(make_float3(0.0f), cr.splat_L, cr.is_splat), t == 1u);
        contrib = sanitize_radiance(contrib);
        const Float w = max(0.0f, luminance(contrib));
        $if((w > 0.0f) & !isnan(w) & !isinf(w)) {
          out_total_w += w;
          $if(rng.next_float() * out_total_w < w) {
            out_hdr.len = total_len;
            out_hdr.radiance = contrib;
            out_hdr.lum = w;
            $if(t == 1u) {
              out_hdr.pixel = cr.splat_pixel;
              // Write light vertices 0..s-1 and camera vertex at s.
              UInt k = 0u;
              $while(k < s) {
                out_verts.write(out_base + k, veach_from_bidir(light_verts.read(bidir_base + k)));
                k += 1u;
              };
              Var<VeachVertexGpu> vc{};
              vc.p = cam.cam_pos;
              vc.ng = cam.cam_forward;
              vc.ns = cam.cam_forward;
              vc.inst_id = kInvalidId;
              vc.prim_id = kInvalidId;
              vc.packed_type_flags = pack_type_flags(kVertCamera, 0u);
              out_verts.write(out_base + s, vc);
            }
            $else {
              out_hdr.pixel = make_float2(fx, fy);
              // Write light vertices 0..s-1, then camera vertices t-1..0 reversed.
              $if(s == 1u) {
                out_verts.write(out_base + 0u, veach_from_bidir(cr.sampled_v0));
              }
              $else {
                UInt k = 0u;
                $while(k < s) {
                  out_verts.write(out_base + k, veach_from_bidir(light_verts.read(bidir_base + k)));
                  k += 1u;
                };
              };
              UInt k = 0u;
              $while(k < t) {
                out_verts.write(out_base + s + k, veach_from_bidir(cam_verts.read(bidir_base + t - 1u - k)));
                k += 1u;
              };
            };
          };
        };
      };
      s += 1u;
    };
    t += 1u;
  };
}

} // namespace psycles::luisa_backend::detail::bidir
