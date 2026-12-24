#pragma once

#include "veach_mlt_types.h"

namespace psycles::luisa_backend::detail::bidir {

// Unbiased direct-lighting pass covering ALL paths of length len == 2 (directly visible emitters/sky)
// and len == 3 (1-bounce NEE + 1-bounce BSDF emitter hit with balance-heuristic MIS).
// Pairs cleanly with indirect-only Veach MLT (len >= 4) for an exact partition of path space.
inline Float3 veach_trace_direct_sample(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    UInt px,
    UInt py,
    UInt max_depth,
    bool may_have_emissive_mesh,
    PcgRngDsl &rng) noexcept {
  Float3 L = make_float3(0.0f);
  const auto cam_ray = bidir_camera_generate_ray(cam, px, py, rng.next_float2());
  $if(cam_ray.valid) {
    const Float3 ray_o = cam_ray.origin;
    const Float3 ray_d = cam_ray.dir;
    const auto ray0 = make_ray(ray_o, ray_d, 0.0f, kInfDist);
    const auto hit0 = bidir_trace_closest(scene, ray0, UInt{kInvalidId}, UInt{kInvalidId});
    const Float tri_t0 = select(kInfDist, hit0->committed_ray_t, !hit0->miss());
    const auto al_hit0 = bidir_intersect_analytic_area_light(
        scene, light_meta, ray_o, ray_d, tri_t0);

    $if(al_hit0.valid) {
      L += sanitize_radiance(al_hit0.Le);
    }
    $elif(!!hit0->miss()) {
      if (light_meta.has_background) {
        L += sanitize_radiance(bidir_eval_env_radiance(scene, light_meta, ray_d));
      }
    }
    $else {
      const Float hit_t0 = hit0->committed_ray_t;
      const Float3 hit_p0 = ray_o + ray_d * hit_t0;
      const UInt inst0 = hit0.inst;
      const UInt prim0 = hit0.prim;
      const Float2 bary0 = hit0.bary;

      Float3 next_o = make_float3(0.0f);
      Float3 next_d = make_float3(0.0f);
      Float3 next_beta = make_float3(0.0f);
      Float next_pdf = 0.0f;
      Bool next_is_delta = false;
      Bool do_bsdf_cont = false;

      bidir_with_ray_hit_svm(
          scene, surf_ctx, params, ray0, inst0, prim0, bary0, hit_t0,
          [&](cycles_svm::ShaderData &sd,
              const cycles_svm::ClosurePool &pool,
              const cycles_svm::TransformState &transforms,
              const cycles_svm::TriangleVertices &verts,
              const cycles_svm::TriangleNormals &norms,
              Bool backfacing) noexcept {
            const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
            // len == 2: directly visible emissive surface
            const Float3 em0 = bidir_shader_emission_radiance(sd);
            $if(!is_black(em0)) {
              L += sanitize_radiance(em0);
            };

            $if(max_depth >= 1u) {
              // len == 3 (s == 1, t == 2): NEE direct lighting with MIS
              if (light_meta.light_dist_count > 0u) {
                $if(bidir_pool_has_connectable_bsdf(pool)) {
                  const Float u_l = rng.next_float();
                  const Float2 u_2d = rng.next_float2();
                  const auto li = bidir_light_sample_li(scene, light_meta, hit_p0, u_l, u_2d);
                  $if(li.valid & (li.pdf_solid > 0.0f)) {
                    const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, li.wi, physical_radiance);
                    $if(!is_black(ev.f_cos)) {
                      const UInt prim1 = select(li.light_prim, UInt{kInvalidId}, (li.light_prim & kAnalyticLightTag) != 0u);
                      const Bool vis = bidir_test_visibility(
                          scene, hit_p0, dg.ng, inst0, prim0,
                          li.light_p, li.light_ng, kInvalidId, prim1, li.is_infinite);
                      $if(vis) {
                        const Float mis_w = select(
                            li.pdf_solid / max(li.pdf_solid + ev.pdf_w, 1.0e-12f),
                            1.0f, li.is_delta);
                        L += sanitize_radiance(ev.f_cos * li.Le * (mis_w / li.pdf_solid));
                      };
                    };
                  };
                };
              }

              // len == 3 (s == 0, t == 3): BSDF sample to check direct emitter/sky hit
              const auto bs = bidir_bsdf_sample(
                  surf_ctx, sd, pool, rng.next_float3(), physical_radiance);
              $if(bs.valid & (bs.pdf_w > 0.0f) & is_finite3(bs.weight) & !is_black(bs.weight)) {
                next_d = bs.wo;
                next_o = offset_ray_origin_dir(hit_p0, dg.ng, next_d);
                next_beta = bs.weight;
                next_pdf = bs.pdf_w;
                next_is_delta = bs.is_delta;
                do_bsdf_cont = true;
              };
            };
          });

      $if(do_bsdf_cont) {
        const auto ray1 = make_ray(next_o, next_d, 0.0f, kInfDist);
        const auto hit1 = bidir_trace_closest(scene, ray1, inst0, prim0);
        const Float tri_t1 = select(kInfDist, hit1->committed_ray_t, !hit1->miss());
        const auto al_hit1 = bidir_intersect_analytic_area_light(
            scene, light_meta, next_o, next_d, tri_t1);
        $if(al_hit1.valid) {
          Float mis_w = 1.0f;
          $if(!next_is_delta) {
            const Float cos_l = max(abs(dot(al_hit1.ng, -next_d)), 1.0e-6f);
            const Float l_pdf_w = al_hit1.pdf_pos * (al_hit1.t * al_hit1.t) / cos_l;
            mis_w = next_pdf / max(next_pdf + l_pdf_w, 1.0e-12f);
          };
          L += sanitize_radiance(next_beta * al_hit1.Le * mis_w);
        }
        $elif(!!hit1->miss()) {
          if (light_meta.has_background) {
            const Float3 env_L = bidir_eval_env_radiance(scene, light_meta, next_d);
            Float mis_w = 1.0f;
            $if(!next_is_delta & (light_meta.has_env_in_dist != 0u)) {
              const Float l_pdf = std::max(light_meta.light_selection_pdf, 0.0f) * kInv4Pi;
              mis_w = next_pdf / max(next_pdf + l_pdf, 1.0e-12f);
            };
            L += sanitize_radiance(next_beta * env_L * mis_w);
          }
        }
        $else {
          if (may_have_emissive_mesh) {
            const Float hit_t1 = hit1->committed_ray_t;
            bidir_with_ray_hit_svm(
                scene, surf_ctx, params, ray1, hit1.inst, hit1.prim, hit1.bary, hit_t1,
                [&](cycles_svm::ShaderData &sd,
                    const cycles_svm::ClosurePool &,
                    const cycles_svm::TransformState &transforms,
                    const cycles_svm::TriangleVertices &verts,
                    const cycles_svm::TriangleNormals &norms,
                    Bool backfacing) noexcept {
                  const Float3 em1 = bidir_shader_emission_radiance(sd);
                  $if(!is_black(em1)) {
                    const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                    Float mis_w = 1.0f;
                    $if(!next_is_delta & (light_meta.triangle_area_pdf > 0.0f)) {
                      const Float cos_l = max(abs(dot(dg.ng, -next_d)), 1.0e-6f);
                      const Float l_pdf_w = light_meta.triangle_area_pdf * (hit_t1 * hit_t1) / cos_l;
                      mis_w = next_pdf / max(next_pdf + l_pdf_w, 1.0e-12f);
                    };
                    L += sanitize_radiance(next_beta * em1 * mis_w);
                  };
                });
          }
        };
      };
    };
  };
  return sanitize_radiance(L);
}

// Stack-local zero-SVM MIS weight for fast fused-2-SVM Veach MLT bootstrap.
[[nodiscard]] inline Float veach_boot_mis_weight_local(
    const BidirLightMeta &light_meta,
    const ArrayVar<BidirVertexGpu, kMaxSubpathVerts> &light_verts,
    const ArrayVar<BidirVertexGpu, kMaxSubpathVerts> &cam_verts,
    const Var<BidirVertexGpu> &sampled_end,
    UInt s,
    UInt t,
    Float pt_rev,
    Float pt_minus_rev,
    Float qs_rev,
    Float qs_minus_rev,
    Bool pt_delta,
    Bool qs_delta) noexcept {
  Float weight = 1.0f;
  $if(s + t > 2u) {
    const Var<BidirVertexGpu> pt = cam_verts[t - 1u];
    const Bool unguided_env_s0 =
        (s == 0u) & has_flag(pt, kFlagInfiniteLight) &
        (pt.prim_id == kInvalidId) & Bool{light_meta.has_env_in_dist == 0u};
    $if(!unguided_env_s0) {
      Float sum_ri = 0.0f;
      {
        Float ri = 1.0f;
        Int i = cast<int>(t) - 1;
        $while(i > 0) {
          const UInt ui = cast<luisa::uint>(i);
          const auto vi = cam_verts[ui];
          const Float fi = vi.pdf_fwd;
          const Float r_i = select(select(vi.pdf_rev, pt_minus_rev, (t >= 2u) & (ui == t - 2u)),
                                   pt_rev, ui == t - 1u);
          const Bool di = select(has_flag(vi, kFlagDelta), pt_delta, ui == t - 1u);
          ri *= bidir_remap0(r_i) / bidir_remap0(fi);
          const auto vp = cam_verts[ui - 1u];
          const Bool dp = select(has_flag(vp, kFlagDelta), pt_delta, ui - 1u == t - 1u);
          const Bool prev_forbids = (i > 1) & dp;
          $if(!di & !prev_forbids) {
            $if(isinf(ri) | isnan(ri) | (ri > 1.0e18f)) {
              sum_ri = 1.0e20f;
              $break;
            };
            sum_ri += ri;
          };
          i -= 1;
        };
      }
      $if(sum_ri < 1.0e19f) {
        Float ri = 1.0f;
        Int i = cast<int>(s) - 1;
        $while(i >= 0) {
          const UInt ui = cast<luisa::uint>(i);
          Var<BidirVertexGpu> vi{};
          $if((s == 1u) & (ui == 0u)) { vi = sampled_end; }
          $else { vi = light_verts[ui]; };
          const Float fi = vi.pdf_fwd;
          const Float r_i = select(select(vi.pdf_rev, qs_minus_rev, (s >= 2u) & (ui == s - 2u)),
                                   qs_rev, ui == s - 1u);
          const Bool di = select(has_flag(vi, kFlagDelta), qs_delta, ui == s - 1u);
          ri *= bidir_remap0(r_i) / bidir_remap0(fi);
          Bool forbid = di;
          $if(i > 0) {
            const auto vp = light_verts[ui - 1u];
            const Bool dp = has_flag(vp, kFlagDelta);
            forbid = di | ((i - 1 > 0) & dp);
          };
          $if(!forbid) {
            $if(isinf(ri) | isnan(ri) | (ri > 1.0e18f)) {
              sum_ri = 1.0e20f;
              $break;
            };
            sum_ri += ri;
          };
          i -= 1;
        };
      };
      weight = select(0.0f, 1.0f / (1.0f + sum_ri),
                      !isnan(sum_ri) & !isinf(sum_ri) & (sum_ri < 1.0e19f));
    };
  };
  return weight;
}

// Fast stack-local fused-2-SVM BDPT bootstrap sampler restricted to paths of length >= min_len.
inline void veach_sample_bdpt_path_local(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    UInt min_len,
    UInt max_depth,
    UInt max_verts,
    const BufferVar<VeachVertexGpu> &out_verts,
    UInt out_base,
    Var<VeachPathHeaderGpu> &out_hdr,
    Float &out_total_w,
    PcgRngDsl &rng) noexcept {
  out_total_w = 0.0f;
  out_hdr.len = 0u;
  out_hdr.lum = 0.0f;
  out_hdr.radiance = make_float3(0.0f);

  const Float fx = rng.next_float() * cast<float>(cam.window_w);
  const Float fy = rng.next_float() * cast<float>(cam.window_h);
  const UInt cam_px = min(cast<luisa::uint>(fx), cam.window_w - 1u);
  const UInt cam_py = min(cast<luisa::uint>(fy), cam.window_h - 1u);
  const Float2 sub_u = make_float2(
      clamp(fx - cast<float>(cam_px), 0.0f, 0.99999994f),
      clamp(fy - cast<float>(cam_py), 0.0f, 0.99999994f));

  ArrayVar<BidirVertexGpu, kMaxSubpathVerts> cam_verts;
  ArrayVar<BidirVertexGpu, kMaxSubpathVerts> light_verts;

  // 1. Camera subpath walk
  UInt cam_cnt = 0u;
  const auto cam_ray = bidir_camera_generate_ray(cam, cam_px, cam_py, sub_u);
  $if(cam_ray.valid & (max_verts > 0u)) {
    Var<BidirVertexGpu> v0{};
    v0.p = cam_ray.origin;
    v0.ng = cam.cam_forward;
    v0.ns = cam.cam_forward;
    v0.wo = make_float3(0.0f);
    v0.beta = make_float3(1.0f);
    v0.pdf_fwd = 1.0f;
    v0.pdf_rev = 0.0f;
    v0.spec_eta = 1.0f;
    v0.inst_id = kInvalidId;
    v0.prim_id = kInvalidId;
    v0.light_dist_idx = kInvalidId;
    v0.packed_type_flags = pack_type_flags(kVertCamera, 0u);
    cam_verts[0u] = v0;
    cam_cnt = 1u;

    Float3 ray_o = cam_ray.origin;
    Float3 ray_d = cam_ray.dir;
    Float3 beta = make_float3(1.0f);
    Float pdf_fwd = cam_ray.pdf_we_dir;
    UInt skip_inst = kInvalidId;
    UInt skip_prim = kInvalidId;

    UInt cur_idx = 1u;
    $while(cur_idx < max_verts) {
      const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
      const auto hit = bidir_trace_closest(scene, ray, skip_inst, skip_prim);
      const Float tri_t = select(kInfDist, hit->committed_ray_t, !hit->miss());
      const auto al_hit = bidir_intersect_analytic_area_light(
          scene, light_meta, ray_o, ray_d, tri_t);
      Var<BidirVertexGpu> prev = cam_verts[cur_idx - 1u];

      $if(al_hit.valid) {
        Var<BidirVertexGpu> vl{};
        vl.p = al_hit.hit_p;
        vl.ng = al_hit.ng;
        vl.ns = al_hit.ng;
        vl.wo = -ray_d;
        vl.beta = beta;
        const Float3 d_prev = vl.p - prev.p;
        const Float d2 = max(dot(d_prev, d_prev), 1.0e-12f);
        const Float cos_here = abs(dot(al_hit.ng, -ray_d));
        vl.pdf_fwd = select(
            select(0.0f, pdf_fwd * cos_here / d2, !has_flag(prev, kFlagDelta)),
            select(pdf_fwd * cos_here / d2, pdf_fwd, cam.is_ortho != 0u),
            cur_idx == 1u);
        vl.pdf_rev = 0.0f;
        vl.spec_eta = 1.0f;
        vl.inst_id = kInvalidId;
        vl.prim_id = kAnalyticLightTag | al_hit.light_idx;
        vl.light_dist_idx = al_hit.shader_id;
        vl.packed_type_flags = pack_type_flags(kVertLight, kFlagEmissive);
        cam_verts[cur_idx] = vl;
        cam_cnt = cur_idx + 1u;
        $break;
      };
      $if(!!hit->miss()) {
        if (light_meta.has_background) {
          Var<BidirVertexGpu> venv{};
          venv.p = ray_o + ray_d * (light_meta.scene_radius * 2.0f);
          venv.ng = -ray_d;
          venv.ns = -ray_d;
          venv.wo = -ray_d;
          venv.beta = beta;
          venv.pdf_fwd = pdf_fwd;
          venv.pdf_rev = 0.0f;
          venv.spec_eta = 1.0f;
          venv.inst_id = kInvalidId;
          venv.prim_id = kInvalidId;
          venv.light_dist_idx = 0u;
          venv.packed_type_flags = pack_type_flags(kVertLight, kFlagInfiniteLight | kFlagEmissive);
          cam_verts[cur_idx] = venv;
          cam_cnt = cur_idx + 1u;
        }
        $break;
      };

      const Float hit_t = hit->committed_ray_t;
      const Float3 hit_p = ray_o + ray_d * hit_t;
      const Float3 wi_to_prev = -ray_d;
      Var<BidirVertexGpu> v{};
      v.p = hit_p;
      v.wo = wi_to_prev;
      v.beta = beta;
      v.pdf_rev = 0.0f;
      v.inst_id = hit.inst;
      v.prim_id = hit.prim;
      v.bary = hit.bary;
      v.light_dist_idx = kInvalidId;
      v.spec_eta = 1.0f;

      Float3 next_o = make_float3(0.0f);
      Float3 next_d = make_float3(0.0f);
      Float3 next_beta = make_float3(0.0f);
      Float next_pdf = 0.0f;
      Bool keep_going = false;

      bidir_with_ray_hit_svm(
          scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary, hit_t,
          [&](cycles_svm::ShaderData &sd,
              const cycles_svm::ClosurePool &pool,
              const cycles_svm::TransformState &transforms,
              const cycles_svm::TriangleVertices &verts,
              const cycles_svm::TriangleNormals &norms,
              Bool backfacing) noexcept {
            const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
            v.ng = dg.ng;
            v.ns = dg.ns;
            UInt flags = 0u;
            $if(backfacing) { flags |= kFlagBackfacing; };
            $if(dg.smooth) { flags |= kFlagSmooth; };
            const Float3 em = bidir_shader_emission_radiance(sd);
            $if(!is_black(em)) {
              flags |= kFlagEmissive | kFlagTwoSidedLight;
              v.light_dist_idx = sd.shader;
            };
            const Bool connectable = bidir_pool_has_connectable_bsdf(pool);
            $if(!connectable & is_black(em)) { flags |= kFlagDelta; };
            v.packed_type_flags = pack_type_flags(kVertSurface, flags);

            const Float3 d_prev = v.p - prev.p;
            const Float d2 = max(dot(d_prev, d_prev), 1.0e-12f);
            const Float cos_here = abs(dot(v.ng, wi_to_prev));
            v.pdf_fwd = select(
                select(0.0f, pdf_fwd * cos_here / d2, !has_flag(prev, kFlagDelta)),
                select(pdf_fwd * cos_here / d2, pdf_fwd, cam.is_ortho != 0u),
                cur_idx == 1u);

            $if(cur_idx + 1u < max_verts) {
              const auto bs = bidir_bsdf_sample(
                  surf_ctx, sd, pool, rng.next_float3(), physical_radiance);
              $if(bs.valid & (bs.pdf_w > 0.0f)) {
                const Float3 cb = beta * bs.weight;
                $if(is_finite3(cb) & !is_black(cb)) {
                  next_d = bs.wo;
                  next_o = offset_ray_origin_dir(v.p, v.ng, next_d);
                  next_beta = cb;
                  next_pdf = bs.pdf_w;
                  v.spec_eta = bs.eta;
                  $if(bs.is_delta) {
                    const UInt df = select(kFlagDelta, kFlagDelta | kFlagSpecTransmit, bs.is_transmit);
                    v.packed_type_flags = pack_type_flags(kVertSurface, flags | df);
                    next_pdf = 0.0f;
                  }
                  $else {
                    $if(cur_idx >= 2u) {
                      const auto saved_wi = sd.wi;
                      sd.wi = next_d;
                      const auto rev_ev = bidir_bsdf_eval(
                          surf_ctx, sd, pool, wi_to_prev, physical_radiance);
                      sd.wi = saved_wi;
                      prev.pdf_rev = bidir_convert_pdf(rev_ev.pdf_w, v, prev);
                    };
                  };
                  keep_going = true;
                };
              };
            };
          });

      $if(cur_idx >= 2u) {
        cam_verts[cur_idx - 1u] = prev;
      };
      cam_verts[cur_idx] = v;
      cam_cnt = cur_idx + 1u;

      $if(!keep_going) { $break; };
      $if(cur_idx >= 3u) {
        const Float q = min(0.95f, max(0.05f, max_component(next_beta) / max(max_component(beta), 1.0e-6f)));
        $if(rng.next_float() > q) { $break; };
        next_beta /= q;
      };
      ray_o = next_o;
      ray_d = next_d;
      beta = next_beta;
      pdf_fwd = next_pdf;
      skip_inst = hit.inst;
      skip_prim = hit.prim;
      cur_idx += 1u;
    };
  };

  // 2. Light subpath walk
  UInt light_cnt = 0u;
  $if((max_verts > 0u) & (light_meta.light_dist_count > 0u)) {
    const Float u_l = rng.next_float();
    const Float2 u_p = rng.next_float2();
    const Float2 u_d = rng.next_float2();
    const auto le = bidir_light_sample_le(scene, light_meta, u_l, u_p, u_d);
    $if(le.valid & (le.pdf_pos > 0.0f) & (le.pdf_dir > 0.0f)) {
      const Float cos_l = select(max(0.0f, dot(le.ng, le.dir)),
                                 abs(dot(le.ng, le.dir)), le.two_sided);
      const Float cos_f = select(cos_l, 1.0f, le.is_infinite | le.is_delta);
      const Float3 beta0 = le.Le * (cos_f / (le.pdf_pos * le.pdf_dir));
      $if(is_finite3(beta0) & !is_black(beta0)) {
        UInt flags0 = kFlagEmissive;
        $if(le.is_delta) { flags0 |= kFlagDelta; };
        $if(le.is_infinite) { flags0 |= kFlagInfiniteLight; };
        $if(le.two_sided) { flags0 |= kFlagTwoSidedLight; };
        Var<BidirVertexGpu> lv0{};
        lv0.p = le.origin;
        lv0.ng = le.ng;
        lv0.ns = le.ng;
        lv0.wo = le.dir;
        lv0.beta = beta0;
        lv0.pdf_fwd = select(le.pdf_pos, le.pdf_dir, le.is_infinite);
        lv0.pdf_rev = 0.0f;
        lv0.spec_eta = 1.0f;
        lv0.inst_id = kInvalidId;
        lv0.prim_id = le.light_prim;
        lv0.light_dist_idx = le.shader_id;
        lv0.packed_type_flags = pack_type_flags(kVertLight, flags0);
        light_verts[0u] = lv0;
        light_cnt = 1u;

        Float3 ray_o = select(offset_ray_origin_dir(le.origin, le.ng, le.dir),
                              le.origin, le.is_infinite);
        Float3 ray_d = le.dir;
        Float3 beta = beta0;
        Float pdf_fwd = select(le.pdf_dir, le.pdf_pos, le.is_infinite);
        UInt skip_inst = kInvalidId;
        UInt skip_prim = kInvalidId;
        Bool prev_is_inf = le.is_infinite;

        UInt cur_idx = 1u;
        $while(cur_idx < max_verts) {
          const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
          const auto hit = bidir_trace_closest(scene, ray, skip_inst, skip_prim);
          $if(!!hit->miss()) { $break; };

          const Float hit_t = hit->committed_ray_t;
          const Float3 hit_p = ray_o + ray_d * hit_t;
          const Float3 wi_to_prev = -ray_d;
          Var<BidirVertexGpu> prev = light_verts[cur_idx - 1u];
          Var<BidirVertexGpu> v{};
          v.p = hit_p;
          v.wo = wi_to_prev;
          v.beta = beta;
          v.pdf_rev = 0.0f;
          v.inst_id = hit.inst;
          v.prim_id = hit.prim;
          v.bary = hit.bary;
          v.light_dist_idx = kInvalidId;
          v.spec_eta = 1.0f;

          Float3 next_o = make_float3(0.0f);
          Float3 next_d = make_float3(0.0f);
          Float3 next_beta = make_float3(0.0f);
          Float next_pdf = 0.0f;
          Bool keep_going = false;

          bidir_with_ray_hit_svm(
              scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary, hit_t,
              [&](cycles_svm::ShaderData &sd,
                  const cycles_svm::ClosurePool &pool,
                  const cycles_svm::TransformState &transforms,
                  const cycles_svm::TriangleVertices &verts,
                  const cycles_svm::TriangleNormals &norms,
                  Bool backfacing) noexcept {
                const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                v.ng = dg.ng;
                v.ns = dg.ns;
                UInt flags = 0u;
                $if(backfacing) { flags |= kFlagBackfacing; };
                $if(dg.smooth) { flags |= kFlagSmooth; };
                const Bool connectable = bidir_pool_has_connectable_bsdf(pool);
                $if(!connectable) { flags |= kFlagDelta; };
                v.packed_type_flags = pack_type_flags(kVertSurface, flags);

                const Float3 d_prev = v.p - prev.p;
                const Float d2 = max(dot(d_prev, d_prev), 1.0e-12f);
                const Float cos_here = abs(dot(v.ng, wi_to_prev));
                v.pdf_fwd = select(
                    select(0.0f, pdf_fwd * cos_here / d2, !has_flag(prev, kFlagDelta)),
                    select(pdf_fwd * cos_here / d2, pdf_fwd * cos_here, prev_is_inf),
                    cur_idx == 1u);

                $if(cur_idx + 1u < max_verts) {
                  const auto bs = bidir_bsdf_sample(
                      surf_ctx, sd, pool, rng.next_float3(), adjoint_importance);
                  $if(bs.valid & (bs.pdf_w > 0.0f)) {
                    const Float3 cb = beta * bs.weight;
                    $if(is_finite3(cb) & !is_black(cb)) {
                      next_d = bs.wo;
                      next_o = offset_ray_origin_dir(v.p, v.ng, next_d);
                      next_beta = cb;
                      next_pdf = bs.pdf_w;
                      v.spec_eta = bs.eta;
                      $if(bs.is_delta) {
                        const UInt df = select(kFlagDelta, kFlagDelta | kFlagSpecTransmit, bs.is_transmit);
                        v.packed_type_flags = pack_type_flags(kVertSurface, flags | df);
                        next_pdf = 0.0f;
                      }
                      $else {
                        const auto saved_wi = sd.wi;
                        sd.wi = next_d;
                        const auto rev_ev = bidir_bsdf_eval(
                            surf_ctx, sd, pool, wi_to_prev, adjoint_importance);
                        sd.wi = saved_wi;
                        prev.pdf_rev = bidir_convert_pdf(rev_ev.pdf_w, v, prev);
                      };
                      keep_going = true;
                    };
                  };
                };
              });

          light_verts[cur_idx - 1u] = prev;
          light_verts[cur_idx] = v;
          light_cnt = cur_idx + 1u;

          $if(!keep_going) { $break; };
          $if(cur_idx >= 3u) {
            const Float q = min(0.95f, max(0.05f, max_component(next_beta) / max(max_component(beta), 1.0e-6f)));
            $if(rng.next_float() > q) { $break; };
            next_beta /= q;
          };
          ray_o = next_o;
          ray_d = next_d;
          beta = next_beta;
          pdf_fwd = next_pdf;
          skip_inst = hit.inst;
          skip_prim = hit.prim;
          prev_is_inf = false;
          cur_idx += 1u;
        };
      };
    };
  };

  // 3. Reservoir-sample one path across all fused-2-SVM (s, t) strategies with s + t >= min_len
  auto consider_candidate = [&](Float3 contrib, UInt s, UInt t, Float2 pix_pos,
                                Bool use_sampled_v0, const Var<BidirVertexGpu> &sampled_v0) noexcept {
    contrib = sanitize_radiance(contrib);
    const Float w = max(0.0f, luminance(contrib));
    $if((w > 0.0f) & !isnan(w) & !isinf(w)) {
      out_total_w += w;
      $if(rng.next_float() * out_total_w < w) {
        out_hdr.len = s + t;
        out_hdr.radiance = contrib;
        out_hdr.lum = w;
        out_hdr.pixel = pix_pos;
        $if(t == 1u) {
          UInt k = 0u;
          $while(k < s) {
            out_verts.write(out_base + k, veach_from_bidir(light_verts[k]));
            k += 1u;
          };
          Var<VeachVertexGpu> vc{};
          vc.p = cam.cam_pos;
          vc.ng = cam.cam_forward;
          vc.ns = cam.cam_forward;
          vc.inst_id = kInvalidId;
          vc.prim_id = kInvalidId;
          vc.light_dist_idx = kInvalidId;
          vc.spec_eta = 1.0f;
          vc.packed_type_flags = pack_type_flags(kVertCamera, 0u);
          out_verts.write(out_base + s, vc);
        }
        $else {
          $if(use_sampled_v0) {
            out_verts.write(out_base + 0u, veach_from_bidir(sampled_v0));
          }
          $else {
            UInt k = 0u;
            $while(k < s) {
              out_verts.write(out_base + k, veach_from_bidir(light_verts[k]));
              k += 1u;
            };
          };
          UInt k = 0u;
          $while(k < t) {
            out_verts.write(out_base + s + k, veach_from_bidir(cam_verts[t - 1u - k]));
            k += 1u;
          };
        };
      };
    };
  };

  const UInt max_total = min(max_depth + 2u, UInt{kVeachMaxVerts});
  UInt t = 1u;
  $while(t <= cam_cnt) {
    const auto pt = cam_verts[t - 1u];
    const Bool pt_connectable =
        (unpack_type(pt.packed_type_flags) == kVertSurface) & !has_flag(pt, kFlagDelta);
    const UInt s_lim = min(light_cnt, max_total - t);
    Var<BidirVertexGpu> dummy_v0{};

    // s == 0
    $if((t >= min_len) & (t <= max_total) & has_flag(pt, kFlagEmissive)) {
      const Float3 L_raw = sanitize_radiance(
          bidir_eval_vertex_emission(
              scene, light_meta, pt.prim_id, pt.light_dist_idx, pt.ng, pt.wo,
              has_flag(pt, kFlagInfiniteLight), has_flag(pt, kFlagTwoSidedLight)) * pt.beta);
      $if(!is_black(L_raw)) {
        const auto pt_minus = cam_verts[t - 2u];
        const Float pt_rev = bidir_eval_light_origin_pdf(scene, light_meta, pt, pt_minus);
        const Float pt_minus_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, pt, pt_minus);
        const Float mis_w = veach_boot_mis_weight_local(
            light_meta, light_verts, cam_verts, dummy_v0, 0u, t,
            pt_rev, pt_minus_rev, 0.0f, 0.0f, has_flag(pt, kFlagDelta), Bool{false});
        consider_candidate(L_raw * mis_w, 0u, t, make_float2(fx, fy), Bool{false}, dummy_v0);
      };
    };

    // t == 1, s >= max(2, min_len - 1)
    $if(t == 1u) {
      UInt s = max(UInt{2u}, min_len - 1u);
      $while(s <= s_lim) {
        const auto qs = light_verts[s - 1u];
        $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta)) {
          const auto cw = bidir_camera_sample_wi(cam, qs.p);
          $if(cw.valid & (cw.dist > 1.0e-5f)) {
            const Float3 wi_to_cam = -cw.wi_from_cam;
            const auto qs_minus = light_verts[s - 2u];
            const Float3 dir_to_qsm = safe_normalize(qs_minus.p - qs.p);
            Float3 f_cos = make_float3(0.0f);
            Float qs_minus_rev = 0.0f;
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, qs.p, qs.inst_id, qs.prim_id, qs.bary, qs.wo,
                [&](cycles_svm::ShaderData &sd,
                    const cycles_svm::ClosurePool &pool,
                    const cycles_svm::TransformState &,
                    const cycles_svm::TriangleVertices &,
                    const cycles_svm::TriangleNormals &,
                    Bool) noexcept {
                  const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, wi_to_cam, adjoint_importance);
                  f_cos = ev.f_cos;
                  $if(!is_black(f_cos)) {
                    const auto saved_wi = sd.wi;
                    sd.wi = wi_to_cam;
                    const auto rev_ev = bidir_bsdf_eval(surf_ctx, sd, pool, dir_to_qsm, physical_radiance);
                    sd.wi = saved_wi;
                    qs_minus_rev = bidir_convert_pdf(rev_ev.pdf_w, qs, qs_minus);
                  };
                });
            $if(!is_black(f_cos)) {
              const Float d2 = cw.dist * cw.dist;
              const Float3 L_raw = sanitize_radiance(qs.beta * f_cos * (cw.we_splat / d2));
              $if(!is_black(L_raw)) {
                const Bool vis = bidir_test_visibility(
                    scene, qs.p, qs.ng, qs.inst_id, qs.prim_id,
                    cw.cam_pos, cam.cam_forward, kInvalidId, kInvalidId, Bool{false});
                $if(vis) {
                  Var<BidirVertexGpu> sampled_end{};
                  sampled_end.p = cw.cam_pos;
                  sampled_end.ng = cam.cam_forward;
                  sampled_end.ns = cam.cam_forward;
                  sampled_end.inst_id = kInvalidId;
                  sampled_end.prim_id = kInvalidId;
                  sampled_end.packed_type_flags = pack_type_flags(kVertCamera, 0u);
                  const Float qs_rev = bidir_eval_vertex_pdf_area(
                      scene, surf_ctx, params, cam, sampled_end, make_float3(0.0f), qs, physical_radiance);
                  const Float mis_w = veach_boot_mis_weight_local(
                      light_meta, light_verts, cam_verts, sampled_end, s, 1u,
                      0.0f, 0.0f, qs_rev, qs_minus_rev, Bool{false}, Bool{false});
                  consider_candidate(L_raw * mis_w, s, 1u, cw.pixel, Bool{false}, dummy_v0);
                };
              };
            };
          };
        };
        s += 1u;
      };
    }
    // t >= 2, s >= 1
    $elif(pt_connectable & (s_lim >= 1u)) {
      const auto pt_minus = cam_verts[t - 2u];
      const Float3 dir_to_ptm = safe_normalize(pt_minus.p - pt.p);

      // s == 1 (NEE), only if 1 + t >= min_len
      $if(1u + t >= min_len) {
        const Float u_light = rng.next_float();
        const Float2 u_2d = rng.next_float2();
        const auto li = bidir_light_sample_li(scene, light_meta, pt.p, u_light, u_2d);
        $if(li.valid & (li.pdf_solid > 0.0f)) {
          UInt lflags = kFlagEmissive;
          $if(li.is_delta) { lflags |= kFlagDelta; };
          $if(li.is_infinite) { lflags |= kFlagInfiniteLight; };
          $if(li.two_sided) { lflags |= kFlagTwoSidedLight; };
          Var<BidirVertexGpu> sampled_end{};
          sampled_end.p = li.light_p;
          sampled_end.ng = li.light_ng;
          sampled_end.ns = li.light_ng;
          sampled_end.pdf_fwd = select(li.pdf_pos, li.pdf_dir, li.is_infinite);
          sampled_end.inst_id = kInvalidId;
          sampled_end.prim_id = li.light_prim;
          sampled_end.light_dist_idx = li.shader_id;
          sampled_end.packed_type_flags = pack_type_flags(kVertLight, lflags);

          Float3 f_cos = make_float3(0.0f);
          Float qs_rev = 0.0f;
          Float pt_minus_rev = 0.0f;
          bidir_with_surface_svm_at(
              scene, surf_ctx, params, pt.p, pt.inst_id, pt.prim_id, pt.bary, pt.wo,
              [&](cycles_svm::ShaderData &sd,
                  const cycles_svm::ClosurePool &pool,
                  const cycles_svm::TransformState &,
                  const cycles_svm::TriangleVertices &,
                  const cycles_svm::TriangleNormals &,
                  Bool) noexcept {
                const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, li.wi, physical_radiance);
                f_cos = ev.f_cos;
                $if(!is_black(f_cos)) {
                  qs_rev = bidir_convert_pdf(ev.pdf_w, pt, sampled_end);
                  const auto saved_wi = sd.wi;
                  sd.wi = li.wi;
                  const auto rev_ev = bidir_bsdf_eval(surf_ctx, sd, pool, dir_to_ptm, adjoint_importance);
                  sd.wi = saved_wi;
                  pt_minus_rev = bidir_convert_pdf(rev_ev.pdf_w, pt, pt_minus);
                };
              });
          $if(!is_black(f_cos)) {
            const Float3 L_raw = sanitize_radiance(pt.beta * f_cos * li.Le / li.pdf_solid);
            $if(!is_black(L_raw)) {
              const UInt prim1 = select(li.light_prim, UInt{kInvalidId}, (li.light_prim & kAnalyticLightTag) != 0u);
              const Bool vis = bidir_test_visibility(
                  scene, pt.p, pt.ng, pt.inst_id, pt.prim_id,
                  li.light_p, li.light_ng, kInvalidId, prim1, li.is_infinite);
              $if(vis) {
                const Float pt_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, sampled_end, pt);
                const Float mis_w = veach_boot_mis_weight_local(
                    light_meta, light_verts, cam_verts, sampled_end, 1u, t,
                    pt_rev, pt_minus_rev, qs_rev, 0.0f, Bool{false}, has_flag(sampled_end, kFlagDelta));
                consider_candidate(L_raw * mis_w, 1u, t, make_float2(fx, fy), Bool{true}, sampled_end);
              };
            };
          };
        };
      };

      // s >= 2 (surface-to-surface)
      UInt s = max(UInt{2u}, select(min_len - t, UInt{2u}, t >= min_len));
      $while(s <= s_lim) {
        const auto qs = light_verts[s - 1u];
        $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta)) {
          const Float3 d = qs.p - pt.p;
          const Float d2 = dot(d, d);
          $if(d2 > 1.0e-10f) {
            const Float3 w_zy = d * rsqrt(d2);
            const Float3 w_yz = -w_zy;
            const auto qs_minus = light_verts[s - 2u];
            const Float3 dir_to_qsm = safe_normalize(qs_minus.p - qs.p);

            Float3 f_pt_cos = make_float3(0.0f);
            Float qs_rev = 0.0f;
            Float pt_minus_rev = 0.0f;
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, pt.p, pt.inst_id, pt.prim_id, pt.bary, pt.wo,
                [&](cycles_svm::ShaderData &sd,
                    const cycles_svm::ClosurePool &pool,
                    const cycles_svm::TransformState &,
                    const cycles_svm::TriangleVertices &,
                    const cycles_svm::TriangleNormals &,
                    Bool) noexcept {
                  const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, w_zy, physical_radiance);
                  f_pt_cos = ev.f_cos;
                  $if(!is_black(f_pt_cos)) {
                    qs_rev = bidir_convert_pdf(ev.pdf_w, pt, qs);
                    const auto saved_wi = sd.wi;
                    sd.wi = w_zy;
                    const auto rev_ev = bidir_bsdf_eval(surf_ctx, sd, pool, dir_to_ptm, adjoint_importance);
                    sd.wi = saved_wi;
                    pt_minus_rev = bidir_convert_pdf(rev_ev.pdf_w, pt, pt_minus);
                  };
                });

            $if(!is_black(f_pt_cos)) {
              Float3 f_qs_cos = make_float3(0.0f);
              Float pt_rev = 0.0f;
              Float qs_minus_rev = 0.0f;
              bidir_with_surface_svm_at(
                  scene, surf_ctx, params, qs.p, qs.inst_id, qs.prim_id, qs.bary, qs.wo,
                  [&](cycles_svm::ShaderData &sd,
                      const cycles_svm::ClosurePool &pool,
                      const cycles_svm::TransformState &,
                      const cycles_svm::TriangleVertices &,
                      const cycles_svm::TriangleNormals &,
                      Bool) noexcept {
                    const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, w_yz, adjoint_importance);
                    f_qs_cos = ev.f_cos;
                    $if(!is_black(f_qs_cos)) {
                      pt_rev = bidir_convert_pdf(ev.pdf_w, qs, pt);
                      const auto saved_wi = sd.wi;
                      sd.wi = w_yz;
                      const auto rev_ev = bidir_bsdf_eval(surf_ctx, sd, pool, dir_to_qsm, physical_radiance);
                      sd.wi = saved_wi;
                      qs_minus_rev = bidir_convert_pdf(rev_ev.pdf_w, qs, qs_minus);
                    };
                  });

              $if(!is_black(f_qs_cos)) {
                const Float3 L_raw = sanitize_radiance(pt.beta * f_pt_cos * f_qs_cos * qs.beta / d2);
                $if(!is_black(L_raw)) {
                  const Bool vis = bidir_test_visibility(
                      scene, pt.p, pt.ng, pt.inst_id, pt.prim_id,
                      qs.p, qs.ng, qs.inst_id, qs.prim_id, Bool{false});
                  $if(vis) {
                    const Float mis_w = veach_boot_mis_weight_local(
                        light_meta, light_verts, cam_verts, dummy_v0, s, t,
                        pt_rev, pt_minus_rev, qs_rev, qs_minus_rev, Bool{false}, Bool{false});
                    consider_candidate(L_raw * mis_w, s, t, make_float2(fx, fy), Bool{false}, dummy_v0);
                  };
                };
              };
            };
          };
        };
        s += 1u;
      };
    };

    t += 1u;
  };
}

} // namespace psycles::luisa_backend::detail::bidir
