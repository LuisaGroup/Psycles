// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "pdf.h"
#include "vertices.h"
#include "../../../schedule/coro/subpath_walk.h"

namespace psycles::render::detail::bidir {

// Record camera and light walks into either stack arrays or a lane's
// persistent vertex range. Each caller chooses the random stream, the
// continuation policy and the strategy reduction after the walks complete.
struct SubpathRecorder {
  const std::shared_ptr<SceneData> &scene;
  const BidirSurfaceContext &surf_ctx;
  const BidirLightMeta &light_meta;
  const Var<RenderKernelParameters> &params;
  const Var<BidirCameraParams> &cam;
  PathCoroutineCutPolicy cuts;
  // A fixed-length MLT proposal includes its length probability explicitly.
  // Do not consume roulette draws for that proposal.
  bool roulette{true};
  const char *camera_queue{path_transition::intersect_camera_subpath};
  const char *light_queue{path_transition::intersect_light_subpath};

  template<typename Vertices>
  [[nodiscard]] UInt camera(Vertices &cam_verts, const Var<BidirCameraRay> &cam_ray,
                            const UInt &max_verts, PcgRngDsl &rng) const noexcept {
    UInt cam_cnt = 0u;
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
      cam_verts.write(0u, v0);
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
        const auto hit = scheduler::record_intersection(
            cuts, camera_queue,
            [&] { return bidir_trace_closest(scene, ray, skip_inst, skip_prim); });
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
          cam_verts.write(cur_idx, vl);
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
            cam_verts.write(cur_idx, venv);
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
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &transforms,
                const shaders::TriangleVertices &verts,
                const shaders::TriangleNormals &norms,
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
          cam_verts.write(cur_idx - 1u, prev);
        };
        cam_verts.write(cur_idx, v);
        cam_cnt = cur_idx + 1u;

        $if(!keep_going) { $break; };
        if (roulette) {
          $if(cur_idx >= 3u) {
            const Float q = min(0.95f, max(0.05f, max_component(next_beta) / max(max_component(beta), 1.0e-6f)));
            $if(rng.next_float() > q) { $break; };
            next_beta /= q;
          };
        }
        ray_o = next_o;
        ray_d = next_d;
        beta = next_beta;
        pdf_fwd = next_pdf;
        skip_inst = hit.inst;
        skip_prim = hit.prim;
        cur_idx += 1u;
      };
    };
    return cam_cnt;
  }

  template<typename Vertices>
  [[nodiscard]] UInt light(Vertices &light_verts, const UInt &max_verts,
                           PcgRngDsl &rng) const noexcept {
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
          light_verts.write(0u, lv0);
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
            const auto hit = scheduler::record_intersection(
                cuts, light_queue,
                [&] { return bidir_trace_closest(scene, ray, skip_inst, skip_prim); });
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
                [&](shaders::ShaderData &sd,
                    const shaders::ClosurePool &pool,
                    const shaders::TransformState &transforms,
                    const shaders::TriangleVertices &verts,
                    const shaders::TriangleNormals &norms,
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

            light_verts.write(cur_idx - 1u, prev);
            light_verts.write(cur_idx, v);
            light_cnt = cur_idx + 1u;

            $if(!keep_going) { $break; };
            if (roulette) {
              $if(cur_idx >= 3u) {
                const Float q = min(0.95f, max(0.05f, max_component(next_beta) / max(max_component(beta), 1.0e-6f)));
                $if(rng.next_float() > q) { $break; };
                next_beta /= q;
              };
            }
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
    return light_cnt;
  }
};

} // namespace psycles::render::detail::bidir
