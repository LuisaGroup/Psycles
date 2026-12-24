// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "step.h"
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
        const SubpathEdge edge{physical_radiance, cam.is_ortho != 0u,
            cur_idx, prev, ray_o, ray_d, beta, pdf_fwd};

        $if(al_hit.valid) {
          const auto vl = edge.analytic_light(al_hit);
          cam_verts.write(cur_idx, vl);
          cam_cnt = cur_idx + 1u;
          $break;
        };
        $if(!!hit->miss()) {
          if (light_meta.has_background) {
            const auto venv = edge.environment(light_meta.scene_radius);
            cam_verts.write(cur_idx, venv);
            cam_cnt = cur_idx + 1u;
          }
          $break;
        };

        const Float hit_t = hit->committed_ray_t;
        SurfaceStep step;
        step.record(edge, scene, surf_ctx, params, ray, hit, hit_t, max_verts,
                    [&] { return rng.next_float3(); });

        $if(cur_idx >= 2u) {
          cam_verts.write(cur_idx - 1u, prev);
        };
        cam_verts.write(cur_idx, step.vertex);
        cam_cnt = cur_idx + 1u;

        $if(!step.valid) { $break; };
        if (roulette) {
          $if(cur_idx >= 3u) {
            const Float q = min(0.95f, max(0.05f, max_component(step.beta) / max(max_component(beta), 1.0e-6f)));
            $if(rng.next_float() > q) { $break; };
            step.beta /= q;
          };
        }
        ray_o = step.origin;
        ray_d = step.direction;
        beta = step.beta;
        pdf_fwd = step.pdf;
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
            Var<BidirVertexGpu> prev = light_verts[cur_idx - 1u];
            const SubpathEdge edge{adjoint_importance, prev_is_inf,
                cur_idx, prev, ray_o, ray_d, beta, pdf_fwd};
            SurfaceStep step;
            step.record(edge, scene, surf_ctx, params, ray, hit, hit_t, max_verts,
                        [&] { return rng.next_float3(); });

            light_verts.write(cur_idx - 1u, prev);
            light_verts.write(cur_idx, step.vertex);
            light_cnt = cur_idx + 1u;

            $if(!step.valid) { $break; };
            if (roulette) {
              $if(cur_idx >= 3u) {
                const Float q = min(0.95f, max(0.05f, max_component(step.beta) / max(max_component(beta), 1.0e-6f)));
                $if(rng.next_float() > q) { $break; };
                step.beta /= q;
              };
            }
            ray_o = step.origin;
            ray_d = step.direction;
            beta = step.beta;
            pdf_fwd = step.pdf;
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
