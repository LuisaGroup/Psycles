// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../../samplers/pcg.h"
#include "endpoints.h"
#include "step.h"
#include "vertices.h"
#include "../../../schedule/coro/residency.h"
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
                            const UInt &max_verts, samplers::pcg::Stream &rng,
                            Float *out_transparency = nullptr,
                            Float3 *out_direct_light = nullptr,
                            UInt rng_hash = UInt{0u},
                            UInt sample_index = UInt{0u},
                            UInt full_pixel_idx = UInt{0u},
                            bool record_lod_telemetry = false,
                            bool has_rng = false) const noexcept {
    UInt cam_cnt = 0u;
    $if(!cam_ray.valid) {
      if (out_transparency != nullptr) {
        *out_transparency = 1.0f;
      }
    }
    $elif(max_verts > 0u) {
      const auto v0 = camera_endpoint(cam, cam_ray);
      cam_verts.write(0u, v0);
      cam_cnt = 1u;

      Float3 ray_o = cam_ray.origin;
      Float3 ray_d = cam_ray.dir;
      Float ray_dP = cam_ray.dP;
      Float ray_dD = cam_ray.dD;
      Float3 beta = make_float3(1.0f);
      Float pdf_fwd = cam_ray.pdf_we_dir;
      UInt skip_inst = kInvalidId;
      UInt skip_prim = kInvalidId;
      SurfaceHistory history{v0.scattered_history};
      Bool has_mis_origin = false;
      Float3 mis_origin_p = make_float3(0.0f);
      Float3 mis_origin_ns = make_float3(0.0f, 0.0f, 1.0f);
      Bool mis_origin_has_trans = false;
      UInt mis_origin_obj = kInvalidId;
      const Bool opaque_bg = scheduler::pin_coro_predicate(params.transparent_background == 0u);

      UInt cur_idx = 1u;
      Bool active = cur_idx < max_verts;
      $while(active) {
        const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
        const auto hit = scheduler::record_intersection(
            cuts, camera_queue,
            [&] {
              return bidir_trace_closest(scene, ray, skip_inst, skip_prim, history.traversal_visibility());
            });
        const auto fwd_rcvr = make_forward_receiver_context(
            has_mis_origin, mis_origin_p, mis_origin_ns,
            mis_origin_has_trans, mis_origin_obj,
            history.traversal_visibility(), cur_idx == 1u);
        const Float tri_t = select(kInfDist, hit->committed_ray_t, !hit->miss());
        Var<BidirAnalyticAreaHit> al_hit{};
        al_hit.valid = false;
        Bool terminated_primary = false;
        $if(cur_idx == 1u) {
          const auto al = bidir_accumulate_forward_analytic_lights(
              scene, light_meta, params, ray_o, ray_d, tri_t, history, Bool{false}, &fwd_rcvr);
          if (out_direct_light != nullptr) {
            *out_direct_light += sanitize_radiance(beta * al.radiance);
          }
          terminated_primary = al.terminated;
        }
        $else {
          al_hit = bidir_intersect_analytic_area_light(
              scene, light_meta, params, ray_o, ray_d, tri_t, history, mis_origin_has_trans, &fwd_rcvr);
        };
        $if(terminated_primary) {
          active = false;
        }
        $else {
        Var<BidirDistantLightHit> dist_hit{};
        $if(!al_hit.valid & !!hit->miss()) {
          dist_hit = bidir_intersect_distant_light(scene, light_meta, params, ray_o, ray_d, history, &fwd_rcvr);
        };
        Var<BidirVertexGpu> prev = cam_verts[cur_idx - 1u];
        const SubpathEdge edge{physical_radiance, cam.is_ortho != 0u,
            cur_idx, prev, ray_o, ray_d, beta, pdf_fwd};

        const Float distance = select(select(light_meta.scene_radius * 2.0f, tri_t, !hit->miss()),
                                      al_hit.t, al_hit.valid);
        $if(al_hit.valid | !hit->miss() | dist_hit.valid) {
          edge.complete(cam_verts, {scene, surf_ctx, params}, distance);
        }
        $elif(Bool{light_meta.has_background} &
              (opaque_bg | !history.transparent_background())) {
          edge.complete(cam_verts, {scene, surf_ctx, params}, distance);
        };
        $if(al_hit.valid) {
          const auto vl = edge.analytic_light(al_hit);
          cam_verts.write(cur_idx, vl);
          cam_cnt = cur_idx + 1u;
          active = false;
        }
        $elif(!!hit->miss()) {
          $if(!opaque_bg & history.transparent_background()) {
            if (out_transparency != nullptr) {
              *out_transparency += average_transparency(beta);
            }
          };
          $if(dist_hit.valid) {
            const auto vd = edge.distant_light(light_meta, dist_hit);
            cam_verts.write(cur_idx, vd);
            cam_cnt = cur_idx + 1u;
          }
          $elif(opaque_bg | !history.transparent_background()) {
            if (light_meta.has_background) {
              const auto venv = edge.environment(
                  scene, light_meta, params, &fwd_rcvr, ray_dD,
                  has_rng ? std::optional<UInt>{bidir_shader_lcg_state(
                                rng_hash, history.rng_offset(), sample_index)}
                          : std::nullopt);
              $if(!is_black(venv.emission)) {
                cam_verts.write(cur_idx, venv);
                cam_cnt = cur_idx + 1u;
              };
            }
          };
          active = false;
        }
        $else {
          const Float hit_t = hit->committed_ray_t;
          BidirSurfaceEvalInput eval_in{};
          eval_in.ray_dP = ray_dP;
          eval_in.ray_dD = ray_dD;
          eval_in.has_ray_differentials = true;
          eval_in.ray_time = kBidirDefaultRayTime;
          eval_in.rng_hash = rng_hash;
          eval_in.rng_offset = history.rng_offset();
          eval_in.sample_index = sample_index;
          eval_in.has_rng = has_rng;
          eval_in.full_pixel_idx = full_pixel_idx;
          eval_in.record_lod_telemetry = record_lod_telemetry;
          SurfaceStep step;
          BidirPcgSubsurfaceDraw sss_draw{rng};
          step.record(edge, scene, surf_ctx, params, ray, hit, hit_t, max_verts,
                      [&] { return rng.next_float3(); }, &fwd_rcvr, eval_in, &sss_draw);
          if (out_transparency != nullptr) {
            $if(step.transparency_add > 0.0f) {
              *out_transparency += step.transparency_add;
            };
          }

          $if(!step.vertex_valid) {
            active = false;
          }
          $else {
          cam_verts.write(cur_idx, step.vertex);
          cam_cnt = cur_idx + 1u;

          $if(!step.valid) {
            active = false;
          }
          $else {
            if (roulette) {
              $if(cur_idx >= 3u) {
                const Float q = min(0.95f, max(0.05f, max_component(step.beta) / max(max_component(beta), 1.0e-6f)));
                $if(rng.next_float() > q) {
                  active = false;
                }
                $else {
                  step.beta /= q;
                };
              };
            }
            $if(active) {
              $if(!has_flag(step.vertex, kFlagTransparentPass)) {
                has_mis_origin = true;
                mis_origin_p = step.vertex.p;
                mis_origin_ns = step.vertex.ns;
                mis_origin_has_trans = has_flag(step.vertex, kFlagHasTransmission);
                mis_origin_obj = bidir_instance_source_object(scene, step.next_skip_inst);
              };
              advance_bidir_ray_cone(
                  ray_dP, ray_dD, hit_t, step.roughness_sq,
                  step.is_transparent, step.is_delta, ray_dP, ray_dD);
              ray_o = step.origin;
              ray_d = step.direction;
              beta = step.beta;
              pdf_fwd = step.pdf;
              skip_inst = step.next_skip_inst;
              skip_prim = step.next_skip_prim;
              history.bits = step.vertex.scattered_history;
              cur_idx += 1u;
              active = cur_idx < max_verts;
            };
          };
          };
        };
        }; // $if(!terminated_primary)
      };
    };
    return cam_cnt;
  }

  template<typename Vertices>
  [[nodiscard]] UInt light(Vertices &light_verts, const UInt &max_verts,
                           samplers::pcg::Stream &rng,
                           UInt rng_hash = UInt{0u},
                           UInt sample_index = UInt{0u},
                           bool has_rng = false) const noexcept {
    UInt light_cnt = 0u;
    $if((max_verts > 0u) & (light_meta.light_dist_count > 0u)) {
      const Float u_l = rng.next_float();
      const Float2 u_p = rng.next_float2();
      const Float2 u_d = rng.next_float2();
      start_emitter(scene, light_meta, params, u_l, u_p, u_d, [&](const auto &le, const auto &v0) {
        light_verts.write(0u, v0);
        light_cnt = 1u;

        Float3 ray_o = select(offset_ray_origin_dir(le.origin, le.ng, le.dir),
                              le.origin, le.is_infinite);
        Float3 ray_d = le.dir;
        Float3 beta = v0.beta;
        Float pdf_fwd = select(le.pdf_dir, le.pdf_pos, le.is_infinite);
        UInt skip_inst = kInvalidId;
        UInt skip_prim = kInvalidId;
        SurfaceHistory history{v0.scattered_history};
        Bool prev_is_inf = le.is_infinite;
        Bool adjusted_v0 = false;
        const auto v0_meta = bidir_light_vertex_meta(scene, v0);

        UInt cur_idx = 1u;
        Bool active = cur_idx < max_verts;
        $while(active) {
          const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
          const auto hit = scheduler::record_intersection(
              cuts, light_queue,
              [&] {
                return bidir_trace_closest(scene, ray, skip_inst, skip_prim, history.traversal_visibility());
              });
          $if(!!hit->miss()) {
            active = false;
          }
          $else {
            const Float hit_t = hit->committed_ray_t;
            Var<BidirVertexGpu> prev = light_verts[cur_idx - 1u];
            const SubpathEdge edge{adjoint_importance, prev_is_inf,
                cur_idx, prev, ray_o, ray_d, beta, pdf_fwd};
            edge.complete(light_verts, {scene, surf_ctx, params}, hit_t);
            BidirSurfaceEvalInput eval_in{};
            eval_in.has_ray_differentials = false;
            eval_in.ray_time = kBidirDefaultRayTime;
            eval_in.rng_hash = rng_hash;
            eval_in.rng_offset = history.rng_offset();
            eval_in.sample_index = sample_index;
            eval_in.has_rng = has_rng;
            eval_in.record_lod_telemetry = false;
            SurfaceStep step;
            step.record(edge, scene, surf_ctx, params, ray, hit, hit_t, max_verts,
                        [&] { return rng.next_float3(); }, nullptr, eval_in);
            const Bool first_nontrans = !adjusted_v0 & !has_flag(step.vertex, kFlagTransparentPass);
            Bool recv_ok = true;
            $if(first_nontrans) {
              adjusted_v0 = true;
              if (scene->has_receiver_links) {
                recv_ok = !excludes_light_path(
                    *scene, v0_meta.light_obj, bidir_instance_source_object(scene, hit.inst), false);
              }
              $if(recv_ok) {
                adjust_infinite_light_first_hit(
                    scene, light_meta, params, Bool{true}, light_verts[0u], ray_d, step.vertex,
                    [&](const auto &v0_adj) { light_verts.write(0u, v0_adj); });
                $if(step.valid) {
                  const auto nh = SurfaceHistory{step.vertex.scattered_history}.shader_state();
                  $if(!light_shader_visible(v0_meta.shader_flags, nh.visibility, nh.flag)) {
                    step.valid = false;
                  }
                  $else {
                    step.beta *= bidir_apply_forward_light_contribution(
                        *scene, v0_meta.light_obj, nh.visibility, nh.flag);
                    $if(is_black(step.beta)) {
                      step.valid = false;
                    };
                  };
                };
              }
              $else {
                step.valid = false;
              };
            };

            $if(!recv_ok) {
              active = false;
            }
            $else {
              light_verts.write(cur_idx, step.vertex);
              light_cnt = cur_idx + 1u;

              $if(!step.valid) {
                active = false;
              }
              $else {
                if (roulette) {
                  $if(cur_idx >= 3u) {
                    const Float q = min(0.95f, max(0.05f, max_component(step.beta) / max(max_component(beta), 1.0e-6f)));
                    $if(rng.next_float() > q) {
                      active = false;
                    }
                    $else {
                      step.beta /= q;
                    };
                  };
                }
                $if(active) {
                  ray_o = step.origin;
                  ray_d = step.direction;
                  beta = step.beta;
                  pdf_fwd = step.pdf;
                  skip_inst = hit.inst;
                  skip_prim = hit.prim;
                  history.bits = step.vertex.scattered_history;
                  prev_is_inf = false;
                  cur_idx += 1u;
                  active = cur_idx < max_verts;
                };
              };
            };
          };
        };
      });
    };
    return light_cnt;
  }
};

} // namespace psycles::render::detail::bidir
