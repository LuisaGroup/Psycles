// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "medium_segment.h"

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
    const auto &media = surf_ctx.options.media;
    std::optional<MediumTrack> track;
    if (media) { track.emplace(media->stack_size()); }
    UInt cam_cnt = 0u;
    $if(!cam_ray.valid) {
      if (out_transparency != nullptr) {
        *out_transparency = 1.0f;
      }
    }
    $elif(max_verts > 0u) {
      const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
      const auto v0 = camera_endpoint(cam, cam_ray, params.max_bounces);
      cam_verts.write(0u, v0);
      cam_cnt = 1u;

      Float3 ray_o = cam_ray.origin;
      Float3 ray_d = cam_ray.dir;
      Float ray_dP = cam_ray.dP;
      Float ray_dD = cam_ray.dD;
      Float3 beta = make_float3(1.0f);
      Float pdf_fwd = cam_ray.pdf_we_dir;
      Float cur_min_bsdf_pdf = std::numeric_limits<float>::max();
      Float3 seg_non_adv_beta = make_float3(1.0f);
      Float3 seg_first_dir = ray_d;
      Float seg_dist_accum = 0.0f;
      Bool crossed_portal = false;
      UInt skip_inst = kInvalidId;
      UInt skip_prim = kInvalidId;
      SurfaceHistory history{v0.scattered_history};
      Bool has_mis_origin = false;
      Float3 mis_origin_p = make_float3(0.0f);
      Float3 mis_origin_ns = make_float3(0.0f, 0.0f, 1.0f);
      Bool mis_origin_has_trans = false;
      UInt mis_origin_obj = kInvalidId;
      const Bool opaque_bg = params.transparent_background == 0u;

      UInt cur_idx = 1u;
      UInt total_steps = 0u;
      const UInt step_cap = max_verts + params.transparent_max_bounces + 8u;
      Bool active = (cur_idx < max_verts) & (total_steps < step_cap);
      $while(active) {
        total_steps += 1u;
        Bool cont = false;
        const Bool ao_bounce =
            surf_ctx.options.ambient_occlusion_bounce_approximation
                ? bidir_is_ao_bounce(history, params)
                : Bool{false};
        const Float ray_tmax =
            surf_ctx.options.ambient_occlusion_bounce_approximation
                ? bidir_ao_ray_tmax(scene, params, ao_bounce, mis_origin_obj)
                : Float{kInfDist};
        const auto hit = scheduler::record_intersection(
            cuts, camera_queue,
            [&] {
              const auto trace_ray = make_ray(ray_o, ray_d, 0.0f, ray_tmax);
              return bidir_trace_closest(scene, trace_ray, skip_inst, skip_prim,
                                         history.traversal_visibility(),
                                         surf_ctx.options.residency);
            });
        const auto fwd_rcvr = make_forward_receiver_context(
            has_mis_origin, mis_origin_p, mis_origin_ns,
            mis_origin_has_trans, mis_origin_obj,
            history.traversal_visibility(), (cur_idx == 1u) & (history.transparent_bounce() == 0u) & (history.portal_bounce() == 0u));
        const Float tri_t = select(ray_tmax, hit->committed_ray_t, !hit->miss());
        Var<BidirAnalyticAreaHit> al_hit{};
        al_hit.valid = false;
        MediumSegment medium{media, track ? &*track : nullptr, params, history, ray_o, ray_d,
                             tri_t, skip_inst, skip_prim, rng_hash, sample_index};
        Bool terminated_primary = false;
        $if(!ao_bounce) {
          $if((cur_idx == 1u) & (history.transparent_bounce() == 0u) & (history.portal_bounce() == 0u)) {
            const auto al = bidir_accumulate_forward_analytic_lights(
                scene, light_meta, params, ray_o, ray_d, tri_t, history, Bool{false}, &fwd_rcvr,
                medium.input());
            medium.limit(al.opaque_t);
            if (out_direct_light != nullptr) {
              *out_direct_light += sanitize_radiance(beta * al.radiance, allow_signed);
            }
            terminated_primary = al.terminated;
          }
          $else {
            al_hit = bidir_intersect_analytic_area_light(
                scene, light_meta, params, ray_o, ray_d, tri_t, history, mis_origin_has_trans, &fwd_rcvr);
          };
        };
        if (media) {
          $if(al_hit.valid) { medium.limit(al_hit.t); };
          medium.advance(beta, [&](const Float3 &emission) {
            if (out_direct_light) { *out_direct_light += sanitize_radiance(emission, allow_signed); }
          });
        }
        $if(!terminated_primary) {
        Var<BidirDistantLightHit> dist_hit{};
        $if(!ao_bounce & !al_hit.valid & !!hit->miss()) {
          dist_hit = bidir_intersect_distant_light(scene, light_meta, params, ray_o, ray_d, history, &fwd_rcvr);
        };
        Bool ao_term_imm = false;
        UInt ao_def_flags = 0u;
        if (surf_ctx.options.ambient_occlusion_bounce_approximation) {
          $if(ao_bounce & !hit->miss()) {
            bidir_ao_surface_decision(
                scene, ao_bounce, hit.inst, hit.prim, ao_term_imm, ao_def_flags);
          };
        }
        $if(!ao_term_imm) {
        Var<BidirVertexGpu> prev = cam_verts[cur_idx - 1u];
        prev.scattered_history =
            surf_ctx.options.ambient_occlusion_bounce_approximation
                ? history.with_flags(ao_def_flags).bits
                : history.bits;
        const SubpathEdge edge{physical_radiance, cam.is_ortho != 0u,
            cur_idx, prev, ray_o, ray_d, beta, pdf_fwd};

        const Float distance = select(select(light_meta.scene_radius * 2.0f, tri_t, !hit->miss()),
                                      al_hit.t, al_hit.valid);
        const Bool need_edge_complete =
            !ao_bounce & !crossed_portal &
            (al_hit.valid | !hit->miss() | dist_hit.valid |
             (Bool{light_meta.has_background} &
              (opaque_bg | !history.transparent_background())));
        $if(need_edge_complete) {
          edge.complete(cam_verts, {scene, surf_ctx, params}, seg_dist_accum + distance);
        };
        $if(al_hit.valid) {
          auto vl = edge.analytic_light(al_hit);
          vl.beta = beta;
          vl.portal_seg_beta = seg_non_adv_beta;
          vl.pre_portal_dir = seg_first_dir;
          $if(crossed_portal) {
            vl.packed_type_flags |= pack_type_flags(0u, kFlagPortalExit | kFlagCameraOnlyEmission);
            vl.pdf_fwd = 0.0f;
          };
          cam_verts.write(cur_idx, vl);
          cam_cnt = cur_idx + 1u;
        }
        $elif(!!hit->miss()) {
          $if(!opaque_bg & history.transparent_background()) {
            if (out_transparency != nullptr) {
              *out_transparency += average_transparency(beta);
            }
          };
          $if(dist_hit.valid) {
            auto vd = edge.distant_light(light_meta, dist_hit);
            vd.beta = beta;
            vd.portal_seg_beta = seg_non_adv_beta;
            vd.pre_portal_dir = seg_first_dir;
            $if(crossed_portal) {
              vd.packed_type_flags |= pack_type_flags(0u, kFlagPortalExit | kFlagCameraOnlyEmission);
              vd.pdf_fwd = 0.0f;
            };
            cam_verts.write(cur_idx, vd);
            cam_cnt = cur_idx + 1u;
          }
          $elif(opaque_bg | !history.transparent_background()) {
            if (light_meta.has_background) {
              auto venv = edge.environment(
                  scene, light_meta, params, &fwd_rcvr, ray_dD,
                  has_rng ? std::optional<UInt>{bidir_shader_lcg_state(
                                rng_hash, history.rng_offset(), sample_index)}
                          : std::nullopt);
              venv.beta = beta;
              venv.portal_seg_beta = seg_non_adv_beta;
              venv.pre_portal_dir = seg_first_dir;
              $if(ao_bounce) {
                venv.emission = sanitize_radiance(
                    venv.emission * params.ambient_occlusion_factor, allow_signed);
                venv.packed_type_flags |= pack_type_flags(0u, kFlagCameraOnlyEmission);
              };
              $if(crossed_portal) {
                venv.packed_type_flags |= pack_type_flags(0u, kFlagPortalExit | kFlagCameraOnlyEmission);
                venv.pdf_fwd = 0.0f;
              };
              $if(!is_zero_radiance(venv.emission, allow_signed)) {
                cam_verts.write(cur_idx, venv);
                cam_cnt = cur_idx + 1u;
              };
            }
          };
        }
        $else {
          const auto ray = make_ray(ray_o, ray_d, 0.0f, ray_tmax);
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
          eval_in.minimum_bsdf_pdf = cur_min_bsdf_pdf;
          SurfaceStep step;
          BidirPcgSubsurfaceDraw sss_draw{rng};
          step.record(edge, scene, surf_ctx, params, ray, hit, hit_t, max_verts,
                      [&] { return rng.next_float3(); }, &fwd_rcvr, eval_in, &sss_draw);
          if (out_transparency != nullptr) {
            $if(step.transparency_add > 0.0f) {
              *out_transparency += step.transparency_add;
            };
          }

          $if(step.vertex_valid) {
          const Bool non_advancing_pass =
              (step.is_transparent | step.is_portal) &
              !has_flag(step.vertex, kFlagEmissive) &
              step.valid;
          $if(non_advancing_pass) {
            advance_bidir_ray_cone(
                ray_dP, ray_dD, hit_t, step.roughness_sq,
                step.is_transparent, step.is_delta, ray_dP, ray_dD);
            $if(step.is_portal) {
              crossed_portal = true;
              seg_dist_accum = 0.0f;
              pdf_fwd = 0.0f;
            }
            $else {
              $if(SurfaceHistory{step.vertex.scattered_history}.portal_bounce() >
                  history.portal_bounce()) {
                crossed_portal = true;
              };
              seg_dist_accum += hit_t;
              pdf_fwd = select(0.0f, pdf_fwd * step.bsdf_pick_pdf, pdf_fwd > 0.0f);
            };
            seg_non_adv_beta = sanitize_radiance(seg_non_adv_beta * step.step_weight, allow_signed);
            ray_o = step.origin;
            ray_d = step.direction;
            beta = step.beta;
            skip_inst = step.next_skip_inst;
            skip_prim = step.next_skip_prim;
            cur_min_bsdf_pdf = step.next_min_bsdf_pdf;
            history.bits = step.vertex.scattered_history;
            cont = true;
          }
          $else {
          step.vertex.portal_seg_beta = seg_non_adv_beta;
          step.vertex.pre_portal_dir = seg_first_dir;
          $if(crossed_portal) {
            step.vertex.packed_type_flags |= pack_type_flags(0u, kFlagPortalExit);
            step.vertex.pdf_fwd = 0.0f;
          };
          cam_verts.write(cur_idx, step.vertex);
          cam_cnt = cur_idx + 1u;
          crossed_portal = false;
          seg_dist_accum = 0.0f;
          seg_non_adv_beta = make_float3(1.0f);
          seg_first_dir = step.direction;

          $if(step.valid) {
            Bool survived = true;
            if (roulette) {
              $if(cur_idx >= 3u) {
                const Float q = min(0.95f, max(0.05f, max_component(abs(step.beta)) / max(max_component(abs(beta)), 1.0e-6f)));
                $if(rng.next_float() > q) {
                  survived = false;
                }
                $else {
                  step.beta /= q;
                };
              };
            }
            $if(survived) {
              $if(!has_flag(step.vertex, kFlagTransparentPass) & !step.is_portal) {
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
              cur_min_bsdf_pdf = step.next_min_bsdf_pdf;
              skip_inst = step.next_skip_inst;
              skip_prim = step.next_skip_prim;
              history.bits = step.vertex.scattered_history;
              cur_idx += 1u;
              cont = true;
            };
          };
          };
          };
        };
        }; // $if(!ao_term_imm)
        }; // $if(!terminated_primary)
        active = cont & (cur_idx < max_verts) & (total_steps < step_cap);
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
    const auto &media = surf_ctx.options.media;
    std::optional<MediumTrack> track;
    if (media) { track.emplace(media->stack_size()); }
    UInt light_cnt = 0u;
    BidirCausticsScope light_caustics{surf_ctx.kg, Bool{true}, Bool{true}};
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
        Float cur_min_bsdf_pdf = std::numeric_limits<float>::max();
        Float3 seg_non_adv_beta = make_float3(1.0f);
        Float seg_dist_accum = 0.0f;
        UInt skip_inst = kInvalidId;
        UInt skip_prim = kInvalidId;
        SurfaceHistory history{v0.scattered_history};
        Bool prev_is_inf = le.is_infinite;
        Bool adjusted_v0 = false;
        const auto v0_meta = bidir_light_vertex_meta(scene, v0);

        UInt cur_idx = 1u;
        UInt total_steps = 0u;
        const UInt step_cap = max_verts + params.transparent_max_bounces + 8u;
        Bool active = (cur_idx < max_verts) & (total_steps < step_cap);
        $while(active) {
          total_steps += 1u;
          Bool cont = false;
          const auto hit = scheduler::record_intersection(
              cuts, light_queue,
              [&] {
                const auto trace_ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
                return bidir_trace_closest(scene, trace_ray, skip_inst, skip_prim,
                                           history.traversal_visibility(),
                                           surf_ctx.options.residency);
              });
          $if(!hit->miss()) {
            const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
            const Float hit_t = hit->committed_ray_t;
            if (media) {
              beta *= media->evaluate(
                  *track, params, make_ray(ray_o, ray_d, 0.f, hit_t), history.shader_state(),
                  history.traversal_visibility(), skip_inst, skip_prim, rng_hash,
                  history.rng_offset(), sample_index, false).transmittance;
            }
            Var<BidirVertexGpu> prev = light_verts[cur_idx - 1u];
            prev.scattered_history = history.bits;
            const SubpathEdge edge{adjoint_importance, prev_is_inf,
                cur_idx, prev, ray_o, ray_d, beta, pdf_fwd};
            edge.complete(light_verts, {scene, surf_ctx, params}, seg_dist_accum + hit_t);
            BidirSurfaceEvalInput eval_in{};
            eval_in.has_ray_differentials = false;
            eval_in.ray_time = kBidirDefaultRayTime;
            eval_in.rng_hash = rng_hash;
            eval_in.rng_offset = history.rng_offset();
            eval_in.sample_index = sample_index;
            eval_in.has_rng = has_rng;
            eval_in.record_lod_telemetry = false;
            eval_in.minimum_bsdf_pdf = cur_min_bsdf_pdf;
            SurfaceStep step;
            step.record(edge, scene, surf_ctx, params, ray, hit, hit_t, max_verts,
                        [&] { return rng.next_float3(); }, nullptr, eval_in);
            const Bool first_nontrans = !adjusted_v0 & !step.is_transparent & !step.is_portal;
            Bool recv_ok = !step.is_portal;
            $if(recv_ok & first_nontrans) {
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

            $if(recv_ok) {
              $if(step.is_transparent & !has_flag(step.vertex, kFlagEmissive) & step.valid) {
                seg_non_adv_beta = sanitize_radiance(seg_non_adv_beta * step.step_weight, false);
                seg_dist_accum += hit_t;
                pdf_fwd = select(0.0f, pdf_fwd * step.bsdf_pick_pdf, pdf_fwd > 0.0f);
                ray_o = step.origin;
                ray_d = step.direction;
                beta = step.beta;
                cur_min_bsdf_pdf = step.next_min_bsdf_pdf;
                skip_inst = hit.inst;
                skip_prim = hit.prim;
                history.bits = step.vertex.scattered_history;
                cont = true;
              }
              $else {
                step.vertex.portal_seg_beta = seg_non_adv_beta;
                light_verts.write(cur_idx, step.vertex);
                light_cnt = cur_idx + 1u;
                seg_dist_accum = 0.0f;
                seg_non_adv_beta = make_float3(1.0f);

                $if(step.valid) {
                  Bool survived = true;
                  if (roulette) {
                    $if(cur_idx >= 3u) {
                      const Float q = min(0.95f, max(0.05f, max_component(step.beta) / max(max_component(beta), 1.0e-6f)));
                      $if(rng.next_float() > q) {
                        survived = false;
                      }
                      $else {
                        step.beta /= q;
                      };
                    };
                  }
                  $if(survived) {
                    ray_o = step.origin;
                    ray_d = step.direction;
                    beta = step.beta;
                    pdf_fwd = step.pdf;
                    cur_min_bsdf_pdf = step.next_min_bsdf_pdf;
                    skip_inst = hit.inst;
                    skip_prim = hit.prim;
                    history.bits = step.vertex.scattered_history;
                    prev_is_inf = false;
                    cur_idx += 1u;
                    cont = true;
                  };
                };
              };
            };
          };
          active = cont & (cur_idx < max_verts) & (total_steps < step_cap);
        };
      });
    };
    return light_cnt;
  }
};

} // namespace psycles::render::detail::bidir
