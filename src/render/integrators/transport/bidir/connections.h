// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../../samplers/pcg.h"
#include "mis.h"
#include "connection_surface.h"
#include "contribution.h"
#include "endpoints.h"
#include "pdf.h"
#include "residency.h"
#include "../shift/geometry.h"
#include "../shift/visibility.h"
#include "shadow.h"
#include "subsurface.h"

namespace psycles::render::detail::bidir {

struct ConnectionSegment {
  const Var<BidirVertexGpu> &source;
  Float3 end;
  UInt instance;
  UInt primitive;
  Bool infinite;
  UInt depth;
  Bool camera_segment{false};
  Bool preverified{false};
};

// One definition of the four strategies, their sampling order and MIS.
// Inline walks trace before computing weights. A wavefront caller instead
// enqueues the weighted candidate for its visibility pass. No device tag.
template<typename Vertices, bool deferred = false>
struct ConnectionRecorder {
  const std::shared_ptr<SceneData> &scene;
  const BidirSurfaceContext &surf_ctx;
  const BidirLightMeta &light_meta;
  const Var<RenderKernelParameters> &params;
  const Var<BidirCameraParams> &cam;
  const Vertices &cam_verts;
  const Vertices &light_verts;
  bool apply_mis;
  ConnectionSurface surface{scene, surf_ctx, params, apply_mis};

  template<typename Weight, typename Emit, typename... Args>
  void submit(const ConnectionSegment &edge, Weight weighted, Emit emit, const Args &...args) const noexcept {
    if constexpr (deferred) {
      emit(edge, Contribution{sanitize_radiance(weighted()), edge.depth}, args...);
    } else {
      $if(edge.preverified) {
        emit(Contribution{sanitize_radiance(weighted()), edge.depth}, args...);
      }
      $else {
        const auto &v = edge.source;
        Float3 weight = make_float3(0.0f);
        $if(edge.camera_segment) {
          shift::trace_connection(v.p, v.ng, edge.end, edge.infinite, [&](const auto &ray) {
            const Bool vis = segment_visible(
                scene, ray, v.inst_id, v.prim_id, edge.instance, edge.primitive,
                UInt{scene::visibility_bit(scene::RayVisibility::camera)});
            weight = select(make_float3(0.0f), make_float3(1.0f), vis);
          });
        }
        $else {
          weight = connection_transmittance(
              scene, params, v.p, v.ng, v.inst_id, v.prim_id, edge.end, edge.instance,
              edge.primitive, edge.infinite, SurfaceHistory{v.incident_history});
        };
        $if(!is_black(weight)) {
          emit(Contribution{weighted() * weight, edge.depth}, args...);
        };
      };
    }
  }

  template<typename Emit>
  void emission(const Var<BidirVertexGpu> &pt, const UInt &t, Emit emit) const noexcept {
    $if(has_flag(pt, kFlagEmissive)) {
      const Float3 L_raw = sanitize_radiance(pt.emission * pt.beta);
      $if(!is_black(L_raw)) {
        Float mis_w = 1.0f;
        if (apply_mis) {
          const auto pt_meta = bidir_light_vertex_meta(scene, pt);
          Bool valid_mis = false;
          Var<BidirVertexGpu> pt_mis{};
          Int j = cast<int>(t) - 2;
          $while(j > 0) {
            const auto cand = cam_verts[cast<luisa::uint>(j)];
            $if(!has_flag(cand, kFlagTransparentPass)) {
              pt_mis = cand;
              valid_mis = true;
              $break;
            };
            j -= 1;
          };
          const auto rcvr = make_shading_receiver_context(
              pt_mis.p, pt_mis.ns, has_flag(pt_mis, kFlagHasTransmission),
              bidir_instance_source_object(scene, pt_mis.inst_id),
              UInt{0xffu}, valid_mis, Bool{false},
              SurfaceHistory{pt.incident_history}.bounce());
          const auto pt_minus = cam_verts[t - 2u];
          const Float pt_rev = bidir_eval_light_origin_pdf(scene, light_meta, params, pt, pt_mis, &rcvr);
          const Float pt_minus_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, params, pt, pt_minus, &rcvr);
          const UInt cam_bounces = SurfaceHistory{pt.incident_history}.bounce();
          $if((cam_bounces >= 1u) &
              lighting::select_reached_max_bounces(cam_bounces - 1u, pt_meta.max_bounces)) {
            $if(!unguided_camera_emission(light_meta, 0u, pt) & !has_flag(pt, kFlagDelta)) {
              mis_w = select(1.0f, pt.pdf_fwd / max(pt.pdf_fwd + pt_rev, 1.0e-20f), pt_rev > 0.0f);
            };
          }
          $else {
            Var<BidirVertexGpu> dummy_end{};
            mis_w = connection_weight(
                light_meta, light_verts, cam_verts, dummy_end, 0u, t,
                pt_rev, pt_minus_rev, 0.0f, 0.0f,
                has_flag(pt, kFlagDelta), Bool{false});
          };
        }
        emit(Contribution::emission(L_raw * mis_w, SurfaceHistory{pt.incident_history}));
      };
    };
  }

  template<typename Sampler, typename Emit>
  void camera(const UInt &s, Sampler &rng, Emit emit) const noexcept {
    const auto v0_meta = bidir_light_vertex_meta(scene, light_verts[0u]);
    const auto qs = light_verts[s - 1u];
    const UInt depth = SurfaceHistory{qs.incident_history}.bounce();
    $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta) &
        bidir_instance_camera_visible(scene, qs.inst_id) &
        !lighting::select_reached_max_bounces(depth, v0_meta.max_bounces)) {
      Float2 u_lens = make_float2(0.0f);
      $if(cam.has_dof != 0u) {
        u_lens = rng.next_float2();
      };
      const auto cw = bidir_camera_sample_wi(cam, qs.p, u_lens);
      $if(cw.valid & (cw.dist > 1.0e-5f)) {
        const Float3 wi_to_cam = -cw.wi_from_cam;
        $if(surface.can_scatter_to(qs, wi_to_cam)) {
        const auto qs_minus = light_verts[s - 2u];
        const Float3 dir_to_qsm = safe_normalize(qs_minus.p - qs.p);
        const bool trace_inline_cam_transparency =
            bidir_scene_may_have_transparent_surface(*scene, surf_ctx) &&
            (!deferred || !bidir_can_defer_camera_segment_transparency(*scene, surf_ctx));
        if (trace_inline_cam_transparency) {
          SurfaceHistory cam_hist = SurfaceHistory::camera();
          const Float3 seg_T = bidir_camera_segment_transmittance(
              scene, surf_ctx, light_meta, params, cw.cam_pos, cw.wi_from_cam,
              cw.dist, qs.inst_id, qs.prim_id, cam_hist);
          $if(!is_black(seg_T)) {
            const auto at_qs = surface.evaluate_camera(
                qs, qs_minus, wi_to_cam, dir_to_qsm, cw.dist, cam_hist);
            $if(!is_black(at_qs.f_cos)) {
              const Float d2 = cw.dist * cw.dist;
              const Float3 L_raw = sanitize_radiance(
                  qs.beta * at_qs.f_cos * seg_T * (cw.we_splat / d2));
              $if(!is_black(L_raw)) {
                submit({qs, cw.cam_pos, kInvalidId, kInvalidId, Bool{false}, depth,
                        Bool{true}, Bool{true}}, [&] {
                  Float mis_w = 1.0f;
                  if (apply_mis) {
                    Var<BidirVertexGpu> sampled_end{};
                    set_camera_endpoint(sampled_end, cam, cw.cam_pos);
                    const Float qs_rev =
                        camera_pdf_area(cam, sampled_end, qs) * at_qs.camera_branch_prob;
                    mis_w = connection_weight(
                        light_meta, light_verts, cam_verts, sampled_end, s, 1u,
                        0.0f, 0.0f, qs_rev, at_qs.previous_pdf,
                        Bool{false}, Bool{false});
                  }
                  return L_raw * mis_w;
                }, emit, cw);
              };
            };
          };
        } else {
          $if(!bidir_analytic_light_occludes_camera(
                  scene, light_meta, cw.cam_pos, cw.wi_from_cam,
                  max(cw.dist - kRayEps, 0.0f))) {
            const auto at_qs = surface.evaluate_camera(
                qs, qs_minus, wi_to_cam, dir_to_qsm, cw.dist, SurfaceHistory::camera());
            $if(!is_black(at_qs.f_cos)) {
              const Float d2 = cw.dist * cw.dist;
              const Float3 L_raw = sanitize_radiance(
                  qs.beta * at_qs.f_cos * (cw.we_splat / d2));
              $if(!is_black(L_raw)) {
                submit({qs, cw.cam_pos, kInvalidId, kInvalidId, Bool{false}, depth,
                        Bool{true}, Bool{false}}, [&] {
                  Float mis_w = 1.0f;
                  if (apply_mis) {
                    Var<BidirVertexGpu> sampled_end{};
                    set_camera_endpoint(sampled_end, cam, cw.cam_pos);
                    const Float qs_rev =
                        camera_pdf_area(cam, sampled_end, qs) * at_qs.camera_branch_prob;
                    mis_w = connection_weight(
                        light_meta, light_verts, cam_verts, sampled_end, s, 1u,
                        0.0f, 0.0f, qs_rev, at_qs.previous_pdf,
                        Bool{false}, Bool{false});
                  }
                  return L_raw * mis_w;
                }, emit, cw);
              };
            };
          };
        }
        };
      };
    };
  }

  template<typename Sampler, typename Emit>
  void light(const Var<BidirVertexGpu> &pt, const Var<BidirVertexGpu> &pt_minus,
             const Float3 &dir_to_ptm, const UInt &t, Sampler &rng, Emit emit) const noexcept {
    const Float u_light = rng.next_float();
    const Float2 u_2d = rng.next_float2();
    const UInt cam_bounce = SurfaceHistory{pt.incident_history}.bounce();
    const UInt rcvr_vis = select(
        UInt{0xffu}, SurfaceHistory{pt.incident_history}.traversal_visibility(),
        has_flag(pt, kFlagSubsurfaceExit));
    const auto rcvr = make_shading_receiver_context(
        pt.p, pt.ns, has_flag(pt, kFlagHasTransmission),
        bidir_instance_source_object(scene, pt.inst_id),
        rcvr_vis, Bool{true}, Bool{true}, cam_bounce);
    const auto li = bidir_light_sample_li(scene, light_meta, params, pt.p, u_light, u_2d, nullptr, &rcvr);
    $if(li.valid & (li.pdf_solid > 0.0f)) {
      Var<BidirVertexGpu> sampled_end{};
      set_light_endpoint(sampled_end, li, li.light_p, li.light_ng);
      const auto at_pt = surface.evaluate_forward(
          physical_radiance, pt, pt_minus, li.wi, &sampled_end);

      $if(!is_black(at_pt.f_cos)) {
        const Float3 L_raw = sanitize_radiance(pt.beta * at_pt.f_cos * li.Le / li.pdf_solid);
        $if(!is_black(L_raw)) {
          submit({pt, li.light_p, li.shadow_inst, li.shadow_prim, li.is_infinite,
                  cam_bounce}, [&] {
            Float mis_w = 1.0f;
            if (apply_mis) {
              const auto pt_rev_eval = surface.evaluate_reverse(
                  physical_radiance, pt, pt_minus, li.wi, dir_to_ptm, li.dist);
              const Float pt_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, params, sampled_end, pt, &rcvr);
              mis_w = connection_weight(
                  light_meta, light_verts, cam_verts, sampled_end, 1u, t,
                  pt_rev, pt_rev_eval.previous_pdf, at_pt.target_pdf, 0.0f,
                  Bool{false},
                  has_flag(sampled_end, kFlagDelta) | has_flag(sampled_end, kFlagCameraOnlyEmission));
            }
            return L_raw * mis_w;
          }, emit, sampled_end);
        };
      };
    };
  }

  template<typename Emit>
  void surfaces(const Var<BidirVertexGpu> &pt, const Var<BidirVertexGpu> &pt_minus,
                const Float3 &dir_to_ptm, const UInt &s, const UInt &t, Emit emit) const noexcept {
    const auto v0_meta = bidir_light_vertex_meta(scene, light_verts[0u]);
    const auto qs = light_verts[s - 1u];
    const UInt total_bounce =
        SurfaceHistory{pt.incident_history}.bounce() +
        SurfaceHistory{qs.incident_history}.bounce() + 1u;
    $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta) &
        !lighting::select_reached_max_bounces(total_bounce, v0_meta.max_bounces)) {
      const shift::Edge edge{pt.p, qs.p};
      const Float d2 = edge.distance_squared;
      $if(d2 > 1.0e-10f) {
        const Float distance = sqrt(d2);
        const Float3 w_zy = edge.direction();
        const Float3 w_yz = -w_zy;
        $if(surface.can_scatter_to(pt, w_zy) & surface.can_scatter_to(qs, w_yz)) {
          const auto qs_minus = light_verts[s - 2u];
          const Float3 dir_to_qsm = safe_normalize(qs_minus.p - qs.p);

          const auto at_pt = surface.evaluate_forward(
              physical_radiance, pt, pt_minus, w_zy, &qs);

          $if(!is_black(at_pt.f_cos)) {
            const auto at_qs = surface.evaluate_forward(
                adjoint_importance, qs, qs_minus, w_yz, &pt);

            $if(!is_black(at_qs.f_cos)) {
              const Float3 L_raw = sanitize_radiance(pt.beta * at_pt.f_cos * at_qs.f_cos * qs.beta / d2);
              $if(!is_black(L_raw)) {
                // Both endpoints scatter, so even the shortest such path is indirect.
                submit({pt, qs.p, qs.inst_id, qs.prim_id, Bool{false}, 1u}, [&] {
                  Float mis_w = 1.0f;
                  if (apply_mis) {
                    const auto pt_rev = surface.evaluate_reverse(
                        physical_radiance, pt, pt_minus, w_zy, dir_to_ptm, distance);
                    const auto qs_rev_eval = surface.evaluate_reverse(
                        adjoint_importance, qs, qs_minus, w_yz, dir_to_qsm, distance);
                    Var<BidirVertexGpu> dummy_end{};
                    const Float qs_rev = at_pt.target_pdf * qs_rev_eval.camera_branch_prob;
                    mis_w = connection_weight(
                        light_meta, light_verts, cam_verts, dummy_end, s, t,
                        at_qs.target_pdf, pt_rev.previous_pdf, qs_rev, qs_rev_eval.previous_pdf,
                        Bool{false}, Bool{false});
                  }
                  return L_raw * mis_w;
                }, emit);
              };
            };
          };
        };
      };
    };
  }

  // Batched surface-to-surface connection for fixed camera vertex `pt` across
  // `s in [s_beg, s_hi]` (s_beg >= 2, t >= 2). Evaluates `pt`'s forward SVM
  // once for the whole batch instead of once per `s`.
  template<typename Emit>
  void surfaces_range(const Var<BidirVertexGpu> &pt, const Var<BidirVertexGpu> &pt_minus,
                      const Float3 &dir_to_ptm, const UInt &s_beg, const UInt &s_hi,
                      const UInt &t, Emit emit) const noexcept {
    const auto run_per_s = [&]() noexcept {
      UInt s = s_beg;
      $while(s <= s_hi) {
        surfaces(pt, pt_minus, dir_to_ptm, s, t, emit);
        s += 1u;
      };
    };
    const auto run_batched_pt = [&]() noexcept {
      const auto v0_meta = bidir_light_vertex_meta(scene, light_verts[0u]);
      const UInt pt_bounce = SurfaceHistory{pt.incident_history}.bounce();
      // Cheap pre-scan: skip `pt` SVM completely if no `s` in [s_beg, s_hi]
      // passes the geometric/hemisphere filter.
      Bool any_cand = false;
      UInt s_chk = s_beg;
      $while(s_chk <= s_hi) {
        const auto qs = light_verts[s_chk - 1u];
        const UInt total_bounce = pt_bounce + SurfaceHistory{qs.incident_history}.bounce() + 1u;
        $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta) &
            !lighting::select_reached_max_bounces(total_bounce, v0_meta.max_bounces)) {
          const shift::Edge edge{pt.p, qs.p};
          $if(edge.distance_squared > 1.0e-10f) {
            const Float3 w_zy = edge.direction();
            $if(surface.can_scatter_to(pt, w_zy) & surface.can_scatter_to(qs, -w_zy)) {
              any_cand = true;
              $break;
            };
          };
        };
        s_chk += 1u;
      };
      $if(any_cand) {
        const auto ray = make_ray(pt.p + pt.wo * pt.incident_distance, -pt.wo, 0.0f, kInfDist);
        const SurfaceHistory incident_hist{pt.incident_history};
        const Bool has_v_lcg = (pt.lcg_hash != 0u) | (pt.sample_idx != 0u);
        const UInt fallback_lcg = core::device::lookup3::hash(
            pt.inst_id ^ 0xb4bc3953u, pt.prim_id, incident_hist.bounce());
        const Bool has_v_diffs = (pt.incident_dP > 0.0f) | (pt.incident_dI > 0.0f);
        const Float fallback_dP =
            bidir_projected_footprint_dP(surf_ctx.projection, params, pt.p);
        BidirSurfaceEvalInput eval_in{};
        eval_in.ray_dP = select(fallback_dP, pt.incident_dP, has_v_diffs);
        eval_in.ray_dD = select(0.0f, pt.incident_dI, has_v_diffs);
        eval_in.has_ray_differentials = true;
        eval_in.dP_is_at_hit = true;
        eval_in.ray_time = kBidirDefaultRayTime;
        eval_in.lcg_state = select(
            fallback_lcg,
            bidir_shader_lcg_state(pt.lcg_hash, incident_hist.rng_offset(), pt.sample_idx),
            has_v_lcg);
        eval_in.has_explicit_lcg = true;
        visit_surface_hit(
            scene, surf_ctx, params, ray, pt.inst_id, pt.prim_id, pt.bary,
            pt.incident_distance, incident_hist,
            [&](shaders::ShaderData &sd, const shaders::ClosurePool &pool,
                const shaders::TransformState &, const shaders::TriangleVertices &,
                const shaders::TriangleNormals &, Bool) noexcept {
              UInt s = s_beg;
              $while(s <= s_hi) {
                const auto qs = light_verts[s - 1u];
                const UInt total_bounce =
                    pt_bounce + SurfaceHistory{qs.incident_history}.bounce() + 1u;
                $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta) &
                    !lighting::select_reached_max_bounces(total_bounce, v0_meta.max_bounces)) {
                  const shift::Edge edge{pt.p, qs.p};
                  const Float d2 = edge.distance_squared;
                  $if(d2 > 1.0e-10f) {
                    const Float distance = sqrt(d2);
                    const Float3 w_zy = edge.direction();
                    const Float3 w_yz = -w_zy;
                    $if(surface.can_scatter_to(pt, w_zy) & surface.can_scatter_to(qs, w_yz)) {
                      const auto fwd_pt = bidir_bsdf_eval(
                          surf_ctx, sd, pool, w_zy, physical_radiance);
                      $if(!is_black(fwd_pt.f_cos)) {
                        Float pt_target_pdf = 0.0f;
                        if (apply_mis) {
                          Float fwd_pdf_w = fwd_pt.pdf_w;
                          if (bidir_scene_has_subsurface(*scene)) {
                            $if(has_flag(pt, kFlagBssrdfEntryBsdfBranch)) {
                              fwd_pdf_w *= pt.sss_weight.x;
                            };
                          }
                          pt_target_pdf = bidir_convert_pdf(fwd_pdf_w, pt, qs);
                        }
                        const auto qs_minus = light_verts[s - 2u];
                        const Float3 dir_to_qsm = safe_normalize(qs_minus.p - qs.p);
                        const auto at_qs = surface.evaluate_forward(
                            adjoint_importance, qs, qs_minus, w_yz, &pt);
                        $if(!is_black(at_qs.f_cos)) {
                          const Float3 L_raw = sanitize_radiance(
                              pt.beta * fwd_pt.f_cos * at_qs.f_cos * qs.beta / d2);
                          $if(!is_black(L_raw)) {
                            submit({pt, qs.p, qs.inst_id, qs.prim_id, Bool{false}, 1u}, [&] {
                              Float mis_w = 1.0f;
                              if (apply_mis) {
                                const auto pt_rev = surface.evaluate_reverse(
                                    physical_radiance, pt, pt_minus, w_zy, dir_to_ptm, distance);
                                const auto qs_rev_eval = surface.evaluate_reverse(
                                    adjoint_importance, qs, qs_minus, w_yz, dir_to_qsm, distance);
                                Var<BidirVertexGpu> dummy_end{};
                                const Float qs_rev = pt_target_pdf * qs_rev_eval.camera_branch_prob;
                                mis_w = connection_weight(
                                    light_meta, light_verts, cam_verts, dummy_end, s, t,
                                    at_qs.target_pdf, pt_rev.previous_pdf,
                                    qs_rev, qs_rev_eval.previous_pdf,
                                    Bool{false}, Bool{false});
                              }
                              return L_raw * mis_w;
                            }, emit);
                          };
                        };
                      };
                    };
                  };
                };
                s += 1u;
              };
            },
            eval_in);
      };
    };

    const auto *res = current_coro_residency();
    if (res != nullptr && res->stages.textures) {
      run_per_s();
    } else if (bidir_scene_has_subsurface(*scene)) {
      $if(has_flag(pt, kFlagSubsurfaceExit)) { run_per_s(); }
      $else { run_batched_pt(); };
    } else {
      run_batched_pt();
    }
  }
};

} // namespace psycles::render::detail::bidir
