// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../../samplers/pcg.h"
#include "mis.h"
#include "connection_surface.h"
#include "contribution.h"
#include "endpoints.h"
#include "pdf.h"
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
  Float3 preverified_transmittance{make_float3(1.0f)};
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
    const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
    if constexpr (deferred) {
      emit(edge, Contribution{sanitize_radiance(weighted(), allow_signed), edge.depth,
                              edge.preverified_transmittance},
           args...);
    } else {
      $if(edge.preverified) {
        emit(Contribution{sanitize_radiance(weighted(), allow_signed), edge.depth,
                          edge.preverified_transmittance},
             args...);
      }
      $else {
        const auto &v = edge.source;
        Float3 weight = make_float3(0.0f);
        $if(edge.camera_segment) {
          shift::trace_connection(v.p, v.ng, edge.end, edge.infinite, [&](const auto &ray) {
            const Bool vis = segment_visible(
                scene, ray, v.inst_id, v.prim_id, edge.instance, edge.primitive,
                UInt{scene::visibility_bit(scene::RayVisibility::camera)},
                surf_ctx.options.residency);
            weight = select(make_float3(0.0f), make_float3(1.0f), vis);
          });
        }
        $else {
          weight = connection_transmittance(
              scene, params, v.p, v.ng, v.inst_id, v.prim_id, edge.end, edge.instance,
              edge.primitive, edge.infinite, SurfaceHistory{v.incident_history},
              surf_ctx.options.residency);
        };
        $if(!is_black(weight)) {
          emit(Contribution{sanitize_radiance(weighted() * weight, allow_signed),
                            edge.depth, weight},
               args...);
        };
      };
    }
  }

  [[nodiscard]] Bool lobe_counts_within_limits(
      const UInt &diff_c, const UInt &glos_c, const UInt &tran_c) const noexcept {
    const Bool refl_ok =
        (surf_ctx.options.surface_reflection_limit == 0u)
            ? Bool{true}
            : ((diff_c + glos_c) < surf_ctx.options.surface_reflection_limit);
    return !((diff_c > 0u) & (diff_c >= params.max_diffuse_bounces)) &
           !((glos_c > 0u) & (glos_c >= params.max_glossy_bounces)) &
           !((tran_c > 0u) & (tran_c >= params.max_transmission_bounces)) &
           refl_ok;
  }

  [[nodiscard]] Bool ao_path_allowed(const UInt &scatter_count) const noexcept {
    if (!surf_ctx.options.ambient_occlusion_bounce_approximation) {
      return Bool{true};
    }
    return (params.ambient_occlusion_bounces == 0u) |
           (scatter_count <= params.ambient_occlusion_bounces);
  }

  [[nodiscard]] Bool would_filter_glossy_blur(
      const Var<BidirVertexGpu> &v, const Float &min_pdf) const noexcept {
    if (!surf_ctx.options.has_filter_glossy) {
      return Bool{false};
    }
    return (params.filter_glossy < std::numeric_limits<float>::max()) &
           (min_pdf < 1.0e30f) &
           ((params.filter_glossy * min_pdf) < 1.0f) &
           has_flag(v, kFlagHasGlossyOrTransmission);
  }

  [[nodiscard]] Float3 filter_camera_qs_connection(
      const Float3 &qs_diff, const Float3 &qs_glos, const Float3 &qs_tran,
      const UInt &s, Bool start_seen_diff,
      UInt start_diff_c, UInt start_glos_c, UInt start_tran_c,
      Float start_min_pdf = Float{std::numeric_limits<float>::max()},
      Float qs_cam_pdf_w = Float{0.0f}) const noexcept {
    const bool check_refl = !surf_ctx.options.reflective_caustics;
    const bool check_refr = !surf_ctx.options.refractive_caustics;
    const auto qs_v = light_verts[s - 1u];
    const auto eval_lobe = [&](const Float3 &lobe_f, std::uint32_t lobe_kind) noexcept -> Float3 {
      Float3 out = make_float3(0.0f);
      $if(!is_black(lobe_f)) {
        Bool ok = !would_filter_glossy_blur(qs_v, start_min_pdf);
        if (check_refl && lobe_kind == 1u) { ok = ok & !start_seen_diff; }
        if (check_refr && lobe_kind == 2u) { ok = ok & !start_seen_diff; }
        UInt diff_c = start_diff_c + UInt{lobe_kind == 0u ? 1u : 0u};
        UInt glos_c = start_glos_c + UInt{lobe_kind == 1u ? 1u : 0u};
        UInt tran_c = start_tran_c + UInt{lobe_kind == 2u ? 1u : 0u};
        $if(ok) {
          $if(s >= 3u) {
            ok = lobe_counts_within_limits(diff_c, glos_c, tran_c);
          }
          $else {
            ok = ((diff_c == 0u) | (params.max_diffuse_bounces > 0u)) &
                 ((glos_c == 0u) | (params.max_glossy_bounces > 0u)) &
                 ((tran_c == 0u) | (params.max_transmission_bounces > 0u));
          };
        };
        Bool seen_diff = start_seen_diff | Bool{lobe_kind == 0u};
        Float cur_min_pdf = select(
            start_min_pdf, min(start_min_pdf, qs_cam_pdf_w),
            (qs_cam_pdf_w > 0.0f) & !has_flag(qs_v, kFlagDelta));
        Int li = cast<int>(s) - 2;
        $while(ok & (li >= 1)) {
          const UInt ui = cast<luisa::uint>(li);
          const auto lv = light_verts[ui];
          $if(would_filter_glossy_blur(lv, cur_min_pdf)) {
            ok = false;
          }
          $else {
            const SurfaceHistory linc{lv.incident_history};
            const SurfaceHistory lscat{lv.scattered_history};
            const UInt dd = lscat.diffuse_bounce() - linc.diffuse_bounce();
            const UInt dg = lscat.glossy_bounce() - linc.glossy_bounce();
            const UInt dt = lscat.transmission_bounce() - linc.transmission_bounce();
            if (check_refl) {
              $if(seen_diff & (dg > 0u)) { ok = false; };
            }
            if (check_refr) {
              $if(seen_diff & (dt > 0u)) { ok = false; };
            }
            $if(ok) {
              $if(li >= 2) {
                diff_c += dd;
                glos_c += dg;
                tran_c += dt;
                ok = lobe_counts_within_limits(diff_c, glos_c, tran_c);
              }
              $else {
                ok = ((dd == 0u) | (params.max_diffuse_bounces > 0u)) &
                     ((dg == 0u) | (params.max_glossy_bounces > 0u)) &
                     ((dt == 0u) | (params.max_transmission_bounces > 0u));
              };
            };
            seen_diff |= (dd > 0u);
            if (surf_ctx.options.has_filter_glossy) {
              $if(ok & !has_flag(lv, kFlagDelta)) {
                const auto lvm = light_verts[ui - 1u];
                $if(lvm.pdf_rev > 0.0f) {
                  Float lv_cam_pdf_w = lvm.pdf_rev;
                  $if(!((unpack_type(lvm.packed_type_flags) == kVertLight) &
                        has_flag(lvm, kFlagInfiniteLight))) {
                    const shift::Edge e_lvm{lv.p, lvm.p};
                    const Float cos_lvm = abs(dot(lvm.ng, e_lvm.direction()));
                    lv_cam_pdf_w = select(
                        0.0f, lvm.pdf_rev * e_lvm.distance_squared / cos_lvm,
                        cos_lvm > 1.0e-6f);
                  };
                  cur_min_pdf = select(
                      cur_min_pdf, min(cur_min_pdf, lv_cam_pdf_w), lv_cam_pdf_w > 0.0f);
                };
              };
            }
          };
          li -= 1;
        };
        $if(ok) { out = lobe_f; };
      };
      return out;
    };
    return eval_lobe(qs_diff, 0u) + eval_lobe(qs_glos, 1u) + eval_lobe(qs_tran, 2u);
  }

  template<typename Emit>
  void emission(const Var<BidirVertexGpu> &pt, const UInt &t, Emit emit) const noexcept {
    const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
    const SurfaceHistory pt_inc{pt.incident_history};
    $if(has_flag(pt, kFlagEmissive) & (pt_inc.bounce() <= params.max_bounces)) {
      const Float3 L_raw = sanitize_radiance(pt.emission * pt.beta, allow_signed);
      $if(!is_zero_radiance(L_raw, allow_signed)) {
        Float mis_w = 1.0f;
        if (apply_mis) {
          $if(!has_flag(pt, kFlagPortalExit)) {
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
              pt_inc.bounce()).with_history(pt_inc);
          const auto pt_minus = cam_verts[t - 2u];
          const Float pt_rev = bidir_eval_light_origin_pdf(scene, light_meta, params, pt, pt_mis, &rcvr);
          const Float pt_minus_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, params, pt, pt_minus, &rcvr);
          const UInt cam_bounces = pt_inc.bounce();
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
          };
        }
        emit(Contribution::emission(L_raw * mis_w, pt_inc));
      };
    };
  }

  template<typename Sampler, typename Emit>
  void camera(const UInt &s, Sampler &rng, Emit emit) const noexcept {
    const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
    const auto v0_meta = bidir_light_vertex_meta(scene, light_verts[0u]);
    const auto qs = light_verts[s - 1u];
    const SurfaceHistory qs_inc{qs.incident_history};
    const UInt depth = qs_inc.bounce();
    const UInt scatter_count = depth + 1u;
    $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta) &
        bidir_instance_camera_visible(scene, qs.inst_id) &
        !lighting::select_reached_max_bounces(depth, v0_meta.max_bounces) &
        (scatter_count <= params.max_bounces) &
        ao_path_allowed(scatter_count)) {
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
          SurfaceHistory cam_hist = SurfaceHistory::camera(params.max_bounces);
          const Float3 seg_T = bidir_camera_segment_transmittance(
              scene, surf_ctx, light_meta, params, cw.cam_pos, cw.wi_from_cam,
              cw.dist, qs.inst_id, qs.prim_id, cam_hist);
          $if(!is_black(seg_T) & !cam_hist.terminate_on_next_surface()) {
            const auto at_qs = surface.evaluate_camera(
                qs, qs_minus, wi_to_cam, dir_to_qsm, cw.dist, cam_hist);
            const Float3 qs_diff = at_qs.diffuse_f_cos;
            const Float3 qs_glos = at_qs.glossy_f_cos;
            const Float3 qs_tran = max(at_qs.f_cos - qs_diff - qs_glos, make_float3(0.0f));
            const Float3 filtered_f = filter_camera_qs_connection(
                qs_diff, qs_glos, qs_tran, s, Bool{false}, 0u, 0u, 0u,
                Float{std::numeric_limits<float>::max()}, at_qs.cam_pdf_w);
            $if(!is_black(filtered_f)) {
              const Float d2 = cw.dist * cw.dist;
              const Float3 L_raw = sanitize_radiance(
                  qs.beta * filtered_f * seg_T * (cw.we_splat / d2), allow_signed);
              $if(!is_zero_radiance(L_raw, allow_signed)) {
                submit({qs, cw.cam_pos, kInvalidId, kInvalidId, Bool{false}, depth,
                        Bool{true}, Bool{true}, seg_T}, [&] {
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
                qs, qs_minus, wi_to_cam, dir_to_qsm, cw.dist,
                SurfaceHistory::camera(params.max_bounces));
            const Float3 qs_diff = at_qs.diffuse_f_cos;
            const Float3 qs_glos = at_qs.glossy_f_cos;
            const Float3 qs_tran = max(at_qs.f_cos - qs_diff - qs_glos, make_float3(0.0f));
            const Float3 filtered_f = filter_camera_qs_connection(
                qs_diff, qs_glos, qs_tran, s, Bool{false}, 0u, 0u, 0u,
                Float{std::numeric_limits<float>::max()}, at_qs.cam_pdf_w);
            $if(!is_black(filtered_f)) {
              const Float d2 = cw.dist * cw.dist;
              const Float3 L_raw = sanitize_radiance(
                  qs.beta * filtered_f * (cw.we_splat / d2), allow_signed);
              $if(!is_zero_radiance(L_raw, allow_signed)) {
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
    const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
    const SurfaceHistory pt_inc{pt.incident_history};
    const UInt cam_bounce = pt_inc.bounce();
    const UInt scatter_count = cam_bounce + 1u;
    const Bool is_ao_b =
        surf_ctx.options.ambient_occlusion_bounce_approximation
            ? bidir_is_ao_bounce(pt_inc, params)
            : Bool{false};
    $if(!has_flag(pt, kFlagTerminal) & !is_ao_b & (scatter_count <= params.max_bounces)) {
      const Float u_light = rng.next_float();
      const Float2 u_2d = rng.next_float2();
      const UInt rcvr_vis = select(
          UInt{0xffu}, pt_inc.traversal_visibility(),
          has_flag(pt, kFlagSubsurfaceExit));
      const auto rcvr = make_shading_receiver_context(
          pt.p, pt.ns, has_flag(pt, kFlagHasTransmission),
          bidir_instance_source_object(scene, pt.inst_id),
          rcvr_vis, Bool{true}, Bool{true}, cam_bounce).with_history(pt_inc);
      const auto li = bidir_light_sample_li(scene, light_meta, params, pt.p, u_light, u_2d, nullptr, &rcvr);
      $if(li.valid & (li.pdf_solid > 0.0f)) {
        Var<BidirVertexGpu> sampled_end{};
        set_light_endpoint(sampled_end, li, li.light_p, li.light_ng);
        const auto at_pt = surface.evaluate_forward(
            physical_radiance, pt, pt_minus, li.wi, &sampled_end);

        $if(!is_black(at_pt.f_cos)) {
          const Float3 L_raw = sanitize_radiance(pt.beta * at_pt.f_cos * li.Le / li.pdf_solid, allow_signed);
          $if(!is_zero_radiance(L_raw, allow_signed)) {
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
    };
  }

  template<typename Emit>
  void surfaces(const Var<BidirVertexGpu> &pt, const Var<BidirVertexGpu> &pt_minus,
                const Float3 &dir_to_ptm, const UInt &s, const UInt &t, Emit emit) const noexcept {
    const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
    const auto v0_meta = bidir_light_vertex_meta(scene, light_verts[0u]);
    const auto qs = light_verts[s - 1u];
    const SurfaceHistory pt_inc{pt.incident_history};
    const SurfaceHistory qs_inc{qs.incident_history};
    const UInt scatter_count = pt_inc.bounce() + qs_inc.bounce() + 2u;
    const UInt total_bounce = scatter_count - 1u;
    const Bool is_ao_b =
        surf_ctx.options.ambient_occlusion_bounce_approximation
            ? bidir_is_ao_bounce(pt_inc, params)
            : Bool{false};
    $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta) &
        !has_flag(pt, kFlagTerminal) & !is_ao_b &
        !lighting::select_reached_max_bounces(total_bounce, v0_meta.max_bounces) &
        (scatter_count <= params.max_bounces) &
        ao_path_allowed(scatter_count)) {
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
            const Float3 pt_diff = at_pt.diffuse_f_cos;
            const Float3 pt_glos = at_pt.glossy_f_cos;
            const Float3 pt_tran = max(at_pt.f_cos - pt_diff - pt_glos, make_float3(0.0f));
            const Bool pt_diff_only = !is_black(pt_diff) & is_black(pt_glos + pt_tran);
            const Float next_min_pdf = select(
                pt.min_bsdf_pdf, min(pt.min_bsdf_pdf, at_pt.fwd_pdf_w), at_pt.fwd_pdf_w > 0.0f);
            $if(!would_filter_glossy_blur(qs, next_min_pdf)) {
              ConnectionEvaluation at_qs{};
              {
                BidirCausticsScope qs_caustics{surf_ctx.kg, Bool{true}, Bool{true}};
                at_qs = surface.evaluate_forward(
                    adjoint_importance, qs, qs_minus, w_yz, &pt);
              }
              $if(!is_black(at_qs.f_cos)) {
                ReverseEvaluation qs_rev_eval{};
                const Bool rev_refl = Bool{surf_ctx.options.reflective_caustics} | !pt_diff_only;
                const Bool rev_refr = Bool{surf_ctx.options.refractive_caustics} | !pt_diff_only;
                if (surf_ctx.options.has_filter_glossy) {
                  qs_rev_eval = surface.evaluate_reverse(
                      adjoint_importance, qs, qs_minus, w_yz, dir_to_qsm, distance,
                      rev_refl, rev_refr);
                }
                const Float3 qs_diff = at_qs.diffuse_f_cos;
                const Float3 qs_glos = at_qs.glossy_f_cos;
                const Float3 qs_tran = max(at_qs.f_cos - qs_diff - qs_glos, make_float3(0.0f));
                const auto eval_pt_lobe = [&](const Float3 &pt_lobe_f, std::uint32_t pt_kind) noexcept -> Float3 {
                  Float3 term = make_float3(0.0f);
                  $if(!is_black(pt_lobe_f)) {
                    const Bool pt_seen_diff = pt_inc.diffuse_bounce() > 0u;
                    Bool pt_caust_ok = true;
                    if (!surf_ctx.options.reflective_caustics && pt_kind == 1u) {
                      pt_caust_ok = !pt_seen_diff;
                    }
                    if (!surf_ctx.options.refractive_caustics && pt_kind == 2u) {
                      pt_caust_ok = !pt_seen_diff;
                    }
                    const UInt d0 = pt_inc.diffuse_bounce() + UInt{pt_kind == 0u ? 1u : 0u};
                    const UInt g0 = pt_inc.glossy_bounce() + UInt{pt_kind == 1u ? 1u : 0u};
                    const UInt t0 = pt_inc.transmission_bounce() + UInt{pt_kind == 2u ? 1u : 0u};
                    $if(pt_caust_ok & lobe_counts_within_limits(d0, g0, t0)) {
                      const Float3 q_filt = filter_camera_qs_connection(
                          qs_diff, qs_glos, qs_tran, s, pt_seen_diff | Bool{pt_kind == 0u},
                          d0, g0, t0, next_min_pdf, qs_rev_eval.cam_pdf_w);
                      term = pt_lobe_f * q_filt;
                    };
                  };
                  return term;
                };
                const Float3 pair_f =
                    eval_pt_lobe(pt_diff, 0u) + eval_pt_lobe(pt_glos, 1u) + eval_pt_lobe(pt_tran, 2u);
                const Float3 L_raw = sanitize_radiance(pt.beta * pair_f * qs.beta / d2, allow_signed);
                $if(!is_zero_radiance(L_raw, allow_signed)) {
                  // Both endpoints scatter, so even the shortest such path is indirect.
                  submit({pt, qs.p, qs.inst_id, qs.prim_id, Bool{false}, 1u}, [&] {
                    Float mis_w = 1.0f;
                    if (apply_mis) {
                      const auto pt_rev = surface.evaluate_reverse(
                          physical_radiance, pt, pt_minus, w_zy, dir_to_ptm, distance);
                      if (!surf_ctx.options.has_filter_glossy) {
                        qs_rev_eval = surface.evaluate_reverse(
                            adjoint_importance, qs, qs_minus, w_yz, dir_to_qsm, distance,
                            rev_refl, rev_refr);
                      }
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
      const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
      const auto v0_meta = bidir_light_vertex_meta(scene, light_verts[0u]);
      const SurfaceHistory pt_inc{pt.incident_history};
      const UInt pt_bounce = pt_inc.bounce();
      const Bool is_ao_b =
          surf_ctx.options.ambient_occlusion_bounce_approximation
              ? bidir_is_ao_bounce(pt_inc, params)
              : Bool{false};
      // Cheap pre-scan: skip `pt` SVM completely if `pt` is excluded or no `s`
      // in [s_beg, s_hi] passes the geometric/hemisphere and bounce filter.
      Bool any_cand = false;
      $if(!has_flag(pt, kFlagTerminal) & !is_ao_b) {
        UInt s_chk = s_beg;
        $while(s_chk <= s_hi) {
          const auto qs = light_verts[s_chk - 1u];
          const UInt scatter_count = pt_bounce + SurfaceHistory{qs.incident_history}.bounce() + 2u;
          const UInt total_bounce = scatter_count - 1u;
          $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta) &
              !lighting::select_reached_max_bounces(total_bounce, v0_meta.max_bounces) &
              (scatter_count <= params.max_bounces) &
              ao_path_allowed(scatter_count)) {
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
      };
      $if(any_cand) {
        const auto ray = make_ray(pt.p + pt.wo * pt.incident_distance, -pt.wo, 0.0f, kInfDist);
        const Bool has_v_lcg = (pt.lcg_hash != 0u) | (pt.sample_idx != 0u);
        const UInt fallback_lcg = core::device::lookup3::hash(
            pt.inst_id ^ 0xb4bc3953u, pt.prim_id, pt_inc.bounce());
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
            bidir_shader_lcg_state(pt.lcg_hash, pt_inc.rng_offset(), pt.sample_idx),
            has_v_lcg);
        eval_in.has_explicit_lcg = true;
        eval_in.minimum_bsdf_pdf = pt.min_bsdf_pdf;
        visit_surface_hit(
            scene, surf_ctx, params, ray, pt.inst_id, pt.prim_id, pt.bary,
            pt.incident_distance, pt_inc,
            [&](shaders::ShaderData &sd, const shaders::ClosurePool &pool,
                const shaders::TransformState &, const shaders::TriangleVertices &,
                const shaders::TriangleNormals &, Bool) noexcept {
              UInt s = s_beg;
              $while(s <= s_hi) {
                const auto qs = light_verts[s - 1u];
                const UInt scatter_count =
                    pt_bounce + SurfaceHistory{qs.incident_history}.bounce() + 2u;
                const UInt total_bounce = scatter_count - 1u;
                $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta) &
                    !lighting::select_reached_max_bounces(total_bounce, v0_meta.max_bounces) &
                    (scatter_count <= params.max_bounces) &
                    ao_path_allowed(scatter_count)) {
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
                        Float fwd_pdf_w = fwd_pt.pdf_w;
                        if (bidir_scene_has_subsurface(*scene)) {
                          $if(has_flag(pt, kFlagBssrdfEntryBsdfBranch)) {
                            fwd_pdf_w *= pt.sss_weight.x;
                          };
                        }
                        Float pt_target_pdf = 0.0f;
                        if (apply_mis) {
                          pt_target_pdf = bidir_convert_pdf(fwd_pdf_w, pt, qs);
                        }
                        const Float3 pt_diff = fwd_pt.diffuse_f_cos;
                        const Float3 pt_glos = fwd_pt.glossy_f_cos;
                        const Float3 pt_tran = max(fwd_pt.f_cos - pt_diff - pt_glos, make_float3(0.0f));
                        const Bool pt_diff_only = !is_black(pt_diff) & is_black(pt_glos + pt_tran);
                        const Float next_min_pdf = select(
                            pt.min_bsdf_pdf, min(pt.min_bsdf_pdf, fwd_pdf_w), fwd_pdf_w > 0.0f);
                        $if(!would_filter_glossy_blur(qs, next_min_pdf)) {
                          const auto qs_minus = light_verts[s - 2u];
                          const Float3 dir_to_qsm = safe_normalize(qs_minus.p - qs.p);
                          ConnectionEvaluation at_qs{};
                          {
                            BidirCausticsScope qs_caustics{surf_ctx.kg, Bool{true}, Bool{true}};
                            at_qs = surface.evaluate_forward(
                                adjoint_importance, qs, qs_minus, w_yz, &pt);
                          }
                          $if(!is_black(at_qs.f_cos)) {
                            ReverseEvaluation qs_rev_eval{};
                            const Bool rev_refl =
                                Bool{surf_ctx.options.reflective_caustics} | !pt_diff_only;
                            const Bool rev_refr =
                                Bool{surf_ctx.options.refractive_caustics} | !pt_diff_only;
                            if (surf_ctx.options.has_filter_glossy) {
                              qs_rev_eval = surface.evaluate_reverse(
                                  adjoint_importance, qs, qs_minus, w_yz, dir_to_qsm, distance,
                                  rev_refl, rev_refr);
                            }
                            const Float3 qs_diff = at_qs.diffuse_f_cos;
                            const Float3 qs_glos = at_qs.glossy_f_cos;
                            const Float3 qs_tran =
                                max(at_qs.f_cos - qs_diff - qs_glos, make_float3(0.0f));
                            const auto eval_pt_lobe =
                                [&](const Float3 &pt_lobe_f, std::uint32_t pt_kind) noexcept -> Float3 {
                              Float3 term = make_float3(0.0f);
                              $if(!is_black(pt_lobe_f)) {
                                const Bool pt_seen_diff = pt_inc.diffuse_bounce() > 0u;
                                Bool pt_caust_ok = true;
                                if (!surf_ctx.options.reflective_caustics && pt_kind == 1u) {
                                  pt_caust_ok = !pt_seen_diff;
                                }
                                if (!surf_ctx.options.refractive_caustics && pt_kind == 2u) {
                                  pt_caust_ok = !pt_seen_diff;
                                }
                                const UInt d0 =
                                    pt_inc.diffuse_bounce() + UInt{pt_kind == 0u ? 1u : 0u};
                                const UInt g0 =
                                    pt_inc.glossy_bounce() + UInt{pt_kind == 1u ? 1u : 0u};
                                const UInt t0 =
                                    pt_inc.transmission_bounce() + UInt{pt_kind == 2u ? 1u : 0u};
                                $if(pt_caust_ok & lobe_counts_within_limits(d0, g0, t0)) {
                                  const Float3 q_filt = filter_camera_qs_connection(
                                      qs_diff, qs_glos, qs_tran, s,
                                      pt_seen_diff | Bool{pt_kind == 0u},
                                      d0, g0, t0, next_min_pdf, qs_rev_eval.cam_pdf_w);
                                  term = pt_lobe_f * q_filt;
                                };
                              };
                              return term;
                            };
                            const Float3 pair_f =
                                eval_pt_lobe(pt_diff, 0u) + eval_pt_lobe(pt_glos, 1u) +
                                eval_pt_lobe(pt_tran, 2u);
                            const Float3 L_raw = sanitize_radiance(
                                pt.beta * pair_f * qs.beta / d2, allow_signed);
                            $if(!is_zero_radiance(L_raw, allow_signed)) {
                              submit({pt, qs.p, qs.inst_id, qs.prim_id, Bool{false}, 1u}, [&] {
                                Float mis_w = 1.0f;
                                if (apply_mis) {
                                  const auto pt_rev = surface.evaluate_reverse(
                                      physical_radiance, pt, pt_minus, w_zy, dir_to_ptm, distance);
                                  if (!surf_ctx.options.has_filter_glossy) {
                                    qs_rev_eval = surface.evaluate_reverse(
                                        adjoint_importance, qs, qs_minus, w_yz, dir_to_qsm,
                                        distance, rev_refl, rev_refr);
                                  }
                                  Var<BidirVertexGpu> dummy_end{};
                                  const Float qs_rev =
                                      pt_target_pdf * qs_rev_eval.camera_branch_prob;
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
                };
                s += 1u;
              };
            },
            eval_in);
      };
    };

    const auto &res = surf_ctx.options.residency;
    const bool suspendable_callback =
        res.textures ||
        (res.geometry && surf_ctx.active_ao.ooc_miss_geometry.has_value());
    if (suspendable_callback) {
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
