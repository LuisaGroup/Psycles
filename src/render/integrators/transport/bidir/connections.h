// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "mis.h"
#include "pdf.h"
#include "traversal.h"

namespace psycles::render::detail::bidir {

// Evaluate one visible connection at a time. BDPT chooses the debug
// strategies and accumulates the result. Veach bootstrap instead samples
// the strategy reservoir as candidates arrive, sharing its RNG with NEE.
// Keep both reductions outside the material callbacks.
template<typename Vertices>
struct ConnectionRecorder {
  const std::shared_ptr<SceneData> &scene;
  const BidirSurfaceContext &surf_ctx;
  const BidirLightMeta &light_meta;
  const Var<RenderKernelParameters> &params;
  const Var<BidirCameraParams> &cam;
  const Vertices &cam_verts;
  const Vertices &light_verts;
  bool apply_mis;

  template<typename Emit>
  void emission(const Var<BidirVertexGpu> &pt, const UInt &t, Emit emit) const noexcept {
    const Float3 L_raw = sanitize_radiance(
        bidir_eval_vertex_emission(
            scene, light_meta, pt.prim_id, pt.light_dist_idx, pt.ng, pt.wo,
            has_flag(pt, kFlagInfiniteLight), has_flag(pt, kFlagTwoSidedLight)) * pt.beta);
    $if(!is_black(L_raw)) {
      Float mis_w = 1.0f;
      if (apply_mis) {
        const auto pt_minus = cam_verts[t - 2u];
        const Float pt_rev = bidir_eval_light_origin_pdf(scene, light_meta, pt, pt_minus);
        const Float pt_minus_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, pt, pt_minus);
        Var<BidirVertexGpu> dummy_end{};
        mis_w = connection_weight(
            light_meta, light_verts, cam_verts, dummy_end, 0u, t,
            pt_rev, pt_minus_rev, 0.0f, 0.0f,
            has_flag(pt, kFlagDelta), Bool{false});
      }
      emit(L_raw * mis_w);
    };
  }

  template<typename Emit>
  void camera(const UInt &s, Emit emit) const noexcept {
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
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &,
                const shaders::TriangleVertices &,
                const shaders::TriangleNormals &,
                Bool) noexcept {
              const auto ev = bidir_bsdf_eval(
                  surf_ctx, sd, pool, wi_to_cam, adjoint_importance);
              f_cos = ev.f_cos;
              $if(!is_black(f_cos)) {
                const auto saved_wi = sd.wi;
                sd.wi = wi_to_cam;
                const auto rev_ev = bidir_bsdf_eval(
                    surf_ctx, sd, pool, dir_to_qsm, physical_radiance);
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
              Float mis_w = 1.0f;
              if (apply_mis) {
                Var<BidirVertexGpu> sampled_end{};
                sampled_end.p = cw.cam_pos;
                sampled_end.ng = cam.cam_forward;
                sampled_end.ns = cam.cam_forward;
                sampled_end.inst_id = kInvalidId;
                sampled_end.prim_id = kInvalidId;
                sampled_end.packed_type_flags = pack_type_flags(kVertCamera, 0u);
                const Float qs_rev = bidir_eval_vertex_pdf_area(
                    scene, surf_ctx, params, cam, sampled_end, make_float3(0.0f), qs, physical_radiance);
                mis_w = connection_weight(
                    light_meta, light_verts, cam_verts, sampled_end, s, 1u,
                    0.0f, 0.0f, qs_rev, qs_minus_rev,
                    Bool{false}, Bool{false});
              }
              emit(L_raw * mis_w, cw);
            };
          };
        };
      };
    };
  }

  template<typename Emit>
  void light(const Var<BidirVertexGpu> &pt, const Var<BidirVertexGpu> &pt_minus,
             const Float3 &dir_to_ptm, const UInt &t, PcgRngDsl &rng, Emit emit) const noexcept {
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
          [&](shaders::ShaderData &sd,
              const shaders::ClosurePool &pool,
              const shaders::TransformState &,
              const shaders::TriangleVertices &,
              const shaders::TriangleNormals &,
              Bool) noexcept {
            const auto ev = bidir_bsdf_eval(
                surf_ctx, sd, pool, li.wi, physical_radiance);
            f_cos = ev.f_cos;
            $if(!is_black(f_cos)) {
              qs_rev = bidir_convert_pdf(ev.pdf_w, pt, sampled_end);
              const auto saved_wi = sd.wi;
              sd.wi = li.wi;
              const auto rev_ev = bidir_bsdf_eval(
                  surf_ctx, sd, pool, dir_to_ptm, adjoint_importance);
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
            Float mis_w = 1.0f;
            if (apply_mis) {
              const Float pt_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, sampled_end, pt);
              mis_w = connection_weight(
                  light_meta, light_verts, cam_verts, sampled_end, 1u, t,
                  pt_rev, pt_minus_rev, qs_rev, 0.0f,
                  Bool{false}, has_flag(sampled_end, kFlagDelta));
            }
            emit(L_raw * mis_w, sampled_end);
          };
        };
      };
    };
  }

  template<typename Emit>
  void surfaces(const Var<BidirVertexGpu> &pt, const Var<BidirVertexGpu> &pt_minus,
                const Float3 &dir_to_ptm, const UInt &s, const UInt &t, Emit emit) const noexcept {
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
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &,
                const shaders::TriangleVertices &,
                const shaders::TriangleNormals &,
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
              [&](shaders::ShaderData &sd,
                  const shaders::ClosurePool &pool,
                  const shaders::TransformState &,
                  const shaders::TriangleVertices &,
                  const shaders::TriangleNormals &,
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
                Float mis_w = 1.0f;
                if (apply_mis) {
                  Var<BidirVertexGpu> dummy_end{};
                  mis_w = connection_weight(
                      light_meta, light_verts, cam_verts, dummy_end, s, t,
                      pt_rev, pt_minus_rev, qs_rev, qs_minus_rev,
                      Bool{false}, Bool{false});
                }
                emit(L_raw * mis_w);
              };
            };
          };
        };
      };
    };
  }
};

} // namespace psycles::render::detail::bidir
