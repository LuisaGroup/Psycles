#pragma once

#include "core_dsl.h"
#include "wavefront.h"

namespace psycles::luisa_backend::detail::bidir {

// Fused 2-SVM connection evaluation for coalesced SoA wavefront BDPT / MMLT.
// - s == 0: zero SVM, atomically adds directly into out_cam_rgb[cam_target_idx].
// - s >= 1: at most 1 SVM at pt and 1 SVM at qs (reverse PDFs extracted in-callback),
//           zero SVM inside MIS, enqueues shadow ray into shadow_items.
template <typename SamplerT>
inline void bidir_connect_wf_enqueue(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const BufferVar<BidirVertexGpu> &light_verts,
    UInt light_base,
    const BufferVar<BidirVertexGpu> &cam_verts,
    UInt cam_base,
    UInt vert_stride,
    UInt s,
    UInt t,
    Bool disable_mis,
    Bool use_pixel_splat,
    UInt cam_target_idx,
    const BufferVar<float> &out_cam_rgb,
    const BufferVar<WfShadowItemGpu> &shadow_items,
    const BufferVar<luisa::uint> &shadow_count,
    UInt shadow_count_off,
    UInt shadow_cap,
    SamplerT &sampler,
    UInt &out_splat_px,
    UInt &out_splat_py,
    Bool &out_is_splat) noexcept {
  out_is_splat = false;
  $if((t > 0u) & (s + t >= 2u) & !((s == 1u) & (t == 1u))) {
    Var<BidirVertexGpu> sampled_end{};

    // Case 1: s == 0 (camera hit emitter or environment)
    $if(s == 0u) {
      const auto pt = cam_verts.read(cam_base + (t - 1u) * vert_stride);
      Float3 L_raw = make_float3(0.0f);
      $if(has_flag(pt, kFlagEmissive)) {
        L_raw = bidir_eval_vertex_emission(
                    scene, light_meta, pt.prim_id, pt.light_dist_idx, pt.ng, pt.wo,
                    has_flag(pt, kFlagInfiniteLight), has_flag(pt, kFlagTwoSidedLight)) * pt.beta;
      };
      L_raw = sanitize_radiance(L_raw);
      $if(!is_black(L_raw)) {
        Float mis_w = 1.0f;
        $if(!disable_mis) {
          Float pt_rev = 0.0f;
          Float pt_minus_rev = 0.0f;
          $if(t >= 2u) {
            const auto pt_minus = cam_verts.read(cam_base + (t - 2u) * vert_stride);
            pt_rev = bidir_eval_light_origin_pdf(scene, light_meta, pt, pt_minus);
            pt_minus_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, pt, pt_minus);
          };
          mis_w = connection_weight(
              light_meta, StridedVertices{light_verts, light_base, vert_stride},
              StridedVertices{cam_verts, cam_base, vert_stride},
              sampled_end, s, t, pt_rev, pt_minus_rev, 0.0f, 0.0f,
              has_flag(pt, kFlagDelta), Bool{false});
        };
        wf_atomic_add_rgb3(out_cam_rgb, cam_target_idx, sanitize_radiance(L_raw * mis_w));
      };
    }
    // Case 2: t == 1 (light subpath connects directly to camera)
    $elif(t == 1u) {
      const auto qs = light_verts.read(light_base + (s - 1u) * vert_stride);
      $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta)) {
        const auto cw = bidir_camera_sample_wi(cam, qs.p);
        $if(cw.valid & (cw.dist > 1.0e-5f)) {
          const Float3 wi_to_cam = -cw.wi_from_cam;
          Float3 f_cos = make_float3(0.0f);
          Float qs_minus_rev = 0.0f;
          const Bool has_qs_minus = s >= 2u;
          Var<BidirVertexGpu> qs_minus{};
          Float3 dir_to_qsm = make_float3(0.0f);
          $if(has_qs_minus) {
            qs_minus = light_verts.read(light_base + (s - 2u) * vert_stride);
            dir_to_qsm = safe_normalize(qs_minus.p - qs.p);
          };

          bidir_with_surface_svm(
              scene, surf_ctx, params, qs.inst_id, qs.prim_id, qs.bary, qs.wo,
              [&](cycles_svm::ShaderData &sd,
                  const cycles_svm::ClosurePool &pool,
                  const cycles_svm::TransformState &,
                  const cycles_svm::TriangleVertices &,
                  const cycles_svm::TriangleNormals &,
                  Bool) noexcept {
                const auto ev = bidir_bsdf_eval(
                    surf_ctx, sd, pool, wi_to_cam, adjoint_importance);
                f_cos = ev.f_cos;
                $if(has_qs_minus & !is_black(f_cos)) {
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
              sampled_end.p = cw.cam_pos;
              sampled_end.ng = cam.cam_forward;
              sampled_end.ns = cam.cam_forward;
              sampled_end.inst_id = kInvalidId;
              sampled_end.prim_id = kInvalidId;
              sampled_end.packed_type_flags = pack_type_flags(kVertCamera, 0u);
              Float mis_w = 1.0f;
              $if(!disable_mis) {
                const Float qs_rev = bidir_eval_vertex_pdf_area(
                    scene, surf_ctx, params, cam, sampled_end, make_float3(0.0f), qs, physical_radiance);
                mis_w = connection_weight(
                    light_meta, StridedVertices{light_verts, light_base, vert_stride},
                    StridedVertices{cam_verts, cam_base, vert_stride},
                    sampled_end, s, t, 0.0f, 0.0f, qs_rev, qs_minus_rev,
                    Bool{false}, Bool{false});
              };
              const Float3 contrib = sanitize_radiance(L_raw * mis_w);
              $if(!is_black(contrib)) {
                out_splat_px = cw.px;
                out_splat_py = cw.py;
                out_is_splat = true;
                const UInt pix_idx = cw.py * cam.window_w + cw.px;
                const UInt target = select(cam_target_idx, pix_idx, use_pixel_splat);
                wf_enqueue_shadow(
                    shadow_items, shadow_count, shadow_count_off, shadow_cap,
                    qs.p, qs.ng, qs.inst_id, qs.prim_id,
                    cw.cam_pos, kInvalidId, kInvalidId, Bool{false},
                    target, use_pixel_splat, contrib);
              };
            };
          };
        };
      };
    }
    // Case 3: s == 1, t >= 2 (Next-event estimation)
    $elif(s == 1u) {
      const auto pt = cam_verts.read(cam_base + (t - 1u) * vert_stride);
      $if((unpack_type(pt.packed_type_flags) == kVertSurface) & !has_flag(pt, kFlagDelta)) {
        const Float u_light = sampler.next_float();
        const Float2 u_2d = sampler.next_float2();
        const auto li = bidir_light_sample_li(scene, light_meta, pt.p, u_light, u_2d);
        $if(li.valid & (li.pdf_solid > 0.0f)) {
          UInt lflags = kFlagEmissive;
          $if(li.is_delta) { lflags |= kFlagDelta; };
          $if(li.is_infinite) { lflags |= kFlagInfiniteLight; };
          $if(li.two_sided) { lflags |= kFlagTwoSidedLight; };
          sampled_end.p = li.light_p;
          sampled_end.ng = li.light_ng;
          sampled_end.ns = li.light_ng;
          sampled_end.pdf_fwd = select(li.pdf_pos, li.pdf_dir, li.is_infinite);
          sampled_end.inst_id = kInvalidId;
          sampled_end.prim_id = li.light_prim;
          sampled_end.light_dist_idx = li.shader_id;
          sampled_end.packed_type_flags = pack_type_flags(kVertLight, lflags);

          const Bool has_pt_minus = t >= 2u;
          Var<BidirVertexGpu> pt_minus{};
          Float3 dir_to_ptm = make_float3(0.0f);
          $if(has_pt_minus) {
            pt_minus = cam_verts.read(cam_base + (t - 2u) * vert_stride);
            dir_to_ptm = safe_normalize(pt_minus.p - pt.p);
          };

          Float3 f_cos = make_float3(0.0f);
          Float qs_rev = 0.0f;
          Float pt_minus_rev = 0.0f;
          bidir_with_surface_svm(
              scene, surf_ctx, params, pt.inst_id, pt.prim_id, pt.bary, pt.wo,
              [&](cycles_svm::ShaderData &sd,
                  const cycles_svm::ClosurePool &pool,
                  const cycles_svm::TransformState &,
                  const cycles_svm::TriangleVertices &,
                  const cycles_svm::TriangleNormals &,
                  Bool) noexcept {
                const auto ev = bidir_bsdf_eval(
                    surf_ctx, sd, pool, li.wi, physical_radiance);
                f_cos = ev.f_cos;
                $if(!is_black(f_cos)) {
                  qs_rev = bidir_convert_pdf(ev.pdf_w, pt, sampled_end);
                  $if(has_pt_minus) {
                    const auto saved_wi = sd.wi;
                    sd.wi = li.wi;
                    const auto rev_ev = bidir_bsdf_eval(
                        surf_ctx, sd, pool, dir_to_ptm, adjoint_importance);
                    sd.wi = saved_wi;
                    pt_minus_rev = bidir_convert_pdf(rev_ev.pdf_w, pt, pt_minus);
                  };
                };
              });

          $if(!is_black(f_cos)) {
            const Float3 L_raw = sanitize_radiance(pt.beta * f_cos * li.Le / li.pdf_solid);
            $if(!is_black(L_raw)) {
              Float mis_w = 1.0f;
              $if(!disable_mis) {
                const Float pt_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, sampled_end, pt);
                mis_w = connection_weight(
                    light_meta, StridedVertices{light_verts, light_base, vert_stride},
                    StridedVertices{cam_verts, cam_base, vert_stride},
                    sampled_end, s, t, pt_rev, pt_minus_rev, qs_rev, 0.0f,
                    Bool{false}, has_flag(sampled_end, kFlagDelta));
              };
              const Float3 contrib = sanitize_radiance(L_raw * mis_w);
              $if(!is_black(contrib)) {
                const UInt prim1 = select(li.light_prim, UInt{kInvalidId}, (li.light_prim & kAnalyticLightTag) != 0u);
                wf_enqueue_shadow(
                    shadow_items, shadow_count, shadow_count_off, shadow_cap,
                    pt.p, pt.ng, pt.inst_id, pt.prim_id,
                    li.light_p, kInvalidId, prim1, li.is_infinite,
                    cam_target_idx, Bool{false}, contrib);
              };
            };
          };
        };
      };
    }
    // Case 4: s >= 2, t >= 2 (surface-to-surface connection)
    $else {
      const auto pt = cam_verts.read(cam_base + (t - 1u) * vert_stride);
      const auto qs = light_verts.read(light_base + (s - 1u) * vert_stride);
      $if((unpack_type(pt.packed_type_flags) == kVertSurface) & !has_flag(pt, kFlagDelta) &
          (unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta)) {
        const Float3 d = qs.p - pt.p;
        const Float d2 = dot(d, d);
        $if(d2 > 1.0e-10f) {
          const Float3 w_zy = d * rsqrt(d2);
          const Float3 w_yz = -w_zy;
          const auto pt_minus = cam_verts.read(cam_base + (t - 2u) * vert_stride);
          const auto qs_minus = light_verts.read(light_base + (s - 2u) * vert_stride);
          const Float3 dir_to_ptm = safe_normalize(pt_minus.p - pt.p);
          const Float3 dir_to_qsm = safe_normalize(qs_minus.p - qs.p);

          Float3 f_pt_cos = make_float3(0.0f);
          Float qs_rev = 0.0f;
          Float pt_minus_rev = 0.0f;
          bidir_with_surface_svm(
              scene, surf_ctx, params, pt.inst_id, pt.prim_id, pt.bary, pt.wo,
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
            bidir_with_surface_svm(
                scene, surf_ctx, params, qs.inst_id, qs.prim_id, qs.bary, qs.wo,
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
                Float mis_w = 1.0f;
                $if(!disable_mis) {
                  mis_w = connection_weight(
                      light_meta, StridedVertices{light_verts, light_base, vert_stride},
                      StridedVertices{cam_verts, cam_base, vert_stride},
                      sampled_end, s, t, pt_rev, pt_minus_rev, qs_rev, qs_minus_rev,
                      Bool{false}, Bool{false});
                };
                const Float3 contrib = sanitize_radiance(L_raw * mis_w);
                $if(!is_black(contrib)) {
                  wf_enqueue_shadow(
                      shadow_items, shadow_count, shadow_count_off, shadow_cap,
                      pt.p, pt.ng, pt.inst_id, pt.prim_id,
                      qs.p, qs.inst_id, qs.prim_id, Bool{false},
                      cam_target_idx, Bool{false}, contrib);
                };
              };
            };
          };
        };
      };
    };
  };
}

} // namespace psycles::luisa_backend::detail::bidir
