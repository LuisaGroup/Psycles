#pragma once

#include "connection_surface.h"
#include "endpoints.h"
#include "pdf.h"
#include "wavefront.h"

namespace psycles::render::detail::bidir {

// Fused 2-SVM connection evaluation for coalesced SoA wavefront BDPT / MMLT.
// - s == 0: zero SVM, atomically adds directly into out_cam_rgb[cam_target_idx].
// - s >= 1: at most 1 SVM at pt and 1 SVM at qs (reverse PDFs extracted in-callback),
//           zero SVM inside MIS, enqueues shadow ray into shadow_items.
template <typename SamplerT>
inline void bidir_connect_wf_enqueue(
    const std::shared_ptr<SceneData> &scene,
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
  const ConnectionSurface surface{scene, surf_ctx, params, /*use_recorded_position=*/false};
  out_is_splat = false;
  // Excluding (1, 1) guarantees a predecessor on the longer subpath in
  // both the sensor splat (s >= 2) and direct light (t >= 2) cases.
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
          const auto qs_minus = light_verts.read(light_base + (s - 2u) * vert_stride);
          const Float3 dir_to_qsm = safe_normalize(qs_minus.p - qs.p);
          const auto at_qs = surface.evaluate(
              adjoint_importance, qs, qs_minus, wi_to_cam, dir_to_qsm);

          $if(!is_black(at_qs.f_cos)) {
            const Float d2 = cw.dist * cw.dist;
            const Float3 L_raw = sanitize_radiance(qs.beta * at_qs.f_cos * (cw.we_splat / d2));
            $if(!is_black(L_raw)) {
              set_camera_endpoint(sampled_end, cam, cw.cam_pos);
              Float mis_w = 1.0f;
              $if(!disable_mis) {
                const Float qs_rev = bidir_eval_vertex_pdf_area(
                    scene, surf_ctx, params, cam, sampled_end, make_float3(0.0f), qs, physical_radiance);
                mis_w = connection_weight(
                    light_meta, StridedVertices{light_verts, light_base, vert_stride},
                    StridedVertices{cam_verts, cam_base, vert_stride},
                    sampled_end, s, t, 0.0f, 0.0f, qs_rev, at_qs.previous_pdf,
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
          set_light_endpoint(sampled_end, li, li.light_p, li.light_ng);

          const auto pt_minus = cam_verts.read(cam_base + (t - 2u) * vert_stride);
          const Float3 dir_to_ptm = safe_normalize(pt_minus.p - pt.p);
          const auto at_pt = surface.evaluate(
              physical_radiance, pt, pt_minus, li.wi, dir_to_ptm, &sampled_end);

          $if(!is_black(at_pt.f_cos)) {
            const Float3 L_raw = sanitize_radiance(pt.beta * at_pt.f_cos * li.Le / li.pdf_solid);
            $if(!is_black(L_raw)) {
              Float mis_w = 1.0f;
              $if(!disable_mis) {
                const Float pt_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, sampled_end, pt);
                mis_w = connection_weight(
                    light_meta, StridedVertices{light_verts, light_base, vert_stride},
                    StridedVertices{cam_verts, cam_base, vert_stride},
                    sampled_end, s, t, pt_rev, at_pt.previous_pdf, at_pt.target_pdf, 0.0f,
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

          const auto at_pt = surface.evaluate(
              physical_radiance, pt, pt_minus, w_zy, dir_to_ptm, &qs);

          $if(!is_black(at_pt.f_cos)) {
            const auto at_qs = surface.evaluate(
                adjoint_importance, qs, qs_minus, w_yz, dir_to_qsm, &pt);

            $if(!is_black(at_qs.f_cos)) {
              const Float3 L_raw = sanitize_radiance(pt.beta * at_pt.f_cos * at_qs.f_cos * qs.beta / d2);
              $if(!is_black(L_raw)) {
                Float mis_w = 1.0f;
                $if(!disable_mis) {
                  mis_w = connection_weight(
                      light_meta, StridedVertices{light_verts, light_base, vert_stride},
                      StridedVertices{cam_verts, cam_base, vert_stride},
                      sampled_end, s, t, at_qs.target_pdf, at_pt.previous_pdf,
                      at_pt.target_pdf, at_qs.previous_pdf,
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

} // namespace psycles::render::detail::bidir
