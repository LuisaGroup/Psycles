// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../../samplers/pcg.h"
#include "mis.h"
#include "connection_surface.h"
#include "endpoints.h"
#include "pdf.h"
#include "traversal.h"

namespace psycles::render::detail::bidir {

struct ConnectionSegment {
  const Var<BidirVertexGpu> &source;
  Float3 end;
  UInt instance;
  UInt primitive;
  Bool infinite;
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
      emit(edge, sanitize_radiance(weighted()), args...);
    } else {
      const auto &v = edge.source;
      const Bool clear = bidir_test_visibility(
          scene, v.p, v.ng, v.inst_id, v.prim_id, edge.end, make_float3(0.0f),
          edge.instance, edge.primitive, edge.infinite);
      $if(clear) { emit(weighted(), args...); };
    }
  }

  template<typename Emit>
  void emission(const Var<BidirVertexGpu> &pt, const UInt &t, Emit emit) const noexcept {
    const Float3 L_raw = sanitize_radiance(pt.emission * pt.beta);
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
        const auto at_qs = surface.evaluate(
            adjoint_importance, qs, qs_minus, wi_to_cam, dir_to_qsm, cw.dist);
        $if(!is_black(at_qs.f_cos)) {
          const Float d2 = cw.dist * cw.dist;
          const Float3 L_raw = sanitize_radiance(qs.beta * at_qs.f_cos * (cw.we_splat / d2));
          $if(!is_black(L_raw)) {
            submit({qs, cw.cam_pos, kInvalidId, kInvalidId, Bool{false}}, [&] {
              Float mis_w = 1.0f;
              if (apply_mis) {
                Var<BidirVertexGpu> sampled_end{};
                set_camera_endpoint(sampled_end, cam, cw.cam_pos);
                const Float qs_rev = camera_pdf_area(cam, sampled_end, qs);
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
    };
  }

  template<typename Sampler, typename Emit>
  void light(const Var<BidirVertexGpu> &pt, const Var<BidirVertexGpu> &pt_minus,
             const Float3 &dir_to_ptm, const UInt &t, Sampler &rng, Emit emit) const noexcept {
    const Float u_light = rng.next_float();
    const Float2 u_2d = rng.next_float2();
    const auto li = bidir_light_sample_li(scene, light_meta, params, pt.p, u_light, u_2d);
    $if(li.valid & (li.pdf_solid > 0.0f)) {
      Var<BidirVertexGpu> sampled_end{};
      set_light_endpoint(sampled_end, li, li.light_p, li.light_ng);
      const auto at_pt = surface.evaluate(
          physical_radiance, pt, pt_minus, li.wi, dir_to_ptm, li.dist, &sampled_end);

      $if(!is_black(at_pt.f_cos)) {
        const Float3 L_raw = sanitize_radiance(pt.beta * at_pt.f_cos * li.Le / li.pdf_solid);
        $if(!is_black(L_raw)) {
          const UInt prim1 = select(li.light_prim, UInt{kInvalidId}, (li.light_prim & kAnalyticLightTag) != 0u);
          submit({pt, li.light_p, kInvalidId, prim1, li.is_infinite}, [&] {
            Float mis_w = 1.0f;
            if (apply_mis) {
              const Float pt_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, sampled_end, pt);
              mis_w = connection_weight(
                  light_meta, light_verts, cam_verts, sampled_end, 1u, t,
                  pt_rev, at_pt.previous_pdf, at_pt.target_pdf, 0.0f,
                  Bool{false}, has_flag(sampled_end, kFlagDelta));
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
    const auto qs = light_verts[s - 1u];
    $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta)) {
      const Float3 d = qs.p - pt.p;
      const Float d2 = dot(d, d);
      $if(d2 > 1.0e-10f) {
        const Float distance = sqrt(d2);
        const Float3 w_zy = d * rsqrt(d2);
        const Float3 w_yz = -w_zy;
        const auto qs_minus = light_verts[s - 2u];
        const Float3 dir_to_qsm = safe_normalize(qs_minus.p - qs.p);

        const auto at_pt = surface.evaluate(
            physical_radiance, pt, pt_minus, w_zy, dir_to_ptm, distance, &qs);

        $if(!is_black(at_pt.f_cos)) {
          const auto at_qs = surface.evaluate(
              adjoint_importance, qs, qs_minus, w_yz, dir_to_qsm, distance, &pt);

          $if(!is_black(at_qs.f_cos)) {
            const Float3 L_raw = sanitize_radiance(pt.beta * at_pt.f_cos * at_qs.f_cos * qs.beta / d2);
            $if(!is_black(L_raw)) {
              submit({pt, qs.p, qs.inst_id, qs.prim_id, Bool{false}}, [&] {
                Float mis_w = 1.0f;
                if (apply_mis) {
                  Var<BidirVertexGpu> dummy_end{};
                  mis_w = connection_weight(
                      light_meta, light_verts, cam_verts, dummy_end, s, t,
                      at_qs.target_pdf, at_pt.previous_pdf, at_pt.target_pdf, at_qs.previous_pdf,
                      Bool{false}, Bool{false});
                }
                return L_raw * mis_w;
              }, emit);
            };
          };
        };
      };
    };
  }
};

} // namespace psycles::render::detail::bidir
