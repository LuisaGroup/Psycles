#pragma once

#include "../transport/bidir/mis.h"
#include "../transport/bidir/walk.h"
#include "path.h"
#include "../transport/mlt/sampler.h"
#include "buffers.h"
#include "../../schedule/coro/subpath_walk.h"

namespace psycles::render::detail::bidir {

// The two walks share the original RNG sequence. Final strategy reduction
// reads both vertex sets only after the light path has terminated.
template<typename Vertices>
inline void veach_sample_bdpt_path(
    Vertices &cam_verts, Vertices &light_verts,
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    UInt min_len,
    UInt max_depth,
    UInt max_verts,
    const BufferVar<VeachVertexGpu> &out_verts,
    UInt out_base,
    Var<VeachPathHeaderGpu> &out_hdr,
    Float &out_total_w,
    PcgRngDsl &rng, PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none) noexcept {
  out_total_w = 0.0f;
  out_hdr.len = 0u;
  out_hdr.lum = 0.0f;
  out_hdr.radiance = make_float3(0.0f);

  const Float fx = rng.next_float() * cast<float>(cam.window_w);
  const Float fy = rng.next_float() * cast<float>(cam.window_h);
  const UInt cam_px = min(cast<luisa::uint>(fx), cam.window_w - 1u);
  const UInt cam_py = min(cast<luisa::uint>(fy), cam.window_h - 1u);
  const Float2 sub_u = make_float2(
      clamp(fx - cast<float>(cam_px), 0.0f, 0.99999994f),
      clamp(fy - cast<float>(cam_py), 0.0f, 0.99999994f));

  const SubpathRecorder walk{scene, surf_ctx, light_meta, params, cam, cuts};
  const auto cam_ray = bidir_camera_generate_ray(cam, cam_px, cam_py, sub_u);
  const UInt cam_cnt = walk.camera(cam_verts, cam_ray, max_verts, rng);
  const UInt light_cnt = walk.light(light_verts, max_verts, rng);

  // Sample a strategy from the combined reservoir only after both walks.
  auto consider_candidate = [&](Float3 contrib, UInt s, UInt t, Float2 pix_pos,
                                Bool use_sampled_v0, const Var<BidirVertexGpu> &sampled_v0) noexcept {
    contrib = sanitize_radiance(contrib);
    const Float w = max(0.0f, luminance(contrib));
    $if((w > 0.0f) & !isnan(w) & !isinf(w)) {
      out_total_w += w;
      $if(rng.next_float() * out_total_w < w) {
        out_hdr.len = s + t;
        out_hdr.radiance = contrib;
        out_hdr.lum = w;
        out_hdr.pixel = pix_pos;
        $if(t == 1u) {
          UInt k = 0u;
          $while(k < s) {
            out_verts.write(out_base + k, veach_from_bidir(light_verts[k]));
            k += 1u;
          };
          Var<VeachVertexGpu> vc{};
          vc.p = cam.cam_pos;
          vc.ng = cam.cam_forward;
          vc.ns = cam.cam_forward;
          vc.inst_id = kInvalidId;
          vc.prim_id = kInvalidId;
          vc.light_dist_idx = kInvalidId;
          vc.spec_eta = 1.0f;
          vc.packed_type_flags = pack_type_flags(kVertCamera, 0u);
          out_verts.write(out_base + s, vc);
        }
        $else {
          $if(use_sampled_v0) {
            out_verts.write(out_base + 0u, veach_from_bidir(sampled_v0));
          }
          $else {
            UInt k = 0u;
            $while(k < s) {
              out_verts.write(out_base + k, veach_from_bidir(light_verts[k]));
              k += 1u;
            };
          };
          UInt k = 0u;
          $while(k < t) {
            out_verts.write(out_base + s + k, veach_from_bidir(cam_verts[t - 1u - k]));
            k += 1u;
          };
        };
      };
    };
  };

  const UInt max_total = min(max_depth + 2u, UInt{kVeachMaxVerts});
  UInt t = 1u;
  $while(t <= cam_cnt) {
    const auto pt = cam_verts[t - 1u];
    const Bool pt_connectable =
        (unpack_type(pt.packed_type_flags) == kVertSurface) & !has_flag(pt, kFlagDelta);
    const UInt s_lim = min(light_cnt, max_total - t);
    Var<BidirVertexGpu> dummy_v0{};

    // s == 0
    $if((t >= min_len) & (t <= max_total) & has_flag(pt, kFlagEmissive)) {
      const Float3 L_raw = sanitize_radiance(
          bidir_eval_vertex_emission(
              scene, light_meta, pt.prim_id, pt.light_dist_idx, pt.ng, pt.wo,
              has_flag(pt, kFlagInfiniteLight), has_flag(pt, kFlagTwoSidedLight)) * pt.beta);
      $if(!is_black(L_raw)) {
        const auto pt_minus = cam_verts[t - 2u];
        const Float pt_rev = bidir_eval_light_origin_pdf(scene, light_meta, pt, pt_minus);
        const Float pt_minus_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, pt, pt_minus);
        const Float mis_w = connection_weight(
            light_meta, light_verts, cam_verts, dummy_v0, 0u, t,
            pt_rev, pt_minus_rev, 0.0f, 0.0f, has_flag(pt, kFlagDelta), Bool{false});
        consider_candidate(L_raw * mis_w, 0u, t, make_float2(fx, fy), Bool{false}, dummy_v0);
      };
    };

    // t == 1, s >= max(2, min_len - 1)
    $if(t == 1u) {
      UInt s = max(UInt{2u}, min_len - 1u);
      $while(s <= s_lim) {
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
                  const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, wi_to_cam, adjoint_importance);
                  f_cos = ev.f_cos;
                  $if(!is_black(f_cos)) {
                    const auto saved_wi = sd.wi;
                    sd.wi = wi_to_cam;
                    const auto rev_ev = bidir_bsdf_eval(surf_ctx, sd, pool, dir_to_qsm, physical_radiance);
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
                  Var<BidirVertexGpu> sampled_end{};
                  sampled_end.p = cw.cam_pos;
                  sampled_end.ng = cam.cam_forward;
                  sampled_end.ns = cam.cam_forward;
                  sampled_end.inst_id = kInvalidId;
                  sampled_end.prim_id = kInvalidId;
                  sampled_end.packed_type_flags = pack_type_flags(kVertCamera, 0u);
                  const Float qs_rev = bidir_eval_vertex_pdf_area(
                      scene, surf_ctx, params, cam, sampled_end, make_float3(0.0f), qs, physical_radiance);
                  const Float mis_w = connection_weight(
                      light_meta, light_verts, cam_verts, sampled_end, s, 1u,
                      0.0f, 0.0f, qs_rev, qs_minus_rev, Bool{false}, Bool{false});
                  consider_candidate(L_raw * mis_w, s, 1u, cw.pixel, Bool{false}, dummy_v0);
                };
              };
            };
          };
        };
        s += 1u;
      };
    }
    // t >= 2, s >= 1
    $elif(pt_connectable & (s_lim >= 1u)) {
      const auto pt_minus = cam_verts[t - 2u];
      const Float3 dir_to_ptm = safe_normalize(pt_minus.p - pt.p);

      // s == 1 (NEE), only if 1 + t >= min_len
      $if(1u + t >= min_len) {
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
                const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, li.wi, physical_radiance);
                f_cos = ev.f_cos;
                $if(!is_black(f_cos)) {
                  qs_rev = bidir_convert_pdf(ev.pdf_w, pt, sampled_end);
                  const auto saved_wi = sd.wi;
                  sd.wi = li.wi;
                  const auto rev_ev = bidir_bsdf_eval(surf_ctx, sd, pool, dir_to_ptm, adjoint_importance);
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
                const Float pt_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, sampled_end, pt);
                const Float mis_w = connection_weight(
                    light_meta, light_verts, cam_verts, sampled_end, 1u, t,
                    pt_rev, pt_minus_rev, qs_rev, 0.0f, Bool{false}, has_flag(sampled_end, kFlagDelta));
                consider_candidate(L_raw * mis_w, 1u, t, make_float2(fx, fy), Bool{true}, sampled_end);
              };
            };
          };
        };
      };

      // s >= 2 (surface-to-surface)
      UInt s = max(UInt{2u}, select(min_len - t, UInt{2u}, t >= min_len));
      $while(s <= s_lim) {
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
                    const Float mis_w = connection_weight(
                        light_meta, light_verts, cam_verts, dummy_v0, s, t,
                        pt_rev, pt_minus_rev, qs_rev, qs_minus_rev, Bool{false}, Bool{false});
                    consider_candidate(L_raw * mis_w, s, t, make_float2(fx, fy), Bool{false}, dummy_v0);
                  };
                };
              };
            };
          };
        };
        s += 1u;
      };
    };

    t += 1u;
  };
}

template<typename Vertices>
inline void veach_bootstrap_sample(
    Vertices &camera_vertices, Vertices &light_vertices,
    const std::shared_ptr<SceneData> &scene, CameraProjection proj, const BidirLightMeta &light_meta,
    const BufferFloat &boot_w, const BufferVar<VeachPathHeaderGpu> &boot_hdrs,
    const BufferVar<VeachVertexGpu> &boot_verts, const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam, UInt i, UInt batch_seed, UInt max_depth, UInt max_verts,
    PathCoroutineCutPolicy cuts) noexcept {
  BidirSurfaceContext surf_ctx{scene, params, proj};
  PcgRngDsl rng{dsl_mlt_boot_seed(batch_seed, i), i + 1u};
  Var<VeachPathHeaderGpu> hdr{};
  Float total_w = 0.0f;
  veach_sample_bdpt_path(
      camera_vertices, light_vertices, scene, surf_ctx, light_meta, params, cam,
      UInt{veach_mlt::kVeachIndirectMinLen}, max_depth, max_verts,
      boot_verts, i * kVeachMaxVerts, hdr, total_w, rng, cuts);
  boot_w.write(i, select(0.0f, total_w, !isnan(total_w) & !isinf(total_w)));
  boot_hdrs.write(i, hdr);
}

} // namespace psycles::render::detail::bidir
