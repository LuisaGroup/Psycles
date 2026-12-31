#pragma once

#include "../../samplers/pcg.h"
#include "../transport/bidir/connections.h"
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
    samplers::pcg::Stream &rng, PathCoroutineCutPolicy cuts = PathCoroutineCutPolicy::none) noexcept {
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
  Float2 u_lens = make_float2(0.0f);
  $if(cam.has_dof != 0u) {
    u_lens = rng.next_float2();
  };
  const UInt prop_hash = rng.state;
  const auto cam_ray = bidir_camera_generate_ray(cam, cam_px, cam_py, sub_u, u_lens);
  const UInt cam_cnt = walk.camera(
      cam_verts, cam_ray, max_verts, rng, nullptr, nullptr,
      prop_hash ^ 0x9e3779b9u, UInt{0u}, UInt{0u}, false, true);
  const UInt light_cnt = walk.light(
      light_verts, max_verts, rng, prop_hash ^ 0x85ebca6bu, UInt{0u}, true);

  const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
  // Veach estimates a path-space target. Keep the reservoir and the
  // mutation acceptance densities on the same unbounded measure.
  auto consider_candidate = [&](Float3 contrib, Float3 conn_tr, UInt s, UInt t, Float2 pix_pos,
                                Bool use_sampled_v0, const Var<BidirVertexGpu> &sampled_v0,
                                Float3 t1_cam_pos) noexcept {
    contrib = sanitize_radiance(contrib, allow_signed);
    const Float w = max(0.0f, luminance(allow_signed ? abs(contrib) : contrib));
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
            auto v = veach_from_bidir(light_verts[k]);
            v.portal_seg_beta = select(
                conn_tr,
                light_verts[min(k + 1u, s - 1u)].portal_seg_beta,
                k + 1u < s);
            out_verts.write(out_base + k, v);
            k += 1u;
          };
          Var<VeachVertexGpu> vc{};
          vc.p = t1_cam_pos;
          vc.ng = cam.cam_forward;
          vc.ns = cam.cam_forward;
          vc.inst_id = kInvalidId;
          vc.prim_id = kInvalidId;
          vc.light_dist_idx = kInvalidId;
          vc.spec_eta = 1.0f;
          vc.portal_seg_beta = make_float3(1.0f);
          vc.packed_type_flags = pack_type_flags(kVertCamera, 0u);
          out_verts.write(out_base + s, vc);
        }
        $else {
          $if(use_sampled_v0) {
            auto v0_v = veach_from_bidir_camera(sampled_v0);
            const auto v1_b = cam_verts[t - 1u];
            v0_v.incident_history = v1_b.incident_history;
            v0_v.portal_seg_beta = conn_tr;
            out_verts.write(out_base + 0u, v0_v);
          }
          $else {
            UInt k = 0u;
            $while(k < s) {
              auto v = veach_from_bidir(light_verts[k]);
              v.portal_seg_beta = select(
                  conn_tr,
                  light_verts[min(k + 1u, s - 1u)].portal_seg_beta,
                  k + 1u < s);
              out_verts.write(out_base + k, v);
              k += 1u;
            };
          };
          UInt k = 0u;
          $while(k < t) {
            out_verts.write(out_base + s + k, veach_from_bidir_camera(cam_verts[t - 1u - k]));
            k += 1u;
          };
        };
      };
    };
  };

  const ConnectionRecorder<Vertices> connect{
      scene, surf_ctx, light_meta, params, cam, cam_verts, light_verts, true, {prop_hash, 0u}};
  const UInt max_total = min(max_depth + 2u, UInt{kVeachMaxVerts});
  UInt t = 1u;
  $while(t <= cam_cnt) {
    maybe_suspend(cuts, "veach_boot_connect_t");
    const auto pt = cam_verts[t - 1u];
    const Bool pt_connectable =
        (unpack_type(pt.packed_type_flags) == kVertSurface) & !has_flag(pt, kFlagDelta);
    const UInt s_lim = min(connection_limit(light_meta, light_cnt), max_total - t);
    Var<BidirVertexGpu> dummy_v0{};

    // s == 0
    $if((t >= min_len) & (t <= max_total) & has_flag(pt, kFlagEmissive)) {
      connect.emission(pt, t, [&](const Contribution &value) {
        consider_candidate(value.rgb, value.transmittance, 0u, t, make_float2(fx, fy), Bool{false}, dummy_v0, make_float3(0.0f));
      });
    };

    // t == 1, s >= max(2, min_len - 1)
    $if(t == 1u) {
      UInt s = max(UInt{2u}, min_len - 1u);
      $while(s <= s_lim) {
        maybe_suspend(cuts, "veach_boot_connect_cam");
        connect.camera(s, rng, [&](const Contribution &value, const auto &cw) {
          consider_candidate(value.rgb, value.transmittance, s, 1u, cw.pixel, Bool{false}, dummy_v0, cw.cam_pos);
        });
        s += 1u;
      };
    }
    // t >= 2, s >= 1
    $elif(pt_connectable & (s_lim >= 1u)) {
      const auto pt_minus = cam_verts[t - 2u];
      const Float3 dir_to_ptm = safe_normalize(pt_minus.p - pt.p);

      // s == 1 (NEE), only if 1 + t >= min_len
      $if(1u + t >= min_len) {
        maybe_suspend(cuts, "veach_boot_connect_light");
        connect.light(pt, pt_minus, dir_to_ptm, t, rng, [&](const Contribution &value, const auto &sampled_end) {
          consider_candidate(value.rgb, value.transmittance, 1u, t, make_float2(fx, fy), Bool{true}, sampled_end, make_float3(0.0f));
        });
      };

      // s >= 2 (surface-to-surface)
      UInt s = max(UInt{2u}, select(min_len - t, UInt{2u}, t >= min_len));
      $while(s <= s_lim) {
        maybe_suspend(cuts, "veach_boot_connect_surf");
        connect.surfaces(pt, pt_minus, dir_to_ptm, s, t, [&](const Contribution &value) {
          consider_candidate(value.rgb, value.transmittance, s, t, make_float2(fx, fy), Bool{false}, dummy_v0, make_float3(0.0f));
        });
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
    PathCoroutineCutPolicy cuts,
    BidirSurfaceContextOptions surf_opts = {}) noexcept {
  BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts.without_lod_telemetry()};
  samplers::pcg::Stream rng{mlt_boot_seed(batch_seed, i), i + 1u};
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
