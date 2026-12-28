// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "history.h"
#include "light.h"

namespace psycles::render::detail::bidir {

// s == 1 draws its own light from the receiver. A rejected emission
// sample on the independent light walk cannot remove that strategy.
[[nodiscard]] inline UInt connection_limit(const BidirLightMeta &lights, const UInt &walk_length) noexcept {
  if (lights.light_dist_count == 0u) { return walk_length; }
  return max(walk_length, 1u);
}

inline void set_camera_endpoint(Var<BidirVertexGpu> &v, const Var<BidirCameraParams> &cam,
                                const Float3 &p) noexcept {
  v.p = p;
  v.ng = cam.cam_forward;
  v.ns = cam.cam_forward;
  v.inst_id = kInvalidId;
  v.prim_id = kInvalidId;
  v.portal_seg_beta = make_float3(1.0f);
  v.packed_type_flags = pack_type_flags(
      kVertCamera, select(0u, kFlagDelta, cam.is_ortho != 0u));
}

// Emission and direct sampling use the same endpoint flags and area
// measure. Infinite lights keep their directional density.
template<typename LightSample>
inline void set_light_endpoint(Var<BidirVertexGpu> &v, const LightSample &sample,
                               const Float3 &p, const Float3 &ng) noexcept {
  UInt flags = kFlagEmissive;
  $if(sample.is_delta) { flags |= kFlagDelta; };
  $if(sample.is_infinite) { flags |= kFlagInfiniteLight; };
  $if(sample.two_sided) { flags |= kFlagTwoSidedLight; };
  $if(!sample.use_mis & !sample.is_delta) { flags |= kFlagCameraOnlyEmission; };
  v.p = p;
  v.ng = ng;
  v.ns = ng;
  v.emission = sample.Le;
  v.pdf_fwd = select(sample.pdf_pos, sample.pdf_dir, sample.is_infinite);
  v.inst_id = sample.shadow_inst;
  v.prim_id = select(sample.light_prim, sample.shadow_prim, sample.shadow_inst != kInvalidId);
  v.light_dist_idx = select(
      sample.shader_flags,
      (sample.shader_id & UInt{shaders::shader_mask}) |
          (sample.shader_flags & UInt{~shaders::shader_mask}),
      sample.shader_id != kInvalidId);
  v.portal_seg_beta = make_float3(1.0f);
  v.packed_type_flags = pack_type_flags(kVertLight, flags);
}

[[nodiscard]] inline Var<BidirVertexGpu> camera_endpoint(
    const Var<BidirCameraParams> &cam,
    const Var<BidirCameraRay> &cam_ray,
    std::optional<UInt> max_bounces = std::nullopt) noexcept {
  Var<BidirVertexGpu> v0{};
  set_camera_endpoint(v0, cam, cam_ray.lens_pos);
  v0.scattered_history =
      (max_bounces ? SurfaceHistory::camera(*max_bounces) : SurfaceHistory::camera()).bits;
  v0.wo = make_float3(0.0f);
  v0.beta = make_float3(1.0f);
  v0.pdf_fwd = 1.0f;
  v0.pdf_rev = 0.0f;
  v0.spec_eta = 1.0f;
  v0.light_dist_idx = kInvalidId;
  v0.min_bsdf_pdf = std::numeric_limits<float>::max();
  return v0;
}

// Draws belong to the sampler. A valid emission sample supplies the same
// endpoint density and initial throughput for every light subpath.
template<typename Begin>
inline void start_emitter(const std::shared_ptr<SceneData> &scene, const BidirLightMeta &light_meta,
                          const Var<RenderKernelParameters> &params, const Float &u_l,
                          const Float2 &u_p, const Float2 &u_d, Begin &&begin) noexcept {
  const auto le = bidir_light_sample_le(scene, light_meta, params, u_l, u_p, u_d);
  $if(le.valid & (le.pdf_pos > 0.0f) & (le.pdf_dir > 0.0f)) {
    const Bool linked_shadow =
        scene->has_shadow_links
            ? ((le.light_obj != kInvalidId) & uses_linked_shadows(*scene, le.light_obj))
            : Bool{false};
    $if(!linked_shadow) {
      const Float cos_l = select(max(0.0f, dot(le.ng, le.dir)),
                                 abs(dot(le.ng, le.dir)), le.two_sided);
      const Float cos_f = select(cos_l, 1.0f, le.is_infinite | le.is_delta);
      const Float3 beta0 = le.Le * (cos_f / (le.pdf_pos * le.pdf_dir));
      $if(is_finite3(beta0) & !is_black(beta0)) {
        Var<BidirVertexGpu> lv0{};
        set_light_endpoint(lv0, le, le.origin, le.ng);
        lv0.scattered_history = SurfaceHistory::emitter().bits;
        lv0.wo = le.dir;
        lv0.beta = beta0;
        lv0.pdf_rev = 0.0f;
        lv0.spec_eta = 1.0f;
        begin(le, lv0);
      };
    };
  };
}

} // namespace psycles::render::detail::bidir
