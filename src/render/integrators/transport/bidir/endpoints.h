// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "light.h"

namespace psycles::render::detail::bidir {

[[nodiscard]] inline Var<BidirVertexGpu> camera_endpoint(
    const Var<BidirCameraParams> &cam, const Var<BidirCameraRay> &cam_ray) noexcept {
  Var<BidirVertexGpu> v0{};
  v0.p = cam_ray.origin;
  v0.ng = cam.cam_forward;
  v0.ns = cam.cam_forward;
  v0.wo = make_float3(0.0f);
  v0.beta = make_float3(1.0f);
  v0.pdf_fwd = 1.0f;
  v0.pdf_rev = 0.0f;
  v0.spec_eta = 1.0f;
  v0.inst_id = kInvalidId;
  v0.prim_id = kInvalidId;
  v0.light_dist_idx = kInvalidId;
  v0.packed_type_flags = pack_type_flags(kVertCamera, 0u);
  return v0;
}

// Draws belong to the sampler. A valid emission sample supplies the same
// endpoint density and initial throughput for every light subpath.
template<typename Begin>
inline void start_emitter(const std::shared_ptr<SceneData> &scene, const BidirLightMeta &light_meta,
                          const Float &u_l, const Float2 &u_p, const Float2 &u_d, Begin &&begin) noexcept {
  const auto le = bidir_light_sample_le(scene, light_meta, u_l, u_p, u_d);
  $if(le.valid & (le.pdf_pos > 0.0f) & (le.pdf_dir > 0.0f)) {
    const Float cos_l = select(max(0.0f, dot(le.ng, le.dir)),
                               abs(dot(le.ng, le.dir)), le.two_sided);
    const Float cos_f = select(cos_l, 1.0f, le.is_infinite | le.is_delta);
    const Float3 beta0 = le.Le * (cos_f / (le.pdf_pos * le.pdf_dir));
    $if(is_finite3(beta0) & !is_black(beta0)) {
      UInt flags0 = kFlagEmissive;
      $if(le.is_delta) { flags0 |= kFlagDelta; };
      $if(le.is_infinite) { flags0 |= kFlagInfiniteLight; };
      $if(le.two_sided) { flags0 |= kFlagTwoSidedLight; };
      Var<BidirVertexGpu> lv0{};
      lv0.p = le.origin;
      lv0.ng = le.ng;
      lv0.ns = le.ng;
      lv0.wo = le.dir;
      lv0.beta = beta0;
      lv0.pdf_fwd = select(le.pdf_pos, le.pdf_dir, le.is_infinite);
      lv0.pdf_rev = 0.0f;
      lv0.spec_eta = 1.0f;
      lv0.inst_id = kInvalidId;
      lv0.prim_id = le.light_prim;
      lv0.light_dist_idx = le.shader_id;
      lv0.packed_type_flags = pack_type_flags(kVertLight, flags0);
      begin(le, lv0);
    };
  };
}

} // namespace psycles::render::detail::bidir
