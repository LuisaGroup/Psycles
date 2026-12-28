#pragma once

#include "light.h"
#include "vertices.h"

namespace psycles::render::detail::bidir {

[[nodiscard]] inline Float bidir_remap0(Float v) noexcept {
  return select(1.0f, v, v != 0.0f);
}

[[nodiscard]] inline Bool unguided_camera_emission(
    const BidirLightMeta &lights, UInt s, const Var<BidirVertexGpu> &pt) noexcept {
  const Bool unsampled_sky = has_flag(pt, kFlagInfiniteLight) &
                             (pt.prim_id == kInvalidId) & Bool{lights.has_env_in_dist == 0u};
  return (s == 0u) & (unsampled_sky | has_flag(pt, kFlagCameraOnlyEmission));
}

// Balance heuristic for a connected pair. The caller has evaluated the
// reverse PDFs at the endpoints and their immediate predecessors. Only
// vertex loads and ratio arithmetic belong in this walk, never SVM calls.
template<typename Vertices>
[[nodiscard]] inline Float balance_weight(
    const Vertices &light_verts, const Vertices &cam_verts,
    const Var<BidirVertexGpu> &sampled_end, UInt s, UInt t,
    Float pt_rev, Float pt_minus_rev, Float qs_rev, Float qs_minus_rev,
    Bool pt_delta, Bool qs_delta) noexcept {
  Float sum_ri = 0.0f;

  // Walk along camera subpath
  {
    Float ri = 1.0f;
    Int i = cast<int>(t) - 1;
    $while(i > 0) {
      const UInt ui = cast<luisa::uint>(i);
      const auto vi = cam_verts[ui];
      $if(has_flag(vi, kFlagSubsurfaceExit | kFlagPortalExit | kFlagFilterGlossyBlurred)) {
        $break;
      };
      const Float fi = vi.pdf_fwd;
      const Float r_i = select(select(vi.pdf_rev, pt_minus_rev, (t >= 2u) & (ui == t - 2u)),
                               pt_rev, ui == t - 1u);
      const Bool di = select(has_flag(vi, kFlagDelta), pt_delta, ui == t - 1u);
      ri *= bidir_remap0(r_i) / bidir_remap0(fi);

      const auto vp = cam_verts[ui - 1u];
      const Bool dp = select(has_flag(vp, kFlagDelta), pt_delta, ui - 1u == t - 1u);
      const Bool prev_forbids = dp;
      $if(!di & !prev_forbids) {
        $if(isinf(ri) | isnan(ri) | (ri > 1.0e18f)) {
          sum_ri = 1.0e20f;
          $break;
        };
        sum_ri += ri;
      };
      i -= 1;
    };
  }

  // Walk along light subpath
  $if(sum_ri < 1.0e19f) {
    Float ri = 1.0f;
    Int i = cast<int>(s) - 1;
    $while(i >= 0) {
      const UInt ui = cast<luisa::uint>(i);
      Var<BidirVertexGpu> vi{};
      $if((s == 1u) & (ui == 0u)) { vi = sampled_end; }
      $else { vi = light_verts[ui]; };
      const Float fi = vi.pdf_fwd;
      const Float r_i = select(select(vi.pdf_rev, qs_minus_rev, (s >= 2u) & (ui == s - 2u)),
                               qs_rev, ui == s - 1u);
      const Bool di = select(has_flag(vi, kFlagDelta), qs_delta, ui == s - 1u) |
                      ((ui == 0u) & has_flag(vi, kFlagCameraOnlyEmission));
      ri *= bidir_remap0(r_i) / bidir_remap0(fi);

      Bool forbid = di;
      $if(i > 0) {
        const auto vp = light_verts[ui - 1u];
        const Bool dp = has_flag(vp, kFlagDelta);
        forbid = di | ((i - 1 > 0) & dp);
      };
      $if(!forbid) {
        $if(isinf(ri) | isnan(ri) | (ri > 1.0e18f)) {
          sum_ri = 1.0e20f;
          $break;
        };
        sum_ri += ri;
      };
      i -= 1;
    };
  };
  return select(0.0f, 1.0f / (1.0f + sum_ri),
                !isnan(sum_ri) & !isinf(sum_ri) & (sum_ri < 1.0e19f));
}

template<typename Vertices>
[[nodiscard]] inline Float connection_weight(
    const BidirLightMeta &lights, const Vertices &light_verts,
    const Vertices &cam_verts, const Var<BidirVertexGpu> &sampled_end,
    UInt s, UInt t, Float pt_rev, Float pt_minus_rev, Float qs_rev,
    Float qs_minus_rev, Bool pt_delta, Bool qs_delta) noexcept {
  Float weight = 1.0f;
  $if(s + t > 2u) {
    const Var<BidirVertexGpu> pt = cam_verts[t - 1u];
    // A missing light-origin strategy has zero probability. The neutral
    // factor for a singular intermediate edge cannot be used at this endpoint.
    $if(!unguided_camera_emission(lights, s, pt) & ((s != 0u) | (pt_rev > 0.0f))) {
      weight = balance_weight(light_verts, cam_verts, sampled_end, s, t,
                              pt_rev, pt_minus_rev, qs_rev, qs_minus_rev,
                              pt_delta, qs_delta);
    };
  };
  return weight;
}

} // namespace psycles::render::detail::bidir
