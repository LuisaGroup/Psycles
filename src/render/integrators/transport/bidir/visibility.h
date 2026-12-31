// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common.h"
#include "contribution.h"
#include "residency.h"
#include "../../../schedule/coro/coro_transitions.h"

namespace psycles::render::detail::bidir {

struct BidirSurfaceContextOptions;

// No pixel, light strategy or destination lives on the ray. The estimator
// owns the writeback and supplies radiance and clamp depth independently.
struct VisibilityRay {
  luisa::float3 origin{};
  luisa::float3 dir{};
  luisa::uint2 history{};
  float t_max{};
  luisa::uint skip_inst0{kInvalidId};
  luisa::uint skip_prim0{kInvalidId};
  luisa::uint skip_inst1{kInvalidId};
  luisa::uint skip_prim1{kInvalidId};
  bool camera{};
};

} // namespace psycles::render::detail::bidir

LUISA_STRUCT(psycles::render::detail::bidir::VisibilityRay,
             origin, dir, history, t_max, skip_inst0, skip_prim0, skip_inst1, skip_prim1, camera){};

namespace psycles::render::detail::bidir {

template<typename Item>
inline void set_shadow_ray(Item &item, const Float3 &p0, const Float3 &ng0,
                           UInt inst0, UInt prim0, const Float3 &dir, const Float &dist,
                           UInt inst1, UInt prim1, const Bool &is_infinite_p1) noexcept {
  item.origin = offset_ray_origin_dir(p0, ng0, dir);
  item.t_max = select(max(dist - 2.0f * kRayEps, 0.0f), kInfDist, is_infinite_p1);
  item.dir = dir;
  item.skip_inst0 = inst0;
  item.skip_prim0 = prim0;
  item.skip_inst1 = inst1;
  item.skip_prim1 = prim1;
}

// The camera is the origin of this ray. Its visibility mask and transparent
// interfaces must be evaluated in the same order as the camera walk.
template<typename Ray>
inline void orient_camera_segment(Ray &item, const Float3 &p1, const Float3 &dir,
                                  Float dist, UInt inst0, UInt prim0,
                                  Bool camera_segment, Bool preverified) noexcept {
  $if(camera_segment & !preverified) {
    const Float3 wi_from_cam = -dir;
    item.origin = p1 + wi_from_cam * kRayEps;
    item.dir = wi_from_cam;
    item.t_max = max(dist - 2.0f * kRayEps, 0.0f);
    item.skip_inst0 = kInvalidId;
    item.skip_prim0 = kInvalidId;
    item.skip_inst1 = inst0;
    item.skip_prim1 = prim0;
  };
}

template<typename Emit>
inline void record_visibility_direction(
    Emit &&emit, Float3 p0, Float3 ng0, UInt inst0, UInt prim0,
    Float3 dir, Float dist, UInt inst1, UInt prim1, Bool infinite,
    const Contribution &contrib, UInt2 history, bool allow_signed) noexcept {
  $if(((dist > 1.0e-6f) | infinite) & is_finite3(contrib.rgb) &
      !is_zero_radiance(contrib.rgb, allow_signed)) {
    Var<VisibilityRay> ray{};
    set_shadow_ray(ray, p0, ng0, inst0, prim0, dir, dist, inst1, prim1, infinite);
    ray.history = history;
    ray.camera = false;
    emit(ray, allow_signed ? contrib.rgb : max(contrib.rgb, make_float3(0.0f)), contrib.depth);
  };
}

// A checked segment has no intersection work. Keep the clamp in the same
// place for preverified and traced segments, after all transmission factors.
// Only the two scalar address components can cross the cut, never an MLT
// chain or the path state containing its replay seed.
using VisibilityQuery = Callable<luisa::float3(
    VisibilityRay, luisa::float3, luisa::uint, luisa::uint2)>;

template<typename Trace>
[[nodiscard]] VisibilityQuery record_visibility_query(
    const Var<RenderKernelParameters> &params, bool allow_signed,
    PathCoroutineCutPolicy cuts, Trace &&trace) noexcept {
  return VisibilityQuery{[&](Var<VisibilityRay> item, Float3 rgb, UInt depth, UInt2 key) {
    $if(item.t_max > 0.0f) {
      maybe_suspend(cuts, path_transition::intersect_shadow);
      trace(item, rgb, key);
    };
    return Contribution{rgb, depth}.resolve(params, allow_signed);
  }};
}

[[nodiscard]] VisibilityQuery make_visibility_query(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    const BidirSurfaceContextOptions &options, PathCoroutineCutPolicy cuts) noexcept;

} // namespace psycles::render::detail::bidir
