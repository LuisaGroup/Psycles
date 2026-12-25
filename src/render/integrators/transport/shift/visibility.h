// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "geometry.h"
#include "../bidir/common.h"

#include <luisa/dsl/rtx/ray.h>
#include <luisa/dsl/sugar.h>

namespace psycles::render::detail::shift {

struct Segment {
  Float3 origin;
  Float3 direction;
  Float maximum;
};

// Keep the original direction when the endpoint primitives are available
// to the intersector. Infinite endpoints have no finite upper bound.
[[nodiscard]] inline Segment trimmed_segment(
    Float3 from, Float3 normal, Float3 direction, Float distance, Bool infinite) noexcept {
  return {bidir::offset_ray_origin_dir(from, normal, direction), direction,
          select(max(distance - 2.0f * bidir::kRayEps, 0.0f), bidir::kInfDist, infinite)};
}

template<typename Trace>
inline void trace_connection(Float3 from, Float3 normal, Float3 to, Bool infinite,
                             Trace &&trace) noexcept {
  const Edge edge{from, to};
  $if(edge.distance_squared > 1.0e-12f) {
    const Float distance = sqrt(edge.distance_squared);
    const auto segment = trimmed_segment(from, normal, edge.delta / distance, distance, infinite);
    trace(luisa::compute::make_ray(segment.origin, segment.direction, 0.0f, segment.maximum));
  };
}

// A reused endpoint with a known normal can instead offset both ends.
// Recompute the visibility direction after the second offset.
[[nodiscard]] inline Segment offset_segment(
    Float3 from, Float3 normal, Float3 to, Float3 target_normal, Bool has_normal) noexcept {
  const Float3 direction = bidir::safe_normalize(to - from);
  const Float3 origin = bidir::offset_ray_origin_dir(from, normal, direction);
  Float3 target = to;
  $if(has_normal) {
    const Float3 n = select(-target_normal, target_normal, dot(target_normal, origin - to) >= 0.0f);
    target = to + n * bidir::kRayEps;
  };
  const Float3 delta = target - origin;
  const Float distance = length(delta);
  const Float trim = select(2.0f * bidir::kRayEps, 0.5f * bidir::kRayEps, has_normal);
  return {origin, select(direction, delta / max(distance, 1.0e-12f), distance > 1.0e-8f),
          select(0.0f, max(distance - trim, 0.0f), distance > 1.0e-8f)};
}

} // namespace psycles::render::detail::shift
