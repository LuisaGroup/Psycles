// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "measure.h"

#include <luisa/dsl/builtin.h>

namespace psycles::render::detail::shift {

using luisa::compute::Bool;
using luisa::compute::Float;
using luisa::compute::Float3;

// Keep the unoffset edge for BSDF and PDF evaluation. Offsetting either
// endpoint belongs exclusively to the visibility query.
struct Edge {
  Float3 delta;
  Float distance_squared;

  Edge(Float3 from, Float3 to) noexcept
      : delta{to - from}, distance_squared{dot(delta, delta)} {}

  // Only call after rejecting short edges.
  [[nodiscard]] Float3 direction() const noexcept {
    return delta * rsqrt(distance_squared);
  }
};

[[nodiscard]] inline Float target_cosine(
    Float3 normal, Float3 direction, Bool two_sided) noexcept {
  const Float projected = dot(normal, -direction);
  return select(max(projected, 0.0f), abs(projected), two_sided);
}

// Shift a path prefix to a previously sampled finite endpoint. Keep the
// recorded arithmetic for replay, including the small-distance guard.
struct Reconnection {
  Float3 direction;
  Float distance;
  Float distance_squared;
  Float cosine;

  [[nodiscard]] static Reconnection project(
      Float3 from, Float3 target, Float3 normal, Bool two_sided) noexcept {
    const Edge edge{from, target};
    const Float inv = rsqrt(max(edge.distance_squared, 1.0e-20f));
    const Float3 dir = edge.delta * inv;
    return {dir, edge.distance_squared * inv, edge.distance_squared,
            target_cosine(normal, dir, two_sided)};
  }

  [[nodiscard]] Bool supported(Float minimum, Float pdf) const noexcept {
    return accepts(distance, cosine, minimum) & (pdf > 0.0f);
  }

  [[nodiscard]] Float jacobian_from(Float3 previous, Float3 target, Float3 normal) const noexcept {
    const Edge old{previous, target};
    const Float3 back = -old.delta * rsqrt(max(old.distance_squared, 1.0e-20f));
    return jacobian(abs(dot(normal, back)), old.distance_squared, cosine, distance_squared);
  }
};

} // namespace psycles::render::detail::shift
