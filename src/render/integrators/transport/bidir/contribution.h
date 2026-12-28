// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "history.h"
#include <psycles/render/sensors/film/light.h>

namespace psycles::render::detail::bidir {

// One MIS-weighted strategy, before the primary-sample or chain-selection
// probability. A shadow task carries the incident depth until it knows the
// transmittance. Counting vertices would include transparent null events.
struct Contribution {
  Float3 rgb;
  UInt depth;
  Float3 transmittance{make_float3(1.0f)};

  [[nodiscard]] static Contribution emission(Float3 value, const SurfaceHistory &history) noexcept {
    // Forward emitters use bounce - 1. Camera hits and one real bounce
    // therefore share the direct limit, including after a transparent sheet.
    const UInt bounce = history.bounce();
    return {value, select(0u, 1u, bounce > 1u)};
  }

  [[nodiscard]] Float3 resolve(const Var<RenderKernelParameters> &params,
                               bool allow_signed = false) const noexcept {
    return sensors::film::clamp(sanitize_radiance(rgb, allow_signed), depth,
                                params.sample_clamp_direct, params.sample_clamp_indirect);
  }
};

} // namespace psycles::render::detail::bidir
