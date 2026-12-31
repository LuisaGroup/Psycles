// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "history.h"
#include "../../../samplers/pcg.h"
#include "../volume/edge.h"

namespace psycles::render::detail::bidir {

// All analytic lights visible on this edge share the incident stack. A light
// may be additive, so querying its prefix must not advance the parent cursor.
struct IncidentMedium {
  const EdgeMedium &medium;
  MediumTrack &track;
  const Var<RenderKernelParameters> &params;
  const SurfaceHistory &history;
  const UInt &source;
  const UInt &primitive;
  const UInt &hash;
  const UInt &sample;

  [[nodiscard]] Float3 transmittance(Var<luisa::compute::Ray> ray) const noexcept {
    MediumTrack copy{medium.stack_size()};
    copy.initialized = track.initialized;
    copy.stack.copy_from(track.stack);
    return medium.evaluate(copy, params, std::move(ray), history.shader_state(),
                           history.traversal_visibility(), source, primitive, hash,
                           history.rng_offset(), sample, false).transmittance;
  }
};

// Address the medium without advancing an estimator's primary random stream.
// The path key can name a full raster pixel, a replay seed or a proposal.
// The absolute sample (or mutation iteration) must survive queue compaction.
struct EdgeAddress {
  Expr<luisa::uint> path;
  Expr<luisa::uint> sample;
};

// A connection is not part of either incident walk. Its own enclosure,
// visibility and direction determine which media the connector traverses.
[[nodiscard]] inline Float3 segment_attenuation(
    const EdgeMedium &medium, const Var<RenderKernelParameters> &params,
    const Var<luisa::compute::Ray> &ray, UInt instance, UInt primitive,
    const SurfaceHistory &history, UInt visibility, bool shadow, EdgeAddress address) noexcept {
  MediumTrack track{medium.stack_size()};
  auto state = history.shader_state();
  if (shadow) {
    state.visibility = shaders::path_ray_visibility_shadow;
    state.flag = 0u;
  }
  const UInt hash = samplers::pcg::mix(params.seed ^ 0x62c7fa39u, address.path);
  return medium.evaluate(track, params, ray, state, visibility, instance,
                         primitive, hash, history.rng_offset(), address.sample,
                         false, shadow).transmittance;
}

} // namespace psycles::render::detail::bidir
