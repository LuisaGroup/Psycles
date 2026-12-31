// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "history.h"

#include <psycles/render/integrators/transport/surface/ray.h>
#include <psycles/render/shaders/closures/closure.h>

namespace psycles::render::detail::bidir {

// A transparent delta advances distance and the RNG address, but preserves
// the physical scattering depth. A portal also breaks the old MIS connection.
template<typename Sample>
[[nodiscard]] inline Bool transparent_delta(const Sample &bs) noexcept {
  return bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u);
}

template<typename Sample>
[[nodiscard]] inline Bool retains_depth(const Sample &bs) noexcept {
  return transparent_delta(bs) | bs.is_portal;
}

struct SurfaceContinuation {
  SurfaceHistory history;
  Bool same_depth;
  Bool reset_mis;

  [[nodiscard]] static SurfaceContinuation make(
      const SurfaceHistory &before, const SurfaceHistory &after,
      Bool same_depth, Bool portal) noexcept {
    return {after, same_depth, portal | (after.portal_bounce() > before.portal_bounce())};
  }

  template<typename Sample>
  [[nodiscard]] static SurfaceContinuation scatter(
      const SurfaceHistory &before, const Sample &bs, UInt shader_flags,
      const SurfaceHistory::Limits &limits, Bool same_depth) noexcept {
    return make(before, before.scatter(bs.label, shader_flags, limits), same_depth, bs.is_portal);
  }

  // Keep the density on the previous non-delta edge until the next
  // scattering vertex. A teleported segment has no competing light PDF.
  [[nodiscard]] Float edge_pdf(Float pdf, Float previous, Bool previous_delta) const noexcept {
    return select(pdf, select(0.0f, previous * pdf, !reset_mis & !previous_delta), same_depth);
  }

  template<typename T>
  [[nodiscard]] T mis(T current, T previous, T invalid) const noexcept {
    return select(current, select(previous, invalid, reset_mis), same_depth);
  }
};

template<typename Sample>
[[nodiscard]] inline Float3 continuation_origin(const Sample &bs, Float3 p, Float3 ng) noexcept {
  return select(offset_ray_origin_dir(p, ng, bs.wo), bs.portal_p, bs.is_portal);
}

// A straight, non-teleporting delta does not change the ray's support.
// Continue at the next representable distance on that ray so the medium
// stack and surface walk agree at grazing and coincident boundaries.
[[nodiscard]] inline Float3 crossing_origin(
    bool track_medium, const Float3 &surface_origin, const Bool &transparent,
    const Bool &portal, const Float3 &incident, const Float3 &direction,
    const Float &distance) noexcept {
  if (!track_medium) { return surface_origin; }
  return select(surface_origin, incident + direction * surface_ray::intersection_t_offset(distance),
                transparent & !portal);
}

template<typename Sample>
[[nodiscard]] inline Float3 continuation_origin(
    const Sample &bs, Float3 p, Float3 ng, bool track_medium,
    const Float3 &incident, const Float3 &direction, const Float &distance) noexcept {
  auto origin = continuation_origin(bs, p, ng);
  if (!track_medium) { return origin; }
  return crossing_origin(true, origin, transparent_delta(bs), bs.is_portal,
                         incident, direction, distance);
}

template<typename Sample>
inline void continuation_skip(const Sample &bs, UInt inst, UInt prim,
                              UInt &next_inst, UInt &next_prim) noexcept {
  const Bool moved = bs.is_portal & bs.portal_teleported;
  next_inst = select(inst, UInt{kInvalidId}, moved);
  next_prim = select(prim, UInt{kInvalidId}, moved);
}

[[nodiscard]] inline UInt continuation_rng_depth(UInt depth, const SurfaceHistory &history) noexcept {
  return depth + history.transparent_bounce() * 17u + history.portal_bounce() * 31u;
}

[[nodiscard]] inline Bool can_continue_surface(const SurfaceHistory &incident, UInt depth,
                                               UInt maximum) noexcept {
  return !incident.terminate_on_next_surface() & !incident.terminate_after_transparent() &
         (depth < maximum);
}

[[nodiscard]] inline Bool can_continue_through(const SurfaceHistory &incident,
                                               Bool transparent, Bool portals) noexcept {
  return !incident.terminate_on_next_surface() & (transparent | portals);
}

} // namespace psycles::render::detail::bidir
