// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common.h"
#include <psycles/render/integrators/transport/state.h>
#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::detail::bidir {

// Light Path reads the incident ray, before scattering. Subpaths contain
// only surface events and at most 14 vertices. Store the host-independent
// surface visibility and event bits plus the five observable counters in
// one word. Bounce is the number of non-transparent surface events.
struct SurfaceHistory {
  UInt bits;

  [[nodiscard]] static SurfaceHistory camera() noexcept;
  [[nodiscard]] static SurfaceHistory emitter() noexcept;
  [[nodiscard]] shaders::PathState shader_state() const noexcept;
  [[nodiscard]] UInt bounce() const noexcept;
  [[nodiscard]] UInt transparent_bounce() const noexcept;
  [[nodiscard]] UInt rng_offset() const noexcept;
  [[nodiscard]] Bool transparent_background() const noexcept;
  [[nodiscard]] Bool uncorrelated_footprint() const noexcept;
  [[nodiscard]] Bool is_primary_camera_ray() const noexcept;
  [[nodiscard]] UInt traversal_visibility() const noexcept;
  [[nodiscard]] SurfaceHistory scatter(const UInt &label, const UInt &shader_flags) const noexcept;
  [[nodiscard]] SurfaceHistory subsurface_exit() const noexcept;
};

} // namespace psycles::render::detail::bidir
