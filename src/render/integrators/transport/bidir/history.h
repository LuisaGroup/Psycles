// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common.h"
#include <psycles/render/integrators/transport/state.h>
#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::detail::bidir {

// Light Path reads the incident ray, before scattering. Two words hold the
// visibility, path termination/transport flags, 16-bit transparent depth (> 15),
// and 8-bit per-lobe/portal bounce counters without nibble overflow.
struct SurfaceHistory {
  using Limits = integrators::transport::state::Limits;
  UInt2 bits;

  [[nodiscard]] static SurfaceHistory camera() noexcept;
  [[nodiscard]] static SurfaceHistory camera(const UInt &max_bounces) noexcept;
  [[nodiscard]] static SurfaceHistory emitter() noexcept;
  [[nodiscard]] shaders::PathState shader_state() const noexcept;
  [[nodiscard]] UInt bounce() const noexcept;
  [[nodiscard]] UInt diffuse_bounce() const noexcept;
  [[nodiscard]] UInt glossy_bounce() const noexcept;
  [[nodiscard]] UInt transmission_bounce() const noexcept;
  [[nodiscard]] UInt transparent_bounce() const noexcept;
  [[nodiscard]] UInt portal_bounce() const noexcept;
  [[nodiscard]] UInt rng_offset() const noexcept;
  [[nodiscard]] Bool transparent_background() const noexcept;
  [[nodiscard]] Bool uncorrelated_footprint() const noexcept;
  [[nodiscard]] Bool terminate_on_next_surface() const noexcept;
  [[nodiscard]] Bool terminate_after_transparent() const noexcept;
  [[nodiscard]] Bool is_primary_camera_ray() const noexcept;
  [[nodiscard]] UInt traversal_visibility() const noexcept;
  [[nodiscard]] SurfaceHistory with_flags(const UInt &extra_path_flags) const noexcept;
  [[nodiscard]] SurfaceHistory scatter(
      const UInt &label,
      const UInt &shader_flags,
      const integrators::transport::state::Limits &limits) const noexcept;
  [[nodiscard]] SurfaceHistory scatter(const UInt &label, const UInt &shader_flags) const noexcept;
  [[nodiscard]] SurfaceHistory subsurface_exit() const noexcept;
};

[[nodiscard]] inline UInt2 select_history_bits(
    const UInt2 &false_bits, const UInt2 &true_bits, const Bool &cond) noexcept {
  return make_uint2(select(false_bits.x, true_bits.x, cond),
                    select(false_bits.y, true_bits.y, cond));
}

[[nodiscard]] inline integrators::transport::state::Limits bidir_state_limits(
    const Var<RenderKernelParameters> &params,
    std::uint32_t surface_reflection_limit = 0u) noexcept {
  return {.maximum = params.max_bounces,
          .maximum_diffuse = params.max_diffuse_bounces,
          .maximum_glossy = params.max_glossy_bounces,
          .maximum_transmission = params.max_transmission_bounces,
          .maximum_transparent = params.transparent_max_bounces,
          .surface_reflection_limit = surface_reflection_limit};
}

[[nodiscard]] inline integrators::transport::state::Limits bidir_light_walk_limits(
    const Var<RenderKernelParameters> &params) noexcept {
  return {.maximum = params.max_bounces,
          .maximum_diffuse = 0xffu,
          .maximum_glossy = 0xffu,
          .maximum_transmission = 0xffu,
          .maximum_transparent = params.transparent_max_bounces,
          .surface_reflection_limit = 0u};
}

} // namespace psycles::render::detail::bidir
