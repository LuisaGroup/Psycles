// SPDX-License-Identifier: Apache-2.0
#include "history.h"

#include <psycles/compiler/svm/types.h>

namespace psycles::render::detail::bidir {
namespace {
namespace path = integrators::transport::state;
static_assert((path::visibility_camera | path::visibility_diffuse |
               path::visibility_glossy | path::visibility_transmit) == 0xfu);

[[nodiscard]] SurfaceHistory encode(const path::State &state) noexcept {
  const UInt packed_flag =
      (state.flag & 0xd7u) |
      select(0u, 0x8u, (state.flag & path_flag::transparent_background) != 0u) |
      select(0u, 0x20u, (state.flag & path_flag::uncorrelated_footprint) != 0u) |
      select(0u, 0x100u, (state.flag & path_flag::terminate_on_next_surface) != 0u) |
      select(0u, 0x200u, (state.flag & path_flag::terminate_after_transparent) != 0u);
  const UInt word0 =
      (state.visibility & 0xfu) |
      ((packed_flag & 0xfffu) << 4u) |
      (min(state.transparent_bounce, UInt{0xffffu}) << 16u);
  const UInt word1 =
      (min(state.diffuse_bounce, UInt{0xffu})) |
      (min(state.glossy_bounce, UInt{0xffu}) << 8u) |
      (min(state.transmission_bounce, UInt{0xffu}) << 16u) |
      (min(state.portal_bounce, UInt{0xffu}) << 24u);
  return {make_uint2(word0, word1)};
}

[[nodiscard]] path::State decode(const UInt2 &words) noexcept {
  const UInt diffuse = words.y & 0xffu;
  const UInt glossy = (words.y >> 8u) & 0xffu;
  const UInt transmit = (words.y >> 16u) & 0xffu;
  const UInt portal = words.y >> 24u;
  const UInt packed_flag = (words.x >> 4u) & 0xfffu;
  const UInt trans_bg =
      select(0u, path_flag::transparent_background, (packed_flag & 0x8u) != 0u);
  const UInt uncorr =
      select(0u, path_flag::uncorrelated_footprint, (packed_flag & 0x20u) != 0u);
  const UInt term_next =
      select(0u, path_flag::terminate_on_next_surface, (packed_flag & 0x100u) != 0u);
  const UInt term_trans =
      select(0u, path_flag::terminate_after_transparent, (packed_flag & 0x200u) != 0u);
  return {.flag = (packed_flag & 0xd7u) | trans_bg | uncorr | term_next | term_trans,
          .visibility = words.x & 0xfu,
          .bounce = diffuse + glossy + transmit,
          .diffuse_bounce = diffuse,
          .glossy_bounce = glossy,
          .transmission_bounce = transmit,
          .transparent_bounce = words.x >> 16u,
          .rng_offset = 0u,
          .portal_bounce = portal};
}
} // namespace

SurfaceHistory SurfaceHistory::camera() noexcept {
  return encode(path::initial_state());
}

SurfaceHistory SurfaceHistory::camera(const UInt &max_bounces) noexcept {
  auto state = path::initial_state();
  state.flag |= select(0u, path_flag::terminate_after_transparent, max_bounces == 0u);
  return encode(state);
}

SurfaceHistory SurfaceHistory::emitter() noexcept {
  // Light origins have no film-correlated primary footprint.
  return {make_uint2(path::visibility_none | (0x20u << 4u), 0u)};
}

shaders::PathState SurfaceHistory::shader_state() const noexcept {
  const auto state = decode(bits);
  return {state.visibility, state.flag, state.bounce, state.transparent_bounce,
          state.diffuse_bounce, state.glossy_bounce, state.transmission_bounce, state.portal_bounce};
}

UInt SurfaceHistory::bounce() const noexcept {
  return diffuse_bounce() + glossy_bounce() + transmission_bounce();
}

UInt SurfaceHistory::diffuse_bounce() const noexcept {
  return bits.y & 0xffu;
}

UInt SurfaceHistory::glossy_bounce() const noexcept {
  return (bits.y >> 8u) & 0xffu;
}

UInt SurfaceHistory::transmission_bounce() const noexcept {
  return (bits.y >> 16u) & 0xffu;
}

UInt SurfaceHistory::transparent_bounce() const noexcept {
  return bits.x >> 16u;
}

UInt SurfaceHistory::portal_bounce() const noexcept {
  return bits.y >> 24u;
}

UInt SurfaceHistory::rng_offset() const noexcept {
  return (bounce() + transparent_bounce() + 1u) * path::bounce_dimension_count;
}

Bool SurfaceHistory::transparent_background() const noexcept {
  return (bits.x & (1u << 7u)) != 0u;
}

Bool SurfaceHistory::uncorrelated_footprint() const noexcept {
  return (bits.x & (0x20u << 4u)) != 0u;
}

Bool SurfaceHistory::terminate_on_next_surface() const noexcept {
  return (bits.x & (0x100u << 4u)) != 0u;
}

Bool SurfaceHistory::terminate_after_transparent() const noexcept {
  return (bits.x & (0x200u << 4u)) != 0u;
}

Bool SurfaceHistory::is_primary_camera_ray() const noexcept {
  return ((bits.x & 0xfu) == path::visibility_camera) &
         (bounce() == 0u) & (portal_bounce() == 0u) & !uncorrelated_footprint();
}

UInt SurfaceHistory::traversal_visibility() const noexcept {
  // A light's initial emission has no scattering class. Unclassified rays
  // use the full mask. A transmission retains a lobe in the shader state
  // but must not visit reflection-only objects.
  const UInt mask = path::to_contract_traversal_visibility(bits.x & 0xfu);
  return select(mask, 0xffu, mask == 0u);
}

SurfaceHistory SurfaceHistory::with_flags(const UInt &extra_path_flags) const noexcept {
  auto next = decode(bits);
  next.flag |= extra_path_flags;
  return encode(next);
}

SurfaceHistory SurfaceHistory::scatter(
    const UInt &label,
    const UInt &shader_flags,
    const path::Limits &limits) const noexcept {
  namespace abi = compiler::svm;
  auto next = path::next_surface(
      decode(bits), label, (shader_flags & unsigned(abi::SD_BSDF_HAS_TRANSMISSION)) != 0u,
      (shader_flags & unsigned(abi::SD_RAY_PORTAL)) != 0u, limits);
  next.flag |= select(
      0u, path_flag::uncorrelated_footprint,
      (label & (shaders::closure::label_transparent |
                shaders::closure::label_ray_portal |
                shaders::closure::label_singular)) == 0u);
  return encode(next);
}

SurfaceHistory SurfaceHistory::scatter(const UInt &label, const UInt &shader_flags) const noexcept {
  const path::Limits unbounded{
      .maximum = 0xffu,
      .maximum_diffuse = 0xffu,
      .maximum_glossy = 0xffu,
      .maximum_transmission = 0xffu,
      .maximum_transparent = 0xffffu,
      .surface_reflection_limit = 0u};
  return scatter(label, shader_flags, unbounded);
}

SurfaceHistory SurfaceHistory::subsurface_exit() const noexcept {
  auto next = decode(bits);
  next.visibility &= ~path::visibility_camera;
  next.flag &= ~path_flag::transparent_background;
  next.flag |= path_flag::uncorrelated_footprint;
  return encode(next);
}

} // namespace psycles::render::detail::bidir
