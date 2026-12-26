// SPDX-License-Identifier: Apache-2.0
#include "history.h"

#include <psycles/compiler/svm/types.h>

namespace psycles::render::detail::bidir {
namespace {
namespace path = integrators::transport::state;
static_assert(kMaxSubpathVerts < 16u);
static_assert((path::visibility_camera | path::visibility_diffuse |
               path::visibility_glossy | path::visibility_transmit) == 0xfu);

[[nodiscard]] SurfaceHistory encode(const path::State &state) noexcept {
  const UInt packed_flag =
      (state.flag & 0xf7u) |
      select(0u, 0x8u, (state.flag & path_flag::transparent_background) != 0u);
  return {(state.visibility & 0xfu) | ((packed_flag & 0xffu) << 4u) |
          (state.diffuse_bounce << 12u) | (state.glossy_bounce << 16u) |
          (state.transmission_bounce << 20u) | (state.transparent_bounce << 24u) |
          (state.portal_bounce << 28u)};
}

[[nodiscard]] path::State decode(const UInt &word) noexcept {
  const UInt diffuse = (word >> 12u) & 0xfu;
  const UInt glossy = (word >> 16u) & 0xfu;
  const UInt transmit = (word >> 20u) & 0xfu;
  const UInt packed_flag = (word >> 4u) & 0xffu;
  const UInt trans_bg =
      select(0u, path_flag::transparent_background, (packed_flag & 0x8u) != 0u);
  return {.flag = (packed_flag & 0xf7u) | trans_bg,
          .visibility = word & 0xfu,
          .bounce = diffuse + glossy + transmit,
          .diffuse_bounce = diffuse,
          .glossy_bounce = glossy,
          .transmission_bounce = transmit,
          .transparent_bounce = (word >> 24u) & 0xfu,
          .rng_offset = 0u,
          .portal_bounce = word >> 28u};
}
} // namespace

SurfaceHistory SurfaceHistory::camera() noexcept {
  return encode(path::initial_state());
}

SurfaceHistory SurfaceHistory::emitter() noexcept {
  // There is no camera or previous scattering lobe at a light origin.
  return {path::visibility_none};
}

shaders::PathState SurfaceHistory::shader_state() const noexcept {
  const auto state = decode(bits);
  return {state.visibility, state.flag, state.bounce, state.transparent_bounce,
          state.diffuse_bounce, state.glossy_bounce, state.transmission_bounce, state.portal_bounce};
}

UInt SurfaceHistory::bounce() const noexcept {
  return decode(bits).bounce;
}

Bool SurfaceHistory::transparent_background() const noexcept {
  return (bits & (1u << 7u)) != 0u;
}

UInt SurfaceHistory::traversal_visibility() const noexcept {
  // A light's initial emission has no scattering class. Unclassified rays
  // use the full mask. A transmission retains a lobe in the shader state
  // but must not visit reflection-only objects.
  const UInt mask = path::to_contract_traversal_visibility(bits & 0xfu);
  return select(mask, 0xffu, mask == 0u);
}

SurfaceHistory SurfaceHistory::scatter(const UInt &label, const UInt &shader_flags) const noexcept {
  namespace abi = compiler::svm;
  // The estimator bounds the subpath. Reuse the normal surface transition
  // for visibility and counters without consuming a sampler dimension.
  constexpr auto bound = kMaxSubpathVerts;
  return encode(path::next_surface(
      decode(bits), label, (shader_flags & unsigned(abi::SD_BSDF_HAS_TRANSMISSION)) != 0u,
      (shader_flags & unsigned(abi::SD_RAY_PORTAL)) != 0u, {bound, bound, bound, bound, bound}));
}

} // namespace psycles::render::detail::bidir
