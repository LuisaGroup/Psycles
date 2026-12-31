// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../bidir/continuation.h"
#include "../bidir/light_linking.h"

namespace psycles::render::detail::shift {

// GDPT and ReSTIR share the incident edge. Reconstruction and reservoir
// state stay outside this prefix. Higher bits belong to each walk payload.
struct MisPrefix {
  using UInt = luisa::compute::UInt;
  using Float3 = luisa::compute::Float3;
  using Bool = luisa::compute::Bool;

  static constexpr std::uint32_t delta = 1u << 0u;
  static constexpr std::uint32_t rough = 1u << 1u;
  static constexpr std::uint32_t transparent_background = 1u << 2u;
  static constexpr std::uint32_t has_transmission = 1u << 3u;
  static constexpr std::uint32_t valid = 1u << 4u;

  UInt flags;
  Float3 position;
  UInt normal;
  UInt receiver;

  template<typename Sample>
  [[nodiscard]] MisPrefix advance(const bidir::SurfaceContinuation &step, const Sample &bs,
                                  Float3 point, Float3 ns, UInt object, Bool transmission) const noexcept {
    using namespace luisa::compute;
    const UInt current = select(0u, delta, bs.is_delta) | select(0u, rough, bs.is_rough) |
                         select(0u, has_transmission, transmission) | valid;
    const UInt previous = flags & (delta | rough | has_transmission | valid);
    const UInt next = step.mis(current, previous, UInt{delta}) |
                      select(0u, transparent_background, step.history.transparent_background());
    return {next, step.mis(point, position, Float3{make_float3(0.0f)}),
            step.mis(bidir::bidir_pack_octahedral_normal(ns), normal, UInt{0u}),
            step.mis(object, receiver, UInt{bidir::kInvalidId})};
  }
};

} // namespace psycles::render::detail::shift
