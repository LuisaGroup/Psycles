// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <psycles/contract/surface.h>

namespace psycles::luisa_backend {

// These are host choices made while emitting the kernel. No transport flag
// travels with a ray or alters the closure layout.
using contract::TransportMode;
enum class RadianceConvention : std::uint8_t { Physical, CyclesReduced };
enum class ClosureDomain : std::uint8_t { All, SpecularInterfaces };

struct BsdfTransport {
  TransportMode mode;
  RadianceConvention radiance = RadianceConvention::Physical;
  ClosureDomain domain = ClosureDomain::All;

  [[nodiscard]] constexpr bool legacy() const noexcept {
    return mode == TransportMode::radiance &&
           radiance == RadianceConvention::CyclesReduced;
  }
};

// Cycles transports reduced radiance across an interface. Its existing
// camera integrator, film and MIS keep their original units and delta proxy.
inline constexpr BsdfTransport cycles_radiance{
    TransportMode::radiance, RadianceConvention::CyclesReduced};
inline constexpr BsdfTransport physical_radiance{TransportMode::radiance};
inline constexpr BsdfTransport adjoint_importance{TransportMode::importance};
inline constexpr BsdfTransport photon_importance{
    TransportMode::importance, RadianceConvention::Physical,
    ClosureDomain::SpecularInterfaces};

} // namespace psycles::luisa_backend
