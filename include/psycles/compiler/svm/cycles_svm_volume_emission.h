// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <psycles/compiler/svm/cycles_svm_node_types.h>
#include <cstddef>
#include <cstdint>

namespace psycles::compiler::cycles_svm::volume_emission {

// The retained Cycles volume payload has three reserved bytes after the
// mix socket. A zero tag keeps its exact original interpretation. Thermal
// sources reuse the three emission words as two independent scalar inputs
// and one reserved word, keeping old bytecode and cursor advance unchanged.
using Payload = SVMNodeVolumeCoefficients;
inline constexpr std::uint8_t coefficients = 0u;
inline constexpr std::uint8_t peak_blackbody = 1u;
inline constexpr auto tag_offset = offsetof(Payload, _pad);
inline constexpr auto tag_shift = 8u * (tag_offset % 4u);
inline constexpr auto temperature = offsetof(Payload, emission_coeffs) +
                                    offsetof(SVMInputFloat3, x);
inline constexpr auto scale = offsetof(Payload, emission_coeffs) +
                              offsetof(SVMInputFloat3, y);
static_assert(sizeof(Payload) == 40u && tag_offset == 37u);
static_assert(temperature == 16u && scale == 20u);
} // namespace psycles::compiler::cycles_svm::volume_emission
