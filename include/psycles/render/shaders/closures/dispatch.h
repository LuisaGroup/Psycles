/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <cstdint>
#include <initializer_list>
#include <utility>

#include <luisa/core/stl/vector.h>
#include <luisa/dsl/stmt.h>

namespace psycles::render::shaders::closure {

/* Host/JIT reachability mask. Bit N denotes the exact Cycles ClosureType N;
 * it only suppresses source-switch cases proven absent from a scene and never
 * changes the retained closure ABI or device dispatch model. */
using ClosureTypeMask = std::uint64_t;
inline constexpr ClosureTypeMask all_closure_types = ~ClosureTypeMask{0u};

[[nodiscard]] constexpr bool closure_enabled(ClosureTypeMask mask,
                                             std::uint32_t type) noexcept {
  return type < 64u && (mask & (ClosureTypeMask{1u} << type)) != 0u;
}

// Cycles uses several labels for one body. Filter labels at JIT time, then
// record that body once; this helper creates no device callable or predicate.
template <typename Body>
void closure_cases(ClosureTypeMask mask,
                   std::initializer_list<std::uint32_t> types,
                   Body&& body) noexcept {
  luisa::vector<std::uint32_t> enabled;
  enabled.reserve(types.size());
  for (auto type : types) {
    if (closure_enabled(mask, type)) {
      enabled.emplace_back(type);
    }
  }
  if (!enabled.empty()) {
    luisa::compute::detail::SwitchCaseStmtBuilder{
        luisa::span<const std::uint32_t>{enabled}} %
        std::forward<Body>(body);
  }
}

} // namespace psycles::render::shaders::closure
