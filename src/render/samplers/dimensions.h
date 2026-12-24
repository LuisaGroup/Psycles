// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <luisa/dsl/sugar.h>

namespace psycles::render::samplers {

// A stateful draw advances a PCG state or a replay cursor. C++ does not
// specify the evaluation order of the arguments to make_floatN.
template<typename Draw>
[[nodiscard]] auto draw_2d(Draw &&next) noexcept {
  const auto x = next();
  const auto y = next();
  return luisa::compute::make_float2(x, y);
}

template<typename Draw>
[[nodiscard]] auto draw_3d(Draw &&next) noexcept {
  const auto x = next();
  const auto y = next();
  const auto z = next();
  return luisa::compute::make_float3(x, y, z);
}

} // namespace psycles::render::samplers
