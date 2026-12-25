// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../../samplers/dimensions.h"
#include "../../../samplers/pcg.h"

namespace psycles::render::detail::nrc {

using luisa::compute::Float;
using luisa::compute::Float2;
using luisa::compute::Float3;
using luisa::compute::UInt;

// Camera paths and training rays use independent initial keys but advance
// the same sequence. The reference maps each NEE triple to (choice, x, y)
// in dimensions (2, 1, 0), then draws BSDF (x, y, z) in (5, 4, 3).
struct NrcStream {
  UInt state;

  [[nodiscard]] Float operator()() noexcept {
    state = samplers::pcg::hash(state + 0x9e3779b9u);
    return luisa::compute::cast<float>(state & 0x00ffffffu) * (1.0f / 16777216.0f);
  }

  [[nodiscard]] Float2 pair() noexcept { return samplers::draw_yx(*this); }
  [[nodiscard]] Float3 triple() noexcept { return samplers::draw_zyx(*this); }

  struct LightSample {
    Float choice;
    Float2 uv;
  };

  [[nodiscard]] LightSample light() noexcept {
    const auto uv = pair();
    const auto choice = (*this)();
    return {choice, uv};
  }
};

} // namespace psycles::render::detail::nrc
