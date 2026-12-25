// SPDX-License-Identifier: Apache-2.0
#include "../src/compiler/graph/fold_color.h"
#include "../src/compiler/graph/fold_math.h"

#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>

namespace svm = psycles::compiler::svm;
namespace fold = svm::fold;

int main() {
  const auto same = [](float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
  };
  const float nan = std::numeric_limits<float>::quiet_NaN();
  if (!same(fold::minimum(+0.0f, -0.0f), -0.0f) ||
      !same(fold::maximum(-0.0f, +0.0f), +0.0f) ||
      !same(fold::minimum(nan, 0.75f), 0.75f) ||
      !same(fold::maximum(0.75f, nan), nan) ||
      !same(fold::clamp(nan, -1.0f, 1.0f), -1.0f)) {
    std::cerr << "Scalar folding changed operand order for equal or unordered inputs.\n";
    return 1;
  }

  const psycles::Vec3f input{nan, -0.0f, 1.25f};
  const auto rgb = fold::saturate(input);
  if (!same(rgb.x, +0.0f) || !same(rgb.y, +0.0f) || !same(rgb.z, 1.0f)) {
    std::cerr << "Color saturation disagrees with scalar folding.\n";
    return 1;
  }

  const psycles::Vec3f a{0.25f, 0.5f, 0.75f};
  const psycles::Vec3f b{0.5f, 0.25f, 0.0f};
  const auto raw = fold::color_mix(svm::NODE_MIX_BLEND, 2.0f, a, b);
  const auto bounded =
      fold::color_mix_clamped_factor(svm::NODE_MIX_BLEND, 2.0f, a, b);
  if (raw.x != 0.75f || raw.y != 0.0f || raw.z != -0.75f ||
      bounded.x != b.x || bounded.y != b.y || bounded.z != b.z) {
    std::cerr << "The mix node lost its factor-clamp policy.\n";
    return 1;
  }
}
