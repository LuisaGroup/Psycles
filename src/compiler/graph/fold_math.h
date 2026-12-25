/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

namespace psycles::compiler::svm::fold {

// Ties and unordered comparisons select the second operand. Constant folding
// must use the same signed-zero and NaN behavior for scalar and color sockets.
[[nodiscard]] constexpr float maximum(float a, float b) noexcept {
  return a > b ? a : b;
}

[[nodiscard]] constexpr float minimum(float a, float b) noexcept {
  return a < b ? a : b;
}

[[nodiscard]] constexpr float clamp(float value, float lower, float upper) noexcept {
  return minimum(maximum(value, lower), upper);
}

} // namespace psycles::compiler::svm::fold
