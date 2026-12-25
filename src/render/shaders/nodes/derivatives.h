/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "../context/evaluation.h"

#include <luisa/dsl/sugar.h>

namespace psycles::render::shaders::detail {

// Apply the selected finite difference before any node-specific normalization.
// Geometry and texture coordinates use Dual3. Vertex colors can also use alpha.
template<typename Value>
inline void apply_bump_offset(Value &data, luisa::compute::Expr<std::uint32_t> offset,
                              luisa::compute::Expr<float> width) noexcept {
  constexpr auto dx = static_cast<std::uint32_t>(compiler::svm::NODE_BUMP_OFFSET_DX);
  constexpr auto dy = static_cast<std::uint32_t>(compiler::svm::NODE_BUMP_OFFSET_DY);
  if (const auto known = core::device::try_const_uint(offset)) {
    if (*known == dx) {
      data.val += data.dx * width;
    } else if (*known == dy) {
      data.val += data.dy * width;
    }
    return;
  }
  $if(offset == dx) { data.val += data.dx * width; }
  $elif(offset == dy) { data.val += data.dy * width; };
}

inline void store_vector_result(Stack &stack, luisa::compute::Expr<std::uint32_t> output,
                                luisa::compute::Expr<std::uint32_t> derivatives,
                                const Dual3 &data) noexcept {
  if (const auto known = core::device::try_const_uint(derivatives)) {
    if (*known != 0u) {
      stack_store_dual3(stack, output, data);
    } else {
      stack_store_float3(stack, output, data.val);
    }
    return;
  }
  $if(derivatives != 0u) { stack_store_dual3(stack, output, data); }
  $else { stack_store_float3(stack, output, data.val); };
}

} // namespace psycles::render::shaders::detail
