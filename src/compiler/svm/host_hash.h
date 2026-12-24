/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/core/lookup3.h>
#include <psycles/core/math.h>

#include <bit>
#include <cstdint>

namespace psycles::compiler::cycles_svm::host_hash {

[[nodiscard]] inline float uint_to_float_inclusive(
    std::uint32_t value) noexcept {
  return static_cast<float>(value) *
         (1.0f / static_cast<float>(0xffffffffu));
}

[[nodiscard]] inline float hash_float(float value) noexcept {
  return uint_to_float_inclusive(
      core::lookup3::hash(std::bit_cast<std::uint32_t>(value)));
}

[[nodiscard]] inline float hash_float2(float x, float y) noexcept {
  return uint_to_float_inclusive(
      core::lookup3::hash(std::bit_cast<std::uint32_t>(x),
                 std::bit_cast<std::uint32_t>(y)));
}

[[nodiscard]] inline float hash_float3(Vec3f value) noexcept {
  return uint_to_float_inclusive(
      core::lookup3::hash(std::bit_cast<std::uint32_t>(value.x),
                 std::bit_cast<std::uint32_t>(value.y),
                 std::bit_cast<std::uint32_t>(value.z)));
}

[[nodiscard]] inline float hash_float4(Vec3f value, float w) noexcept {
  return uint_to_float_inclusive(
      core::lookup3::hash(std::bit_cast<std::uint32_t>(value.x),
                 std::bit_cast<std::uint32_t>(value.y),
                 std::bit_cast<std::uint32_t>(value.z),
                 std::bit_cast<std::uint32_t>(w)));
}

[[nodiscard]] inline float evaluate_value(Vec3f vector, float w,
                                          std::uint32_t dimensions) noexcept {
  switch (dimensions) {
    case 1u:
      return hash_float(w);
    case 2u:
      return hash_float2(vector.x, vector.y);
    case 3u:
      return hash_float3(vector);
    case 4u:
      return hash_float4(vector, w);
    default:
      return 0.0f;
  }
}

[[nodiscard]] inline Vec3f evaluate_color(Vec3f vector, float w,
                                          std::uint32_t dimensions) noexcept {
  switch (dimensions) {
    case 1u:
      return {hash_float(w), hash_float2(w, 1.0f),
              hash_float2(w, 2.0f)};
    case 2u:
      return {hash_float2(vector.x, vector.y),
              uint_to_float_inclusive(core::lookup3::hash(
                  std::bit_cast<std::uint32_t>(vector.x),
                  std::bit_cast<std::uint32_t>(vector.y),
                  std::bit_cast<std::uint32_t>(1.0f))),
              uint_to_float_inclusive(core::lookup3::hash(
                  std::bit_cast<std::uint32_t>(vector.x),
                  std::bit_cast<std::uint32_t>(vector.y),
                  std::bit_cast<std::uint32_t>(2.0f)))};
    case 3u:
      return {hash_float3(vector), hash_float4(vector, 1.0f),
              hash_float4(vector, 2.0f)};
    case 4u: {
      const auto x = std::bit_cast<std::uint32_t>(vector.x);
      const auto y = std::bit_cast<std::uint32_t>(vector.y);
      const auto z = std::bit_cast<std::uint32_t>(vector.z);
      const auto wb = std::bit_cast<std::uint32_t>(w);
      return {hash_float4(vector, w),
              uint_to_float_inclusive(core::lookup3::hash(z, x, wb, y)),
              uint_to_float_inclusive(core::lookup3::hash(wb, z, y, x))};
    }
    default:
      return {1.0f, 0.0f, 1.0f};
  }
}

} // namespace psycles::compiler::cycles_svm::host_hash
