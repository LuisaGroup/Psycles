// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "dimensions.h"

#include <luisa/dsl/builtin.h>
#include <luisa/dsl/sugar.h>
#include <cstdint>

namespace psycles::render::samplers::pcg {

using luisa::compute::Float;
using luisa::compute::Float2;
using luisa::compute::Float3;
using luisa::compute::UInt;

// The same 32-bit operations run on host seeds and in the recorded program.
// The independent sampler uses only this step, followed by its own hash.
template<typename Word, typename Increment = std::uint32_t>
[[nodiscard]] inline auto advance(const Word &state, const Increment &increment = 2891336453u) noexcept {
  return state * 747796405u + increment;
}

template<typename Word>
[[nodiscard]] inline Word permute(const Word &state) noexcept {
  const Word word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

[[nodiscard]] inline std::uint32_t hash(std::uint32_t value) noexcept {
  return permute(advance(value));
}

[[nodiscard]] inline UInt hash(UInt value) noexcept {
  const UInt state = advance(value);
  return permute(state);
}

[[nodiscard]] inline UInt mix(UInt a, UInt b) noexcept {
  return hash(a ^ hash(b + 0x9e3779b9u));
}

template<typename Word>
[[nodiscard]] inline Word indexed(const Word &seed, const Word &dimension) noexcept {
  return hash(seed ^ (dimension * 0x9e3779b9u + 0x85ebca6bu));
}

// Primary samples use the high 24 bits. NRC and SMS keep their own bit
// selection and scaling after the shared integer permutation.
[[nodiscard]] inline float sample(std::uint32_t seed, std::uint32_t dimension) noexcept {
  const auto value = static_cast<float>(indexed(seed, dimension) >> 8u) * 0x1.0p-24f;
  return value < 0.99999994f ? value : 0.99999994f;
}

[[nodiscard]] inline Float high_bits(const UInt &word) noexcept {
  const Float value = luisa::compute::cast<float>(word >> 8u) * 0x1.0p-24f;
  return luisa::compute::min(value, 0.99999994f);
}

[[nodiscard]] inline Float sample(UInt seed, UInt dimension) noexcept {
  return high_bits(indexed(seed, dimension));
}

struct Stream {
  UInt state{0u};
  UInt inc{0u};

  explicit Stream(UInt seed = 1u, UInt stream_id = 0u) noexcept {
    inc = (stream_id << 1u) | 1u;
    state = hash(seed + inc);
    state = hash(state ^ 0x85ebca6bu);
  }

  [[nodiscard]] UInt next_uint() noexcept {
    state = advance(state, inc);
    return permute(state);
  }

  [[nodiscard]] Float next_float() noexcept { return high_bits(next_uint()); }

  [[nodiscard]] Float2 next_float2() noexcept {
    return draw_2d([&] { return next_float(); });
  }

  [[nodiscard]] Float3 next_float3() noexcept {
    return draw_3d([&] { return next_float(); });
  }
};

} // namespace psycles::render::samplers::pcg
