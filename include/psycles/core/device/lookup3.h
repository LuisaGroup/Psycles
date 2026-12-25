/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/core/lookup3.h>
#include <luisa/dsl/syntax.h>

#include <array>
#include <cstdint>

namespace psycles::core::device::lookup3 {

using luisa::compute::Float;
using luisa::compute::UInt;

inline constexpr auto operations = core::lookup3::Operations{
    [](UInt &a, const UInt &b) { a += b; },
    [](UInt &a, const UInt &b) { a -= b; },
    [](UInt &a, const UInt &b) { a ^= b; },
    [](const UInt &value, unsigned shift) -> UInt {
        return (value << shift) | (value >> (32u - shift));
    }};

template<typename... Values>
[[nodiscard]] inline UInt hash(const Values &...values) noexcept {
    static_assert(sizeof...(values) >= 1u && sizeof...(values) <= 4u);
    const std::array<UInt, sizeof...(values)> input{UInt{values}...};
    return operations.evaluate(UInt{core::lookup3::seed(input.size())}, input);
}

[[nodiscard]] inline Float uint_to_float_inclusive(UInt value) noexcept {
    return luisa::compute::cast<float>(value) *
           (1.0f / static_cast<float>(0xffffffffu));
}

} // namespace psycles::core::device::lookup3
