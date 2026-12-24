#pragma once

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::cycles_sampler {

using luisa::compute::UInt;

[[nodiscard]] inline UInt reverse_bits(UInt value) noexcept {
    value =
        ((value >> 1u) & 0x55555555u) |
        ((value & 0x55555555u) << 1u);
    value =
        ((value >> 2u) & 0x33333333u) |
        ((value & 0x33333333u) << 2u);
    value =
        ((value >> 4u) & 0x0f0f0f0fu) |
        ((value & 0x0f0f0f0fu) << 4u);
    value =
        ((value >> 8u) & 0x00ff00ffu) |
        ((value & 0x00ff00ffu) << 8u);
    return (value >> 16u) | (value << 16u);
}

[[nodiscard]] inline UInt reversed_bit_owen(
    UInt value,
    UInt seed) noexcept {
    value ^= value * 0x3d20adeau;
    value += seed;
    value *= (seed >> 16u) | 1u;
    value ^= value * 0x05526c56u;
    value ^= value * 0x53a22864u;
    return value;
}

[[nodiscard]] inline UInt nested_uniform_scramble(
    UInt value,
    UInt seed) noexcept {
    return reverse_bits(
        reversed_bit_owen(reverse_bits(value), seed));
}

} // namespace psycles::luisa_backend::cycles_sampler
