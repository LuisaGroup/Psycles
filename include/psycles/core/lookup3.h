/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace psycles::core::lookup3 {

// Cycles uses Jenkins lookup3 with an initial value of 13. Host folding,
// Luisa AST construction and OSL lowering mix the same 32-bit words.
[[nodiscard]] constexpr std::uint32_t seed(std::size_t size) noexcept {
    return 0xdeadbeefu + (static_cast<std::uint32_t>(size) << 2u) + 13u;
}

template<typename Add, typename Sub, typename Xor, typename Rotate>
struct Operations {
    Add add;
    Sub subtract;
    Xor xor_assign;
    Rotate rotate_left;

    template<typename Word>
    constexpr void finalize(Word &a, Word &b, Word &c) const noexcept {
        const auto step = [&](Word &x, const Word &y, unsigned shift) {
            xor_assign(x, y);
            subtract(x, rotate_left(y, shift));
        };
        step(c, b, 14u);
        step(a, c, 11u);
        step(b, a, 25u);
        step(c, b, 16u);
        step(a, c, 4u);
        step(b, a, 14u);
        step(c, b, 24u);
    }

    // Inputs have 1 to 4 components, known before recording device code.
    template<typename Word, typename Inputs>
    [[nodiscard]] constexpr Word evaluate(const Word &initial, const Inputs &v) const noexcept {
        Word a = initial;
        Word b = initial;
        Word c = initial;
        add(a, v[0]);
        if (v.size() >= 2u) { add(b, v[1]); }
        if (v.size() >= 3u) { add(c, v[2]); }
        if (v.size() == 4u) {
            const auto mix = [&](Word &x, Word &y, Word &z, unsigned shift) {
                subtract(x, z);
                xor_assign(x, rotate_left(z, shift));
                add(z, y);
            };
            mix(a, b, c, 4u);
            mix(b, c, a, 6u);
            mix(c, a, b, 8u);
            mix(a, b, c, 16u);
            mix(b, c, a, 19u);
            mix(c, a, b, 4u);
            add(a, v[3]);
        }
        finalize(a, b, c);
        return c;
    }
};

template<typename... Values>
[[nodiscard]] constexpr std::uint32_t hash(Values... values) noexcept {
    static_assert(sizeof...(values) >= 1u && sizeof...(values) <= 4u);
    using Word = std::uint32_t;
    constexpr auto ops = Operations{
        [](Word &a, Word b) { a += b; },
        [](Word &a, Word b) { a -= b; },
        [](Word &a, Word b) { a ^= b; },
        [](Word a, unsigned shift) { return std::rotl(a, static_cast<int>(shift)); }};
    const std::array<Word, sizeof...(values)> input{static_cast<Word>(values)...};
    return ops.evaluate(seed(input.size()), input);
}

} // namespace psycles::core::lookup3
