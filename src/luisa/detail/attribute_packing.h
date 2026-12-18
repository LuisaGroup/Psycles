#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <vector>

namespace psycles::luisa_backend::detail::attribute_packing {

using Word = std::uint32_t;
inline constexpr Word sign_count = 16u;
inline constexpr Word sign_tag = 1u << 31u;
inline constexpr Word table_size = 256u;
inline constexpr Word sign_bits = 4u;
static_assert(sign_count == (1u << sign_bits));

// Keep logical SVM offsets and the original vertex/corner domains. The
// directory and its exact values live in a single buffer of the original
// stride. Read the directory as unsigned words, never as floating point.
template<typename T>
bool encode(std::vector<T> &values) {
    constexpr Word width = sizeof(T) / sizeof(Word);
    static_assert(sizeof(T) == width * sizeof(Word) && width >= 1 && width <= 3);
    constexpr Word step = width == 1 ? sign_count : (width-1)*4;
    using Bits = std::array<Word, width>;
    const auto size = values.size();
    if (size < table_size || size >= sign_tag) { return false; }
    const auto capacity = 3 * size / 4;
    std::vector<T> output;
    const auto heads = (size + step - 1) / step;
    if constexpr (width == 1) {
        // The high bit denotes an inline pattern of 16 exact +/-1 values.
        // Escape an entire group on any other bit pattern, including -0.
        std::size_t physical = heads;
        for (std::size_t i = 0; i < size; i += step) {
            const auto n = std::min<std::size_t>(size-i, step);
            if (!std::all_of(values.data()+i, values.data()+i+n, [](T v) {
                    return (std::bit_cast<Word>(v) & ~sign_tag) == std::bit_cast<Word>(1.f);
                })) {
                physical += n;
                if (physical > capacity) { return false; }
            }
        }
        output.reserve(physical);
        output.resize(heads);
        for (std::size_t i = 0; i < size; i += step) {
            Word signs = sign_tag;
            const auto n = std::min<std::size_t>(size-i, step);
            for (Word j = 0; j < n; ++j) {
                const auto bits = std::bit_cast<Word>(values[i+j]);
                if ((bits & ~sign_tag) != std::bit_cast<Word>(1.f)) {
                    signs = static_cast<Word>(output.size());
                    output.insert(output.end(), values.data()+i, values.data()+i+n);
                    break;
                }
                signs |= (bits >> 31u) << j;
            }
            output[i/step] = std::bit_cast<T>(signs);
        }
    } else {
        output.reserve(capacity);
        output.resize(heads);
        // One address and four/eight local byte indices per directory
        // entry. Only exact bit patterns are shared, including across UV
        // seams or sign changes. The lookup has one dependent read.
        for (std::size_t i = 0; i < size; i += table_size) {
            const auto first = static_cast<Word>(output.size());
            const auto n = std::min<std::size_t>(size-i, table_size);
            std::array<std::uint16_t, 2*table_size> slots{};
            Bits entry{};
            for (Word j = 0; j < n; ++j) {
                const auto key = std::bit_cast<Bits>(values[i+j]);
                Word hash{};
                for (auto word : key) { hash = (hash ^ word) * 0x9e3779b1u; }
                auto k = hash >> 23u;
                while (slots[k] && std::bit_cast<Bits>(output[first+slots[k]-1]) != key) {
                    k = (k+1u) & (2*table_size-1u);
                }
                if (!slots[k]) {
                    if (output.size() >= capacity) { return false; }
                    output.emplace_back(values[i+j]);
                    slots[k] = static_cast<std::uint16_t>(output.size()-first);
                }
                const auto lane = j % step;
                if (lane == 0) { entry = Bits{first}; }
                entry[1 + lane/4] |= Word(slots[k]-1u) << ((lane & 3u)*8u);
                if (lane+1 == step || j+1 == n) {
                    output[(i+j)/step] = std::bit_cast<T>(entry);
                }
            }
        }
    }
    values.swap(output);
    return true;
}

} // namespace psycles::luisa_backend::detail::attribute_packing
