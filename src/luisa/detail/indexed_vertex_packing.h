#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

// Lossless, random-access streams for the pages produced by indexed quad
// refinement. The header and the first part of each vertex can be read
// independently. Only overflowing blocks have a dependent tail read.
namespace psycles::luisa_backend::detail::vertex_packing {

using Word = std::array<std::uint32_t, 4>;
inline constexpr std::uint32_t group_bits = 6u;
inline constexpr std::uint32_t group_size = 1u << group_bits;
inline constexpr std::uint32_t position_words = 1u + group_size / 2u + group_size / 4u;
inline constexpr std::uint32_t frame_words = 2u + group_size / 2u;
inline constexpr std::uint32_t normal_offset = 1u + group_size / 2u;
inline constexpr std::uint32_t uv_words = 1u + group_size / 4u;
// A traversal block contains eight leaves. Their sixteen endpoints
// share one header and do not need a vertex normal stream.
inline constexpr std::uint32_t leaf_points = 16u;
inline constexpr std::uint32_t leaf_words = 1u + leaf_points / 2u;
inline constexpr std::uint32_t wide = 1u << 31u;
inline constexpr std::uint32_t shift_mask = 31u;
inline constexpr std::uint32_t z_shift_bits = 5u;

// An intermediate tail stores eight unsigned 16-bit high parts per
// uint4. Page-local word offsets are multiples of eight. The low ten bits
// carry the widths, leaving 20 bits for offsets in units of eight words.
inline constexpr std::uint32_t short_tail = 1u << 30u;
inline constexpr std::uint32_t width_bits = 2u * z_shift_bits;
inline constexpr std::uint32_t width_mask = (1u << width_bits) - 1u;
inline constexpr std::uint32_t tail_shift = width_bits - 3u;
inline constexpr std::uint32_t tail_mask = (short_tail - 1u) & ~width_mask;

struct Stats {
    std::uint64_t blocks{};
    std::uint64_t spills{};
    std::uint64_t short_spills{};
};

enum class Field { position_normal, uv, bounds, tangent };

// Each uint4 holds one float3 with optional normal/owner, or two float2 records.
// Use integer differences of the original bit patterns. XYZ and UV are never
// converted to another floating point format. This also preserves -0 and NaNs.
template<Field field, typename T>
[[nodiscard]] std::vector<T> encode_field(std::span<const T> input, Stats &stats, bool split_tail = false) {
    constexpr bool IsUV = field == Field::uv;
    constexpr bool has_normals = field == Field::position_normal;
    constexpr auto points = field == Field::bounds ? leaf_points : group_size;
    constexpr auto records = IsUV ? points / 2u : points;
    constexpr auto stride = IsUV ? uv_words : has_normals ? position_words :
                            (field == Field::tangent ? frame_words : leaf_words);
    constexpr auto extra = points / 4u;
    const auto groups = input.size() / records + (input.size() % records != 0u);
    if constexpr (field == Field::bounds || has_normals) { split_tail = false; }
    const auto limit = split_tail ? short_tail >> tail_shift : wide;
    if (groups > (limit - 8u) / (stride + extra)) {
        throw std::overflow_error{"indexed vertex page address space"};
    }
    std::size_t tail = groups * stride;
    if (split_tail) { tail = (tail + 7u) & ~std::size_t{7u}; }
    const auto body = tail;
    std::vector<T> result(body + groups * extra);
    for (std::size_t group = 0; group < groups; ++group) {
        const auto first = group * records;
        const auto count = std::min<std::size_t>(records, input.size() - first);
        std::array<Word, points> vertices;
        Word lo{UINT32_MAX, UINT32_MAX, UINT32_MAX, 0u}, hi{};
        const auto append = [&](std::size_t i, Word v) {
            vertices[i] = v;
            for (auto d = 0u; d < (IsUV ? 2u : 3u); ++d) {
                lo[d] = std::min(lo[d], v[d]);
                hi[d] = std::max(hi[d], v[d]);
            }
        };
        for (std::size_t i = 0; i < count; ++i) {
            const auto v = std::bit_cast<Word>(input[first + i]);
            if constexpr (IsUV) {
                append(i * 2u, {v[0], v[1], 0u, 0u});
                append(i * 2u + 1u, {v[2], v[3], 0u, 0u});
            } else {
                append(i, v);
            }
        }
        std::fill(vertices.begin() + count * (IsUV ? 2u : 1u), vertices.end(), vertices[0]);
        const auto bits = [&](unsigned d) {
            return std::max(1u, static_cast<unsigned>(std::bit_width(hi[d] - lo[d])));
        };
        const auto bx = bits(0u), by = bits(1u), bz = IsUV ? 0u : bits(2u);
        // X (and Z) occupy the high bits. Y fills the low bits and,
        // optionally, one extra halfword. A 32-bit axis uses a zero shift.
        constexpr auto capacity = IsUV ? 32u : 64u;
        const auto width = bx + by + bz;
        const auto spill = width > capacity || (!split_tail && (bx == 32u || bz == 32u));
        const auto small = split_tail && spill && width <= capacity + 16u;
        const auto raw = spill && !small;
        const auto sx = 32u - bx, sz = IsUV ? 0u : 32u - bz;
        const auto address = group * stride;
        lo[3] = raw ? wide | static_cast<std::uint32_t>(tail) : sx | (sz << z_shift_bits);
        if (small) { lo[3] |= short_tail | (static_cast<std::uint32_t>(tail) << tail_shift); }
        if constexpr (IsUV) { lo[2] = 0u; }
        result[address] = std::bit_cast<T>(lo);
        if constexpr (field == Field::tangent) {
            const auto owner = vertices.front()[3];
            for (const auto &v : vertices) {
                if (v[3] != owner) { throw std::logic_error{"indexed frame crosses owners"}; }
            }
            result[address + normal_offset] = std::bit_cast<T>(Word{owner, 0u, 0u, 0u});
        }
        Word extension{};
        for (auto i = 0u; i < points; i += 4u) {
            Word low{}, high{}, normals{}, last{};
            for (auto j = 0u; j < 4u; ++j) {
                const auto &v = vertices[i + j];
                const auto x = v[0] - lo[0], y = v[1] - lo[1];
                if constexpr (IsUV) {
                    low[j] = raw ? v[0] : (x << sx) | (y & ((1u << sx) - 1u));
                    last[j] = v[1];
                } else {
                    auto &dst = j < 2u ? low : high;
                    const auto k = (j & 1u) * 2u;
                    dst[k] = raw ? v[0] : (x << sx) | (y & ((1u << sx) - 1u));
                    dst[k + 1u] = raw ? v[1] : ((v[2] - lo[2]) << sz) | ((y >> sx) & ((1u << sz) - 1u));
                    last[j] = v[2];
                    if constexpr (has_normals) { normals[j] = v[3]; }
                }
                if (small) {
                    // Only reached when the available low bits are fewer
                    // than Y's width, hence sx + sz is strictly below 32.
                    extension[((i + j) & 7u) >> 1u] |= (y >> (sx + sz)) << ((j & 1u) * 16u);
                }
            }
            const auto id = address + 1u + i / (IsUV ? 4u : 2u);
            result[id] = std::bit_cast<T>(low);
            if constexpr (!IsUV) {
                result[id + 1u] = std::bit_cast<T>(high);
            }
            if constexpr (has_normals) {
                result[address + normal_offset + i / 4u] = std::bit_cast<T>(normals);
            }
            if (raw) { result[tail++] = std::bit_cast<T>(last); }
            if (small && (i & 4u)) {
                result[tail++] = std::bit_cast<T>(extension);
                extension = {};
            }
        }
        stats.spills += spill;
        stats.short_spills += small;
    }
    stats.blocks += groups;
    result.resize(tail == body ? groups * stride : tail);
    return result;
}

// The three-word layout needs no header or escape stream. Decide after
// encoding the actual page, including wide blocks, and reuse its storage.
template<typename T, Field field = Field::bounds>
[[nodiscard]] bool replace_with_xyz_if_smaller_or_equal(std::span<const T> input, std::vector<T> &packed) {
    static_assert(field == Field::bounds || field == Field::tangent);
    constexpr bool frames = field == Field::tangent;
    if (input.empty() || input.size() % (frames ? group_size : leaf_points) != 0u) {
        throw std::logic_error{"incomplete indexed XYZ page"};
    }
    // The tight frame stream appends an owner record after each complete
    // group. Only the last uint4 on the last page can have unused lanes.
    const auto records = input.size() + (frames ? input.size() / group_size : 0u);
    const auto size = (records * 3u + 3u) / 4u;
    if (packed.size() < size) { return false; }
    packed.resize(size);
    Word word{};
    std::size_t lane = 0u;
    const auto push = [&](std::uint32_t x) {
        word[lane & 3u] = x;
        if ((++lane & 3u) == 0u) {
            packed[lane / 4u - 1u] = std::bit_cast<T>(word);
            word = {};
        }
    };
    for (std::size_t i = 0u; i < input.size(); ++i) {
        const auto v = std::bit_cast<Word>(input[i]);
        push(v[0]);
        push(v[1]);
        push(v[2]);
        if constexpr (frames) {
            if ((i + 1u) % group_size == 0u) {
                push(v[3]);
                push(0u);
                push(0u);
            }
        }
    }
    if (lane & 3u) { packed.back() = std::bit_cast<T>(word); }
    return true;
}

template<bool IsUV, typename T>
[[nodiscard]] std::vector<T> encode(std::span<const T> input, Stats &stats, bool split_tail = false) {
    return encode_field<IsUV ? Field::uv : Field::position_normal>(input, stats, split_tail);
}

} // namespace psycles::luisa_backend::detail::vertex_packing
