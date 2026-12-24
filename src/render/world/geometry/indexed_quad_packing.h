#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace psycles::luisa_backend::detail::quad_packing {

using Quad = std::array<std::uint32_t, 4>;
inline constexpr std::uint32_t block_bits = 6u;
inline constexpr std::uint32_t block_size = 1u << block_bits;

// The SVM uses non-negative signed primitive ids. Keep the historical
// split when both streams fit. Otherwise move the boundary, preserving
// the low bit that identifies the two triangles of a quad.
inline constexpr std::uint64_t primitive_limit = 1ull << 31u;
inline constexpr std::uint32_t default_base = 1u << 30u;
inline constexpr std::uint32_t triangles_per_block = block_size * 2u;
[[nodiscard]] constexpr std::uint32_t primitive_base(
    std::uint64_t dense_end, std::uint64_t blocks) {
    if (!blocks || blocks > primitive_limit / triangles_per_block) {
        throw std::overflow_error{"invalid indexed triangle block count"};
    }
    const auto start = primitive_limit - blocks * triangles_per_block;
    if (dense_end > start) {
        throw std::overflow_error{"dense and indexed triangles exceed signed primitive range"};
    }
    const auto aligned = (dense_end + 1u) & ~std::uint64_t{1u};
    return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(default_base, aligned, start));
}

// Reordered leaves store four source quad ids per word. Align the first
// word to a complete block so a one-based block link fits alongside the
// six count bits. Zero continues to indicate implicit source order.
inline constexpr std::uint32_t map_alignment = block_size / 4u;
inline constexpr std::uint32_t quad_limit = 1u << 30u;
[[nodiscard]] constexpr std::uint32_t pack_leaf_block(
    std::uint32_t count, bool reordered, std::uint64_t first_map_word) {
    if (!count || count > block_size) { throw std::invalid_argument{"invalid indexed quad count"}; }
    if (!reordered) { return count - 1u; }
    if (first_map_word % map_alignment || first_map_word >= quad_limit / 4u) {
        throw std::overflow_error{"invalid indexed leaf order address"};
    }
    const auto link = static_cast<std::uint32_t>(first_map_word / map_alignment + 1u);
    return (link << block_bits) | (count - 1u);
}

// Every representation occupies a multiple of the smallest encoded block.
inline constexpr std::uint32_t grid = 1u << 31u;
inline constexpr std::uint32_t reverse = 1u << 30u;
inline constexpr std::uint32_t wide = 1u << 29u;
inline constexpr std::uint32_t address_mask = wide - 1u;
inline constexpr std::uint32_t index_alignment = block_size / 4u;
static_assert(quad_limit / index_alignment <= address_mask);
[[nodiscard]] constexpr std::uint32_t pack_address(std::uint64_t first_word) {
    if (first_word % index_alignment || first_word >= quad_limit) {
        throw std::overflow_error{"invalid indexed quad address"};
    }
    return static_cast<std::uint32_t>(first_word / index_alignment);
}
// The 16-bit window includes every newly emitted vertex, and as many
// previous vertices as possible. Addition and subtraction wrap modulo 2^32.
inline constexpr std::uint32_t history = 65536u - 4u * block_size;

struct Block {
    std::uint32_t flags{};
    std::uint32_t first_center{};
    std::array<Quad, block_size> words;

    [[nodiscard]] std::uint32_t word_count() const noexcept {
        return !(flags & grid) ? block_size : (flags & wide) ? block_size / 2u : block_size / 4u;
    }
};

// Four adjacent child quads. Match on complete vertex indices after UV
// splitting, including all four spokes. Equal positions are insufficient.
//
//   a[0] --- a[1] --- b[1]
//     |        |        |
//   d[0] --- a[2] --- b[2]
//     |        |        |
//   d[3] --- c[3] --- c[2]
[[nodiscard]] inline bool siblings(const Quad &a, const Quad &b, const Quad &c, const Quad &d) noexcept {
    return a[1] == b[0] && a[2] == b[3] && a[2] == c[0] && a[2] == d[1] &&
           b[2] == c[1] && a[3] == d[0] && d[2] == c[3];
}

// One permutation per prototype. The caller streams all attributes of a
// vertex together on first use. Keep the original primitive numbers even
// when traversal applies its own independent permutation of the leaves.
class Encoder {
    std::vector<std::uint32_t> _ids;
    std::uint32_t _next;

public:
    Encoder(std::size_t vertices, std::uint32_t first)
        : _ids(vertices, UINT32_MAX), _next{first} {
        if (vertices > UINT32_MAX - first) { throw std::overflow_error{"quad vertex range"}; }
    }

    template<typename Emit>
    void encode(std::span<const Quad> faces, Block &out, Emit &&emit) {
        if (faces.empty() || faces.size() > block_size) { throw std::invalid_argument{"quad block size"}; }
        const auto map = [&](std::uint32_t vertex) {
            if (vertex >= _ids.size()) { throw std::out_of_range{"invalid indexed corner"}; }
            auto &id = _ids[vertex];
            if (id == UINT32_MAX) {
                id = _next++;
                emit(vertex);
            }
            return id;
        };
        const auto raw = [&] {
            out.flags = 0u;
            out.first_center = 0u;
            for (std::size_t i = 0; i < faces.size(); ++i) {
                const auto &q = faces[i];
                out.words[i] = {map(q[0]), map(q[1]), map(q[2]), map(q[3])};
            }
            std::fill(out.words.begin() + faces.size(), out.words.end(), Quad{});
        };
        if (faces.size() != block_size) { return raw(); }
        const auto reversed = !siblings(faces[0], faces[1], faces[2], faces[3]);
        const auto step = reversed ? 3u : 1u;
        const auto center = _next;
        for (std::uint32_t i = 0; i < block_size; i += 4u) {
            const auto *q = faces.data() + i;
            if (!siblings(q[0], q[step], q[2], q[4u - step]) || map(q[0][2]) != center + i / 4u) {
                return raw();
            }
        }
        // A ring carries each outer vertex and the following spoke once.
        // The shared center is implicit. If the ring reaches back too far,
        // write both arrays at full precision instead of cloning vertices.
        std::array<Quad, block_size / 4u> corners, spokes;
        const auto base = center - history;
        std::uint32_t range = 0u;
        for (std::uint32_t i = 0; i < block_size / 4u; ++i) {
            for (std::uint32_t j = 0; j < 4u; ++j) {
                const auto &q = faces[4u * i + ((j * step) & 3u)];
                const auto a = corners[i][j] = map(q[j]);
                const auto b = spokes[i][j] = map(q[(j + 1u) & 3u]);
                range |= (a - base) | (b - base);
            }
        }
        out.flags = grid | (reversed ? reverse : 0u);
        out.first_center = center;
        if (range > 65535u) {
            out.flags |= wide;
            for (std::uint32_t i = 0; i < block_size / 4u; ++i) {
                out.words[i * 2u] = corners[i];
                out.words[i * 2u + 1u] = spokes[i];
            }
        } else {
            for (std::uint32_t i = 0; i < block_size / 4u; ++i) {
                for (std::uint32_t j = 0; j < 4u; ++j) {
                    out.words[i][j] = (corners[i][j] - base) | ((spokes[i][j] - base) << 16u);
                }
            }
        }
    }

    template<typename Emit>
    void finish(Emit &&emit) const {
        for (std::size_t i = 0; i < _ids.size(); ++i) {
            if (_ids[i] == UINT32_MAX) { emit(static_cast<std::uint32_t>(i)); }
        }
    }
};

} // namespace psycles::luisa_backend::detail::quad_packing
