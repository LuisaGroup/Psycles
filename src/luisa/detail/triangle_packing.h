#pragma once

#include <psycles/compiler/cycles_svm_types.h>
#include <psycles/contract/cycles_abi.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace psycles::luisa_backend::detail::triangle_packing {

using Triple = compiler::cycles_svm::packed_uint3;
using U = std::uint32_t;
inline constexpr U block_bits = 6u;
inline constexpr U block_size = 1u << block_bits;
inline constexpr U extended = 1u << 31u;
inline constexpr U inline_shader = contract::cycles_abi::shader_cast_shadow;

struct Stats {
    U blocks{};
    U extended_blocks{};
    U mixed_shaders{};
    U relative_blocks{};
};

// The primitive domain is sparse and may include holes. Encoding never
// changes its numbering. Address pairs by primitive/2, so the low half can
// be fetched in parallel with a block's header. For a large span, append
// the high halves without assuming any vertex or material index is small.
inline bool encode(std::vector<Triple> &indices, std::vector<U> &shaders, Stats &stats) {
    if (indices.size() != shaders.size() || indices.size() < block_size ||
        indices.size() > inline_shader) { return false; }
    const auto n = static_cast<U>(indices.size());
    const auto blocks = (n + block_size - 1u) >> block_bits;
    // First pass only collects the directory, so a mesh with poor locality
    // does not cause a second full copy or a larger device allocation.
    std::vector<U> directory(2u * blocks);
    U pairs = (n + 1u) / 2u, shader_count = 2u * blocks;
    Stats result{blocks};
    for (U b = 0; b < blocks; ++b) {
        const U first = b * block_size;
        const auto end = std::min(first + block_size, n);
        const auto shader = shaders[first];
        bool uniform = (shader & inline_shader) != 0u;
        U lo = UINT32_MAX, hi = 0u;
        for (auto i = first; i < end; ++i) {
            const auto v = indices[i];
            lo = std::min({lo, v.x, v.y, v.z});
            hi = std::max({hi, v.x, v.y, v.z});
            uniform &= shader == shaders[i];
        }
        if (hi - lo <= 65535u && lo < extended) {
            directory[2u * b] = lo;
            result.relative_blocks += lo != 0u;
        } else {
            directory[2u * b] = extended | pairs;
            pairs += (end - first + 1u) / 2u;
            ++result.extended_blocks;
        }
        if (uniform) {
            directory[2u * b + 1u] = shader;
        } else {
            if (shader_count >= inline_shader - (end - first)) { return false; }
            directory[2u * b + 1u] = shader_count;
            shader_count += end - first;
            ++result.mixed_shaders;
        }
    }
    // Retain the original layout unless the whole table shrinks by >=25%.
    const auto bytes = std::uint64_t{pairs} * sizeof(Triple) + std::uint64_t{shader_count} * sizeof(U);
    if (bytes * 4u > std::uint64_t{n} * (sizeof(Triple) + sizeof(U)) * 3u) { return false; }

    std::vector<Triple> packed(pairs);
    directory.resize(shader_count);
    const auto combine = [](U x, U y) { return (x & 65535u) | (y << 16u); };
    for (U b = 0; b < blocks; ++b) {
        const auto first = b * block_size, end = std::min(first + block_size, n);
        const auto info = directory[2u * b], slot = directory[2u * b + 1u];
        const auto base = (info & extended) ? 0u : info;
        if (!(slot & inline_shader)) {
            std::copy_n(shaders.data() + first, end - first, directory.data() + slot);
        }
        for (auto i = first; i < end; i += 2u) {
            const auto a = indices[i], c = indices[std::min(i + 1u, end - 1u)];
            packed[i / 2u] = {combine(a.x - base, c.x - base),
                              combine(a.y - base, c.y - base),
                              combine(a.z - base, c.z - base)};
            if (info & extended) {
                packed[(info ^ extended) + (i - first) / 2u] = {
                    combine(a.x >> 16u, c.x >> 16u), combine(a.y >> 16u, c.y >> 16u),
                    combine(a.z >> 16u, c.z >> 16u)};
            }
        }
    }
    indices.swap(packed);
    shaders.swap(directory);
    stats = result;
    return true;
}

} // namespace psycles::luisa_backend::detail::triangle_packing
