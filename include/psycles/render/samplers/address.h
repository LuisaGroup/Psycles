#pragma once

#include <cstdint>
#include <luisa/dsl/builtin.h>
#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::cycles_sampler {

using luisa::compute::UInt;

[[nodiscard]] inline UInt pixel_hash(
    UInt x,
    UInt y,
    UInt seed) noexcept {
    UInt qx = 1103515245u * ((x >> 1u) ^ y);
    UInt qy = 1103515245u * ((y >> 1u) ^ x);
    UInt hash = 1103515245u * (qx ^ (qy >> 3u));
    return hash ^ seed;
}

// Production path sampling is addressed from Cycles' explicit RNG state, not
// from an enclosing loop counter. Surface transparency, portals, volume
// bounds, subsurface walks, and future split paths can all advance rng_offset
// without sharing the same notion of a renderer loop iteration.
[[nodiscard]] inline UInt path_state_dimension(
    UInt rng_offset,
    std::uint32_t bounce_dimension) noexcept {
    return rng_offset + bounce_dimension;
}

// Current Cycles uses Hash Prospector to decorrelate variable-length random
// walks from the enclosing path dimensions. Heterogeneous volume tracking
// applies this once with seed 0xe35fad82 before advancing by one complete
// PRNG_BOUNCE_NUM block per candidate collision.
[[nodiscard]] inline UInt hash_hp_uint(UInt value) noexcept {
    value ^= value >> 16u;
    value *= 0x21f0aaadu;
    value ^= value >> 15u;
    value *= 0xd35a2d97u;
    value ^= value >> 15u;
    return value ^ 0xe6fe3bebu;
}

[[nodiscard]] inline UInt hash_hp_seeded_uint(
    UInt value,
    UInt seed) noexcept {
    seed ^= seed << 19u;
    return hash_hp_uint(value ^ seed);
}

[[nodiscard]] inline UInt scramble_path_offset(
    UInt rng_offset,
    UInt seed) noexcept {
    return hash_hp_seeded_uint(
               rng_offset, seed) &
           ~0x3u;
}

} // namespace psycles::luisa_backend::cycles_sampler
