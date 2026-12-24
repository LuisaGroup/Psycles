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

} // namespace psycles::luisa_backend::cycles_sampler
