#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/samplers/tabulated_sobol.h> through the Psycles::luisa target."
#endif

#include <cstdint>

#include <psycles/render/samplers/address.h>
#include <psycles/render/samplers/owen.h>
#include <psycles/render/samplers/sobol_table.h>

#include <luisa/dsl/builtin.h>
#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::cycles_sampler {

static_assert(
    samplers::sobol::pattern_count == 256u,
    "The device Sobol shuffle specializes Cycles' 256-pattern table.");

using luisa::compute::Float;
using luisa::compute::Float2;
using luisa::compute::Float3;
using luisa::compute::Float4;
using luisa::compute::UInt;
using luisa::compute::make_float2;
using luisa::compute::make_float3;

using SobolTableExpr = luisa::compute::Expr<
    luisa::compute::Buffer<luisa::float4>>;

// Luisa DSL lowering of Cycles' TABULATED_SOBOL path for
// scrambling_distance == 1.0, verified through Blender main@4fe17ef6.
// The host side only builds the immutable lookup table; hashing, shuffling,
// dimension selection, and lookup remain device-side Luisa operations.

[[nodiscard]] inline UInt hash_wang_seeded_uint(
    UInt value,
    UInt seed) noexcept {
    value = (value ^ 61u) ^ seed;
    value += value << 3u;
    value ^= value >> 4u;
    value *= 0x27d4eb2du;
    return value;
}

[[nodiscard]] inline UInt shuffled_pattern_index(
    UInt dimension,
    UInt seed) noexcept {
    // NUM_TAB_SOBOL_PATTERNS is exactly 256, so the rejection loop in
    // Cycles' generic hash_shuffle_uint executes exactly once.
    UInt value = dimension & 0xffu;
    constexpr auto mask = std::uint32_t{0xffu};
    value ^= seed;
    value *= 0xe170893du;
    value ^= seed >> 16u;
    value ^= (value & mask) >> 4u;
    value ^= seed >> 8u;
    value *= 0x0929eb3fu;
    value ^= seed >> 23u;
    value ^= (value & mask) >> 1u;
    value *= 1u | (seed >> 27u);
    value *= 0x6935fa69u;
    value ^= (value & mask) >> 11u;
    value *= 0x74dcb303u;
    value ^= (value & mask) >> 2u;
    value *= 0x9e501cc3u;
    value ^= (value & mask) >> 2u;
    value *= 0xc860a3dfu;
    value &= mask;
    value ^= value >> 5u;
    return value;
}

[[nodiscard]] inline UInt shuffled_sample_index(
    UInt sample,
    UInt dimension,
    UInt seed,
    UInt sequence_size) noexcept {
    const auto pattern =
        shuffled_pattern_index(dimension, seed);
    const auto sample_mask = sequence_size - 1u;
    const auto shuffled = nested_uniform_scramble(
        sample,
        hash_wang_seeded_uint(dimension, seed));
    sample =
        (sample & ~sample_mask) |
        (shuffled & sample_mask);
    return ((pattern * sequence_size) + sample) %
           (sequence_size *
            samplers::sobol::pattern_count);
}

[[nodiscard]] inline Float4 sample_4d(
    SobolTableExpr table,
    UInt sequence_size,
    UInt sample,
    UInt rng_hash,
    UInt dimension) noexcept {
    return table.read(shuffled_sample_index(
        sample,
        dimension,
        rng_hash,
        sequence_size));
}

[[nodiscard]] inline Float sample_1d(
    SobolTableExpr table,
    UInt sequence_size,
    UInt sample,
    UInt rng_hash,
    UInt dimension) noexcept {
    return sample_4d(
               table,
               sequence_size,
               sample,
               rng_hash,
               dimension)
        .x;
}

[[nodiscard]] inline Float2 sample_2d(
    SobolTableExpr table,
    UInt sequence_size,
    UInt sample,
    UInt rng_hash,
    UInt dimension) noexcept {
    return sample_4d(
               table,
               sequence_size,
               sample,
               rng_hash,
               dimension)
        .xy();
}

// Exact lowering of Cycles path_branched_rng_2D. A branch does not consume or
// mutate the enclosing path state: it addresses the same Sobol sequence with
// sample' = sample * branch_count + branch and the caller-selected path
// dimension. Keeping this arithmetic in one named primitive prevents shader
// nodes with internal sampling loops from accidentally using the outer sample
// for every branch.
[[nodiscard]] inline Float2 sample_branched_2d(
    SobolTableExpr table,
    UInt sequence_size,
    UInt sample,
    UInt rng_hash,
    UInt rng_offset,
    UInt branch,
    UInt branch_count,
    std::uint32_t dimension) noexcept {
    return sample_2d(
        table,
        sequence_size,
        sample * branch_count + branch,
        rng_hash,
        path_state_dimension(rng_offset, dimension));
}

[[nodiscard]] inline Float3 sample_3d(
    SobolTableExpr table,
    UInt sequence_size,
    UInt sample,
    UInt rng_hash,
    UInt dimension) noexcept {
    return sample_4d(
               table,
               sequence_size,
               sample,
               rng_hash,
               dimension)
        .xyz();
}

}// namespace psycles::luisa_backend::cycles_sampler
