#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace psycles::render::samplers::sobol {

// Cycles sampling constants, verified through Blender main@4fe17ef6.
// Keeping these values in one host/device contract prevents control-flow
// changes from shifting later random samples.
inline constexpr std::uint32_t min_sequence_size = 256u;
inline constexpr std::uint32_t max_sequence_size = 8192u;
inline constexpr std::uint32_t pattern_count = 256u;
inline constexpr std::uint32_t component_count = 4u;

struct Sample4 {
    float x{0.0f};
    float y{0.0f};
    float z{0.0f};
    float w{0.0f};
};

static_assert(sizeof(Sample4) == sizeof(float) * component_count);

[[nodiscard]] bool is_valid_sequence_size(
    std::uint32_t sequence_size) noexcept;

// Matches Cycles' next_power_of_two(clamped_aa_samples - 1), bounded by
// MIN_TAB_SOBOL_SAMPLES and MAX_TAB_SOBOL_SAMPLES.
[[nodiscard]] std::uint32_t sequence_size_for_samples(
    std::uint32_t sample_count) noexcept;

[[nodiscard]] std::vector<Sample4> generate_table(
    std::uint32_t sequence_size);

}// namespace psycles::render::samplers::sobol
