#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/sensors/filter_sampling.h> through the Psycles::luisa target."
#endif

#include <cstdint>

#include <psycles/render/sensors/pixel_filter.h>

#include <luisa/dsl/sugar.h>

namespace psycles::render::sensors::film::filter {

[[nodiscard]] inline luisa::compute::Float
sample(const luisa::compute::BufferFloat &table,
       luisa::compute::Float random) noexcept {
    constexpr auto last_index =
        static_cast<std::uint32_t>(sensors::pixel_filter_table_size - 1u);
    const auto coordinate = luisa::compute::clamp(random, 0.0f, 1.0f) *
                            static_cast<float>(last_index);
    const auto index = luisa::compute::min(
        luisa::compute::cast<std::uint32_t>(coordinate), last_index);
    const auto next_index = luisa::compute::min(index + 1u, last_index);
    const auto interpolation = coordinate - luisa::compute::cast<float>(index);
    return luisa::compute::lerp(
        table.read(index), table.read(next_index), interpolation);
}

// Separable constant-density bins have a linear inverse on each CDF
// interval. A coarse lookup gives a lower bound on the interval; in
// particular it never discards nonzero tail bins near the support edge.
[[nodiscard]] inline luisa::compute::Float
sample_piecewise(const luisa::compute::BufferFloat &table,
                 luisa::compute::Float random) noexcept {
    using namespace luisa::compute;
    constexpr auto coarse_count =
        static_cast<std::uint32_t>(sensors::filter_coarse_count);
    constexpr auto coarse_begin =
        static_cast<std::uint32_t>(sensors::filter_coarse_begin);
    constexpr auto cdf_begin =
        static_cast<std::uint32_t>(sensors::filter_cdf_begin);
    const auto u = clamp(random, 0.f, 1.f);
    const auto count = table.read(0u);
    const auto radius = table.read(1u);
    const auto slot = min(cast<std::uint32_t>(u * static_cast<float>(coarse_count)),
                          coarse_count - 1u);
    UInt i = cast<std::uint32_t>(table.read(coarse_begin + slot));
    Float lo = table.read(cdf_begin + i);
    Float hi = table.read(cdf_begin + i + 1u);
    $while((i + 1u < cast<std::uint32_t>(count)) & (u >= hi)) {
        i += 1u;
        lo = hi;
        hi = table.read(cdf_begin + i + 1u);
    };
    Float offset = u - lo;
    $if(hi > lo) { offset /= hi - lo; };
    return .5f + lerp(-radius, radius, (cast<float>(i) + offset) / count);
}

} // namespace psycles::render::sensors::film::filter
