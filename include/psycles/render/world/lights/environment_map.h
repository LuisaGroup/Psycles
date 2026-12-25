#pragma once

#include <psycles/core/constants.h>
#include <psycles/core/device/spherical.h>
#include <psycles/platform/fast_math.h>

#include <cstdint>

#include <luisa/dsl/sugar.h>

namespace psycles::render::environment_map {

// The environment bake and the direction sampler must use the same seam,
// pole convention and azimuth rounding.
[[nodiscard]] inline luisa::compute::Float3
equirectangular_to_direction(luisa::compute::Float u,
                             luisa::compute::Float v) noexcept {
    // phi = pi - 2*pi*u => cos(phi) = -cos(2*pi*u), sin(phi) = sin(2*pi*u).
    const auto azimuth = platform::fast_math::sine_cosine_turns(u);
    const auto theta = core::pi * (1.0f - v);
    const auto sine_theta = sin(theta);
    return luisa::compute::make_float3(
        -sine_theta * azimuth.cosine, sine_theta * azimuth.sine, cos(theta));
}

struct MapCoordinates {
    luisa::compute::Float2 uv;
    luisa::compute::Float sin_theta;
};

[[nodiscard]] inline MapCoordinates
map_coordinates(luisa::compute::Float3 direction) noexcept {
    direction = core::spherical::normalize_or(
        direction, luisa::compute::make_float3(0.0f, 0.0f, -1.0f));
    const auto u = fract(
        (core::pi - core::spherical::canonical_direction_azimuth(direction)) /
        core::two_pi);
    // Near a pole, z can round to +/-1 even with a nonzero horizontal
    // component. Keep the texture's latitude convention for CDF lookup,
    // but compute the solid-angle Jacobian directly. Re-evaluating
    // sin(pi * v) can even turn negative for v == 1.
    const auto sine = length(direction.xy());
    const auto v = 1.0f - acos(clamp(direction.z, -1.0f, 1.0f)) / core::pi;
    return {luisa::compute::make_float2(u, v), sine};
}

[[nodiscard]] inline luisa::compute::Float2
direction_to_equirectangular(luisa::compute::Float3 direction) noexcept {
    return map_coordinates(direction).uv;
}

// Box-integrate the original equal-solid-angle texels. A bright source
// smaller than a bin must never disappear between downsampled bake rays.
// Integer overlaps handle non-divisible dimensions without dropping an edge.
template<typename Read>
[[nodiscard]] inline luisa::compute::Float
integrated_importance(luisa::compute::UInt2 bin, std::uint32_t native,
                      std::uint32_t size, const Read &read) noexcept {
    using namespace luisa::compute;
    const auto a = bin * native;
    const auto b = a + native;
    const auto first = a / size;
    const auto count = (b - 1u) / size + 1u - first;
    Float result = 0.f;
    $for(j, count.y) {
        const auto y = first.y + j;
        const auto dy = min(b.y, (y + 1u) * size) - max(a.y, y * size);
        $for(i, count.x) {
            const auto x = first.x + i;
            const auto dx = min(b.x, (x + 1u) * size) - max(a.x, x * size);
            const auto v = read(x, y);
            $if((v > 0.f) & !luisa::compute::dsl::isinf(v)) {
                result += v * (cast<float>(dx * dy) / (float(native) * float(native)));
            };
        };
    };
    return result;
}

} // namespace psycles::render::environment_map
