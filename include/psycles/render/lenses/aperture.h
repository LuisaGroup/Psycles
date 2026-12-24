#pragma once

#include <psycles/render/math/disk.h>

#include <cmath>
#include <cstdint>

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::camera_sampling {

inline constexpr float pi = 3.1415926535897932f;

// Uniformly sample a regular polygon by selecting a corner triangle and
// sampling barycentric area within it. This is the finite-blade aperture
// counterpart of the concentric disk map.
[[nodiscard]] inline luisa::compute::Float2
sample_regular_polygon(luisa::compute::Float2 random,
                       std::uint32_t blade_count,
                       float rotation) noexcept {
    const auto corners = static_cast<float>(blade_count);
    auto u = random.x;
    auto v = random.y;
    const auto corner = floor(u * corners);
    u = u * corners - corner;
    u = sqrt(u);
    v *= u;
    u = 1.0f - u;

    const auto half_corner_angle = pi / corners;
    const auto point = luisa::compute::make_float2(
        (u + v) * std::cos(half_corner_angle),
        (u - v) * std::sin(half_corner_angle));
    const auto angle = rotation + corner * (2.0f * half_corner_angle);
    const auto cosine = cos(angle);
    const auto sine = sin(angle);
    return luisa::compute::make_float2(cosine * point.x - sine * point.y,
                                       sine * point.x + cosine * point.y);
}

[[nodiscard]] inline luisa::compute::Float2
sample_aperture(luisa::compute::Float2 random,
                std::uint32_t blade_count,
                float rotation) noexcept {
    if (blade_count == 0u) {
        return cycles_sample_mapping::sample_uniform_disk(random);
    }
    return sample_regular_polygon(random, blade_count, rotation);
}

} // namespace psycles::luisa_backend::camera_sampling
