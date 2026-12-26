#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/core/device/spherical.h> through the Psycles::luisa target."
#endif

#include <cmath>

#include <luisa/dsl/sugar.h>

#include <psycles/core/device/vector_math.h>

namespace psycles::core::spherical {

inline constexpr float pi = 3.1415926535897932f;
inline constexpr float two_pi = 6.2831853071795864f;

[[nodiscard]] inline luisa::compute::Float3
normalize_or(luisa::compute::Float3 value,
             luisa::compute::Float3 fallback) noexcept {
    return core::vector_math::normalize_above_or(
        value, fallback, 1.0e-20f);
}

// A direction on the z axis has no unique azimuth. Cycles' CPU and HIP math
// libraries resolve atan2(0, 0) to zero, but GLSL.std.450 leaves that input
// undefined. State the canonical meridian explicitly so spherical mappings
// remain identical on every Luisa backend.
[[nodiscard]] inline luisa::compute::Float
canonical_direction_azimuth(
    luisa::compute::Float3 direction) noexcept {
    const auto has_azimuth =
        (direction.x != 0.0f) |
        (direction.y != 0.0f);
    return select(0.0f,
                  atan2(direction.y, direction.x),
                  has_azimuth);
}

// Stable angle between unit vectors. Unlike acos(dot(a, b)), this retains
// precision for solar-disc-sized separations. Cycles uses this relation for
// both Nishita evaluation and finite-cone membership, so keep it shared.
[[nodiscard]] inline luisa::compute::Float
precise_angle(luisa::compute::Float3 a,
              luisa::compute::Float3 b) noexcept {
    return 2.0f * atan2(length(a - b), length(a + b));
}

// Height of a spherical cap on the unit sphere. The direct expression
// 1 - cos(radius) catastrophically cancels for sun-sized angles when a GPU
// backend lowers cos to a fast approximation. This equivalent half-angle
// identity remains well-conditioned as radius approaches zero.
[[nodiscard]] inline float unit_cap_height(float angular_radius) noexcept {
    const auto sine_half = std::sin(0.5f * angular_radius);
    return 2.0f * sine_half * sine_half;
}

[[nodiscard]] inline luisa::compute::Float
unit_cap_height(luisa::compute::Float angular_radius) noexcept {
    // Fast device sine can round tiny arguments to zero. Evaluate
    // 1 - cos(r) through r^4 where the omitted relative term r^4/360
    // is below single-precision roundoff.
    const auto r2 = angular_radius * angular_radius;
    const auto sine_half = sin(0.5f * angular_radius);
    return select(2.0f * sine_half * sine_half,
                  r2 * (0.5f - r2 / 24.0f),
                  r2 < 1.0f / 256.0f);
}

// Exact solid angle of a cone/spherical cap with angular radius r:
//   Omega = 2 pi (1 - cos(r)) = 4 pi sin^2(r / 2).
[[nodiscard]] inline float cap_solid_angle(float angular_radius) noexcept {
    return two_pi * unit_cap_height(angular_radius);
}

[[nodiscard]] inline luisa::compute::Float
cap_solid_angle(luisa::compute::Float angular_radius) noexcept {
    return two_pi * unit_cap_height(angular_radius);
}

} // namespace psycles::core::spherical
