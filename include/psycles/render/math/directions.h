#pragma once

#include <psycles/render/math/disk.h>
#include <psycles/render/math/frame.h>
#include <cmath>

namespace psycles::luisa_backend::cycles_sample_mapping {

inline constexpr float inverse_pi = 0.31830988618379067154f;
inline constexpr float inverse_two_pi = 0.15915494309189533577f;

struct CosineHemisphereSample {
    luisa::compute::Float3 direction;
    luisa::compute::Float pdf;
};

struct UniformHemisphereSample {
    luisa::compute::Float3 direction;
    luisa::compute::Float pdf;
};

struct UniformConeSample {
    luisa::compute::Float3 direction;
    luisa::compute::Float cosine;
    luisa::compute::Float pdf;
};

// Cycles deliberately switches to the second-order small-angle relation.
// This is part of the cone measure: sampling and PDF evaluation must use the
// same value or MIS is biased, and replacing it with an independently stable
// trigonometric identity changes path-by-path results for solar discs.
[[nodiscard]] inline float
one_minus_cosine_from_angle(float angle) noexcept {
    return angle > 0.02f ? 1.0f - std::cos(angle)
                         : 0.5f * angle * angle;
}

[[nodiscard]] inline luisa::compute::Float
one_minus_cosine_from_angle(luisa::compute::Float angle) noexcept {
    using namespace luisa::compute;
    return select(0.5f * angle * angle,
        1.0f - cos(angle),
        angle > 0.02f);
}

// The disk map, basis orientation, and lack of a final renormalization
// are one deterministic sampling invariant. The input normal is
// expected to be unit length, matching the Cycles closure contract.
[[nodiscard]] inline CosineHemisphereSample sample_cosine_hemisphere(
    luisa::compute::Float3 normal,
    luisa::compute::Float2 random) noexcept {
    using namespace luisa::compute;
    const auto disk = sample_uniform_disk(random);
    const auto cosine = sqrt(max(1.0f - dot(disk, disk), 0.0f));
    const auto basis = make_orthonormals(normal);
    return {.direction = disk.x * basis.tangent +
                         disk.y * basis.bitangent + cosine * normal,
        .pdf = cosine * inverse_pi};
}

// Cycles' uniform-hemisphere map is not the usual polar parameterization.
// It lifts the same concentric disk sample with z = 1 - r^2 and rescales the
// disk by sqrt(z + 1). This exact square-to-direction mapping is observable
// through the renderer's correlated RNG dimensions.
[[nodiscard]] inline UniformHemisphereSample sample_uniform_hemisphere(
    luisa::compute::Float3 normal,
    luisa::compute::Float2 random) noexcept {
    using namespace luisa::compute;
    auto disk = sample_uniform_disk(random);
    const auto z = 1.0f - dot(disk, disk);
    disk *= sqrt(max(z + 1.0f, 0.0f));
    const auto basis = make_orthonormals(normal);
    return {.direction = disk.x * basis.tangent +
                         disk.y * basis.bitangent + z * normal,
        .pdf = inverse_two_pi};
}

[[nodiscard]] inline luisa::compute::Float cosine_hemisphere_pdf(
    luisa::compute::Float3 normal,
    luisa::compute::Float3 direction) noexcept {
    using namespace luisa::compute;
    const auto cosine = dot(normal, direction);
    return select(0.0f, cosine * inverse_pi, cosine > 0.0f);
}

// Cycles evaluates 1 - cos(theta) directly from sin(theta)^2 so tiny
// finite lights retain their solid angle in single precision. The
// branch point and second-order limit are part of the light-sampling
// measure.
[[nodiscard]] inline luisa::compute::Float
sin_squared_to_one_minus_cosine(
    luisa::compute::Float sine_squared) noexcept {
    using namespace luisa::compute;
    return select(0.5f * sine_squared,
        1.0f - sqrt(max(1.0f - sine_squared, 0.0f)),
        sine_squared > 0.0004f);
}

// Uniform solid-angle cone sampling in Cycles is not the usual polar
// (u, phi) map. It first applies the concentric square-to-disk map and
// then remaps the disk radius. This keeps the deterministic Sobol
// pairing as well as the target density.
[[nodiscard]] inline UniformConeSample sample_uniform_cone(
    luisa::compute::Float3 axis,
    luisa::compute::Float one_minus_cosine,
    luisa::compute::Float2 random) noexcept {
    using namespace luisa::compute;

    const auto disk = sample_uniform_disk(random);
    const auto radius_squared = dot(disk, disk);
    const auto cosine = 1.0f - radius_squared * one_minus_cosine;
    const auto radial_scale = sqrt(max(
        one_minus_cosine * (2.0f - one_minus_cosine * radius_squared),
        0.0f));
    const auto mapped = disk * radial_scale;
    const auto basis = make_orthonormals(axis);
    const auto finite_direction = mapped.x * basis.tangent +
                                  mapped.y * basis.bitangent +
                                  cosine * axis;
    const auto finite_pdf = inverse_two_pi / one_minus_cosine;
    const auto finite = one_minus_cosine > 0.0f;
    return {.direction = select(axis, finite_direction, finite),
        .cosine = select(1.0f, cosine, finite),
        .pdf = select(1.0f, finite_pdf, finite)};
}

[[nodiscard]] inline luisa::compute::Float3 sample_uniform_sphere(
    luisa::compute::Float2 random) noexcept {
    using namespace luisa::compute;
    const auto z = 1.0f - 2.0f * random.x;
    const auto radius = sqrt(max(1.0f - z * z, 0.0f));
    const auto phi = 2.0f * pi * random.y;
    return make_float3(radius * cos(phi), radius * sin(phi), z);
}

// Exact Cycles spherical_cos_to_direction convention. The caller supplies
// cos(theta), not theta; keeping this helper explicit prevents closure
// samplers from silently exchanging the polar axis or recomputing acos.
[[nodiscard]] inline luisa::compute::Float3 spherical_cos_to_direction(
    luisa::compute::Float cosine,
    luisa::compute::Float azimuth) noexcept {
    using namespace luisa::compute;
    const auto sine = sqrt(max(1.0f - cosine * cosine, 0.0f));
    return make_float3(
        sine * cos(azimuth), sine * sin(azimuth), cosine);
}

} // namespace psycles::luisa_backend::cycles_sample_mapping
