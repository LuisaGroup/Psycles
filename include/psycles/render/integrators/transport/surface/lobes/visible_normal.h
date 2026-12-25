#pragma once

#include <psycles/core/device/disk.h>
#include <psycles/core/device/frame.h>
#include <psycles/render/integrators/transport/surface/lobes/microfacet_math.h>

namespace psycles::render::bsdf {

[[nodiscard]] inline luisa::compute::Float3
sample_ggx_visible_normal_local(
    luisa::compute::Float3 local_incoming,
    luisa::compute::Float alpha_x,
    luisa::compute::Float alpha_y,
    luisa::compute::Float2 random) noexcept {
    using namespace luisa::compute;

    const auto disk = core::sampling::sample_uniform_disk(random);
    return DeviceMicrofacet::visible_normal<DeviceMicrofacet::Domain::front>(
        local_incoming, alpha_x, alpha_y, disk.x, disk.y);
}

// GGX visible-normal sampling is a deterministic sample mapping. Cycles
// fixes both the world-space basis around `normal` and the concentric
// square-to-disk map; changing either preserves the density but breaks
// path-by-path correlation with its sampler.
[[nodiscard]] inline luisa::compute::Float3
sample_ggx_visible_normal(luisa::compute::Float3 normal,
    const core::sampling::OrthonormalBasis &world_basis,
    luisa::compute::Float3 incoming,
    luisa::compute::Float alpha_x,
    luisa::compute::Float alpha_y,
    luisa::compute::Float2 random) noexcept {
    using namespace luisa::compute;
    const auto local_incoming =
        make_float3(dot(world_basis.tangent, incoming),
            dot(world_basis.bitangent, incoming),
            dot(normal, incoming));
    const auto local_half = sample_ggx_visible_normal_local(
        local_incoming, alpha_x, alpha_y, random);
    return world_basis.tangent * local_half.x +
           world_basis.bitangent * local_half.y + normal * local_half.z;
}

[[nodiscard]] inline luisa::compute::Float3
sample_ggx_visible_normal(luisa::compute::Float3 normal,
    luisa::compute::Float3 incoming,
    luisa::compute::Float alpha,
    luisa::compute::Float2 random) noexcept {
    return sample_ggx_visible_normal(
        normal,
        core::sampling::make_orthonormals(normal),
        incoming,
        alpha,
        alpha,
        random);
}

// Cycles' Beckmann sampler draws the distribution of visible normals, not
// the underlying NDF. The error-function approximations and the bounded
// Newton/bisection solve below are part of its deterministic sample mapping;
// replacing them with a statistically equivalent inverse CDF breaks
// path-by-path correlation with Cycles.
[[nodiscard]] inline luisa::compute::Float fast_erf(
    luisa::compute::Float value) noexcept {
    using namespace luisa::compute;
    const auto magnitude = abs(value);
    const auto crushed = 1.0f - (1.0f - magnitude);
    auto polynomial = fma(0.0000430638f, crushed, 0.0002765672f);
    polynomial = fma(polynomial, crushed, 0.0001520143f);
    polynomial = fma(polynomial, crushed, 0.0092705272f);
    polynomial = fma(polynomial, crushed, 0.0422820123f);
    polynomial = fma(polynomial, crushed, 0.0705230784f);
    polynomial = fma(polynomial, crushed, 1.0f);
    const auto square = polynomial * polynomial;
    const auto fourth = square * square;
    const auto eighth = fourth * fourth;
    const auto sixteenth = eighth * eighth;
    const auto unsigned_result = 1.0f - 1.0f / sixteenth;
    const auto signed_result =
        select(-unsigned_result, unsigned_result, value >= 0.0f);
    const auto signed_limit = select(-1.0f, 1.0f, value >= 0.0f);
    return select(signed_result, signed_limit, magnitude >= 12.3f);
}

[[nodiscard]] inline luisa::compute::Float fast_inverse_erf(
    luisa::compute::Float value) noexcept {
    using namespace luisa::compute;
    const auto magnitude = min(abs(value), 0.99999994f);
    const auto base = -log((1.0f - magnitude) * (1.0f + magnitude));

    const auto central_x = base - 2.5f;
    auto central = fma(2.81022636e-08f, central_x, 3.43273939e-07f);
    central = fma(central, central_x, -3.5233877e-06f);
    central = fma(central, central_x, -4.39150654e-06f);
    central = fma(central, central_x, 0.00021858087f);
    central = fma(central, central_x, -0.00125372503f);
    central = fma(central, central_x, -0.00417768164f);
    central = fma(central, central_x, 0.246640727f);
    central = fma(central, central_x, 1.50140941f);

    const auto tail_x = sqrt(base) - 3.0f;
    auto tail = fma(-0.000200214257f, tail_x, 0.000100950558f);
    tail = fma(tail, tail_x, 0.00134934322f);
    tail = fma(tail, tail_x, -0.00367342844f);
    tail = fma(tail, tail_x, 0.00573950773f);
    tail = fma(tail, tail_x, -0.0076224613f);
    tail = fma(tail, tail_x, 0.00943887047f);
    tail = fma(tail, tail_x, 1.00167406f);
    tail = fma(tail, tail_x, 2.83297682f);
    return select(tail, central, base < 5.0f) * value;
}

[[nodiscard]] inline luisa::compute::Float3
sample_beckmann_visible_normal_local(
    luisa::compute::Float3 local_incoming,
    luisa::compute::Float alpha_x,
    luisa::compute::Float alpha_y,
    luisa::compute::Float2 random) noexcept {
    using namespace luisa::compute;

    const auto stretched_incoming =
        normalize(make_float3(alpha_x * local_incoming.x,
            alpha_y * local_incoming.y,
            local_incoming.z));

    Float2 slope;
    Float cosine_phi = 1.0f;
    Float sine_phi = 0.0f;
    $if(stretched_incoming.z >= 0.99999f) {
        const auto radius = sqrt(-log(random.x));
        const auto phi = 2.0f * pi * random.y;
        slope = radius * make_float2(cos(phi), sin(phi));
    }
    $else {
        const auto cosine = stretched_incoming.z;
        const auto sine = sqrt(max(1.0f - cosine * cosine, 0.0f));
        const auto tangent = sine / cosine;
        const auto cotangent = 1.0f / tangent;
        const auto erf_a = fast_erf(cotangent);
        const auto exponential = exp(-cotangent * cotangent);
        cosine_phi = stretched_incoming.x / sine;
        sine_phi = stretched_incoming.y / sine;

        const auto k = tangent * 0.56418958354f;
        const auto approximate_y =
            random.x * (1.0f + erf_a + k * (1.0f - erf_a * erf_a));
        const auto exact_y =
            random.x * (1.0f + erf_a + k * exponential);
        Float b;
        $if(k > 0.0f) {
            b = (0.5f -
                 sqrt(k * (k - approximate_y + 1.0f) + 0.25f)) /
                k;
        }
        $else { b = approximate_y - 1.0f; };

        Float inverse_erf = fast_inverse_erf(b);
        Float2 begin = make_float2(-1.0f, -exact_y);
        Float2 end =
            make_float2(erf_a, 1.0f + erf_a + k * exponential - exact_y);
        Float2 current = make_float2(
            b, 1.0f + b + k * exp(-inverse_erf * inverse_erf) - exact_y);
        UInt iteration = 0u;
        $while((abs(current.y) > 1.0e-6f) & (iteration < 3u)) {
            const auto same_sign =
                (begin.y < 0.0f) == (current.y < 0.0f);
            $if(same_sign) {
                begin.x = current.x;
                begin.y = current.y;
            }
            $else { end.x = current.x; };
            const auto newton =
                current.x - current.y / (1.0f - inverse_erf * tangent);
            const auto inside =
                (newton >= begin.x) & (newton <= end.x);
            current.x =
                select(0.5f * (begin.x + end.x), newton, inside);
            inverse_erf = fast_inverse_erf(current.x);
            current.y = 1.0f + current.x +
                        k * exp(-inverse_erf * inverse_erf) - exact_y;
            iteration += 1u;
        };
        slope = make_float2(
            inverse_erf, fast_inverse_erf(2.0f * random.y - 1.0f));
    };

    const auto rotated_slope =
        make_float2(cosine_phi * slope.x - sine_phi * slope.y,
                    sine_phi * slope.x + cosine_phi * slope.y) *
        make_float2(alpha_x, alpha_y);
    return normalize(
        make_float3(-rotated_slope.x, -rotated_slope.y, 1.0f));
}

[[nodiscard]] inline luisa::compute::Float3
sample_beckmann_visible_normal(luisa::compute::Float3 normal,
    const core::sampling::OrthonormalBasis &world_basis,
    luisa::compute::Float3 incoming,
    luisa::compute::Float alpha_x,
    luisa::compute::Float alpha_y,
    luisa::compute::Float2 random) noexcept {
    using namespace luisa::compute;
    const auto local_incoming =
        make_float3(dot(world_basis.tangent, incoming),
            dot(world_basis.bitangent, incoming),
            dot(normal, incoming));
    const auto local_half = sample_beckmann_visible_normal_local(
        local_incoming, alpha_x, alpha_y, random);
    return world_basis.tangent * local_half.x +
           world_basis.bitangent * local_half.y + normal * local_half.z;
}

[[nodiscard]] inline luisa::compute::Float3
sample_beckmann_visible_normal(luisa::compute::Float3 normal,
    luisa::compute::Float3 incoming,
    luisa::compute::Float alpha,
    luisa::compute::Float2 random) noexcept {
    return sample_beckmann_visible_normal(
        normal,
        core::sampling::make_orthonormals(normal),
        incoming,
        alpha,
        alpha,
        random);
}

[[nodiscard]] inline luisa::compute::Float3
sample_ggx_visible_normal_reflection(luisa::compute::Float3 normal,
    luisa::compute::Float3 incoming,
    luisa::compute::Float alpha,
    luisa::compute::Float2 random) noexcept {
    using namespace luisa::compute;
    const auto half_vector =
        sample_ggx_visible_normal(normal, incoming, alpha, random);
    return DeviceMicrofacet::reflect(incoming, half_vector, dot(incoming, half_vector));
}

} // namespace psycles::render::bsdf
