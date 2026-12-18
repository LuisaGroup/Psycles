#pragma once

#include "path_tracer_types.h"
#include <psycles/contract/scene.h>
#include <psycles/luisa/analytic_light_sampling.h>

namespace psycles::luisa_backend::detail::cylinder_light {
using namespace luisa::compute;
using analytic_light_sampling::FiniteLightSample;

inline constexpr auto type =
    static_cast<std::uint32_t>(contract::LightType::cylinder);
inline constexpr auto bit = 1u << type;
inline constexpr auto tau = 2.0f * analytic_light_sampling::pi;

// Local coordinates are length fraction [-.5,.5] and unit circle (cos,sin).
// The dual basis also handles nonuniform scale, reflection and shear.
struct Frame {
    Float3 x, y, z;
    [[nodiscard]] Float3 map(Float3 p) const noexcept {
        return make_float3(dot(p, x), dot(p, y), dot(p, z));
    }
    [[nodiscard]] Float3 normal(Float2 circle) const noexcept {
        return normalize(y * circle.x + z * circle.y);
    }
};

[[nodiscard]] inline Frame frame(const Var<LightGpu> &light) noexcept {
    const auto yz = cross(light.axis_y, light.axis_z);
    const auto inv = 1.0f / dot(light.axis_x, yz);
    return {yz * (inv / light.size_u),
            cross(light.axis_z, light.axis_x) * (inv / light.size_v),
            cross(light.axis_x, light.axis_y) * (inv / light.radius)};
}

[[nodiscard]] inline Float2 uv(Float3 local) noexcept {
    const auto turns = atan2(local.z, local.y) / tau;
    return make_float2(local.x + 0.5f, turns - floor(turns));
}

[[nodiscard]] inline Float3 position(const Var<LightGpu> &light, Float2 rnd) noexcept {
    const auto angle = tau * rnd.y;
    return light.position +
           light.axis_x * (light.size_u * (rnd.x - 0.5f)) +
           light.axis_y * (light.size_v * cos(angle)) +
           light.axis_z * (light.radius * sin(angle));
}

// A uniform angle is not uniform area on an elliptical cylinder. Convert
// the same parameter-space density to solid angle at both MIS endpoints.
[[nodiscard]] inline FiniteLightSample evaluate(
    const Var<LightGpu> &light, Float3 point, Float3 direction, Float distance,
    Float3 normal, Float2 texcoord, Float2 circle, Bool valid) noexcept {
    const auto tangent = light.axis_z * (light.radius * circle.x) -
                         light.axis_y * (light.size_v * circle.y);
    const auto jac = tau * light.size_u * length(cross(light.axis_x, tangent));
    const auto cosine = dot(-direction, normal);
    const auto projected = jac * cosine;
    valid &= (distance > 0.0f) & (projected > 0.0f);
    const auto pdf = distance * distance / select(1.0f, projected, valid);
    return {.valid = valid,
            .direction = direction, .position = point, .normal = normal,
            .uv = texcoord, .distance = distance,
            .conditional_pdf = select(0.0f, pdf, valid),
            .evaluation_factor = analytic_light_sampling::inverse_pi};
}

[[nodiscard]] inline FiniteLightSample sample(
    const Var<LightGpu> &light, Float3 reference, Float2 rnd) noexcept {
    const auto point = position(light, rnd);
    const auto offset = point - reference;
    const auto distance = length(offset);
    const auto circle = make_float2(cos(tau * rnd.y), sin(tau * rnd.y));
    return evaluate(light, point, offset / max(distance, 1.0e-30f), distance,
                    frame(light).normal(circle), rnd, circle, true);
}

[[nodiscard]] inline FiniteLightSample intersect(
    const Var<LightGpu> &light, Float3 origin, Float3 direction,
    Float t_min, Float t_max) noexcept {
    const auto f = frame(light);
    const auto o = f.map(origin - light.position);
    const auto d = f.map(direction);
    // Compute the discriminant via the line-to-axis distance. Subtracting
    // b*b and a*c loses the entire radius of distant narrow emitters.
    const auto a = dot(d.yz(), d.yz());
    const auto b = dot(o.yz(), d.yz());
    const auto wedge = o.y * d.z - o.z * d.y;
    const auto disc = a - wedge * wedge;
    const auto root = sqrt(max(0.0f, disc));
    const auto den = select(1.0f, a, a > 0.0f);
    // Only the entering root emits. There are no caps or inward emission.
    const auto t = (-b - root) / den;
    const auto axial = o.x + t * d.x;
    const auto ok = (disc > 0.0f) & (t > t_min) & (t < t_max) & (abs(axial) <= 0.5f);
    const auto radial = (make_float2(d.z, -d.y) * wedge - d.yz() * root) / den;
    const auto circle = select(make_float2(1.0f, 0.0f), radial, ok);
    return evaluate(light, origin + t * direction, direction, t,
                    f.normal(circle), uv(make_float3(axial, circle)), circle, ok);
}

}// namespace psycles::luisa_backend::detail::cylinder_light
