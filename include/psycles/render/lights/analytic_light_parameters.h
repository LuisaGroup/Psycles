#pragma once

#include <psycles/core/math.h>
#include <luisa/dsl/sugar.h>

#include <cmath>
#include <limits>

namespace psycles::luisa_backend {

// Cycles scene/light.cpp::copy_to_kernel owns these values. They are rebuilt
// with immutable light/transform scene data, never derived per shading point.
struct AreaLightParameters {
    float tan_half_spread{};
    float normalize_spread{};
    float cone_half_angle{-1.f}; // Radians. Negative disables the cone.
    float cone_inv_width{};     // Zero selects a hard edge.
};

struct SpotLightParameters {
    float cos_half_spot_angle{};
    float half_cot_half_spot_angle{};
    float spot_smooth{}; // Reciprocal blend width, not the authored smooth.
    float cos_half_larger_spread{};
    float ray_segment_dp{};
    float cone_half_angle{-1.f}; // Negative selects the Cycles cosine blend.
};

[[nodiscard]] inline float inverse_cone_width(float half_angle, float softness) noexcept {
    const auto width = half_angle * softness;
    return width > 0.f ? 1.f / width : 0.f;
}

[[nodiscard]] inline AreaLightParameters make_area_light_parameters(
    float spread, float cone_half_angle = -1.f, float softness = 0.f) noexcept {
    constexpr float pi = 3.1415926535897932f;
    constexpr float maximum = std::numeric_limits<float>::max();
    const auto half = 0.5f * std::fmax(spread, 0.0f);
    const auto tangent = spread == pi ? maximum : std::tan(half);
    const auto normalization = half > 0.0f ?
        (half > 0.05f ? 1.0f / (tangent - half) : 3.0f / std::pow(half, 3.0f)) : maximum;
    return {tangent, normalization, cone_half_angle,
            inverse_cone_width(cone_half_angle, softness)};
}

[[nodiscard]] inline SpotLightParameters make_spot_light_parameters(
    float angle, float smooth, float radius, Vec3f axis_x, Vec3f axis_y, Vec3f axis_z,
    bool angular_cone = false) noexcept {
    const auto cosine = std::cos(0.5f * angle);
    const auto tangent = std::tan(0.5f * angle);
    const auto squared_length = [](Vec3f v) { return v.x*v.x + v.y*v.y + v.z*v.z; };
    const auto x = squared_length(axis_x), y = squared_length(axis_y), z = squared_length(axis_z);
    const auto t2 = tangent * tangent;
    const auto blend = angular_cone ? inverse_cone_width(0.5f * angle, smooth)
                                    : 1.0f / ((1.0f - cosine) * smooth);
    return {cosine, 0.5f / tangent, blend,
            1.0f / std::sqrt(1.0f + t2 * std::fmax(x, y) / z),
            radius * std::sqrt(1.0f + z / (t2 * std::fmin(x, y))),
            angular_cone ? 0.5f * angle : -1.f};
}
} // namespace psycles::luisa_backend

LUISA_STRUCT(psycles::luisa_backend::AreaLightParameters, tan_half_spread, normalize_spread,
             cone_half_angle, cone_inv_width) {};
LUISA_STRUCT(psycles::luisa_backend::SpotLightParameters, cos_half_spot_angle,
             half_cot_half_spot_angle, spot_smooth, cos_half_larger_spread, ray_segment_dp,
             cone_half_angle) {};
