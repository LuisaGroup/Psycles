#pragma once

#include <psycles/core/math.h>

#include <cmath>

namespace psycles::render::detail {

[[nodiscard]] inline Vec3f normalized_sun_direction(
    Vec3f direction) noexcept {
    const auto length_squared =
        direction.x * direction.x +
        direction.y * direction.y +
        direction.z * direction.z;
    if (!(length_squared > 1.0e-20f) ||
        !std::isfinite(length_squared)) {
        return {0.0f, 0.0f, 1.0f};
    }
    const auto inverse_length =
        1.0f / std::sqrt(length_squared);
    return {
        direction.x * inverse_length,
        direction.y * inverse_length,
        direction.z * inverse_length};
}

} // namespace psycles::render::detail
