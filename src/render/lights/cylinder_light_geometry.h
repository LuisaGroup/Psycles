#pragma once

#include "../../luisa/path_tracer_types.h"

#include <algorithm>
#include <cmath>

namespace psycles::luisa_backend::detail::cylinder_light {

// The existing finite light record stores the lengths of the three columns
// of the cylinder frame in size_u, size_v and radius. Keep the directions
// independent: the original transform can contain shear or a reflection.
[[nodiscard]] inline float side_area(const LightGpu &light) noexcept {
    const auto x = light_gpu_axis_x(light);
    const auto y = light_gpu_axis_y(light);
    const auto z = light_gpu_axis_z(light);
    const auto dot3 = [](luisa::float3 a, luisa::float3 b) noexcept {
        return double(a.x) * b.x + double(a.y) * b.y + double(a.z) * b.z;
    };
    const double det = x.x * (double(y.y) * z.z - double(y.z) * z.y)
                     + x.y * (double(y.z) * z.x - double(y.x) * z.z)
                     + x.z * (double(y.x) * z.y - double(y.y) * z.x);
    const auto size_u = light_gpu_size_u(light);
    const auto size_v = light_gpu_size_v(light);
    const auto radius = light_gpu_radius(light);
    if (!(size_u > 0.0f && size_v > 0.0f && radius > 0.0f &&
          std::abs(det) > 1.0e-12)) return 0.0f;
    // World side area = axis length times the perimeter of the ellipse
    // projected onto the plane perpendicular to that axis.
    const double u = size_v, v = radius;
    const double xy = dot3(x, y), xz = dot3(x, z), xx = dot3(x, x);
    const double a = u * u * (xx * dot3(y, y) - xy * xy);
    const double b = v * v * (xx * dot3(z, z) - xz * xz);
    const double c = u * v * (xx * dot3(y, z) - xy * xz);
    const double delta = std::hypot(a - b, 2.0 * c);
    const double major2 = 0.5 * (a + b + delta);
    if (!(major2 > 0.0)) return 0.0f;
    const double m = std::clamp(delta / major2, 0.0, 1.0);
    double e = 1.57079632679489661923;
    if (m >= 1.0) {
        e = 1.0;
    } else if (m > 0.0) {
        // Complete elliptic integral E via the arithmetic-geometric mean.
        double p = 1.0, q = std::sqrt(1.0 - m), s = 0.5 * m, weight = 1.0;
        for (int i = 0; i < 32 && p - q > 1.0e-15 * p; ++i) {
            const double half_diff = 0.5 * (p - q);
            s += weight * half_diff * half_diff;
            const double next_q = std::sqrt(p * q);
            p = 0.5 * (p + q);
            q = next_q;
            weight *= 2.0;
        }
        e *= (1.0 - s) / p;
    }
    return static_cast<float>(4.0 * size_u * std::sqrt(major2) * e);
}

[[nodiscard]] inline float bound_radius(const LightGpu &light) noexcept {
    return 0.5f * light_gpu_size_u(light) +
           std::hypot(light_gpu_size_v(light), light_gpu_radius(light));
}

}// namespace psycles::luisa_backend::detail::cylinder_light
