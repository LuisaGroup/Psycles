#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error                                                                         \
    "Include <psycles/render/lights/background_sampling.h> through the Psycles::luisa target."
#endif

#include <cstdint>

#include <psycles/core/constants.h>
#include <psycles/render/math/fast_math.h>
#include <psycles/render/math/directions.h>
#include <psycles/render/math/equal_area.h>
#include <psycles/render/math/spherical_geometry.h>

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::background_sampling {

inline constexpr float pi = 3.14159265358979323846f;
inline constexpr float two_pi = 6.28318530717958647692f;
inline constexpr float uniform_sphere_pdf = 1.0f / (4.0f * pi);

struct BackgroundMapSample {
    luisa::compute::Float3 direction;
    luisa::compute::Float pdf;
};

struct BackgroundSample {
    luisa::compute::Float3 direction;
    luisa::compute::Float pdf;
};

template<typename Cdf, typename Index>
[[nodiscard]] inline auto
read_cdf(const Cdf &cdf, Index index) noexcept {
    if constexpr (requires {
                      cdf.read(index);
                  }) {
        return cdf.read(index);
    } else {
        return cdf->read(index);
    }
}

[[nodiscard]] inline luisa::compute::Float3
equirectangular_to_direction(luisa::compute::Float u,
                             luisa::compute::Float v) noexcept {
    // phi = pi - 2*pi*u => cos(phi) = -cos(2*pi*u), sin(phi) = sin(2*pi*u).
    const auto azimuth = cycles_fast_math::sine_cosine_cycles(u);
    const auto theta = pi * (1.0f - v);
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
    direction = spherical_geometry::normalize_or(
        direction, luisa::compute::make_float3(0.0f, 0.0f, -1.0f));
    const auto u = fract(
        (pi - spherical_geometry::canonical_direction_azimuth(direction)) /
        two_pi);
    // Near a pole, z can round to +/-1 even with a nonzero horizontal
    // component. Keep the texture's latitude convention for CDF lookup,
    // but compute the solid-angle Jacobian directly. Re-evaluating
    // sin(pi * v) can even turn negative for v == 1.
    const auto sine = length(direction.xy());
    const auto v = 1.0f - acos(clamp(direction.z, -1.0f, 1.0f)) / pi;
    return {luisa::compute::make_float2(u, v), sine};
}

[[nodiscard]] inline luisa::compute::Float2
direction_to_equirectangular(luisa::compute::Float3 direction) noexcept {
    return map_coordinates(direction).uv;
}

template<bool Upper = false, typename Cdf>
[[nodiscard]] inline luisa::compute::UInt
lower_bound_cdf(const Cdf &cdf,
                luisa::compute::UInt offset,
                std::uint32_t count,
                luisa::compute::Float sample) noexcept {
    luisa::compute::UInt first = 0u;
    luisa::compute::UInt length = count;
    $while(length > 0u) {
        const auto step = length >> 1u;
        const auto middle = first + step;
        const auto value =
            read_cdf(cdf, offset + middle).y;
        const auto below = Upper ? value <= sample : value < sample;
        $if(below) {
            first = middle + 1u;
            length -= step + 1u;
        }
        $else { length = step; };
    };
    return luisa::compute::select(0u, first - 1u, first > 0u);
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

// Invert an exclusive CDF with upper_bound so exact hits (in particular a
// digital net's 0) skip leading and interior intervals of zero mass. Use the
// stored interval widths in both directions, not rounded source texel values.
struct EqualAreaBin {
    luisa::compute::UInt index;
    luisa::compute::Float coordinate;
    luisa::compute::Float density;
};

template<typename Cdf>
[[nodiscard]] inline EqualAreaBin
sample_equal_area_bin(const Cdf &cdf, luisa::compute::UInt offset,
                      std::uint32_t size, luisa::compute::Float sample) noexcept {
    using namespace luisa::compute;
    const auto s = clamp(sample, 0.0f, 0x1.fffffep-1f);
    const auto index = lower_bound_cdf<true>(cdf, offset, size, s);
    const auto lo = read_cdf(cdf, offset + index).y;
    const auto hi = read_cdf(cdf, offset + index + 1u).y;
    const auto mass = max(0.0f, hi - lo);
    const Float sub = (s - lo) / select(1.0f, mass, mass > 0.0f);
    return {index, (cast<float>(index) + sub) / float(size), mass * float(size)};
}

template<typename Conditional, typename Marginal>
[[nodiscard]] inline BackgroundSample
sample_equal_area(const Conditional &conditional, const Marginal &marginal,
                  std::uint32_t size, const Mat4f &frame,
                  luisa::compute::Float2 random) noexcept {
    const auto v = sample_equal_area_bin(marginal, 0u, size, random.y);
    const auto u = sample_equal_area_bin(conditional, v.index * (size + 1u), size, random.x);
    const auto uv = luisa::compute::make_float2(u.coordinate, v.coordinate);
    return {equal_area::world_direction(frame, uv),
            u.density * v.density * uniform_sphere_pdf};
}

template<typename Conditional, typename Marginal>
[[nodiscard]] inline luisa::compute::Float
equal_area_pdf(const Conditional &conditional, const Marginal &marginal,
               std::uint32_t size, const Mat4f &frame,
               luisa::compute::Float3 direction) noexcept {
    using namespace luisa::compute;
    const auto uv = equal_area::world_coordinates(frame, direction);
    const auto x = min(cast<std::uint32_t>(uv.x * float(size)), size - 1u);
    const auto y = min(cast<std::uint32_t>(uv.y * float(size)), size - 1u);
    const auto index = y * (size + 1u) + x;
    const auto u = read_cdf(conditional, index + 1u).y - read_cdf(conditional, index).y;
    const auto v = read_cdf(marginal, y + 1u).y - read_cdf(marginal, y).y;
    return max(0.0f, u) * float(size) * (max(0.0f, v) * float(size)) * uniform_sphere_pdf;
}

template<typename Conditional, typename Marginal>
[[nodiscard]] inline BackgroundMapSample
sample_map(const Conditional &conditional,
           const Marginal &marginal,
           std::uint32_t width,
           std::uint32_t height,
           luisa::compute::Float2 random) noexcept {
    const auto index_v = lower_bound_cdf(marginal, 0u, height, random.y);
    const auto cdf_v =
        read_cdf(marginal, index_v);
    const auto cdf_next_v =
        read_cdf(marginal, index_v + 1u);
    const auto cdf_last_v =
        read_cdf(marginal, height);
    const auto dv = (random.y - cdf_v.y) / (cdf_next_v.y - cdf_v.y);
    const auto v = (luisa::compute::cast<float>(index_v) + dv) /
                   static_cast<float>(height);

    const auto cdf_width = width + 1u;
    const auto row_offset = index_v * cdf_width;
    const auto index_u =
        lower_bound_cdf(conditional, row_offset, width, random.x);
    const auto cdf_u =
        read_cdf(conditional, row_offset + index_u);
    const auto cdf_next_u =
        read_cdf(
            conditional,
            row_offset + index_u + 1u);
    const auto cdf_last_u =
        read_cdf(conditional, row_offset + width);
    const auto du = (random.x - cdf_u.y) / (cdf_next_u.y - cdf_u.y);
    const auto u =
        (luisa::compute::cast<float>(index_u) + du) / static_cast<float>(width);

    // Use the same angle as equirectangular_to_direction, including the
    // rounding of 1 - v. The endpoints have singular area measure.
    const auto sine_theta = sin(pi * (1.0f - v));
    const auto denominator =
        two_pi * pi * sine_theta * cdf_last_u.x * cdf_last_v.x;
    const auto pdf =
        luisa::compute::select(0.0f,
                               cdf_u.x * cdf_v.x / denominator,
                               denominator > 0.0f);
    return {.direction = equirectangular_to_direction(u, v), .pdf = pdf};
}

template<typename Conditional, typename Marginal>
[[nodiscard]] inline luisa::compute::Float
map_pdf(const Conditional &conditional,
        const Marginal &marginal,
        std::uint32_t width,
        std::uint32_t height,
        luisa::compute::Float3 direction) noexcept {
    const auto coordinates = map_coordinates(direction);
    const auto uv = coordinates.uv;
    const auto sine_theta = coordinates.sin_theta;
    const auto index_u = min(
        luisa::compute::cast<std::uint32_t>(uv.x * static_cast<float>(width)),
        width - 1u);
    const auto index_v = min(
        luisa::compute::cast<std::uint32_t>(uv.y * static_cast<float>(height)),
        height - 1u);
    const auto cdf_width = width + 1u;
    const auto row_offset = index_v * cdf_width;
    const auto cdf_u =
        read_cdf(conditional, row_offset + index_u);
    const auto cdf_v =
        read_cdf(marginal, index_v);
    const auto cdf_last_u =
        read_cdf(conditional, row_offset + width);
    const auto cdf_last_v =
        read_cdf(marginal, height);
    const auto denominator =
        two_pi * pi * sine_theta * cdf_last_u.x * cdf_last_v.x;
    return luisa::compute::select(0.0f,
                                  cdf_u.x * cdf_v.x / denominator,
                                  denominator > 0.0f);
}

[[nodiscard]] inline luisa::compute::Float3
sample_uniform_sphere(luisa::compute::Float2 random) noexcept {
    const auto z = 1.0f - 2.0f * random.x;
    const auto radius = sqrt(max(1.0f - z * z, 0.0f));
    const auto azimuth = cycles_fast_math::sine_cosine_cycles(random.y);
    return luisa::compute::make_float3(
        radius * azimuth.cosine, radius * azimuth.sine, z);
}

[[nodiscard]] inline BackgroundSample
sample_sun(luisa::compute::Float3 axis,
           float angular_radius,
           luisa::compute::Float2 random) noexcept {
    axis = spherical_geometry::normalize_or(
        axis, luisa::compute::make_float3(0.0f, 0.0f, 1.0f));
    const auto one_minus_cosine =
        cycles_sample_mapping::one_minus_cosine_from_angle(angular_radius);
    const auto sample = cycles_sample_mapping::sample_uniform_cone(
        axis, one_minus_cosine, random);
    // Cycles keeps the selected sampler's PDF. Re-evaluating the rounded
    // direction can reject a cone-edge sample and drop its mixture density.
    return {.direction = sample.direction, .pdf = sample.pdf};
}

[[nodiscard]] inline luisa::compute::Float
sun_pdf(luisa::compute::Float3 axis,
        float angular_radius,
        luisa::compute::Float3 direction) noexcept {
    if (angular_radius <= 0.0f) {
        return luisa::compute::Float{0.0f};
    }
    axis = spherical_geometry::normalize_or(
        axis, luisa::compute::make_float3(0.0f, 0.0f, 1.0f));
    direction = spherical_geometry::normalize_or(direction, axis);
    const auto inside =
        spherical_geometry::precise_angle(axis, direction) < angular_radius;
    const auto one_minus_cosine =
        cycles_sample_mapping::one_minus_cosine_from_angle(angular_radius);
    return luisa::compute::select(
        0.0f,
        core::inverse_two_pi / one_minus_cosine,
        inside);
}

template<typename Conditional, typename Marginal>
[[nodiscard]] inline luisa::compute::Float
pdf(const Conditional &conditional,
    const Marginal &marginal,
    std::uint32_t width,
    std::uint32_t height,
    float map_weight,
    float guided_sun_weight,
    luisa::compute::Float3 guided_sun_axis,
    float guided_sun_radius,
    luisa::compute::Float3 direction) noexcept {
    const auto total_weight = map_weight + guided_sun_weight;
    if (total_weight <= 0.0f) {
        return luisa::compute::Float{uniform_sphere_pdf};
    }
    const auto map_probability = map_weight / total_weight;
    const auto sun_probability = guided_sun_weight / total_weight;
    auto result = luisa::compute::Float{0.0f};
    if (map_weight > 0.0f) {
        result += map_probability *
                  map_pdf(conditional, marginal, width, height, direction);
    }
    if (guided_sun_weight > 0.0f) {
        result += sun_probability *
                  sun_pdf(guided_sun_axis, guided_sun_radius, direction);
    }
    return result;
}

template<typename Conditional, typename Marginal>
[[nodiscard]] inline BackgroundSample
sample(const Conditional &conditional,
       const Marginal &marginal,
       std::uint32_t width,
       std::uint32_t height,
       float map_weight,
       float guided_sun_weight,
       luisa::compute::Float3 guided_sun_axis,
       float guided_sun_radius,
       luisa::compute::Float2 random) noexcept {
    const auto total_weight = map_weight + guided_sun_weight;
    if (total_weight <= 0.0f) {
        return {.direction = sample_uniform_sphere(random),
                .pdf = uniform_sphere_pdf};
    }

    const auto map_probability = map_weight / total_weight;
    const auto sun_probability = guided_sun_weight / total_weight;
    luisa::compute::Float3 direction;
    luisa::compute::Float result_pdf;
    if (guided_sun_weight <= 0.0f) {
        const auto map =
            sample_map(conditional, marginal, width, height, random);
        return {.direction = map.direction, .pdf = map.pdf};
    }
    if (map_weight <= 0.0f) {
        return sample_sun(guided_sun_axis, guided_sun_radius, random);
    }

    $if(random.x < sun_probability) {
        const auto sun_random =
            luisa::compute::make_float2(random.x / sun_probability, random.y);
        const auto sun =
            sample_sun(guided_sun_axis, guided_sun_radius, sun_random);
        direction = sun.direction;
        result_pdf =
            sun_probability * sun.pdf +
            map_probability *
                map_pdf(conditional, marginal, width, height, direction);
    }
    $else {
        const auto map_random = luisa::compute::make_float2(
            (random.x - sun_probability) / map_probability, random.y);
        const auto map =
            sample_map(conditional, marginal, width, height, map_random);
        direction = map.direction;
        result_pdf = map_probability * map.pdf +
                     sun_probability *
                         sun_pdf(guided_sun_axis, guided_sun_radius, direction);
    };
    return {.direction = direction, .pdf = result_pdf};
}

} // namespace psycles::luisa_backend::background_sampling
