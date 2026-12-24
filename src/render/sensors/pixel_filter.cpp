#include <psycles/render/sensors/pixel_filter.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace psycles::sensors {
namespace {

using FilterFunction = float (*)(float, float);

// Invert the probabilities integrated over each bin, with uniform jitter
// inside a bin. The existing Cycles filters have a distinct CDF convention.
[[nodiscard]] PixelFilterTable truncated_gaussian(float radius) {
    constexpr int bins = 16;
    const double scale = 3.0 / (std::sqrt(2.0) * radius);
    const auto total = std::erf(scale);
    std::array<double, bins + 1> cdf{};
    for (int i = 0; i <= bins; ++i) {
        const double edge = 2.0 * i / bins - 1.0;
        cdf[i] = 0.5 * (1.0 + std::erf(edge * scale) / total);
    }
    PixelFilterTable inverse{};
    for (std::size_t i = 0; i < inverse.size() / 2; ++i) {
        const double p = static_cast<double>(i) / (inverse.size() - 1u);
        auto upper = std::upper_bound(cdf.begin(), cdf.end(), p);
        const auto j = static_cast<std::size_t>(upper - cdf.begin() - 1);
        const double t = (p - cdf[j]) / (cdf[j + 1] - cdf[j]);
        inverse[i] = static_cast<float>((j + t) * (2.0 / bins) - 0.5);
        inverse[inverse.size() - 1u - i] = 1.f - inverse[i];
    }
    return inverse;
}

// Midpoint masses with a constant subtracted so the kernel vanishes at
// both support edges. The joint distribution is separable and positive.
// Sampling it cancels the tabulated importance weights up to a constant.
// Raster locations in the shared camera are relative to the pixel corner.
[[nodiscard]] PixelFilterTable edge_subtracted_gaussian(float radius,
                                                       float sigma) {
    if (!std::isfinite(radius) || radius < 1.f / 32.f ||
        radius * 32.f >= filter_max_segments + 1u || !std::isfinite(sigma) || sigma <= 0.f) {
        throw std::invalid_argument{"invalid zero-edge Gaussian radius or sigma"};
    }
    const auto bins = static_cast<std::size_t>(32.f * radius);
    const double inv = .5 / (static_cast<double>(sigma) * sigma);
    const double edge_squared = static_cast<double>(radius) * radius;
    const double dx = 2. * radius / bins;
    std::vector<double> cdf(bins + 1u);
    for (std::size_t i = 0; i < bins; ++i) {
        const double x = (static_cast<double>(i) + .5) * dx - radius;
        const double weight = std::exp(-x * x * inv) *
                              -std::expm1((x * x - edge_squared) * inv);
        cdf[i + 1u] = cdf[i] + weight;
    }
    if (!(cdf.back() > 0.)) {
        throw std::invalid_argument{"Gaussian too narrow for the requested filter bins"};
    }
    PixelFilterTable table{};
    table[0] = static_cast<float>(bins);
    table[1] = radius;
    auto *knots = table.data() + filter_cdf_begin;
    for (std::size_t i = 0; i <= bins; ++i) {
        knots[i] = static_cast<float>(cdf[i] / cdf.back());
    }
    // Each bucket stores only a conservative starting interval. Follow
    // real probability knots within the bucket instead of interpolating
    // across a change of slope in the inverse CDF.
    for (std::size_t i = 0; i < filter_coarse_count; ++i) {
        const float u = static_cast<float>(i) / filter_coarse_count;
        const auto it = std::upper_bound(knots, knots + bins, u);
        table[filter_coarse_begin + i] = static_cast<float>(it - knots - 1);
    }
    return table;
}

[[nodiscard]] float box_filter(float, float) noexcept { return 1.0f; }

[[nodiscard]] float gaussian_filter(float value, float width) noexcept {
    value *= 6.0f / width;
    return std::exp(-2.0f * value * value);
}

[[nodiscard]] float blackman_harris_filter(float value, float width) noexcept {
    constexpr auto two_pi = 6.28318530717958647692f;
    value = two_pi * (value / width + 0.5f);
    return 0.35875f - 0.48829f * std::cos(value) +
           0.14128f * std::cos(2.0f * value) -
           0.01168f * std::cos(3.0f * value);
}

} // namespace

PixelFilterTable make_pixel_filter_table(contract::PixelFilter filter,
                                         float width) {
    return make_pixel_filter_table(filter, width, 0.5f);
}

PixelFilterTable make_pixel_filter_table(contract::PixelFilter filter,
                                         float width, float sigma) {
    width = std::max(width, 1.0e-5f);
    FilterFunction function = box_filter;
    switch (filter) {
    case contract::PixelFilter::edge_subtracted_gaussian:
        return edge_subtracted_gaussian(width, sigma);
    case contract::PixelFilter::truncated_gaussian:
        return truncated_gaussian(std::isfinite(width) ? width : 1.0f);
    case contract::PixelFilter::box:
        break;
    case contract::PixelFilter::gaussian:
        function = gaussian_filter;
        width *= 3.0f;
        break;
    case contract::PixelFilter::blackman_harris:
        function = blackman_harris_filter;
        width *= 2.0f;
        break;
    }

    // This follows Cycles' util_cdf_evaluate(resolution - 1, ...) and
    // util_cdf_invert(..., make_symmetric=true) construction. In particular,
    // the even-sized table leaves its final element at zero. Although unusual,
    // interpolating against that endpoint is observable and must not be
    // "cleaned up" independently.
    constexpr auto cdf_resolution = pixel_filter_table_size - 1u;
    std::array<float, pixel_filter_table_size> cdf{};
    const auto range = width * 0.5f;
    for (std::size_t i = 0u; i < cdf_resolution; ++i) {
        const auto value = range * static_cast<float>(i) /
                           static_cast<float>(cdf_resolution - 1u);
        cdf[i + 1u] = cdf[i] + std::abs(function(value, width));
    }
    const auto normalization =
        cdf[cdf_resolution] == 0.0f ? 0.0f : 1.0f / cdf[cdf_resolution];
    for (auto &value : cdf) {
        value *= normalization;
    }
    cdf[cdf_resolution] = 1.0f;

    PixelFilterTable inverse{};
    constexpr auto half_size = (pixel_filter_table_size - 1u) / 2u;
    for (std::size_t i = 0u; i <= half_size; ++i) {
        const auto x = static_cast<float>(i) / static_cast<float>(half_size);
        auto iterator = std::upper_bound(cdf.begin(), cdf.end(), x);
        auto index = static_cast<std::size_t>(iterator - cdf.begin());
        float interpolation = 0.0f;
        if (index < cdf_resolution) {
            interpolation = (x - cdf[index]) / (cdf[index + 1u] - cdf[index]);
        } else {
            index = cdf_resolution;
        }
        const auto y = (static_cast<float>(index) + interpolation) /
                       static_cast<float>(pixel_filter_table_size - 1u) *
                       (2.0f * range);
        inverse[half_size + i] = 0.5f * (1.0f + y);
        inverse[half_size - i] = 0.5f * (1.0f - y);
    }
    return inverse;
}

float sample_piecewise_filter(const PixelFilterTable &table, float u) {
    if (!(table[0] >= 1.f && table[0] <= filter_max_segments && std::isfinite(u))) {
        throw std::invalid_argument{"invalid piecewise filter input"};
    }
    u = std::clamp(u, 0.f, 1.f);
    const auto count = static_cast<std::size_t>(table[0]);
    const auto coarse = std::min(static_cast<std::size_t>(u * filter_coarse_count),
                                 filter_coarse_count - 1u);
    const auto start = table[filter_coarse_begin + coarse];
    if (!(start >= 0.f && start < table[0])) {
        throw std::invalid_argument{"invalid piecewise filter index"};
    }
    auto i = static_cast<std::size_t>(start);
    const auto *cdf = table.data() + filter_cdf_begin;
    while (i + 1 < count && u >= cdf[i + 1]) { ++i; }
    float offset = u - cdf[i];
    if (cdf[i + 1] > cdf[i]) { offset /= cdf[i + 1] - cdf[i]; }
    const float t = (static_cast<float>(i) + offset) / table[0];
    return .5f + std::lerp(-table[1], table[1], t);
}

} // namespace psycles::sensors
