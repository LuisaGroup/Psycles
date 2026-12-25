#pragma once
#include <psycles/render/lenses/prescription.h>

namespace psycles::render::lenses::optics {

struct IrisCoordinates {
    double start{}, radius{}, front{};
};
[[nodiscard]] IrisCoordinates iris_coordinates(const Prescription &);

namespace fitted {
inline constexpr unsigned fields = abi::fit_fields, waves = abi::fit_waves,
                          spokes = abi::fit_spokes, focuses = 4;
inline constexpr unsigned map_degree = 8, trans_degree = 6, phase_degree = 10;
constexpr unsigned even_terms(unsigned n) {
    return (1 + n / 2) * (1 + (n + 1) / 2);
}
constexpr unsigned odd_terms(unsigned n) {
    return (n + 1) * (n + 2) / 2 - even_terms(n);
}
inline constexpr unsigned x_base = 3 + spokes, y_base = x_base + even_terms(map_degree);
inline constexpr unsigned power = y_base + odd_terms(map_degree), opd = power + even_terms(trans_degree);
inline constexpr unsigned stride = opd + even_terms(phase_degree);
inline constexpr unsigned plane = fields * waves * stride;
static_assert(x_base == 52 && y_base == 77 && power == 97 && opd == 113 && stride == abi::fit_stride);
// The footprints are evaluated at the same physical pupil position. The
// largest field-distance change is bounded by sqrt(2) pixel pitches.
// Below this pitch the three field cells occupy at most two adjacent
// intervals. A small margin covers round-off in the normalized radius.
[[nodiscard]] inline constexpr bool share_fit_fields(double diagonal_pixels) noexcept {
    return diagonal_pixels >= 3. * (fields - 1u);
}

void pack(const Prescription &, Program &);
} // namespace fitted
} // namespace psycles::render::lenses::optics
