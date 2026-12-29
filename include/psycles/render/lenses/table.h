#pragma once

#include <psycles/core/constants.h>
#include <psycles/scene/compound_lens.h>
#include <psycles/scene/lens.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

// Relative to the start of a lens calibration block. The caller owns
// the buffer layout, including any preceding sensor data.
namespace psycles::render::lenses {
inline constexpr unsigned lens_header=0u;
inline constexpr unsigned pupil_base=lens_header+4u;
inline constexpr unsigned surface_base=pupil_base+4u*scene::CompoundLens::ring_count;

// Calibrated OpenCV / equidistant table layout:
//   opencv_pinhole (15): [0]=width, [1]=height, [2]=fx, [3]=fy, [4]=cx, [5]=cy, [6..13]=k1,k2,p1,p2,k3,k4,k5,k6, [14]=r_max
//   equidistant    (12): [0]=width, [1]=height, [2]=fx, [3]=fy, [4]=cx, [5]=cy, [6..9]=k1..k4, [10]=theta_max, [11]=theta_d_max
inline constexpr unsigned opencv_pinhole_words = 15u;
inline constexpr unsigned equidistant_words = 12u;

namespace detail {

[[nodiscard]] inline double poly_eval(const std::vector<double> &c, double x) noexcept {
    double acc = 0.0;
    for (std::size_t i = c.size(); i > 0u; --i) {
        acc = acc * x + c[i - 1u];
    }
    return acc;
}

[[nodiscard]] inline std::vector<double> poly_deriv(const std::vector<double> &c) {
    if (c.size() <= 1u) { return {}; }
    std::vector<double> d(c.size() - 1u);
    for (std::size_t i = 1u; i < c.size(); ++i) {
        d[i - 1u] = c[i] * static_cast<double>(i);
    }
    return d;
}

[[nodiscard]] inline std::vector<double> poly_mul(
    const std::vector<double> &a, const std::vector<double> &b) {
    if (a.empty() || b.empty()) { return {}; }
    std::vector<double> out(a.size() + b.size() - 1u, 0.0);
    for (std::size_t i = 0u; i < a.size(); ++i) {
        for (std::size_t j = 0u; j < b.size(); ++j) {
            out[i + j] += a[i] * b[j];
        }
    }
    return out;
}

// Isolate all real roots of a low-degree polynomial on (lo, hi) by recursive
// critical-point bracketing (exact monotonicity on every sub-interval, immune
// to narrow folds between fixed grid points).
[[nodiscard]] inline std::vector<double> poly_roots_in_interval(
    std::vector<double> c, double lo, double hi) {
    while (c.size() > 1u && c.back() == 0.0) { c.pop_back(); }
    if (c.size() <= 1u) { return {}; }
    if (c.size() == 2u) {
        const double r = -c[0] / c[1];
        if (std::isfinite(r) && r > lo && r < hi) { return {r}; }
        return {};
    }
    const auto crit = poly_roots_in_interval(poly_deriv(c), lo, hi);
    std::vector<double> pts;
    pts.reserve(crit.size() + 2u);
    pts.push_back(lo);
    pts.insert(pts.end(), crit.begin(), crit.end());
    pts.push_back(hi);

    std::vector<double> roots;
    for (std::size_t i = 0u; i + 1u < pts.size(); ++i) {
        const double a = pts[i];
        const double b = pts[i + 1u];
        const double fa = poly_eval(c, a);
        const double fb = poly_eval(c, b);
        if (a > lo && std::abs(fa) <= 1.0e-14) {
            if (roots.empty() || std::abs(a - roots.back()) > 1.0e-12) {
                roots.push_back(a);
            }
        }
        if ((fa < 0.0 && fb > 0.0) || (fa > 0.0 && fb < 0.0)) {
            double xl = a, xr = b, fl = fa;
            for (int iter = 0; iter < 60; ++iter) {
                const double xm = 0.5 * (xl + xr);
                const double fm = poly_eval(c, xm);
                if ((fl < 0.0 && fm < 0.0) || (fl > 0.0 && fm > 0.0)) {
                    xl = xm;
                    fl = fm;
                } else {
                    xr = xm;
                }
            }
            roots.push_back(0.5 * (xl + xr));
        }
    }
    std::sort(roots.begin(), roots.end());
    return roots;
}

// Smallest u in (0, u_cap] where p(u) <= 0 (including tangent double roots
// where p touches zero at a critical point without changing sign), or u_cap.
[[nodiscard]] inline double first_nonpositive_u(
    const std::vector<double> &p, double u_cap) {
    double best = u_cap;
    for (const double r : poly_roots_in_interval(p, 0.0, u_cap)) {
        best = std::min(best, r);
    }
    for (const double u : poly_roots_in_interval(poly_deriv(p), 0.0, best)) {
        if (poly_eval(p, u) <= 0.0) {
            best = std::min(best, u);
        }
    }
    if (poly_eval(p, best) <= 0.0) { return best; }
    return best;
}

} // namespace detail

// Compute the exact principal-branch radius upper bound r_max from the optical
// axis:
// - Always excludes rational denominator poles (D(r^2) <= 1e-4).
// - When tangential distortion is zero (p1 == p2 == 0), also enforces the exact
//   radial monotonicity & positivity bound (N(r^2) > 0 and d(r*R)/dr > 0).
// - When tangential distortion is present, the full-warp Jacobian may stay
//   positive past the radial-only fold, so only the denominator bound is capped
//   here and full-warp connectedness is enforced during Newton stepping.
[[nodiscard]] inline float pinhole_principal_radius_bound(
    const scene::OpenCvPinholeCoefficients &c) noexcept {
    constexpr double kRCap = 1.0e4;
    constexpr double kUCap = kRCap * kRCap;
    const double k1 = c.distortion[0], k2 = c.distortion[1];
    const double p1 = c.distortion[2], p2 = c.distortion[3];
    const double k3 = c.distortion[4], k4 = c.distortion[5];
    const double k5 = c.distortion[6], k6 = c.distortion[7];

    const std::vector<double> D_shift{1.0 - 1.0e-4, k4, k5, k6};
    const double u_den = detail::first_nonpositive_u(D_shift, kUCap);
    double u_bound = u_den;
    if (p1 == 0.0 && p2 == 0.0 &&
        (k1 != 0.0 || k2 != 0.0 || k3 != 0.0 || k4 != 0.0 || k5 != 0.0 || k6 != 0.0)) {
        const std::vector<double> N{1.0, k1, k2, k3};
        const std::vector<double> D{1.0, k4, k5, k6};
        const auto ND = detail::poly_mul(N, D);
        const auto NpD = detail::poly_mul(detail::poly_deriv(N), D);
        const auto NDp = detail::poly_mul(N, detail::poly_deriv(D));
        const std::size_t m_sz = std::max(ND.size(), std::max(NpD.size(), NDp.size()) + 1u);
        std::vector<double> M(m_sz, 0.0);
        for (std::size_t i = 0u; i < ND.size(); ++i) { M[i] += ND[i]; }
        for (std::size_t i = 0u; i < NpD.size(); ++i) { M[i + 1u] += 2.0 * NpD[i]; }
        for (std::size_t i = 0u; i < NDp.size(); ++i) { M[i + 1u] -= 2.0 * NDp[i]; }
        u_bound = std::min(u_bound, detail::first_nonpositive_u(M, u_bound));
        u_bound = std::min(u_bound, detail::first_nonpositive_u(N, u_bound));
    }
    const float r_f = static_cast<float>(std::sqrt(std::max(u_bound, 0.0)));
    return (u_bound < kUCap) ? std::nextafter(r_f, 0.0f) : r_f;
}

// Compute the exact maximal strictly monotone invertible domain [0, theta_max] <= pi
// for Kannala-Brandt forward polynomial p(theta) = theta * (1 + k1*t^2 + ... + k4*t^8)
// by isolating all real roots and critical points of p'(theta) in u = theta^2.
[[nodiscard]] inline std::pair<float, float> equidistant_invertible_domain(
    const scene::EquidistantCoefficients &c) noexcept {
    constexpr double kPi = 3.14159265358979323846;
    const double k1 = c.distortion[0];
    const double k2 = c.distortion[1];
    const double k3 = c.distortion[2];
    const double k4 = c.distortion[3];
    if (k1 == 0.0 && k2 == 0.0 && k3 == 0.0 && k4 == 0.0) {
        return {static_cast<float>(kPi), static_cast<float>(kPi)};
    }
    constexpr double kUCap = kPi * kPi;
    const std::vector<double> dp{1.0, 3.0 * k1, 5.0 * k2, 7.0 * k3, 9.0 * k4};
    const double u_max = detail::first_nonpositive_u(dp, kUCap);
    const double theta_max = std::sqrt(std::max(u_max, 0.0));
    const float tmax_f = std::nextafter(static_cast<float>(theta_max), 0.0f);
    const double t = static_cast<double>(tmax_f);
    const double t2 = t * t;
    const float tdmax_f = static_cast<float>(
        t * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))));
    return {tmax_f, tdmax_f};
}

[[nodiscard]] inline std::size_t calibration_words(const scene::CompoundLens &lens) noexcept {
    if (lens.program) { return lens.program->words.size(); }
    return surface_base + 4u * lens.surfaces.size() + 2u * lens.dispersion.size();
}

[[nodiscard]] inline std::size_t calibration_words(const scene::CameraModelDesc &model) noexcept {
    switch (model.effective_kind()) {
        case scene::CameraModelKind::compound_lens:
            return model.compound_lens ? calibration_words(*model.compound_lens) : 0u;
        case scene::CameraModelKind::opencv_pinhole:
            return model.opencv_pinhole.valid() ? opencv_pinhole_words : 0u;
        case scene::CameraModelKind::equidistant:
            return model.equidistant.valid() ? equidistant_words : 0u;
        case scene::CameraModelKind::standard:
        case scene::CameraModelKind::classic_3de:
            return 0u;
    }
    return 0u;
}

[[nodiscard]] inline std::uint64_t calibration_bytes(const scene::CameraModelDesc &model) noexcept {
    return sizeof(float) * calibration_words(model);
}

template<class Container>
void append_calibration(const scene::CompoundLens &lens,Container &table) {
    if (lens.program) {
        table.insert(table.end(), lens.program->words.begin(), lens.program->words.end());
        return;
    }
    table.emplace_back(static_cast<float>(lens.surfaces.size()));
    table.emplace_back(lens.film_diagonal);
    table.emplace_back(lens.pupil_scale);
    table.emplace_back(0.f);
    for (const auto &box:lens.pupil) {
        for (const float x:box) { table.emplace_back(x); }
    }
    for (const auto &s:lens.surfaces) {
        table.emplace_back(s.vertex_z);
        table.emplace_back(s.radius);
        table.emplace_back(s.opening);
        table.emplace_back(s.incident_over_exit);
    }
    for (const auto &pair:lens.dispersion) {
        table.emplace_back(pair[0]);
        table.emplace_back(pair[1]);
    }
}

template<class Container>
void append_calibration(const scene::OpenCvPinholeCoefficients &c, Container &table) {
    table.emplace_back(static_cast<float>(c.width));
    table.emplace_back(static_cast<float>(c.height));
    table.emplace_back(c.fx);
    table.emplace_back(c.fy);
    table.emplace_back(c.cx);
    table.emplace_back(c.cy);
    for (const float d : c.distortion) { table.emplace_back(d); }
    table.emplace_back(pinhole_principal_radius_bound(c));
}

template<class Container>
void append_calibration(const scene::EquidistantCoefficients &c, Container &table) {
    table.emplace_back(static_cast<float>(c.width));
    table.emplace_back(static_cast<float>(c.height));
    table.emplace_back(c.fx);
    table.emplace_back(c.fy);
    table.emplace_back(c.cx);
    table.emplace_back(c.cy);
    for (const float d : c.distortion) { table.emplace_back(d); }
    const auto [theta_max, theta_d_max] = equidistant_invertible_domain(c);
    table.emplace_back(theta_max);
    table.emplace_back(theta_d_max);
}

template<class Container>
void append_calibration(const scene::CameraModelDesc &model, Container &table) {
    switch (model.effective_kind()) {
        case scene::CameraModelKind::compound_lens:
            if (model.compound_lens) { append_calibration(*model.compound_lens, table); }
            break;
        case scene::CameraModelKind::opencv_pinhole:
            if (model.opencv_pinhole.valid()) { append_calibration(model.opencv_pinhole, table); }
            break;
        case scene::CameraModelKind::equidistant:
            if (model.equidistant.valid()) { append_calibration(model.equidistant, table); }
            break;
        case scene::CameraModelKind::standard:
        case scene::CameraModelKind::classic_3de:
            break;
    }
}
} // namespace psycles::render::lenses
