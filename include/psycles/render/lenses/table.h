#pragma once

#include <psycles/core/constants.h>
#include <psycles/scene/compound_lens.h>
#include <psycles/scene/lens.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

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

// Compute the maximal connected radial radius r_max from the optical axis where
// the rational radial distortion r * N(r^2) / D(r^2) stays positive, finite, and
// strictly increasing (D > 0, R > 0, d(r*R)/dr > 0).
[[nodiscard]] inline float pinhole_principal_radius_bound(
    const scene::OpenCvPinholeCoefficients &c) noexcept {
    constexpr double kThetaCap = 0.4995 * 3.14159265358979323846;
    const double k1 = c.distortion[0], k2 = c.distortion[1];
    const double k3 = c.distortion[4], k4 = c.distortion[5];
    const double k5 = c.distortion[6], k6 = c.distortion[7];
    if (k1 == 0.0 && k2 == 0.0 && k3 == 0.0 && k4 == 0.0 && k5 == 0.0 && k6 == 0.0) {
        return static_cast<float>(std::tan(kThetaCap));
    }
    const auto radial_ok = [&](double r) noexcept {
        const double r2 = r * r;
        const double num = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
        const double den = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6));
        if (!(den > 1.0e-4)) { return false; }
        const double rad = num / den;
        if (!(rad > 1.0e-4)) { return false; }
        const double dnum = k1 + r2 * (2.0 * k2 + 3.0 * k3 * r2);
        const double dden = k4 + r2 * (2.0 * k5 + 3.0 * k6 * r2);
        const double dr_dr2 = (dnum * den - num * dden) / (den * den);
        return (rad + 2.0 * r2 * dr_dr2) > 1.0e-4;
    };
    constexpr int kSteps = 2048;
    double prev_t = 0.0;
    for (int i = 1; i <= kSteps; ++i) {
        const double t = kThetaCap * (static_cast<double>(i) / static_cast<double>(kSteps));
        if (!radial_ok(std::tan(t))) {
            double lo = prev_t;
            double hi = t;
            for (int iter = 0; iter < 48; ++iter) {
                const double mid = 0.5 * (lo + hi);
                if (radial_ok(std::tan(mid))) { lo = mid; }
                else { hi = mid; }
            }
            return std::nextafter(static_cast<float>(std::tan(lo)), 0.0f);
        }
        prev_t = t;
    }
    return static_cast<float>(std::tan(kThetaCap));
}

// Compute the maximal strictly monotone invertible domain [0, theta_max] <= pi
// for Kannala-Brandt forward polynomial p(theta) = theta * (1 + k1*t^2 + ... + k4*t^8).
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
    const auto poly = [&](double t) noexcept {
        const double t2 = t * t;
        return t * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))));
    };
    const auto dpoly = [&](double t) noexcept {
        const double t2 = t * t;
        return 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)));
    };
    constexpr int kSteps = 2048;
    double theta_max = kPi;
    double prev_t = 0.0;
    double prev_p = 0.0;
    for (int i = 1; i <= kSteps; ++i) {
        const double t = kPi * (static_cast<double>(i) / static_cast<double>(kSteps));
        const double p = poly(t);
        const double dp = dpoly(t);
        if (dp <= 0.0 || p <= prev_p) {
            double lo = prev_t;
            double hi = t;
            for (int iter = 0; iter < 48; ++iter) {
                const double mid = 0.5 * (lo + hi);
                if (dpoly(mid) > 0.0) { lo = mid; }
                else { hi = mid; }
            }
            theta_max = lo;
            break;
        }
        prev_t = t;
        prev_p = p;
    }
    // Step down 1 float ULP so float evaluation stays strictly inside the monotone branch.
    const float tmax_f = std::nextafter(static_cast<float>(theta_max), 0.0f);
    const float tdmax_f = static_cast<float>(poly(static_cast<double>(tmax_f)));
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
