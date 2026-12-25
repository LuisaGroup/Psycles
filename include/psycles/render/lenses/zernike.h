#pragma once

#include <cmath>
#include <type_traits>

namespace psycles::render::lenses::optics {

// Orthonormal for disk area normalized to one. m > 0 is cosine,
// m < 0 is sine. The host unrolls a sparse (n,m) list into the camera
// AST. No polar angle, singular division at the origin or device loops.
template <class F> struct Polynomial {
    F value, dx, dy;
};

[[nodiscard]] inline double factorial(int n) {
    double x = 1;
    for (int i = 2; i <= n; ++i) {
        x *= i;
    }
    return x;
}

template <class F> [[nodiscard]] Polynomial<F> zernike(int n, int m, F x, F y) {
    const int a = std::abs(m), k = (n - a) / 2;
    const F r2 = x * x + y * y;
    F re = 1.f, im = 0.f;
    for (int j = 1; j < a; ++j) {
        const F next = re * x - im * y;
        im = im * x + re * y;
        re = next;
    }
    F v = 1.f, gx = 0.f, gy = 0.f;
    if (m > 0) {
        v = re * x - im * y;
        gx = float(a) * re;
        gy = -float(a) * im;
    } else if (m < 0) {
        v = im * x + re * y;
        gx = float(a) * im;
        gy = float(a) * re;
    }
    const double scale = std::sqrt(double(n + 1) * (a == 0 ? 1. : 2.));
    F radial = 0.f, slope = 0.f;
    for (int i = 0; i <= k; ++i) {
        const double c = scale * (i % 2 == 0 ? 1. : -1.) * factorial(n - i) /
                         (factorial(i) * factorial(k + a - i) * factorial(k - i));
        slope = slope * r2 + radial;
        if constexpr (std::is_same_v<F, double>) {
            radial = radial * r2 + c;
        } else {
            radial = radial * r2 + float(c);
        }
    }
    const F d = 2.f * v * slope;
    return {v * radial, gx * radial + x * d, gy * radial + y * d};
}
} // namespace psycles::render::lenses::optics
