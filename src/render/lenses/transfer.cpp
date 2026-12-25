#include <psycles/render/lenses/transfer.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace psycles::render::lenses::optics {
namespace {
double lookup(const Samples &samples, double nm) {
    if (samples.empty() || nm < samples.front().first || nm > samples.back().first) {
        throw std::invalid_argument("optical table does not cover the requested wavelength");
    }
    const auto it = std::lower_bound(samples.begin(), samples.end(), nm,
                                     [](const auto &a, double v) { return a.first < v; });
    if (it == samples.begin() || it->first == nm) {
        return it->second;
    }
    const auto &lo = *(it - 1);
    return std::lerp(lo.second, it->second, (nm - lo.first) / (it->first - lo.first));
}
} // namespace

double Glass::index(double nm) const {
    switch (law) {
    case Law::fixed:
        return nd;
    case Law::abbe: {
        const auto inv2 = [](double x) { return 1. / (x * x); };
        const auto q = (inv2(nm) - inv2(line_d)) / (inv2(line_F) - inv2(line_C));
        return nd + (nd - 1.) * q / vd;
    }
    case Law::tabulated:
        return lookup(spectrum, nm);
    case Law::sellmeier: {
        const double l2 = nm * nm * 1.e-6;
        double y = 1;
        for (unsigned j = 0; j < 6; j += 2) {
            y += coefficients[j] * l2 / (l2 - coefficients[j + 1]);
        }
        return std::sqrt(y);
    }
    }
    throw std::invalid_argument("invalid optical law");
}

double Glass::extinction(double nm) const {
    return attenuation.empty() ? 0. : lookup(attenuation, nm);
}
double Interface::R() const {
    return .5 * (std::norm(s.reflected) + std::norm(p.reflected));
}
double Interface::T() const {
    return .5 * (std::norm(s.transmitted) + std::norm(p.transmitted));
}

Interface transfer(double n0, double ns, double cosine, double nm, const Layers &films, bool reverse) {
    if (!(n0 > 0 && ns > 0 && nm > 0 && cosine >= 0 && cosine <= 1.0000001)) {
        throw std::invalid_argument("invalid optical interface");
    }
    using C = std::complex<double>;
    if (films.empty() && n0 == ns) {
        return {{0, 1}, {0, 1}};
    }
    if (cosine <= 1.e-12) {
        return {{-1, 0}, {1, 0}};
    }

    // Tangential fields with exp(-i omega t). Evaluate the coherent
    // transfer matrix as a ratio recurrence from the substrate. The forward
    // phase never grows, including for evanescent and absorbing layers.
    const double u2 = n0 * n0 * std::max(0., 1. - cosine * cosine);
    const auto normal = [&](C n) {
        C g = std::sqrt(n * n - u2);
        if (g.imag() < 0 || (g.imag() == 0 && g.real() < 0)) {
            g = -g;
        }
        return std::abs(g) < 1.e-12 ? C{1.e-12, 0.} : g;
    };
    const auto admittance = [&](C n, C g) { return std::array<C, 2>{g, n * n / g}; };
    const auto out = admittance(ns, normal(ns));
    auto right = out;
    std::array<Polarization, 2> a{Polarization{0, 1}, Polarization{0, 1}};
    for (size_t i = films.size() + 1; i-- > 0;) {
        const Film medium = i == 0 ? Film{n0, 0, 0} : films[reverse ? films.size() - i : i - 1];
        const C n{medium.eta, medium.k};
        const C g = normal(n);
        const auto left = admittance(n, g);
        const C phase = std::exp(C(0, 2 * std::numbers::pi * medium.thickness_nm / nm) * g);
        for (unsigned j = 0; j < 2; ++j) {
            auto &v = a[j];
            const C r = (left[j] - right[j]) / (left[j] + right[j]);
            const C divisor = 1. + r * v.reflected;
            v.transmitted *= phase * (1. + r) / divisor;
            v.reflected = phase * phase * (r + v.reflected) / divisor;
            if (i == 0) {
                if (u2 >= ns * ns) {
                    v.transmitted = 0;
                } else {
                    v.transmitted *= std::sqrt(out[j].real() / left[j].real());
                }
            }
        }
        right = left;
    }
    return {a[0], a[1]};
}

} // namespace psycles::render::lenses::optics
