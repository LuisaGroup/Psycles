#include <psycles/render/lenses/trace.h>
#include <psycles/render/lenses/transfer.h>
#include <psycles/render/lenses/prescription.h>
#include <psycles/render/lenses/zernike.h>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace psycles::render::lenses::optics {
namespace {
struct Hit {
    V normal{};
    double t{};
};

bool aperture(const Prescription &lens, const Surface &s, V p) {
    if (p.x * p.x + p.y * p.y > s.open * s.open) {
        return false;
    }
    if (s.shape != Shape::stop || lens.blades == 0) {
        return true;
    }
    const auto sector = 2. * std::numbers::pi / lens.blades;
    const auto azimuth = std::remainder(std::atan2(p.y, p.x) - lens.angle, sector);
    return std::hypot(p.x, p.y) * std::cos(azimuth) <= s.open * std::cos(.5 * sector);
}

struct Sag {
    double z, gradient; // gradient = 2 d z / d (x^2+y^2)
};
Sag sag(const Surface &s, double r2) {
    const double c = s.radius == 0 ? 0 : -1. / s.radius;
    const double h = std::sqrt(std::max(1.e-24, 1. - (1. + s.conic) * c * c * r2));
    const double inv = 1. / (s.open * s.open), u = r2 * inv;
    double p = 0, dp = 0;
    for (size_t j = s.polynomial.size(); j-- > 0;) {
        p = p * u + s.polynomial[j];
        dp = dp * u + (j + 2.) * s.polynomial[j];
    }
    return {c * r2 / (1. + h) + p * u * u, c / h + 2. * dp * u * inv};
}

bool intersect_asphere(const Surface &s, V o, V d, Hit &hit) {
    // Bound the intersection by both the sag slab and the clear cylinder.
    // Newton is accepted only in the current sign-changing bracket.
    const double b = s.bound + 1.e-9;
    double lo = std::max(0., -o.z / d.z - b / std::abs(d.z));
    double hi = -o.z / d.z + b / std::abs(d.z);
    const double a = d.x * d.x + d.y * d.y;
    if (a > 1.e-22) {
        const double h = d.x * o.x + d.y * o.y;
        const double k = h * h - a * (o.x * o.x + o.y * o.y - s.open * s.open);
        if (k < 0) {
            return false;
        }
        lo = std::max(lo, (-h - std::sqrt(k)) / a);
        hi = std::min(hi, (-h + std::sqrt(k)) / a);
    }
    if (hi < lo) {
        return false;
    }
    const auto residual = [&](double t) {
        const V p = o + d * t;
        return p.z - sag(s, p.x * p.x + p.y * p.y).z;
    };
    if (residual(lo) * d.z > 1.e-10 || residual(hi) * d.z < -1.e-10) {
        return false;
    }
    double t = std::clamp(-o.z / d.z, lo, hi);
    for (int j = 0; j < 46; ++j) {
        const V p = o + d * t;
        const auto surf = sag(s, p.x * p.x + p.y * p.y);
        const V normal{-surf.gradient * p.x, -surf.gradient * p.y, 1};
        const double f = p.z - surf.z;
        if (std::abs(f) < 1.e-10) {
            hit = {unit(normal), t};
            return true;
        }
        if (f * d.z > 0) {
            hi = t;
        } else {
            lo = t;
        }
        const double slope = dot(normal, d);
        const double next = std::abs(slope) > 1.e-14 ? t - f / slope : lo;
        t = next > lo && next < hi ? next : .5 * (lo + hi);
    }
    return false;
}

bool intersect(const Prescription &lens, const Surface &s, Ray ray, int step, Hit &hit) {
    const V o = s.axes.inverse(ray.o - s.vertex), d = s.axes.inverse(ray.d);
    if (d.z * step < 1.e-10) {
        return false;
    }
    if (s.shape == Shape::sphere) {
        const V delta{o.x, o.y, o.z + s.radius};
        const double h = dot(delta, d);
        const double c = o.x * o.x + o.y * o.y + o.z * (o.z + 2 * s.radius);
        const double disc = h * h - c;
        if (disc <= 0) {
            return false;
        }
        const double q = -h - std::copysign(std::sqrt(disc), h);
        const double t = std::signbit(q + h) == std::signbit(d.z * s.radius) ? q : c / q;
        const auto v = delta + d * t;
        if (v.z * s.radius <= 0) {
            return false;
        }
        hit = {v * (1. / s.radius), t};
    } else if (s.shape == Shape::asphere) {
        if (!intersect_asphere(s, o, d, hit)) {
            return false;
        }
    } else {
        hit = {{0, 0, 1}, -o.z / d.z};
    }
    if (!(hit.t >= 0) || !aperture(lens, s, o + d * hit.t)) {
        return false;
    }
    hit.normal = s.axes.apply(hit.normal) * (-step);
    return dot(hit.normal, ray.d) < 0;
}
// In air the transverse optical momentum equals the XY direction.
// A reciprocal phase plate adds the same gradient in both propagation
// directions, since the incident direction reverses sign.
bool plate(const Prescription &p, Ray &ray, double nm, double &opl, bool reverse) {
    if (p.phase_plane == 0) {
        return true;
    }
    if ((reverse ? -ray.d.z : ray.d.z) <= 0) {
        return false;
    }
    const double t = (p.phase_plane - ray.o.z) / ray.d.z;
    const V q = ray.o + ray.d * t;
    const double x = q.x / p.pupil_reference, y = q.y / p.pupil_reference;
    if (t < -1.e-9 || x * x + y * y > 1.) {
        return false;
    }
    const double a = p.reference_nm / nm;
    const double k = a * a - 1.;
    double dx = ray.d.x, dy = ray.d.y;
    opl += t;
    for (const auto &entry : p.aberrations) {
        const auto &[a0, a1, a2, af] = entry.opd;
        const auto z = zernike<double>(entry.mode.n, entry.mode.m, x, y);
        const double c = (a0 + k * (a1 + k * a2) + af * 1000. / p.focus) * 1.e-6;
        opl += z.value * c;
        dx += z.dx * c / p.pupil_reference;
        dy += z.dy * c / p.pupil_reference;
    }
    const double h = 1. - dx * dx - dy * dy;
    if (!(h > 0)) {
        return false;
    }
    ray = {q, {dx, dy, std::copysign(std::sqrt(h), ray.d.z)}};
    return true;
}
} // namespace

Result trace(const Prescription &lens, Ray ray, double nm, Path path, bool reverse, bool geometry_only) {
    Result r{};
    if (reverse && !plate(lens, ray, nm, r.opl, true)) {
        return r;
    }
    const auto count = static_cast<int>(lens.surfaces.size());
    int delta = reverse ? -1 : 1;
    int turn = 0;
    const bool measure = !geometry_only && lens.transport != Transport::geometric;
    for (int i = reverse ? count - 1 : 0; i >= 0 && i < count; i += delta) {
        const auto &s = lens.surfaces[i];
        Hit hit{};
        if (!intersect(lens, s, ray, delta, hit)) {
            return r;
        }
        ray.o = ray.o + ray.d * hit.t;
        const auto &before = lens.media[delta > 0 ? s.from : s.to];
        const auto &after = lens.media[delta > 0 ? s.to : s.from];
        const double n = before.index(nm), out = after.index(nm);
        r.opl += n * hit.t;
        const bool reflection = i == path[turn];
        if (measure) {
            const auto tr = std::exp(-hit.t * before.extinction(nm));
            r.power *= tr;
            r.s *= std::sqrt(tr);
            r.p *= std::sqrt(tr);
        }
        if (s.shape == Shape::stop) {
            if (reflection) {
                return r;
            }
            continue;
        }
        const auto ci = std::clamp(-dot(hit.normal, ray.d), 0., 1.);
        if (measure) {
            const auto f = transfer(n, out, ci, nm, lens.coatings[s.film], delta < 0);
            r.power *= reflection ? f.R() : f.T();
            r.s *= reflection ? f.s.reflected : f.s.transmitted;
            r.p *= reflection ? f.p.reflected : f.p.transmitted;
        }
        if (reflection) {
            ray.d = unit(ray.d + hit.normal * (2 * ci));
            ++turn;
            delta = -delta;
        } else {
            const auto ratio = n / out;
            const auto disc = 1 - ratio * ratio * (1 - ci * ci);
            if (disc <= 0) {
                return r;
            }
            ray.d = unit(ray.d * ratio + hit.normal * (ratio * ci - std::sqrt(disc)));
        }
    }
    if (!reverse && !plate(lens, ray, nm, r.opl, false)) {
        return r;
    }
    r.ray = ray;
    r.valid = path[turn] < 0 && ray.d.z * (reverse ? -1 : 1) > 0;
    return r;
}
} // namespace psycles::render::lenses::optics
