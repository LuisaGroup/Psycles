// A scalar angular-spectrum sample for a single, unobstructed emitter.
// Solve the finite-conjugate boundary conditions in the physical lens. The
// local phase map is single valued only away from pupil folds.
#pragma once
#include <psycles/render/lenses/trace.h>
#include <psycles/render/lenses/prescription.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace optical_experiment {
using namespace psycles::render::lenses::optics;

struct Connection {
    Result ray;
    V shift; // sensor intercept relative to the detector reference
    double residual{}, determinant{}, phase_path{};
};

// Ignore the stop only during root finding. An off-axis source changes
// the intercept by microns, which can move a marginal ray into the stop.
// The final path is always re-traced with the actual stops and glass.
inline Prescription open_stops(Prescription p) {
    p.blades = 0;
    for (auto &s : p.surfaces) {
        if (s.shape == Shape::stop)
            s.open = 1.e6;
    }
    return p;
}

inline Connection connect(const Prescription &lens, const Prescription &search, V target, V reference,
                          double nm, double u, double v) {
    const double z2 = 1 - u * u - v * v;
    if (!(z2 > 0))
        throw std::invalid_argument("angular coordinates outside sensor hemisphere");
    const V dir{u, v, std::sqrt(z2)};
    const auto shoot = [&](const Prescription &p, V shift, bool geometry_only, V &error, Result &ray) {
        ray = trace(p, {reference + shift, dir}, nm, {}, false, geometry_only);
        if (!ray.valid)
            return false;
        double dz = target.z - ray.ray.o.z;
        if (!(dz > 0))
            throw std::invalid_argument("target must lie in object space");
        if (!(ray.ray.d.z > 1.e-9))
            return false;
        error = ray.ray.o + ray.ray.d * (dz / ray.ray.d.z) - target;
        error.z = 0;
        return true;
    };
    V error{}, shift{}, row_x{}, row_y{};
    Result r;
    double det{};
    constexpr double step = 1.e-5;      // 10 nm film shift
    constexpr double tolerance = 2.e-8; // mm in object space
    if (!shoot(search, shift, true, error, r))
        return {};
    for (int i = 0; i < 10; ++i) {
        const double miss = std::hypot(error.x, error.y);
        // At the root, use the converged first-order transfer matrix.
        // The canonical ray coordinates on parallel planes are (q,n*d_xy).
        // At fixed object point, the determinant of the angular-to-angular
        // map is the reciprocal of det(d q_object / d q_sensor)|direction.
        if (i % 3 == 0 || miss <= tolerance) {
            V a{}, b{};
            if (!shoot(search, shift + V{step, 0, 0}, true, a, r)) {
                if (!shoot(search, shift - V{step, 0, 0}, true, a, r))
                    return {};
                a = error - a;
            } else
                a = a - error;
            if (!shoot(search, shift + V{0, step, 0}, true, b, r)) {
                if (!shoot(search, shift - V{0, step, 0}, true, b, r))
                    return {};
                b = error - b;
            } else
                b = b - error;
            det = (a.x * b.y - a.y * b.x) / (step * step);
            if (!(std::abs(det) > 1.e-10))
                throw std::runtime_error("singular sensor-to-object map");
            row_x = V{b.y, -b.x, 0} * (1. / (step * det));
            row_y = V{-a.y, a.x, 0} * (1. / (step * det));
        }
        if (miss <= tolerance) {
            if (!shoot(lens, shift, false, error, r))
                return {};
            if (std::hypot(error.x, error.y) > tolerance)
                throw std::runtime_error("physical point failed closure");
            const double t = (target.z - r.ray.o.z) / r.ray.d.z;
            // Fermat gives dL/d(sensor) = -dir.xy. Transport to the common
            // reference by a Legendre transform before doing the FFT.
            const double path = r.opl + t + dot(shift, dir);
            return {r, shift, miss, det, path};
        }
        const V delta{dot(row_x, error), dot(row_y, error), 0};
        shift = shift - delta;
        if (!std::isfinite(shift.x + shift.y))
            throw std::runtime_error("non-finite sensor shift");
        if (!shoot(search, shift, true, error, r))
            return {};
    }
    throw std::runtime_error("unresolved local image branch");
}
} // namespace optical_experiment
