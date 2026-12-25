#include <psycles/render/lenses/prescription.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace psycles::render::lenses::optics {
namespace {
void ensure(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Paraxial reference at the d line with aligned groups. From the first
// vertex to the last, the ray vector is (height, n * slope).
void focus(Prescription &p) {
    double a = 1, b = 0, c = 0, d = 1;
    double z = p.surfaces.front().vertex.z;
    for (const auto &s : p.surfaces) {
        const double n = p.media[s.from].index(line_d);
        const auto dz = (s.vertex.z - z) / n;
        z = s.vertex.z;
        a += dz * c;
        b += dz * d;
        if (s.radius != 0) {
            const auto power = (p.media[s.to].index(line_d) - n) / s.radius;
            c += power * a;
            d += power * b;
        }
    }
    const double first = p.surfaces.front().vertex.z;
    if (p.fixed && std::abs(c) < 1.e-10) {
        ensure(p.focal > 0, "a fixed afocal system requires nominal_focal");
        p.rear_z = first;
        return;
    }
    ensure(c < 0, "expected positive optical power");
    p.focal = -1. / c;
    if (p.fixed) {
        p.rear_z = first;
        return;
    }
    // The sensor-object distance is fixed. Choose the solution nearest
    // infinity focus, using the reciprocal form of the small root.
    const double h = p.focus - (z - first), l = a + c * h - d, q = b + h * d;
    const double det = l * l + 4. * c * q;
    ensure(det > 0 && l < 0, "unreachable object conjugate");
    p.rear_z = 2. * q / (std::sqrt(det) - l);
}

} // namespace

Frame tilt(double x_deg, double y_deg) {
    const auto x = x_deg * (std::numbers::pi / 180.), y = y_deg * (std::numbers::pi / 180.);
    const auto sx = std::sin(x), cx = std::cos(x), sy = std::sin(y), cy = std::cos(y);
    // Right-handed local X then Y. Positive Y tilt sends +Z toward +X.
    return {{cy, 0, -sy}, {sx * sy, cx, sx * cy}, {cx * sy, -sx, cx * cy}};
}

void register_prescription(Prescription &p, std::span<const Group> groups) {
    ensure(groups.size() == p.surfaces.size(), "lens pose and surface counts differ");
    if (p.model == Model::wavefront || !p.aberrations.empty()) {
        ensure(p.reference_nm >= abi::lambda_min && p.reference_nm <= abi::lambda_max,
               "OPD reference outside sampled band");
    }
    if (p.model == Model::wavefront) {
        ensure(p.surfaces.empty() && p.focal > 0 && p.focus > p.focal && p.pupil > 0 &&
                   p.pupil <= p.pupil_reference,
               "invalid wavefront conjugate or aperture");
        p.rear_z = p.focus * p.focal / (p.focus - p.focal);
        return;
    }
    ensure(!p.surfaces.empty() && p.surfaces.size() <= 256 && p.surfaces.back().to == 0,
           "expected 1 to 256 surfaces ending in air");
    focus(p);
    ensure(p.rear_z > 0 && std::isfinite(p.rear_z), "invalid sensor registration");
    const auto pose = tilt(p.tilt_deg.x, p.tilt_deg.y);
    const V origin{0, 0, p.surfaces.front().vertex.z};
    const V target{p.shift.x, p.shift.y, p.rear_z};
    for (size_t i = 0; i < p.surfaces.size(); ++i) {
        auto &s = p.surfaces[i];
        const auto &g = groups[i];
        const V pivot{0, 0, g.pivot};
        s.vertex = target + pose.apply(g.axes.apply(s.vertex - pivot) + V{g.x, g.y, g.pivot} - origin);
        s.axes = pose.apply(g.axes);
        ensure(s.axes.z.z > .1, "lens surface is too close to edge on");
        const auto radial = s.open * std::hypot(s.axes.x.z, s.axes.y.z);
        ensure(s.vertex.z > radial + s.bound * std::abs(s.axes.z.z), "surface may intersect sensor");
    }
    p.rear_z = p.surfaces.front().vertex.z;
    if (!p.aberrations.empty()) {
        double front = 0;
        for (const auto &s : p.surfaces) {
            front = std::max(front, s.vertex.z + s.bound * std::abs(s.axes.z.z) +
                                        s.open * std::hypot(s.axes.x.z, s.axes.y.z));
        }
        p.phase_plane += front;
        ensure(p.phase_plane < p.focus, "phase plate beyond focus");
    }
}
} // namespace psycles::render::lenses::optics
