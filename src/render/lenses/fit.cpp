#include <psycles/render/lenses/fit.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace psycles::render::lenses::optics {

// For rotational systems the paraxial pupil projected onto the plane of
// the first vertex is an affine function of the physical film point.
// This establishes coordinates only; the boundary comes from fixed rays.
IrisCoordinates iris_coordinates(const Prescription &p) {
    double a = 1, b = 0, c = 0, d = 1, z = 0;
    IrisCoordinates lens{};
    for (const auto &s : p.surfaces) {
        const double n = p.media[s.from].index(line_d);
        const double t = (s.vertex.z - z) / n;
        z = s.vertex.z;
        a += t * c;
        b += t * d;
        if (s.shape == Shape::stop && lens.radius == 0 && std::abs(b) > 1.e-10) {
            lens.start = 1. - a * p.rear_z / b;
            lens.radius = std::abs(p.rear_z / b) * s.open;
        }
        if (s.radius != 0) {
            const auto k = (p.media[s.to].index(line_d) - n) / s.radius;
            c += k * a;
            d += k * b;
        }
        lens.front = std::max(lens.front, z + s.bound + s.open * std::hypot(s.axes.x.z, s.axes.y.z));
    }
    if (lens.radius == 0) {
        lens.radius = p.surfaces.front().open;
    }
    lens.front = std::max(lens.front, p.phase_plane);
    return lens;
}

namespace fitted {

void pack(const Prescription &p, Program &program) {
    if (p.fit.size() != plane) {
        throw std::runtime_error("missing or truncated calibrated plane");
    }
    const auto pupil = iris_coordinates(p);
    if (pupil.front >= p.focus) {
        throw std::runtime_error("invalid fitted reference plane");
    }
    auto &words = program.words;
    program.key.wavelength = true;
    program.key.transport = Transport::direct;
    words[abi::first_fit] = float(words.size());
    words[abi::iris] = float(pupil.radius);
    words[abi::pupil_reference] = float(pupil.start);
    words[abi::defocus] = float(pupil.front);
    // A calibrated proposal uses the boundary alone. It does not read any
    // fitted position, OPD, or throughput at render time.
    const unsigned start = program.key.guided ? 3u : 0u;
    const unsigned count = program.key.guided ? spokes : stride;
    for (unsigned row = 0; row < plane; row += stride) {
        for (unsigned i = 0; i < count; ++i) {
            words.push_back(p.fit[row + start + i]);
        }
    }
}
} // namespace fitted
} // namespace psycles::render::lenses::optics
