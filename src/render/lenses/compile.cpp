#include <psycles/render/lenses/compile.h>
#include <psycles/render/lenses/paths.h>
#include <psycles/render/lenses/trace.h>
#include <psycles/render/lenses/transfer.h>
#include <psycles/render/lenses/fit.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>

namespace psycles::render::lenses::optics {
namespace {
namespace layout = abi;
using Table = std::vector<float>;
float address(size_t index) {
    if (index >= (1u << 24u)) {
        throw std::runtime_error("optical program exceeds exact float indices");
    }
    return static_cast<float>(index);
}

// A cell only improves efficiency. The importance mixture also contains a
// full rear-cap distribution projected per film point. No part of the
// admissible pupil can be excluded by missed samples in this table.
void pupil_grid(const Prescription &p, Table &t) {
    const auto &s = p.surfaces.front();
    const double dz = s.open * std::hypot(s.axes.x.z, s.axes.y.z) + std::abs(s.axes.z.z) * s.bound;
    const double rx = s.open * std::hypot(s.axes.x.x, s.axes.y.x) + std::abs(s.axes.z.x) * s.bound;
    const double ry = s.open * std::hypot(s.axes.x.y, s.axes.y.y) + std::abs(s.axes.z.y) * s.bound;
    const double z = s.vertex.z;
    t[layout::safe_min_z] = float(z - dz);
    t[layout::safe_max_z] = float(z + dz);
    t[layout::rear_x] = float(s.vertex.x);
    t[layout::rear_y] = float(s.vertex.y);
    t[layout::rear_rx] = float(rx + 1.e-4);
    t[layout::rear_ry] = float(ry + 1.e-4);
    if (!p.fit.empty()) {
        return; // Guided sampling only needs the conservative full-support envelope.
    }
    t[layout::boxes] = address(t.size());
    constexpr int grid = layout::pupil_grid, steps = 32;
    for (int j = 0; j < grid; ++j)
        for (int i = 0; i < grid; ++i) {
            const V film{p.diagonal * ((i + .5) / grid - .5), p.diagonal * ((j + .5) / grid - .5), 0};
            const double x = rx * z / (z - dz) + std::abs(film.x - s.vertex.x) * dz / (z - dz);
            const double y = ry * z / (z - dz) + std::abs(film.y - s.vertex.y) * dz / (z - dz);
            double xmin = 1, xmax = -1, ymin = 1, ymax = -1;
            for (int v = 0; v < steps; ++v)
                for (int u = 0; u < steps; ++u) {
                    const double sx = 2. * (u + .5) / steps - 1, sy = 2. * (v + .5) / steps - 1;
                    const V pt{s.vertex.x + x * sx, s.vertex.y + y * sy, z};
                    if (trace(p, {film, unit(pt - film)}, line_d, {}, false, true).valid) {
                        xmin = std::min(xmin, sx);
                        xmax = std::max(xmax, sx);
                        ymin = std::min(ymin, sy);
                        ymax = std::max(ymax, sy);
                    }
                }
            if (xmax < xmin) {
                xmin = ymin = -1;
                xmax = ymax = 1;
            }
            constexpr double pad = 3. / steps;
            t.insert(t.end(), {float(s.vertex.x + x * (xmin - pad)), float(s.vertex.x + x * (xmax + pad)),
                               float(s.vertex.y + y * (ymin - pad)), float(s.vertex.y + y * (ymax + pad))});
        }
}

// x >= 0 denotes the cosine in the less dense medium. The negative
// half samples the evanescent region from the critical angle to grazing.
// At fixed tangential momentum both directions have identical power T.
// Absorbing films may have different R in the two directions.
void coatings(const Prescription &p, const Surface &s, Table &t) {
    for (unsigned i = 0; i < layout::film_bins; ++i) {
        const auto nm = layout::lambda_min + layout::lambda_step * i;
        const double a = p.media[s.from].index(nm), b = p.media[s.to].index(nm);
        const double low = std::min(a, b), high = std::max(a, b);
        const auto &stack = p.coatings[s.film];
        constexpr int steps = layout::angular_steps;
        for (int j = -steps; j <= steps; ++j) {
            const double x = double(j) / steps;
            const double u2 =
                x >= 0 ? low * low * (1. - x * x) : low * low + (high * high - low * low) * x * x;
            const auto ci = [&](double n) { return std::sqrt(std::max(0., 1. - u2 / (n * n))); };
            const auto f = transfer(a, b, ci(a), nm, stack);
            const auto r = transfer(b, a, ci(b), nm, stack, true);
            if (x > 0 && std::abs(f.T() - r.T()) > 1.e-7) {
                throw std::runtime_error("nonreciprocal film transmission");
            }
            const double tr = x > 0 ? .5 * (f.T() + r.T()) : 0;
            if (std::max(f.R(), r.R()) + tr > 1. + 1.e-7) {
                throw std::runtime_error("non-passive film coefficients");
            }
            t.insert(t.end(), {float(f.R()), float(r.R()), float(tr)});
        }
    }
}

void physical(const Prescription &p, Program &program) {
    auto &key = program.key;
    auto &t = program.words;
    key.posed = p.posed;
    key.four = p.turns == 4;
    key.unrolled = p.unrolled;
    key.guided = !p.fit.empty();
    key.transport = p.transport;
    t[layout::first_medium] = address(t.size());
    for (const auto &g : p.media) {
        if (g.law != Glass::Law::fixed) {
            key.wavelength = true;
        }
        for (unsigned i = layout::lambda_min; i <= layout::lambda_max; ++i) {
            if (g.extinction(i) > 0 && p.transport != Transport::geometric) {
                key.absorption = true;
                key.wavelength = true;
            }
            t.insert(t.end(), {float(g.index(i)), float(g.extinction(i))});
        }
    }
    const auto base = t.size();
    t[layout::first_surface] = address(base);
    t.resize(base + layout::surface_size * p.surfaces.size());
    std::map<std::tuple<unsigned, unsigned, unsigned>, float> cached;
    for (size_t i = 0; i < p.surfaces.size(); ++i) {
        const auto &s = p.surfaces[i];
        key.shapes.push_back(s.shape);
        const auto start = base + i * layout::surface_size;
        auto put = [&](size_t slot, double v) { t[start + slot] = float(v); };
        auto vector = [&](size_t slot, V v) {
            put(slot, v.x);
            put(slot + 1, v.y);
            put(slot + 2, v.z);
        };
        vector(layout::vx, s.vertex);
        vector(layout::ux, s.axes.x);
        vector(layout::bx, s.axes.y);
        vector(layout::nx, s.axes.z);
        put(layout::aperture, s.open);
        put(layout::radius, s.radius);
        put(layout::conic, s.conic);
        put(layout::bound, s.bound);
        for (unsigned k = 0; k < 5; ++k) {
            put(layout::a4 + k, s.polynomial[k]);
        }
        put(layout::incident, s.from);
        put(layout::transmitted, s.to);
        put(layout::shape, static_cast<unsigned>(s.shape));
        if (s.film != 0 && p.transport != Transport::geometric) {
            key.coated = true;
            for (const auto &layer : p.coatings[s.film]) {
                key.absorbing_film |= layer.k > 0.;
            }
            key.wavelength = true;
            auto [f, fresh] = cached.emplace(std::tuple{s.from, s.to, s.film}, address(t.size()));
            if (fresh) {
                coatings(p, s, t);
            }
            put(layout::coating, f->second);
        }
    }
    pupil_grid(p, t);
    if (key.guided) {
        fitted::pack(p, program);
    }
    const auto paths = distribute(p);
    t[layout::first_path] = address(t.size());
    t[layout::path_count] = address(paths.size());
    uint32_t end = 0;
    for (auto &path : paths) {
        end += path.tickets;
        t.insert(t.end(), {float(end), float(layout::ticket_count) / float(path.tickets), float(path.a),
                           float(path.b), float(path.c), float(path.d)});
    }
    if (!paths.empty() && end != layout::ticket_count) {
        throw std::runtime_error("lens CDF incomplete");
    }
}

void wavefront(const Prescription &p, Program &program) {
    auto &key = program.key;
    auto &t = program.words;
    key.transport = Transport::geometric;
    key.posed = p.posed;
    t[layout::shift_x] = float(p.shift.x);
    t[layout::shift_y] = float(p.shift.y);
    if (p.posed) {
        // Use the compound lens rotation convention for both camera models.
        // Pupil axes are invariant over the entire image.
        const auto frame = tilt(p.tilt_deg.x, p.tilt_deg.y);
        t[layout::pupil_frame] = address(t.size());
        for (const auto axis : {frame.x, frame.y, frame.z}) {
            t.insert(t.end(), {float(axis.x), float(axis.y), float(axis.z)});
        }
    }
    t[layout::iris] = float(p.pupil);
    t[layout::radial_1] = float(p.radial1);
    t[layout::radial_2] = float(p.radial2);
}

void phase(const Prescription &p, Program &program) {
    auto &key = program.key;
    auto &t = program.words;
    t[layout::phase_plane] = float(p.phase_plane);
    t[layout::pupil_reference] = float(p.pupil_reference);
    t[layout::phase_reference] = float(p.reference_nm);
    t[layout::first_mode] = address(t.size());
    for (const auto &a : p.aberrations) {
        key.modes.push_back(a.mode);
        key.wavelength |= a.mode.chromatic;
        const auto &[x, y, z, f] = a.opd;
        t.insert(t.end(), {float(x + f * 1000. / p.focus), float(y), float(z)});
    }
}
} // namespace

scene::CompoundLens compile(const Prescription &p) {
    if (p.model != Model::wavefront && (p.surfaces.empty() || p.surfaces.size() > 256)) {
        throw std::invalid_argument("expected 1 to 256 surfaces for a compound lens");
    }
    for (const auto &surface : p.surfaces) {
        if (surface.from >= p.media.size() || surface.to >= p.media.size() ||
            surface.film >= p.coatings.size()) {
            throw std::invalid_argument("invalid medium or coating index in optical prescription");
        }
    }
    auto program = std::make_shared<Program>();
    auto &key = program->key;
    key.model = p.model;
    key.polygon = p.blades != 0;
    auto &t = program->words;
    t.resize(layout::header_size);
    t[layout::version] = float(layout_version);
    t[layout::diagonal] = float(p.diagonal);
    t[layout::rear] = float(p.rear_z);
    t[layout::focal] = float(p.focal);
    t[layout::focus] = float(p.focus);
    t[layout::blade_count] = float(p.blades);
    t[layout::blade_angle] = float(p.angle);
    double front{};
    if (p.model == Model::physical) {
        physical(p, *program);
        front = p.surfaces.back().open;
    } else if (p.model == Model::wavefront) {
        wavefront(p, *program);
        front = p.pupil;
    } else if (p.model == Model::fitted) {
        fitted::pack(p, *program);
        front = p.surfaces.back().open;
    } else {
        throw std::runtime_error("unsupported optics layout");
    }
    if (p.model == Model::wavefront || p.phase_plane > 0) {
        phase(p, *program);
        if (p.phase_plane > 0) {
            front = p.pupil_reference;
        }
    }
    // Share geometry and path choice across wavelengths only when the
    // directions (including an optional phase plate) are achromatic.
    // A calibrated map can be chromatic even for a constant-index train.
    key.packet_attenuation =
        key.model == Model::physical && key.wavelength &&
        std::all_of(p.media.begin(), p.media.end(),
                    [](const Glass &m) { return m.law == Glass::Law::fixed; }) &&
        std::none_of(key.modes.begin(), key.modes.end(), [](const Mode &m) { return m.chromatic; });
    t[layout::aperture_extent] = float(front);
    if (!std::all_of(t.begin(), t.end(), [](float x) { return std::isfinite(x); }) ||
        t.size() >= (1u << 24u)) {
        throw std::runtime_error("invalid optical program size or values");
    }
    scene::CompoundLens lens;
    lens.film_diagonal = float(p.diagonal * .001);
    lens.effective_focal_length = float(p.focal * .001);
    lens.program = std::move(program);
    if (!lens.valid()) { throw std::runtime_error("invalid optical calibration layout"); }
    return lens;
}
} // namespace psycles::render::lenses::optics
