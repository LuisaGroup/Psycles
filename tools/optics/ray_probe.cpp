// Binary FP64 ray query tool used by the independent fitter and wave bench.
// All lengths in mm apart from focus (m) and wavelength (nm). Directions
// point from the sensor to the subject. No calls into the GPU runtime.
#include <psycles/render/lenses/trace.h>
#include <psycles/render/lenses/paths.h>
#include "point_connection.h"
#include <psycles/io/optical_prescription.h>
#include <psycles/render/lenses/fit.h>
#include <sstream>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numbers>
#include <string>
#include <string_view>
#include <stdexcept>

namespace {
using namespace psycles::render::lenses::optics;

using Input = std::array<double, 6>;
using Record = std::array<double, 24>;
Record sample(const Prescription &p, IrisCoordinates c, Path path, Input sample, bool paraxial) {
    const auto &[focus, nm, u, v, x, y] = sample;
    const V o{u, v, 0};
    const V q =
        paraxial ? V{u * c.start + x * c.radius, v * c.start + y * c.radius, p.rear_z} : V{x, y, p.rear_z};
    const auto d = unit(q - o);
    const auto result = trace(p, {o, d}, nm, path);
    const auto &[ray, power, opl, s, pol, ok] = result;
    const double sensor = std::pow(d.z, 4) / (p.rear_z * p.rear_z);
    const double t = ok ? (c.front - ray.o.z) / ray.d.z : 0.;
    const auto exit = ray.o + ray.d * t;
    return {double(ok),
            exit.x,
            exit.y,
            c.front,
            ray.d.x,
            ray.d.y,
            ray.d.z,
            ok ? power : 0.,
            ok ? opl + t : 0.,
            s.real(),
            s.imag(),
            pol.real(),
            pol.imag(),
            q.x,
            q.y,
            p.rear_z,
            sensor,
            p.focal,
            c.start,
            c.radius,
            ray.o.x,
            ray.o.y,
            ray.o.z,
            opl};
}
// Integrate a plane-parallel emitting disk from the object side. x and y
// are unit-disk coordinates. Slot 16 includes the inverse projected-area
// density, not the source area or the radiance of the emitter.
Record from_light(const Prescription &p, Path path, Input sample, double depth) {
    const auto &[focus, nm, u, v, x, y] = sample;
    const auto &s = p.surfaces.back();
    const bool plated = p.phase_plane > 0;
    const auto a = plated ? V{0, 0, p.phase_plane} : s.vertex;
    const double distance = depth - a.z;
    const double extent =
        plated ? 0. : s.open * std::hypot(s.axes.x.z, s.axes.y.z) + s.bound * std::abs(s.axes.z.z);
    if (!(distance > extent) || x * x + y * y > 1.00000001) {
        throw std::invalid_argument("source inside lens or invalid pupil query");
    }
    const double max_radius = plated ? p.pupil_reference : std::hypot(s.open, s.bound);
    const double r =
        max_radius + (max_radius + std::hypot(u - a.x, v - a.y)) * extent / (distance - extent);
    const V source{u, v, depth};
    const V q{a.x + x * r, a.y + y * r, a.z};
    const auto d = unit(q - source);
    const auto [ray, power, opl, cs, cp, ok] = trace(p, {source, d}, nm, path, true);
    const double scale = std::numbers::pi * r * r * std::pow(d.z, 4) / (distance * distance);
    const double t = ok ? -ray.o.z / ray.d.z : 0.;
    const auto hit = ray.o + ray.d * t;
    return {double(ok),
            hit.x,
            hit.y,
            0.,
            ray.d.x,
            ray.d.y,
            ray.d.z,
            ok ? power : 0.,
            ok ? opl + t : 0.,
            cs.real(),
            cs.imag(),
            cp.real(),
            cp.imag(),
            q.x,
            q.y,
            q.z,
            scale,
            p.focal,
            p.rear_z,
            r,
            ray.o.x,
            ray.o.y,
            ray.o.z,
            opl};
}
// The signed angular-spectrum phase is referenced to (cx,cy,0).
// xy are dimensionless direction cosines rather than aperture coordinates.
Record connection(const Prescription &lens, const Prescription &search, V target, Input sample) {
    const auto &[focus, nm, cx, cy, u, v] = sample;
    const auto c = optical_experiment::connect(lens, search, target, {cx, cy, 0.}, nm, u, v);
    const auto &r = c.ray;
    if (!r.valid)
        return {};
    return {1.,         c.shift.x,     c.shift.y,    c.residual, r.ray.d.x,  r.ray.d.y,
            r.ray.d.z,  r.power,       c.phase_path, r.s.real(), r.s.imag(), r.p.real(),
            r.p.imag(), c.determinant, r.ray.o.x,    r.ray.o.y,  r.ray.o.z,  r.opl};
}
} // namespace

int main(int argc, char **argv) try {
    using namespace psycles::render::lenses::optics;
    if (argc != 7 && argc != 9 && argc != 11) {
        throw std::runtime_error("usage: ray_probe lens.lensx diagonal_mm stop_mm "
                                 "paraxial|mm|front:depth_mm|point:x,y,z input.f64 output.f64 [a b [c d]]");
    }
    static_assert(sizeof(double) == 8 && std::endian::native == std::endian::little);
    const double diagonal = std::stod(argv[2]), diameter = std::stod(argv[3]);
    const std::string_view units{argv[4]};
    const bool paraxial = units == "paraxial";
    const bool reverse = units.starts_with("front:");
    double depth = 0.;
    if (reverse) {
        size_t used = 0;
        depth = std::stod(std::string(units.substr(6)), &used);
        if (!std::isfinite(depth) || used + 6 != units.size() || depth <= 0) {
            throw std::runtime_error("invalid source depth");
        }
    }
    V target{};
    const bool shooting = units.starts_with("point:");
    if (shooting) {
        char a{}, b{};
        std::istringstream coords{std::string(units.substr(6))};
        if (argc != 7 || !(coords >> target.x >> a >> target.y >> b >> target.z) || a != ',' || b != ',' ||
            !coords.eof() || !std::isfinite(target.x + target.y + target.z) || !(target.z > 0.)) {
            throw std::runtime_error("expected point:x,y,z in mm for a direct ray");
        }
    }
    if (!paraxial && !reverse && !shooting && units != "mm") {
        throw std::runtime_error("unknown pupil coordinates");
    }
    Path reflections;
    if (argc > 7) {
        reflections.a = std::stoi(argv[7]);
        reflections.b = std::stoi(argv[8]);
        if (argc > 9) {
            reflections.c = std::stoi(argv[9]);
            reflections.d = std::stoi(argv[10]);
        }
    }
    if (reverse && argc > 7) {
        if (argc > 9) {
            std::swap(reflections.a, reflections.d);
            std::swap(reflections.b, reflections.c);
        } else {
            std::swap(reflections.a, reflections.b);
        }
    }
    std::ifstream in(argv[5], std::ios::binary);
    if (!in || std::filesystem::exists(argv[6])) {
        throw std::runtime_error("unreadable input or output already exists");
    }
    std::ofstream out(argv[6], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    double focus = -1;
    Prescription p, search;
    IrisCoordinates iris{};
    Input q;
    size_t count = 0, accepted = 0;
    while (in.read(reinterpret_cast<char *>(q.data()), sizeof(q))) {
        if (!std::all_of(q.begin(), q.end(), [](double x) { return std::isfinite(x); }) || q[0] <= 0 ||
            q[1] < abi::lambda_min || q[1] > abi::lambda_max) {
            throw std::runtime_error("non-finite query or invalid focus or wavelength");
        }
        if (q[0] != focus) {
            focus = q[0];
            p = psycles::io::read_prescription(argv[1], diagonal, focus, diameter);
            if (p.model != Model::physical) {
                throw std::runtime_error("reference requires a physical prescription");
            }
            if (shooting) {
                search = optical_experiment::open_stops(p);
            } else {
                iris = iris_coordinates(p);
            }
        }
        auto rec = shooting  ? connection(p, search, target, q)
                   : reverse ? from_light(p, reflections, q, depth)
                             : sample(p, iris, reflections, q, paraxial);
        out.write(reinterpret_cast<const char *>(rec.data()), sizeof(rec));
        ++count;
        if (rec[0]) {
            ++accepted;
        }
    }
    if (!count || !in.eof() || in.gcount() != 0) {
        throw std::runtime_error("invalid query length");
    }
    out.close();
    std::cout << accepted << " / " << count << " optical rays transmitted\n";
    return 0;
} catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
