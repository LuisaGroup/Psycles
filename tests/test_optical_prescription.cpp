#include <psycles/render/lenses/compile.h>
#include <psycles/render/lenses/trace.h>
#include <psycles/render/lenses/paths.h>
#include <psycles/render/lenses/transfer.h>
#include <algorithm>
#include <psycles/io/optical_prescription.h>
#include <psycles/render/lenses/zernike.h>
#include <psycles/render/lenses/table.h>

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>

namespace {
using namespace psycles::render::lenses::optics;
using psycles::io::read_prescription;

void check(bool ok, const char *msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}
void near(double actual, double expected, double tol, const char *msg) {
    if (!(std::abs(actual - expected) <= tol)) {
        std::cerr.precision(16);
        std::cerr << msg << " got " << actual << " expected " << expected << '\n';
        throw std::runtime_error(msg);
    }
}

void materials() {
    const Glass crown{
        .law = Glass::Law::sellmeier,
        .coefficients = {1.03961212, .00600069867, .231792344, .0200179144, 1.01046945, 103.560653}};
    near(crown.index(line_d), 1.51680003, 2.e-7, "N-BK7 d");
    near(crown.index(line_F), 1.522376, 2.e-6, "N-BK7 F");
    near(crown.index(line_C), 1.514322, 2.e-6, "N-BK7 C");
    const auto delta = crown.index(line_F) - crown.index(line_C);
    const Glass approx{
        .law = Glass::Law::abbe, .nd = crown.index(line_d), .vd = (crown.index(line_d) - 1) / delta};
    near(approx.index(line_F) - approx.index(line_C), delta, 2.e-15, "Abbe normalization");
    check(std::abs(crown.index(436) - approx.index(436)) > 1.e-5, "partial dispersion preserved");
    const Glass table{.law = Glass::Law::tabulated,
                      .spectrum = {{360., 1.58}, {600., 1.52}, {830., 1.5}},
                      .attenuation = {{360., .03}, {600., .01}, {830., .01}}};
    near(table.index(480), 1.55, 1.e-14, "interpolated optical table");
    near(table.extinction(480), .02, 1.e-14, "interpolated extinction");
    const auto bare = transfer(1, 1.5, 1, 550, {});
    near(bare.R(), .04, 1.e-14, "bare glass");
    near(bare.T(), .96, 1.e-14, "bare power T");
    near(std::abs(transfer(1, 1.5, std::cos(std::atan(1.5)), 550, {}).p.reflected), 0., 1.e-14, "Brewster");
    const double n = std::sqrt(1.5);
    const auto ar = transfer(1., 1.5, 1., 550, {{n, 0, 550. / (4 * n)}});
    near(ar.R(), 0., 1.e-20, "quarter wave");
    near(ar.T(), 1., 1.e-14, "quarter wave transmission");
    near(ar.s.transmitted.imag(), 1., 1.e-14, "quarter wave phase");
    const Layers stack{{1.38, 0, 94}, {2.22, 0, 61}, {1.46, 0, 95}};
    for (double nm : {405., 540., 658., 750.})
        for (double ci : {.04, .18, .5, .96, 1.}) {
            const auto ct = std::sqrt(1. - (1. - ci * ci) / (1.5 * 1.5));
            const auto front = transfer(1., 1.5, ci, nm, stack);
            const auto back = transfer(1.5, 1., ct, nm, stack, true);
            for (auto ch : {&Interface::s, &Interface::p}) {
                const auto f = front.*ch, b = back.*ch;
                near(std::norm(f.reflected) + std::norm(f.transmitted), 1., 1.e-12, "lossless film");
                near(std::abs(f.transmitted - b.transmitted), 0., 1.e-12, "complex reciprocal T");
            }
            auto lossy = stack;
            lossy[1].k = .07;
            const auto fa = transfer(1., 1.5, ci, nm, lossy);
            const auto ba = transfer(1.5, 1., ct, nm, lossy, true);
            check(fa.T() + fa.R() < 1. && ba.T() + ba.R() < 1., "absorbing stack");
            near(fa.T(), ba.T(), 1.e-12, "lossy reciprocal power T");
            const auto tir = transfer(1.5, 1., .5, nm, stack, true);
            near(tir.T(), 0., 1.e-14, "total internal reflection T");
            near(tir.R(), 1., 1.e-12, "total internal reflection R");
        }
}

void plate(const std::filesystem::path &dir) {
    bool failed = false;
    try {
        (void)read_prescription(dir / "slab.lensx", 36, 2, 100);
    } catch (const std::runtime_error &) {
        failed = true;
    }
    check(failed, "iris override on a plate without an optical stop must be rejected");
    const auto lens = read_prescription(dir / "slab.lensx", 36, 2, 1.e9);
    const auto paths = distribute(lens);
    check(paths.size() == 3, "slab direct and two reflection orders");
    const double expected[] = {.9216, .00147456, .000002359296};
    size_t i = 0;
    double estimator = 0, exact = 0;
    unsigned sum = 0;
    const auto compiled = compile(lens);
    check(compiled.valid(), "slab camera valid");
    const auto &data = compiled.program->words;
    auto j = unsigned(data[abi::first_path]);
    for (const auto &path : paths) {
        const auto r = trace(lens, {}, 550, path);
        check(r.valid && path.tickets > 0, "missing slab path");
        near(r.power, expected[i], 1.e-13, "slab flux");
        near(r.opl, 40. + (1. + 2. * i) * 1.5 * 2, 1.e-10, "slab optical length");
        sum += path.tickets;
        near(data[j], sum, 0., "integer CDF");
        estimator += r.power * data[j + 1] * path.tickets / double(abi::ticket_count);
        exact += expected[i++];
        j += abi::path_stride;
    }
    near(estimator, exact, 1.e-7, "combined proposal expectation");
    check(sum == abi::ticket_count, "unit discrete mass");
    auto absorbing = lens;
    absorbing.media[1].attenuation = {{360, .17}, {830, .17}};
    const auto filter = compile(absorbing);
    check(filter.needs_wavelength() && filter.program->key.packet_attenuation,
          "achromatic absorption should share the ray");
    check(!compiled.program->key.packet_attenuation, "no spectral attenuation on clear slab");
    near(trace(absorbing, {}, 500, paths[1]).power, expected[1] * std::exp(-6 * .17), 1.e-12,
         "ghost absorption each segment");
    const auto off = trace(lens, {{21, 0, 0}, {0, 0, 1}}, 550);
    check(!off.valid, "rear stop rejected");
}

void reversible(const Prescription &lens) {
    for (double nm : {453., 564., 611.}) {
        const Ray start{{1.1, -.9, 0.}, unit({.025, .017, 1.})};
        const auto out = trace(lens, start, nm);
        check(out.valid, "reference ray");
        const auto in = trace(lens, {out.ray.o + out.ray.d * 15, out.ray.d * (-1)}, nm, {}, true);
        check(in.valid, "reverse reference ray");
        const auto q = in.ray.o - in.ray.d * (in.ray.o.z / in.ray.d.z);
        near(q.x, start.o.x, 1.e-8, "position reciprocity X");
        near(q.y, start.o.y, 1.e-8, "position reciprocity Y");
        near(dot(in.ray.d, start.d), -1, 1.e-12, "direction reciprocity");
        near(out.power, in.power, 1.e-10, "power reciprocity");
    }
}

double phase_space_det(const Prescription &lens) {
    const auto project = [&](std::array<double, 4> u) {
        const auto dx = u[2], dy = u[3];
        const auto b = trace(lens, {{u[0], u[1], 0}, {dx, dy, std::sqrt(1 - dx * dx - dy * dy)}}, 542.);
        check(b.valid, "unvignetted etendue test");
        const auto &r = b.ray;
        const V point = r.o + r.d * ((120. - r.o.z) / r.d.z);
        return std::array<double, 4>{point.x, point.y, r.d.x, r.d.y};
    };
    double a[4][4]{};
    for (unsigned i = 0; i < 4; ++i) {
        std::array<double, 4> u = {.8, -.7, .02, .015};
        const double h = i < 2 ? 1.e-4 : 1.e-6;
        u[i] += h;
        const auto plus = project(u);
        u[i] -= 2 * h;
        const auto minus = project(u);
        for (unsigned j = 0; j < 4; ++j) {
            a[i][j] = (plus[j] - minus[j]) / (2 * h);
        }
    }
    double det = 1.;
    for (unsigned i = 0; i < 4; ++i) {
        for (unsigned j = i + 1; j < 4; ++j)
            if (std::abs(a[j][i]) > std::abs(a[i][i])) {
                std::swap(a[j], a[i]);
                det = -det;
            }
        det *= a[i][i];
        for (unsigned j = i + 1; j < 4; ++j) {
            const auto factor = a[j][i] / a[i][i];
            for (unsigned k = i; k < 4; ++k) {
                a[j][k] -= factor * a[i][k];
            }
        }
    }
    return det;
}

void optics_tests(const std::filesystem::path &dir) {
    psycles::scene::CompoundLens empty;
    check(!empty.valid() && empty.aperture_extent() == 0.f, "empty legacy lens");
    auto incomplete = std::make_shared<Program>();
    incomplete->key.model = Model::physical;
    empty.program = incomplete;
    empty.film_diagonal = .024f;
    empty.effective_focal_length = .05f;
    check(!empty.valid() && empty.aperture_extent() == 0.f, "truncated program");
    incomplete->words.resize(abi::header_size, 1.f);
    incomplete->words[abi::version] = static_cast<float>(layout_version);
    incomplete->words[abi::aperture_extent] = std::numeric_limits<float>::infinity();
    check(!empty.valid() && empty.aperture_extent() == 0.f, "nonfinite opening");
    incomplete->words[abi::aperture_extent] = 8.f;
    check(!empty.valid(), "a header is insufficient to bind a physical train");
    incomplete->key.model = static_cast<Model>(255);
    check(!empty.valid(), "unknown lens model");
    const auto p = read_prescription(dir / "doublet.lensx", 43.27, 2, 12);
    reversible(p);
    near(phase_space_det(p), 1., 3.e-6, "phase-space volume");
    const auto lens = compile(p);
    check(lens.valid() && lens.needs_wavelength() && lens.program->key.coated, "compiled spectral stack");
    check(!lens.program->key.packet_attenuation, "dispersive train must not share the geometric ray");
    constexpr std::size_t prefix = 173;
    std::vector<float> t(prefix, -2.f);
    psycles::render::lenses::append_calibration(lens, t);
    check(t.size() == prefix + lens.program->words.size(),
          "extension table size");
    psycles::scene::CameraModelDesc model;
    model.compound_lens = std::make_shared<psycles::scene::CompoundLens>(lens);
    check(psycles::render::lenses::calibration_bytes(model) == 0u, "inactive camera table");
    model.kind = psycles::scene::CameraModelKind::compound_lens;
    check(psycles::render::lenses::calibration_bytes(model) == (t.size() - prefix) * sizeof(float),
          "planning and upload must agree on the lens storage");
    check(t[prefix - 1] == -2.f &&
              std::equal(lens.program->words.begin(), lens.program->words.end(), t.begin() + prefix),
          "optical offsets are relative to the calibration block");
    auto damaged = std::make_shared<Program>(*lens.program);
    auto replacement = lens;
    replacement.program = damaged;
    damaged->words[abi::first_surface] = 1.e35f;
    check(!replacement.valid(), "unrepresentable surface address");
    *damaged = *lens.program;
    const auto first = unsigned(damaged->words[abi::first_surface]);
    damaged->words[first + abi::incident] = .125f;
    check(!replacement.valid(), "fractional medium index");
    *damaged = *lens.program;
    damaged->words[first + abi::coating] = float(damaged->words.size() - 1);
    check(!replacement.valid(), "truncated film LUT");
    *damaged = *lens.program;
    damaged->words.pop_back();
    check(!replacement.valid(), "last table truncated");
    auto sphere = p;
    sphere.surfaces[0].shape = Shape::sphere;
    sphere.surfaces[0].conic = 0;
    sphere.surfaces[0].polynomial = {};
    auto asphere = sphere;
    asphere.surfaces[0].shape = Shape::asphere;
    for (double x : {-4.5, -1., 0., 2., 4.5}) {
        const Ray r{{0, 0, 0}, unit({x, 0, p.rear_z})};
        const auto a = trace(asphere, r, 550);
        const auto s = trace(sphere, r, 550);
        check(a.valid && s.valid, "sphere equivalence ray");
        near(a.ray.o.x, s.ray.o.x, 1.e-8, "sphere limit position");
        near(a.ray.d.x, s.ray.d.x, 1.e-8, "sphere limit direction");
        near(a.opl, s.opl, 1.e-8, "sphere limit optical length");
    }
    auto tilted = p;
    tilted.surfaces.front().axes = tilt(.3, .7);
    tilted.surfaces.front().vertex.x = .35;
    reversible(tilted);
    const auto phases = read_prescription(dir / "modes.lensx", 36, 2, 18);
    const auto wave = compile(phases);
    check(wave.valid() && wave.program->key.modes.size() == 4 && wave.program->key.wavelength,
          "chromatic Double Zernike registration");
    check(wave.program->words[abi::pupil_reference] == 12 && wave.program->words[abi::iris] == 9,
          "fixed physical pupil under iris adjustment");
    *damaged = *wave.program;
    check(replacement.valid(), "wavefront replacement");
    damaged->key.modes.front().n = 99;
    check(!replacement.valid(), "invalid Cartesian expansion order");
    *damaged = *wave.program;
    damaged->words.pop_back();
    check(!replacement.valid(), "mode table truncated");
    bool failed = false;
    try {
        (void)read_prescription(dir / "invalid.lensx", 36, 2, 18);
    } catch (const std::runtime_error &) {
        failed = true;
    }
    check(failed, "unknown records must be rejected");
}

void moments() {
    for (int n = 0; n <= 8; ++n)
        for (int m = -n; m <= n; m += 2) {
            for (double x : {0., .13, -.71})
                for (double y : {0., .43}) {
                    const auto v = zernike(n, m, x, y);
                    constexpr double h = 1.e-6;
                    near(v.dx, (zernike(n, m, x + h, y).value - zernike(n, m, x - h, y).value) / (2 * h),
                         1.e-6, "analytic dZ/dx");
                    near(v.dy, (zernike(n, m, x, y + h).value - zernike(n, m, x, y - h).value) / (2 * h),
                         1.e-6, "analytic dZ/dy");
                }
        }
    const double x = .24, y = .46;
    near(zernike(4, 0, x, y).value,
         std::sqrt(5.) * (6 * std::pow(x * x + y * y, 2) - 6 * (x * x + y * y) + 1), 1.e-12,
         "RMS spherical");
    near(zernike(3, -1, x, y).value, std::sqrt(8.) * (3 * (x * x + y * y) - 2) * y, 1.e-12, "sine coma");
    const double v = 2000. / 39., f = 50.;
    const auto n = tilt(0, 3).z;
    const double xx[] = {245.330, 0., -504.361}, zz[] = {1572.627, 2115.996, 3233.081};
    for (int i = 0; i < 3; ++i) {
        const V s{8. * (i - 1.), 0., -v};
        const V q = s * (-f / (-dot(n, s) - f));
        near(q.x, xx[i], 1.e-3, "tilt conjugate X");
        near(q.z, zz[i], 1.e-3, "tilt conjugate Z");
    }
    const V infinity{(n.z * v - f) / n.x, 0, -v};
    const auto direction = unit(infinity * (-f) - V{1., 2., 0.} * (-dot(n, infinity) - f));
    near(dot(direction, unit(infinity)), -1., 1.e-12, "finite direction at infinity");
}
} // namespace

int main(int argc, char **argv) {
    try {
        check(argc == 2, "expected fixture directory");
        materials();
        plate(argv[1]);
        optics_tests(argv[1]);
        moments();
        std::cout << "Spectral optics, path mass, etendue, reciprocity, gradients and tilt passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
