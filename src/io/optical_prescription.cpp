#include <psycles/io/optical_prescription.h>
#include <psycles/io/lens_prescription.h>
#include <psycles/render/lenses/fit.h>

#include <bit>
#include <string>
#include <string_view>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <locale>
#include <map>
#include <numbers>
#include <set>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace psycles::io {
using namespace render::lenses::optics;
namespace {

void ensure(bool condition, const std::string &message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename... T> void read(std::istream &in, T &...values) {
    ensure(bool((in >> ... >> values)), "missing or invalid optical parameter");
    const auto finite = [](const auto &x) {
        if constexpr (std::is_arithmetic_v<std::decay_t<decltype(x)>>) {
            return std::isfinite(x);
        } else {
            return true;
        }
    };
    ensure((finite(values) && ...), "non-finite optical parameter");
}
Samples samples(std::istream &in) {
    int n = 0;
    read(in, n);
    ensure(n >= 2 && n <= 65536, "invalid sample count");
    Samples table;
    for (int i = 0; i < n; ++i) {
        double nm{}, v{};
        read(in, nm, v);
        ensure(nm > 0 && v >= 0 && (i == 0 || nm > table.back().first),
               "expected increasing wavelengths with nonnegative data");
        table.emplace_back(nm, v);
    }
    ensure(table.front().first <= abi::lambda_min && table.back().first >= abi::lambda_max,
           "optical tables must span 360 to 830 nm");
    return table;
}

Glass glass(std::istream &in) {
    std::string law;
    read(in, law);
    Glass g;
    if (law == "constant") {
        read(in, g.nd);
    } else if (law == "abbe") {
        g.law = Glass::Law::abbe;
        read(in, g.nd, g.vd);
        ensure(g.vd > 0 && g.nd > 1, "invalid nd or Vd");
    } else if (law == "sellmeier") {
        g.law = Glass::Law::sellmeier;
        for (size_t j = 0; j < 6; j += 2) {
            read(in, g.coefficients[j], g.coefficients[j + 1]);
            const double pole = g.coefficients[j + 1];
            ensure(pole < .36 * .36 || pole > .83 * .83, "Sellmeier pole in the sampled band");
        }
    } else if (law == "sampled") {
        g.law = Glass::Law::tabulated;
        g.spectrum = samples(in);
        for (const auto &[nm, v] : g.spectrum) {
            ensure(v > 0 && v <= 8, "refractive index outside (0,8]");
        }
    } else {
        throw std::runtime_error("unknown glass law " + law);
    }
    for (unsigned i = abi::lambda_min; i <= abi::lambda_max; ++i) {
        const double n = g.index(i);
        ensure(n > 0 && n <= 8, "invalid glass in sampled band");
    }
    return g;
}

uint64_t little(std::istream &stream) {
    unsigned char bytes[8]{};
    stream.read(reinterpret_cast<char *>(bytes), 8);
    uint64_t value = 0;
    for (int k = 7; k >= 0; --k) {
        value = (value << 8u) | bytes[k];
    }
    return value;
}

std::vector<float> read_fit(const Prescription &p, const std::filesystem::path &path) {
    using namespace fitted;
    static_assert(sizeof(double) == 8 && sizeof(float) == 4);
    if (p.posed || p.blades || p.fixed || p.transport != Transport::direct) {
        throw std::runtime_error("fit v2 requires a direct, unposed compound lens with a circular iris");
    }
    unsigned n = 0;
    double diameter = 0;
    for (const auto &s : p.surfaces) {
        if (s.shape == Shape::stop) {
            ++n;
            diameter = 2 * s.open;
        }
    }
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot read fitted pupil " + path.string());
    }
    char magic[8];
    if (!file.read(magic, sizeof(magic)) || std::string_view(magic, 8) != "PSYFIT02" ||
        little(file) != p.source_key) {
        throw std::runtime_error("fitted optics version or source prescription mismatch");
    }
    const double film = std::bit_cast<double>(little(file));
    const double iris = std::bit_cast<double>(little(file));
    const double lo = std::bit_cast<double>(little(file));
    const double hi = std::bit_cast<double>(little(file));
    const double diopters = 1000. / p.focus;
    if (n != 1 || !(std::abs(film - p.diagonal) < 2.e-5 && std::abs(iris - diameter) < 1.e-5)) {
        throw std::runtime_error("recalibrate for this gate and aperture");
    }
    if (!(std::isfinite(hi) && lo > 0 && hi > lo && lo - 1.e-7 <= diopters && diopters <= hi + 1.e-7)) {
        throw std::runtime_error("focus is outside the calibrated range");
    }
    const double f = std::clamp((diopters - lo) / (hi - lo), 0., 1.) * (focuses - 1);
    std::vector<double> table(plane, 0.);
    std::vector<float> tmp(plane);
    for (unsigned i = 0; i < focuses; ++i) {
        if (!file.read(reinterpret_cast<char *>(tmp.data()), std::streamsize(plane * sizeof(float)))) {
            throw std::runtime_error("truncated optical fit");
        }
        double weight = 1.;
        for (unsigned j = 0; j < focuses; ++j) {
            if (i != j) {
                weight *= (f - j) / (double(i) - j);
            }
        }
        for (unsigned k = 0; k < plane; ++k) {
            float v = tmp[k];
            if constexpr (std::endian::native == std::endian::big) {
                const auto u = std::bit_cast<uint32_t>(v);
                v = std::bit_cast<float>((u >> 24u) | ((u >> 8u) & 0xff00u) | ((u << 8u) & 0xff0000u) |
                                         (u << 24u));
            }
            if (!std::isfinite(v) || std::abs(v) > 1.e6f) {
                throw std::runtime_error("invalid fitted coefficient");
            }
            table[k] += weight * v;
        }
    }
    if (file.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("optical fit has trailing data");
    }
    for (unsigned k = 0; k < plane; k += stride) {
        if (table[k + 2] <= 0) {
            throw std::runtime_error("invalid fitted pupil reference");
        }
        for (unsigned j = 0; j < spokes; ++j) {
            const double edge = table[k + 3 + j];
            if (!(edge > 0 && edge < 2.5)) {
                throw std::runtime_error("fitted boundary out of range");
            }
        }
    }
    return {table.begin(), table.end()};
}

std::filesystem::path calibration_name(std::istream &in) {
    std::string name;
    read(in, name);
    return std::filesystem::path(std::u8string(name.begin(), name.end()));
}

struct Parser {
    Prescription p;
    std::filesystem::path fit_file;
    std::map<std::string, unsigned> glasses{{"air", 0}}, films{{"-", 0}};
    std::set<std::string> once;
    bool header{};
    std::vector<Group> poses;
    Group group;
    double diameter{};

    void unique(const std::string &name) { ensure(once.insert(name).second, "duplicate " + name); }
    unsigned resolve(const std::string &name, bool coating = false) const {
        const auto &names = coating ? films : glasses;
        const auto it = names.find(name);
        ensure(it != names.end(), "undefined optical material " + name);
        return it->second;
    }
    void surface(const std::string &key, std::istream &in) {
        Surface s;
        read(in, s.vertex.z);
        s.from = p.surfaces.empty() ? 0 : p.surfaces.back().to;
        ensure(p.surfaces.empty() || s.vertex.z > p.surfaces.back().vertex.z,
               "specify increasing vertex z from sensor to scene");
        double width{};
        if (key == "stop") {
            s.shape = Shape::stop;
            s.to = s.from;
            read(in, width);
            width = std::min(width, diameter);
        } else {
            s.shape = key == "plane" ? Shape::plane : key == "sphere" ? Shape::sphere : Shape::asphere;
            if (s.shape != Shape::plane) {
                read(in, s.radius);
            }
            std::string after, coat;
            read(in, width, after, coat);
            s.to = resolve(after);
            s.film = resolve(coat, true);
        }
        ensure(width > 0 && width < 1.e6, "invalid clear diameter");
        s.open = .5 * width;
        if (s.shape == Shape::asphere) {
            read(in, s.conic);
            double scale = s.open * s.open;
            for (auto &v : s.polynomial) {
                read(in, v);
                scale *= s.open * s.open;
                v *= scale;
                s.bound += std::abs(v);
            }
        }
        if (s.shape == Shape::sphere) {
            ensure(s.radius != 0, "use plane for zero curvature");
        }
        if (s.radius != 0) {
            const auto q = 1. - (1. + s.conic) * std::pow(s.open / s.radius, 2);
            ensure(q > 1.e-8, "sag undefined over the clear aperture");
            s.bound += s.open * s.open / (std::abs(s.radius) * (1. + std::sqrt(q)));
        }
        ensure(std::isfinite(s.bound), "unbounded optical surface");
        poses.push_back(group);
        p.surfaces.push_back(s);
    }

    void line(std::string k, std::istream &in) {
        if (!header) {
            std::string model;
            int v{};
            read(in, v, model);
            ensure(k == "psycles-optics" && v == 1, "expected psycles-optics 1 header");
            if (model == "physical") {
                p.model = Model::physical;
            } else if (model == "wavefront") {
                p.model = Model::wavefront;
                p.transport = Transport::geometric;
            } else if (model == "fitted") {
                p.model = Model::fitted;
            } else {
                throw std::runtime_error("unknown optical model " + model);
            }
            header = true;
            return;
        }
        const bool artist = p.model == Model::wavefront;
        if (k == "pose") {
            unique(k);
            read(in, p.shift.x, p.shift.y, p.tilt_deg.x, p.tilt_deg.y);
            ensure(std::abs(p.tilt_deg.x) < 80 && std::abs(p.tilt_deg.y) < 80, "invalid tilt");
            p.posed = p.posed || p.shift.x != 0 || p.shift.y != 0 || p.tilt_deg.x != 0 || p.tilt_deg.y != 0;
        } else if (k == "blades") {
            unique(k);
            read(in, p.blades, p.angle);
            ensure(p.blades >= 3 && p.blades <= 128, "expected 3 to 128 blades");
            p.angle *= std::numbers::pi / 180.;
        } else if (k == "thin" && artist) {
            unique(k);
            double aperture{}, ref{};
            read(in, p.focal, aperture, ref);
            p.pupil = std::min(diameter, aperture) * .5;
            p.pupil_reference = ref * .5;
        } else if (k == "projection" && artist) {
            unique(k);
            read(in, p.radial1, p.radial2);
        } else if (k == "traversal" && p.model == Model::physical) {
            unique(k);
            std::string control;
            read(in, control);
            ensure(control == "loop" || control == "unrolled", "traversal must be loop or unrolled");
            p.unrolled = control == "unrolled";
        } else if (k == "residual" && p.model == Model::physical) {
            unique(k);
            double width{};
            read(in, p.phase_plane, width);
            ensure(p.phase_plane > 0 && width > 0 && width < 1.e6,
                   "invalid residual clearance or diameter");
            p.pupil_reference = .5 * width;
        } else if (k == "wavelength" && p.model != Model::fitted) {
            unique(k);
            read(in, p.reference_nm);
        } else if (k == "mode" && p.model != Model::fitted) {
            Aberration a;
            auto &m = a.mode;
            auto &[x, y, z, f] = a.opd;
            read(in, m.n, m.m, m.field_n, m.field_m, x, y, z, f);
            ensure(m.valid(),
                   "invalid Zernike radial or azimuthal order");
            ensure(artist || m.field_n == 0, "an air-side phase plate requires field-independent OPD");
            m.chromatic = y != 0 || z != 0;
            p.aberrations.push_back(a);
        } else if (k == "glass" && !artist) {
            std::string name;
            read(in, name);
            ensure(glasses.emplace(name, unsigned(p.media.size())).second, "duplicate glass");
            p.media.push_back(glass(in));
        } else if (k == "extinction" && !artist) {
            std::string name;
            read(in, name);
            const auto id = resolve(name);
            ensure(id != 0 && p.media[id].attenuation.empty(), "duplicate extinction or ambient");
            p.media[id].attenuation = samples(in);
        } else if (k == "coating" && !artist) {
            std::string name;
            int count{};
            read(in, name, count);
            ensure(films.emplace(name, unsigned(p.coatings.size())).second, "duplicate coating");
            ensure(count > 0 && count <= 128, "invalid layer count");
            Layers coating;
            for (int j = 0; j < count; ++j) {
                Film layer;
                read(in, layer.eta, layer.k, layer.thickness_nm);
                ensure(layer.eta > 0 && layer.k >= 0 && layer.thickness_nm > 0,
                       "film requires n>0, k>=0, and positive thickness");
                coating.push_back(layer);
            }
            p.coatings.push_back(std::move(coating));
        } else if (k == "transport" && !artist) {
            unique(k);
            std::string mode;
            read(in, mode);
            if (mode == "geometric") {
                p.transport = Transport::geometric;
            } else if (mode == "direct") {
                p.transport = Transport::direct;
            } else {
                ensure(p.model == Model::physical && (mode == "ghosts" || mode == "combined"),
                       "invalid transport for optical model");
                p.transport = mode == "ghosts" ? Transport::ghosts : Transport::combined;
                read(in, p.turns);
                ensure(p.turns == 2 || p.turns == 4, "choose two or four internal reflections");
                if (mode == "combined") {
                    read(in, p.ghost_fraction);
                    ensure(p.ghost_fraction > 0 && p.ghost_fraction < 1, "invalid ghost probability");
                }
            }
        } else if (k == "fixed" && !artist) {
            unique(k);
            p.fixed = true;
        } else if (k == "nominal_focal" && !artist) {
            unique(k);
            read(in, p.focal);
            ensure(p.focal > 0, "expected a positive focal length");
        } else if (k == "group" && !artist) {
            double x{}, y{};
            read(in, group.pivot, group.x, group.y, x, y);
            group.axes = tilt(x, y);
            p.posed = true;
        } else if ((k == "fit" && p.model == Model::fitted) ||
                   (k == "proposal" && p.model == Model::physical)) {
            unique(k);
            fit_file = calibration_name(in);
        } else if ((k == "stop" || k == "plane" || k == "sphere" || k == "asphere") && !artist) {
            surface(k, in);
        } else {
            throw std::runtime_error("unsupported optical field " + k);
        }
    }
};

} // namespace

std::vector<std::filesystem::path> lens_dependencies(const std::filesystem::path &file) {
    std::vector<std::filesystem::path> dependencies;
    if (file.extension() != ".lensx") { return dependencies; }
    std::ifstream stream(file);
    ensure(stream.good(), "cannot open lens prescription " + file.string());
    std::string line;
    while (std::getline(stream, line)) {
        std::istringstream in(line.substr(0, line.find('#')));
        in.imbue(std::locale::classic());
        std::string tag;
        if (in >> tag && (tag == "fit" || tag == "proposal")) {
            dependencies.push_back((file.parent_path() / calibration_name(in)).lexically_normal());
        }
    }
    ensure(!stream.bad(), "cannot read lens dependencies");
    return dependencies;
}

Prescription read_prescription(const std::filesystem::path &file, double diagonal, double focus_m,
                               double diameter_mm) {
    ensure(diagonal > 0 && std::isfinite(diagonal) && focus_m > 0 && std::isfinite(focus_m) &&
               diameter_mm > 0 && std::isfinite(diameter_mm),
           "invalid film, focus, or iris");
    std::ifstream stream(file);
    ensure(stream.good(), "cannot open lens prescription " + file.string());
    Parser reader;
    reader.p.diagonal = diagonal;
    reader.p.focus = focus_m * 1000.;
    reader.diameter = diameter_mm;
    std::string line;
    unsigned row = 0;
    while (std::getline(stream, line)) {
        ++row;
        const auto loc = line.find('#');
        if (loc != std::string::npos) {
            line.resize(loc);
        }
        std::istringstream in(line);
        in.imbue(std::locale::classic());
        std::string name;
        if (!(in >> name)) {
            continue;
        }
        try {
            // Only optical prescription data affect the fit. Traversal and
            // proposal strategies are part of the JIT specialization.
            if (name != "psycles-optics" && name != "fit" && name != "proposal" && name != "traversal") {
                const auto a = line.find_first_not_of(" \t\r\n");
                const auto b = line.find_last_not_of(" \t\r\n");
                for (char c : line.substr(a, b - a + 1) + "\n") {
                    reader.p.source_key ^= static_cast<unsigned char>(c);
                    reader.p.source_key *= 1099511628211ull;
                }
            }
            reader.line(name, in);
            std::string unexpected;
            ensure(!(in >> unexpected), "unexpected parameter");
        } catch (const std::runtime_error &e) {
            throw std::runtime_error(file.string() + " line " + std::to_string(row) + ": " + e.what());
        }
    }
    ensure(reader.header && !stream.bad(), "unreadable or empty optical program");
    auto &p = reader.p;
    if (p.model == Model::physical) {
        ensure((p.phase_plane > 0) == !p.aberrations.empty(),
               "residual requires both a plate and OPD modes");
        ensure(!reader.once.contains("wavelength") || p.phase_plane > 0, "wavelength requires OPD modes");
        ensure(!p.unrolled || (p.transport == Transport::direct || p.transport == Transport::geometric),
               "use loop traversal for variable reflection paths");
    }
    if (p.model == Model::fitted || reader.once.contains("proposal")) {
        ensure(!reader.fit_file.empty() && p.phase_plane == 0, "missing fit data or unsupported residual in fit");
    }
    if (p.model != Model::wavefront && (p.blades || diameter_mm < 1.e6)) {
        ensure(std::any_of(p.surfaces.begin(), p.surfaces.end(),
                           [](auto &s) { return s.shape == Shape::stop; }),
               "iris control requested for a lens without an aperture stop");
    }
    register_prescription(p, reader.poses);
    if (!reader.fit_file.empty()) {
        p.fit = read_fit(p, file.parent_path() / reader.fit_file);
    }
    return std::move(p);
}
} // namespace psycles::io
