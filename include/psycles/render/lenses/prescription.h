#pragma once

#include <psycles/render/lenses/transfer.h>
#include <psycles/scene/optical_program.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace psycles::render::lenses::optics {
using scene::optics::layout_version;
using scene::optics::Mode;
using scene::optics::Model;
using scene::optics::Program;
using scene::optics::Shape;
using scene::optics::Specialization;
using scene::optics::Transport;
namespace abi = scene::optics::abi;

struct V {
    double x{}, y{}, z{};
    [[nodiscard]] V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
    [[nodiscard]] V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
    [[nodiscard]] V operator*(double s) const { return {x * s, y * s, z * s}; }
};
[[nodiscard]] inline double dot(V a, V b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
[[nodiscard]] inline V unit(V a) {
    return a * (1. / std::sqrt(dot(a, a)));
}
struct Frame {
    V x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1};
    [[nodiscard]] V apply(V p) const { return x * p.x + y * p.y + z * p.z; }
    [[nodiscard]] V inverse(V p) const { return {dot(p, x), dot(p, y), dot(p, z)}; }
    [[nodiscard]] Frame apply(Frame p) const { return {apply(p.x), apply(p.y), apply(p.z)}; }
};
[[nodiscard]] Frame tilt(double x_deg, double y_deg);

struct Surface {
    Shape shape{};
    V vertex{};
    Frame axes{};
    double open{}, radius{}, conic{}, bound{};
    // Signed additions to the sag at the nominal aperture radius, in mm.
    std::array<double, 5> polynomial{};
    unsigned from{}, to{}, film{};
};
struct Aberration {
    Mode mode{};
    // OPD coefficients in nm, c0 + c1*q + c2*q^2 + cf*(1/focus_m).
    // q is (reference wavelength / wavelength)^2 - 1.
    std::array<double, 4> opd{};
};
struct Group {
    double pivot{}, x{}, y{};
    Frame axes;
};

struct Prescription {
    Model model{Model::physical};
    Transport transport{Transport::direct};
    std::vector<Glass> media{Glass{}};
    std::vector<Layers> coatings{Layers{}};
    std::vector<Surface> surfaces;
    std::vector<Aberration> aberrations;
    V shift{}, tilt_deg{};
    bool posed{}, fixed{}, unrolled{};
    // Axial position of an optional reciprocal phase plate in ambient air.
    double phase_plane{};
    double diagonal{}, focus{}, focal{}, rear_z{}, pupil{}, pupil_reference{};
    unsigned blades{}, turns{2};
    double angle{}, radial1{}, radial2{}, reference_nm{line_d}, ghost_fraction{.125};
    // Focus-interpolated coefficients, supplied by the IO layer.
    std::vector<float> fit;
    uint64_t source_key{14695981039346656037ull};
};

// Register object-side poses once on the nominal sensor-to-scene prescription.
void register_prescription(Prescription &, std::span<const Group>);
} // namespace psycles::render::lenses::optics
