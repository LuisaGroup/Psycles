#pragma once

#include <psycles/render/lenses/paths.h>
#include <psycles/render/lenses/prescription.h>
#include <complex>

namespace psycles::render::lenses::optics {
struct Ray {
    V o{}, d{0, 0, 1};
};
struct Result {
    Ray ray;
    double power{1}, opl{};
    std::complex<double> s{1}, p{1};
    bool valid{};
};

// FP64 reference from arbitrary rays in the mm camera frame. Reverse traces
// enter from the object. For the reverse of a ghost, reverse its index list.
[[nodiscard]] Result trace(const Prescription &, Ray, double nm, Path = {}, bool reverse = false,
                           bool geometry_only = false);
} // namespace psycles::render::lenses::optics
