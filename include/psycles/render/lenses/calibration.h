#pragma once

#include <psycles/scene/compound_lens.h>
#include <psycles/render/lenses/compound.h>

#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

namespace psycles::render::lenses {

// Lens design in object-to-sensor order. Spacing is the distance from the
// surface vertex to the next vertex toward the sensor. All lengths in metres.
struct Prescription {
    float radius, spacing, index, diameter;
};

template<class T>
struct ScalarOps {
    using Float=T;
    using Bool=bool;
    static T choose(T f,T t,bool b) noexcept { return b?t:f; }
    static T root(T x) noexcept { return std::sqrt(x); }
    static T nonnegative(T x) noexcept { return std::max(x,T(0)); }
    static T absolute(T x) noexcept { return std::abs(x); }
};

template<class Ops>
[[nodiscard]] Ray<Ops> transmit(const scene::CompoundLens &lens, Ray<Ops> ray, bool reverse=false) noexcept {
    const auto n=lens.surfaces.size();
    for (size_t i=0;i<n && ray.valid;++i) {
        const auto &s=lens.surfaces[reverse?n-1-i:i];
        ray=step<Ops>(ray,s.vertex_z,s.radius,s.opening,reverse?1.f/s.incident_over_exit:s.incident_over_exit);
    }
    return ray;
}

[[nodiscard]] scene::CompoundLens calibrate(
    const std::vector<Prescription> &elements,float diagonal,float focus,float stop_diameter,
    std::span<const float> abbe_numbers={});

} // namespace psycles::render::lenses
