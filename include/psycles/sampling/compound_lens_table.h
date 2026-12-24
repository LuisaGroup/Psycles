#pragma once

#include <psycles/contract/compound_lens.h>
#include <psycles/sampling/pixel_filter.h>

// Camera sampling table. The first 1024 floats are the existing filter CDF.
// A compound lens appends a header, pupil boxes and a surface array. These
// entries are consumed by the camera kernel and the VT preflight kernel.
namespace psycles::sampling::lens {
inline constexpr unsigned lens_header=static_cast<unsigned>(pixel_filter_table_size);
inline constexpr unsigned pupil_base=lens_header+4u;
inline constexpr unsigned surface_base=pupil_base+4u*contract::CompoundLens::ring_count;

template<class Container>
void append_calibration(const contract::CompoundLens &lens,Container &table) {
    table.reserve(surface_base+4u*lens.surfaces.size()+2u*lens.dispersion.size());
    table.emplace_back(static_cast<float>(lens.surfaces.size()));
    table.emplace_back(lens.film_diagonal);
    table.emplace_back(lens.pupil_scale);
    table.emplace_back(0.f);
    for (const auto &box:lens.pupil) {
        for (const float x:box) { table.emplace_back(x); }
    }
    for (const auto &s:lens.surfaces) {
        table.emplace_back(s.vertex_z);
        table.emplace_back(s.radius);
        table.emplace_back(s.opening);
        table.emplace_back(s.incident_over_exit);
    }
    for (const auto &pair:lens.dispersion) {
        table.emplace_back(pair[0]);
        table.emplace_back(pair[1]);
    }
}
} // namespace psycles::sampling::lens
