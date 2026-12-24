#pragma once

#include <array>
#include <cmath>
#include <vector>

namespace psycles::contract {

// All lengths in metres. Surfaces are ordered from film to scene along +Z.
// Signed radii follow conventional object-side optical prescriptions. The
// sphere center is at vertex_z - radius. Radius zero denotes a circular stop.
struct LensSurface {
    float vertex_z{}, radius{}, opening{}, incident_over_exit{};
};

struct CompoundLens {
    std::vector<LensSurface> surfaces;
    float film_diagonal{};
    float effective_focal_length{};
    float pupil_scale{}; // largest axial projection factor onto the rear plane
    // Rotationally symmetric pupil proposals by film radius. Each interval
    // stores a rectangle [left,right] x [bottom,top] for a point on +X.
    static constexpr unsigned ring_count=64u;
    std::array<std::array<float,4>,ring_count> pupil{};

    // Optional per-interface pair of (n_d-1)/(V_d*n_d), ordered from
    // sensor to subject. Zero denotes an achromatic medium. Storing both
    // sides handles cemented glass/glass interfaces without assuming air.
    std::vector<std::array<float,2>> dispersion;

    [[nodiscard]] bool valid() const noexcept {
        if (!dispersion.empty() && dispersion.size()!=surfaces.size()) { return false; }
        for (auto pair:dispersion) {
            for (float k:pair) {
                if (!(k>=0.f && k<1.f)) { return false; }
            }
        }
        const auto positive=[](float x) { return std::isfinite(x)&&x>0.f; };
        if (surfaces.empty()||surfaces.size()>16777215u||!positive(film_diagonal)||
            !positive(effective_focal_length)||!positive(pupil_scale)) { return false; }
        float previous=0.f;
        for (const auto &s:surfaces) {
            if (!positive(s.vertex_z)||s.vertex_z<previous||!std::isfinite(s.radius)||
                !positive(s.opening)||!positive(s.incident_over_exit)||
                (s.radius!=0.f&&std::abs(s.radius)<s.opening)) { return false; }
            previous=s.vertex_z;
        }
        for (const auto &box:pupil) {
            if (!positive(box[1]-box[0])||!positive(box[3]-box[2])) { return false; }
        }
        return true;
    }
};

} // namespace psycles::contract
