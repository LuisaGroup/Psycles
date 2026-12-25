#pragma once

#include <array>
#include <cmath>
#include <memory>
#include <vector>

#include <psycles/scene/optical_program.h>

namespace psycles::scene {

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

    // A calibrated extension replaces the legacy four-word-per-surface table.
    std::shared_ptr<const optics::Program> program;
    [[nodiscard]] bool needs_wavelength() const noexcept {
        return program ? program->key.wavelength : !dispersion.empty();
    }
    [[nodiscard]] float aperture_extent() const noexcept {
        if (!program) { return surfaces.empty() ? 0.f : surfaces.back().opening; }
        if (program->words.size() < optics::abi::header_size) { return 0.f; }
        const float extent = program->words[optics::abi::aperture_extent];
        return std::isfinite(extent) && extent > 0.f ? .001f * extent : 0.f;
    }
    [[nodiscard]] bool valid() const noexcept {
        if (program) {
            return program->valid_layout() &&
                   surfaces.empty() && dispersion.empty() && aperture_extent()>0 &&
                   std::isfinite(film_diagonal) && film_diagonal>0 &&
                   std::isfinite(effective_focal_length) && effective_focal_length>0;
        }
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

} // namespace psycles::scene
