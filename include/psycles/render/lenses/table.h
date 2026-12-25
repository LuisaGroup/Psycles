#pragma once

#include <psycles/scene/compound_lens.h>
#include <psycles/scene/lens.h>
#include <cstddef>
#include <cstdint>

// Relative to the start of a lens calibration block. The caller owns
// the buffer layout, including any preceding sensor data.
namespace psycles::render::lenses {
inline constexpr unsigned lens_header=0u;
inline constexpr unsigned pupil_base=lens_header+4u;
inline constexpr unsigned surface_base=pupil_base+4u*scene::CompoundLens::ring_count;

[[nodiscard]] inline std::size_t calibration_words(const scene::CompoundLens &lens) noexcept {
    if (lens.program) { return lens.program->words.size(); }
    return surface_base + 4u * lens.surfaces.size() + 2u * lens.dispersion.size();
}

[[nodiscard]] inline std::uint64_t calibration_bytes(const scene::CameraModelDesc &model) noexcept {
    if (model.effective_kind() != scene::CameraModelKind::compound_lens || !model.compound_lens) {
        return 0u;
    }
    return sizeof(float) * calibration_words(*model.compound_lens);
}

template<class Container>
void append_calibration(const scene::CompoundLens &lens,Container &table) {
    if (lens.program) {
        table.insert(table.end(), lens.program->words.begin(), lens.program->words.end());
        return;
    }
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
} // namespace psycles::render::lenses
