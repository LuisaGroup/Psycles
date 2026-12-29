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

// Calibrated OpenCV / equidistant table layout:
//   [0]=width, [1]=height, [2]=fx, [3]=fy, [4]=cx, [5]=cy, [6..]=distortion
inline constexpr unsigned opencv_pinhole_words = 14u;
inline constexpr unsigned equidistant_words = 10u;

[[nodiscard]] inline std::size_t calibration_words(const scene::CompoundLens &lens) noexcept {
    if (lens.program) { return lens.program->words.size(); }
    return surface_base + 4u * lens.surfaces.size() + 2u * lens.dispersion.size();
}

[[nodiscard]] inline std::size_t calibration_words(const scene::CameraModelDesc &model) noexcept {
    switch (model.effective_kind()) {
        case scene::CameraModelKind::compound_lens:
            return model.compound_lens ? calibration_words(*model.compound_lens) : 0u;
        case scene::CameraModelKind::opencv_pinhole:
            return model.opencv_pinhole.valid() ? opencv_pinhole_words : 0u;
        case scene::CameraModelKind::equidistant:
            return model.equidistant.valid() ? equidistant_words : 0u;
        case scene::CameraModelKind::standard:
        case scene::CameraModelKind::classic_3de:
            return 0u;
    }
    return 0u;
}

[[nodiscard]] inline std::uint64_t calibration_bytes(const scene::CameraModelDesc &model) noexcept {
    return sizeof(float) * calibration_words(model);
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

template<class Container>
void append_calibration(const scene::OpenCvPinholeCoefficients &c, Container &table) {
    table.emplace_back(static_cast<float>(c.width));
    table.emplace_back(static_cast<float>(c.height));
    table.emplace_back(c.fx);
    table.emplace_back(c.fy);
    table.emplace_back(c.cx);
    table.emplace_back(c.cy);
    for (const float d : c.distortion) { table.emplace_back(d); }
}

template<class Container>
void append_calibration(const scene::EquidistantCoefficients &c, Container &table) {
    table.emplace_back(static_cast<float>(c.width));
    table.emplace_back(static_cast<float>(c.height));
    table.emplace_back(c.fx);
    table.emplace_back(c.fy);
    table.emplace_back(c.cx);
    table.emplace_back(c.cy);
    for (const float d : c.distortion) { table.emplace_back(d); }
}

template<class Container>
void append_calibration(const scene::CameraModelDesc &model, Container &table) {
    switch (model.effective_kind()) {
        case scene::CameraModelKind::compound_lens:
            if (model.compound_lens) { append_calibration(*model.compound_lens, table); }
            break;
        case scene::CameraModelKind::opencv_pinhole:
            if (model.opencv_pinhole.valid()) { append_calibration(model.opencv_pinhole, table); }
            break;
        case scene::CameraModelKind::equidistant:
            if (model.equidistant.valid()) { append_calibration(model.equidistant, table); }
            break;
        case scene::CameraModelKind::standard:
        case scene::CameraModelKind::classic_3de:
            break;
    }
}
} // namespace psycles::render::lenses
