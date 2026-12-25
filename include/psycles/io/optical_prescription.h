#pragma once

#include <psycles/render/lenses/prescription.h>

#include <filesystem>

namespace psycles::io {
// Return a calibrated FP64 prescription with no outstanding file dependencies.
[[nodiscard]] render::lenses::optics::Prescription read_prescription(
    const std::filesystem::path &file, double diagonal_mm, double focus_m, double diameter_mm);
} // namespace psycles::io
