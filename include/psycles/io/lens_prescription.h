#pragma once

#include <psycles/scene/compound_lens.h>

#include <filesystem>
#include <span>
#include <vector>

namespace psycles::io {
[[nodiscard]] scene::CompoundLens load_pbrt_lens(const std::filesystem::path &file,float diagonal_mm,
                                                       float focus_m,float stop_mm,
                                                       std::span<const float> abbe_numbers={});

// Collect external calibration data without evaluating the optics. Paths
// in a prescription are relative to that file, independent of the scene root.
[[nodiscard]] std::vector<std::filesystem::path>
lens_dependencies(const std::filesystem::path &file);

// Accept the original PBRT prescription and the versioned .lensx format.
[[nodiscard]] scene::CompoundLens load_lens_prescription(
    const std::filesystem::path &file, float diagonal_mm, float focus_m, float stop_mm,
    std::span<const float> abbe_numbers = {});
} // namespace psycles::io
