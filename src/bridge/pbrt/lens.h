#pragma once

#include <psycles/io/lens_prescription.h>

namespace psycles::adapter::pbrt::detail {
[[nodiscard]] inline contract::CompoundLens load_lens(
    const std::filesystem::path &file, float diagonal_mm, float focus_m, float stop_mm) {
    return io::load_pbrt_lens(file, diagonal_mm, focus_m, stop_mm);
}
} // namespace psycles::adapter::pbrt::detail
