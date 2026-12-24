#pragma once

#include <psycles/scene/compound_lens.h>

#include <filesystem>
#include <span>

namespace psycles::io {
[[nodiscard]] contract::CompoundLens load_pbrt_lens(const std::filesystem::path &file,float diagonal_mm,
                                                       float focus_m,float stop_mm,
                                                       std::span<const float> abbe_numbers={});
} // namespace psycles::io
