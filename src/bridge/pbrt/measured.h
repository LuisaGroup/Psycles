#pragma once

#include <filesystem>
#include <vector>

namespace psycles::adapter::pbrt::detail {

// Decode an RGL tensor into the shared measured BRDF representation.
[[nodiscard]] std::vector<float> read_measured(const std::filesystem::path &path);

} // namespace psycles::adapter::pbrt::detail
