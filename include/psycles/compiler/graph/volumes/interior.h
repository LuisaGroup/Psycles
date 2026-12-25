#pragma once

#include <psycles/scene/shader_graph.h>

#include <optional>
#include <string>

namespace psycles::compiler::volumes {

// Both transmission and scattering refer to one reference distance.
// The inverse distance is in 1/m. A clear medium needs no volume root.
[[nodiscard]] std::optional<scene::OutputRef> interior(
    scene::ShaderGraph &graph, std::string label, Vec3f transmission,
    Vec3f scatter, float anisotropy, float inverse_depth);

} // namespace psycles::compiler::volumes
