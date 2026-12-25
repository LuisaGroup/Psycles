#pragma once

#include <psycles/compiler/graph/builders/emission.h>
#include <psycles/scene/shader_graph.h>

#include <string>
#include <string_view>

namespace psycles::compiler::builders {

[[nodiscard]] scene::OutputRef uv_coordinates(
    scene::ShaderGraph &graph, std::string_view uv_map_name);

[[nodiscard]] scene::OutputRef image_color(
    scene::ShaderGraph &graph, std::string_view name, scene::ImageId image,
    const scene::OutputRef &uv, bool is_srgb);

[[nodiscard]] scene::OutputRef environment_color(
    scene::ShaderGraph &graph, const BackgroundMaterialParams &params,
    const std::string &prefix);

} // namespace psycles::compiler::builders
