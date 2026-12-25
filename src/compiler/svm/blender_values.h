#pragma once

#include "../graph/graph.h"

namespace psycles::compiler::svm {

[[nodiscard]] bool set_blender_value_origin(
    GraphNode &node, scene::BlenderNodeCompatMeta::Origin origin) noexcept;
void inline_blender_socket_value(const ConstantFolder &folder);
void finish_blender_socket_values(LoweredGraph &graph) noexcept;

} // namespace psycles::compiler::svm
