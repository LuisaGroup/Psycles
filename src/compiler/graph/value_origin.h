#pragma once

#include "graph.h"

namespace psycles::compiler::svm {

[[nodiscard]] bool set_value_origin(
    GraphNode &node, scene::ValueOrigin origin) noexcept;
void inline_socket_value(const ConstantFolder &folder);
void finish_socket_values(LoweredGraph &graph) noexcept;

} // namespace psycles::compiler::svm
