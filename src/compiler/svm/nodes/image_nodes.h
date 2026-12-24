#pragma once

#include "../../graph/graph.h"

#include <memory>
#include <string_view>

namespace psycles::compiler::cycles_svm {

[[nodiscard]] std::unique_ptr<GraphNode>
make_image_graph_node(std::string_view type);

} // namespace psycles::compiler::cycles_svm
