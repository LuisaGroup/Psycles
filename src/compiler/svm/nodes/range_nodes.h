#pragma once

#include "../../graph/graph.h"

namespace psycles::compiler::svm {
[[nodiscard]] std::unique_ptr<GraphNode>
make_range_graph_node(std::string_view type);
} // namespace psycles::compiler::svm
