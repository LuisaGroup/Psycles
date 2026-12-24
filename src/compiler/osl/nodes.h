#pragma once

#include "../graph/graph.h"

#include <memory>
#include <string_view>

namespace psycles::compiler::osl {

[[nodiscard]] std::unique_ptr<svm::GraphNode>
make_graph_node(std::string_view type);

} // namespace psycles::compiler::osl
