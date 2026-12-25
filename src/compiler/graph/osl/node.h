#pragma once

#include "../graph.h"

#include <memory>
#include <string_view>
#include <vector>

namespace psycles::compiler::osl {

void project_sockets(const scene::ShaderNode &source,
                     std::vector<svm::GraphInput> &inputs,
                     std::vector<svm::GraphOutput> &outputs);

[[nodiscard]] std::unique_ptr<svm::GraphNode>
make_graph_node(std::string_view type);

} // namespace psycles::compiler::osl
