/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "../../graph/graph.h"

#include <memory>
#include <string_view>

namespace psycles::compiler::svm {

[[nodiscard]] std::unique_ptr<GraphNode>
make_procedural_texture_graph_node(std::string_view type);

} // namespace psycles::compiler::svm
