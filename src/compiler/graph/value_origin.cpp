#include "value_origin.h"
#include "constant_fold.h"

#include <psycles/compiler/graph/core_nodes.h>

namespace psycles::compiler::svm {

bool set_value_origin(GraphNode &node, scene::ValueOrigin origin) noexcept {
  using Origin = scene::ValueOrigin;
  switch (origin) {
    case Origin::authored:
      break;
    case Origin::input_value:
      if (node.type != node_type::constant_color && node.type != node_type::constant_float) {
        return false;
      }
      break;
    case Origin::implicit_conversion:
      if (node.shader_node_type() != NODE_CONVERT ||
          node.inputs.size() != 1u || node.outputs.size() != 1u) {
        return false;
      }
      break;
    default:
      return false;
  }
  node.origin = origin;
  return true;
}

void inline_socket_value(const ConstantFolder &folder) {
  auto *node = folder.node;
  using Origin = scene::ValueOrigin;
  if (node->origin == Origin::input_value) {
    node->constant_fold(folder);
  } else if (node->origin == Origin::implicit_conversion &&
             node->inputs.front().link != nullptr) {
    // Original ShaderNodesInliner::handle_implicit_conversion forwards the
    // actual LinkedSocketValue even through differently typed group sockets.
    // Retain typed projection edges during primitive propagation: eagerly
    // rebuilding a Cycles Convert here would reintroduce the erased boundary.
    auto *source = node->inputs.front().link;
    while (source->forwarded_value != nullptr) { source = source->forwarded_value; }
    folder.output->forwarded_value = source;
  } else {
    node->inline_blender_constant_fold(folder);
  }
}

void finish_socket_values(LoweredGraph &graph) noexcept {
  // All links now have native Cycles types. Source-only metadata must not
  // enter deduplication, bump clones, node compilation or the interpreter.
  for (const auto &node : graph.nodes()) {
    node->origin = scene::ValueOrigin::authored;
    for (auto &output : node->outputs) { output.forwarded_value = nullptr; }
  }
}

} // namespace psycles::compiler::svm
