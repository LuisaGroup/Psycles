/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "graph.h"

namespace psycles::compiler::svm {

ClosureBudget GraphNode::closure_budget() const noexcept {
  const auto type = get_closure_type();
  if (type == CLOSURE_NONE_ID) {
    return {};
  }
  if (CLOSURE_IS_VOLUME(type)) {
    // Cycles MAX_VOLUME_STACK_SIZE, independent of the active stack depth.
    return {.total = 32u, .surface = 0u};
  }
  std::uint32_t slots = 1u;
  if (CLOSURE_IS_BSSRDF(type)) {
    slots = 3u;
  } else if (CLOSURE_IS_PRINCIPLED(type)) {
    slots = 12u;
  } else if (CLOSURE_IS_BSDF_MULTISCATTER(type) || CLOSURE_IS_SCATTERING(type) ||
             type == CLOSURE_BSDF_PHYSICAL_CONDUCTOR ||
             type == CLOSURE_BSDF_F82_CONDUCTOR ||
             type == CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID ||
             type == CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID ||
             type == CLOSURE_BSDF_HAIR_CHIANG_ID ||
             type == CLOSURE_BSDF_HAIR_HUANG_ID) {
    slots = 2u;
  }
  return {.total = slots, .surface = slots};
}

ClosureBudget LoweredGraph::closure_budget() const noexcept {
  // Count each finalized graph node once, regardless of its number of users.
  ClosureBudget result;
  for (const auto &node : _nodes) {
    const auto slots = node->closure_budget();
    result.total += slots.total;
    result.surface += slots.surface;
  }
  return result;
}

} // namespace psycles::compiler::svm
