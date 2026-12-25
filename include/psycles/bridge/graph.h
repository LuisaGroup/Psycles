#pragma once

#include <psycles/compiler/graph/shader_frontend.h>

namespace psycles::adapter {

// Each caller owns its registrations. Constructing the compiler alone never
// loads a format adapter or registers a global plugin.
[[nodiscard]] compiler::ShaderFrontendRegistry make_graph_registry();

} // namespace psycles::adapter
