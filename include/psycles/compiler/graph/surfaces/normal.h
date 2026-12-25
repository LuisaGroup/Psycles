#pragma once

#include <psycles/compiler/graph/values.h>

namespace psycles::compiler::surfaces {

[[nodiscard]] scene::OutputRef reorient_normal(
    graph::ValueBuilder &ops, scene::OutputRef base, scene::OutputRef detail);

[[nodiscard]] scene::OutputRef tangent_normal(
    scene::ShaderGraph &graph, std::string label, scene::OutputRef encoded,
    bool flip_v, std::string attribute = {});

} // namespace psycles::compiler::surfaces
