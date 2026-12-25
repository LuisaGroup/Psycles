#pragma once

#include <psycles/compiler/graph/values.h>
#include <psycles/scene/shader_graph.h>

#include <string>

namespace psycles::compiler::graph {

// Allocate before visiting linked inputs when the source traversal requires
// a stable node ID. The return value identifies both the output and domain.
[[nodiscard]] TypedOutput make_mix(
    scene::ShaderGraph &graph, scene::SocketType type, std::string label);
[[nodiscard]] TypedOutput make_add(
    scene::ShaderGraph &graph, scene::SocketType type, std::string label);

// For complete branches the compiler owns socket selection and wiring.
// The factor selects B at one and A at zero. Weight propagation runs later.
[[nodiscard]] scene::OutputRef mix(
    scene::ShaderGraph &graph, scene::OutputRef a, scene::OutputRef b,
    const Signal &factor, std::string label = {});
[[nodiscard]] scene::OutputRef add(
    scene::ShaderGraph &graph, scene::OutputRef a, scene::OutputRef b,
    std::string label = {});

} // namespace psycles::compiler::graph
