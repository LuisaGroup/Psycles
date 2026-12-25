#pragma once

#include <psycles/compiler/graph/values.h>

#include <functional>
#include <optional>
#include <string_view>
#include <vector>

namespace psycles::compiler::surfaces {

// Resolve inputs only when the corresponding layer is present. The graph
// can grow while an adapter binds a socket, so retain node IDs by value.
using BindInput = std::function<void(scene::NodeId, std::string_view)>;

// A value on the threshold is covered. A deferred input can add nodes while
// the comparison is being bound. Resolved scalar inputs can fold immediately.
[[nodiscard]] scene::OutputRef threshold_coverage(
    scene::ShaderGraph &graph, std::string_view label, float threshold,
    const BindInput &bind_opacity);

[[nodiscard]] graph::ScalarSocket threshold_coverage(
    graph::ValueBuilder &ops, graph::ScalarSocket opacity, float threshold);

[[nodiscard]] graph::Signal tint_from_white(
    graph::ValueBuilder &ops, std::string_view label,
    graph::ScalarSocket amount, const BindInput &bind_color);

[[nodiscard]] scene::OutputRef mix_translucent(
    graph::ValueBuilder &ops, std::string_view label, scene::OutputRef base,
    std::optional<scene::OutputRef> normal, const BindInput &bind_color,
    const std::function<graph::ScalarSocket()> &factor);

struct Layer {
    scene::OutputRef closure;
    graph::Signal weight;
};

// Layers run from bottom to top. Each weight consumes absolute coverage,
// and the remaining area is transparent.
[[nodiscard]] scene::OutputRef residual_layers(
    graph::ValueBuilder &ops, std::vector<Layer> layers);

} // namespace psycles::compiler::surfaces
