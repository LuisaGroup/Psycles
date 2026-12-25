#include <psycles/compiler/graph/surfaces/layers.h>

#include <psycles/compiler/graph/closures.h>
#include <psycles/compiler/graph/core_nodes.h>

#include <optional>
#include <stdexcept>
#include <utility>

namespace psycles::compiler::surfaces {

scene::OutputRef residual_layers(graph::ValueBuilder &ops, std::vector<Layer> layers) {
    if (layers.empty()) { throw std::invalid_argument{"Surface layers require a closure"}; }

    // Express each lower weight relative to the area left by higher layers.
    graph::Signal remaining{1.f};
    for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
        auto &weight = it->weight;
        if (weight.is(1.f)) { break; }
        if (weight.is(0.f)) { continue; }
        if (remaining.is(1.f)) {
            remaining = ops.math("MAXIMUM", 0.f, ops.math("SUBTRACT", 1.f, weight));
        } else {
            const auto absolute = ops.math("MAXIMUM", 0.f, weight);
            weight = ops.math("DIVIDE", absolute, remaining);
            remaining = ops.math("MAXIMUM", 0.f, ops.math("SUBTRACT", remaining, absolute));
        }
    }

    std::optional<scene::OutputRef> current;
    for (auto &[layer, weight] : layers) {
        if (weight.is(1.f)) {
            current = std::move(layer);
            continue;
        }
        if (!current) {
            const auto clear = ops.graph.add_node(node_type::transparent_bsdf);
            static_cast<void>(ops.graph.set_input(
                clear, "Color", scene::SocketValue::color({1.f, 1.f, 1.f})));
            current = scene::OutputRef{clear, "Closure"};
        }
        if (!weight.is(0.f)) {
            current = graph::mix(ops.graph, *current, std::move(layer), weight);
        }
    }
    return *current;
}

} // namespace psycles::compiler::surfaces
