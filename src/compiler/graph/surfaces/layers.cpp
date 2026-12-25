#include <psycles/compiler/graph/surfaces/layers.h>

#include <psycles/compiler/graph/closures.h>
#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>
#include <optional>
#include <string>
#include <stdexcept>
#include <utility>

namespace psycles::compiler::surfaces {

namespace {

scene::OutputRef coverage_mask(
    scene::ShaderGraph &g, std::string comparison, std::string coverage,
    float threshold, const BindInput &bind_opacity) {
    using scene::SocketValue;
    const auto below = g.add_node(node_type::math, std::move(comparison));
    static_cast<void>(g.set_property(below, "Operation", SocketValue::string("LESS_THAN")));
    static_cast<void>(g.set_property(below, "Clamp", SocketValue::boolean(false)));
    bind_opacity(below, "A");
    static_cast<void>(g.set_input(below, "B", SocketValue::floating(threshold)));

    // Use the complement of < to include equality without an epsilon.
    const auto keep = g.add_node(node_type::math, std::move(coverage));
    static_cast<void>(g.set_property(keep, "Operation", SocketValue::string("SUBTRACT")));
    static_cast<void>(g.set_input(keep, "A", SocketValue::floating(1.f)));
    static_cast<void>(g.connect({below, "Value"}, keep, "B"));
    return {keep, "Value"};
}

} // namespace

scene::OutputRef threshold_coverage(
    scene::ShaderGraph &graph, std::string_view label, float threshold,
    const BindInput &bind_opacity) {
    return coverage_mask(graph, std::string{label} + "_opthresh",
                         std::string{label} + "_coverage", threshold, bind_opacity);
}

graph::ScalarSocket threshold_coverage(
    graph::ValueBuilder &ops, graph::ScalarSocket opacity, float threshold) {
    if (!opacity.link) { return {float(opacity.value >= threshold)}; }
    auto comparison = ops.unique_name("below_threshold");
    auto mask = coverage_mask(ops.graph, std::move(comparison), ops.unique_name("cutout"),
                              threshold, [&](scene::NodeId id, std::string_view socket) {
                                  ops.bind_scalar(id, socket, opacity);
                              });
    // ValueBuilder math nodes record their default clamp setting explicitly.
    static_cast<void>(ops.graph.set_property(mask.node, "Clamp", scene::SocketValue::boolean(false)));
    return {0.f, std::move(mask)};
}

graph::Signal tint_from_white(graph::ValueBuilder &ops, std::string_view label,
                              graph::ScalarSocket amount, const BindInput &bind_color) {
    constexpr Vec3f white{1.f, 1.f, 1.f};
    if (amount.is(0.f)) { return white; }
    if (!amount.link) { amount.value = std::clamp(amount.value, 0.f, 1.f); }
    auto &g = ops.graph;
    const auto mix = g.add_node(node_type::mix_color, ops.unique_name(label));
    static_cast<void>(g.set_property(mix, "BlendMode", scene::SocketValue::string("MIX")));
    static_cast<void>(g.set_property(mix, "ClampFactor", scene::SocketValue::boolean(true)));
    ops.bind_scalar(mix, "Factor", amount);
    static_cast<void>(g.set_input(mix, "A", scene::SocketValue::color(white)));
    bind_color(mix, "B");
    return {mix, "Color"};
}

scene::OutputRef mix_translucent(
    graph::ValueBuilder &ops, std::string_view label, scene::OutputRef base,
    std::optional<scene::OutputRef> normal, const BindInput &bind_color,
    const std::function<graph::ScalarSocket()> &factor) {
    auto &g = ops.graph;
    const auto trans = g.add_node(node_type::translucent_bsdf,
                                  ops.unique_name(std::string{label} + "_trans"));
    bind_color(trans, "Color");
    if (normal) { static_cast<void>(g.connect(*normal, trans, "Normal")); }
    const auto mix = graph::make_mix(g, scene::SocketType::closure,
                                     ops.unique_name(std::string{label} + "_dtmix")).ref;
    ops.bind_scalar(mix.node, "Factor", factor());
    static_cast<void>(g.connect(std::move(base), mix.node, "A"));
    static_cast<void>(g.connect({trans, "Closure"}, mix.node, "B"));
    return mix;
}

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
