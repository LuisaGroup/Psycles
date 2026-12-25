#include <psycles/compiler/graph/builders/direct.h>
#include "textures.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <string>
#include <utility>

namespace psycles::compiler {

using scene::OutputRef;
using scene::ShaderDomain;
using scene::ShaderGraph;
using scene::SocketValue;

namespace {

OutputRef background(ShaderGraph &graph, const BackgroundMaterialParams &params,
                     const std::string &prefix) {
    const auto bg = graph.add_node(node_type::background, prefix + "Background");
    static_cast<void>(graph.set_input(bg, "Color", SocketValue::color(params.color)));
    static_cast<void>(graph.set_input(bg, "Strength", SocketValue::floating(params.strength)));
    if (params.environment_image) {
        const auto source = builders::environment_color(graph, params, prefix);
        static_cast<void>(graph.connect(source, bg, "Color"));
    }
    return {.node = bg, .socket = "Closure"};
}

} // namespace

scene::MaterialDesc DirectMaterialBuilder::build_emissive(
    const EmissiveMaterialParams &params) const {
    ShaderGraph graph;
    const auto em = graph.add_node(node_type::emission, "Emission");
    static_cast<void>(
        graph.set_input(em, "Color", SocketValue::color(params.color)));
    static_cast<void>(
        graph.set_input(em, "Strength", SocketValue::floating(params.strength)));
    graph.set_root(ShaderDomain::surface,
                   OutputRef{.node = em, .socket = "Closure"});
    return scene::MaterialDesc{
        .name = params.name,
        .shader = std::move(graph)};
}

scene::MaterialDesc DirectMaterialBuilder::build_background(
    const BackgroundMaterialParams &params) const {
    ShaderGraph graph;
    graph.set_root(ShaderDomain::surface, background(graph, params, ""));
    return scene::MaterialDesc{.name = params.name, .shader = std::move(graph)};
}

scene::MaterialDesc DirectMaterialBuilder::build_dual_background(
    const BackgroundMaterialParams &env_params,
    const BackgroundMaterialParams &cam_params) const {
    ShaderGraph graph;
    const OutputRef env_closure = background(graph, env_params, "Env_");
    const OutputRef cam_closure = background(graph, cam_params, "Cam_");
    const auto lp = graph.add_node(node_type::light_path, "DualWorldLightPath");
    const auto mix = graph.add_node(node_type::mix_closure, "DualWorldMix");
    static_cast<void>(graph.connect(
        OutputRef{.node = lp, .socket = "IsCameraRay"}, mix, "Factor"));
    static_cast<void>(graph.connect(env_closure, mix, "A"));
    static_cast<void>(graph.connect(cam_closure, mix, "B"));

    graph.set_root(ShaderDomain::surface,
                   OutputRef{.node = mix, .socket = "Closure"});
    return scene::MaterialDesc{
        .name = env_params.name.empty() ? "DualWorld" : env_params.name,
        .shader = std::move(graph)};
}

} // namespace psycles::compiler
