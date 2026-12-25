#include <psycles/compiler/graph/emitter_builder.h>
#include "texture_builder.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <algorithm>
#include <cmath>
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
        const auto source = textures::environment_color(graph, params, prefix);
        static_cast<void>(graph.connect(source, bg, "Color"));
    }
    return {.node = bg, .socket = "Closure"};
}

} // namespace

scene::MaterialDesc EmitterBuilder::build_emissive(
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

scene::MaterialDesc EmitterBuilder::build_background(
    const BackgroundMaterialParams &params) const {
    ShaderGraph graph;
    graph.set_root(ShaderDomain::surface, background(graph, params, ""));
    return scene::MaterialDesc{.name = params.name, .shader = std::move(graph)};
}

scene::MaterialDesc EmitterBuilder::build_dual_background(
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

scene::EmissionSampling resolve_emission_sampling(
    scene::EmissionSampling authored,
    Vec3f emission_estimate,
    bool from_auto_conversion) noexcept {
    using scene::EmissionSampling;
    if (emission_estimate == Vec3f{}) {
        return EmissionSampling::none;
    }
    if (authored != EmissionSampling::automatic) {
        return authored;
    }
    const auto scale = from_auto_conversion ? 0.1f : 1.0f;
    const auto importance = std::max({
        std::abs(emission_estimate.x * scale),
        std::abs(emission_estimate.y * scale),
        std::abs(emission_estimate.z * scale)});
    return importance > 0.5f
               ? EmissionSampling::front_back
               : EmissionSampling::none;
}

} // namespace psycles::compiler
