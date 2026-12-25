#include <psycles/compiler/graph/builders/direct.h>

#include <psycles/compiler/graph/core_nodes.h>
#include <utility>

namespace psycles::compiler {

using scene::OutputRef;
using scene::ShaderDomain;
using scene::ShaderGraph;
using scene::SocketValue;

scene::MaterialDesc DirectMaterialBuilder::build_principled_volume(
    const PrincipledVolumeParams &params) const {
    ShaderGraph graph;
    const auto vol =
        graph.add_node(node_type::principled_volume, "PrincipledVolume");
    static_cast<void>(
        graph.set_input(vol, "Color", SocketValue::color(params.color)));
    static_cast<void>(
        graph.set_input(vol, "Density", SocketValue::floating(params.density)));
    static_cast<void>(graph.set_input(
        vol, "Anisotropy", SocketValue::floating(params.anisotropy)));
    static_cast<void>(graph.set_input(
        vol, "AbsorptionColor", SocketValue::color(params.absorption_color)));
    static_cast<void>(graph.set_input(
        vol, "EmissionStrength", SocketValue::floating(params.emission_strength)));
    static_cast<void>(graph.set_input(
        vol, "EmissionColor", SocketValue::color(params.emission_color)));
    static_cast<void>(graph.set_input(
        vol, "BlackbodyIntensity",
        SocketValue::floating(params.blackbody_intensity)));
    static_cast<void>(graph.set_input(
        vol, "BlackbodyTint", SocketValue::color(params.blackbody_tint)));
    static_cast<void>(graph.set_input(
        vol, "Temperature", SocketValue::floating(params.temperature)));
    static_cast<void>(graph.set_property(
        vol, "DensityAttribute",
        SocketValue::string(params.density_attribute)));
    static_cast<void>(graph.set_property(
        vol, "ColorAttribute", SocketValue::string(params.color_attribute)));
    static_cast<void>(graph.set_property(
        vol, "TemperatureAttribute",
        SocketValue::string(params.temperature_attribute)));
    graph.set_root(ShaderDomain::volume,
                   OutputRef{.node = vol, .socket = "Volume"});
    return scene::MaterialDesc{
        .name = params.name,
        .shader = std::move(graph)};
}

} // namespace psycles::compiler
