#include <psycles/compiler/graph/surfaces/diffuse.h>
#include <psycles/compiler/graph/surfaces/principled.h>

#include <psycles/compiler/graph/core_nodes.h>

namespace psycles::compiler::surfaces {

using scene::OutputRef;
using scene::ShaderGraph;
using scene::SocketValue;

OutputRef diffuse(ShaderGraph &graph, const DiffuseMaterialParams &params) {
    const auto diff = graph.add_node(node_type::diffuse_bsdf, "DiffuseBSDF");
    static_cast<void>(
        graph.set_input(diff, "Color", SocketValue::color(params.color)));
    static_cast<void>(graph.set_input(
        diff, "Roughness", SocketValue::floating(params.roughness)));
    return {.node = diff, .socket = "Closure"};
}

OutputRef random_walk(ShaderGraph &graph, const RandomWalkSssParams &params) {
    if (params.principled) {
        return principled(graph, PbrMaterialParams{
            .name = params.name,
            .base_color = params.color,
            .roughness = params.roughness,
            .subsurface_weight = 1.0f,
            .subsurface_radius = params.radius,
            .subsurface_scale = params.scale,
            .subsurface_ior = params.ior,
            .subsurface_anisotropy = params.anisotropy});
    }
    const auto sss =
        graph.add_node(node_type::subsurface_scattering, "RandomWalkSSS");
    static_cast<void>(
        graph.set_input(sss, "Color", SocketValue::color(params.color)));
    static_cast<void>(
        graph.set_input(sss, "Scale", SocketValue::floating(params.scale)));
    static_cast<void>(
        graph.set_input(sss, "Radius", SocketValue::vector(params.radius)));
    static_cast<void>(
        graph.set_input(sss, "IOR", SocketValue::floating(params.ior)));
    static_cast<void>(
        graph.set_input(sss, "Roughness", SocketValue::floating(params.roughness)));
    static_cast<void>(graph.set_input(
        sss, "Anisotropy", SocketValue::floating(params.anisotropy)));
    static_cast<void>(graph.set_property(
        sss, "Method", SocketValue::string("RANDOM_WALK")));
    return {.node = sss, .socket = "Closure"};
}

} // namespace psycles::compiler::surfaces
