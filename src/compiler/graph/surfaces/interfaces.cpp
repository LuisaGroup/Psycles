#include <psycles/compiler/graph/surfaces/interfaces.h>
#include <psycles/compiler/graph/surfaces/principled.h>

#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>

namespace psycles::compiler::surfaces {

using scene::OutputRef;
using scene::ShaderGraph;
using scene::SocketValue;

OutputRef glass(ShaderGraph &graph, const DispersiveGlassParams &params) {
    const auto glass = graph.add_node(node_type::glass_bsdf, "DispersiveGlass");
    static_cast<void>(
        graph.set_input(glass, "Color", SocketValue::color(params.color)));
    static_cast<void>(graph.set_input(
        glass, "Roughness", SocketValue::floating(params.roughness)));
    static_cast<void>(graph.set_input(
        glass, "IOR", SocketValue::floating(std::max(params.ior, 1.0f))));
    static_cast<void>(graph.set_input(
        glass, "ThinFilmThickness",
        SocketValue::floating(params.thin_film_thickness)));
    static_cast<void>(graph.set_input(
        glass, "ThinFilmIOR", SocketValue::floating(params.thin_film_ior)));
    if (!params.distribution.empty()) {
        static_cast<void>(graph.set_property(
            glass, "Distribution", SocketValue::string(params.distribution)));
    }
    return {.node = glass, .socket = "Closure"};
}

OutputRef conductor(ShaderGraph &graph, const ConductorMaterialParams &params) {
    const auto metal = graph.add_node(node_type::metallic_bsdf, "ConductorBSDF");
    static_cast<void>(graph.set_input(
        metal, "BaseColor", SocketValue::color(params.base_color)));
    static_cast<void>(
        graph.set_input(metal, "EdgeTint", SocketValue::color(params.edge_tint)));
    static_cast<void>(
        graph.set_input(metal, "IOR", SocketValue::vector(params.ior_rgb)));
    static_cast<void>(graph.set_input(
        metal, "Extinction", SocketValue::vector(params.extinction_rgb)));
    static_cast<void>(graph.set_input(
        metal, "Roughness", SocketValue::floating(params.roughness)));
    static_cast<void>(graph.set_input(
        metal, "Anisotropy", SocketValue::floating(params.anisotropy)));
    static_cast<void>(graph.set_input(
        metal, "Rotation", SocketValue::floating(params.rotation)));
    static_cast<void>(graph.set_input(
        metal, "ThinFilmThickness",
        SocketValue::floating(params.thin_film_thickness)));
    static_cast<void>(graph.set_input(
        metal, "ThinFilmIOR", SocketValue::floating(params.thin_film_ior)));
    static_cast<void>(graph.set_property(
        metal,
        "FresnelType",
        SocketValue::string(params.use_physical_nk ? "PHYSICAL_CONDUCTOR"
                                                   : "F82")));
    if (!params.distribution.empty()) {
        static_cast<void>(graph.set_property(
            metal, "Distribution", SocketValue::string(params.distribution)));
    }
    return {.node = metal, .socket = "Closure"};
}

OutputRef thin_film(ShaderGraph &graph, const ThinFilmMaterialParams &params) {
    if (params.metallic_substrate) {
        return conductor(graph, ConductorMaterialParams{
            .name = params.name,
            .use_physical_nk = false,
            .base_color = params.base_color,
            .edge_tint = params.edge_tint,
            .roughness = params.roughness,
            .thin_film_thickness = params.film_thickness_nm,
            .thin_film_ior = params.film_ior});
    }
    if (params.transmissive) {
        return glass(graph, DispersiveGlassParams{
            .name = params.name,
            .color = params.base_color,
            .roughness = params.roughness,
            .ior = params.base_ior,
            .abbe_number = params.dispersion_abbe,
            .thin_film_thickness = params.film_thickness_nm,
            .thin_film_ior = params.film_ior});
    }
    return principled(graph, PbrMaterialParams{
        .name = params.name,
        .base_color = params.base_color,
        .metallic = 0.0f,
        .roughness = params.roughness,
        .ior = params.base_ior,
        .thin_film_thickness = params.film_thickness_nm,
        .thin_film_ior = params.film_ior,
        .dispersion_abbe = params.dispersion_abbe});
}

} // namespace psycles::compiler::surfaces
