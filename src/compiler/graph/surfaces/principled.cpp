#include <psycles/compiler/graph/surfaces/principled.h>
#include "../texture_builder.h"

#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>

namespace psycles::compiler::surfaces {

using scene::OutputRef;
using scene::ShaderGraph;
using scene::SocketValue;

OutputRef principled(ShaderGraph &graph, const PbrMaterialParams &params) {
    const auto pbr = graph.add_node(node_type::principled_bsdf, "PrincipledBSDF");

    static_cast<void>(
        graph.set_input(pbr, "BaseColor", SocketValue::color(params.base_color)));
    static_cast<void>(
        graph.set_input(pbr, "Metallic", SocketValue::floating(params.metallic)));
    static_cast<void>(
        graph.set_input(pbr, "Roughness", SocketValue::floating(params.roughness)));
    static_cast<void>(graph.set_input(
        pbr, "DiffuseRoughness", SocketValue::floating(params.diffuse_roughness)));
    static_cast<void>(graph.set_input(
        pbr, "IOR", SocketValue::floating(std::max(params.ior, 1.0f))));
    static_cast<void>(graph.set_input(
        pbr, "SpecularIORLevel", SocketValue::floating(params.specular_ior_level)));
    static_cast<void>(graph.set_input(
        pbr, "SpecularTint", SocketValue::color(params.specular_tint)));
    static_cast<void>(graph.set_input(
        pbr, "Anisotropic", SocketValue::floating(params.anisotropic)));
    static_cast<void>(graph.set_input(
        pbr, "AnisotropicRotation",
        SocketValue::floating(params.anisotropic_rotation)));
    static_cast<void>(graph.set_input(
        pbr, "TransmissionWeight", SocketValue::floating(params.transmission)));
    static_cast<void>(graph.set_input(
        pbr, "CoatWeight", SocketValue::floating(params.coat_weight)));
    static_cast<void>(graph.set_input(
        pbr, "CoatRoughness", SocketValue::floating(params.coat_roughness)));
    static_cast<void>(
        graph.set_input(pbr, "CoatIOR", SocketValue::floating(params.coat_ior)));
    static_cast<void>(
        graph.set_input(pbr, "CoatTint", SocketValue::color(params.coat_tint)));
    static_cast<void>(graph.set_input(
        pbr, "SheenWeight", SocketValue::floating(params.sheen_weight)));
    static_cast<void>(graph.set_input(
        pbr, "SheenRoughness", SocketValue::floating(params.sheen_roughness)));
    static_cast<void>(
        graph.set_input(pbr, "SheenTint", SocketValue::color(params.sheen_tint)));
    static_cast<void>(graph.set_input(
        pbr, "SubsurfaceWeight",
        SocketValue::floating(params.subsurface_weight)));
    static_cast<void>(graph.set_input(
        pbr, "SubsurfaceRadius", SocketValue::vector(params.subsurface_radius)));
    static_cast<void>(graph.set_input(
        pbr, "SubsurfaceScale", SocketValue::floating(params.subsurface_scale)));
    static_cast<void>(graph.set_input(
        pbr, "SubsurfaceIOR", SocketValue::floating(params.subsurface_ior)));
    static_cast<void>(graph.set_input(
        pbr, "SubsurfaceAnisotropy",
        SocketValue::floating(params.subsurface_anisotropy)));
    static_cast<void>(graph.set_input(
        pbr, "ThinFilmThickness",
        SocketValue::floating(params.thin_film_thickness)));
    static_cast<void>(graph.set_input(
        pbr, "ThinFilmIOR", SocketValue::floating(params.thin_film_ior)));
    static_cast<void>(
        graph.set_input(pbr, "Alpha", SocketValue::floating(params.alpha)));
    static_cast<void>(
        graph.set_input(pbr, "ThinWall", SocketValue::boolean(params.thin_walled)));
    static_cast<void>(graph.set_input(
        pbr, "EmissionColor", SocketValue::color(params.emission_color)));
    static_cast<void>(graph.set_input(
        pbr, "EmissionStrength", SocketValue::floating(params.emission_strength)));

    const bool has_images =
        params.base_color_image || params.roughness_image ||
        params.metallic_image || params.normal_image || params.emissive_image;
    std::optional<OutputRef> uv_out;
    if (has_images) {
        uv_out = textures::uv_coordinates(graph, params.uv_map_name);
    }

    if (params.base_color_image) {
        const auto col = textures::image_color(
            graph, "BaseColorTex", *params.base_color_image, *uv_out,
            params.base_color_is_srgb);
        static_cast<void>(graph.connect(col, pbr, "BaseColor"));
    }
    const auto bind_channel = [&](scene::ImageId image, const std::string &input) {
        const auto color = textures::image_color(graph, input + "Tex", image, *uv_out, false);
        const auto sep = graph.add_node(node_type::separate_color, input + "Sep");
        static_cast<void>(graph.connect(color, sep, "Color"));
        static_cast<void>(graph.connect({sep, "R"}, pbr, input));
    };
    if (params.roughness_image) {
        bind_channel(*params.roughness_image, "Roughness");
    }
    if (params.metallic_image) {
        bind_channel(*params.metallic_image, "Metallic");
    }
    if (params.normal_image) {
        const auto col = textures::image_color(
            graph, "NormalTex", *params.normal_image, *uv_out, false);
        const auto nmap = graph.add_node(node_type::normal_map, "NormalMap");
        static_cast<void>(graph.set_input(
            nmap, "Strength", SocketValue::floating(params.normal_strength)));
        static_cast<void>(graph.connect(col, nmap, "Color"));
        static_cast<void>(graph.connect(
            OutputRef{.node = nmap, .socket = "Normal"}, pbr, "Normal"));
    }
    if (params.emissive_image) {
        const auto col = textures::image_color(
            graph, "EmissiveTex", *params.emissive_image, *uv_out,
            params.emissive_is_srgb);
        static_cast<void>(graph.connect(col, pbr, "EmissionColor"));
    }
    return {.node = pbr, .socket = "Closure"};
}

} // namespace psycles::compiler::surfaces
