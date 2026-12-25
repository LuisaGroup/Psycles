#include <psycles/compiler/graph/builders/direct.h>
#include "textures.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <algorithm>
#include <optional>
#include <utility>

namespace psycles::compiler {

using scene::OutputRef;
using scene::ShaderDomain;
using scene::ShaderGraph;
using scene::SocketValue;

scene::MaterialDesc DirectMaterialBuilder::build_pbr(
    const PbrMaterialParams &params) const {
    ShaderGraph graph;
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
        uv_out = builders::uv_coordinates(graph, params.uv_map_name);
    }

    if (params.base_color_image) {
        const auto col = builders::image_color(
            graph, "BaseColorTex", *params.base_color_image, *uv_out,
            params.base_color_is_srgb);
        static_cast<void>(graph.connect(col, pbr, "BaseColor"));
    }
    if (params.roughness_image) {
        const auto col = builders::image_color(
            graph, "RoughnessTex", *params.roughness_image, *uv_out, false);
        const auto sep = graph.add_node(node_type::separate_color, "RoughnessSep");
        static_cast<void>(graph.connect(col, sep, "Color"));
        static_cast<void>(graph.connect(
            OutputRef{.node = sep, .socket = "R"}, pbr, "Roughness"));
    }
    if (params.metallic_image) {
        const auto col = builders::image_color(
            graph, "MetallicTex", *params.metallic_image, *uv_out, false);
        const auto sep = graph.add_node(node_type::separate_color, "MetallicSep");
        static_cast<void>(graph.connect(col, sep, "Color"));
        static_cast<void>(graph.connect(
            OutputRef{.node = sep, .socket = "R"}, pbr, "Metallic"));
    }
    if (params.normal_image) {
        const auto col = builders::image_color(
            graph, "NormalTex", *params.normal_image, *uv_out, false);
        const auto nmap = graph.add_node(node_type::normal_map, "NormalMap");
        static_cast<void>(graph.set_input(
            nmap, "Strength", SocketValue::floating(params.normal_strength)));
        static_cast<void>(graph.connect(col, nmap, "Color"));
        static_cast<void>(graph.connect(
            OutputRef{.node = nmap, .socket = "Normal"}, pbr, "Normal"));
    }
    if (params.emissive_image) {
        const auto col = builders::image_color(
            graph, "EmissiveTex", *params.emissive_image, *uv_out,
            params.emissive_is_srgb);
        static_cast<void>(graph.connect(col, pbr, "EmissionColor"));
    }

    graph.set_root(ShaderDomain::surface,
                   OutputRef{.node = pbr, .socket = "Closure"});
    return scene::MaterialDesc{
        .name = params.name,
        .shader = std::move(graph),
        .dispersion_abbe = std::max(params.dispersion_abbe, 0.0f)};
}

scene::MaterialDesc DirectMaterialBuilder::build_diffuse(
    const DiffuseMaterialParams &params) const {
    ShaderGraph graph;
    const auto diff = graph.add_node(node_type::diffuse_bsdf, "DiffuseBSDF");
    static_cast<void>(
        graph.set_input(diff, "Color", SocketValue::color(params.color)));
    static_cast<void>(graph.set_input(
        diff, "Roughness", SocketValue::floating(params.roughness)));
    graph.set_root(ShaderDomain::surface,
                   OutputRef{.node = diff, .socket = "Closure"});
    return scene::MaterialDesc{
        .name = params.name,
        .shader = std::move(graph)};
}

scene::MaterialDesc DirectMaterialBuilder::build_dispersive_glass(
    const DispersiveGlassParams &params) const {
    ShaderGraph graph;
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
    graph.set_root(ShaderDomain::surface,
                   OutputRef{.node = glass, .socket = "Closure"});
    return scene::MaterialDesc{
        .name = params.name,
        .shader = std::move(graph),
        .dispersion_abbe = std::max(params.abbe_number, 0.0f)};
}

scene::MaterialDesc DirectMaterialBuilder::build_conductor(
    const ConductorMaterialParams &params) const {
    ShaderGraph graph;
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
    graph.set_root(ShaderDomain::surface,
                   OutputRef{.node = metal, .socket = "Closure"});
    return scene::MaterialDesc{
        .name = params.name,
        .shader = std::move(graph)};
}

scene::MaterialDesc DirectMaterialBuilder::build_thin_film(
    const ThinFilmMaterialParams &params) const {
    if (params.metallic_substrate) {
        return build_conductor(ConductorMaterialParams{
            .name = params.name,
            .use_physical_nk = false,
            .base_color = params.base_color,
            .edge_tint = params.edge_tint,
            .roughness = params.roughness,
            .thin_film_thickness = params.film_thickness_nm,
            .thin_film_ior = params.film_ior});
    }
    if (params.transmissive) {
        return build_dispersive_glass(DispersiveGlassParams{
            .name = params.name,
            .color = params.base_color,
            .roughness = params.roughness,
            .ior = params.base_ior,
            .abbe_number = params.dispersion_abbe,
            .thin_film_thickness = params.film_thickness_nm,
            .thin_film_ior = params.film_ior});
    }
    return build_pbr(PbrMaterialParams{
        .name = params.name,
        .base_color = params.base_color,
        .metallic = 0.0f,
        .roughness = params.roughness,
        .ior = params.base_ior,
        .thin_film_thickness = params.film_thickness_nm,
        .thin_film_ior = params.film_ior,
        .dispersion_abbe = params.dispersion_abbe});
}

scene::MaterialDesc DirectMaterialBuilder::build_random_walk_sss(
    const RandomWalkSssParams &params) const {
    if (params.principled) {
        return build_pbr(PbrMaterialParams{
            .name = params.name,
            .base_color = params.color,
            .roughness = params.roughness,
            .subsurface_weight = 1.0f,
            .subsurface_radius = params.radius,
            .subsurface_scale = params.scale,
            .subsurface_ior = params.ior,
            .subsurface_anisotropy = params.anisotropy});
    }
    ShaderGraph graph;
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
    graph.set_root(ShaderDomain::surface,
                   OutputRef{.node = sss, .socket = "Closure"});
    return scene::MaterialDesc{
        .name = params.name,
        .shader = std::move(graph)};
}

} // namespace psycles::compiler
