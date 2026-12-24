#include <psycles/compiler/graph/direct_material_builder.h>

#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>
#include <utility>

namespace psycles::compiler {
namespace {

using contract::OutputRef;
using contract::ShaderDomain;
using contract::ShaderGraph;
using contract::SocketValue;

[[nodiscard]] OutputRef make_uv_output(
    ShaderGraph &graph,
    std::string_view uv_map_name) {
    const auto uv = graph.add_node(node_type::uv_map, "UVMap");
    if (!uv_map_name.empty()) {
        static_cast<void>(
            graph.set_property(uv, "Attribute", SocketValue::string(std::string{uv_map_name})));
    }
    const auto p2v = graph.add_node(node_type::point_to_vector, "UVPointToVec");
    static_cast<void>(graph.connect(
        OutputRef{.node = uv, .socket = "UV"}, p2v, "Point"));
    return {.node = p2v, .socket = "Vector"};
}

[[nodiscard]] std::pair<OutputRef, OutputRef> add_image_sampler(
    ShaderGraph &graph,
    std::string_view name,
    contract::ImageId image,
    const OutputRef *uv_source,
    bool is_srgb) {
    const auto tex = graph.add_node(node_type::image_texture, std::string{name});
    static_cast<void>(graph.set_property(
        tex, "Image", SocketValue::unsigned_integer(image.value)));
    static_cast<void>(
        graph.set_property(tex, "ColorSpace",
                           SocketValue::string(is_srgb ? "sRGB" : "Non-Color")));
    static_cast<void>(
        graph.set_property(tex, "Extension", SocketValue::string("REPEAT")));
    static_cast<void>(
        graph.set_property(tex, "Interpolation", SocketValue::string("Linear")));
    static_cast<void>(
        graph.set_property(tex, "Projection", SocketValue::string("FLAT")));
    static_cast<void>(
        graph.set_property(tex, "ProjectionBlend", SocketValue::floating(0.0f)));
    static_cast<void>(
        graph.set_property(tex, "UnassociateAlpha", SocketValue::boolean(false)));
    if (uv_source != nullptr) {
        static_cast<void>(graph.connect(*uv_source, tex, "Vector"));
    }
    return {OutputRef{.node = tex, .socket = "Color"},
            OutputRef{.node = tex, .socket = "Alpha"}};
}

}// namespace

contract::MaterialDesc DirectMaterialBuilder::build_pbr(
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
        uv_out = make_uv_output(graph, params.uv_map_name);
    }
    const OutputRef *uv_ptr = uv_out ? &*uv_out : nullptr;

    if (params.base_color_image) {
        auto [col, _] = add_image_sampler(
            graph, "BaseColorTex", *params.base_color_image, uv_ptr,
            params.base_color_is_srgb);
        static_cast<void>(graph.connect(col, pbr, "BaseColor"));
    }
    if (params.roughness_image) {
        auto [col, _] = add_image_sampler(
            graph, "RoughnessTex", *params.roughness_image, uv_ptr, false);
        const auto sep = graph.add_node(node_type::separate_color, "RoughnessSep");
        static_cast<void>(graph.connect(col, sep, "Color"));
        static_cast<void>(graph.connect(
            OutputRef{.node = sep, .socket = "R"}, pbr, "Roughness"));
    }
    if (params.metallic_image) {
        auto [col, _] = add_image_sampler(
            graph, "MetallicTex", *params.metallic_image, uv_ptr, false);
        const auto sep = graph.add_node(node_type::separate_color, "MetallicSep");
        static_cast<void>(graph.connect(col, sep, "Color"));
        static_cast<void>(graph.connect(
            OutputRef{.node = sep, .socket = "R"}, pbr, "Metallic"));
    }
    if (params.normal_image) {
        auto [col, _] = add_image_sampler(
            graph, "NormalTex", *params.normal_image, uv_ptr, false);
        const auto nmap = graph.add_node(node_type::normal_map, "NormalMap");
        static_cast<void>(graph.set_input(
            nmap, "Strength", SocketValue::floating(params.normal_strength)));
        static_cast<void>(graph.connect(col, nmap, "Color"));
        static_cast<void>(graph.connect(
            OutputRef{.node = nmap, .socket = "Normal"}, pbr, "Normal"));
    }
    if (params.emissive_image) {
        auto [col, _] = add_image_sampler(
            graph, "EmissiveTex", *params.emissive_image, uv_ptr,
            params.emissive_is_srgb);
        static_cast<void>(graph.connect(col, pbr, "EmissionColor"));
    }

    graph.set_root(ShaderDomain::surface,
                   OutputRef{.node = pbr, .socket = "Closure"});
    return contract::MaterialDesc{
        .name = params.name,
        .shader = std::move(graph),
        .dispersion_abbe = std::max(params.dispersion_abbe, 0.0f)};
}

contract::MaterialDesc DirectMaterialBuilder::build_diffuse(
    const DiffuseMaterialParams &params) const {
    ShaderGraph graph;
    const auto diff = graph.add_node(node_type::diffuse_bsdf, "DiffuseBSDF");
    static_cast<void>(
        graph.set_input(diff, "Color", SocketValue::color(params.color)));
    static_cast<void>(graph.set_input(
        diff, "Roughness", SocketValue::floating(params.roughness)));
    graph.set_root(ShaderDomain::surface,
                   OutputRef{.node = diff, .socket = "Closure"});
    return contract::MaterialDesc{
        .name = params.name,
        .shader = std::move(graph)};
}

contract::MaterialDesc DirectMaterialBuilder::build_dispersive_glass(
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
    return contract::MaterialDesc{
        .name = params.name,
        .shader = std::move(graph),
        .dispersion_abbe = std::max(params.abbe_number, 0.0f)};
}

contract::MaterialDesc DirectMaterialBuilder::build_conductor(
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
    return contract::MaterialDesc{
        .name = params.name,
        .shader = std::move(graph)};
}

contract::MaterialDesc DirectMaterialBuilder::build_thin_film(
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

contract::MaterialDesc DirectMaterialBuilder::build_principled_volume(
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
    return contract::MaterialDesc{
        .name = params.name,
        .shader = std::move(graph)};
}

contract::MaterialDesc DirectMaterialBuilder::build_random_walk_sss(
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
    return contract::MaterialDesc{
        .name = params.name,
        .shader = std::move(graph)};
}

contract::MaterialDesc DirectMaterialBuilder::build_emissive(
    const EmissiveMaterialParams &params) const {
    ShaderGraph graph;
    const auto em = graph.add_node(node_type::emission, "Emission");
    static_cast<void>(
        graph.set_input(em, "Color", SocketValue::color(params.color)));
    static_cast<void>(
        graph.set_input(em, "Strength", SocketValue::floating(params.strength)));
    graph.set_root(ShaderDomain::surface,
                   OutputRef{.node = em, .socket = "Closure"});
    return contract::MaterialDesc{
        .name = params.name,
        .shader = std::move(graph)};
}

contract::MaterialDesc DirectMaterialBuilder::build_background(
    const BackgroundMaterialParams &params) const {
    ShaderGraph graph;
    const auto bg = graph.add_node(node_type::background, "Background");
    static_cast<void>(
        graph.set_input(bg, "Color", SocketValue::color(params.color)));
    static_cast<void>(
        graph.set_input(bg, "Strength", SocketValue::floating(params.strength)));

    if (params.environment_image) {
        const auto tc =
            graph.add_node(node_type::texture_coordinate, "EnvTexCoord");
        const auto env =
            graph.add_node(node_type::environment_texture, "EnvironmentTexture");
        static_cast<void>(graph.set_property(
            env, "Image",
            SocketValue::unsigned_integer(params.environment_image->value)));
        static_cast<void>(graph.set_property(
            env, "Interpolation", SocketValue::string("Linear")));
        static_cast<void>(graph.set_property(
            env, "Projection", SocketValue::string("EQUIRECTANGULAR")));
        static_cast<void>(graph.set_property(
            env, "ColorSpace",
            SocketValue::string(params.environment_is_srgb ? "sRGB" : "Linear")));

        const auto p2v = graph.add_node(
            node_type::point_to_vector, "EnvPointToVec");
        static_cast<void>(graph.connect(
            OutputRef{.node = tc, .socket = "Generated"}, p2v, "Point"));
        OutputRef coord_out{.node = p2v, .socket = "Vector"};
        if (params.environment_rotation_rad.x != 0.0f ||
            params.environment_rotation_rad.y != 0.0f ||
            params.environment_rotation_rad.z != 0.0f) {
            const auto map = graph.add_node(node_type::mapping, "EnvMapping");
            static_cast<void>(graph.set_property(
                map, "VectorType", SocketValue::string("VECTOR")));
            static_cast<void>(graph.set_input(
                map, "Rotation",
                SocketValue::vector(params.environment_rotation_rad)));
            static_cast<void>(graph.connect(coord_out, map, "Vector"));
            coord_out = OutputRef{.node = map, .socket = "Vector"};
        }
        static_cast<void>(graph.connect(coord_out, env, "Vector"));

        const bool has_tint = params.color.x != 1.0f ||
                              params.color.y != 1.0f ||
                              params.color.z != 1.0f;
        if (has_tint) {
            const auto mul =
                graph.add_node(node_type::multiply_color, "EnvTint");
            static_cast<void>(graph.set_input(
                mul, "B", SocketValue::color(params.color)));
            static_cast<void>(graph.set_input(
                mul, "Factor", SocketValue::floating(1.0f)));
            static_cast<void>(graph.connect(
                OutputRef{.node = env, .socket = "Color"}, mul, "A"));
            static_cast<void>(graph.connect(
                OutputRef{.node = mul, .socket = "Color"}, bg, "Color"));
        } else {
            static_cast<void>(graph.connect(
                OutputRef{.node = env, .socket = "Color"}, bg, "Color"));
        }
    }

    graph.set_root(ShaderDomain::surface,
                   OutputRef{.node = bg, .socket = "Closure"});
    return contract::MaterialDesc{
        .name = params.name,
        .shader = std::move(graph)};
}

contract::MaterialDesc DirectMaterialBuilder::build_dual_background(
    const BackgroundMaterialParams &env_params,
    const BackgroundMaterialParams &cam_params) const {
    ShaderGraph graph;
    auto make_bg_closure = [&](const BackgroundMaterialParams &params,
                               std::string_view prefix) -> OutputRef {
        const auto pfx = std::string{prefix};
        const auto bg = graph.add_node(node_type::background, pfx + "Background");
        static_cast<void>(
            graph.set_input(bg, "Color", SocketValue::color(params.color)));
        static_cast<void>(
            graph.set_input(bg, "Strength", SocketValue::floating(params.strength)));

        if (params.environment_image) {
            const auto tc =
                graph.add_node(node_type::texture_coordinate, pfx + "EnvTexCoord");
            const auto env =
                graph.add_node(node_type::environment_texture, pfx + "EnvironmentTexture");
            static_cast<void>(graph.set_property(
                env, "Image",
                SocketValue::unsigned_integer(params.environment_image->value)));
            static_cast<void>(graph.set_property(
                env, "Interpolation", SocketValue::string("Linear")));
            static_cast<void>(graph.set_property(
                env, "Projection", SocketValue::string("EQUIRECTANGULAR")));
            static_cast<void>(graph.set_property(
                env, "ColorSpace",
                SocketValue::string(params.environment_is_srgb ? "sRGB" : "Linear")));

            const auto p2v = graph.add_node(
                node_type::point_to_vector, pfx + "EnvPointToVec");
            static_cast<void>(graph.connect(
                OutputRef{.node = tc, .socket = "Generated"}, p2v, "Point"));
            OutputRef coord_out{.node = p2v, .socket = "Vector"};
            if (params.environment_rotation_rad.x != 0.0f ||
                params.environment_rotation_rad.y != 0.0f ||
                params.environment_rotation_rad.z != 0.0f) {
                const auto map = graph.add_node(node_type::mapping, pfx + "EnvMapping");
                static_cast<void>(graph.set_property(
                    map, "VectorType", SocketValue::string("VECTOR")));
                static_cast<void>(graph.set_input(
                    map, "Rotation",
                    SocketValue::vector(params.environment_rotation_rad)));
                static_cast<void>(graph.connect(coord_out, map, "Vector"));
                coord_out = OutputRef{.node = map, .socket = "Vector"};
            }
            static_cast<void>(graph.connect(coord_out, env, "Vector"));

            const bool has_tint = params.color.x != 1.0f ||
                                  params.color.y != 1.0f ||
                                  params.color.z != 1.0f;
            if (has_tint) {
                const auto mul =
                    graph.add_node(node_type::multiply_color, pfx + "EnvTint");
                static_cast<void>(graph.set_input(
                    mul, "B", SocketValue::color(params.color)));
                static_cast<void>(graph.set_input(
                    mul, "Factor", SocketValue::floating(1.0f)));
                static_cast<void>(graph.connect(
                    OutputRef{.node = env, .socket = "Color"}, mul, "A"));
                static_cast<void>(graph.connect(
                    OutputRef{.node = mul, .socket = "Color"}, bg, "Color"));
            } else {
                static_cast<void>(graph.connect(
                    OutputRef{.node = env, .socket = "Color"}, bg, "Color"));
            }
        }
        return OutputRef{.node = bg, .socket = "Closure"};
    };

    const OutputRef env_closure = make_bg_closure(env_params, "Env_");
    const OutputRef cam_closure = make_bg_closure(cam_params, "Cam_");
    const auto lp = graph.add_node(node_type::light_path, "DualWorldLightPath");
    const auto mix = graph.add_node(node_type::mix_closure, "DualWorldMix");
    static_cast<void>(graph.connect(
        OutputRef{.node = lp, .socket = "IsCameraRay"}, mix, "Factor"));
    static_cast<void>(graph.connect(env_closure, mix, "A"));
    static_cast<void>(graph.connect(cam_closure, mix, "B"));

    graph.set_root(ShaderDomain::surface,
                   OutputRef{.node = mix, .socket = "Closure"});
    return contract::MaterialDesc{
        .name = env_params.name.empty() ? "DualWorld" : env_params.name,
        .shader = std::move(graph)};
}

}// namespace psycles::compiler
