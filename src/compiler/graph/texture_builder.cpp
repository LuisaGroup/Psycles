#include "texture_builder.h"

#include <psycles/compiler/graph/core_nodes.h>

namespace psycles::compiler::textures {

using scene::OutputRef;
using scene::ShaderGraph;
using scene::SocketValue;

OutputRef uv_coordinates(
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

OutputRef image_color(
    ShaderGraph &graph,
    std::string_view name,
    scene::ImageId image,
    const OutputRef &uv,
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
    static_cast<void>(graph.connect(uv, tex, "Vector"));
    return {.node = tex, .socket = "Color"};
}

OutputRef environment_color(
    ShaderGraph &graph, const BackgroundMaterialParams &params,
    const std::string &prefix) {
    const auto tc =
        graph.add_node(node_type::texture_coordinate, prefix + "EnvTexCoord");
    const auto env =
        graph.add_node(node_type::environment_texture, prefix + "EnvironmentTexture");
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
        node_type::point_to_vector, prefix + "EnvPointToVec");
    static_cast<void>(graph.connect(
        OutputRef{.node = tc, .socket = "Generated"}, p2v, "Point"));
    OutputRef coord_out{.node = p2v, .socket = "Vector"};
    if (params.environment_rotation_rad.x != 0.0f ||
        params.environment_rotation_rad.y != 0.0f ||
        params.environment_rotation_rad.z != 0.0f) {
        const auto map = graph.add_node(node_type::mapping, prefix + "EnvMapping");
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
            graph.add_node(node_type::multiply_color, prefix + "EnvTint");
        static_cast<void>(graph.set_input(
            mul, "B", SocketValue::color(params.color)));
        static_cast<void>(graph.set_input(
            mul, "Factor", SocketValue::floating(1.0f)));
        static_cast<void>(graph.connect(
            OutputRef{.node = env, .socket = "Color"}, mul, "A"));
        return {.node = mul, .socket = "Color"};
    }
    return {.node = env, .socket = "Color"};
}

} // namespace psycles::compiler::textures
