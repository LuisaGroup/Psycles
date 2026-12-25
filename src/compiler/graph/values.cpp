#include <psycles/compiler/graph/values.h>

#include <psycles/compiler/graph/core_nodes.h>

#include <cmath>
#include <utility>

namespace psycles::compiler::graph {

using scene::NodeId;
using scene::OutputRef;
using scene::ShaderGraph;
using scene::SocketType;
using scene::SocketValue;

TypedOutput convert_output(
    ShaderGraph &graph,
    TypedOutput src,
    SocketType target_type,
    std::string_view tag) {
    if (src.type == target_type) {
        return src;
    }
    // Convert vector/color/point/normal/floating cleanly via core convert nodes.
    auto via = [&](std::string_view conv_type,
                   std::string_view label,
                   std::string_view in_sock,
                   std::string_view out_sock,
                   SocketType new_type) -> TypedOutput {
        const auto cid = graph.add_node(std::string{conv_type},
                                        std::string{label});
        static_cast<void>(graph.connect(src.ref, cid, std::string{in_sock}));
        src = {OutputRef{.node = cid, .socket = std::string{out_sock}}, new_type};
        return src;
    };

    if (target_type == SocketType::vector) {
        if (src.type == SocketType::point) {
            return via(node_type::point_to_vector, std::string{tag} + "_p2v",
                       "Point", "Vector", SocketType::vector);
        }
        if (src.type == SocketType::color) {
            return via(node_type::color_to_vector, std::string{tag} + "_c2v",
                       "Color", "Vector", SocketType::vector);
        }
        if (src.type == SocketType::normal) {
            return via(node_type::normal_to_vector, std::string{tag} + "_n2v",
                       "Normal", "Vector", SocketType::vector);
        }
        if (src.type == SocketType::float3) {
            return via(node_type::float3_to_vector, std::string{tag} + "_f3v",
                       "Value", "Vector", SocketType::vector);
        }
        if (src.type == SocketType::floating) {
            src = via(node_type::scalar_to_color, std::string{tag} + "_s2c",
                      "Value", "Color", SocketType::color);
            return via(node_type::color_to_vector, std::string{tag} + "_c2v",
                       "Color", "Vector", SocketType::vector);
        }
    } else if (target_type == SocketType::color) {
        if (src.type == SocketType::floating) {
            return via(node_type::scalar_to_color, std::string{tag} + "_s2c",
                       "Value", "Color", SocketType::color);
        }
        if (src.type == SocketType::vector) {
            return via(node_type::vector_to_color, std::string{tag} + "_v2c",
                       "Vector", "Color", SocketType::color);
        }
        if (src.type == SocketType::point) {
            src = via(node_type::point_to_vector, std::string{tag} + "_p2v",
                      "Point", "Vector", SocketType::vector);
            return via(node_type::vector_to_color, std::string{tag} + "_v2c",
                       "Vector", "Color", SocketType::color);
        }
        if (src.type == SocketType::normal) {
            src = via(node_type::normal_to_vector, std::string{tag} + "_n2v",
                      "Normal", "Vector", SocketType::vector);
            return via(node_type::vector_to_color, std::string{tag} + "_v2c",
                       "Vector", "Color", SocketType::color);
        }
    } else if (target_type == SocketType::floating) {
        if (src.type == SocketType::color) {
            return via(node_type::color_to_scalar, std::string{tag} + "_c2s",
                       "Color", "Value", SocketType::floating);
        }
        if (src.type == SocketType::vector) {
            return via(node_type::vector_to_scalar, std::string{tag} + "_v2s",
                       "Vector", "Value", SocketType::floating);
        }
    } else if (target_type == SocketType::normal) {
        if (src.type == SocketType::vector) {
            return via(node_type::vector_to_normal, std::string{tag} + "_v2n",
                       "Vector", "Normal", SocketType::normal);
        }
        if (src.type == SocketType::color) {
            src = via(node_type::color_to_vector, std::string{tag} + "_c2v",
                      "Color", "Vector", SocketType::vector);
            return via(node_type::vector_to_normal, std::string{tag} + "_v2n",
                       "Vector", "Normal", SocketType::normal);
        }
    } else if (target_type == SocketType::point) {
        if (src.type == SocketType::vector) {
            return via(node_type::vector_to_point, std::string{tag} + "_v2p",
                       "Vector", "Point", SocketType::point);
        }
    }
    return src;
}

Signal ValueBuilder::cast(const char *type, std::string input, const Signal &value,
                          std::string output) {
    const auto id = graph.add_node(type);
    static_cast<void>(value.bind(graph, id, std::move(input)));
    return {id, std::move(output)};
}

Signal ValueBuilder::as_color(const Signal &value) {
    if (const auto x = value.number()) { return Vec3f{*x, *x, *x}; }
    return cast(node_type::scalar_to_color, "Value", value, "Color");
}

Signal ValueBuilder::as_vector(const Signal &value) {
    if (const auto *v = value.literal()) { return SocketValue::vector(std::get<Vec3f>(v->value)); }
    return cast(node_type::color_to_vector, "Color", value, "Vector");
}

Signal ValueBuilder::math(std::string op, const Signal &a, const Signal &b) {
    const auto id = graph.add_node(node_type::math);
    static_cast<void>(graph.set_property(id, "Operation", SocketValue::string(std::move(op))));
    static_cast<void>(a.bind(graph, id, "A"));
    static_cast<void>(b.bind(graph, id, "B"));
    return {id, "Value"};
}

Signal ValueBuilder::blend(std::string op, const Signal &a, const Signal &b,
                           const Signal &factor, std::optional<bool> clamp) {
    const auto id = graph.add_node(node_type::mix_color);
    static_cast<void>(graph.set_property(id, "BlendMode", SocketValue::string(std::move(op))));
    static_cast<void>(graph.set_property(id, "ClampFactor", SocketValue::boolean(false)));
    if (clamp) {
        static_cast<void>(graph.set_property(id, "ClampResult", SocketValue::boolean(*clamp)));
    }
    static_cast<void>(a.bind(graph, id, "A"));
    static_cast<void>(b.bind(graph, id, "B"));
    static_cast<void>(factor.bind(graph, id, "Factor"));
    return {id, "Color"};
}

Signal ValueBuilder::transformed(const Signal &direction, const Mat4f &matrix) {
    if (matrix == Mat4f{}) { return direction; }
    const auto combined = graph.add_node(node_type::combine_xyz);
    const auto &e = matrix.elements;
    for (unsigned i = 0; i < 3; ++i) {
        const auto dot = graph.add_node(node_type::vector_math);
        static_cast<void>(graph.set_property(dot, "Operation", SocketValue::string("DOT_PRODUCT")));
        static_cast<void>(direction.bind(graph, dot, "A"));
        static_cast<void>(graph.set_input(
            dot, "B", SocketValue::vector({e[i], e[4u + i], e[8u + i]})));
        Signal component{dot, "Value"};
        if (e[12u + i] != 0.f) { component = math("ADD", component, e[12u + i]); }
        static_cast<void>(component.bind(graph, combined, std::string(1, static_cast<char>('X' + i))));
    }
    return {combined, "Vector"};
}

std::string ValueBuilder::unique_name(std::string_view base) {
    return std::string{base} + "_" + std::to_string(helper_seq++);
}

void ValueBuilder::bind_scalar(NodeId id, std::string_view socket, const ScalarSocket &x) {
    if (x.link) {
        static_cast<void>(graph.connect(*x.link, id, std::string{socket}));
    } else {
        static_cast<void>(graph.set_input(
            id, std::string{socket}, SocketValue::floating(x.value)));
    }
}

OutputRef ValueBuilder::math(
    std::string_view tag,
    std::string_view op,
    std::optional<OutputRef> a_conn,
    float a_val,
    std::optional<OutputRef> b_conn,
    float b_val,
    bool clamp_result) {
    const auto m = graph.add_node(node_type::math, unique_name(tag));
    static_cast<void>(graph.set_property(m, "Operation", SocketValue::string(std::string{op})));
    static_cast<void>(graph.set_property(m, "Clamp", SocketValue::boolean(clamp_result)));
    if (a_conn) static_cast<void>(graph.connect(*a_conn, m, "A"));
    else static_cast<void>(graph.set_input(m, "A", SocketValue::floating(a_val)));
    if (b_conn) static_cast<void>(graph.connect(*b_conn, m, "B"));
    else static_cast<void>(graph.set_input(m, "B", SocketValue::floating(b_val)));
    return {.node = m, .socket = "Value"};
}

OutputRef ValueBuilder::vector_math(
    std::string_view tag,
    std::string_view op,
    std::optional<OutputRef> a_conn,
    Vec3f a_val,
    std::optional<OutputRef> b_conn,
    Vec3f b_val,
    std::optional<OutputRef> c_conn,
    Vec3f c_val,
    std::optional<OutputRef> scale_conn,
    float scale_val) {
    const auto m = graph.add_node(node_type::vector_math, unique_name(tag));
    static_cast<void>(graph.set_property(m, "Operation", SocketValue::string(std::string{op})));
    if (a_conn) static_cast<void>(graph.connect(*a_conn, m, "A"));
    else static_cast<void>(graph.set_input(m, "A", SocketValue::vector(a_val)));
    if (b_conn) static_cast<void>(graph.connect(*b_conn, m, "B"));
    else static_cast<void>(graph.set_input(m, "B", SocketValue::vector(b_val)));
    if (c_conn) static_cast<void>(graph.connect(*c_conn, m, "C"));
    else static_cast<void>(graph.set_input(m, "C", SocketValue::vector(c_val)));
    if (scale_conn) static_cast<void>(graph.connect(*scale_conn, m, "Scale"));
    else static_cast<void>(graph.set_input(m, "Scale", SocketValue::floating(scale_val)));
    return {.node = m, .socket = "Vector"};
}

OutputRef ValueBuilder::uv_vector(std::string_view tag, std::string_view attribute) {
    const auto uv = graph.add_node(node_type::uv_map, unique_name(std::string{tag} + "_uv"));
    if (!attribute.empty()) {
        static_cast<void>(graph.set_property(
            uv, "Attribute", SocketValue::string(std::string{attribute})));
    }
    const auto p2v = graph.add_node(
        node_type::point_to_vector, unique_name(std::string{tag} + "_p2v"));
    static_cast<void>(graph.connect(OutputRef{.node = uv, .socket = "UV"}, p2v, "Point"));
    return {.node = p2v, .socket = "Vector"};
}

OutputRef ValueBuilder::transform_uv(
    std::string_view tag,
    OutputRef base_uv,
    Vec2f trans,
    Vec2f scale,
    float rot_deg) {
    if (trans == Vec2f{0.f, 0.f} && scale == Vec2f{1.f, 1.f} &&
        std::abs(rot_deg) <= 1.0e-6f) {
        return base_uv;
    }
    constexpr float k_deg_to_rad = 3.14159265358979323846f / 180.0f;
    const auto map = graph.add_node(node_type::mapping, unique_name(std::string{tag} + "_map"));
    static_cast<void>(graph.set_property(map, "VectorType", SocketValue::string("POINT")));
    static_cast<void>(graph.set_input(map, "Location", SocketValue::vector({trans.x, trans.y, 0.f})));
    static_cast<void>(graph.set_input(map, "Rotation", SocketValue::vector({0.f, 0.f, rot_deg * k_deg_to_rad})));
    static_cast<void>(graph.set_input(map, "Scale", SocketValue::vector({scale.x, scale.y, 1.f})));
    static_cast<void>(graph.connect(base_uv, map, "Vector"));
    return {.node = map, .socket = "Vector"};
}

TypedOutput ValueBuilder::texture_rgb(
    TypedOutput src, Vec3f scale, Vec3f bias, bool tangent_normal) {
    if (tangent_normal) {
        // Re-encode a signed tangent normal. The tangent normal map
        // consumes 0..1. Fold the inverse encoding into scale and bias
        // so the common (2, -1) transform is an exact no-op.
        scale = {scale.x * .5f, scale.y * .5f, scale.z * .5f};
        bias = {(bias.x + 1.f) * .5f, (bias.y + 1.f) * .5f, (bias.z + 1.f) * .5f};
    }
    if (scale == Vec3f{1.f, 1.f, 1.f} && bias == Vec3f{}) {
        return convert_output(graph, src, SocketType::color, unique_name("rgb"));
    }
    const auto vec = convert_output(graph, src, SocketType::vector, unique_name("tex"));
    const auto mul = graph.add_node(node_type::vector_math, unique_name("texture_rgb"));
    static_cast<void>(graph.set_property(
        mul, "Operation", SocketValue::string("MULTIPLY_ADD")));
    static_cast<void>(graph.connect(vec.ref, mul, "A"));
    static_cast<void>(graph.set_input(mul, "B", SocketValue::vector(scale)));
    static_cast<void>(graph.set_input(mul, "C", SocketValue::vector(bias)));
    return convert_output(graph, TypedOutput{OutputRef{mul, "Vector"}, SocketType::vector},
                          SocketType::color, unique_name("rgb"));
}

TypedOutput ValueBuilder::texture_channel(
    OutputRef src, float scale, float bias) {
    if (scale == 1.f && bias == 0.f) return {src, SocketType::floating};
    const auto mul = graph.add_node(node_type::math, unique_name("texture_channel"));
    static_cast<void>(graph.set_property(
        mul, "Operation", SocketValue::string("MULTIPLY_ADD")));
    static_cast<void>(graph.connect(src, mul, "A"));
    static_cast<void>(graph.set_input(mul, "B", SocketValue::floating(scale)));
    static_cast<void>(graph.set_input(mul, "C", SocketValue::floating(bias)));
    return {OutputRef{mul, "Value"}, SocketType::floating};
}

} // namespace psycles::compiler::graph
