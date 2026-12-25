#include "context.h"

namespace psycles::adapter::usd::graph::detail {

[[nodiscard]] std::optional<OutputRef> BuildContext::lower_preview_surface(
    const Node &node) {
    if (options.albedo_only_override || options.raw_ptex_only_override) {
        const auto em =
            graph.add_node(node_type::emission,
                           unique_name(node.name + "_albedo_only"));
        bind_color_input(
            node, {"diffuseColor"}, em, "Color",
            {0.5f, 0.5f, 0.5f},
            options.raw_ptex_only_override ? ImageColorSpace::data
                                           : ImageColorSpace::srgb);
        static_cast<void>(
            graph.set_input(em, "Strength", SocketValue::floating(1.0f)));
        return OutputRef{em, "Closure"};
    }
    const auto pbr = graph.add_node(node_type::principled_bsdf, node.name);

    // diffuseColor * occlusion
    const auto *occ_in = find_input(node, "occlusion");
    const bool has_occ_conn = occ_in != nullptr && occ_in->connection.has_value();
    const float occ_const = constant_float_or(node, {"occlusion"}, 1.0f);
    if (options.multiply_baked_occlusion && (has_occ_conn || occ_const < 0.9999f)) {
        const auto mul =
            graph.add_node(node_type::multiply_color, node.name + "_occ");
        static_cast<void>(
            graph.set_input(mul, "Factor", SocketValue::floating(1.0f)));
        bind_color_input(node, {"diffuseColor"}, mul, "A",
                         {0.18f, 0.18f, 0.18f}, ImageColorSpace::srgb);
        if (has_occ_conn) {
            if (const auto out =
                    lower_connection(*occ_in->connection, ImageColorSpace::data)) {
                const auto c_occ = convert_output(
                    graph, *out, SocketType::color, node.name + "_occ");
                static_cast<void>(graph.connect(c_occ.ref, mul, "B"));
            }
        } else {
            static_cast<void>(graph.set_input(
                mul, "B",
                SocketValue::color({occ_const, occ_const, occ_const})));
        }
        static_cast<void>(graph.connect(
            OutputRef{.node = mul, .socket = "Color"}, pbr, "BaseColor"));
    } else {
        bind_color_input(node, {"diffuseColor"}, pbr, "BaseColor",
                         {0.18f, 0.18f, 0.18f}, ImageColorSpace::srgb);
    }

    // Specular workflow authors RGB F0 directly (including black).
    // Metalness workflow interpolates between the dielectric response and
    // a metal whose normal and grazing reflectance are both the albedo.
    const auto *workflow =
        resolve_direct_material_input(find_input(node, "useSpecularWorkflow"));
    const bool specular_workflow = workflow && workflow->value &&
        value_as_int(*workflow->value).value_or(0) != 0;
    static_cast<void>(graph.set_property(
        pbr, "ReflectanceModel", SocketValue::string(
            specular_workflow ? "SPECULAR_RGB_F0" : "METAL_CONSTANT_COLOR")));
    if (specular_workflow) {
        static_cast<void>(graph.set_input(
            pbr, "Metallic", SocketValue::floating(0.0f)));
        bind_color_input(node, {"specularColor"}, pbr, "SpecularTint",
                         {0.0f, 0.0f, 0.0f}, ImageColorSpace::srgb);
    } else {
        bind_float_input(node, {"metallic"}, pbr, "Metallic", 0.0f);
    }

    bind_float_input(node, {"roughness"}, pbr, "Roughness", 0.5f);
    bind_float_input(node, {"ior"}, pbr, "IOR", 1.5f);
    bind_float_input(node, {"clearcoat"}, pbr, "CoatWeight", 0.0f);
    bind_float_input(node, {"clearcoatRoughness"}, pbr, "CoatRoughness", 0.01f);

    // Emissive
    const auto *em_in = find_input(node, "emissiveColor");
    const bool em_conn = em_in != nullptr && em_in->connection.has_value();
    Vec3f em_const{0.0f, 0.0f, 0.0f};
    if (em_in != nullptr && em_in->value) {
        em_const = value_as_vec3(*em_in->value).value_or(Vec3f{});
    }
    const bool has_em = em_conn || em_const.x > 0.0f || em_const.y > 0.0f || em_const.z > 0.0f;
    if (has_em) {
        bind_color_input(node, {"emissiveColor"}, pbr, "EmissionColor",
                         {0.0f, 0.0f, 0.0f}, ImageColorSpace::srgb);
        static_cast<void>(graph.set_input(
            pbr, "EmissionStrength", SocketValue::floating(1.0f)));
    } else {
        static_cast<void>(graph.set_input(
            pbr, "EmissionStrength", SocketValue::floating(0.0f)));
    }

    // USD's default transparent mode replaces diffuse response with
    // refraction. Only presence and positive thresholds remove coverage.
    const float op_thresh = constant_float_or(node, {"opacityThreshold"}, 0.0f);
    if (op_thresh > 0.0f) {
        const auto cmp =
            graph.add_node(node_type::math, node.name + "_opthresh");
        static_cast<void>(graph.set_property(
            cmp, "Operation", SocketValue::string("LESS_THAN")));
        static_cast<void>(
            graph.set_property(cmp, "Clamp", SocketValue::boolean(false)));
        bind_float_input(node, {"opacity"}, cmp, "A", 1.0f);
        static_cast<void>(graph.set_input(
            cmp, "B", SocketValue::floating(op_thresh)));
        // Equality is inside the cutout. Compare directly, including at
        // exact floating-point texture values, without an epsilon.
        const auto keep =
            graph.add_node(node_type::math, node.name + "_coverage");
        static_cast<void>(graph.set_property(
            keep, "Operation", SocketValue::string("SUBTRACT")));
        static_cast<void>(graph.set_input(keep, "A", SocketValue::floating(1.0f)));
        static_cast<void>(graph.connect(OutputRef{cmp, "Value"}, keep, "B"));
        static_cast<void>(graph.connect(OutputRef{keep, "Value"}, pbr, "Alpha"));
    } else {
        const auto *mode = resolve_direct_material_input(find_input(node, "opacityMode"));
        const auto *opacity = find_input(node, "opacity");
        const bool presence = mode && mode->value &&
            (value_as_string(*mode->value) == "presence" ||
             value_as_int(*mode->value).value_or(0) == 1);
        if (!presence && opacity &&
            (opacity->connection || constant_float_or(node, {"opacity"}, 1.0f) < 1.0f)) {
            static_cast<void>(graph.set_property(
                pbr, "AlphaMode", SocketValue::string("TRANSMISSION")));
        }
        bind_float_input(node, {"opacity"}, pbr, "Alpha", 1.0f);
    }

    // UsdPreviewSurface normals are signed tangent-space vectors.
    if (const auto *input = resolve_direct_material_input(find_input(node, "normal"))) {
        std::optional<TypedOutput> normal;
        if (input->connection) {
            const auto &conn = *input->connection;
            const auto *source = network.find_node(conn.node);
            if (source && source->shader_id == "UsdUVTexture" && conn.output == "rgb") {
                normal = lower_image_texture(*source, conn.output, ImageColorSpace::data, true);
            } else if (const auto value = lower_connection(conn, ImageColorSpace::data)) {
                normal = value->type == SocketType::normal
                    ? *value : texture_rgb(*value, {1.f, 1.f, 1.f}, {}, true);
            }
        } else if (input->value) {
            if (const auto n = value_as_vec3(*input->value);
                n && *n != Vec3f{0.f, 0.f, 1.f}) {
                const auto color = graph.add_node(node_type::constant_color,
                                                  unique_name("tangent_normal"));
                static_cast<void>(graph.set_input(color, "Color", SocketValue::color({
                    (n->x + 1.f) * .5f, (n->y + 1.f) * .5f, (n->z + 1.f) * .5f})));
                normal = TypedOutput{OutputRef{color, "Color"}, SocketType::color};
            }
        }
        if (normal && normal->type != SocketType::normal) {
            const auto nmap = graph.add_node(node_type::normal_map, node.name + "_nmap");
            bind_tangent_uv(nmap, input);
            static_cast<void>(graph.set_property(
                nmap, "Space", SocketValue::string("TANGENT")));
            static_cast<void>(graph.set_property(
                nmap, "Convention", SocketValue::string("OPENGL")));
            static_cast<void>(graph.set_property(
                nmap, "Base", SocketValue::string("ORIGINAL")));
            static_cast<void>(graph.connect(normal->ref, nmap, "Color"));
            normal = TypedOutput{OutputRef{nmap, "Normal"}, SocketType::normal};
        }
        if (normal) {
            static_cast<void>(graph.connect(normal->ref, pbr, "Normal"));
        }
    }

    return OutputRef{.node = pbr, .socket = "Closure"};
}

[[nodiscard]] OutputRef BuildContext::reorient_normal(OutputRef base, OutputRef grain) {
    // Reoriented normal mapping. Rotate the detail vector from +Z
    // onto the primary normal. Multiply through by (1 + base.z)
    // before normalizing to avoid a division at grazing angles.
    const auto axis = add_vec_math_op("base_axis", "ADD", base, {},
                                      std::nullopt, {0.f, 0.f, 1.f});
    const auto reflected = add_vec_math_op("detail_axis", "MULTIPLY", grain, {},
                                           std::nullopt, {-1.f, -1.f, 1.f});
    auto dot = add_vec_math_op("axis_dot", "DOT_PRODUCT", axis, {}, reflected, {});
    dot.socket = "Value";
    auto z = add_vec_math_op("axis_z", "DOT_PRODUCT", axis, {},
                             std::nullopt, {0.f, 0.f, 1.f});
    z.socket = "Value";
    const auto a = add_vec_math_op("project", "SCALE", axis, {}, std::nullopt,
                                   {}, std::nullopt, {}, dot);
    const auto b = add_vec_math_op("tangent", "SCALE", reflected, {}, std::nullopt,
                                   {}, std::nullopt, {}, z);
    const auto rotated = add_vec_math_op("reorient", "SUBTRACT", a, {}, b, {});
    return add_vec_math_op("combined_normal", "NORMALIZE", rotated, {},
                                     std::nullopt, {});
}

} // namespace psycles::adapter::usd::graph::detail
