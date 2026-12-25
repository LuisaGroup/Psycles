#include "context.h"

namespace psycles::adapter::usd::graph::detail {

[[nodiscard]] std::optional<TypedOutput> BuildContext::lower_pxr_ptexture(
    const Node &node,
    std::string_view out_name,
    PtexFallback fallback) {
    const Vec3f missing =
        resolved_constant_vec3(node, {"missingColor"})
            .value_or(Vec3f{0.5f, 0.5f, 0.5f});

    if (!options.enable_ptex_textures) {
        if (options.strict) {
            add_error("Strict mode rejected Ptex shader '" + node.name +
                          "' while Ptex textures are disabled",
                      node.name, "filename");
            return std::nullopt;
        }
        const auto fallback_col = fallback == PtexFallback::base_color
                                      ? ptex_base_color.value_or(missing)
                                      : missing;
        const auto col = lower_color_value(
            node, {"missingColor"}, fallback_col, ImageColorSpace::data);
        return extract_channel_output(
            col.ref.node, col.ref.socket, node.name + "_ptex_fb", out_name);
    }

    const auto asset_path = resolved_asset_path(node, {"filename", "file"});
    if (!asset_path || asset_path->empty()) {
        if (options.strict) {
            add_error("Strict mode rejected Ptex shader '" + node.name +
                          "' with missing filename",
                      node.name, "filename");
            return std::nullopt;
        }
        const auto cid = graph.add_node(
            node_type::constant_color, ops.unique_name(node.name + "_ptex_empty"));
        static_cast<void>(
            graph.set_input(cid, "Color", SocketValue::color(missing)));
        return extract_channel_output(
            cid, "Color", node.name + "_ptex_empty", out_name);
    }

    const std::int64_t linearize =
        resolved_constant_int(node, {"linearize"}).value_or(0);
    ImageColorSpace cs = ImageColorSpace::data;
    if (node.shader_id == "HwPtexTexture_1") {
        cs = ImageColorSpace::srgb;
        if (const auto *cs_in =
                find_any_input(node, {"sourceColorSpace", "colorspace"});
            cs_in != nullptr && cs_in->value) {
            const auto v = to_lower(value_as_string(*cs_in->value).value_or(""));
            if (v == "raw" || v == "non-color" || v == "lin_rec709") {
                cs = ImageColorSpace::data;
            } else if (v == "srgb") {
                cs = ImageColorSpace::srgb;
            }
        }
    } else {
        cs = (linearize != 0) ? ImageColorSpace::srgb : ImageColorSpace::data;
    }
    if (options.raw_ptex_only_override) {
        cs = ImageColorSpace::data;
    }
    const auto image_id = resolve_image(*asset_path, cs, node.name);
    if (!image_id) {
        return std::nullopt;
    }
    NodeId tex_id{};
    if (const auto it = tex_nodes.find(node.name); it != tex_nodes.end()) {
        tex_id = it->second;
    } else {
        tex_id = graph.add_node(node_type::image_texture, node.name);
        static_cast<void>(graph.set_property(
            tex_id, "Image", SocketValue::unsigned_integer(image_id->value)));
        static_cast<void>(graph.set_property(
            tex_id, "ColorSpace",
            SocketValue::string(cs == ImageColorSpace::srgb ? "sRGB" : "Non-Color")));
        static_cast<void>(graph.set_property(
            tex_id, "Extension", SocketValue::string("EXTEND")));
        static_cast<void>(graph.set_property(
            tex_id, "Interpolation", SocketValue::string("Linear")));
        static_cast<void>(graph.set_property(
            tex_id, "Projection", SocketValue::string("PTEX")));
        static_cast<void>(graph.set_property(
            tex_id, "ProjectionBlend", SocketValue::floating(0.0f)));
        static_cast<void>(graph.set_property(
            tex_id, "UnassociateAlpha", SocketValue::boolean(false)));
        const auto uv = graph.add_node(
            node_type::uv_map, ops.unique_name(node.name + "_uv"));
        const auto p2v = graph.add_node(
            node_type::point_to_vector, ops.unique_name(node.name + "_p2v"));
        static_cast<void>(graph.connect(
            OutputRef{.node = uv, .socket = "UV"}, p2v, "Point"));
        static_cast<void>(graph.connect(
            OutputRef{.node = p2v, .socket = "Vector"}, tex_id, "Vector"));
        tex_nodes.emplace(node.name, tex_id);
    }
    return extract_channel_output(tex_id, "Color", node.name, out_name);
}

[[nodiscard]] std::optional<TypedOutput> BuildContext::lower_pxr_color_correct(
    const Node &node,
    std::string_view out_name,
    ImageColorSpace suggested_cs,
    PtexFallback fallback) {
    const Vec3f gamma_vec =
        resolved_constant_vec3(node, {"gamma"})
            .value_or(Vec3f{1.0f, 1.0f, 1.0f});
    const bool uniform =
        std::abs(gamma_vec.x - gamma_vec.y) <= 1.0e-5f &&
        std::abs(gamma_vec.y - gamma_vec.z) <= 1.0e-5f;
    const bool is_identity =
        uniform && std::abs(gamma_vec.x - 1.0f) <= 1.0e-5f;

    if (is_identity || options.raw_ptex_only_override) {
        const auto *in = find_any_input(node, {"inputRGB", "input"});
        if (in != nullptr && in->connection) {
            if (const auto out =
                    lower_connection(*in->connection, suggested_cs, fallback)) {
                const auto col = convert_output(
                    graph, *out, SocketType::color, node.name);
                return extract_channel_output(
                    col.ref.node, col.ref.socket, node.name, out_name);
            }
        }
        const auto col = lower_color_value(
            node, {"inputRGB", "input"}, {0.5f, 0.5f, 0.5f},
            ImageColorSpace::data, fallback);
        return extract_channel_output(col.ref.node, col.ref.socket, node.name, out_name);
    }

    if (uniform) {
        const float inv_gamma = 1.0f / std::max(gamma_vec.x, 1.0e-5f);
        const auto gnode = graph.add_node(
            node_type::gamma_color, ops.unique_name(node.name));
        bind_color_input(node, {"inputRGB", "input"}, gnode, "Color",
                         {0.5f, 0.5f, 0.5f}, ImageColorSpace::data, fallback);
        static_cast<void>(graph.set_input(
            gnode, "Gamma", SocketValue::floating(inv_gamma)));
        return extract_channel_output(gnode, "Color", node.name, out_name);
    }

    const auto sep = graph.add_node(
        node_type::separate_color, ops.unique_name(node.name + "_sep"));
    bind_color_input(node, {"inputRGB", "input"}, sep, "Color",
                     {0.5f, 0.5f, 0.5f}, ImageColorSpace::data, fallback);
    const auto comb = graph.add_node(
        node_type::combine_color, ops.unique_name(node.name + "_comb"));
    const std::array<std::pair<std::string_view, float>, 3u> chans{{
        {"R", gamma_vec.x},
        {"G", gamma_vec.y},
        {"B", gamma_vec.z},
    }};
    for (const auto &[cname, g] : chans) {
        const auto pw = graph.add_node(
            node_type::math, ops.unique_name(node.name + "_pw"));
        static_cast<void>(
            graph.set_property(pw, "Operation", SocketValue::string("POWER")));
        static_cast<void>(
            graph.set_property(pw, "Clamp", SocketValue::boolean(false)));
        static_cast<void>(graph.connect(
            OutputRef{.node = sep, .socket = std::string{cname}}, pw, "A"));
        static_cast<void>(graph.set_input(
            pw, "B", SocketValue::floating(1.0f / std::max(g, 1.0e-5f))));
        static_cast<void>(graph.connect(
            OutputRef{.node = pw, .socket = "Value"}, comb, std::string{cname}));
    }
    return extract_channel_output(comb, "Color", node.name, out_name);
}

[[nodiscard]] std::optional<TypedOutput> BuildContext::lower_pxr_blend(
    const Node &node,
    std::string_view out_name,
    ImageColorSpace suggested_cs,
    PtexFallback fallback) {
    const std::int64_t op =
        resolved_constant_int(node, {"operation"}).value_or(19);
    std::string blend_mode = "MIX";
    switch (op) {
        case 0:
            blend_mode = "ADD";
            break;
        case 18:
            blend_mode = "MULTIPLY";
            break;
        case 19:
        default:
            blend_mode = "MIX";
            break;
    }
    const auto mix = graph.add_node(
        node_type::mix_color, ops.unique_name(node.name));
    static_cast<void>(graph.set_property(
        mix, "BlendMode", SocketValue::string(blend_mode)));
    static_cast<void>(
        graph.set_property(mix, "ClampFactor", SocketValue::boolean(true)));
    static_cast<void>(
        graph.set_property(mix, "ClampResult", SocketValue::boolean(false)));
    bind_float_input(node, {"topA"}, mix, "Factor", 1.0f);
    bind_color_input(node, {"bottomRGB"}, mix, "A",
                     {0.0f, 0.0f, 0.0f}, suggested_cs, fallback);
    bind_color_input(node, {"topRGB"}, mix, "B",
                     {0.0f, 0.0f, 0.0f}, suggested_cs, fallback);
    return extract_channel_output(mix, "Color", node.name, out_name);
}

[[nodiscard]] std::optional<TypedOutput> BuildContext::lower_pxr_to_float3(
    const Node &node,
    std::string_view out_name) {
    const auto comb = graph.add_node(
        node_type::combine_color, ops.unique_name(node.name));
    bind_float_input(node, {"inputR", "input"}, comb, "R", 0.0f);
    bind_float_input(node, {"inputG", "input"}, comb, "G", 0.0f);
    bind_float_input(node, {"inputB", "input"}, comb, "B", 0.0f);
    return extract_channel_output(comb, "Color", node.name, out_name);
}

[[nodiscard]] std::optional<TypedOutput> BuildContext::lower_pxr_bump(
    const Node &node) {
    const auto bump = graph.add_node(
        node_type::bump, ops.unique_name(node.name));
    static_cast<void>(
        graph.set_property(bump, "Invert", SocketValue::boolean(false)));
    static_cast<void>(
        graph.set_property(bump, "UseObjectSpace", SocketValue::boolean(false)));
    static_cast<void>(
        graph.set_input(bump, "Strength", SocketValue::floating(1.0f)));
    bind_float_input(node, {"inputBump"}, bump, "Height", 0.0f);
    const float mpu =
        options.meters_per_unit > 0.0f ? options.meters_per_unit : 1.0f;
    if (std::abs(mpu - 1.0f) <= 1.0e-5f) {
        bind_float_input(node, {"scale"}, bump, "Distance", 1.0f);
    } else if (const auto sc = resolved_constant_float(node, {"scale"})) {
        static_cast<void>(graph.set_input(
            bump, "Distance", SocketValue::floating(*sc * mpu)));
    } else if (has_resolvable_connection(node, {"scale"})) {
        const auto *sc_in = find_any_input(node, {"scale"});
        if (const auto out =
                lower_connection(*sc_in->connection, ImageColorSpace::data)) {
            const auto flt = convert_output(
                graph, *out, SocketType::floating, node.name + "_sc");
            const auto mul = graph.add_node(
                node_type::math, ops.unique_name(node.name + "_mpu"));
            static_cast<void>(graph.set_property(
                mul, "Operation", SocketValue::string("MULTIPLY")));
            static_cast<void>(graph.set_property(
                mul, "Clamp", SocketValue::boolean(false)));
            static_cast<void>(graph.connect(flt.ref, mul, "A"));
            static_cast<void>(
                graph.set_input(mul, "B", SocketValue::floating(mpu)));
            static_cast<void>(graph.connect(
                OutputRef{.node = mul, .socket = "Value"}, bump, "Distance"));
        } else {
            static_cast<void>(graph.set_input(
                bump, "Distance", SocketValue::floating(mpu)));
        }
    } else {
        static_cast<void>(graph.set_input(
            bump, "Distance", SocketValue::floating(mpu)));
    }
    bool normal_linked = false;
    if (has_resolvable_connection(node, {"inputN"})) {
        const auto *nin = find_any_input(node, {"inputN"});
        if (const auto out =
                lower_connection(*nin->connection, ImageColorSpace::data)) {
            const auto nrm = convert_output(
                graph, *out, SocketType::normal, node.name + "_nrm");
            static_cast<void>(graph.connect(nrm.ref, bump, "Normal"));
            normal_linked = true;
        }
    }
    static_cast<void>(graph.set_property(
        bump, "NormalLinked", SocketValue::boolean(normal_linked)));
    return TypedOutput{
        OutputRef{.node = bump, .socket = "Normal"},
        SocketType::normal};
}

void BuildContext::bind_scalar_tinted_color(
    const Node &node,
    std::initializer_list<std::string_view> tint_names,
    std::initializer_list<std::string_view> base_names,
    NodeId target_node,
    std::string_view target_socket) {
    const auto *t_in = find_any_input(node, tint_names);
    if (t_in == nullptr) {
        static_cast<void>(graph.set_input(
            target_node, std::string{target_socket},
            SocketValue::color({1.0f, 1.0f, 1.0f})));
        return;
    }
    if (const auto t_const = resolved_constant_float(node, tint_names)) {
        if (*t_const <= 1.0e-5f) {
            static_cast<void>(graph.set_input(
                target_node, std::string{target_socket},
                SocketValue::color({1.0f, 1.0f, 1.0f})));
            return;
        }
        const auto mix = graph.add_node(
            node_type::mix_color,
            ops.unique_name(node.name + "_" + std::string{target_socket}));
        static_cast<void>(
            graph.set_property(mix, "BlendMode", SocketValue::string("MIX")));
        static_cast<void>(
            graph.set_property(mix, "ClampFactor", SocketValue::boolean(true)));
        static_cast<void>(
            graph.set_input(mix, "Factor",
                            SocketValue::floating(std::clamp(*t_const, 0.0f, 1.0f))));
        static_cast<void>(
            graph.set_input(mix, "A", SocketValue::color({1.0f, 1.0f, 1.0f})));
        bind_color_input(node, base_names, mix, "B",
                         {0.5f, 0.5f, 0.5f}, ImageColorSpace::data);
        static_cast<void>(graph.connect(
            OutputRef{.node = mix, .socket = "Color"},
            target_node, std::string{target_socket}));
        return;
    }
    if (t_in->connection && has_resolvable_connection(node, tint_names)) {
        if (const auto out =
                lower_connection(*t_in->connection, ImageColorSpace::data)) {
            if (out->type == SocketType::color) {
                static_cast<void>(graph.connect(
                    out->ref, target_node, std::string{target_socket}));
                return;
            }
            const auto f_out = convert_output(
                graph, *out, SocketType::floating, node.name + "_tint");
            const auto mix = graph.add_node(
                node_type::mix_color,
                ops.unique_name(node.name + "_" + std::string{target_socket}));
            static_cast<void>(
                graph.set_property(mix, "BlendMode", SocketValue::string("MIX")));
            static_cast<void>(
                graph.set_property(mix, "ClampFactor", SocketValue::boolean(true)));
            static_cast<void>(graph.connect(f_out.ref, mix, "Factor"));
            static_cast<void>(
                graph.set_input(mix, "A", SocketValue::color({1.0f, 1.0f, 1.0f})));
            bind_color_input(node, base_names, mix, "B",
                             {0.5f, 0.5f, 0.5f}, ImageColorSpace::data);
            static_cast<void>(graph.connect(
                OutputRef{.node = mix, .socket = "Color"},
                target_node, std::string{target_socket}));
            return;
        }
    }
    static_cast<void>(graph.set_input(
        target_node, std::string{target_socket},
        SocketValue::color({1.0f, 1.0f, 1.0f})));
}

[[nodiscard]] std::optional<OutputRef> BuildContext::lower_pxr_disney_bsdf(
    const Node &node) {
    if (options.albedo_only_override || options.raw_ptex_only_override) {
        const auto em =
            graph.add_node(node_type::emission,
                           ops.unique_name(node.name + "_albedo_only"));
        bind_color_input(node, {"baseColor"}, em, "Color",
                         {0.5f, 0.5f, 0.5f}, ImageColorSpace::data);
        static_cast<void>(
            graph.set_input(em, "Strength", SocketValue::floating(1.0f)));
        return OutputRef{em, "Closure"};
    }
    const auto pbr = graph.add_node(node_type::principled_bsdf, node.name);

    bind_color_input(node, {"baseColor"}, pbr, "BaseColor",
                     {0.5f, 0.5f, 0.5f}, ImageColorSpace::data);
    bind_float_input(node, {"metallic"}, pbr, "Metallic", 0.0f);
    bind_float_input(node, {"roughness"}, pbr, "Roughness", 0.5f);
    bind_float_input(node, {"ior"}, pbr, "IOR", 1.5f);
    bind_float_input(node, {"anisotropic"}, pbr, "Anisotropic", 0.0f);
    bind_scalar_tinted_color(
        node, {"specularTint"}, {"baseColor"}, pbr, "SpecularTint");
    static_cast<void>(graph.set_input(
        pbr, "SheenRoughness", SocketValue::floating(0.25f)));
    constexpr float kDisneySheenWeightScale = 0.07f;
    if (const auto sh = resolved_constant_float(node, {"sheen"})) {
        static_cast<void>(graph.set_input(
            pbr, "SheenWeight",
            SocketValue::floating(std::max(0.0f, *sh) * kDisneySheenWeightScale)));
    } else if (has_resolvable_connection(node, {"sheen"})) {
        const auto *sh_in = find_any_input(node, {"sheen"});
        if (const auto out =
                lower_connection(*sh_in->connection, ImageColorSpace::data)) {
            const auto flt = convert_output(
                graph, *out, SocketType::floating, node.name + "_sh");
            const auto mul = graph.add_node(
                node_type::math, ops.unique_name(node.name + "_shw"));
            static_cast<void>(graph.set_property(
                mul, "Operation", SocketValue::string("MULTIPLY")));
            static_cast<void>(graph.set_property(
                mul, "Clamp", SocketValue::boolean(false)));
            static_cast<void>(graph.connect(flt.ref, mul, "A"));
            static_cast<void>(graph.set_input(
                mul, "B", SocketValue::floating(kDisneySheenWeightScale)));
            static_cast<void>(graph.connect(
                OutputRef{.node = mul, .socket = "Value"}, pbr, "SheenWeight"));
        } else {
            static_cast<void>(graph.set_input(
                pbr, "SheenWeight", SocketValue::floating(0.0f)));
        }
    } else {
        static_cast<void>(graph.set_input(
            pbr, "SheenWeight", SocketValue::floating(0.0f)));
    }
    bind_scalar_tinted_color(
        node, {"sheenTint"}, {"baseColor"}, pbr, "SheenTint");
    bind_float_input(node, {"clearcoat"}, pbr, "CoatWeight", 0.0f);

    if (const auto ccg = resolved_constant_float(node, {"clearcoatGloss"})) {
        static_cast<void>(graph.set_input(
            pbr, "CoatRoughness",
            SocketValue::floating(std::clamp(1.0f - *ccg, 0.0f, 1.0f))));
    } else if (has_resolvable_connection(node, {"clearcoatGloss"})) {
        const auto *cc_in = find_any_input(node, {"clearcoatGloss"});
        if (const auto out =
                lower_connection(*cc_in->connection, ImageColorSpace::data)) {
            const auto flt = convert_output(
                graph, *out, SocketType::floating, node.name + "_ccg");
            const auto sub = graph.add_node(
                node_type::math, ops.unique_name(node.name + "_ccr"));
            static_cast<void>(
                graph.set_property(sub, "Operation", SocketValue::string("SUBTRACT")));
            static_cast<void>(
                graph.set_property(sub, "Clamp", SocketValue::boolean(true)));
            static_cast<void>(
                graph.set_input(sub, "A", SocketValue::floating(1.0f)));
            static_cast<void>(graph.connect(flt.ref, sub, "B"));
            static_cast<void>(graph.connect(
                OutputRef{.node = sub, .socket = "Value"}, pbr, "CoatRoughness"));
        }
    } else {
        static_cast<void>(graph.set_input(
            pbr, "CoatRoughness", SocketValue::floating(0.0f)));
    }

    bind_float_input(node, {"specTrans"}, pbr, "TransmissionWeight", 0.0f);
    bind_float_input(node, {"opacity"}, pbr, "Alpha", 1.0f);

    bool is_thin = false;
    if (const auto *thin_in = resolve_direct_material_input(
            find_any_input(node, {"isThin"}));
        thin_in != nullptr && thin_in->value) {
        is_thin = value_as_bool(*thin_in->value).value_or(false);
    }
    static_cast<void>(graph.set_input(
        pbr, "ThinWall", SocketValue::boolean(is_thin)));

    std::optional<OutputRef> normal_ref;
    if (has_resolvable_connection(node, {"bumpNormal", "normal"})) {
        const auto *n_in = find_any_input(node, {"bumpNormal", "normal"});
        if (const auto out =
                lower_connection(*n_in->connection, ImageColorSpace::data)) {
            const auto nrm = convert_output(
                graph, *out, SocketType::normal, node.name + "_nrm");
            normal_ref = nrm.ref;
            static_cast<void>(graph.connect(nrm.ref, pbr, "Normal"));
        }
    }

    // Diffuse transmission -> blend Principled BSDF with Translucent BSDF
    const auto dt_const = resolved_constant_float(node, {"diffTrans"});
    const bool dt_dynamic =
        !dt_const.has_value() && has_resolvable_connection(node, {"diffTrans"});
    if ((dt_const && *dt_const > 1.0e-5f) || dt_dynamic) {
        const auto trans = graph.add_node(
            node_type::translucent_bsdf, ops.unique_name(node.name + "_trans"));
        const bool has_tc =
            has_resolvable_connection(node, {"transColor"}) ||
            resolved_constant_vec3(node, {"transColor"}).has_value();
        if (has_tc) {
            bind_color_input(node, {"transColor"}, trans, "Color",
                             {0.5f, 0.5f, 0.5f}, ImageColorSpace::data);
        } else {
            bind_color_input(node, {"baseColor"}, trans, "Color",
                             {0.5f, 0.5f, 0.5f}, ImageColorSpace::data);
        }
        if (normal_ref) {
            static_cast<void>(
                graph.connect(*normal_ref, trans, "Normal"));
        }
        const auto mix = graph.add_node(
            node_type::mix_closure, ops.unique_name(node.name + "_dtmix"));
        if (dt_const) {
            static_cast<void>(graph.set_input(
                mix, "Factor",
                SocketValue::floating(std::clamp(*dt_const * 0.5f, 0.0f, 1.0f))));
        } else {
            const auto *dt_in = find_any_input(node, {"diffTrans"});
            if (const auto out =
                    lower_connection(*dt_in->connection, ImageColorSpace::data)) {
                const auto flt = convert_output(
                    graph, *out, SocketType::floating, node.name + "_dt");
                const auto mul = graph.add_node(
                    node_type::math, ops.unique_name(node.name + "_dthalf"));
                static_cast<void>(graph.set_property(
                    mul, "Operation", SocketValue::string("MULTIPLY")));
                static_cast<void>(
                    graph.set_property(mul, "Clamp", SocketValue::boolean(true)));
                static_cast<void>(graph.connect(flt.ref, mul, "A"));
                static_cast<void>(
                    graph.set_input(mul, "B", SocketValue::floating(0.5f)));
                static_cast<void>(graph.connect(
                    OutputRef{.node = mul, .socket = "Value"}, mix, "Factor"));
            } else {
                static_cast<void>(graph.set_input(
                    mix, "Factor", SocketValue::floating(0.0f)));
            }
        }
        static_cast<void>(graph.connect(
            OutputRef{.node = pbr, .socket = "Closure"}, mix, "A"));
        static_cast<void>(graph.connect(
            OutputRef{.node = trans, .socket = "Closure"}, mix, "B"));
        return OutputRef{.node = mix, .socket = "Closure"};
    }

    return OutputRef{.node = pbr, .socket = "Closure"};
}

void BuildContext::bind_pxr_lobe(const Node &node, std::string_view color,
                   std::string_view gain, NodeId target,
                   std::string_view socket, Vec3f base, float scale) {
    const auto v = resolved_constant_float(node, {gain});
    if (v.value_or(scale) == 1.0f &&
        (v || !has_resolvable_connection(node, {gain}))) {
        bind_color_input(node, {color}, target, socket, base, ImageColorSpace::data);
        return;
    }
    const auto mul = graph.add_node(
        node_type::multiply_color, ops.unique_name(node.name + "_" + std::string{gain}));
    bind_color_input(node, {color}, mul, "A", base, ImageColorSpace::data);
    bind_color_input(node, {gain}, mul, "B", {scale, scale, scale}, ImageColorSpace::data);
    static_cast<void>(graph.connect(
        OutputRef{.node = mul, .socket = "Color"}, target, std::string{socket}));
}

[[nodiscard]] std::optional<OutputRef> BuildContext::lower_pxr_surface(
    const Node &node) {
    if (options.albedo_only_override || options.raw_ptex_only_override) {
        const auto em =
            graph.add_node(node_type::emission,
                           ops.unique_name(node.name + "_albedo_only"));
        bind_color_input(node, {"diffuseColor"}, em, "Color",
                         {0.5f, 0.5f, 0.5f}, ImageColorSpace::data);
        static_cast<void>(
            graph.set_input(em, "Strength", SocketValue::floating(1.0f)));
        return OutputRef{em, "Closure"};
    }
    const auto enabled = [&](std::string_view name, float fallback) {
        const auto v = resolved_constant_float(node, {name});
        return v ? *v > 0.0f
                 : (fallback > 0.0f || has_resolvable_connection(node, {name}));
    };
    const bool refract = enabled("refractionGain", 0.0f);
    const float default_reflection = refract ? 1.0f : 0.0f;
    const bool reflect = enabled("reflectionGain", default_reflection);
    const bool glass_inputs = find_any_input(node, {"reflectionGain", "refractionGain"}) != nullptr;
    const bool two_sided = resolved_constant_float(
        node, {"diffuseDoubleSided"}).value_or(0.0f) != 0.0f;
    const bool has_interface = reflect || refract;
    const bool diffuse = enabled("diffuseGain", 1.0f);
    const bool dtrans = two_sided && enabled("diffuseTransmitGain", 0.0f);
    const bool has_under = diffuse || dtrans;

    std::optional<OutputRef> normal;
    if (const auto *n = find_any_input(node, {"bumpNormal", "normal"});
        n != nullptr && n->connection) {
        if (const auto o = lower_connection(*n->connection, ImageColorSpace::data)) {
            normal = convert_output(graph, *o, SocketType::normal, node.name + "_nrm").ref;
        }
    }

    float inv_s_const = 1.0f;
    std::optional<OutputRef> inv_s_color;
    std::optional<OutputRef> under_weight_color;
    if (has_interface && has_under) {
        float const_sum = 0.0f;
        std::vector<OutputRef> dyn_terms;
        const auto accum_gain = [&](bool active, std::string_view name, float fallback) {
            if (!active) { return; }
            if (const auto v = resolved_constant_float(node, {name})) {
                const_sum += std::max(0.0f, *v);
                return;
            }
            if (has_resolvable_connection(node, {name})) {
                if (const auto *in = find_any_input(node, {name}); in && in->connection) {
                    if (const auto out = lower_connection(*in->connection, ImageColorSpace::data)) {
                        const auto flt = convert_output(
                            graph, *out, SocketType::floating, node.name + "_" + std::string{name});
                        const auto pos = graph.add_node(
                            node_type::math, ops.unique_name(node.name + "_" + std::string{name} + "_pos"));
                        static_cast<void>(graph.set_property(
                            pos, "Operation", SocketValue::string("MAXIMUM")));
                        static_cast<void>(graph.set_property(
                            pos, "Clamp", SocketValue::boolean(false)));
                        static_cast<void>(graph.connect(flt.ref, pos, "A"));
                        static_cast<void>(graph.set_input(
                            pos, "B", SocketValue::floating(0.0f)));
                        dyn_terms.push_back(OutputRef{.node = pos, .socket = "Value"});
                        return;
                    }
                }
            }
            const_sum += std::max(0.0f, fallback);
        };
        accum_gain(refract, "refractionGain", 0.0f);
        accum_gain(diffuse, "diffuseGain", 1.0f);
        accum_gain(dtrans, "diffuseTransmitGain", 0.0f);

        std::optional<OutputRef> inv_s_dyn;
        if (dyn_terms.empty()) {
            inv_s_const = 1.0f / std::max(1.0f, const_sum);
        } else {
            OutputRef sum_ref = dyn_terms[0];
            for (std::size_t i = 1; i < dyn_terms.size(); ++i) {
                const auto add = graph.add_node(
                    node_type::math, ops.unique_name(node.name + "_sg_add"));
                static_cast<void>(graph.set_property(
                    add, "Operation", SocketValue::string("ADD")));
                static_cast<void>(graph.set_property(
                    add, "Clamp", SocketValue::boolean(false)));
                static_cast<void>(graph.connect(sum_ref, add, "A"));
                static_cast<void>(graph.connect(dyn_terms[i], add, "B"));
                sum_ref = OutputRef{.node = add, .socket = "Value"};
            }
            if (const_sum > 0.0f) {
                const auto add = graph.add_node(
                    node_type::math, ops.unique_name(node.name + "_sg_cadd"));
                static_cast<void>(graph.set_property(
                    add, "Operation", SocketValue::string("ADD")));
                static_cast<void>(graph.set_property(
                    add, "Clamp", SocketValue::boolean(false)));
                static_cast<void>(graph.connect(sum_ref, add, "A"));
                static_cast<void>(graph.set_input(
                    add, "B", SocketValue::floating(const_sum)));
                sum_ref = OutputRef{.node = add, .socket = "Value"};
            }
            const auto total = graph.add_node(
                node_type::math, ops.unique_name(node.name + "_sg_max"));
            static_cast<void>(graph.set_property(
                total, "Operation", SocketValue::string("MAXIMUM")));
            static_cast<void>(graph.set_property(
                total, "Clamp", SocketValue::boolean(false)));
            static_cast<void>(graph.connect(sum_ref, total, "A"));
            static_cast<void>(graph.set_input(
                total, "B", SocketValue::floating(1.0f)));
            const auto inv = graph.add_node(
                node_type::math, ops.unique_name(node.name + "_sg_inv"));
            static_cast<void>(graph.set_property(
                inv, "Operation", SocketValue::string("DIVIDE")));
            static_cast<void>(graph.set_property(
                inv, "Clamp", SocketValue::boolean(false)));
            static_cast<void>(graph.set_input(
                inv, "A", SocketValue::floating(1.0f)));
            static_cast<void>(graph.connect(
                OutputRef{.node = total, .socket = "Value"}, inv, "B"));
            inv_s_dyn = OutputRef{.node = inv, .socket = "Value"};
            if (refract) {
                inv_s_color = convert_output(
                    graph, TypedOutput{.ref = *inv_s_dyn, .type = SocketType::floating},
                    SocketType::color, node.name + "_invs").ref;
            }
        }

        const auto fres = graph.add_node(
            node_type::fresnel, ops.unique_name(node.name + "_fres"));
        bind_float_input(node, {"glassIor", "ior"}, fres, "IOR", 1.5f);
        if (normal) {
            static_cast<void>(graph.connect(*normal, fres, "Normal"));
            static_cast<void>(graph.set_property(
                fres, "NormalLinked", SocketValue::boolean(true)));
        }
        const auto omf = graph.add_node(
            node_type::math, ops.unique_name(node.name + "_omf"));
        static_cast<void>(graph.set_property(
            omf, "Operation", SocketValue::string("SUBTRACT")));
        static_cast<void>(graph.set_property(
            omf, "Clamp", SocketValue::boolean(true)));
        static_cast<void>(graph.set_input(
            omf, "A", SocketValue::floating(1.0f)));
        static_cast<void>(graph.connect(
            OutputRef{.node = fres, .socket = "Factor"}, omf, "B"));
        OutputRef under_f{.node = omf, .socket = "Value"};
        if (inv_s_dyn || std::abs(inv_s_const - 1.0f) > 1.0e-6f) {
            const auto sc = graph.add_node(
                node_type::math, ops.unique_name(node.name + "_uw_scale"));
            static_cast<void>(graph.set_property(
                sc, "Operation", SocketValue::string("MULTIPLY")));
            static_cast<void>(graph.set_property(
                sc, "Clamp", SocketValue::boolean(false)));
            static_cast<void>(graph.connect(under_f, sc, "A"));
            if (inv_s_dyn) {
                static_cast<void>(graph.connect(*inv_s_dyn, sc, "B"));
            } else {
                static_cast<void>(graph.set_input(
                    sc, "B", SocketValue::floating(inv_s_const)));
            }
            under_f = OutputRef{.node = sc, .socket = "Value"};
        }
        under_weight_color = convert_output(
            graph, TypedOutput{.ref = under_f, .type = SocketType::floating},
            SocketType::color, node.name + "_uw").ref;
    }

    const auto bind_scaled_pxr_lobe = [&](std::string_view color,
                                          std::string_view gain,
                                          NodeId target,
                                          std::string_view socket,
                                          Vec3f base,
                                          float scale,
                                          float extra_const,
                                          std::optional<OutputRef> extra_color) {
        if (!extra_color && std::abs(extra_const - 1.0f) <= 1.0e-6f) {
            bind_pxr_lobe(node, color, gain, target, socket, base, scale);
            return;
        }
        if (!extra_color) {
            const auto v = resolved_constant_float(node, {gain});
            const auto c = resolved_constant_vec3(node, {color});
            const bool g_const = v || !has_resolvable_connection(node, {gain});
            const bool c_const = c || !has_resolvable_connection(node, {color});
            if (g_const && c_const) {
                const float g_val = v.value_or(scale) * extra_const;
                const Vec3f c_val = c.value_or(base);
                static_cast<void>(graph.set_input(
                    target, std::string{socket},
                    SocketValue::color({c_val.x * g_val, c_val.y * g_val, c_val.z * g_val})));
                return;
            }
        }
        const auto mul = graph.add_node(
            node_type::multiply_color,
            ops.unique_name(node.name + "_" + std::string{gain} + "_part"));
        bind_pxr_lobe(node, color, gain, mul, "A", base, scale);
        if (extra_color) {
            static_cast<void>(graph.connect(*extra_color, mul, "B"));
        } else {
            static_cast<void>(graph.set_input(
                mul, "B", SocketValue::color({extra_const, extra_const, extra_const})));
        }
        static_cast<void>(graph.connect(
            OutputRef{.node = mul, .socket = "Color"}, target, std::string{socket}));
    };

    std::optional<OutputRef> result;
    const auto append = [&](NodeId id) {
        if (normal) {
            static_cast<void>(graph.connect(*normal, id, "Normal"));
        }
        const OutputRef out{.node = id, .socket = "Closure"};
        if (!result) {
            result = out;
            return;
        }
        const auto sum = graph.add_node(node_type::add_closure, ops.unique_name(node.name + "_sum"));
        static_cast<void>(graph.connect(*result, sum, "A"));
        static_cast<void>(graph.connect(out, sum, "B"));
        result = OutputRef{.node = sum, .socket = "Closure"};
    };

    // Use one dielectric interface. Specular reflection preserves full F;
    // the (1 - F) budget is partitioned energy-conservingly across
    // specular refraction, diffuse, and double-sided diffuse transmission.
    constexpr Vec3f white{1.0f, 1.0f, 1.0f};
    if (has_interface) {
        const auto glass = graph.add_node(node_type::glass_bsdf, ops.unique_name(node.name + "_glass"));
        bind_float_input(node, {"glassRoughness", "roughness"}, glass, "Roughness", 0.0f);
        bind_float_input(node, {"glassIor", "ior"}, glass, "IOR", 1.5f);
        bind_color_input(node, {"reflectionGain"}, glass, "ReflectionTint",
                         {default_reflection, default_reflection, default_reflection},
                         ImageColorSpace::data);
        bind_scaled_pxr_lobe("refractionColor", "refractionGain", glass,
                             "TransmissionTint", white, 0.0f, inv_s_const, inv_s_color);
        append(glass);
    }

    const auto face = resolved_constant_vec3(node, {"specularFaceColor"});
    // Preserve the general opaque specular/coat approximation where
    // present. Glass reflection already has its own Fresnel response.
    const bool opaque_specular = enabled("clearcoat", 0.0f) ||
        (face ? *face != Vec3f{} : (!glass_inputs ||
         has_resolvable_connection(node, {"specularFaceColor"})));
    if (diffuse || opaque_specular) {
        const auto id = graph.add_node(
            opaque_specular ? node_type::principled_bsdf : node_type::diffuse_bsdf,
            ops.unique_name(node.name + "_base"));
        const auto socket = opaque_specular ? "BaseColor" : "Color";
        constexpr Vec3f gray{0.5f, 0.5f, 0.5f};
        const bool back_color = two_sided &&
            !enabled("diffuseBackUseDiffuseColor", 1.0f);
        if (diffuse && (!two_sided || back_color)) {
            const auto geom = graph.add_node(node_type::geometry, ops.unique_name(node.name + "_side"));
            const auto side = graph.add_node(node_type::mix_color, ops.unique_name(node.name + "_sides"));
            static_cast<void>(graph.connect(
                OutputRef{.node = geom, .socket = "Backfacing"}, side, "Factor"));
            bind_scaled_pxr_lobe("diffuseColor", "diffuseGain", side, "A", gray, 1.0f,
                                 1.0f, under_weight_color);
            if (back_color) {
                bind_scaled_pxr_lobe("diffuseBackColor", "diffuseGain", side, "B", gray, 1.0f,
                                     1.0f, under_weight_color);
            }
            static_cast<void>(graph.connect(
                OutputRef{.node = side, .socket = "Color"}, id, socket));
        } else if (diffuse) {
            bind_scaled_pxr_lobe("diffuseColor", "diffuseGain", id, socket, gray, 1.0f,
                                 1.0f, under_weight_color);
        } else {
            static_cast<void>(graph.set_input(
                id, socket, SocketValue::color({0.0f, 0.0f, 0.0f})));
        }
        if (opaque_specular) {
            bind_float_input(node, {"roughness"}, id, "Roughness", 0.5f);
            bind_float_input(node, {"ior"}, id, "IOR", 1.5f);
            bind_float_input(node, {"anisotropic"}, id, "Anisotropic", 0.0f);
            bind_float_input(node, {"clearcoat"}, id, "CoatWeight", 0.0f);
            if (const auto gloss = resolved_constant_float(node, {"clearcoatGloss"})) {
                static_cast<void>(graph.set_input(
                    id, "CoatRoughness", SocketValue::floating(std::clamp(1.0f - *gloss, 0.0f, 1.0f))));
            }
        } else {
            bind_float_input(node, {"diffuseRoughness"}, id, "Roughness", 0.0f);
        }
        append(id);
    }

    // RenderMan's diffuse transmission is a separate backlighting term.
    // Only double-sided diffuse materials expose it. Under a dielectric
    // interface, scale diffuse and diffuseTransmit by (1 - F) / max(1, sum).
    if (dtrans) {
        const auto trans = graph.add_node(
            node_type::translucent_bsdf, ops.unique_name(node.name + "_dtrans"));
        bind_scaled_pxr_lobe("diffuseTransmitColor", "diffuseTransmitGain",
                             trans, "Color", white, 0.0f, 1.0f, under_weight_color);
        append(trans);
    }
    if (!result) {
        const auto black = graph.add_node(node_type::diffuse_bsdf, ops.unique_name(node.name + "_black"));
        static_cast<void>(graph.set_input(black, "Color", SocketValue::color({0.0f, 0.0f, 0.0f})));
        append(black);
    }
    auto surf_out = *result;
    if (refract && enabled("thinShadow", 1.0f)) {
        const auto lp = graph.add_node(
            node_type::light_path, ops.unique_name(node.name + "_thin_lp"));
        const auto tr = graph.add_node(
            node_type::transparent_bsdf, ops.unique_name(node.name + "_thin_tr"));
        bind_pxr_lobe(node, "refractionColor", "refractionGain", tr, "Color", white, 0.0f);
        const auto sh_mix = graph.add_node(
            node_type::mix_closure, ops.unique_name(node.name + "_thin_sh_mix"));
        static_cast<void>(graph.connect(
            OutputRef{.node = lp, .socket = "IsShadowRay"}, sh_mix, "Factor"));
        static_cast<void>(graph.connect(surf_out, sh_mix, "A"));
        static_cast<void>(graph.connect(
            OutputRef{.node = tr, .socket = "Closure"}, sh_mix, "B"));
        surf_out = OutputRef{.node = sh_mix, .socket = "Closure"};
    }
    return surf_out;
}

[[nodiscard]] std::optional<OutputRef> BuildContext::lower_pxr_volume(
    const Node &node) {
    const auto vol = graph.add_node(node_type::principled_volume, node.name);
    bind_color_input(node, {"diffuseColor"}, vol, "Color",
                     {0.8f, 0.8f, 0.8f}, ImageColorSpace::data);
    bind_float_input(node, {"anisotropy"}, vol, "Anisotropy", 0.0f);
    static_cast<void>(graph.set_input(
        vol, "AbsorptionColor", SocketValue::color({0.0f, 0.0f, 0.0f})));
    static_cast<void>(graph.set_input(
        vol, "EmissionStrength", SocketValue::floating(0.0f)));
    std::string density_attr;
    if (const auto *da_in = find_any_input(node, {"densityFloatPrimVar"});
        da_in != nullptr && da_in->value) {
        if (const auto s = value_as_string(*da_in->value);
            s && !s->empty()) {
            density_attr = *s;
        }
    }
    // PxrVolume's densityFloatPrimVar overrides densityFloat. Our grid
    // reader already converts inverse stage units to inverse metres.
    if (!density_attr.empty()) {
        static_cast<void>(graph.set_input(
            vol, "Density", SocketValue::floating(1.0f)));
    } else {
        const float scale =
            options.meters_per_unit > 0.0f ? 1.0f / options.meters_per_unit : 1.0f;
        if (scale != 1.0f && has_resolvable_connection(node, {"densityFloat"})) {
            const auto mul = graph.add_node(
                node_type::math, ops.unique_name(node.name + "_density_per_meter"));
            static_cast<void>(graph.set_property(
                mul, "Operation", SocketValue::string("MULTIPLY")));
            static_cast<void>(graph.set_property(
                mul, "Clamp", SocketValue::boolean(false)));
            bind_float_input(node, {"densityFloat"}, mul, "A", 1.0f);
            static_cast<void>(
                graph.set_input(mul, "B", SocketValue::floating(scale)));
            static_cast<void>(graph.connect(
                OutputRef{.node = mul, .socket = "Value"}, vol, "Density"));
        } else if (scale != 1.0f) {
            const float value =
                resolved_constant_float(node, {"densityFloat"}).value_or(1.0f);
            static_cast<void>(graph.set_input(
                vol, "Density", SocketValue::floating(value * scale)));
        } else {
            bind_float_input(node, {"densityFloat"}, vol, "Density", 1.0f);
        }
    }
    static_cast<void>(graph.set_property(
        vol, "DensityAttribute", SocketValue::string(density_attr)));
    return OutputRef{.node = vol, .socket = "Volume"};
}

} // namespace psycles::adapter::usd::graph::detail
