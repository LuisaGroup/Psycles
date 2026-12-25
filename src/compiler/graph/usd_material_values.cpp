#include "usd_material_lowering.h"

namespace psycles::compiler::usd_lowering {

[[nodiscard]] OutputRef UsdLoweringContext::convert_world_direction(
    std::string_view tag, OutputRef vector, WorldFrame to) {
    if (!options.stage_y_up) {
        return vector;
    }
    const OutputRef col = convert_output(
        graph, {vector, SocketType::vector},
        SocketType::color, unique_name(std::string{tag} + "_c")).ref;
    const auto sep = graph.add_node(node_type::separate_xyz, unique_name(std::string{tag} + "_sep"));
    static_cast<void>(graph.connect(col, sep, "Vector"));
    // Y-up USD to Z-up core is (x, -z, y). The inverse is (x, z, -y).
    const bool core = to == WorldFrame::core;
    const OutputRef neg = add_math_op(
        std::string{tag} + (core ? "_negz" : "_negy"), "MULTIPLY",
        OutputRef{sep, core ? "Z" : "Y"}, 0.f, std::nullopt, -1.0f);
    const auto comb = graph.add_node(
        node_type::combine_xyz, unique_name(std::string{tag} + (core ? "_core" : "_usd")));
    static_cast<void>(graph.connect(OutputRef{sep, "X"}, comb, "X"));
    static_cast<void>(graph.connect(core ? neg : OutputRef{sep, "Z"}, comb, "Y"));
    static_cast<void>(graph.connect(core ? OutputRef{sep, "Y"} : neg, comb, "Z"));
    return {.node = comb, .socket = "Vector"};
}

[[nodiscard]] OutputRef UsdLoweringContext::build_mdl_uv(const UsdShaderNode &node, bool detail) {
    const int uv_idx = static_cast<int>(resolved_constant_int(node, {"uv_space_index"}).value_or(0));
    const OutputRef base_uv = emit_uv_vector(node.name, uv_idx);
    Vec2f trans{0.f, 0.f};
    Vec2f scale{1.f, 1.f};
    if (const auto *in = resolve_direct_material_input(
            find_input(node, detail ? "detail_texture_translate" : "texture_translate"));
        in != nullptr && in->value) {
        trans = value_as_vec2(*in->value).value_or(Vec2f{0.f, 0.f});
    }
    if (const auto *in = resolve_direct_material_input(
            find_input(node, detail ? "detail_texture_scale" : "texture_scale"));
        in != nullptr && in->value) {
        scale = value_as_vec2(*in->value).value_or(Vec2f{1.f, 1.f});
    }
    const float rot_deg = resolved_constant_float(
        node, {detail ? "detail_texture_rotate" : "texture_rotate"}).value_or(0.f);
    return apply_2d_uv_transform(node.name, base_uv, trans, scale, rot_deg);
}

[[nodiscard]] std::optional<NodeId> UsdLoweringContext::lower_mdl_texture(
    const UsdShaderNode &node,
    std::string_view param,
    ImageColorSpace default_cs,
    OutputRef uv_vec,
    std::string_view ext) {
    const auto *in = resolve_direct_material_input(find_input(node, param));
    if (in == nullptr || !in->value) return std::nullopt;
    const auto path = value_as_string(*in->value).value_or("");
    if (path.empty()) return std::nullopt;
    ImageColorSpace cs = default_cs;
    const auto lower_path = to_lower(path);
    if (cs != ImageColorSpace::data &&
        (lower_path.ends_with(".exr") || lower_path.ends_with(".hdr"))) {
        cs = options.exr_color_space;
    }
    if (const auto *cs_in = find_input(node, std::string{param} + "__colorspace");
        cs_in != nullptr && cs_in->value) {
        const auto hint = to_lower(value_as_string(*cs_in->value).value_or(""));
        if (hint == "srgb") cs = ImageColorSpace::srgb;
        else if (hint == "raw" || hint == "linear") cs = ImageColorSpace::data;
    }
    // MDL 1.10 section 20.3 selects the UV tile before filtering. Holes in
    // a valid tile set return zero, even with wrap_repeat.
    const auto img_id = resolve_image(
        path, cs, node.name + "_" + std::string{param}, Vec4f{0.f, 0.f, 0.f, 0.f});
    if (!img_id || !img_id->valid()) return std::nullopt;
    const auto tex = graph.add_node(
        node_type::image_texture, unique_name(node.name + "_" + std::string{param}));
    static_cast<void>(graph.set_property(tex, "Image", SocketValue::unsigned_integer(img_id->value)));
    static_cast<void>(graph.set_property(
        tex, "ColorSpace", SocketValue::string(cs == ImageColorSpace::srgb ? "sRGB" : "Non-Color")));
    static_cast<void>(graph.set_property(tex, "Extension", SocketValue::string(std::string{ext})));
    static_cast<void>(graph.set_property(tex, "Interpolation", SocketValue::string("Linear")));
    static_cast<void>(graph.set_property(tex, "Projection", SocketValue::string("FLAT")));
    static_cast<void>(graph.set_property(tex, "ProjectionBlend", SocketValue::floating(0.0f)));
    static_cast<void>(graph.set_property(tex, "UnassociateAlpha", SocketValue::boolean(false)));
    static_cast<void>(graph.connect(uv_vec, tex, "Vector"));
    return tex;
}

[[nodiscard]] bool UsdLoweringContext::is_heighttonormal_id(std::string_view sid) noexcept {
    return sid == "ND_heighttonormal" || sid == "ND_heighttonormal_vector3" ||
           sid == "heighttonormal";
}

[[nodiscard]] TypedOutput UsdLoweringContext::lower_mtlx_colorcorrect(const UsdShaderNode &node) {
    TypedOutput cur = lower_color_value(
        node, {"in"}, {1.0f, 1.0f, 1.0f}, ImageColorSpace::srgb);

    const float hue = resolved_constant_float(node, {"hue"}).value_or(0.0f);
    const float sat = resolved_constant_float(node, {"saturation"}).value_or(1.0f);
    if (std::abs(hue) > 1.0e-5f || std::abs(sat - 1.0f) > 1.0e-5f ||
        has_resolvable_connection(node, {"hue", "saturation"})) {
        const auto hsv = graph.add_node(node_type::hue_saturation, unique_name(node.name + "_hsv"));
        const float wrapped_hue = std::fmod(std::fmod(hue, 1.0f) + 1.5f, 1.0f);
        static_cast<void>(graph.set_input(hsv, "Hue", SocketValue::floating(wrapped_hue)));
        bind_float_input(node, {"saturation"}, hsv, "Saturation", sat);
        static_cast<void>(graph.set_input(hsv, "Value", SocketValue::floating(1.0f)));
        static_cast<void>(graph.set_input(hsv, "Factor", SocketValue::floating(1.0f)));
        static_cast<void>(graph.connect(cur.ref, hsv, "Color"));
        cur = {OutputRef{.node = hsv, .socket = "Color"}, SocketType::color};
    }

    const float gamma = resolved_constant_float(node, {"gamma"}).value_or(1.0f);
    if (std::abs(gamma - 1.0f) > 1.0e-5f || has_resolvable_connection(node, {"gamma"})) {
        const auto gn = graph.add_node(node_type::gamma_color, unique_name(node.name + "_gam"));
        static_cast<void>(graph.connect(cur.ref, gn, "Color"));
        if (has_resolvable_connection(node, {"gamma"})) {
            if (const auto gout = lower_connection(*find_input(node, "gamma")->connection, ImageColorSpace::data)) {
                const auto inv = add_math_op(
                    node.name + "_invg", "DIVIDE", std::nullopt, 1.0f,
                    convert_output(graph, *gout, SocketType::floating, node.name + "_gf").ref, 1.0f);
                static_cast<void>(graph.connect(inv, gn, "Gamma"));
            }
        } else {
            static_cast<void>(graph.set_input(
                gn, "Gamma", SocketValue::floating(1.0f / std::max(gamma, 1.0e-5f))));
        }
        cur = {OutputRef{.node = gn, .socket = "Color"}, SocketType::color};
    }

    const float lift = resolved_constant_float(node, {"lift"}).value_or(0.0f);
    const float gain = resolved_constant_float(node, {"gain"}).value_or(1.0f);
    const float contrast = resolved_constant_float(node, {"contrast"}).value_or(1.0f);
    const float pivot = resolved_constant_float(node, {"contrastpivot"}).value_or(0.5f);
    const float exposure = resolved_constant_float(node, {"exposure"}).value_or(0.0f);
    const bool need_lg = std::abs(lift) > 1.0e-5f || std::abs(gain - 1.0f) > 1.0e-5f;
    const bool need_ct = std::abs(contrast - 1.0f) > 1.0e-5f;
    const bool need_exp = std::abs(exposure) > 1.0e-5f;
    if (need_lg || need_ct || need_exp) {
        auto vec = convert_output(graph, cur, SocketType::vector, node.name + "_v").ref;
        if (need_lg) {
            const float scale_lg = (1.0f - lift) * gain;
            const float off_lg = lift * gain;
            vec = add_vec_math_op(node.name + "_lg", "MULTIPLY_ADD", vec, {},
                                  std::nullopt, {scale_lg, scale_lg, scale_lg},
                                  std::nullopt, {off_lg, off_lg, off_lg});
        }
        if (need_ct) {
            const float off_ct = pivot * (1.0f - contrast);
            vec = add_vec_math_op(node.name + "_ct", "MULTIPLY_ADD", vec, {},
                                  std::nullopt, {contrast, contrast, contrast},
                                  std::nullopt, {off_ct, off_ct, off_ct});
        }
        if (need_exp) {
            vec = add_vec_math_op(node.name + "_exp", "SCALE", vec, {},
                                  std::nullopt, {}, std::nullopt, {},
                                  std::nullopt, std::exp2(exposure));
        }
        cur = convert_output(graph, TypedOutput{vec, SocketType::vector},
                             SocketType::color, node.name + "_c");
    }
    return cur;
}

[[nodiscard]] std::optional<TypedOutput> UsdLoweringContext::lower_mtlx_remap(
    const UsdShaderNode &node,
    ImageColorSpace suggested_cs) {
    auto is_vec_input = [&](std::string_view name) {
        const auto *in = find_input(node, name);
        return in != nullptr && in->value &&
               (std::holds_alternative<Vec3f>(*in->value) ||
                std::holds_alternative<Vec2f>(*in->value));
    };
    std::optional<TypedOutput> in_out;
    if (const auto *in = find_input(node, "in"); in != nullptr && in->connection) {
        in_out = lower_connection(*in->connection, suggested_cs);
    }
    const bool is_vector =
        (in_out && in_out->type != SocketType::floating) ||
        is_vec_input("in") || is_vec_input("inlow") || is_vec_input("inhigh") ||
        is_vec_input("outlow") || is_vec_input("outhigh");
    const auto mr = graph.add_node(node_type::map_range, unique_name(node.name));
    static_cast<void>(graph.set_property(mr, "Interpolation", SocketValue::string("LINEAR")));
    static_cast<void>(graph.set_property(mr, "Clamp", SocketValue::boolean(false)));
    if (!is_vector) {
        static_cast<void>(graph.set_property(mr, "DataType", SocketValue::string("FLOAT")));
        bind_float_input(node, {"in"}, mr, "Value", 0.0f);
        bind_float_input(node, {"inlow"}, mr, "FromMin", 0.0f);
        bind_float_input(node, {"inhigh"}, mr, "FromMax", 1.0f);
        bind_float_input(node, {"outlow"}, mr, "ToMin", 0.0f);
        bind_float_input(node, {"outhigh"}, mr, "ToMax", 1.0f);
        return TypedOutput{OutputRef{.node = mr, .socket = "Result"}, SocketType::floating};
    }
    static_cast<void>(graph.set_property(mr, "DataType", SocketValue::string("FLOAT_VECTOR")));
    auto bind_vec = [&](std::string_view uname, std::string_view sock, Vec3f def) {
        const auto *in = find_input(node, uname);
        if (in != nullptr && in->connection) {
            if (const auto o = lower_connection(*in->connection, suggested_cs)) {
                const auto v = convert_output(graph, *o, SocketType::vector, node.name + "_" + std::string{sock});
                static_cast<void>(graph.connect(v.ref, mr, std::string{sock}));
                return;
            }
        }
        if (in != nullptr && in->value) {
            if (const auto v = value_as_vec3(*in->value)) {
                static_cast<void>(graph.set_input(mr, std::string{sock}, SocketValue::vector(*v)));
                return;
            }
        }
        static_cast<void>(graph.set_input(mr, std::string{sock}, SocketValue::vector(def)));
    };
    bind_vec("in", "Vector", {});
    bind_vec("inlow", "FromMinVector", {});
    bind_vec("inhigh", "FromMaxVector", {1.f, 1.f, 1.f});
    bind_vec("outlow", "ToMinVector", {});
    bind_vec("outhigh", "ToMaxVector", {1.f, 1.f, 1.f});
    return convert_output(graph, TypedOutput{OutputRef{.node = mr, .socket = "Vector"}, SocketType::vector},
                          SocketType::color, node.name + "_c");
}

[[nodiscard]] TypedOutput UsdLoweringContext::lower_mtlx_ramp4(const UsdShaderNode &node) {
    std::optional<TypedOutput> uv_src;
    if (const auto *tx = find_input(node, "texcoord"); tx != nullptr && tx->connection) {
        uv_src = lower_connection(*tx->connection, ImageColorSpace::data);
    }
    if (!uv_src) {
        uv_src = TypedOutput{emit_uv_vector(node.name), SocketType::vector};
    }
    const auto uv_col = convert_output(graph, *uv_src, SocketType::color, node.name + "_uvc");
    const auto sep = graph.add_node(node_type::separate_xyz, unique_name(node.name + "_sep"));
    static_cast<void>(graph.connect(uv_col.ref, sep, "Vector"));
    auto clamp01 = [&](std::string_view comp) {
        const auto cl = graph.add_node(node_type::clamp_range, unique_name(node.name + "_cl"));
        static_cast<void>(graph.set_property(cl, "Mode", SocketValue::string("MINMAX")));
        static_cast<void>(graph.set_input(cl, "Min", SocketValue::floating(0.0f)));
        static_cast<void>(graph.set_input(cl, "Max", SocketValue::floating(1.0f)));
        static_cast<void>(graph.connect(OutputRef{.node = sep, .socket = std::string{comp}}, cl, "Value"));
        return OutputRef{.node = cl, .socket = "Result"};
    };
    const OutputRef s_ref = clamp01("X");
    const OutputRef t_ref = clamp01("Y");

    auto is_color_corner = [&](std::string_view k) {
        const auto *in = find_input(node, k);
        return in != nullptr && in->value && std::holds_alternative<Vec3f>(*in->value);
    };
    const bool is_color = is_color_corner("valuetl") || is_color_corner("valuetr") ||
                          is_color_corner("valuebl") || is_color_corner("valuebr");
    if (!is_color) {
        auto mix_f = [&](std::string_view tag, OutputRef fac,
                         std::optional<OutputRef> a, float av,
                         std::optional<OutputRef> b, float bv) -> OutputRef {
            const auto m = graph.add_node(node_type::mix_float, unique_name(std::string{tag}));
            static_cast<void>(graph.set_property(m, "ClampFactor", SocketValue::boolean(true)));
            static_cast<void>(graph.connect(fac, m, "Factor"));
            if (a) static_cast<void>(graph.connect(*a, m, "A"));
            else bind_float_input(node, {}, m, "A", av);
            if (b) static_cast<void>(graph.connect(*b, m, "B"));
            else bind_float_input(node, {}, m, "B", bv);
            return {.node = m, .socket = "Value"};
        };
        const auto mtop = graph.add_node(node_type::mix_float, unique_name(node.name + "_top"));
        static_cast<void>(graph.set_property(mtop, "ClampFactor", SocketValue::boolean(true)));
        static_cast<void>(graph.connect(s_ref, mtop, "Factor"));
        bind_float_input(node, {"valuetl"}, mtop, "A", 0.0f);
        bind_float_input(node, {"valuetr"}, mtop, "B", 1.0f);
        const auto mbot = graph.add_node(node_type::mix_float, unique_name(node.name + "_bot"));
        static_cast<void>(graph.set_property(mbot, "ClampFactor", SocketValue::boolean(true)));
        static_cast<void>(graph.connect(s_ref, mbot, "Factor"));
        bind_float_input(node, {"valuebl"}, mbot, "A", 0.0f);
        bind_float_input(node, {"valuebr"}, mbot, "B", 1.0f);
        const OutputRef res = mix_f(node.name + "_mix", t_ref,
                                    OutputRef{mtop, "Value"}, 0.0f,
                                    OutputRef{mbot, "Value"}, 0.0f);
        return {res, SocketType::floating};
    }
    const auto mtop = graph.add_node(node_type::mix_color, unique_name(node.name + "_top"));
    static_cast<void>(graph.connect(s_ref, mtop, "Factor"));
    bind_color_input(node, {"valuetl"}, mtop, "A", {0, 0, 0}, ImageColorSpace::srgb);
    bind_color_input(node, {"valuetr"}, mtop, "B", {1, 1, 1}, ImageColorSpace::srgb);
    const auto mbot = graph.add_node(node_type::mix_color, unique_name(node.name + "_bot"));
    static_cast<void>(graph.connect(s_ref, mbot, "Factor"));
    bind_color_input(node, {"valuebl"}, mbot, "A", {0, 0, 0}, ImageColorSpace::srgb);
    bind_color_input(node, {"valuebr"}, mbot, "B", {1, 1, 1}, ImageColorSpace::srgb);
    const auto mfin = graph.add_node(node_type::mix_color, unique_name(node.name + "_fin"));
    static_cast<void>(graph.connect(t_ref, mfin, "Factor"));
    static_cast<void>(graph.connect(OutputRef{mtop, "Color"}, mfin, "A"));
    static_cast<void>(graph.connect(OutputRef{mbot, "Color"}, mfin, "B"));
    return {OutputRef{mfin, "Color"}, SocketType::color};
}

[[nodiscard]] std::optional<TypedOutput> UsdLoweringContext::lower_value_node(
    const UsdShaderNode &node,
    std::string_view out_name,
    ImageColorSpace suggested_cs,
    PtexFallback fallback) {
    const auto &sid = node.shader_id;
    if (sid == "UsdUVTexture" ||
        sid == "ND_image_color3" ||
        sid == "ND_image_color4" ||
        sid == "ND_image_float" ||
        sid == "ND_image_vector2" ||
        sid == "ND_image_vector3") {
        const ImageColorSpace cs =
            (sid == "ND_image_float" || sid == "ND_image_vector2" || sid == "ND_image_vector3")
                ? ImageColorSpace::data
                : suggested_cs;
        return lower_image_texture(node, out_name, cs);
    }
    if (sid == "UsdPrimvarReader_float2" ||
        sid == "UsdPrimvarReader_float3" ||
        sid == "ND_texcoord_vector2" ||
        sid == "ND_geompropvalue_vector2" ||
        sid == "ND_geompropvalue_vector3") {
        const auto uv = graph.add_node(node_type::uv_map, node.name);
        if (const auto name = uv_reader_name(node); !name.empty()) {
            static_cast<void>(graph.set_property(
                uv, "Attribute", SocketValue::string(name)));
        }
        return TypedOutput{
            OutputRef{.node = uv, .socket = "UV"},
            SocketType::point};
    }
    if (sid == "UsdTransform2d") {
        const auto map = graph.add_node(node_type::mapping, node.name);
        static_cast<void>(graph.set_property(
            map, "VectorType", SocketValue::string("POINT")));
        const float rot_deg = constant_float_or(node, {"rotation"}, 0.0f);
        constexpr float k_deg_to_rad = 3.14159265358979323846f / 180.0f;
        Vec2f scale{1.0f, 1.0f};
        if (const auto *sc_in = find_input(node, "scale");
            sc_in != nullptr && sc_in->value) {
            scale = value_as_vec2(*sc_in->value).value_or(Vec2f{1.0f, 1.0f});
        }
        Vec2f trans{0.0f, 0.0f};
        if (const auto *tr_in = find_input(node, "translation");
            tr_in != nullptr && tr_in->value) {
            trans = value_as_vec2(*tr_in->value).value_or(Vec2f{0.0f, 0.0f});
        }
        static_cast<void>(graph.set_input(
            map, "Location",
            SocketValue::vector({trans.x, trans.y, 0.0f})));
        static_cast<void>(graph.set_input(
            map, "Rotation",
            SocketValue::vector({0.0f, 0.0f, rot_deg * k_deg_to_rad})));
        static_cast<void>(graph.set_input(
            map, "Scale", SocketValue::vector({scale.x, scale.y, 1.0f})));
        if (const auto *in = find_input(node, "in");
            in != nullptr && in->connection) {
            if (const auto src_uv =
                    lower_connection(*in->connection, ImageColorSpace::data)) {
                const auto vec_uv = convert_output(
                    graph, *src_uv, SocketType::vector, node.name);
                static_cast<void>(graph.connect(vec_uv.ref, map, "Vector"));
            }
        }
        return TypedOutput{
            OutputRef{.node = map, .socket = "Vector"},
            SocketType::vector};
    }
    if (sid == "ND_normalmap" || sid == "ND_normalmap_float" || sid == "normalmap") {
        const auto nmap = graph.add_node(node_type::normal_map, node.name);
        bind_tangent_uv(nmap, find_input(node, "in"));
        static_cast<void>(graph.set_property(nmap, "Space", SocketValue::string("TANGENT")));
        static_cast<void>(graph.set_property(nmap, "Convention", SocketValue::string("OPENGL")));
        static_cast<void>(graph.set_property(nmap, "Base", SocketValue::string("ORIGINAL")));
        bind_float_input(node, {"scale"}, nmap, "Strength", 1.0f);
        bind_color_input(node, {"in"}, nmap, "Color", {0.5f, 0.5f, 1.0f},
                         ImageColorSpace::data);
        return TypedOutput{
            OutputRef{.node = nmap, .socket = "Normal"},
            SocketType::normal};
    }
    if (is_heighttonormal_id(sid)) {
        // MaterialX computes an encoded UV-space normal. Keep extract,
        // invert, combine and normalmap downstream, in authored order.
        // A green-channel invert must never reverse both bump gradients.
        const auto *in = resolve_direct_material_input(find_input(node, "in"));
        if (in && in->connection && !has_resolvable_connection(node, {"scale"})) {
            const auto *image = network.find_node(in->connection->node);
            if (image && image->shader_id == "ND_image_float" &&
                in->connection->output == "out") {
                return lower_image_texture(
                    *image, "rgb", ImageColorSpace::data, false,
                    resolved_constant_float(node, {"scale"}).value_or(1.0f));
            }
        }
        if (!has_resolvable_connection(node, {"in"})) {
            const auto cid = graph.add_node(node_type::constant_color, unique_name(node.name));
            static_cast<void>(graph.set_input(cid, "Color", SocketValue::color({0.5f, 0.5f, 1.0f})));
            return TypedOutput{OutputRef{.node = cid, .socket = "Color"}, SocketType::color};
        }
        const auto bump = graph.add_node(node_type::bump, unique_name(node.name + "_bump"));
        static_cast<void>(graph.set_property(bump, "NormalLinked", SocketValue::boolean(false)));
        bind_float_input(node, {"in"}, bump, "Height", 0.0f);
        static_cast<void>(graph.set_input(bump, "Strength", SocketValue::floating(1.0f)));
        const float mpu = options.meters_per_unit > 0.0f ? options.meters_per_unit : 1.0f;
        const float sc = constant_float_or(node, {"scale"}, 1.0f);
        static_cast<void>(graph.set_input(bump, "Distance", SocketValue::floating(sc * 0.01f * mpu)));
        const auto geom = graph.add_node(node_type::geometry, unique_name(node.name + "_geom"));
        const OutputRef n_world = convert_output(
            graph, {OutputRef{geom, "Normal"}, SocketType::normal},
            SocketType::vector, node.name + "_nw").ref;
        const OutputRef t_world{geom, "Tangent"};
        const OutputRef b_world = add_vec_math_op(
            node.name + "_b", "CROSS_PRODUCT", n_world, {}, t_world, {});
        const OutputRef nb = convert_output(
            graph, {OutputRef{bump, "Normal"}, SocketType::normal},
            SocketType::vector, node.name + "_nb").ref;
        auto dot_comp = [&](std::string_view tag, OutputRef axis) -> OutputRef {
            const auto m = graph.add_node(node_type::vector_math, unique_name(std::string{tag}));
            static_cast<void>(graph.set_property(m, "Operation", SocketValue::string("DOT_PRODUCT")));
            static_cast<void>(graph.connect(nb, m, "A"));
            static_cast<void>(graph.connect(axis, m, "B"));
            return {.node = m, .socket = "Value"};
        };
        const auto comb = graph.add_node(node_type::combine_color, unique_name(node.name + "_ts"));
        auto bias_half = [&](std::string_view tag, OutputRef d) {
            const auto m = graph.add_node(node_type::math, unique_name(std::string{tag}));
            static_cast<void>(graph.set_property(m, "Operation", SocketValue::string("MULTIPLY_ADD")));
            static_cast<void>(graph.connect(d, m, "A"));
            static_cast<void>(graph.set_input(m, "B", SocketValue::floating(0.5f)));
            static_cast<void>(graph.set_input(m, "C", SocketValue::floating(0.5f)));
            return OutputRef{.node = m, .socket = "Value"};
        };
        static_cast<void>(graph.connect(bias_half(node.name + "_ex", dot_comp(node.name + "_dx", t_world)), comb, "R"));
        static_cast<void>(graph.connect(bias_half(node.name + "_ey", dot_comp(node.name + "_dy", b_world)), comb, "G"));
        static_cast<void>(graph.connect(bias_half(node.name + "_ez", dot_comp(node.name + "_dz", n_world)), comb, "B"));
        return TypedOutput{OutputRef{.node = comb, .socket = "Color"}, SocketType::color};
    }
    if (sid == "ND_extract" || sid == "extract") {
        const auto idx = resolved_constant_int(node, {"index"}).value_or(0);
        const auto sep = graph.add_node(node_type::separate_color, unique_name(node.name));
        bind_color_input(node, {"in"}, sep, "Color", {0.0f, 0.0f, 0.0f}, ImageColorSpace::data);
        const char *sock = (idx <= 0) ? "R" : ((idx == 1) ? "G" : "B");
        return TypedOutput{OutputRef{.node = sep, .socket = sock}, SocketType::floating};
    }
    if (sid == "ND_invert" || sid == "invert") {
        const auto *in = find_input(node, "in");
        std::optional<TypedOutput> in_out;
        if (in != nullptr && in->connection) {
            in_out = lower_connection(*in->connection, ImageColorSpace::data);
        }
        const auto *amt_in = find_input(node, "amount");
        const bool amt_is_vec = amt_in != nullptr && amt_in->value &&
                                std::holds_alternative<Vec3f>(*amt_in->value);
        if (!amt_is_vec && (!in_out || in_out->type == SocketType::floating)) {
            const auto inv = graph.add_node(node_type::math, unique_name(node.name));
            static_cast<void>(graph.set_property(inv, "Operation", SocketValue::string("SUBTRACT")));
            static_cast<void>(graph.set_property(inv, "Clamp", SocketValue::boolean(false)));
            bind_float_input(node, {"amount"}, inv, "A", 1.0f);
            if (in_out) {
                static_cast<void>(graph.connect(in_out->ref, inv, "B"));
            } else {
                bind_float_input(node, {"in"}, inv, "B", 0.0f);
            }
            return TypedOutput{OutputRef{.node = inv, .socket = "Value"}, SocketType::floating};
        }
        const Vec3f amt = resolved_constant_vec3(node, {"amount"}).value_or(Vec3f{1.f, 1.f, 1.f});
        const auto inv = graph.add_node(node_type::vector_math, unique_name(node.name));
        static_cast<void>(graph.set_property(inv, "Operation", SocketValue::string("SUBTRACT")));
        static_cast<void>(graph.set_input(inv, "A", SocketValue::vector(amt)));
        if (in_out) {
            const auto v = convert_output(graph, *in_out, SocketType::vector, node.name + "_v");
            static_cast<void>(graph.connect(v.ref, inv, "B"));
        } else {
            static_cast<void>(graph.set_input(
                inv, "B", SocketValue::vector(resolved_constant_vec3(node, {"in"}).value_or(Vec3f{}))));
        }
        return convert_output(graph, TypedOutput{OutputRef{.node = inv, .socket = "Vector"}, SocketType::vector},
                              SocketType::color, node.name + "_c");
    }
    if (sid == "ND_combine3" || sid == "combine3") {
        const auto comb = graph.add_node(node_type::combine_color, unique_name(node.name));
        bind_float_input(node, {"in1"}, comb, "R", 0.0f);
        bind_float_input(node, {"in2"}, comb, "G", 0.0f);
        bind_float_input(node, {"in3"}, comb, "B", 0.0f);
        return TypedOutput{OutputRef{.node = comb, .socket = "Color"}, SocketType::color};
    }
    if (sid == "ND_colorcorrect" || sid == "colorcorrect") {
        return lower_mtlx_colorcorrect(node);
    }
    if (sid == "ND_remap" || sid == "remap") {
        return lower_mtlx_remap(node, suggested_cs);
    }
    if (sid == "ND_ramp4" || sid == "ramp4") {
        return lower_mtlx_ramp4(node);
    }
    if (sid == "ND_multiply_float") {
        const auto a = scalar_socket(node, "in1", 0.f);
        const auto b = scalar_socket(node, "in2", 1.f);
        return TypedOutput{
            add_math_op(node.name, "MULTIPLY", a.link, a.value, b.link, b.value),
            SocketType::floating};
    }
    if (sid == "ND_multiply_color3" || sid == "multiply") {
        const auto mul = graph.add_node(node_type::multiply_color, node.name);
        static_cast<void>(
            graph.set_input(mul, "Factor", SocketValue::floating(1.0f)));
        bind_color_input(node, {"in1"}, mul, "A", {1.0f, 1.0f, 1.0f},
                         suggested_cs, fallback);
        bind_color_input(node, {"in2"}, mul, "B", {1.0f, 1.0f, 1.0f},
                         suggested_cs, fallback);
        return TypedOutput{
            OutputRef{.node = mul, .socket = "Color"},
            SocketType::color};
    }
    if (sid == "ND_mix_color3") {
        const auto mix = graph.add_node(node_type::mix_color, node.name);
        bind_float_input(node, {"mix"}, mix, "Factor", 0.5f);
        bind_color_input(node, {"bg"}, mix, "A", {0.0f, 0.0f, 0.0f},
                         suggested_cs, fallback);
        bind_color_input(node, {"fg"}, mix, "B", {1.0f, 1.0f, 1.0f},
                         suggested_cs, fallback);
        return TypedOutput{
            OutputRef{.node = mix, .socket = "Color"},
            SocketType::color};
    }
    if (sid == "ND_constant_color3") {
        return lower_color_value(
            node, {"value"}, {0.0f, 0.0f, 0.0f}, suggested_cs, fallback);
    }
    if (sid == "ND_constant_float") {
        const auto f = graph.add_node(node_type::constant_float, node.name);
        bind_float_input(node, {"value"}, f, "Value", 0.0f);
        return TypedOutput{
            OutputRef{.node = f, .socket = "Value"},
            SocketType::floating};
    }
    if (is_ptex_shader(sid)) {
        return lower_pxr_ptexture(node, out_name, fallback);
    }
    if (sid == "PxrColorCorrect") {
        return lower_pxr_color_correct(node, out_name, suggested_cs, fallback);
    }
    if (sid == "PxrBlend") {
        return lower_pxr_blend(node, out_name, suggested_cs, fallback);
    }
    if (sid == "PxrToFloat3") {
        return lower_pxr_to_float3(node, out_name);
    }
    if (sid == "PxrBump") {
        return lower_pxr_bump(node);
    }
    if (sid == "ND_osl_script" || sid == "osl_script") {
        const auto osl = add_osl_script_node(node, false);
        if (!osl) return std::nullopt;
        return TypedOutput{
            OutputRef{.node = *osl, .socket = std::string{out_name}},
            osl_output_type(node, out_name)};
    }
    if (sid == "construct_color" || sid.starts_with("construct_color(")) {
        return lower_color_value(
            node, {"a"}, {0.0f, 0.0f, 0.0f}, suggested_cs, fallback);
    }
    if (sid == "construct_float" || sid.starts_with("construct_float(")) {
        if (const auto *in = find_input(node, "a"); in != nullptr && in->connection) {
            if (const auto out = lower_connection(*in->connection, ImageColorSpace::data, fallback)) {
                return convert_output(graph, *out, SocketType::floating,
                                      unique_name(node.name + "_cf"));
            }
        }
        const auto f = graph.add_node(node_type::constant_float, unique_name(node.name + "_cf"));
        static_cast<void>(graph.set_input(f, "Value", SocketValue::floating(constant_float_or(node, {"a"}, 0.0f))));
        return TypedOutput{OutputRef{.node = f, .socket = "Value"}, SocketType::floating};
    }
    if (sid == "x(color)" || sid == "y(color)" || sid == "z(color)" ||
        sid == "x(float3)" || sid == "y(float3)" || sid == "z(float3)") {
        const auto sep = graph.add_node(node_type::separate_color, unique_name(node.name + "_sc"));
        bind_color_input(node, {"a"}, sep, "Color", {0.f, 0.f, 0.f}, ImageColorSpace::data, fallback);
        const char *chan = (sid.front() == 'x') ? "R" : ((sid.front() == 'y') ? "G" : "B");
        return TypedOutput{OutputRef{.node = sep, .socket = chan}, SocketType::floating};
    }
    if (sid == "file_texture" || sid.starts_with("file_texture(")) {
        const int uv_idx = static_cast<int>(
            resolved_constant_int(node, {"texture_space", "uv_space_index"}).value_or(0));
        OutputRef uv_vec = emit_uv_vector(node.name, uv_idx);
        Vec2f trans{0.f, 0.f};
        Vec2f scale{1.f, 1.f};
        if (const auto *in = resolve_direct_material_input(find_input(node, "translation"));
            in != nullptr && in->value) {
            trans = value_as_vec2(*in->value).value_or(Vec2f{0.f, 0.f});
        }
        if (const auto *in = resolve_direct_material_input(find_input(node, "scaling"));
            in != nullptr && in->value) {
            scale = value_as_vec2(*in->value).value_or(Vec2f{1.f, 1.f});
        }
        const float rot_deg = constant_float_or(node, {"rotation"}, 0.0f);
        uv_vec = apply_2d_uv_transform(node.name, uv_vec, trans, scale, rot_deg);
        bool clip = false;
        if (const auto *cin = resolve_direct_material_input(find_input(node, "clip"));
            cin != nullptr && cin->value) {
            clip = value_as_bool(*cin->value).value_or(false);
        }
        const auto tex = lower_mdl_texture(
            node, "texture", suggested_cs, uv_vec, clip ? "CLIP" : "REPEAT");
        if (!tex) {
            const auto c = graph.add_node(node_type::constant_color, unique_name(node.name + "_fb"));
            static_cast<void>(graph.set_input(c, "Color", SocketValue::color({1.f, 1.f, 1.f})));
            return TypedOutput{OutputRef{.node = c, .socket = "Color"}, SocketType::color};
        }
        const float brightness = constant_float_or(node, {"brightness"}, 1.0f);
        const float contrast = constant_float_or(node, {"contrast"}, 1.0f);
        bool invert = false;
        if (const auto *iin = resolve_direct_material_input(find_input(node, "invert"));
            iin != nullptr && iin->value) {
            invert = value_as_bool(*iin->value).value_or(false);
        }
        if (!invert && std::abs(contrast - 1.0f) <= 1.0e-6f &&
            std::abs(brightness - 1.0f) <= 1.0e-6f) {
            return TypedOutput{OutputRef{.node = *tex, .socket = "Color"}, SocketType::color};
        }
        OutputRef col_v = convert_output(
            graph, {OutputRef{.node = *tex, .socket = "Color"}, SocketType::color},
            SocketType::vector, unique_name(node.name + "_tv")).ref;
        if (std::abs(contrast - 1.0f) > 1.0e-6f) {
            const auto sub = add_vec_math_op(
                node.name + "_csub", "SUBTRACT", col_v, {}, std::nullopt, Vec3f{0.5f, 0.5f, 0.5f});
            const auto scaled = add_vec_math_op(
                node.name + "_csc", "SCALE", sub, {}, std::nullopt, {},
                std::nullopt, {}, std::nullopt, contrast);
            col_v = add_vec_math_op(
                node.name + "_cadd", "ADD", scaled, {}, std::nullopt, Vec3f{0.5f, 0.5f, 0.5f});
        }
        if (std::abs(brightness - 1.0f) > 1.0e-6f) {
            col_v = add_vec_math_op(
                node.name + "_bri", "SCALE", col_v, {}, std::nullopt, {},
                std::nullopt, {}, std::nullopt, brightness);
        }
        if (invert) {
            col_v = add_vec_math_op(
                node.name + "_inv", "SUBTRACT", std::nullopt, Vec3f{1.0f, 1.0f, 1.0f}, col_v, {});
        }
        return convert_output(
            graph, {col_v, SocketType::vector}, SocketType::color,
            unique_name(node.name + "_tc"));
    }
    if (sid == "triplanar_file_texture" || sid.starts_with("triplanar_file_texture(")) {
        bool obj_space = false;
        if (const auto *oin = resolve_direct_material_input(find_input(node, "object_space"));
            oin != nullptr && oin->value) {
            obj_space = value_as_bool(*oin->value).value_or(false);
        }
        const float mpu = options.meters_per_unit > 0.0f ? options.meters_per_unit : 1.0f;
        const auto geom = graph.add_node(node_type::geometry, unique_name(node.name + "_geom"));
        OutputRef p_m{};
        if (obj_space) {
            const auto tc = graph.add_node(
                node_type::texture_coordinate, unique_name(node.name + "_tc"));
            p_m = convert_output(
                graph, {OutputRef{.node = tc, .socket = "Object"}, SocketType::point},
                SocketType::vector, unique_name(node.name + "_obj")).ref;
        } else {
            p_m = convert_output(
                graph, {OutputRef{.node = geom, .socket = "Position"}, SocketType::point},
                SocketType::vector, unique_name(node.name + "_pos")).ref;
        }
        const OutputRef pos_su = add_vec_math_op(
            node.name + "_psu", "SCALE", p_m, {},
            std::nullopt, {}, std::nullopt, {}, std::nullopt, 1.0f / mpu);
        const OutputRef pos_usd = convert_world_direction(node.name + "_pu", pos_su, WorldFrame::usd);
        const OutputRef n_su = convert_output(
            graph, {OutputRef{.node = geom, .socket = "Normal"}, SocketType::normal},
            SocketType::vector, unique_name(node.name + "_nrm")).ref;
        const OutputRef nrm_usd = convert_world_direction(node.name + "_nu", n_su, WorldFrame::usd);

        const OutputRef pos_c = convert_output(
            graph, {pos_usd, SocketType::vector},
            SocketType::color, unique_name(node.name + "_pc")).ref;
        const auto sep_p = graph.add_node(
            node_type::separate_xyz, unique_name(node.name + "_psep"));
        static_cast<void>(graph.connect(pos_c, sep_p, "Vector"));

        const OutputRef nrm_c = convert_output(
            graph, {nrm_usd, SocketType::vector},
            SocketType::color, unique_name(node.name + "_nc")).ref;
        const auto sep_n = graph.add_node(
            node_type::separate_xyz, unique_name(node.name + "_nsep"));
        static_cast<void>(graph.connect(nrm_c, sep_n, "Vector"));

        const float blend_range = std::clamp(
            constant_float_or(node, {"blend_range"}, 0.5f), 0.05f, 1.0f);
        const float exp_p = std::clamp(1.0f / blend_range, 1.0f, 16.0f);
        auto axis_pow = [&](const char *chan, std::string_view suffix) -> OutputRef {
            const OutputRef a = add_math_op(
                node.name + "_a" + std::string{suffix}, "ABSOLUTE",
                OutputRef{.node = sep_n, .socket = chan}, 0.f, std::nullopt, 0.f);
            return add_math_op(
                node.name + "_p" + std::string{suffix}, "POWER",
                a, 0.f, std::nullopt, exp_p);
        };
        const OutputRef wx0 = axis_pow("X", "x");
        const OutputRef wy0 = axis_pow("Y", "y");
        const OutputRef wz0 = axis_pow("Z", "z");
        const OutputRef wxy = add_math_op(node.name + "_wxy", "ADD", wx0, 0.f, wy0, 0.f);
        const OutputRef wxyz = add_math_op(node.name + "_wxyz", "ADD", wxy, 0.f, wz0, 0.f);
        const OutputRef wsum = add_math_op(
            node.name + "_wsum", "MAXIMUM", wxyz, 0.f, std::nullopt, 1.0e-5f);
        const OutputRef wx = add_math_op(node.name + "_wx", "DIVIDE", wx0, 0.f, wsum, 0.f);
        const OutputRef wy = add_math_op(node.name + "_wy", "DIVIDE", wy0, 0.f, wsum, 0.f);
        const OutputRef wz = add_math_op(node.name + "_wz", "DIVIDE", wz0, 0.f, wsum, 0.f);

        auto pick_param = [&](std::string_view p, std::string_view fb) -> std::string_view {
            const auto *in = resolve_direct_material_input(find_input(node, p));
            return (in != nullptr && in->value) ? p : fb;
        };
        auto pick_tex_param = [&](std::string_view p) -> std::optional<std::string_view> {
            const auto *in = resolve_direct_material_input(find_input(node, p));
            if (in != nullptr && in->value &&
                !value_as_string(*in->value).value_or("").empty()) {
                return p;
            }
            const auto *in1 = resolve_direct_material_input(find_input(node, "texture_1"));
            if (in1 != nullptr && in1->value &&
                !value_as_string(*in1->value).value_or("").empty()) {
                return std::string_view{"texture_1"};
            }
            return std::nullopt;
        };

        struct TriAxis {
            const char *idx;
            const char *u_sock;
            const char *v_sock;
            OutputRef w;
        };
        const std::array<TriAxis, 3u> axes{{
            {"1", "Z", "Y", wx},
            {"2", "X", "Z", wy},
            {"3", "X", "Y", wz},
        }};
        std::optional<OutputRef> tri_sum;
        for (const auto &ax : axes) {
            const std::string tparam = std::string{"texture_"} + ax.idx;
            const auto use_tex = pick_tex_param(tparam);
            if (!use_tex) continue;
            const auto uv_c = graph.add_node(
                node_type::combine_xyz, unique_name(node.name + "_uv" + ax.idx));
            static_cast<void>(graph.connect(
                OutputRef{.node = sep_p, .socket = ax.u_sock}, uv_c, "X"));
            static_cast<void>(graph.connect(
                OutputRef{.node = sep_p, .socket = ax.v_sock}, uv_c, "Y"));
            Vec2f trans{0.f, 0.f};
            Vec2f scale{1.f, 1.f};
            const auto tr_name = pick_param(std::string{"translation_"} + ax.idx, "translation_1");
            if (const auto *in = resolve_direct_material_input(find_input(node, tr_name));
                in != nullptr && in->value) {
                trans = value_as_vec2(*in->value).value_or(Vec2f{0.f, 0.f});
            }
            const auto sc_name = pick_param(std::string{"scaling_"} + ax.idx, "scaling_1");
            if (const auto *in = resolve_direct_material_input(find_input(node, sc_name));
                in != nullptr && in->value) {
                scale = value_as_vec2(*in->value).value_or(Vec2f{1.f, 1.f});
            }
            const auto rot_name = pick_param(std::string{"rotation_"} + ax.idx, "rotation_1");
            const float rot_deg = constant_float_or(node, {rot_name}, 0.0f);
            const OutputRef uv_xformed = apply_2d_uv_transform(
                node.name + "_" + ax.idx,
                OutputRef{.node = uv_c, .socket = "Vector"},
                trans, scale, rot_deg);
            if (const auto tex = lower_mdl_texture(
                    node, *use_tex, suggested_cs, uv_xformed, "REPEAT")) {
                const OutputRef col_v = convert_output(
                    graph, {OutputRef{.node = *tex, .socket = "Color"}, SocketType::color},
                    SocketType::vector, unique_name(node.name + "_cv" + ax.idx)).ref;
                const OutputRef weighted = add_vec_math_op(
                    node.name + "_w" + ax.idx, "SCALE", col_v, {},
                    std::nullopt, {}, std::nullopt, {}, ax.w, 1.0f);
                tri_sum = tri_sum
                    ? add_vec_math_op(node.name + "_sum" + ax.idx, "ADD", *tri_sum, {}, weighted, {})
                    : weighted;
            }
        }
        if (!tri_sum) {
            const auto c = graph.add_node(node_type::constant_color, unique_name(node.name + "_fb"));
            static_cast<void>(graph.set_input(c, "Color", SocketValue::color({1.f, 1.f, 1.f})));
            return TypedOutput{OutputRef{.node = c, .socket = "Color"}, SocketType::color};
        }
        return convert_output(
            graph, {*tri_sum, SocketType::vector}, SocketType::color,
            unique_name(node.name + "_out"));
    }
    if (sid == "blend_colors" || sid.starts_with("blend_colors(")) {
        const int mode = static_cast<int>(
            resolved_constant_int(node, {"mode"}).value_or(0));
        const char *blend_mode = "MIX";
        switch (mode) {
            case 0: blend_mode = "MIX"; break;
            case 1: blend_mode = "ADD"; break;
            case 2: blend_mode = "MULTIPLY"; break;
            case 3: blend_mode = "SCREEN"; break;
            case 4: blend_mode = "OVERLAY"; break;
            case 5: blend_mode = "VALUE"; break;
            case 6: blend_mode = "COLOR"; break;
            default: blend_mode = "MIX"; break;
        }
        const auto mix = graph.add_node(node_type::mix_color, unique_name(node.name + "_bc"));
        static_cast<void>(graph.set_property(mix, "BlendMode", SocketValue::string(blend_mode)));
        static_cast<void>(graph.set_property(mix, "ClampFactor", SocketValue::boolean(true)));
        bind_float_input(node, {"weight"}, mix, "Factor", 1.0f);
        bind_color_input(node, {"color_1"}, mix, "A", {1.f, 1.f, 1.f}, suggested_cs, fallback);
        bind_color_input(node, {"color_2"}, mix, "B", {1.f, 1.f, 1.f}, suggested_cs, fallback);
        return TypedOutput{OutputRef{.node = mix, .socket = "Color"}, SocketType::color};
    }

    add_error("Unsupported USD/MaterialX value shaderId '" + sid + "'",
              node.name);
    return std::nullopt;
}

[[nodiscard]] const UsdShaderInput *UsdLoweringContext::resolve_direct_material_input(
    const UsdShaderInput *in) const noexcept {
    int guard = 0;
    const UsdShaderInput *cur = in;
    while (cur != nullptr && cur->connection &&
           (cur->connection->node.empty() ||
            cur->connection->node == "__material__") &&
           guard++ < 8) {
        cur = find_material_input(cur->connection->output);
    }
    return cur;
}

[[nodiscard]] std::string UsdLoweringContext::uv_reader_name(const UsdShaderNode &reader) const {
    const auto *var = resolve_direct_material_input(
        find_any_input(reader, {"varname", "geomprop"}));
    return var && var->value ? value_as_string(*var->value).value_or("") : std::string{};
}

void UsdLoweringContext::bind_tangent_uv(NodeId nmap, const UsdShaderInput *input) {
    for (std::size_t i = 0; i < network.nodes.size(); ++i) {
        input = resolve_direct_material_input(input);
        if (!input || !input->connection) return;
        const auto *source = network.find_node(input->connection->node);
        if (!source) return;
        const auto &sid = source->shader_id;
        if (sid == "UsdUVTexture" || sid == "ND_image_color3" ||
            sid == "ND_image_color4" || sid == "ND_image_float" ||
            sid == "ND_image_vector2" || sid == "ND_image_vector3") {
            input = find_any_input(*source, {"st", "texcoord"});
        } else if (sid == "UsdTransform2d" || sid == "ND_invert" || sid == "invert" ||
                   sid == "ND_extract" || sid == "extract") {
            input = find_input(*source, "in");
        } else if (sid == "construct_color" || sid.starts_with("construct_color(")) {
            input = find_input(*source, "a");
        } else if (sid == "blend_colors" || sid.starts_with("blend_colors(")) {
            input = find_input(*source, "color_1");
        } else if (sid == "ND_combine3" || sid == "combine3") {
            input = find_any_input(*source, {"in1", "in2", "in3"});
        } else if (sid == "UsdPrimvarReader_float2" || sid == "UsdPrimvarReader_float3" ||
                   sid == "ND_texcoord_vector2" || sid == "ND_geompropvalue_vector2" ||
                   sid == "ND_geompropvalue_vector3") {
            if (const auto name = uv_reader_name(*source); !name.empty()) {
                static_cast<void>(graph.set_property(
                    nmap, "Attribute", SocketValue::string(name)));
            }
            return;
        } else {
            return;
        }
    }
}

[[nodiscard]] std::optional<float> UsdLoweringContext::resolved_constant_float(
    const UsdShaderNode &node,
    std::initializer_list<std::string_view> names) const noexcept {
    const auto *in = find_any_input(node, names);
    const auto *resolved = resolve_direct_material_input(in);
    if (resolved == nullptr) return std::nullopt;
    if (resolved->connection) return std::nullopt;
    if (resolved->value) return value_as_float(*resolved->value);
    return std::nullopt;
}

[[nodiscard]] std::optional<Vec3f> UsdLoweringContext::resolved_constant_vec3(
    const UsdShaderNode &node,
    std::initializer_list<std::string_view> names) const noexcept {
    const auto *in = find_any_input(node, names);
    const auto *resolved = resolve_direct_material_input(in);
    if (resolved == nullptr) return std::nullopt;
    if (resolved->connection) return std::nullopt;
    if (resolved->value) return value_as_vec3(*resolved->value);
    return std::nullopt;
}

[[nodiscard]] std::optional<std::int64_t> UsdLoweringContext::resolved_constant_int(
    const UsdShaderNode &node,
    std::initializer_list<std::string_view> names) const noexcept {
    const auto *in = find_any_input(node, names);
    const auto *resolved = resolve_direct_material_input(in);
    if (resolved == nullptr) return std::nullopt;
    if (resolved->connection) return std::nullopt;
    if (resolved->value) return value_as_int(*resolved->value);
    return std::nullopt;
}

[[nodiscard]] bool UsdLoweringContext::has_resolvable_connection(
    const UsdShaderNode &node,
    std::initializer_list<std::string_view> names) const noexcept {
    const auto *in = find_any_input(node, names);
    if (in == nullptr || !in->connection) return false;
    if (in->connection->node.empty() ||
        in->connection->node == "__material__") {
        const auto *resolved = resolve_direct_material_input(in);
        return resolved != nullptr &&
               (resolved->connection || resolved->value);
    }
    return true;
}

[[nodiscard]] std::optional<std::string> UsdLoweringContext::resolved_asset_path(
    const UsdShaderNode &node,
    std::initializer_list<std::string_view> names) const {
    const auto *in = find_any_input(node, names);
    const auto *resolved = resolve_direct_material_input(in);
    if (resolved != nullptr && resolved->value) {
        return value_as_string(*resolved->value);
    }
    if (in != nullptr && in->value) {
        return value_as_string(*in->value);
    }
    return std::nullopt;
}

[[nodiscard]] std::string UsdLoweringContext::color_channel(std::string_view out_name) {
    const auto lo = to_lower(out_name);
    if (lo == "resultr" || lo == "r") return "R";
    if (lo == "resultg" || lo == "g") return "G";
    if (lo == "resultb" || lo == "b") return "B";
    return {};
}

[[nodiscard]] TypedOutput UsdLoweringContext::extract_channel_output(
    NodeId src_node,
    std::string_view src_socket,
    std::string_view cache_key,
    std::string_view out_name) {
    const auto comp = color_channel(out_name);
    if (!comp.empty()) {
        const std::string sep_key = std::string{cache_key} + "_chan";
        NodeId sep{};
        if (const auto sit = sep_nodes.find(sep_key);
            sit != sep_nodes.end()) {
            sep = sit->second;
        } else {
            sep = graph.add_node(
                node_type::separate_color, unique_name("sep_" + sep_key));
            static_cast<void>(graph.connect(
                OutputRef{.node = src_node, .socket = std::string{src_socket}},
                sep, "Color"));
            sep_nodes.emplace(sep_key, sep);
        }
        return TypedOutput{
            OutputRef{.node = sep, .socket = comp},
            SocketType::floating};
    }
    return TypedOutput{
        OutputRef{.node = src_node, .socket = std::string{src_socket}},
        SocketType::color};
}

} // namespace psycles::compiler::usd_lowering
