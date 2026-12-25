#include "context.h"
#include <psycles/compiler/graph/surfaces/layers.h>
#include <psycles/compiler/graph/surfaces/layered_dielectric.h>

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
    ScalarSocket amount;
    if (const auto tint = resolved_constant_float(node, tint_names)) {
        amount.value = *tint <= 1.e-5f ? 0.f : *tint;
    } else if (const auto *input = find_any_input(node, tint_names);
               input && input->connection && has_resolvable_connection(node, tint_names)) {
        if (const auto out = lower_connection(*input->connection, ImageColorSpace::data)) {
            // A color output already encodes the tint. Only a scalar mixes with white.
            if (out->type == SocketType::color) {
                static_cast<void>(graph.connect(out->ref, target_node, std::string{target_socket}));
                return;
            }
            amount.link = convert_output(
                graph, *out, SocketType::floating, node.name + "_tint").ref;
        }
    }
    const auto tint = compiler::surfaces::tint_from_white(
        ops, node.name + "_" + std::string{target_socket}, amount,
        [&](NodeId id, std::string_view socket) {
            bind_color_input(node, base_names, id, socket,
                             {0.5f, 0.5f, 0.5f}, ImageColorSpace::data);
        });
    static_cast<void>(tint.bind(graph, target_node, std::string{target_socket}));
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
            const auto weight = ops.math(node.name + "_shw", "MULTIPLY",
                                         flt.ref, 0.f, std::nullopt, kDisneySheenWeightScale);
            static_cast<void>(graph.connect(weight, pbr, "SheenWeight"));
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
            const auto roughness = ops.math(node.name + "_ccr", "SUBTRACT",
                                            std::nullopt, 1.f, flt.ref, 0.f, true);
            static_cast<void>(graph.connect(roughness, pbr, "CoatRoughness"));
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

    const OutputRef base{pbr, "Closure"};
    const auto amount = resolved_constant_float(node, {"diffTrans"});
    if (amount ? !(*amount > 1.e-5f) : !has_resolvable_connection(node, {"diffTrans"})) {
        return base;
    }
    const bool has_tint = has_resolvable_connection(node, {"transColor"}) ||
                          resolved_constant_vec3(node, {"transColor"}).has_value();
    return compiler::surfaces::mix_translucent(
        ops, node.name, base, normal_ref,
        [&](NodeId id, std::string_view socket) {
            bind_color_input(node, {has_tint ? "transColor" : "baseColor"}, id, socket,
                             {0.5f, 0.5f, 0.5f}, ImageColorSpace::data);
        },
        [&]() -> ScalarSocket {
            // PxrDisney assigns half the diffuse transmission control to the back side.
            if (amount) { return {std::clamp(*amount * .5f, 0.f, 1.f)}; }
            const auto *in = find_any_input(node, {"diffTrans"});
            const auto out = lower_connection(*in->connection, ImageColorSpace::data);
            if (!out) { return {}; }
            const auto flt = convert_output(graph, *out, SocketType::floating, node.name + "_dt");
            return {0.f, ops.math(node.name + "_dthalf", "MULTIPLY",
                                 flt.ref, 0.f, std::nullopt, .5f, true)};
        });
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
    const bool diffuse = enabled("diffuseGain", 1.0f);
    const bool dtrans = two_sided && enabled("diffuseTransmitGain", 0.0f);

    std::optional<OutputRef> normal;
    if (const auto *n = find_any_input(node, {"bumpNormal", "normal"});
        n != nullptr && n->connection) {
        if (const auto o = lower_connection(*n->connection, ImageColorSpace::data)) {
            normal = convert_output(graph, *o, SocketType::normal, node.name + "_nrm").ref;
        }
    }

    // Resolve literals independently of reading the connection. A material
    // interface can expose a constant through a link. Texture gains feed the
    // energy sum as scalars and the individual lobe tints as colors.
    const auto color_input = [&](std::string_view key, Vec3f fallback) {
        return [this, &node, key, fallback](NodeId id, std::string_view socket) {
            bind_color_input(node, {key}, id, socket, fallback, ImageColorSpace::data);
        };
    };
    const auto tint = [&](std::string_view color, std::string_view gain, Vec3f base, float scale) {
        auto c = resolved_constant_vec3(node, {color});
        auto g = resolved_constant_float(node, {gain});
        if (!c && !has_resolvable_connection(node, {color})) c = base;
        if (!g && !has_resolvable_connection(node, {gain})) g = scale;
        const auto label = node.name + "_" + std::string{gain};
        return compiler::surfaces::WeightedTint{
            .label = label,
            .color = c,
            .gain = g,
            .bind_color = color_input(color, base),
            .bind_gain = color_input(gain, {scale, scale, scale}),
            .scalar_gain = [this, &node, gain, scale, label]() -> ScalarSocket {
                if (const auto *in = find_input(node, gain); in && in->connection) {
                    if (const auto out = lower_connection(*in->connection, ImageColorSpace::data)) {
                        return {scale, convert_output(graph, *out, SocketType::floating, label).ref};
                    }
                }
                return {scale};
            }};
    };
    const auto face = resolved_constant_vec3(node, {"specularFaceColor"});
    const bool specular = enabled("clearcoat", 0.f) ||
        (face ? *face != Vec3f{} : (!glass_inputs || has_resolvable_connection(node, {"specularFaceColor"})));
    constexpr Vec3f white{1.f, 1.f, 1.f};
    constexpr Vec3f gray{.5f, .5f, .5f};

    compiler::surfaces::LayeredDielectric params{
        .label = node.name,
        .normal = normal,
        .reflection = reflect,
        .refraction = refract,
        .thin_shadow = refract && enabled("thinShadow", 1.f),
        .two_sided = two_sided,
        .specular_base = specular,
        .transmission = tint("refractionColor", "refractionGain", white, 0.f),
        .diffuse = {},
        .back_diffuse = {},
        .translucent = {},
        .bind_ior = [&](NodeId id, std::string_view socket) {
            bind_float_input(node, {"glassIor", "ior"}, id, socket, 1.5f);
        },
        .bind_roughness = [&](NodeId id, std::string_view socket) {
            bind_float_input(node, {"glassRoughness", "roughness"}, id, socket, 0.f);
        },
        .bind_reflection = color_input("reflectionGain",
                                       {default_reflection, default_reflection, default_reflection}),
        .bind_base = [&](NodeId id) {
            if (!specular) {
                bind_float_input(node, {"diffuseRoughness"}, id, "Roughness", 0.f);
                return;
            }
            bind_float_input(node, {"roughness"}, id, "Roughness", .5f);
            bind_float_input(node, {"ior"}, id, "IOR", 1.5f);
            bind_float_input(node, {"anisotropic"}, id, "Anisotropic", 0.f);
            bind_float_input(node, {"clearcoat"}, id, "CoatWeight", 0.f);
            if (const auto gloss = resolved_constant_float(node, {"clearcoatGloss"})) {
                static_cast<void>(graph.set_input(
                    id, "CoatRoughness", SocketValue::floating(std::clamp(1.f - *gloss, 0.f, 1.f))));
            }
        }};
    if (diffuse) {
        params.diffuse = tint("diffuseColor", "diffuseGain", gray, 1.f);
        if (two_sided && !enabled("diffuseBackUseDiffuseColor", 1.f)) {
            params.back_diffuse = tint("diffuseBackColor", "diffuseGain", gray, 1.f);
        }
    }
    if (dtrans) params.translucent = tint("diffuseTransmitColor", "diffuseTransmitGain", white, 0.f);
    return compiler::surfaces::layered_dielectric(ops, params);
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
