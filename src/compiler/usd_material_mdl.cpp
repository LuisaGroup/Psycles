#include "usd_material_lowering.h"

namespace psycles::compiler::usd_lowering {

void UsdLoweringContext::bind_omni_normal(const UsdShaderNode &node, OutputRef uv, NodeId pbr,
                      bool with_detail) {
    const auto base_param = with_detail ? "normalmap_texture" : "normal_map_texture";
    const auto strength_param = with_detail ? "bump_factor" : "normal_map_strength";
    const auto gain_value = resolved_constant_float(node, {strength_param});
    const auto extra = resolved_constant_float(node, {"detail_bump_factor"});
    const auto detail_param = "detail_normalmap_texture";
    const float base_gain = gain_value.value_or(1.f);
    const float detail_gain = extra.value_or(.3f);
    std::optional<NodeId> primary, detail;
    if (base_gain != 0.f) {
        primary = lower_mdl_texture(node, base_param, ImageColorSpace::data, uv);
    }
    if (with_detail && detail_gain != 0.f) {
        const auto path = resolved_asset_path(node, {detail_param});
        if (path && !path->empty()) {
            detail = lower_mdl_texture(node, detail_param, ImageColorSpace::data,
                                       build_mdl_uv(node, true));
        }
    }
    if (!primary && !detail) return;
    const bool flip_u = mdl_switch(node, "flip_tangent_u");
    const bool flip_v = mdl_switch(node, "flip_tangent_v", true);
    const auto scale = [flip_u](float gain) -> Vec3f {
        return {flip_u ? -gain : gain, gain, 1.f};
    };
    const auto sample = [](NodeId id) -> TypedOutput {
        return {OutputRef{id, "Color"}, SocketType::color};
    };
    // The published parameters are uniform. Also handle a graph that
    // drives them from a varying input without changing the normal's Z.
    const bool dynamic_base = primary && !gain_value &&
                              has_resolvable_connection(node, {strength_param});
    const bool dynamic_detail = detail && !extra &&
                                has_resolvable_connection(node, {"detail_bump_factor"});
    const auto filter = [&](NodeId id, float gain, std::string_view parameter, bool dynamic) {
        const auto s = scale(dynamic ? 1.f : gain);
        const auto v = convert_output(graph, sample(id), SocketType::vector,
                                      unique_name("encoded_normal"));
        auto n = add_vec_math_op("decode_normal", "MULTIPLY_ADD", v.ref, {},
                                 std::nullopt, {2.f * s.x, 2.f * s.y, 2.f},
                                 std::nullopt, {-s.x, -s.y, -1.f});
        if (dynamic) {
            const auto f = graph.add_node(node_type::combine_xyz, unique_name("bump_scale"));
            bind_float_input(node, {parameter}, f, "X", gain);
            bind_float_input(node, {parameter}, f, "Y", gain);
            static_cast<void>(graph.set_input(f, "Z", SocketValue::floating(1.f)));
            n = add_vec_math_op("gain", "MULTIPLY", n, {}, OutputRef{f, "Vector"}, {});
        }
        return add_vec_math_op("unit_normal", "NORMALIZE", n, {}, std::nullopt, {});
    };
    OutputRef encoded;
    if ((!detail || !primary) && !dynamic_base && !dynamic_detail) {
        // The normal-map node normalizes after transforming into the
        // shading frame. A unit gain needs no extra vector arithmetic.
        const auto s = scale(primary ? base_gain : detail_gain);
        encoded = texture_rgb(sample(primary ? *primary : *detail), s,
                              {.5f * (1.f - s.x), .5f * (1.f - s.y), 0.f}, false).ref;
    } else {
        OutputRef unit;
        if (primary) unit = filter(*primary, base_gain, strength_param, dynamic_base);
        if (detail) {
            const auto grain = filter(*detail, detail_gain, "detail_bump_factor", dynamic_detail);
            if (!primary) {
                unit = grain;
            } else {
                unit = reorient_normal(unit, grain);
            }
        }
        const auto color = add_vec_math_op("encode_normal", "MULTIPLY_ADD", unit, {},
                                           std::nullopt, {.5f, .5f, .5f}, std::nullopt,
                                           {.5f, .5f, .5f});
        encoded = convert_output(graph, {color, SocketType::vector}, SocketType::color,
                                 unique_name("encoded_result")).ref;
    }
    const auto map = bind_tangent_normal(node, encoded, pbr, flip_v);
    static_cast<void>(graph.set_input(map, "Strength", SocketValue::floating(1.f)));
}

NodeId UsdLoweringContext::bind_tangent_normal(const UsdShaderNode &node, OutputRef encoded, NodeId pbr,
                           bool flip_v) {
    // A common V reflection commutes with the rotation above. Apply it
    // once through the normal node instead of expanding channel math.
    const auto map = graph.add_node(node_type::normal_map, unique_name(node.name + "_nmap"));
    static_cast<void>(graph.set_property(
        map, "Convention", SocketValue::string(flip_v ? "DIRECTX" : "OPENGL")));
    static_cast<void>(graph.set_property(map, "Space", SocketValue::string("TANGENT")));
    static_cast<void>(graph.set_property(map, "Base", SocketValue::string("ORIGINAL")));
    const int index = static_cast<int>(resolved_constant_int(node, {"uv_space_index"}).value_or(0));
    if (index > 0) {
        static_cast<void>(graph.set_property(
            map, "Attribute", SocketValue::string("st" + std::to_string(index))));
    }
    static_cast<void>(graph.connect(encoded, map, "Color"));
    static_cast<void>(graph.connect(OutputRef{map, "Normal"}, pbr, "Normal"));
    return map;
}

void UsdLoweringContext::bind_omni_surface_normal(const UsdShaderNode &node, OutputRef uv, NodeId pbr) {
    const auto gain = resolved_constant_float(node, {"geometry_normal_strength"}).value_or(1.f);
    if (gain == 0.f) return;
    const auto tex = lower_mdl_texture(node, "geometry_normal_image", ImageColorSpace::data, uv);
    if (!tex) return;
    // OmniImage's ordinary XYZ format blends the decoded vector with
    // (0,0,1) *before* normalizing, including for strengths above one.
    const bool r = mdl_switch(node, "geometry_normal_image_flip_r_channel");
    const bool g = mdl_switch(node, "geometry_normal_image_flip_g_channel");
    const bool b = mdl_switch(node, "geometry_normal_image_flip_b_channel");
    OutputRef encoded{*tex, "Color"};
    if (r || b || gain != 1.f) {
        const auto v = convert_output(graph, {encoded, SocketType::color},
                                      SocketType::vector, unique_name("surface_xyz"));
        const Vec3f scale{r ? -gain : gain, gain, b ? -gain : gain};
        const Vec3f bias{.5f * (1.f - scale.x), .5f * (1.f - gain),
                         1.f - .5f * (gain + scale.z)};
        const auto adjusted = add_vec_math_op("surface_normal", "MULTIPLY_ADD", v.ref, {},
                                               std::nullopt, scale, std::nullopt, bias);
        encoded = convert_output(graph, {adjusted, SocketType::vector},
                                 SocketType::color, unique_name("surface_encoded")).ref;
    }
    const auto map = bind_tangent_normal(node, encoded, pbr, !g);
    static_cast<void>(graph.set_input(map, "Strength", SocketValue::floating(1.f)));
}

[[nodiscard]] bool UsdLoweringContext::mdl_switch(const UsdShaderNode &node, std::string_view name,
                              bool fallback) const {
    const auto *input = resolve_direct_material_input(find_input(node, name));
    return input && input->value ? value_as_bool(*input->value).value_or(fallback) : fallback;
}

[[nodiscard]] OutputRef UsdLoweringContext::mdl_mono(const UsdShaderNode &node, NodeId image,
                                 std::string_view parameter, int default_mode) {
    const auto name = to_lower(resolved_asset_path(node, {parameter}).value_or(""));
    const auto mode = resolved_constant_int(node, {parameter}).value_or(
        name.ends_with("alpha") ? 0 : name.ends_with("average") ? 1 :
        name.ends_with("luminance") ? 2 : name.ends_with("maximum") ? 3 : default_mode);
    if (mode == 0) return OutputRef{image, "Alpha"};
    if (mode == 3) {
        const auto sep = graph.add_node(node_type::separate_color, unique_name("mono"));
        static_cast<void>(graph.connect(OutputRef{image, "Color"}, sep, "Color"));
        const auto rg = add_math_op("max_rg", "MAXIMUM",
                                    OutputRef{sep, "R"}, 0.f, OutputRef{sep, "G"}, 0.f);
        return add_math_op("max_rgb", "MAXIMUM", rg, 0.f, OutputRef{sep, "B"}, 0.f);
    }
    const auto v = convert_output(graph, {OutputRef{image, "Color"}, SocketType::color},
                                  SocketType::vector, unique_name("mono_rgb"));
    const Vec3f weights = mode == 2 ? Vec3f{.212671f, .715160f, .072169f}
                                    : Vec3f{1.f / 3.f, 1.f / 3.f, 1.f / 3.f};
    auto dot = add_vec_math_op("mono", "DOT_PRODUCT", v.ref, {}, std::nullopt, weights);
    dot.socket = "Value";
    return dot;
}

void UsdLoweringContext::bind_mdl_cutout(NodeId pbr, std::optional<OutputRef> alpha, float constant,
                     float threshold) {
    if (alpha) {
        if (threshold != 0.f) {
            const auto below = add_math_op("below_threshold", "LESS_THAN", *alpha,
                                          0.f, std::nullopt, threshold);
            alpha = add_math_op("cutout", "SUBTRACT", std::nullopt, 1.f, below, 0.f);
        }
        static_cast<void>(graph.connect(*alpha, pbr, "Alpha"));
    } else {
        const auto a = threshold == 0.f ? constant : float(constant >= threshold);
        static_cast<void>(graph.set_input(pbr, "Alpha", SocketValue::floating(a)));
    }
}

[[nodiscard]] std::optional<OutputRef> UsdLoweringContext::lower_omni_pbr(const UsdShaderNode &node) {
    const auto pbr = graph.add_node(node_type::principled_bsdf, node.name);
    const OutputRef uv_vec = build_mdl_uv(node);

    // BaseColor with desaturation, add, brightness, tint, and optional baked AO.
    OutputRef base_col{};
    if (const auto dtex = lower_mdl_texture(node, "diffuse_texture", ImageColorSpace::srgb, uv_vec)) {
        base_col = {.node = *dtex, .socket = "Color"};
    } else {
        base_col = lower_color_value(
            node, {"diffuse_color_constant"}, {0.2f, 0.2f, 0.2f},
            ImageColorSpace::srgb).ref;
    }
    const float desat = constant_float_or(node, {"albedo_desaturation"}, 0.0f);
    if (std::abs(desat) > 1.0e-5f) {
        const auto hsv = graph.add_node(node_type::hue_saturation, unique_name(node.name + "_ds"));
        static_cast<void>(graph.set_input(hsv, "Hue", SocketValue::floating(0.5f)));
        static_cast<void>(graph.set_input(hsv, "Saturation", SocketValue::floating(std::clamp(1.0f - desat, 0.0f, 1.0f))));
        static_cast<void>(graph.set_input(hsv, "Value", SocketValue::floating(1.0f)));
        static_cast<void>(graph.set_input(hsv, "Factor", SocketValue::floating(1.0f)));
        static_cast<void>(graph.connect(base_col, hsv, "Color"));
        base_col = {.node = hsv, .socket = "Color"};
    }
    const float alb_add = constant_float_or(node, {"albedo_add"}, 0.0f);
    const float alb_bri = constant_float_or(node, {"albedo_brightness"}, 1.0f);
    if (std::abs(alb_add) > 1.0e-5f || std::abs(alb_bri - 1.0f) > 1.0e-5f) {
        auto vec = convert_output(graph, {base_col, SocketType::color}, SocketType::vector, node.name + "_bv").ref;
        if (std::abs(alb_add) > 1.0e-5f) {
            vec = add_vec_math_op(node.name + "_ba", "ADD", vec, {},
                                  std::nullopt, {alb_add, alb_add, alb_add});
        }
        if (std::abs(alb_bri - 1.0f) > 1.0e-5f) {
            vec = add_vec_math_op(node.name + "_bb", "SCALE", vec, {},
                                  std::nullopt, {}, std::nullopt, {}, std::nullopt, alb_bri);
        }
        base_col = convert_output(graph, {vec, SocketType::vector}, SocketType::color, node.name + "_bc").ref;
    }
    const auto tint = resolved_constant_vec3(node, {"diffuse_tint"}).value_or(Vec3f{1.f, 1.f, 1.f});
    if (tint != Vec3f{1.f, 1.f, 1.f}) {
        const auto mul = graph.add_node(node_type::multiply_color, unique_name(node.name + "_tint"));
        static_cast<void>(graph.set_input(mul, "Factor", SocketValue::floating(1.0f)));
        static_cast<void>(graph.connect(base_col, mul, "A"));
        static_cast<void>(graph.set_input(mul, "B", SocketValue::color(tint)));
        base_col = {.node = mul, .socket = "Color"};
    }
    const bool orm_en = mdl_switch(node, "enable_ORM_texture");
    std::optional<NodeId> orm_sep;
    if (orm_en) {
        if (const auto otex = lower_mdl_texture(node, "ORM_texture", ImageColorSpace::data, uv_vec)) {
            const auto sep = graph.add_node(node_type::separate_color, unique_name(node.name + "_orm"));
            static_cast<void>(graph.connect(OutputRef{*otex, "Color"}, sep, "Color"));
            orm_sep = sep;
        }
    }
    const float ao_to_diff = constant_float_or(node, {"ao_to_diffuse"}, 0.0f);
    if (options.multiply_baked_occlusion && ao_to_diff > 0.0f) {
        std::optional<TypedOutput> ao_chan;
        if (orm_sep) {
            ao_chan = TypedOutput{OutputRef{*orm_sep, "R"}, SocketType::floating};
        } else if (const auto aotex = lower_mdl_texture(node, "ao_texture", ImageColorSpace::data, uv_vec)) {
            ao_chan = TypedOutput{OutputRef{*aotex, "Color"}, SocketType::color};
        }
        if (ao_chan) {
            const auto mul = graph.add_node(node_type::multiply_color, unique_name(node.name + "_ao"));
            static_cast<void>(graph.set_input(mul, "Factor", SocketValue::floating(std::clamp(ao_to_diff, 0.0f, 1.0f))));
            static_cast<void>(graph.connect(base_col, mul, "A"));
            const auto ao_c = convert_output(graph, *ao_chan, SocketType::color, node.name + "_aoc");
            static_cast<void>(graph.connect(ao_c.ref, mul, "B"));
            base_col = {.node = mul, .socket = "Color"};
        }
    }
    static_cast<void>(graph.connect(base_col, pbr, "BaseColor"));

    auto bind_mdl_scalar_channel = [&](std::optional<OutputRef> tex_chan,
                                       std::string_view const_name,
                                       float const_def,
                                       std::string_view infl_name,
                                       std::string_view sock_name) {
        // OmniPBR lerps towards the sampled scalar, even for an empty
        // texture handle, which returns zero. A specified file that fails
        // to resolve has already produced a diagnostic in resolve_image.
        const auto factor = resolved_constant_float(node, {infl_name});
        const auto value = resolved_constant_float(node, {const_name});
        const bool dynamic = !factor && has_resolvable_connection(node, {infl_name});
        const float infl = factor.value_or(0.f);
        if (!dynamic && infl == 0.f) {
            bind_float_input(node, {const_name}, pbr, sock_name, const_def);
            return;
        }
        if (!dynamic && !tex_chan && (value || !has_resolvable_connection(node, {const_name}))) {
            const float c = value.value_or(const_def);
            static_cast<void>(graph.set_input(pbr, std::string{sock_name},
                                               SocketValue::floating(c * (1.f - infl))));
            return;
        }
        if (!dynamic && tex_chan && infl == 1.f) {
            static_cast<void>(graph.connect(*tex_chan, pbr, std::string{sock_name}));
            return;
        }
        const auto mx = graph.add_node(node_type::mix_float, unique_name(node.name + "_" + std::string{sock_name}));
        static_cast<void>(graph.set_property(mx, "ClampFactor", SocketValue::boolean(false)));
        bind_float_input(node, {infl_name}, mx, "Factor", 0.f);
        bind_float_input(node, {const_name}, mx, "A", const_def);
        if (tex_chan) static_cast<void>(graph.connect(*tex_chan, mx, "B"));
        else static_cast<void>(graph.set_input(mx, "B", SocketValue::floating(0.f)));
        static_cast<void>(graph.connect(OutputRef{mx, "Value"}, pbr, std::string{sock_name}));
    };

    std::optional<OutputRef> rough_chan;
    std::optional<OutputRef> metal_chan;
    if (orm_sep) {
        rough_chan = OutputRef{*orm_sep, "G"};
        metal_chan = OutputRef{*orm_sep, "B"};
    } else if (!orm_en) {
        if (const auto rtex = lower_mdl_texture(node, "reflectionroughness_texture", ImageColorSpace::data, uv_vec)) {
            const auto sep = graph.add_node(node_type::separate_color, unique_name(node.name + "_rsep"));
            static_cast<void>(graph.connect(OutputRef{*rtex, "Color"}, sep, "Color"));
            rough_chan = OutputRef{sep, "R"};
        }
        if (const auto mtex = lower_mdl_texture(node, "metallic_texture", ImageColorSpace::data, uv_vec)) {
            const auto sep = graph.add_node(node_type::separate_color, unique_name(node.name + "_msep"));
            static_cast<void>(graph.connect(OutputRef{*mtex, "Color"}, sep, "Color"));
            metal_chan = OutputRef{sep, "R"};
        }
    }
    bind_mdl_scalar_channel(rough_chan, "reflection_roughness_constant", 0.5f,
                            "reflection_roughness_texture_influence", "Roughness");
    bind_mdl_scalar_channel(metal_chan, "metallic_constant", 0.0f,
                            "metallic_texture_influence", "Metallic");
    bind_float_input(node, {"specular_level"}, pbr, "SpecularIORLevel", 0.5f);

    if (mdl_switch(node, "enable_emission")) {
        std::optional<OutputRef> em_col;
        const auto *ec_in = find_any_input(node, {"emissive_color"});
        const auto ec_val = resolved_constant_vec3(node, {"emissive_color"});
        if (const auto etex = lower_mdl_texture(node, "emissive_color_texture", ImageColorSpace::srgb, uv_vec)) {
            em_col = OutputRef{*etex, "Color"};
            // A valid map replaces the constant color. Only the optional
            // emissive mask and intensity multiply the texture.
        }
        if (const auto mtex = lower_mdl_texture(node, "emissive_mask_texture", ImageColorSpace::data, uv_vec)) {
            const auto mul = graph.add_node(node_type::multiply_color, unique_name(node.name + "_em"));
            static_cast<void>(graph.set_input(mul, "Factor", SocketValue::floating(1.0f)));
            if (em_col) static_cast<void>(graph.connect(*em_col, mul, "A"));
            else bind_color_input(node, {"emissive_color"}, mul, "A", {1.f, 0.1f, 0.1f}, ImageColorSpace::srgb);
            static_cast<void>(graph.connect(OutputRef{*mtex, "Color"}, mul, "B"));
            em_col = OutputRef{mul, "Color"};
        }
        const bool constant_black_emission =
            !em_col &&
            (ec_in == nullptr || !ec_in->connection.has_value()) &&
            ec_val && ec_val->x <= 0.0f && ec_val->y <= 0.0f && ec_val->z <= 0.0f;
        if (constant_black_emission) {
            static_cast<void>(graph.set_input(pbr, "EmissionColor", SocketValue::color({0.f, 0.f, 0.f})));
            static_cast<void>(graph.set_input(pbr, "EmissionStrength", SocketValue::floating(0.0f)));
        } else {
            if (em_col) static_cast<void>(graph.connect(*em_col, pbr, "EmissionColor"));
            else bind_color_input(node, {"emissive_color"}, pbr, "EmissionColor", {1.f, 0.1f, 0.1f}, ImageColorSpace::srgb);
            bind_float_input(node, {"emissive_intensity"}, pbr, "EmissionStrength", 40.f);
        }
    } else {
        static_cast<void>(graph.set_input(pbr, "EmissionStrength", SocketValue::floating(0.0f)));
    }

    if (mdl_switch(node, "enable_opacity")) {
        const bool use_texture = mdl_switch(node, "enable_opacity_texture");
        std::optional<OutputRef> alpha;
        if (use_texture) {
            if (const auto tex = lower_mdl_texture(node, "opacity_texture", ImageColorSpace::data, uv_vec)) {
                alpha = mdl_mono(node, *tex, "opacity_mode", 1);
            }
        }
        const float fallback = use_texture ? 0.f :
            resolved_constant_float(node, {"opacity_constant"}).value_or(1.f);
        bind_mdl_cutout(pbr, alpha, fallback,
                        resolved_constant_float(node, {"opacity_threshold"}).value_or(0.f));
    }

    bind_omni_normal(node, uv_vec, pbr, true);
    return OutputRef{.node = pbr, .socket = "Closure"};
}

[[nodiscard]] std::optional<OutputRef> UsdLoweringContext::lower_omni_glass(
    const UsdShaderNode &node,
    bool opacity_variant) {
    const auto pbr = graph.add_node(node_type::principled_bsdf, node.name);
    const OutputRef uv_vec = build_mdl_uv(node);
    static_cast<void>(graph.set_input(pbr, "TransmissionWeight", SocketValue::floating(1.0f)));
    bind_float_input(node, {"glass_ior"}, pbr, "IOR", 1.491f);
    const auto cutout = resolved_constant_float(node, {"cutout_opacity", "opacity"}).value_or(1.f);
    const auto cutout_map = resolved_asset_path(node, {"cutout_opacity_texture"});
    // The cutout input selects a sheet even if its alpha contribution
    // has been disabled. The material variant only changes the default.
    const bool thin = mdl_switch(node, "thin_walled") || cutout != 1.f ||
                      (cutout_map && !cutout_map->empty());
    static_cast<void>(graph.set_input(pbr, "ThinWall", SocketValue::boolean(thin)));
    if (mdl_switch(node, "enable_opacity", opacity_variant)) {
        std::optional<OutputRef> alpha;
        if (const auto tex = lower_mdl_texture(
                node, "cutout_opacity_texture", ImageColorSpace::data, uv_vec)) {
            alpha = mdl_mono(node, *tex, "cutout_opacity_mono_source", 0);
        }
        bind_mdl_cutout(pbr, alpha, cutout,
                        resolved_constant_float(node, {"opacity_threshold"}).value_or(0.f));
    }

    // Each interface uses its own transmission and reflection colors.
    // OmniGlass delegates both to the validity of the respective
    // texture, independently of the legacy use_glass_color_texture.
    const auto color = [&](std::string_view key, std::string_view socket) {
        if (const auto tex = lower_mdl_texture(
                node, std::string{key} + "_texture", ImageColorSpace::srgb, uv_vec)) {
            static_cast<void>(graph.connect(OutputRef{*tex, "Color"}, pbr, std::string{socket}));
        } else {
            bind_color_input(node, {key}, pbr, socket, {1.f, 1.f, 1.f}, ImageColorSpace::srgb);
        }
    };
    static_cast<void>(graph.set_property(
        pbr, "TransmissionColorMode", SocketValue::string("INDEPENDENT")));
    color("glass_color", "TransmissionTint");
    color("reflection_color", "SpecularTint");

    // The SDK's volume absorption coefficient is expressed per world
    // meter. Core geometry has already been converted to meters.
    const float sigma_a = resolved_constant_float(node, {"depth"}).value_or(.001f);
    if (!thin && !network.volume_output && sigma_a > 0.f && std::isfinite(sigma_a)) {
        const auto interior = graph.add_node(node_type::volume_coefficients,
                                             unique_name(node.name + "_interior"));
        static_cast<void>(graph.set_input(
            interior, "ScatterCoefficients", SocketValue::vector({0.f, 0.f, 0.f})));
        static_cast<void>(graph.set_input(
            interior, "AbsorptionCoefficients", SocketValue::vector({sigma_a, sigma_a, sigma_a})));
        graph.set_root(ShaderDomain::volume, OutputRef{interior, "Volume"});
    }

    const auto rough = lower_mdl_texture(node, "roughness_texture", ImageColorSpace::data, uv_vec);
    if (rough) {
        const auto value = mdl_mono(node, *rough, {}, 3);
        const auto amount = resolved_constant_float(node, {"roughness_texture_influence"});
        if (amount == 1.f || (!amount && !has_resolvable_connection(
                node, {"roughness_texture_influence"}))) {
            static_cast<void>(graph.connect(value, pbr, "Roughness"));
        } else {
            const auto mix = graph.add_node(node_type::mix_float, unique_name(node.name + "_frost"));
            static_cast<void>(graph.set_property(mix, "ClampFactor", SocketValue::boolean(false)));
            bind_float_input(node, {"roughness_texture_influence"}, mix, "Factor", 1.f);
            bind_float_input(node, {"frosting_roughness"}, mix, "A", 0.f);
            static_cast<void>(graph.connect(value, mix, "B"));
            static_cast<void>(graph.connect(OutputRef{mix, "Value"}, pbr, "Roughness"));
        }
    } else {
        bind_float_input(node, {"frosting_roughness"}, pbr, "Roughness", 0.f);
    }
    bind_omni_normal(node, uv_vec, pbr, false);
    return OutputRef{.node = pbr, .socket = "Closure"};
}

[[nodiscard]] UsdLoweringContext::ScalarSocket UsdLoweringContext::scalar_socket(
    const UsdShaderNode &node, std::string_view name, float fallback) {
    const auto *in = resolve_direct_material_input(find_input(node, name));
    if (in && in->connection) {
        if (const auto out = lower_connection(*in->connection, ImageColorSpace::data)) {
            return {fallback, convert_output(
                graph, *out, SocketType::floating, unique_name(node.name + "_f")).ref};
        }
    }
    return {resolved_constant_float(node, {name}).value_or(fallback)};
}

void UsdLoweringContext::bind_scalar(NodeId id, std::string_view socket, const ScalarSocket &x) {
    if (x.link) {
        static_cast<void>(graph.connect(*x.link, id, std::string{socket}));
    } else {
        static_cast<void>(graph.set_input(
            id, std::string{socket}, SocketValue::floating(x.value)));
    }
}

[[nodiscard]] UsdLoweringContext::ScalarSocket UsdLoweringContext::omni_surface_scalar(const UsdShaderNode &node,
                                                std::string_view parameter, float fallback,
                                                OutputRef uv) {
    const auto image = std::string{parameter} + "_image";
    const auto tex = lower_mdl_texture(node, image, ImageColorSpace::data, uv);
    if (!tex) return scalar_socket(node, parameter, fallback);
    const auto key = image + "_alpha_mode";
    const auto name = to_lower(resolved_asset_path(node, {key}).value_or(""));
    const auto mode = resolved_constant_int(node, {key}).value_or(
        name.ends_with("alpha_red") ? 1 : name.ends_with("alpha_green") ? 2 :
        name.ends_with("alpha_blue") ? 3 : name.ends_with("alpha_white") ? 4 :
        name.ends_with("alpha_black") ? 5 : name.ends_with("alpha_luminance") ? 6 :
        name.ends_with("alpha_average") ? 7 : 0);
    if (mode >= 1 && mode <= 3) {
        const auto sep = graph.add_node(node_type::separate_color, unique_name(image));
        static_cast<void>(graph.connect(OutputRef{*tex, "Color"}, sep, "Color"));
        return {0.f, OutputRef{sep, mode == 1 ? "R" : mode == 2 ? "G" : "B"}};
    }
    if (mode == 4 || mode == 5) return {mode == 4 ? 1.f : 0.f};
    return {0.f, mdl_mono(node, *tex, {}, mode == 6 ? 2 : mode == 7 ? 1 : 0)};
}

[[nodiscard]] std::optional<OutputRef> UsdLoweringContext::lower_omni_surface(const UsdShaderNode &node) {
    const auto pbr = graph.add_node(node_type::principled_bsdf, node.name);
    const auto uv = build_mdl_uv(node);
    const auto scalar = [&](std::string_view name, float fallback, float scale = 1.f) {
        auto x = omni_surface_scalar(node, name, fallback, uv);
        if (scale != 1.f) {
            if (x.link) x.link = add_math_op("scale", "MULTIPLY", x.link, 0.f, std::nullopt, scale);
            else x.value *= scale;
        }
        return x;
    };
    const auto color = [&](std::string_view name, std::string_view socket,
                           ScalarSocket weight = {1.f}, bool vector = false) {
        const auto image = std::string{name} + "_image";
        std::optional<OutputRef> rgb;
        if (const auto tex = lower_mdl_texture(node, image, ImageColorSpace::srgb, uv)) {
            rgb = OutputRef{*tex, "Color"};
        } else if (const auto *in = resolve_direct_material_input(find_input(node, name));
                   in && in->connection) {
            if (auto out = lower_connection(*in->connection, ImageColorSpace::srgb)) {
                rgb = convert_output(graph, *out, SocketType::color, unique_name(image)).ref;
            }
        }
        const auto c = resolved_constant_vec3(node, {name}).value_or(Vec3f{1.f, 1.f, 1.f});
        if (!rgb && !weight.link) {
            const Vec3f value{c.x * weight.value, c.y * weight.value, c.z * weight.value};
            static_cast<void>(graph.set_input(pbr, std::string{socket},
                vector ? SocketValue::vector(value) : SocketValue::color(value)));
            return;
        }
        if (weight.is(1.f) && !vector) {
            static_cast<void>(graph.connect(*rgb, pbr, std::string{socket}));
            return;
        }
        std::optional<OutputRef> v;
        if (rgb) v = convert_output(graph, {*rgb, SocketType::color},
                                    SocketType::vector, unique_name(image)).ref;
        if (!weight.is(1.f)) v = add_vec_math_op("weight", "SCALE", v, c, std::nullopt, {},
                                                 std::nullopt, {}, weight.link, weight.value);
        if (!vector) v = convert_output(graph, {*v, SocketType::vector},
                                         SocketType::color, unique_name(image)).ref;
        static_cast<void>(graph.connect(*v, pbr, std::string{socket}));
    };

    color("diffuse_reflection_color", "BaseColor", scalar("diffuse_reflection_weight", .8f));
    bind_scalar(pbr, "Metallic", scalar("metalness", 0.f));
    bind_scalar(pbr, "Roughness", scalar("specular_reflection_roughness", .2f));
    bind_float_input(node, {"specular_reflection_ior"}, pbr, "IOR", 1.5f);
    // MDL's unit layer weight leaves dielectric F0 at ((eta-1)/(eta+1))^2.
    // This matches Principled at level .5, not 1. Its grazing curve differs.
    bind_scalar(pbr, "SpecularIORLevel", scalar("specular_reflection_weight", 1.f, .5f));
    color("specular_reflection_color", "SpecularTint");

    const bool thin = mdl_switch(node, "thin_walled");
    static_cast<void>(graph.set_input(pbr, "ThinWall", SocketValue::boolean(thin)));
    if (mdl_switch(node, "enable_specular_transmission")) {
        bind_scalar(pbr, "TransmissionWeight", scalar("specular_transmission_weight", 0.f));
        static_cast<void>(graph.set_property(
            pbr, "TransmissionColorMode", SocketValue::string("INDEPENDENT")));
        color("specular_transmission_color", "TransmissionTint");
    }
    if (mdl_switch(node, "enable_diffuse_transmission", mdl_switch(node, "enable_subsurface"))) {
        const auto weight = scalar("subsurface_weight", 0.f);
        bind_scalar(pbr, "SubsurfaceWeight", weight);
        if (!weight.is(0.f)) {
            static_cast<void>(graph.set_property(
                pbr, "SubsurfaceColorMode", SocketValue::string("INDEPENDENT")));
            color("subsurface_transmission_color", "SubsurfaceColor");
            if (thin) {
                // The extra layer is a diffuse BTDF only. The base above
                // already owns the (1 - weight) Lambertian reflection.
                bind_scalar(pbr, "SubsurfaceAnisotropy", {1.f});
            } else {
                // For solids, match the custom per-channel mean free path
                // in scene units. Principled uses a surface random walk.
                const float mpu = options.meters_per_unit > 0.f ? options.meters_per_unit : 1.f;
                color("subsurface_scattering_color", "SubsurfaceRadius", {1.f}, true);
                bind_scalar(pbr, "SubsurfaceScale", scalar("subsurface_scale", 1.f, mpu));
                bind_scalar(pbr, "SubsurfaceAnisotropy", scalar("subsurface_anisotropy", 0.f));
            }
        }
    }
    bind_scalar(pbr, "CoatWeight", scalar("coat_weight", 0.f));
    bind_scalar(pbr, "CoatRoughness", scalar("coat_roughness", .1f));
    bind_float_input(node, {"coat_ior"}, pbr, "CoatIOR", 1.5f);
    color("coat_color", "CoatTint");

    const bool em_en = [&]() {
        const auto *in = find_input(node, "enable_emission");
        return in == nullptr || !in->value || value_as_bool(*in->value).value_or(true);
    }();
    if (em_en) {
        const float ew = constant_float_or(node, {"emission_weight"}, 0.0f);
        const float ei = constant_float_or(node, {"emission_intensity"}, 1.0f);
        if (ew > 0.0f && ei > 0.0f) {
            bind_color_input(node, {"emission_color"}, pbr, "EmissionColor", {1.f, 1.f, 1.f}, ImageColorSpace::srgb);
            static_cast<void>(graph.set_input(pbr, "EmissionStrength", SocketValue::floating(ew * ei)));
        }
    }
    if (mdl_switch(node, "enable_opacity")) {
        const auto opacity = scalar("geometry_opacity", 1.f);
        bind_mdl_cutout(pbr, opacity.link, opacity.value,
                        constant_float_or(node, {"geometry_opacity_threshold"}, 0.f));
    }
    bind_omni_surface_normal(node, uv, pbr);
    return OutputRef{.node = pbr, .socket = "Closure"};
}

[[nodiscard]] std::optional<OutputRef> UsdLoweringContext::lower_omni_project_environment(const UsdShaderNode &node) {
    const auto geom = graph.add_node(node_type::geometry, unique_name(node.name + "_geom"));
    const float mpu = options.meters_per_unit > 0.0f ? options.meters_per_unit : 1.0f;
    const OutputRef geom_pos_v = convert_output(
        graph, {OutputRef{geom, "Position"}, SocketType::point},
        SocketType::vector, node.name + "_gpv").ref;
    const OutputRef pos_su = add_vec_math_op(
        node.name + "_su", "SCALE", geom_pos_v, {},
        std::nullopt, {}, std::nullopt, {}, std::nullopt, 1.0f / mpu);
    const OutputRef pos_usd = convert_world_direction(node.name + "_p", pos_su, WorldFrame::usd);
    const Vec3f offset = resolved_constant_vec3(node, {"offset"}).value_or(Vec3f{0.f, 200.f, 0.f});
    const OutputRef delta_p = add_vec_math_op(
        node.name + "_off", "SUBTRACT", pos_usd, {}, std::nullopt, offset);
    const OutputRef pn = add_vec_math_op(node.name + "_pn", "NORMALIZE", delta_p, {}, std::nullopt, {});
    const OutputRef pn_c = convert_output(
        graph, {pn, SocketType::vector},
        SocketType::color, node.name + "_pnc").ref;
    const auto sep_pn = graph.add_node(node_type::separate_xyz, unique_name(node.name + "_pnsep"));
    static_cast<void>(graph.connect(pn_c, sep_pn, "Vector"));

    constexpr float k_pi = 3.14159265358979323846f;
    const OutputRef neg_pny = add_math_op(
        node.name + "_npny", "MULTIPLY", OutputRef{sep_pn, "Y"}, 0.f, std::nullopt, -1.0f);
    const auto cl_pny = graph.add_node(node_type::clamp_range, unique_name(node.name + "_cl"));
    static_cast<void>(graph.set_property(cl_pny, "Mode", SocketValue::string("MINMAX")));
    static_cast<void>(graph.set_input(cl_pny, "Min", SocketValue::floating(-1.0f)));
    static_cast<void>(graph.set_input(cl_pny, "Max", SocketValue::floating(1.0f)));
    static_cast<void>(graph.connect(neg_pny, cl_pny, "Value"));
    const OutputRef ac = add_math_op(
        node.name + "_ac", "ARCCOSINE", OutputRef{cl_pny, "Result"}, 0.f, std::nullopt, 0.f);
    const OutputRef v_coord = add_math_op(
        node.name + "_v", "MULTIPLY", ac, 0.f, std::nullopt, 1.0f / k_pi);

    const float rot_deg = constant_float_or(node, {"rotation"}, 0.0f);
    const OutputRef at2 = add_math_op(
        node.name + "_at2", "ARCTAN2", OutputRef{sep_pn, "Z"}, 0.f, OutputRef{sep_pn, "X"}, 0.f);
    const OutputRef phi0 = add_math_op(
        node.name + "_phi0", "MULTIPLY", at2, 0.f, std::nullopt, 1.0f / (2.0f * k_pi));
    const OutputRef base_phi = (std::abs(rot_deg) > 1.0e-5f)
        ? add_math_op(node.name + "_phir", "ADD", phi0, 0.f, std::nullopt, rot_deg / 360.0f)
        : phi0;

    auto has_tex_param = [&](std::string_view param) {
        const auto *in = resolve_direct_material_input(find_input(node, param));
        return in != nullptr && in->value && !value_as_string(*in->value).value_or("").empty();
    };
    const bool super_res = node.shader_id == "OmniProject_Environment_SuperResolution" ||
                           has_tex_param("skydome_map2") ||
                           has_tex_param("skydome_map3") ||
                           has_tex_param("skydome_map4");

    std::optional<OutputRef> sky_sum;
    auto accumulate_tex = [&](std::string_view param, OutputRef u_ref, std::string_view ext) {
        const auto uv_c = graph.add_node(node_type::combine_xyz, unique_name(node.name + "_" + std::string{param} + "_uv"));
        static_cast<void>(graph.connect(u_ref, uv_c, "X"));
        static_cast<void>(graph.connect(v_coord, uv_c, "Y"));
        if (const auto tex = lower_mdl_texture(node, param, ImageColorSpace::srgb, {uv_c, "Vector"}, ext)) {
            const OutputRef tc{*tex, "Color"};
            if (!sky_sum) {
                sky_sum = tc;
            } else {
                const auto va = convert_output(graph, {*sky_sum, SocketType::color}, SocketType::vector, node.name + "_sa").ref;
                const auto vb = convert_output(graph, {tc, SocketType::color}, SocketType::vector, node.name + "_sb").ref;
                const auto added = add_vec_math_op(node.name + "_add", "ADD", va, {}, vb, {});
                sky_sum = convert_output(graph, {added, SocketType::vector}, SocketType::color, node.name + "_sc").ref;
            }
        }
    };

    if (super_res) {
        constexpr std::array<std::pair<const char *, float>, 4u> quads{{
            {"skydome_map", -90.0f / 360.0f},
            {"skydome_map2", 0.0f},
            {"skydome_map3", 90.0f / 360.0f},
            {"skydome_map4", 180.0f / 360.0f},
        }};
        for (const auto &[qparam, qoff] : quads) {
            if (!has_tex_param(qparam)) continue;
            const OutputRef phiq = add_math_op(node.name + "_" + std::string{qparam} + "_q", "ADD",
                                               base_phi, 0.f, std::nullopt, qoff);
            const OutputRef phi_wrap = add_math_op(node.name + "_" + std::string{qparam} + "_w", "FRACT",
                                                   phiq, 0.f, std::nullopt, 0.f);
            const OutputRef uq = add_math_op(node.name + "_" + std::string{qparam} + "_u", "MULTIPLY",
                                             phi_wrap, 0.f, std::nullopt, 4.0f);
            accumulate_tex(qparam, uq, "CLIP");
        }
    } else if (has_tex_param("skydome_map")) {
        const OutputRef u_rep = add_math_op(node.name + "_u", "FRACT", base_phi, 0.f, std::nullopt, 0.f);
        accumulate_tex("skydome_map", u_rep, "REPEAT");
    }

    const auto em = graph.add_node(node_type::emission, node.name);
    if (sky_sum) {
        static_cast<void>(graph.connect(*sky_sum, em, "Color"));
    } else {
        bind_color_input(node, {"skydome_color_tint"}, em, "Color", {1.f, 1.f, 1.f}, ImageColorSpace::srgb);
    }
    const float exp_stops = constant_float_or(node, {"exposure"}, 1.0f);
    static_cast<void>(graph.set_input(em, "Strength", SocketValue::floating(std::exp2(exp_stops))));
    emission_sampling = contract::EmissionSampling::none;
    return OutputRef{.node = em, .socket = "Closure"};
}

} // namespace psycles::compiler::usd_lowering
