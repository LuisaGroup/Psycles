#include "usd_material_lowering.h"

namespace psycles::compiler::usd_lowering {

void UsdLoweringContext::bind_open_pbr_base_attenuation(
    const UsdShaderNode &node, NodeId pbr, ScalarSocket amount,
    ScalarSocket internal_ratio, ScalarSocket specular_weight, ScalarSocket diffuse_fraction,
    ScalarSocket metal, ScalarSocket opaque_fraction) {
    if (amount.is(0.f) || internal_ratio.is(0.f)) return;
    const auto name = node.name + "_coat_base";
    constexpr Vec3f white{1.f, 1.f, 1.f};
    const auto mix = [&](std::optional<OutputRef> a, OutputRef b, ScalarSocket factor) {
        if (factor.is(1.f)) return b;
        const auto m = graph.add_node(node_type::mix_color, unique_name(name));
        if (a) static_cast<void>(graph.connect(*a, m, "A"));
        else static_cast<void>(graph.set_input(m, "A", SocketValue::color(white)));
        static_cast<void>(graph.connect(b, m, "B"));
        bind_scalar(m, "Factor", factor);
        return OutputRef{.node = m, .socket = "Color"};
    };
    const auto as_vector = [&](OutputRef ref) {
        return convert_output(graph, {ref, SocketType::color}, SocketType::vector,
                              unique_name(name)).ref;
    };
    const auto as_color = [&](OutputRef ref) {
        return convert_output(graph, {ref, SocketType::vector}, SocketType::color,
                              unique_name(name)).ref;
    };
    const auto scale = [&](OutputRef ref, ScalarSocket x) {
        return add_vec_math_op(name, "SCALE", ref, {}, std::nullopt, {},
                               std::nullopt, {}, x.link, x.value);
    };
    const auto base = lower_color_value(node, {"base_color"}, {.8f, .8f, .8f}).ref;
    const auto sss = scalar_socket(node, "subsurface_weight", 0.f);
    const auto base_weight = scalar_socket(node, "base_weight", 1.f);
    const auto weighted = base_weight.is(1.f) ? base
        : as_color(scale(as_vector(base), base_weight));
    auto energy = weighted;
    if (!metal.is(1.f)) {
        energy = mix(std::nullopt, weighted, diffuse_fraction);
        if (!sss.is(0.f)) {
            const auto scatter = lower_color_value(node, {"subsurface_color"}, {.8f, .8f, .8f});
            energy = mix(energy, scatter.ref, sss);
        }
        // Transmission already has its own interface tint or absorbing
        // medium. A clear sheet must pass a white furnace test even if
        // the unused diffuse color is black.
        energy = mix(std::nullopt, energy, opaque_fraction);
    }
    if (!metal.is(0.f)) {
        const auto conductor = specular_weight.is(1.f) ? weighted
            : as_color(scale(as_vector(weighted), specular_weight));
        energy = mix(energy, conductor, metal);
    }
    // (1-K)/(1-K*E) = 1/(1 + K/(1-K)*(1-E)). Bound the energy estimate
    // to avoid a pole from out-of-gamut inputs, preserving the actual colors.
    auto loss = add_vec_math_op(name, "SUBTRACT", std::nullopt, white, as_vector(energy), {});
    loss = add_vec_math_op(name, "MAXIMUM", loss, {}, std::nullopt, {});
    loss = add_vec_math_op(name, "MINIMUM", loss, {}, std::nullopt, white);
    const auto denom = add_vec_math_op(name, "ADD", scale(loss, internal_ratio), {},
                                       std::nullopt, white);
    const auto delta = add_vec_math_op(name, "DIVIDE", std::nullopt, white, denom, {});
    static_cast<void>(graph.connect(mix(std::nullopt, as_color(delta), amount),
                                    pbr, "CoatBaseAttenuation"));
}

void UsdLoweringContext::bind_open_pbr_dielectric(const UsdShaderNode &node, NodeId pbr) {
    using S = ScalarSocket;
    const auto op = [&](const char *name, S a, S b, float folded) -> S {
        if (!a.link && !b.link) return {folded};
        return {0.f, add_math_op(node.name + "_layer", name, a.link, a.value, b.link, b.value)};
    };
    const auto mul = [&](S a, S b) {
        if (a.is(0.f) || b.is(0.f)) return S{};
        if (a.is(1.f)) return b;
        if (b.is(1.f)) return a;
        return op("MULTIPLY", a, b, a.value * b.value);
    };
    const auto add = [&](S a, S b) { return op("ADD", a, b, a.value + b.value); };
    const auto sub = [&](S a, S b) { return op("SUBTRACT", a, b, a.value - b.value); };
    const auto div = [&](S a, S b) { return op("DIVIDE", a, b, b.value != 0.f ? a.value / b.value : 0.f); };
    const auto hi = [&](S a, S b) { return op("MAXIMUM", a, b, std::max(a.value, b.value)); };
    const auto lo = [&](S a, S b) { return op("MINIMUM", a, b, std::min(a.value, b.value)); };
    const auto power = [&](S a, float e) { return op("POWER", a, {e}, std::pow(a.value, e)); };
    const auto blend = [&](S a, S b, S t) {
        if (t.is(0.f)) return a;
        if (t.is(1.f)) return b;
        return add(a, mul(t, sub(b, a)));
    };
    const S one{1.f};
    S eta = hi(scalar_socket(node, "specular_ior", 1.5f), {1e-5f});
    S rough = scalar_socket(node, "specular_roughness", .3f);
    const S coat = scalar_socket(node, "coat_weight", 0.f);
    const S eta_c = hi(scalar_socket(node, "coat_ior", 1.6f), {1e-5f});
    const S rough_c = scalar_socket(node, "coat_roughness", 0.f);
    bind_scalar(pbr, "CoatWeight", coat);
    bind_scalar(pbr, "CoatIOR", eta_c);
    bind_scalar(pbr, "CoatRoughness", rough_c);
    if (!coat.is(0.f)) {
        const auto *sheet = resolve_direct_material_input(
            find_any_input(node, {"geometry_thin_walled", "thin_walled"}));
        const bool window = sheet && sheet->value && value_as_bool(*sheet->value).value_or(false) &&
                            !scalar_socket(node, "transmission_weight", 0.f).is(0.f);
        // Keep the direction of the interface ratio for thin transmission.
        // The BSDF needs both this ratio and the IOR relative to air.
        eta = window ? div(eta, blend(one, eta_c, coat))
                     : blend(eta, hi(div(eta, eta_c), div(eta_c, eta)), coat);
        if (!rough_c.is(0.f) && !eta_c.is(1.f)) {
            // Under the coat, rays cross a refracting boundary. Follow the
            // Adobe OpenPBR BSDF's IOR-dependent broadening estimate.
            // At matched indices even a rough interface cannot deflect rays.
            const S spread = sub(one, lo(eta_c, div(one, eta_c)));
            const S sum = add(power(rough, 4.f), mul(spread, power(rough_c, 4.f)));
            rough = blend(rough, power(lo(one, sum), .25f), coat);
        }
    }
    const S weight = scalar_socket(node, "specular_weight", 1.f);
    if (!weight.is(1.f)) {
        const S root = div(sub(eta, one), add(eta, one));
        const S eps = mul(root, power(hi(weight, {}), .5f));
        const float limit = std::sqrt(.99999f);
        const S safe = lo({limit}, hi({-limit}, eps));
        eta = div(add(one, safe), sub(one, safe));
    }
    if (!coat.is(0.f)) {
        const S dark = scalar_socket(node, "coat_darkening", 1.f);
        const S c = hi(eta_c, one);
        const S metal = scalar_socket(node, "base_metalness", 0.f);
        const S trans = scalar_socket(node, "transmission_weight", 0.f);
        if (!dark.is(0.f) && !c.is(1.f) && !(metal.is(0.f) && trans.is(1.f))) {
            // OpenPBR 1.1 coat, normal-incidence estimate. Interpolate from
            // K_s = F_c to K_r = 1-(1-F_c)/c^2 with the base roughness.
            // Use the modulated base IOR so specular_weight is counted once.
            const auto square = [&](S a) { return mul(a, a); };
            const S f0 = square(div(sub(eta, one), add(eta, one)));
            const S r = blend(one, rough, blend(f0, one, metal));
            const S escape = blend(one, div(one, square(c)), lo(one, hi(r, {})));
            const S inv_transmittance = div(square(add(c, one)), mul({4.f}, c));
            const S ratio = hi(sub(div(inv_transmittance, escape), one), {});
            bind_open_pbr_base_attenuation(node, pbr, mul(coat, dark), ratio,
                                           weight, sub(one, f0), metal, sub(one, trans));
        }
    }
    bind_scalar(pbr, "IOR", eta);
    bind_scalar(pbr, "SpecularIORLevel", {.5f});
    bind_scalar(pbr, "Roughness", rough);
}

[[nodiscard]] bool UsdLoweringContext::bind_open_pbr_interior(const UsdShaderNode &node) {
    const float cm = resolved_constant_float(node, {"transmission_depth"}).value_or(0.f);
    if (!(cm > 0.f) || !std::isfinite(cm)) return false;
    const auto *thin = resolve_direct_material_input(
        find_any_input(node, {"geometry_thin_walled", "thin_walled"}));
    if (thin && thin->value && value_as_bool(*thin->value).value_or(false)) return false;
    if (network.volume_output) return true;

    // A spatially varying surface texture does not define how to look
    // up UVs inside the volume. Retain its interface treatment until
    // an explicit volume domain is available for such networks.
    const auto uniform = [&](std::string_view key) {
        const auto *in = resolve_direct_material_input(find_input(node, key));
        return !in || !in->connection;
    };
    if (!uniform("transmission_color") || !uniform("transmission_scatter") ||
        !uniform("transmission_scatter_anisotropy")) return false;
    const Vec3f color = resolved_constant_vec3(node, {"transmission_color"})
                            .value_or(Vec3f{1.f, 1.f, 1.f});
    const Vec3f scatter = resolved_constant_vec3(node, {"transmission_scatter"})
                              .value_or(Vec3f{});
    // Compute the per-depth optical thickness first. A clear dielectric
    // needs no volume, stack boundary or extra renderer feature.
    const auto loss = [](float t) { return -std::log(std::clamp(t, 1e-30f, 1.f)); };
    const Vec3f sigma_s{std::max(0.f, scatter.x), std::max(0.f, scatter.y),
                        std::max(0.f, scatter.z)};
    const Vec3f a{loss(color.x) - sigma_s.x, loss(color.y) - sigma_s.y,
                  loss(color.z) - sigma_s.z};
    const float shift = -std::min({0.f, a.x, a.y, a.z});
    if (std::max({a.x, a.y, a.z, sigma_s.x, sigma_s.y, sigma_s.z}) == 0.f) return true;
    const float inv_depth = 100.f / cm;
    if (!std::isfinite(inv_depth)) {
        add_error("Invalid OpenPBR transmission depth", node.name, "transmission_depth");
        return false;
    }
    const auto id = graph.add_node(node_type::volume_coefficients, node.name + "_interior");
    static_cast<void>(graph.set_input(id, "ScatterCoefficients", SocketValue::vector({
        sigma_s.x * inv_depth, sigma_s.y * inv_depth, sigma_s.z * inv_depth})));
    static_cast<void>(graph.set_input(id, "AbsorptionCoefficients", SocketValue::vector({
        (a.x + shift) * inv_depth, (a.y + shift) * inv_depth, (a.z + shift) * inv_depth})));
    const auto g = resolved_constant_float(node, {"transmission_scatter_anisotropy"}).value_or(0.f);
    static_cast<void>(graph.set_input(
        id, "Anisotropy", SocketValue::floating(std::clamp(g, -1.f, 1.f))));
    graph.set_root(ShaderDomain::volume, OutputRef{.node = id, .socket = "Volume"});
    return true;
}

[[nodiscard]] std::optional<OutputRef> UsdLoweringContext::lower_materialx_terminal(
    const UsdShaderNode &node) {
    if (const auto it = surface_cache.find(node.name); it != surface_cache.end()) {
        return it->second;
    }
    if (!active_stack.insert(node.name).second) {
        add_error("Cycle in MaterialX surface graph at '" + node.name + "'", node.name);
        return std::nullopt;
    }
    std::optional<OutputRef> result;
    const auto &id = node.shader_id;
    if (UsdMaterialFrontend::is_open_pbr_surface(id) ||
        UsdMaterialFrontend::is_standard_surface(id)) {
        result = lower_materialx_surface(node, UsdMaterialFrontend::is_open_pbr_surface(id));
    } else if (UsdMaterialFrontend::is_surface_mix(id)) {
        const auto child = [&](const char *socket) -> std::optional<OutputRef> {
            const auto *in = resolve_direct_material_input(find_input(node, socket));
            const auto *upstream = in && in->connection
                ? network.find_node(in->connection->node) : nullptr;
            if (!upstream) {
                add_error("MaterialX surface mix needs a connected surface", node.name, socket);
                return std::nullopt;
            }
            return lower_materialx_terminal(*upstream);
        };
        const auto bg = child("bg");
        const auto fg = child("fg");
        // Interior media and dispersion are properties of the whole
        // material in the current contract, not of individual closures.
        if (graph.root(ShaderDomain::volume) || dispersion_abbe > 0.f) {
            add_error("MaterialX surface mixes cannot assign branch-local media or dispersion", node.name);
        } else if (bg && fg) {
            const auto mix = graph.add_node(node_type::mix_closure, node.name);
            // MaterialX mix=0 selects the background. Cycles factor=0
            // selects input A. A connected mask is a data texture.
            bind_float_input(node, {"mix"}, mix, "Factor", 0.f);
            if (graph.connect(*bg, mix, "A") && graph.connect(*fg, mix, "B")) {
                result = OutputRef{.node = mix, .socket = "Closure"};
            } else {
                add_error("Cannot connect MaterialX surface mix", node.name);
            }
        }
    } else {
        add_error("Unsupported MaterialX surface shaderId '" + id + "'", node.name, "info:id");
    }
    active_stack.erase(node.name);
    if (result) surface_cache.emplace(node.name, *result);
    return result;
}

[[nodiscard]] std::optional<OutputRef> UsdLoweringContext::lower_materialx_surface(
    const UsdShaderNode &node,
    bool is_open_pbr) {
    const auto pbr = graph.add_node(node_type::principled_bsdf, node.name);

    // Base color (weighted if base/base_weight < 1) vs transmission_color
    const float tw_const = constant_float_or(
        node, {"transmission_weight", "transmission"}, 0.0f);
    const bool tw_conn = [&]() {
        const auto *in = find_any_input(node, {"transmission_weight", "transmission"});
        return in != nullptr && in->connection.has_value();
    }();
    const float bw = constant_float_or(node, {"base_weight", "base"}, 1.0f);
    const float sw_const = constant_float_or(node, {"subsurface_weight", "subsurface"}, 0.0f);
    const bool sw_conn = has_resolvable_connection(node, {"subsurface_weight", "subsurface"});

    if (is_open_pbr) {
        static_cast<void>(graph.set_property(
            pbr, "LayerModel", SocketValue::string("OPENPBR")));
        using Mode = OpenPbrThinScattering;
        const auto mode = options.open_pbr_thin_scattering;
        static_cast<void>(graph.set_property(
            pbr, "ThinWallScattering",
            SocketValue::string(mode == Mode::single ? "SINGLE" :
                                mode == Mode::cycles ? "CYCLES" : "MULTI")));
    }
    // The transmitted light is tinted per interface independently of the
    // base. A white transmission default must match an explicit white
    // even when the substrate is black or only partially transmitting.
    if (tw_conn || tw_const > 0.0f) {
        static_cast<void>(graph.set_property(
            pbr, "TransmissionColorMode", SocketValue::string("INDEPENDENT")));
        if (!is_open_pbr || !bind_open_pbr_interior(node)) {
            bind_color_input(node, {"transmission_color"}, pbr, "TransmissionTint",
                             {1.0f, 1.0f, 1.0f}, ImageColorSpace::srgb);
        } else {
            static_cast<void>(graph.set_input(
                pbr, "TransmissionTint", SocketValue::color({1.f, 1.f, 1.f})));
        }
    }
    if (bw < 0.9999f) {
        const auto mul =
            graph.add_node(node_type::multiply_color, node.name + "_bw");
        static_cast<void>(
            graph.set_input(mul, "Factor", SocketValue::floating(1.0f)));
        bind_color_input(node, {"base_color"}, mul, "A",
                         {0.8f, 0.8f, 0.8f}, ImageColorSpace::srgb);
        static_cast<void>(
            graph.set_input(mul, "B", SocketValue::color({bw, bw, bw})));
        static_cast<void>(graph.connect(
            OutputRef{.node = mul, .socket = "Color"}, pbr, "BaseColor"));
    } else {
        bind_color_input(node, {"base_color"}, pbr, "BaseColor",
                         {0.8f, 0.8f, 0.8f}, ImageColorSpace::srgb);
    }

    bind_float_input(node, {"base_metalness", "metalness"}, pbr, "Metallic", 0.0f);
    if (is_open_pbr) {
        bind_open_pbr_dielectric(node, pbr);
    } else {
        bind_float_input(node, {"specular_roughness"}, pbr, "Roughness", 0.2f);
        bind_float_input(node, {"specular_ior", "specular_IOR"}, pbr, "IOR", 1.5f);
        // Standard Surface specular = 1 preserves the dielectric F0 from IOR.
        // Principled's neutral level is 0.5, including for connected weights.
        auto level = scalar_socket(
            node, find_input(node, "specular_weight") ? "specular_weight" : "specular", 1.f);
        if (level.link) {
            level.link = add_math_op(node.name + "_specular_level", "MULTIPLY",
                                     level.link, 0.f, std::nullopt, .5f);
        } else {
            level.value *= .5f;
        }
        bind_scalar(pbr, "SpecularIORLevel", level);
        static_cast<void>(graph.set_property(
            pbr, "ReflectanceModel", SocketValue::string("WEIGHTED_REFLECTION")));
        bind_float_input(node, {"coat_weight", "coat"}, pbr, "CoatWeight", 0.0f);
        bind_float_input(node, {"coat_roughness"}, pbr, "CoatRoughness", 0.03f);
        bind_float_input(node, {"coat_ior", "coat_IOR"}, pbr, "CoatIOR", 1.5f);
    }
    bind_float_input(node, {"base_diffuse_roughness", "diffuse_roughness"},
                     pbr, "DiffuseRoughness", 0.0f);
    bind_color_input(node, {"specular_color"}, pbr, "SpecularTint",
                     {1.0f, 1.0f, 1.0f}, ImageColorSpace::srgb);
    // MaterialX uses the base NDF for both reflection and refraction.
    // Preserve the older spelling on OpenPBR networks as a fallback.
    static_cast<void>(graph.set_property(
        pbr, "AnisotropyModel",
        SocketValue::string(is_open_pbr ? "OPENPBR" : "STANDARD_SURFACE")));
    bind_float_input(node, {"specular_roughness_anisotropy", "specular_anisotropy"},
                     pbr, "Anisotropic", 0.0f);
    bind_float_input(node, {"specular_rotation"}, pbr, "AnisotropicRotation", 0.0f);
    // MaterialX Tworld and Nworld are world directions. Only raw USD
    // vectors need the stage rotation. Normal-map and bump nodes have
    // already constructed their output in the renderer's shading frame.
    const auto bind_direction = [&](const UsdShaderInput *in, const char *socket, SocketType type) {
        const auto *input = resolve_direct_material_input(in);
        if (!input) {
            return;
        }
        const auto name = unique_name(node.name + "_" + socket);
        std::optional<TypedOutput> direction;
        if (input->connection) {
            const auto out = lower_connection(*input->connection, ImageColorSpace::data);
            if (!out) {
                return;
            }
            if (out->type == SocketType::normal) {
                direction = *out;
            } else {
                const auto v = convert_output(graph, *out, SocketType::vector, name + "_v");
                direction = TypedOutput{
                    convert_world_direction(name, v.ref, WorldFrame::core), SocketType::vector};
            }
        } else if (input->value) {
            if (auto v = value_as_vec3(*input->value)) {
                if (options.stage_y_up) {
                    *v = Vec3f{v->x, -v->z, v->y};
                }
                const auto t = graph.add_node(node_type::combine_xyz, name);
                static_cast<void>(graph.set_input(t, "X", SocketValue::floating(v->x)));
                static_cast<void>(graph.set_input(t, "Y", SocketValue::floating(v->y)));
                static_cast<void>(graph.set_input(t, "Z", SocketValue::floating(v->z)));
                direction = TypedOutput{OutputRef{.node = t, .socket = "Vector"}, SocketType::vector};
            }
        }
        if (direction) {
            const auto out = convert_output(graph, *direction, type, name);
            static_cast<void>(graph.connect(out.ref, pbr, socket));
        }
    };
    // MaterialX defaults both directions to Tworld (texcoord index 0).
    // Share the UV tangent and leave isotropic materials free of dependencies.
    std::optional<OutputRef> tworld;
    const auto bind_tangent = [&](const UsdShaderInput *in, const char *socket,
                                  std::initializer_list<std::string_view> strengths) {
        const auto *direction = resolve_direct_material_input(in);
        if (direction && (direction->connection || direction->value)) {
            bind_direction(direction, socket, SocketType::vector);
            return;
        }
        const auto *strength = resolve_direct_material_input(find_any_input(node, strengths));
        if (!strength || (!strength->connection &&
                          resolved_constant_float(node, strengths).value_or(0.f) <= 0.f)) {
            return;
        }
        if (!tworld) {
            const auto name = unique_name(node.name + "_Tworld");
            // The UV derivative is a direction, so apply the forward object
            // transform. Cycles' Tangent node uses the normal transform.
            const auto uv0 = graph.add_node(node_type::attribute, name + "_uv0");
            static_cast<void>(graph.set_property(
                uv0, "Attribute", SocketValue::string("tangent")));
            const auto world = graph.add_node(node_type::vector_transform, name);
            static_cast<void>(graph.set_property(
                world, "Type", SocketValue::string("VECTOR")));
            static_cast<void>(graph.set_property(
                world, "Convert From", SocketValue::string("OBJECT")));
            static_cast<void>(graph.set_property(
                world, "Convert To", SocketValue::string("WORLD")));
            static_cast<void>(graph.connect(OutputRef{.node = uv0, .socket = "Vector"},
                                            world, "Vector"));
            tworld = OutputRef{.node = world, .socket = "Vector"};
        }
        static_cast<void>(graph.connect(*tworld, pbr, socket));
    };
    bind_tangent(find_any_input(node, {"geometry_tangent", "tangent"}), "Tangent",
                 {"specular_roughness_anisotropy", "specular_anisotropy"});
    if (is_open_pbr) {
        bind_float_input(node, {"coat_roughness_anisotropy"}, pbr, "CoatAnisotropic", 0.f);
        bind_tangent(find_input(node, "geometry_coat_tangent"), "CoatTangent",
                     {"coat_roughness_anisotropy"});
        bind_direction(find_input(node, "geometry_coat_normal"), "CoatNormal", SocketType::normal);
    } else {
        bind_direction(find_input(node, "coat_normal"), "CoatNormal", SocketType::normal);
    }

    bind_float_input(
        node, {"transmission_weight", "transmission"},
        pbr, "TransmissionWeight", 0.0f);

    // Dispersion (OpenPBR `transmission_dispersion_abbe_number`, StandardSurface `transmission_dispersion`)
    const float abbe = constant_float_or(
        node, {"transmission_dispersion_abbe_number", "transmission_dispersion"}, 0.0f);
    if (abbe > 0.0f) {
        dispersion_abbe = std::max(dispersion_abbe, abbe);
    }

    // Subsurface
    bind_float_input(
        node, {"subsurface_weight", "subsurface"}, pbr, "SubsurfaceWeight", 0.0f);
    if (is_open_pbr) {
        // OpenPBR 1.1 describes a MIX of two substrates with distinct
        // albedos. The radius is an MFP in cm, the scene uses meters.
        if (sw_conn || sw_const > 0.0f) {
            static_cast<void>(graph.set_property(
                pbr, "SubsurfaceColorMode", SocketValue::string("INDEPENDENT")));
            bind_color_input(node, {"subsurface_color"}, pbr, "SubsurfaceColor",
                             {0.8f, 0.8f, 0.8f}, ImageColorSpace::srgb);
            const auto *scale = resolve_direct_material_input(
                find_input(node, "subsurface_radius_scale"));
            if (scale && scale->connection) {
                if (const auto out = lower_connection(*scale->connection, ImageColorSpace::data)) {
                    const auto v = convert_output(graph, *out, SocketType::vector, node.name + "_mfp");
                    static_cast<void>(graph.connect(v.ref, pbr, "SubsurfaceRadius"));
                }
            } else {
                const auto factors = resolved_constant_vec3(node, {"subsurface_radius_scale"})
                                         .value_or(Vec3f{1.f, 0.5f, 0.25f});
                static_cast<void>(graph.set_input(
                    pbr, "SubsurfaceRadius", SocketValue::vector(factors)));
            }
            constexpr float cm_to_m = 0.01f;
            auto radius = scalar_socket(node, "subsurface_radius", 1.f);
            if (radius.link) {
                radius.link = add_math_op(node.name + "_cm", "MULTIPLY", radius.link, 0.f,
                                          std::nullopt, cm_to_m);
            } else {
                radius.value = std::max(radius.value, 0.f) * cm_to_m;
            }
            bind_scalar(pbr, "SubsurfaceScale", radius);
        }
    } else {
        if (const auto *sr_in = find_input(node, "subsurface_radius");
            sr_in != nullptr && sr_in->value) {
            const auto v = value_as_vec3(*sr_in->value).value_or(Vec3f{1.0f, 0.2f, 0.1f});
            static_cast<void>(
                graph.set_input(pbr, "SubsurfaceRadius", SocketValue::vector(v)));
        }
        bind_float_input(node, {"subsurface_radius_scale", "subsurface_scale"},
                         pbr, "SubsurfaceScale", 0.005f);
    }
    bind_float_input(node, {"subsurface_scatter_anisotropy", "subsurface_anisotropy"},
                     pbr, "SubsurfaceAnisotropy", 0.0f);

    // Coat
    bind_color_input(node, {"coat_color"}, pbr, "CoatTint",
                     {1.0f, 1.0f, 1.0f}, ImageColorSpace::srgb);

    // Fuzz / Sheen
    bind_float_input(node, {"fuzz_weight", "sheen"}, pbr, "SheenWeight", 0.0f);
    bind_float_input(node, {"fuzz_roughness", "sheen_roughness"},
                     pbr, "SheenRoughness", 0.5f);
    bind_color_input(node, {"fuzz_color", "sheen_color"}, pbr, "SheenTint",
                     {1.0f, 1.0f, 1.0f}, ImageColorSpace::srgb);

    // Thin film. OpenPBR 1.1 defaults to no coverage even when a
    // thickness is supplied. The authored unit is micrometers and
    // the SVM input is nanometers. Standard Surface already uses nm.
    const float tf_weight = constant_float_or(
        node, {"thin_film_weight"}, is_open_pbr ? 0.0f : 1.0f);
    const float tf_thickness = constant_float_or(
        node, {"thin_film_thickness"}, is_open_pbr ? 0.5f : 0.0f);
    const float tf_nm = tf_thickness * (is_open_pbr ? 1000.0f : 1.0f);
    static_cast<void>(graph.set_input(
        pbr, "ThinFilmThickness", SocketValue::floating(
            std::max(tf_nm, 0.0f) * std::clamp(tf_weight, 0.0f, 1.0f))));
    bind_float_input(node, {"thin_film_ior", "thin_film_IOR"},
                     pbr, "ThinFilmIOR", is_open_pbr ? 1.4f : 1.5f);

    // An unclamped MaterialX remap can extrapolate below zero. Only
    // OpenPBR luminance is constrained here, never the upstream signal.
    if (is_open_pbr) {
        auto luminance = scalar_socket(
            node, find_input(node, "emission_luminance") ? "emission_luminance" : "emission", 0.f);
        if (luminance.link) {
            luminance.link = add_math_op(node.name + "_luminance", "MAXIMUM",
                                         luminance.link, 0.f, std::nullopt, 0.f);
        } else {
            luminance.value = std::max(0.f, luminance.value);
        }
        bind_scalar(pbr, "EmissionStrength", luminance);
    } else {
        bind_float_input(node, {"emission_luminance", "emission"},
                         pbr, "EmissionStrength", 0.f);
    }
    bind_color_input(
        node, {"emission_color"}, pbr, "EmissionColor",
        {1.0f, 1.0f, 1.0f}, ImageColorSpace::srgb);

    // Geometry opacity / thin-walled / normal
    bind_float_input(node, {"geometry_opacity", "opacity"}, pbr, "Alpha", 1.0f);
    if (const auto *thin_in = resolve_direct_material_input(
            find_any_input(node, {"geometry_thin_walled", "thin_walled"}));
        thin_in != nullptr && thin_in->value) {
        static_cast<void>(graph.set_input(
            pbr, "ThinWall",
            SocketValue::boolean(value_as_bool(*thin_in->value).value_or(false))));
    }
    bind_direction(find_any_input(node, {"geometry_normal", "normal"}), "Normal", SocketType::normal);

    return OutputRef{.node = pbr, .socket = "Closure"};
}

} // namespace psycles::compiler::usd_lowering
