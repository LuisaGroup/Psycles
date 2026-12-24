#pragma once

#include <psycles/compiler/graph/usd_material_frontend.h>

#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>

namespace psycles::compiler::usd_lowering {

using contract::ImageColorSpace;
using contract::ImageId;
using contract::NodeId;
using contract::OutputRef;
using contract::ShaderDomain;
using contract::ShaderGraph;
using contract::SocketType;
using contract::SocketValue;

struct TypedOutput {
    OutputRef ref;
    SocketType type{SocketType::floating};
};

[[nodiscard]] inline std::string to_lower(std::string_view s) {
    std::string out{s};
    for (char &ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

[[nodiscard]] inline std::optional<float> value_as_float(
    const UsdShaderValue &val) noexcept {
    if (const auto *f = std::get_if<float>(&val)) return *f;
    if (const auto *d = std::get_if<double>(&val)) return static_cast<float>(*d);
    if (const auto *i = std::get_if<std::int64_t>(&val)) {
        return static_cast<float>(*i);
    }
    if (const auto *b = std::get_if<bool>(&val)) return *b ? 1.0f : 0.0f;
    if (const auto *v3 = std::get_if<Vec3f>(&val)) {
        return (v3->x + v3->y + v3->z) / 3.0f;
    }
    return std::nullopt;
}

[[nodiscard]] inline std::optional<std::int64_t> value_as_int(
    const UsdShaderValue &val) noexcept {
    if (const auto *i = std::get_if<std::int64_t>(&val)) return *i;
    if (const auto *b = std::get_if<bool>(&val)) return *b ? 1 : 0;
    if (const auto *f = std::get_if<float>(&val)) return static_cast<std::int64_t>(*f);
    if (const auto *d = std::get_if<double>(&val)) return static_cast<std::int64_t>(*d);
    return std::nullopt;
}

[[nodiscard]] inline std::optional<bool> value_as_bool(
    const UsdShaderValue &val) noexcept {
    if (const auto *b = std::get_if<bool>(&val)) return *b;
    if (const auto *i = std::get_if<std::int64_t>(&val)) return *i != 0;
    if (const auto *f = std::get_if<float>(&val)) return *f != 0.0f;
    return std::nullopt;
}

[[nodiscard]] inline std::optional<Vec2f> value_as_vec2(
    const UsdShaderValue &val) noexcept {
    if (const auto *v2 = std::get_if<Vec2f>(&val)) return *v2;
    if (const auto f = value_as_float(val)) return Vec2f{*f, *f};
    return std::nullopt;
}

[[nodiscard]] inline std::optional<Vec3f> value_as_vec3(
    const UsdShaderValue &val) noexcept {
    if (const auto *v3 = std::get_if<Vec3f>(&val)) return *v3;
    if (const auto f = value_as_float(val)) return Vec3f{*f, *f, *f};
    return std::nullopt;
}

[[nodiscard]] inline std::optional<std::string> value_as_string(
    const UsdShaderValue &val) {
    if (const auto *s = std::get_if<std::string>(&val)) return *s;
    if (const auto *a = std::get_if<UsdShaderAsset>(&val)) return a->path;
    return std::nullopt;
}

[[nodiscard]] inline const UsdShaderInput *find_input(
    const UsdShaderNode &node,
    std::string_view name) noexcept {
    if (const auto it = node.inputs.find(name); it != node.inputs.end()) {
        return &it->second;
    }
    return nullptr;
}

[[nodiscard]] inline const UsdShaderInput *find_any_input(
    const UsdShaderNode &node,
    std::initializer_list<std::string_view> names) noexcept {
    for (const auto name : names) {
        if (const auto *in = find_input(node, name)) {
            return in;
        }
    }
    return nullptr;
}

[[nodiscard]] inline std::string usd_wrap_to_cycles_extension(
    std::string_view wrap) noexcept {
    const auto lower = to_lower(wrap);
    if (lower == "clamp" || lower == "extend") return "EXTEND";
    if (lower == "black" || lower == "clip" || lower == "constant") return "CLIP";
    if (lower == "mirror") return "MIRROR";
    return "REPEAT";
}

[[nodiscard]] inline TypedOutput convert_output(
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

class UsdLoweringContext {
public:
    const UsdShaderNetwork &network;
    const UsdImageResolver &image_resolver;
    UsdMaterialLowerOptions options{};
    ShaderGraph graph;
    std::vector<ShaderFrontendDiagnostic> diagnostics;
    // A shared shader output can feed both albedo and utility inputs. Only a
    // disabled Ptex texture on the albedo path can use the material base color.
    enum class PtexFallback { missing_color, base_color };
    std::optional<Vec3f> ptex_base_color;
    using ValueKey = std::tuple<std::string, std::string, PtexFallback>;
    std::map<ValueKey, TypedOutput> value_cache;
    std::map<std::string, OutputRef, std::less<>> surface_cache;
    std::map<std::string, NodeId, std::less<>> tex_nodes;
    std::map<std::string, NodeId, std::less<>> sep_nodes;
    std::set<std::string, std::less<>> active_stack;
    std::uint64_t synthetic_image_id{1000000u};
    std::uint64_t helper_seq{0u};
    float dispersion_abbe{0.0f};
    contract::EmissionSampling emission_sampling{contract::EmissionSampling::automatic};

    [[nodiscard]] static bool is_ptex_shader(std::string_view id) noexcept {
        return id == "PxrPtexture" || id == "HwPtexTexture_1";
    }

    UsdLoweringContext(
        const UsdShaderNetwork &net,
        const UsdImageResolver &res,
        const UsdMaterialLowerOptions &opts = {})
        : network{net}, image_resolver{res}, options{opts} {
        if (options.enable_ptex_textures) { return; }
        const auto *base = resolve_direct_material_input(find_material_input("baseColor"));
        if (base && !base->connection && base->value &&
            std::any_of(network.nodes.begin(), network.nodes.end(), [](const auto &node) {
                return is_ptex_shader(node.shader_id);
            })) {
            ptex_base_color = value_as_vec3(*base->value);
        }
    }

    [[nodiscard]] std::string unique_name(std::string_view base) {
        return std::string{base} + "_" + std::to_string(helper_seq++);
    }

    [[nodiscard]] static std::string_view strip_inputs_prefix(
        std::string_view name) noexcept {
        constexpr std::string_view kPrefix = "inputs:";
        if (name.starts_with(kPrefix)) {
            return name.substr(kPrefix.size());
        }
        return name;
    }

    [[nodiscard]] const UsdShaderInput *find_material_input(
        std::string_view raw_name) const noexcept {
        if (const auto it = network.material_inputs.find(raw_name);
            it != network.material_inputs.end()) {
            return &it->second;
        }
        const auto stripped = strip_inputs_prefix(raw_name);
        if (stripped != raw_name) {
            if (const auto it = network.material_inputs.find(stripped);
                it != network.material_inputs.end()) {
                return &it->second;
            }
        }
        return nullptr;
    }

    void add_error(std::string msg, std::string node = {}, std::string input = {}) {
        diagnostics.push_back(ShaderFrontendDiagnostic{
            .message = std::move(msg),
            .node_name = std::move(node),
            .input_name = std::move(input)});
    }

    [[nodiscard]] std::optional<TypedOutput> lower_material_input(
        std::string_view raw_param,
        ImageColorSpace suggested_colorspace,
        PtexFallback fallback) {
        const auto param = strip_inputs_prefix(raw_param);
        const ValueKey cache_key{"__material__", param, fallback};
        if (const auto it = value_cache.find(cache_key);
            it != value_cache.end()) {
            return it->second;
        }
        const auto *mat_in = find_material_input(param);
        if (mat_in == nullptr || (!mat_in->connection && !mat_in->value)) {
            // Unauthored material interface inputs fall back to shader defaults.
            return std::nullopt;
        }
        const std::string stack_key = "__material__:" + std::string{param};
        if (active_stack.contains(stack_key)) {
            add_error("Cycle detected at USD material input '" +
                          std::string{param} + "'",
                      network.material_name,
                      std::string{param});
            return std::nullopt;
        }
        active_stack.insert(stack_key);
        std::optional<TypedOutput> res;
        if (mat_in->connection) {
            res = lower_connection(*mat_in->connection, suggested_colorspace, fallback);
        } else if (mat_in->value) {
            if (const auto *v3 = std::get_if<Vec3f>(&*mat_in->value)) {
                const auto cid = graph.add_node(
                    node_type::constant_color,
                    unique_name("mat_" + std::string{param}));
                static_cast<void>(
                    graph.set_input(cid, "Color", SocketValue::color(*v3)));
                res = TypedOutput{
                    OutputRef{.node = cid, .socket = "Color"},
                    SocketType::color};
            } else if (std::holds_alternative<UsdShaderAsset>(*mat_in->value) ||
                       std::holds_alternative<std::string>(*mat_in->value)) {
                res = std::nullopt;
            } else if (const auto f = value_as_float(*mat_in->value)) {
                const auto fid = graph.add_node(
                    node_type::constant_float,
                    unique_name("mat_" + std::string{param}));
                static_cast<void>(
                    graph.set_input(fid, "Value", SocketValue::floating(*f)));
                res = TypedOutput{
                    OutputRef{.node = fid, .socket = "Value"},
                    SocketType::floating};
            }
        }
        active_stack.erase(stack_key);
        if (res) {
            value_cache.emplace(cache_key, *res);
        }
        return res;
    }

    [[nodiscard]] std::optional<TypedOutput> lower_connection(
        const UsdShaderConnection &conn,
        ImageColorSpace suggested_colorspace = ImageColorSpace::data,
        PtexFallback fallback = PtexFallback::missing_color) {
        if (conn.node.empty() || conn.node == "__material__") {
            return lower_material_input(conn.output, suggested_colorspace, fallback);
        }
        if (fallback == PtexFallback::base_color && !color_channel(conn.output).empty()) {
            fallback = PtexFallback::missing_color;
        }
        const ValueKey cache_key{conn.node, conn.output, fallback};
        if (const auto it = value_cache.find(cache_key);
            it != value_cache.end()) {
            return it->second;
        }
        const auto *src = network.find_node(conn.node);
        if (src == nullptr) {
            add_error("Missing USD shader node '" + conn.node + "'", conn.node);
            return std::nullopt;
        }
        if (active_stack.contains(src->name)) {
            add_error("Cycle detected at USD shader node '" + src->name + "'",
                      src->name);
            return std::nullopt;
        }
        active_stack.insert(src->name);
        auto res = lower_value_node(*src, conn.output, suggested_colorspace, fallback);
        active_stack.erase(src->name);
        if (res) {
            value_cache.emplace(cache_key, *res);
        }
        return res;
    }

    bool bind_color_input(
        const UsdShaderNode &usd_node,
        std::initializer_list<std::string_view> usd_names,
        NodeId target_node,
        std::string_view target_socket,
        Vec3f fallback,
        ImageColorSpace colorspace = ImageColorSpace::srgb,
        PtexFallback ptex_fallback = PtexFallback::missing_color) {
        const auto *in = find_any_input(usd_node, usd_names);
        if (in == nullptr) {
            static_cast<void>(graph.set_input(
                target_node, std::string{target_socket},
                SocketValue::color(fallback)));
            return false;
        }
        if (in->connection) {
            if (ptex_base_color && network.surface_output &&
                network.surface_output->node == usd_node.name && usd_node.shader_id != "PxrVolume" &&
                in == find_any_input(usd_node, {"baseColor", "diffuseColor", "base_color"})) {
                ptex_fallback = PtexFallback::base_color;
            }
            if (const auto out = lower_connection(*in->connection, colorspace, ptex_fallback)) {
                const auto conv = convert_output(
                    graph, *out, SocketType::color, usd_node.name);
                static_cast<void>(graph.connect(
                    conv.ref, target_node, std::string{target_socket}));
                return true;
            }
        }
        if (in->value) {
            if (const auto v = value_as_vec3(*in->value)) {
                static_cast<void>(graph.set_input(
                    target_node, std::string{target_socket},
                    SocketValue::color(*v)));
                return true;
            }
        }
        static_cast<void>(graph.set_input(
            target_node, std::string{target_socket},
            SocketValue::color(fallback)));
        return false;
    }

    // Node type constant_color rejects any linked Color input during SVM
    // lowering, so connected color parameters must forward directly without an
    // intervening constant_color node.
    [[nodiscard]] TypedOutput lower_color_value(
        const UsdShaderNode &usd_node,
        std::initializer_list<std::string_view> usd_names,
        Vec3f fallback,
        ImageColorSpace colorspace = ImageColorSpace::srgb,
        PtexFallback ptex_fallback = PtexFallback::missing_color) {
        if (const auto *in = find_any_input(usd_node, usd_names);
            in != nullptr && in->connection) {
            if (const auto out =
                    lower_connection(*in->connection, colorspace, ptex_fallback)) {
                return convert_output(
                    graph, *out, SocketType::color, unique_name(usd_node.name + "_cv"));
            }
        }
        const auto c = resolved_constant_vec3(usd_node, usd_names).value_or(fallback);
        const auto cid = graph.add_node(
            node_type::constant_color, unique_name(usd_node.name + "_cc"));
        static_cast<void>(graph.set_input(cid, "Color", SocketValue::color(c)));
        return TypedOutput{OutputRef{.node = cid, .socket = "Color"}, SocketType::color};
    }

    bool bind_float_input(
        const UsdShaderNode &usd_node,
        std::initializer_list<std::string_view> usd_names,
        NodeId target_node,
        std::string_view target_socket,
        float fallback) {
        const auto *in = find_any_input(usd_node, usd_names);
        if (in == nullptr) {
            static_cast<void>(graph.set_input(
                target_node, std::string{target_socket},
                SocketValue::floating(fallback)));
            return false;
        }
        if (in->connection) {
            if (const auto out =
                    lower_connection(*in->connection, ImageColorSpace::data)) {
                const auto conv = convert_output(
                    graph, *out, SocketType::floating, usd_node.name);
                static_cast<void>(graph.connect(
                    conv.ref, target_node, std::string{target_socket}));
                return true;
            }
        }
        if (in->value) {
            if (const auto f = value_as_float(*in->value)) {
                static_cast<void>(graph.set_input(
                    target_node, std::string{target_socket},
                    SocketValue::floating(*f)));
                return true;
            }
        }
        static_cast<void>(graph.set_input(
            target_node, std::string{target_socket},
            SocketValue::floating(fallback)));
        return false;
    }

    [[nodiscard]] float constant_float_or(
        const UsdShaderNode &node,
        std::initializer_list<std::string_view> names,
        float fallback) const noexcept {
        if (const auto *in = find_any_input(node, names);
            in != nullptr && in->value) {
            if (const auto f = value_as_float(*in->value)) {
                return *f;
            }
        }
        return fallback;
    }

    [[nodiscard]] std::optional<ImageId> resolve_image(
        std::string_view asset_path,
        ImageColorSpace color_space,
        std::string_view node_name,
        std::optional<Vec4f> missing_tile = std::nullopt) {
        if (asset_path.empty()) {
            add_error("Image node '" + std::string{node_name} +
                          "' has empty file path",
                      std::string{node_name}, "file");
            return std::nullopt;
        }
        const bool resolve_tiled = missing_tile && options.resolve_uv_texture &&
                                   asset_path.find("<UDIM>") != std::string_view::npos;
        if (resolve_tiled || image_resolver) {
            auto id = resolve_tiled ? options.resolve_uv_texture(asset_path, color_space, *missing_tile)
                                    : image_resolver(asset_path, color_space);
            if (!id || !id->valid()) {
                add_error("Failed to resolve shader image asset '" +
                              std::string{asset_path} + "'",
                          std::string{node_name}, "file");
                return std::nullopt;
            }
            return id;
        }
        return ImageId{synthetic_image_id++};
    }

    [[nodiscard]] Vec4f texture_parameter(
        const UsdShaderNode &node, std::string_view name, Vec4f fallback) {
        if (node.shader_id != "UsdUVTexture") return fallback;
        const auto *in = resolve_direct_material_input(find_input(node, name));
        if (!in) return fallback;
        if (in->value && !in->connection) {
            if (const auto *v = std::get_if<Vec4f>(&*in->value)) return *v;
        }
        add_error("Expected a constant float4 or a material parameter",
                  node.name, std::string{name});
        return fallback;
    }

    [[nodiscard]] TypedOutput texture_rgb(
        TypedOutput src, Vec3f scale, Vec3f bias, bool tangent_normal) {
        if (tangent_normal) {
            // USD passes a signed XYZ normal. Cycles' tangent Normal Map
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

    [[nodiscard]] TypedOutput texture_channel(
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

    [[nodiscard]] std::optional<TypedOutput> lower_image_texture(
        const UsdShaderNode &node,
        std::string_view out_name,
        ImageColorSpace suggested_cs,
        bool tangent_normal = false,
        std::optional<float> height_scale = std::nullopt) {
        const auto scale = texture_parameter(node, "scale", {1.f, 1.f, 1.f, 1.f});
        const auto bias = texture_parameter(node, "bias", {});
        const auto lo = to_lower(out_name);
        NodeId tex_id{};
        if (const auto it = tex_nodes.find(node.name); !height_scale && it != tex_nodes.end()) {
            tex_id = it->second;
        } else {
            const auto *file_in = resolve_direct_material_input(find_any_input(node, {"file"}));
            std::string asset_path;
            if (file_in != nullptr && file_in->value) {
                asset_path = value_as_string(*file_in->value).value_or("");
            }
            std::string cs_str =
                (suggested_cs == ImageColorSpace::srgb) ? "sRGB" : "Non-Color";
            ImageColorSpace resolve_cs = suggested_cs;
            // EXR color inputs default to linear values. Parameter/normal maps
            // remain data even when the caller specifies a working color space.
            if (node.shader_id == "UsdUVTexture" && suggested_cs != ImageColorSpace::data &&
                to_lower(asset_path).ends_with(".exr")) {
                resolve_cs = options.exr_color_space;
                cs_str = resolve_cs == ImageColorSpace::srgb ? "sRGB" : "Non-Color";
            }
            if (const auto *cs_in =
                    resolve_direct_material_input(find_any_input(node, {"sourceColorSpace", "colorspace"}));
                cs_in != nullptr && cs_in->value) {
                const auto v = to_lower(value_as_string(*cs_in->value).value_or(""));
                if (v == "srgb" || v == "srgb_tx" || v == "srgb_texture") {
                    cs_str = "sRGB";
                    resolve_cs = ImageColorSpace::srgb;
                } else if ((v == "acescg" || v == "lin_ap1_scene") &&
                           to_lower(asset_path).ends_with(".exr") && suggested_cs != ImageColorSpace::data) {
                    cs_str = "Non-Color";
                    resolve_cs = ImageColorSpace::acescg;
                } else if (v == "raw" || v == "non-color" || v == "lin_rec709") {
                    cs_str = "Non-Color";
                    resolve_cs = ImageColorSpace::data;
                }
            }
            std::optional<ImageId> image_id;
            if (node.shader_id == "UsdUVTexture") {
                const auto fallback = texture_parameter(node, "fallback", {0.f, 0.f, 0.f, 1.f});
                if (!asset_path.empty()) {
                    if (options.resolve_uv_texture) {
                        image_id = options.resolve_uv_texture(asset_path, resolve_cs, fallback);
                    } else if (image_resolver) {
                        image_id = image_resolver(asset_path, resolve_cs);
                    } else {
                        image_id = ImageId{synthetic_image_id++};
                    }
                }
                if (!image_id || !image_id->valid()) {
                    if (options.strict && !asset_path.empty()) {
                        add_error("Strict mode rejected missing or unreadable texture '" +
                                      asset_path + "'",
                                  node.name, "file");
                        return std::nullopt;
                    }
                    // A missing file has the same value as a missing UDIM,
                    // before scale, bias and signed-normal conversion.
                    const auto scalar = [&](float value, float gain, float offset) {
                        const auto id = graph.add_node(node_type::constant_float, unique_name("uv_fallback"));
                        static_cast<void>(graph.set_input(id, "Value", SocketValue::floating(value)));
                        return texture_channel({id, "Value"}, gain, offset);
                    };
                    if (lo == "r") return scalar(fallback.x, scale.x, bias.x);
                    if (lo == "g") return scalar(fallback.y, scale.y, bias.y);
                    if (lo == "b") return scalar(fallback.z, scale.z, bias.z);
                    if (lo == "a" || lo == "alpha") return scalar(fallback.w, scale.w, bias.w);
                    const auto id = graph.add_node(node_type::constant_color, unique_name("uv_fallback"));
                    static_cast<void>(graph.set_input(
                        id, "Color", SocketValue::color({fallback.x, fallback.y, fallback.z})));
                    return texture_rgb({OutputRef{id, "Color"}, SocketType::color},
                                       {scale.x, scale.y, scale.z}, {bias.x, bias.y, bias.z},
                                       tangent_normal);
                }
            } else {
                image_id = resolve_image(asset_path, resolve_cs, node.name);
                if (!image_id) return std::nullopt;
            }

            std::string ext_str = "REPEAT";
            if (const auto *wrap_in =
                    find_any_input(node, {"wrapS", "wrapT", "uaddressmode", "vaddressmode"});
                wrap_in != nullptr && wrap_in->value) {
                ext_str = usd_wrap_to_cycles_extension(
                    value_as_string(*wrap_in->value).value_or("repeat"));
            }

            tex_id = graph.add_node(node_type::image_texture, node.name);
            static_cast<void>(graph.set_property(
                tex_id, "Image", SocketValue::unsigned_integer(image_id->value)));
            static_cast<void>(graph.set_property(
                tex_id, "ColorSpace", SocketValue::string(cs_str)));
            static_cast<void>(graph.set_property(
                tex_id, "Extension", SocketValue::string(ext_str)));
            static_cast<void>(graph.set_property(
                tex_id, "Interpolation", SocketValue::string("Linear")));
            static_cast<void>(graph.set_property(
                tex_id, "Projection", SocketValue::string("FLAT")));
            static_cast<void>(graph.set_property(
                tex_id, "ProjectionBlend", SocketValue::floating(0.0f)));
            static_cast<void>(graph.set_property(
                tex_id, "UnassociateAlpha", SocketValue::boolean(false)));

            if (const auto *st_in = find_any_input(node, {"st", "texcoord"});
                st_in != nullptr && st_in->connection) {
                if (const auto uv_out =
                        lower_connection(*st_in->connection, ImageColorSpace::data)) {
                    const auto vec_out = convert_output(
                        graph, *uv_out, SocketType::vector, node.name + "_uv");
                    static_cast<void>(
                        graph.connect(vec_out.ref, tex_id, "Vector"));
                }
            } else {
                const auto uv = graph.add_node(node_type::uv_map, node.name + "_uv");
                const auto p2v = graph.add_node(
                    node_type::point_to_vector, node.name + "_p2v");
                static_cast<void>(graph.connect(
                    OutputRef{.node = uv, .socket = "UV"}, p2v, "Point"));
                static_cast<void>(graph.connect(
                    OutputRef{.node = p2v, .socket = "Vector"}, tex_id, "Vector"));
            }
            if (height_scale) {
                // The same image can also feed an unfiltered scalar socket.
                static_cast<void>(graph.set_property(
                    tex_id, "HeightToNormal", SocketValue::boolean(true)));
                static_cast<void>(graph.set_property(
                    tex_id, "HeightScale", SocketValue::floating(*height_scale)));
            } else {
                tex_nodes.emplace(node.name, tex_id);
            }
        }

        if (lo == "a" || lo == "alpha") {
            return texture_channel({tex_id, "Alpha"}, scale.w, bias.w);
        }
        if (lo == "r" || lo == "g" || lo == "b" ||
            (lo == "out" && node.shader_id == "ND_image_float")) {
            NodeId sep{};
            if (const auto sit = sep_nodes.find(node.name); sit != sep_nodes.end()) {
                sep = sit->second;
            } else {
                sep = graph.add_node(
                    node_type::separate_color, node.name + "_sep");
                static_cast<void>(graph.connect(
                    OutputRef{.node = tex_id, .socket = "Color"}, sep, "Color"));
                sep_nodes.emplace(node.name, sep);
            }
            if (lo == "g") return texture_channel({sep, "G"}, scale.y, bias.y);
            if (lo == "b") return texture_channel({sep, "B"}, scale.z, bias.z);
            return texture_channel({sep, "R"}, scale.x, bias.x);
        }
        return texture_rgb({OutputRef{tex_id, "Color"}, SocketType::color},
                           {scale.x, scale.y, scale.z}, {bias.x, bias.y, bias.z},
                           tangent_normal);
    }

    [[nodiscard]] OutputRef add_math_op(
        std::string_view tag,
        std::string_view op,
        std::optional<OutputRef> a_conn,
        float a_val,
        std::optional<OutputRef> b_conn,
        float b_val,
        bool clamp_result = false) {
        const auto m = graph.add_node(node_type::math, unique_name(std::string{tag}));
        static_cast<void>(graph.set_property(m, "Operation", SocketValue::string(std::string{op})));
        static_cast<void>(graph.set_property(m, "Clamp", SocketValue::boolean(clamp_result)));
        if (a_conn) static_cast<void>(graph.connect(*a_conn, m, "A"));
        else static_cast<void>(graph.set_input(m, "A", SocketValue::floating(a_val)));
        if (b_conn) static_cast<void>(graph.connect(*b_conn, m, "B"));
        else static_cast<void>(graph.set_input(m, "B", SocketValue::floating(b_val)));
        return {.node = m, .socket = "Value"};
    }

    [[nodiscard]] OutputRef add_vec_math_op(
        std::string_view tag,
        std::string_view op,
        std::optional<OutputRef> a_conn,
        Vec3f a_val,
        std::optional<OutputRef> b_conn,
        Vec3f b_val,
        std::optional<OutputRef> c_conn = std::nullopt,
        Vec3f c_val = {},
        std::optional<OutputRef> scale_conn = std::nullopt,
        float scale_val = 1.0f) {
        const auto m = graph.add_node(node_type::vector_math, unique_name(std::string{tag}));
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

    [[nodiscard]] OutputRef emit_uv_vector(std::string_view tag, int uv_idx = 0) {
        const auto uv = graph.add_node(node_type::uv_map, unique_name(std::string{tag} + "_uv"));
        if (uv_idx > 0) {
            static_cast<void>(graph.set_property(
                uv, "Attribute", SocketValue::string("st" + std::to_string(uv_idx))));
        }
        const auto p2v = graph.add_node(
            node_type::point_to_vector, unique_name(std::string{tag} + "_p2v"));
        static_cast<void>(graph.connect(OutputRef{.node = uv, .socket = "UV"}, p2v, "Point"));
        return {.node = p2v, .socket = "Vector"};
    }

    [[nodiscard]] OutputRef apply_2d_uv_transform(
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

    enum class WorldFrame { usd, core };
    [[nodiscard]] OutputRef convert_world_direction(
        std::string_view tag, OutputRef vector, WorldFrame to);

    [[nodiscard]] OutputRef build_mdl_uv(const UsdShaderNode &node, bool detail = false);

    [[nodiscard]] std::optional<NodeId> lower_mdl_texture(
        const UsdShaderNode &node,
        std::string_view param,
        ImageColorSpace default_cs,
        OutputRef uv_vec,
        std::string_view ext = "REPEAT");

    [[nodiscard]] bool is_heighttonormal_id(std::string_view sid) noexcept;

    [[nodiscard]] TypedOutput lower_mtlx_colorcorrect(const UsdShaderNode &node);

    [[nodiscard]] std::optional<TypedOutput> lower_mtlx_remap(
        const UsdShaderNode &node,
        ImageColorSpace suggested_cs);

    [[nodiscard]] TypedOutput lower_mtlx_ramp4(const UsdShaderNode &node);

    [[nodiscard]] std::optional<TypedOutput> lower_value_node(
        const UsdShaderNode &node,
        std::string_view out_name,
        ImageColorSpace suggested_cs,
        PtexFallback fallback);

    [[nodiscard]] const UsdShaderInput *resolve_direct_material_input(
        const UsdShaderInput *in) const noexcept;

    [[nodiscard]] std::string uv_reader_name(const UsdShaderNode &reader) const;

    // The tangent basis and the texture lookup must use the same UV set.
    // Trace only known UV-preserving links, including material input forwarding.
    void bind_tangent_uv(NodeId nmap, const UsdShaderInput *input);

    [[nodiscard]] std::optional<float> resolved_constant_float(
        const UsdShaderNode &node,
        std::initializer_list<std::string_view> names) const noexcept;

    [[nodiscard]] std::optional<Vec3f> resolved_constant_vec3(
        const UsdShaderNode &node,
        std::initializer_list<std::string_view> names) const noexcept;

    [[nodiscard]] std::optional<std::int64_t> resolved_constant_int(
        const UsdShaderNode &node,
        std::initializer_list<std::string_view> names) const noexcept;

    [[nodiscard]] bool has_resolvable_connection(
        const UsdShaderNode &node,
        std::initializer_list<std::string_view> names) const noexcept;

    [[nodiscard]] std::optional<std::string> resolved_asset_path(
        const UsdShaderNode &node,
        std::initializer_list<std::string_view> names) const;

    [[nodiscard]] static std::string color_channel(std::string_view out_name);

    [[nodiscard]] TypedOutput extract_channel_output(
        NodeId src_node,
        std::string_view src_socket,
        std::string_view cache_key,
        std::string_view out_name);

    [[nodiscard]] std::optional<TypedOutput> lower_pxr_ptexture(
        const UsdShaderNode &node,
        std::string_view out_name,
        PtexFallback fallback);

    [[nodiscard]] std::optional<TypedOutput> lower_pxr_color_correct(
        const UsdShaderNode &node,
        std::string_view out_name,
        ImageColorSpace suggested_cs,
        PtexFallback fallback);

    [[nodiscard]] std::optional<TypedOutput> lower_pxr_blend(
        const UsdShaderNode &node,
        std::string_view out_name,
        ImageColorSpace suggested_cs,
        PtexFallback fallback);

    [[nodiscard]] std::optional<TypedOutput> lower_pxr_to_float3(
        const UsdShaderNode &node,
        std::string_view out_name);

    [[nodiscard]] std::optional<TypedOutput> lower_pxr_bump(
        const UsdShaderNode &node);

    [[nodiscard]] SocketType osl_output_type(
        const UsdShaderNode &node,
        std::string_view out_name) const noexcept;

    [[nodiscard]] std::optional<NodeId> add_osl_script_node(
        const UsdShaderNode &node,
        bool as_surface_root);

    [[nodiscard]] std::optional<OutputRef> lower_preview_surface(
        const UsdShaderNode &node);

    [[nodiscard]] OutputRef reorient_normal(OutputRef base, OutputRef grain);

    // OmniPBR and OmniGlass specify a signed tangent convention and
    // scale the two tangential components, leaving Z unchanged. The detail
    // layer samples its own transform of the original UVs.
    void bind_omni_normal(const UsdShaderNode &node, OutputRef uv, NodeId pbr,
                          bool with_detail);

    NodeId bind_tangent_normal(const UsdShaderNode &node, OutputRef encoded, NodeId pbr,
                               bool flip_v);

    void bind_omni_surface_normal(const UsdShaderNode &node, OutputRef uv, NodeId pbr);

    [[nodiscard]] bool mdl_switch(const UsdShaderNode &node, std::string_view name,
                                  bool fallback = false) const;

    // MDL's base::mono_mode selects a channel reduction of the decoded color.
    [[nodiscard]] OutputRef mdl_mono(const UsdShaderNode &node, NodeId image,
                                     std::string_view parameter, int default_mode);

    void bind_mdl_cutout(NodeId pbr, std::optional<OutputRef> alpha, float constant,
                         float threshold);

    [[nodiscard]] std::optional<OutputRef> lower_omni_pbr(const UsdShaderNode &node);

    [[nodiscard]] std::optional<OutputRef> lower_omni_glass(
        const UsdShaderNode &node,
        bool opacity_variant);

    // Scalar sockets in external materials are commonly a mixture of constants and
    // maps. Fold constant subexpressions during translation and only emit
    // arithmetic nodes downstream of a real link.
    struct ScalarSocket {
        float value{};
        std::optional<OutputRef> link{};
        [[nodiscard]] bool is(float v) const { return !link && value == v; }
    };

    [[nodiscard]] ScalarSocket scalar_socket(
        const UsdShaderNode &node, std::string_view name, float fallback);

    void bind_scalar(NodeId id, std::string_view socket, const ScalarSocket &x);

    // OmniImage's alpha_mode is a separate enum from base::mono_mode.
    // A color image's default mono component is its alpha (1 for RGB).
    [[nodiscard]] ScalarSocket omni_surface_scalar(const UsdShaderNode &node,
                                                    std::string_view parameter, float fallback,
                                                    OutputRef uv);

    [[nodiscard]] std::optional<OutputRef> lower_omni_surface(const UsdShaderNode &node);

    [[nodiscard]] std::optional<OutputRef> lower_omni_project_environment(const UsdShaderNode &node);

    // Estimate the substrate's normal-incidence albedo for OpenPBR coat
    // darkening. Keep this multiplier separate from the surface colors,
    // the coat's own tint, opacity and emission.
    void bind_open_pbr_base_attenuation(
        const UsdShaderNode &node, NodeId pbr, ScalarSocket amount,
        ScalarSocket internal_ratio, ScalarSocket specular_weight, ScalarSocket diffuse_fraction,
        ScalarSocket metal, ScalarSocket opaque_fraction);

    // MaterialX 1.39.3 NG_open_pbr_surface_surfaceshader. A coated
    // substrate sees the coat as the exterior medium. Use the same IOR
    // for transmitted and reflected rays, and leave the Cycles IOR-level
    // multiplier neutral to avoid scaling normal reflectance twice.
    void bind_open_pbr_dielectric(const UsdShaderNode &node, NodeId pbr);

    // Return true if the tint is accounted for inside the object. A
    // homogeneous medium measures extinction per meter of path, not per
    // boundary. An explicit volume terminal always owns the interior.
    [[nodiscard]] bool bind_open_pbr_interior(const UsdShaderNode &node);

    // A MaterialX surface mix combines closures, not base colors or a single
    // interpolated roughness. Preserve both lobes through SVM compilation.
    [[nodiscard]] std::optional<OutputRef> lower_materialx_terminal(
        const UsdShaderNode &node);

    [[nodiscard]] std::optional<OutputRef> lower_materialx_surface(
        const UsdShaderNode &node,
        bool is_open_pbr);

    void bind_scalar_tinted_color(
        const UsdShaderNode &node,
        std::initializer_list<std::string_view> tint_names,
        std::initializer_list<std::string_view> base_names,
        NodeId target_node,
        std::string_view target_socket);

    [[nodiscard]] std::optional<OutputRef> lower_pxr_disney_bsdf(
        const UsdShaderNode &node);

    // PxrSurface gains are lobe multipliers. Scale the color after any
    // texture or color correction, including connected parameter values.
    void bind_pxr_lobe(const UsdShaderNode &node, std::string_view color,
                       std::string_view gain, NodeId target,
                       std::string_view socket, Vec3f base, float scale);

    [[nodiscard]] std::optional<OutputRef> lower_pxr_surface(
        const UsdShaderNode &node);

    [[nodiscard]] std::optional<OutputRef> lower_pxr_volume(
        const UsdShaderNode &node);
};

} // namespace psycles::compiler::usd_lowering
