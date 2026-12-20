#include <psycles/compiler/usd_material_frontend.h>

#include <psycles/compiler/core_nodes.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>

namespace psycles::compiler {

UsdShaderNode *UsdShaderNetwork::find_node(std::string_view node_name) noexcept {
    for (auto &node : nodes) {
        if (node.name == node_name) {
            return &node;
        }
    }
    return nullptr;
}

const UsdShaderNode *UsdShaderNetwork::find_node(
    std::string_view node_name) const noexcept {
    for (const auto &node : nodes) {
        if (node.name == node_name) {
            return &node;
        }
    }
    return nullptr;
}

UsdShaderNode &UsdShaderNetwork::add_node(
    std::string name,
    std::string shader_id) {
    nodes.push_back(UsdShaderNode{
        .name = std::move(name),
        .shader_id = std::move(shader_id),
        .inputs = {}});
    return nodes.back();
}

namespace {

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

[[nodiscard]] std::string to_lower(std::string_view s) {
    std::string out{s};
    for (char &ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

[[nodiscard]] std::optional<float> value_as_float(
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

[[nodiscard]] std::optional<std::int64_t> value_as_int(
    const UsdShaderValue &val) noexcept {
    if (const auto *i = std::get_if<std::int64_t>(&val)) return *i;
    if (const auto *b = std::get_if<bool>(&val)) return *b ? 1 : 0;
    if (const auto *f = std::get_if<float>(&val)) return static_cast<std::int64_t>(*f);
    if (const auto *d = std::get_if<double>(&val)) return static_cast<std::int64_t>(*d);
    return std::nullopt;
}

[[nodiscard]] std::optional<bool> value_as_bool(
    const UsdShaderValue &val) noexcept {
    if (const auto *b = std::get_if<bool>(&val)) return *b;
    if (const auto *i = std::get_if<std::int64_t>(&val)) return *i != 0;
    if (const auto *f = std::get_if<float>(&val)) return *f != 0.0f;
    return std::nullopt;
}

[[nodiscard]] std::optional<Vec2f> value_as_vec2(
    const UsdShaderValue &val) noexcept {
    if (const auto *v2 = std::get_if<Vec2f>(&val)) return *v2;
    if (const auto f = value_as_float(val)) return Vec2f{*f, *f};
    return std::nullopt;
}

[[nodiscard]] std::optional<Vec3f> value_as_vec3(
    const UsdShaderValue &val) noexcept {
    if (const auto *v3 = std::get_if<Vec3f>(&val)) return *v3;
    if (const auto f = value_as_float(val)) return Vec3f{*f, *f, *f};
    return std::nullopt;
}

[[nodiscard]] std::optional<std::string> value_as_string(
    const UsdShaderValue &val) {
    if (const auto *s = std::get_if<std::string>(&val)) return *s;
    if (const auto *a = std::get_if<UsdShaderAsset>(&val)) return a->path;
    return std::nullopt;
}

[[nodiscard]] const UsdShaderInput *find_input(
    const UsdShaderNode &node,
    std::string_view name) noexcept {
    if (const auto it = node.inputs.find(name); it != node.inputs.end()) {
        return &it->second;
    }
    return nullptr;
}

[[nodiscard]] const UsdShaderInput *find_any_input(
    const UsdShaderNode &node,
    std::initializer_list<std::string_view> names) noexcept {
    for (const auto name : names) {
        if (const auto *in = find_input(node, name)) {
            return in;
        }
    }
    return nullptr;
}

[[nodiscard]] std::string usd_wrap_to_cycles_extension(
    std::string_view wrap) noexcept {
    const auto lower = to_lower(wrap);
    if (lower == "clamp" || lower == "extend") return "EXTEND";
    if (lower == "black" || lower == "clip" || lower == "constant") return "CLIP";
    if (lower == "mirror") return "MIRROR";
    return "REPEAT";
}

[[nodiscard]] TypedOutput convert_output(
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
    std::map<std::string, NodeId, std::less<>> tex_nodes;
    std::map<std::string, NodeId, std::less<>> sep_nodes;
    std::set<std::string, std::less<>> active_stack;
    std::uint64_t synthetic_image_id{1000000u};
    std::uint64_t helper_seq{0u};
    float dispersion_abbe{0.0f};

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
        std::string_view node_name) {
        if (asset_path.empty()) {
            add_error("Image node '" + std::string{node_name} +
                          "' has empty file path",
                      std::string{node_name}, "file");
            return std::nullopt;
        }
        if (image_resolver) {
            auto id = image_resolver(asset_path, color_space);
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
        bool tangent_normal = false) {
        const auto scale = texture_parameter(node, "scale", {1.f, 1.f, 1.f, 1.f});
        const auto bias = texture_parameter(node, "bias", {});
        const auto lo = to_lower(out_name);
        NodeId tex_id{};
        if (const auto it = tex_nodes.find(node.name); it != tex_nodes.end()) {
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
                if (v == "srgb") {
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
            tex_nodes.emplace(node.name, tex_id);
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

    [[nodiscard]] std::optional<TypedOutput> lower_value_node(
        const UsdShaderNode &node,
        std::string_view out_name,
        ImageColorSpace suggested_cs,
        PtexFallback fallback) {
        const auto &sid = node.shader_id;
        if (sid == "UsdUVTexture" ||
            sid == "ND_image_color3" ||
            sid == "ND_image_float" ||
            sid == "ND_image_vector3") {
            const ImageColorSpace cs =
                (sid == "ND_image_float" || sid == "ND_image_vector3")
                    ? ImageColorSpace::data
                    : suggested_cs;
            return lower_image_texture(node, out_name, cs);
        }
        if (sid == "UsdPrimvarReader_float2" ||
            sid == "UsdPrimvarReader_float3" ||
            sid == "ND_texcoord_vector2") {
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
        if (sid == "ND_normalmap") {
            const auto nmap = graph.add_node(node_type::normal_map, node.name);
            bind_float_input(node, {"scale"}, nmap, "Strength", 1.0f);
            bind_color_input(node, {"in"}, nmap, "Color", {0.5f, 0.5f, 1.0f},
                             ImageColorSpace::data);
            return TypedOutput{
                OutputRef{.node = nmap, .socket = "Normal"},
                SocketType::normal};
        }
        if (sid == "ND_multiply_color3") {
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
            const auto c = graph.add_node(node_type::constant_color, node.name);
            bind_color_input(node, {"value"}, c, "Color", {0.0f, 0.0f, 0.0f},
                             suggested_cs, fallback);
            return TypedOutput{
                OutputRef{.node = c, .socket = "Color"},
                SocketType::color};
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

        add_error("Unsupported USD/MaterialX value shaderId '" + sid + "'",
                  node.name);
        return std::nullopt;
    }

    [[nodiscard]] const UsdShaderInput *resolve_direct_material_input(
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

    [[nodiscard]] std::string uv_reader_name(const UsdShaderNode &reader) const {
        const auto *var = resolve_direct_material_input(find_input(reader, "varname"));
        return var && var->value ? value_as_string(*var->value).value_or("") : std::string{};
    }

    // The tangent basis and the texture lookup must use the same UV set.
    // Trace only known UV-preserving links, including material input forwarding.
    void bind_tangent_uv(NodeId nmap, const UsdShaderInput *input) {
        for (std::size_t i = 0; i < network.nodes.size(); ++i) {
            input = resolve_direct_material_input(input);
            if (!input || !input->connection) return;
            const auto *source = network.find_node(input->connection->node);
            if (!source) return;
            const auto &sid = source->shader_id;
            if (sid == "UsdUVTexture" || sid == "ND_image_color3" || sid == "ND_image_vector3") {
                input = find_any_input(*source, {"st", "texcoord"});
            } else if (sid == "UsdTransform2d") {
                input = find_input(*source, "in");
            } else if (sid == "UsdPrimvarReader_float2" || sid == "UsdPrimvarReader_float3") {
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

    [[nodiscard]] std::optional<float> resolved_constant_float(
        const UsdShaderNode &node,
        std::initializer_list<std::string_view> names) const noexcept {
        const auto *in = find_any_input(node, names);
        const auto *resolved = resolve_direct_material_input(in);
        if (resolved == nullptr) return std::nullopt;
        if (resolved->connection) return std::nullopt;
        if (resolved->value) return value_as_float(*resolved->value);
        return std::nullopt;
    }

    [[nodiscard]] std::optional<Vec3f> resolved_constant_vec3(
        const UsdShaderNode &node,
        std::initializer_list<std::string_view> names) const noexcept {
        const auto *in = find_any_input(node, names);
        const auto *resolved = resolve_direct_material_input(in);
        if (resolved == nullptr) return std::nullopt;
        if (resolved->connection) return std::nullopt;
        if (resolved->value) return value_as_vec3(*resolved->value);
        return std::nullopt;
    }

    [[nodiscard]] std::optional<std::int64_t> resolved_constant_int(
        const UsdShaderNode &node,
        std::initializer_list<std::string_view> names) const noexcept {
        const auto *in = find_any_input(node, names);
        const auto *resolved = resolve_direct_material_input(in);
        if (resolved == nullptr) return std::nullopt;
        if (resolved->connection) return std::nullopt;
        if (resolved->value) return value_as_int(*resolved->value);
        return std::nullopt;
    }

    [[nodiscard]] bool has_resolvable_connection(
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

    [[nodiscard]] std::optional<std::string> resolved_asset_path(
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

    [[nodiscard]] static std::string color_channel(std::string_view out_name) {
        const auto lo = to_lower(out_name);
        if (lo == "resultr" || lo == "r") return "R";
        if (lo == "resultg" || lo == "g") return "G";
        if (lo == "resultb" || lo == "b") return "B";
        return {};
    }

    [[nodiscard]] TypedOutput extract_channel_output(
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

    [[nodiscard]] std::optional<TypedOutput> lower_pxr_ptexture(
        const UsdShaderNode &node,
        std::string_view out_name,
        PtexFallback fallback) {
        const Vec3f missing =
            resolved_constant_vec3(node, {"missingColor"})
                .value_or(Vec3f{0.5f, 0.5f, 0.5f});

        if (!options.enable_ptex_textures) {
            const auto fallback_col = fallback == PtexFallback::base_color
                                          ? ptex_base_color.value_or(missing)
                                          : missing;
            const auto cid = graph.add_node(
                node_type::constant_color, unique_name(node.name + "_ptex_fb"));
            bind_color_input(node, {"missingColor"}, cid, "Color", fallback_col,
                             ImageColorSpace::data);
            return extract_channel_output(
                cid, "Color", node.name + "_ptex_fb", out_name);
        }

        const auto asset_path = resolved_asset_path(node, {"filename", "file"});
        if (!asset_path || asset_path->empty()) {
            const auto cid = graph.add_node(
                node_type::constant_color, unique_name(node.name + "_ptex_empty"));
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
                node_type::uv_map, unique_name(node.name + "_uv"));
            const auto p2v = graph.add_node(
                node_type::point_to_vector, unique_name(node.name + "_p2v"));
            static_cast<void>(graph.connect(
                OutputRef{.node = uv, .socket = "UV"}, p2v, "Point"));
            static_cast<void>(graph.connect(
                OutputRef{.node = p2v, .socket = "Vector"}, tex_id, "Vector"));
            tex_nodes.emplace(node.name, tex_id);
        }
        return extract_channel_output(tex_id, "Color", node.name, out_name);
    }

    [[nodiscard]] std::optional<TypedOutput> lower_pxr_color_correct(
        const UsdShaderNode &node,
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
            const auto cid = graph.add_node(
                node_type::constant_color, unique_name(node.name + "_pass"));
            bind_color_input(node, {"inputRGB", "input"}, cid, "Color",
                             {0.5f, 0.5f, 0.5f}, ImageColorSpace::data, fallback);
            return extract_channel_output(cid, "Color", node.name, out_name);
        }

        if (uniform) {
            const float inv_gamma = 1.0f / std::max(gamma_vec.x, 1.0e-5f);
            const auto gnode = graph.add_node(
                node_type::gamma_color, unique_name(node.name));
            bind_color_input(node, {"inputRGB", "input"}, gnode, "Color",
                             {0.5f, 0.5f, 0.5f}, ImageColorSpace::data, fallback);
            static_cast<void>(graph.set_input(
                gnode, "Gamma", SocketValue::floating(inv_gamma)));
            return extract_channel_output(gnode, "Color", node.name, out_name);
        }

        const auto sep = graph.add_node(
            node_type::separate_color, unique_name(node.name + "_sep"));
        bind_color_input(node, {"inputRGB", "input"}, sep, "Color",
                         {0.5f, 0.5f, 0.5f}, ImageColorSpace::data, fallback);
        const auto comb = graph.add_node(
            node_type::combine_color, unique_name(node.name + "_comb"));
        const std::array<std::pair<std::string_view, float>, 3u> chans{{
            {"R", gamma_vec.x},
            {"G", gamma_vec.y},
            {"B", gamma_vec.z},
        }};
        for (const auto &[cname, g] : chans) {
            const auto pw = graph.add_node(
                node_type::math, unique_name(node.name + "_pw"));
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

    [[nodiscard]] std::optional<TypedOutput> lower_pxr_blend(
        const UsdShaderNode &node,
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
            node_type::mix_color, unique_name(node.name));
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

    [[nodiscard]] std::optional<TypedOutput> lower_pxr_to_float3(
        const UsdShaderNode &node,
        std::string_view out_name) {
        const auto comb = graph.add_node(
            node_type::combine_color, unique_name(node.name));
        bind_float_input(node, {"inputR", "input"}, comb, "R", 0.0f);
        bind_float_input(node, {"inputG", "input"}, comb, "G", 0.0f);
        bind_float_input(node, {"inputB", "input"}, comb, "B", 0.0f);
        return extract_channel_output(comb, "Color", node.name, out_name);
    }

    [[nodiscard]] std::optional<TypedOutput> lower_pxr_bump(
        const UsdShaderNode &node) {
        const auto bump = graph.add_node(
            node_type::bump, unique_name(node.name));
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
                    node_type::math, unique_name(node.name + "_mpu"));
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

    [[nodiscard]] SocketType osl_output_type(
        const UsdShaderNode &node,
        std::string_view out_name) const noexcept {
        if (const auto *it = find_input(node, "OutputTypes");
            it != nullptr && it->value) {
            const auto spec = value_as_string(*it->value).value_or("");
            std::size_t pos = 0u;
            while (pos < spec.size()) {
                const auto next = spec.find(';', pos);
                const auto entry = std::string_view{spec}.substr(
                    pos, next == std::string_view::npos ? spec.size() - pos
                                                        : next - pos);
                const auto eq = entry.find('=');
                if (eq != std::string_view::npos &&
                    entry.substr(0u, eq) == out_name) {
                    const auto tok = entry.substr(eq + 1u);
                    if (tok == "color") return SocketType::color;
                    if (tok == "vector") return SocketType::vector;
                    if (tok == "point") return SocketType::point;
                    if (tok == "normal") return SocketType::normal;
                    if (tok == "closure") return SocketType::closure;
                    return SocketType::floating;
                }
                if (next == std::string_view::npos) break;
                pos = next + 1u;
            }
        }
        return SocketType::color;
    }

    [[nodiscard]] std::optional<NodeId> add_osl_script_node(
        const UsdShaderNode &node,
        bool as_surface_root) {
        const auto bytecode_in = find_any_input(node, {"bytecode", "Bytecode", "oso"});
        const std::string bytecode =
            (bytecode_in != nullptr && bytecode_in->value)
                ? value_as_string(*bytecode_in->value).value_or("")
                : "";
        if (bytecode.empty()) {
            add_error("OSL node '" + node.name + "' is missing Bytecode (.oso)",
                      node.name, "Bytecode");
            return std::nullopt;
        }
        const auto script_name_in = find_any_input(node, {"scriptName", "ScriptName"});
        const std::string script_name =
            (script_name_in != nullptr && script_name_in->value)
                ? value_as_string(*script_name_in->value).value_or(node.name)
                : node.name;
        const auto in_types_in = find_any_input(node, {"inputTypes", "InputTypes"});
        const std::string in_types =
            (in_types_in != nullptr && in_types_in->value)
                ? value_as_string(*in_types_in->value).value_or("")
                : "";
        const auto out_types_in = find_any_input(node, {"outputTypes", "OutputTypes"});
        const std::string out_types =
            (out_types_in != nullptr && out_types_in->value)
                ? value_as_string(*out_types_in->value).value_or(
                      as_surface_root ? "BSDF=closure" : "")
                : (as_surface_root ? "BSDF=closure" : "");
        const auto str_params_in = find_any_input(node, {"stringParams", "StringParams"});
        const std::string str_params =
            (str_params_in != nullptr && str_params_in->value)
                ? value_as_string(*str_params_in->value).value_or("")
                : "";

        const auto osl = graph.add_node(node_type::osl_script, node.name);
        static_cast<void>(
            graph.set_property(osl, "ScriptName", SocketValue::string(script_name)));
        static_cast<void>(
            graph.set_property(osl, "Bytecode", SocketValue::string(bytecode)));
        static_cast<void>(
            graph.set_property(osl, "InputTypes", SocketValue::string(in_types)));
        static_cast<void>(
            graph.set_property(osl, "OutputTypes", SocketValue::string(out_types)));
        static_cast<void>(
            graph.set_property(osl, "StringParams", SocketValue::string(str_params)));
        static_cast<void>(
            graph.set_property(osl, "HasClosureOutput",
                               SocketValue::boolean(as_surface_root)));

        for (const auto &[iname, binding] : node.inputs) {
            if (iname == "bytecode" || iname == "Bytecode" || iname == "oso" ||
                iname == "scriptName" || iname == "ScriptName" ||
                iname == "inputTypes" || iname == "InputTypes" ||
                iname == "outputTypes" || iname == "OutputTypes" ||
                iname == "stringParams" || iname == "StringParams" ||
                iname == "hasClosureOutput" || iname == "HasClosureOutput") {
                continue;
            }
            if (binding.connection) {
                if (const auto out =
                        lower_connection(*binding.connection, ImageColorSpace::srgb)) {
                    static_cast<void>(graph.connect(out->ref, osl, iname));
                }
            } else if (binding.value) {
                if (const auto *v3 = std::get_if<Vec3f>(&*binding.value)) {
                    static_cast<void>(
                        graph.set_input(osl, iname, SocketValue::color(*v3)));
                } else if (const auto *f = std::get_if<float>(&*binding.value)) {
                    static_cast<void>(
                        graph.set_input(osl, iname, SocketValue::floating(*f)));
                } else if (const auto *d = std::get_if<double>(&*binding.value)) {
                    static_cast<void>(graph.set_input(
                        osl, iname,
                        SocketValue::floating(static_cast<float>(*d))));
                } else if (const auto *b = std::get_if<bool>(&*binding.value)) {
                    static_cast<void>(
                        graph.set_input(osl, iname, SocketValue::boolean(*b)));
                } else if (const auto *i =
                               std::get_if<std::int64_t>(&*binding.value)) {
                    static_cast<void>(graph.set_input(
                        osl, iname, SocketValue::integer(*i)));
                }
            }
        }
        return osl;
    }

    [[nodiscard]] std::optional<OutputRef> lower_preview_surface(
        const UsdShaderNode &node) {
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

    [[nodiscard]] std::optional<OutputRef> lower_materialx_surface(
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
        const auto *tc_in = find_any_input(node, {"transmission_color"});
        const bool has_tc = tc_in != nullptr &&
                            (tc_in->connection.has_value() || tc_in->value.has_value());

        if ((tw_conn || tw_const > 0.0f) && has_tc) {
            if (tw_const >= 0.99f && !tw_conn) {
                bind_color_input(node, {"transmission_color"}, pbr, "BaseColor",
                                 {1.0f, 1.0f, 1.0f}, ImageColorSpace::srgb);
            } else {
                const auto mix =
                    graph.add_node(node_type::mix_color, node.name + "_tcol");
                bind_float_input(node, {"transmission_weight", "transmission"},
                                 mix, "Factor", 0.0f);
                bind_color_input(node, {"base_color"}, mix, "A",
                                 {0.8f, 0.8f, 0.8f}, ImageColorSpace::srgb);
                bind_color_input(node, {"transmission_color"}, mix, "B",
                                 {1.0f, 1.0f, 1.0f}, ImageColorSpace::srgb);
                static_cast<void>(graph.connect(
                    OutputRef{.node = mix, .socket = "Color"},
                    pbr, "BaseColor"));
            }
        } else if (bw < 0.9999f) {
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
        bind_float_input(
            node, {"specular_roughness"}, pbr, "Roughness",
            is_open_pbr ? 0.3f : 0.2f);
        bind_float_input(node, {"base_diffuse_roughness", "diffuse_roughness"},
                         pbr, "DiffuseRoughness", 0.0f);
        bind_float_input(node, {"specular_ior", "specular_IOR"}, pbr, "IOR", 1.5f);
        bind_float_input(
            node, {"specular_weight", "specular"}, pbr, "SpecularIORLevel", 0.5f);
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
        const auto *tangent = resolve_direct_material_input(
            find_any_input(node, {"geometry_tangent", "tangent"}));
        if (tangent && tangent->connection) {
            if (const auto out = lower_connection(*tangent->connection, ImageColorSpace::data)) {
                const auto t = convert_output(graph, *out, SocketType::vector, node.name + "_tan");
                static_cast<void>(graph.connect(t.ref, pbr, "Tangent"));
            }
        } else if (tangent && tangent->value) {
            if (const auto v = value_as_vec3(*tangent->value)) {
                // A Principled tangent is a link-valued SVM input.
                const auto t = graph.add_node(node_type::combine_xyz, unique_name(node.name + "_tan"));
                static_cast<void>(graph.set_input(t, "X", SocketValue::floating(v->x)));
                static_cast<void>(graph.set_input(t, "Y", SocketValue::floating(v->y)));
                static_cast<void>(graph.set_input(t, "Z", SocketValue::floating(v->z)));
                static_cast<void>(graph.connect(OutputRef{.node = t, .socket = "Vector"}, pbr, "Tangent"));
            }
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
        if (const auto *sr_in = find_input(node, "subsurface_radius");
            sr_in != nullptr && sr_in->value) {
            const auto v = value_as_vec3(*sr_in->value).value_or(Vec3f{1.0f, 0.2f, 0.1f});
            static_cast<void>(
                graph.set_input(pbr, "SubsurfaceRadius", SocketValue::vector(v)));
        }
        bind_float_input(node, {"subsurface_radius_scale", "subsurface_scale"},
                         pbr, "SubsurfaceScale", 0.005f);
        bind_float_input(node, {"subsurface_scatter_anisotropy", "subsurface_anisotropy"},
                         pbr, "SubsurfaceAnisotropy", 0.0f);

        // Coat
        bind_float_input(node, {"coat_weight", "coat"}, pbr, "CoatWeight", 0.0f);
        bind_float_input(node, {"coat_roughness"}, pbr, "CoatRoughness", 0.03f);
        bind_float_input(node, {"coat_ior", "coat_IOR"}, pbr, "CoatIOR", 1.5f);
        bind_color_input(node, {"coat_color"}, pbr, "CoatTint",
                         {1.0f, 1.0f, 1.0f}, ImageColorSpace::srgb);

        // Fuzz / Sheen
        bind_float_input(node, {"fuzz_weight", "sheen"}, pbr, "SheenWeight", 0.0f);
        bind_float_input(node, {"fuzz_roughness", "sheen_roughness"},
                         pbr, "SheenRoughness", 0.5f);
        bind_color_input(node, {"fuzz_color", "sheen_color"}, pbr, "SheenTint",
                         {1.0f, 1.0f, 1.0f}, ImageColorSpace::srgb);

        // Thin film
        const float tf_weight = constant_float_or(node, {"thin_film_weight"}, 1.0f);
        const float tf_thick_raw = constant_float_or(node, {"thin_film_thickness"}, 0.0f);
        float tf_nm = tf_thick_raw;
        if (is_open_pbr && tf_thick_raw > 0.0f && tf_thick_raw < 25.0f) {
            // OpenPBR specifies thin_film_thickness in micrometers.
            tf_nm = tf_thick_raw * 1000.0f;
        }
        if (find_input(node, "thin_film_weight") != nullptr) {
            tf_nm *= std::clamp(tf_weight, 0.0f, 1.0f);
        }
        static_cast<void>(graph.set_input(
            pbr, "ThinFilmThickness", SocketValue::floating(std::max(tf_nm, 0.0f))));
        bind_float_input(node, {"thin_film_ior", "thin_film_IOR"},
                         pbr, "ThinFilmIOR", 1.5f);

        // Emission
        bind_float_input(
            node, {"emission_luminance", "emission"}, pbr, "EmissionStrength", 0.0f);
        bind_color_input(
            node, {"emission_color"}, pbr, "EmissionColor",
            {1.0f, 1.0f, 1.0f}, ImageColorSpace::srgb);

        // Geometry opacity / thin-walled / normal
        bind_float_input(node, {"geometry_opacity", "opacity"}, pbr, "Alpha", 1.0f);
        if (const auto *thin_in = find_any_input(node, {"geometry_thin_walled", "thin_walled"});
            thin_in != nullptr && thin_in->value) {
            static_cast<void>(graph.set_input(
                pbr, "ThinWall",
                SocketValue::boolean(value_as_bool(*thin_in->value).value_or(false))));
        }
        if (const auto *n_in = find_any_input(node, {"geometry_normal", "normal"});
            n_in != nullptr && n_in->connection) {
            if (const auto out =
                    lower_connection(*n_in->connection, ImageColorSpace::data)) {
                const auto nrm = convert_output(
                    graph, *out, SocketType::normal, node.name + "_nrm");
                static_cast<void>(graph.connect(nrm.ref, pbr, "Normal"));
            }
        }

        return OutputRef{.node = pbr, .socket = "Closure"};
    }

    void bind_scalar_tinted_color(
        const UsdShaderNode &node,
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
                unique_name(node.name + "_" + std::string{target_socket}));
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
                    unique_name(node.name + "_" + std::string{target_socket}));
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

    [[nodiscard]] std::optional<OutputRef> lower_pxr_disney_bsdf(
        const UsdShaderNode &node) {
        if (options.albedo_only_override || options.raw_ptex_only_override) {
            const auto em =
                graph.add_node(node_type::emission,
                               unique_name(node.name + "_albedo_only"));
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
                    node_type::math, unique_name(node.name + "_shw"));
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
                    node_type::math, unique_name(node.name + "_ccr"));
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
                node_type::translucent_bsdf, unique_name(node.name + "_trans"));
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
                node_type::mix_closure, unique_name(node.name + "_dtmix"));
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
                        node_type::math, unique_name(node.name + "_dthalf"));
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

    // PxrSurface gains are lobe multipliers. Scale the color after any
    // texture or color correction, including connected parameter values.
    void bind_pxr_lobe(const UsdShaderNode &node, std::string_view color,
                       std::string_view gain, NodeId target,
                       std::string_view socket, Vec3f base, float scale) {
        const auto v = resolved_constant_float(node, {gain});
        if (v.value_or(scale) == 1.0f &&
            (v || !has_resolvable_connection(node, {gain}))) {
            bind_color_input(node, {color}, target, socket, base, ImageColorSpace::data);
            return;
        }
        const auto mul = graph.add_node(
            node_type::multiply_color, unique_name(node.name + "_" + std::string{gain}));
        bind_color_input(node, {color}, mul, "A", base, ImageColorSpace::data);
        bind_color_input(node, {gain}, mul, "B", {scale, scale, scale}, ImageColorSpace::data);
        static_cast<void>(graph.connect(
            OutputRef{.node = mul, .socket = "Color"}, target, std::string{socket}));
    }

    [[nodiscard]] std::optional<OutputRef> lower_pxr_surface(
        const UsdShaderNode &node) {
        if (options.albedo_only_override || options.raw_ptex_only_override) {
            const auto em =
                graph.add_node(node_type::emission,
                               unique_name(node.name + "_albedo_only"));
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
                                node_type::math, unique_name(node.name + "_" + std::string{name} + "_pos"));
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
                        node_type::math, unique_name(node.name + "_sg_add"));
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
                        node_type::math, unique_name(node.name + "_sg_cadd"));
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
                    node_type::math, unique_name(node.name + "_sg_max"));
                static_cast<void>(graph.set_property(
                    total, "Operation", SocketValue::string("MAXIMUM")));
                static_cast<void>(graph.set_property(
                    total, "Clamp", SocketValue::boolean(false)));
                static_cast<void>(graph.connect(sum_ref, total, "A"));
                static_cast<void>(graph.set_input(
                    total, "B", SocketValue::floating(1.0f)));
                const auto inv = graph.add_node(
                    node_type::math, unique_name(node.name + "_sg_inv"));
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
                node_type::fresnel, unique_name(node.name + "_fres"));
            bind_float_input(node, {"glassIor", "ior"}, fres, "IOR", 1.5f);
            if (normal) {
                static_cast<void>(graph.connect(*normal, fres, "Normal"));
                static_cast<void>(graph.set_property(
                    fres, "NormalLinked", SocketValue::boolean(true)));
            }
            const auto omf = graph.add_node(
                node_type::math, unique_name(node.name + "_omf"));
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
                    node_type::math, unique_name(node.name + "_uw_scale"));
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
                unique_name(node.name + "_" + std::string{gain} + "_part"));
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
            const auto sum = graph.add_node(node_type::add_closure, unique_name(node.name + "_sum"));
            static_cast<void>(graph.connect(*result, sum, "A"));
            static_cast<void>(graph.connect(out, sum, "B"));
            result = OutputRef{.node = sum, .socket = "Closure"};
        };

        // Use one dielectric interface. Specular reflection preserves full F;
        // the (1 - F) budget is partitioned energy-conservingly across
        // specular refraction, diffuse, and double-sided diffuse transmission.
        constexpr Vec3f white{1.0f, 1.0f, 1.0f};
        if (has_interface) {
            const auto glass = graph.add_node(node_type::glass_bsdf, unique_name(node.name + "_glass"));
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
                unique_name(node.name + "_base"));
            const auto socket = opaque_specular ? "BaseColor" : "Color";
            constexpr Vec3f gray{0.5f, 0.5f, 0.5f};
            const bool back_color = two_sided &&
                !enabled("diffuseBackUseDiffuseColor", 1.0f);
            if (diffuse && (!two_sided || back_color)) {
                const auto geom = graph.add_node(node_type::geometry, unique_name(node.name + "_side"));
                const auto side = graph.add_node(node_type::mix_color, unique_name(node.name + "_sides"));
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
                node_type::translucent_bsdf, unique_name(node.name + "_dtrans"));
            bind_scaled_pxr_lobe("diffuseTransmitColor", "diffuseTransmitGain",
                                 trans, "Color", white, 0.0f, 1.0f, under_weight_color);
            append(trans);
        }
        if (!result) {
            const auto black = graph.add_node(node_type::diffuse_bsdf, unique_name(node.name + "_black"));
            static_cast<void>(graph.set_input(black, "Color", SocketValue::color({0.0f, 0.0f, 0.0f})));
            append(black);
        }
        auto surf_out = *result;
        if (refract && enabled("thinShadow", 1.0f)) {
            const auto lp = graph.add_node(
                node_type::light_path, unique_name(node.name + "_thin_lp"));
            const auto tr = graph.add_node(
                node_type::transparent_bsdf, unique_name(node.name + "_thin_tr"));
            bind_pxr_lobe(node, "refractionColor", "refractionGain", tr, "Color", white, 0.0f);
            const auto sh_mix = graph.add_node(
                node_type::mix_closure, unique_name(node.name + "_thin_sh_mix"));
            static_cast<void>(graph.connect(
                OutputRef{.node = lp, .socket = "IsShadowRay"}, sh_mix, "Factor"));
            static_cast<void>(graph.connect(surf_out, sh_mix, "A"));
            static_cast<void>(graph.connect(
                OutputRef{.node = tr, .socket = "Closure"}, sh_mix, "B"));
            surf_out = OutputRef{.node = sh_mix, .socket = "Closure"};
        }
        return surf_out;
    }

    [[nodiscard]] std::optional<OutputRef> lower_pxr_volume(
        const UsdShaderNode &node) {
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
                    node_type::math, unique_name(node.name + "_density_per_meter"));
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
};

}// namespace

ShaderFrontendResult UsdMaterialFrontend::lower(
    const UsdShaderNetwork &network,
    const UsdImageResolver &image_resolver) const {
    return lower(network, image_resolver, UsdMaterialLowerOptions{});
}

ShaderFrontendResult UsdMaterialFrontend::lower(
    const UsdShaderNetwork &network,
    const UsdImageResolver &image_resolver,
    const UsdMaterialLowerOptions &options) const {
    ShaderFrontendResult out;
    if (!network.surface_output && !network.volume_output) {
        out.diagnostics.push_back(ShaderFrontendDiagnostic{
            .message = "USD shader network has no surface_output or volume_output",
            .node_name = network.material_name,
            .input_name = "outputs:surface"});
        return out;
    }

    UsdLoweringContext ctx{network, image_resolver, options};
    bool has_surface = false;
    bool has_volume = false;

    if (network.surface_output) {
        const auto *surf_node = network.find_node(network.surface_output->node);
        if (surf_node == nullptr) {
            out.diagnostics.push_back(ShaderFrontendDiagnostic{
                .message = "USD surface_output references missing node '" +
                           network.surface_output->node + "'",
                .node_name = network.surface_output->node,
                .input_name = "outputs:surface"});
            return out;
        }
        const auto &sid = surf_node->shader_id;
        if (sid == "PxrVolume") {
            if (const auto vol_ref = ctx.lower_pxr_volume(*surf_node)) {
                ctx.graph.set_root(ShaderDomain::volume, *vol_ref);
                has_volume = true;
            }
        } else {
            std::optional<OutputRef> root_ref;
            if (sid == "UsdPreviewSurface") {
                root_ref = ctx.lower_preview_surface(*surf_node);
            } else if (sid == "PxrDisneyBsdf") {
                root_ref = ctx.lower_pxr_disney_bsdf(*surf_node);
            } else if (sid == "PxrSurface") {
                root_ref = ctx.lower_pxr_surface(*surf_node);
            } else if (sid == "ND_open_pbr_surface_surfaceshader" ||
                       sid == "open_pbr_surface") {
                root_ref = ctx.lower_materialx_surface(*surf_node, true);
            } else if (sid == "ND_standard_surface_surfaceshader" ||
                       sid == "standard_surface") {
                root_ref = ctx.lower_materialx_surface(*surf_node, false);
            } else if (sid == "ND_osl_script" || sid == "osl_script") {
                if (const auto osl_id = ctx.add_osl_script_node(*surf_node, true)) {
                    const std::string out_sock =
                        network.surface_output->output.empty()
                            ? std::string{"BSDF"}
                            : network.surface_output->output;
                    root_ref = OutputRef{.node = *osl_id, .socket = out_sock};
                }
            } else {
                ctx.add_error(
                    "Unsupported USD surface shaderId '" + sid + "'",
                    surf_node->name,
                    "info:id");
            }
            if (root_ref) {
                ctx.graph.set_root(ShaderDomain::surface, *root_ref);
                has_surface = true;
            }
        }
    }

    if (network.volume_output && !has_volume) {
        const auto *vol_node = network.find_node(network.volume_output->node);
        if (vol_node == nullptr) {
            ctx.add_error(
                "USD volume_output references missing node '" +
                    network.volume_output->node + "'",
                network.volume_output->node,
                "outputs:volume");
        } else if (vol_node->shader_id == "PxrVolume") {
            if (const auto vol_ref = ctx.lower_pxr_volume(*vol_node)) {
                ctx.graph.set_root(ShaderDomain::volume, *vol_ref);
                has_volume = true;
            }
        } else {
            ctx.add_error(
                "Unsupported USD volume shaderId '" + vol_node->shader_id + "'",
                vol_node->name,
                "info:id");
        }
    }

    if (!ctx.diagnostics.empty() || (!has_surface && !has_volume)) {
        out.diagnostics = std::move(ctx.diagnostics);
        return out;
    }

    contract::MaterialDesc material;
    material.name = network.material_name;
    material.shader = std::move(ctx.graph);
    material.dispersion_abbe = ctx.dispersion_abbe;
    return validate_material_graph(std::move(material));
}

}// namespace psycles::compiler
