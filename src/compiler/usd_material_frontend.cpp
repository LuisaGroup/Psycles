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

    [[nodiscard]] OutputRef build_mdl_uv(const UsdShaderNode &node, bool detail = false) {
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

    [[nodiscard]] std::optional<NodeId> lower_mdl_texture(
        const UsdShaderNode &node,
        std::string_view param,
        ImageColorSpace default_cs,
        OutputRef uv_vec,
        std::string_view ext = "REPEAT") {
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

    [[nodiscard]] bool is_heighttonormal_id(std::string_view sid) noexcept {
        return sid == "ND_heighttonormal" || sid == "ND_heighttonormal_vector3" ||
               sid == "heighttonormal";
    }

    [[nodiscard]] TypedOutput lower_mtlx_colorcorrect(const UsdShaderNode &node) {
        TypedOutput cur = lower_color_value(
            node, {"in"}, {1.0f, 1.0f, 1.0f}, ImageColorSpace::srgb);

        const float hue = resolved_constant_float(node, {"hue"}).value_or(0.0f);
        const float sat = resolved_constant_float(node, {"saturation"}).value_or(1.0f);
        if (std::abs(hue) > 1.0e-5f || std::abs(sat - 1.0f) > 1.0e-5f ||
            has_resolvable_connection(node, {"hue", "saturation"})) {
            const auto hsv = graph.add_node(node_type::hue_saturation, unique_name(node.name + "_hsv"));
            const float cycles_hue = std::fmod(std::fmod(hue, 1.0f) + 1.5f, 1.0f);
            static_cast<void>(graph.set_input(hsv, "Hue", SocketValue::floating(cycles_hue)));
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

    [[nodiscard]] std::optional<TypedOutput> lower_mtlx_remap(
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

    [[nodiscard]] TypedOutput lower_mtlx_ramp4(const UsdShaderNode &node) {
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

    [[nodiscard]] std::optional<TypedOutput> lower_value_node(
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
        const auto *var = resolve_direct_material_input(
            find_any_input(reader, {"varname", "geomprop"}));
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
            const auto col = lower_color_value(
                node, {"inputRGB", "input"}, {0.5f, 0.5f, 0.5f},
                ImageColorSpace::data, fallback);
            return extract_channel_output(col.ref.node, col.ref.socket, node.name, out_name);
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

    [[nodiscard]] OutputRef reorient_normal(OutputRef base, OutputRef grain) {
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

    // OmniPBR and OmniGlass specify a signed tangent convention and
    // scale the two tangential components, leaving Z unchanged. The detail
    // layer samples its own transform of the original UVs.
    void bind_omni_normal(const UsdShaderNode &node, OutputRef uv, NodeId pbr,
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

    NodeId bind_tangent_normal(const UsdShaderNode &node, OutputRef encoded, NodeId pbr,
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

    void bind_omni_surface_normal(const UsdShaderNode &node, OutputRef uv, NodeId pbr) {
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

    [[nodiscard]] bool mdl_switch(const UsdShaderNode &node, std::string_view name,
                                  bool fallback = false) const {
        const auto *input = resolve_direct_material_input(find_input(node, name));
        return input && input->value ? value_as_bool(*input->value).value_or(fallback) : fallback;
    }

    // MDL's base::mono_mode selects a channel reduction of the decoded color.
    [[nodiscard]] OutputRef mdl_mono(const UsdShaderNode &node, NodeId image,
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

    void bind_mdl_cutout(NodeId pbr, std::optional<OutputRef> alpha, float constant,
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

    [[nodiscard]] std::optional<OutputRef> lower_omni_pbr(const UsdShaderNode &node) {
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

    [[nodiscard]] std::optional<OutputRef> lower_omni_glass(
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

    // Scalar sockets in external materials are commonly a mixture of constants and
    // maps. Fold constant subexpressions during translation and only emit
    // arithmetic nodes downstream of a real link.
    struct ScalarSocket {
        float value{};
        std::optional<OutputRef> link{};
        [[nodiscard]] bool is(float v) const { return !link && value == v; }
    };

    [[nodiscard]] ScalarSocket scalar_socket(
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

    void bind_scalar(NodeId id, std::string_view socket, const ScalarSocket &x) {
        if (x.link) {
            static_cast<void>(graph.connect(*x.link, id, std::string{socket}));
        } else {
            static_cast<void>(graph.set_input(
                id, std::string{socket}, SocketValue::floating(x.value)));
        }
    }

    // OmniImage's alpha_mode is a separate enum from base::mono_mode.
    // A color image's default mono component is its alpha (1 for RGB).
    [[nodiscard]] ScalarSocket omni_surface_scalar(const UsdShaderNode &node,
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

    [[nodiscard]] std::optional<OutputRef> lower_omni_surface(const UsdShaderNode &node) {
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

    [[nodiscard]] std::optional<OutputRef> lower_omni_project_environment(const UsdShaderNode &node) {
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

    // Estimate the substrate's normal-incidence albedo for OpenPBR coat
    // darkening. Keep this multiplier separate from the surface colors,
    // the coat's own tint, opacity and emission.
    void bind_open_pbr_base_attenuation(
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

    // MaterialX 1.39.3 NG_open_pbr_surface_surfaceshader. A coated
    // substrate sees the coat as the exterior medium. Use the same IOR
    // for transmitted and reflected rays, and leave the Cycles IOR-level
    // multiplier neutral to avoid scaling normal reflectance twice.
    void bind_open_pbr_dielectric(const UsdShaderNode &node, NodeId pbr) {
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

    // Return true if the tint is accounted for inside the object. A
    // homogeneous medium measures extinction per meter of path, not per
    // boundary. An explicit volume terminal always owns the interior.
    [[nodiscard]] bool bind_open_pbr_interior(const UsdShaderNode &node) {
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

    // A MaterialX surface mix combines closures, not base colors or a single
    // interpolated roughness. Preserve both lobes through SVM compilation.
    [[nodiscard]] std::optional<OutputRef> lower_materialx_terminal(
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
                if (out->type == SocketType::normal || !is_open_pbr) {
                    direction = *out;
                } else {
                    const auto v = convert_output(graph, *out, SocketType::vector, name + "_v");
                    direction = TypedOutput{
                        convert_world_direction(name, v.ref, WorldFrame::core), SocketType::vector};
                }
            } else if (input->value && (is_open_pbr || type == SocketType::vector)) {
                if (auto v = value_as_vec3(*input->value)) {
                    if (is_open_pbr && options.stage_y_up) {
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
            } else if (is_materialx_surface(sid)) {
                root_ref = ctx.lower_materialx_terminal(*surf_node);
            } else if (sid == "ND_osl_script" || sid == "osl_script") {
                if (const auto osl_id = ctx.add_osl_script_node(*surf_node, true)) {
                    const std::string out_sock =
                        network.surface_output->output.empty()
                            ? std::string{"BSDF"}
                            : network.surface_output->output;
                    root_ref = OutputRef{.node = *osl_id, .socket = out_sock};
                }
            } else if (sid == "OmniPBR") {
                root_ref = ctx.lower_omni_pbr(*surf_node);
            } else if (sid == "OmniGlass" || sid == "OmniGlass_Opacity") {
                root_ref = ctx.lower_omni_glass(*surf_node, sid == "OmniGlass_Opacity");
            } else if (sid == "OmniSurface" || sid.starts_with("OmniSurface_")) {
                root_ref = ctx.lower_omni_surface(*surf_node);
            } else if (sid == "OmniProject_Environment" ||
                       sid == "OmniProject_Environment_SuperResolution") {
                root_ref = ctx.lower_omni_project_environment(*surf_node);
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
    material.emission_sampling = ctx.emission_sampling;
    return validate_material_graph(std::move(material));
}

}// namespace psycles::compiler
