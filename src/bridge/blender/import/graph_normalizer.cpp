#include "graph_lowering_component.h"

#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>

namespace psycles::adapter::blender::detail {

using contract::ImageAlphaType;
using contract::ImageColorSpace;
using contract::ImageId;
using contract::ShaderDomain;
using contract::ShaderGraph;
using contract::SocketValue;

struct LoweredOutputKey {
    RawOutputKey raw;
    contract::SocketType source_type{
        contract::SocketType::floating};

    auto operator<=>(const LoweredOutputKey &) const noexcept = default;
};

struct SharedOutputKey {
    std::string node;
    std::string semantic;

    auto operator<=>(const SharedOutputKey &) const noexcept = default;
};

class BlenderGraphNormalizer final
    : public BlenderNodeLoweringContext {

private:
    using RawNodeMap =
        std::map<std::string, yyjson_val *, std::less<>>;
    using RawLinkMap =
        std::map<RawOutputKey, RawOutputKey>;
    using LoweredOutputMap =
        std::map<LoweredOutputKey, TypedOutput>;
    using SharedOutputMap =
        std::map<SharedOutputKey, TypedOutput>;
    using NodeGroupMap =
        std::map<std::string, yyjson_val *, std::less<>>;

    // Blender memoizes SocketValues in the compute context of one group
    // instance. Parent input evaluation must not discard a child's cache or
    // confuse another instance of the same node-tree definition with nesting.
    struct TreeContext {
        yyjson_val *tree{};
        TreeContext *parent{};
        yyjson_val *instance{};
        TreeContext *closure_caller{};
        yyjson_val *closure_eval_node{};
        yyjson_val *closure_input_node{};
        RawNodeMap raw_nodes;
        RawLinkMap links;
        LoweredOutputMap outputs;
        SharedOutputMap shared_outputs;
        std::set<std::string, std::less<>> building;
        std::set<LoweredOutputKey> active_outputs;
        std::map<std::string, std::unique_ptr<TreeContext>, std::less<>> children;
    };
    TreeContext _root_context;
    TreeContext *_context{&_root_context};

    class ContextScope {
        BlenderGraphNormalizer &_owner;
        TreeContext *_previous;
    public:
        ContextScope(BlenderGraphNormalizer &owner, TreeContext *context) noexcept
            : _owner{owner}, _previous{std::exchange(owner._context, context)} {}
        ~ContextScope() { _owner._context = _previous; }
        ContextScope(const ContextScope &) = delete;
        ContextScope &operator=(const ContextScope &) = delete;
    };

    std::string _material_name;
    const std::map<std::string, ImageId, std::less<>> &_image_ids;
    const std::map<std::string, ImageColorSpace, std::less<>> &
        _image_color_spaces;
    const std::map<std::string, ImageAlphaType, std::less<>> &
        _image_alpha_types;
    const NodeGroupMap &_node_groups;
    std::vector<BlenderSceneDiagnostic> &_diagnostics;
    ShaderGraph _graph;
    std::vector<
        std::unique_ptr<BlenderNodeLoweringComponent>>
        _lowering_components;
    std::set<std::string, std::less<>> _warned;
    std::optional<TypedOutput> _default_image_coordinates;
    std::optional<TypedOutput> _default_generated_coordinates;
    std::optional<contract::NodeId> _geometry;
    bool _automatic_bump_from_displacement{};
    bool _true_displacement{};

private:
    [[nodiscard]] ShaderGraph &graph() noexcept override {
        return _graph;
    }

    [[nodiscard]] const ImageIdMap &image_ids()
        const noexcept override {
        return _image_ids;
    }

    [[nodiscard]] const ImageColorSpaceMap &image_color_spaces()
        const noexcept override {
        return _image_color_spaces;
    }

    [[nodiscard]] const ImageAlphaTypeMap &image_alpha_types()
        const noexcept override {
        return _image_alpha_types;
    }

    void warn_once(
        std::string key,
        std::string message) override {
        if (_warned.emplace(std::move(key)).second) {
            _diagnostics.emplace_back(BlenderSceneDiagnostic{
                .severity =
                    BlenderSceneDiagnosticSeverity::warning,
                .message =
                    "material '" + _material_name + "': " +
                    std::move(message)});
        }
    }

    [[nodiscard]] yyjson_val *raw_node(
        std::string_view name) const noexcept {
        auto iter = _context->raw_nodes.find(name);
        return iter == _context->raw_nodes.end() ? nullptr : iter->second;
    }

    [[nodiscard]] yyjson_val *raw_input(
        yyjson_val *node,
        std::string_view identifier) const noexcept override {
        return find_socket(node, "inputs", identifier);
    }

    [[nodiscard]] yyjson_val *raw_output(
        yyjson_val *node,
        std::string_view identifier) const noexcept {
        return find_socket(node, "outputs", identifier);
    }

    [[nodiscard]] static contract::SocketType socket_type(
        yyjson_val *socket,
        contract::SocketType fallback =
            contract::SocketType::color) {
        using contract::SocketType;
        const auto type = text(member(socket, "type"));
        if (type.find("Shader") != std::string::npos) {
            return SocketType::closure;
        }
        if (type.find("Color") != std::string::npos) {
            return SocketType::color;
        }
        if (type.find("Vector") != std::string::npos) {
            return SocketType::vector;
        }
        if (type.find("Float") != std::string::npos) {
            return SocketType::floating;
        }
        if (type.find("Bool") != std::string::npos) {
            return SocketType::boolean;
        }
        if (type.find("Int") != std::string::npos) {
            return SocketType::integer;
        }
        return fallback;
    }

    [[nodiscard]] static bool muted_output_has_bypass(
        yyjson_val *node,
        std::string_view output) {
        if (node == nullptr ||
            !boolean(member(node, "mute"))) {
            return true;
        }
        auto *internal_links = member(
            node, "internal_links");
        if (internal_links == nullptr ||
            !yyjson_is_arr(internal_links)) {
            return false;
        }
        yyjson_arr_iter iterator =
            yyjson_arr_iter_with(internal_links);
        while (auto *link =
                   yyjson_arr_iter_next(&iterator)) {
            if (text(member(link, "to_socket")) == output) {
                return true;
            }
        }
        return false;
    }

    void load_tree_context(yyjson_val *tree) {
        _context->tree = tree;
        _context->raw_nodes.clear();
        _context->links.clear();
        _context->outputs.clear();
        _context->shared_outputs.clear();
        _context->building.clear();
        _context->active_outputs.clear();

        auto *nodes = member(tree, "nodes");
        if (nodes != nullptr && yyjson_is_arr(nodes)) {
            yyjson_arr_iter iterator =
                yyjson_arr_iter_with(nodes);
            while (auto *node =
                       yyjson_arr_iter_next(&iterator)) {
                _context->raw_nodes.emplace(
                    text(member(node, "name")), node);
            }
        }
        auto *links = member(tree, "links");
        if (links != nullptr && yyjson_is_arr(links)) {
            yyjson_arr_iter iterator =
                yyjson_arr_iter_with(links);
            while (auto *link =
                       yyjson_arr_iter_next(&iterator)) {
                const auto from_node = text(
                    member(link, "from_node"));
                const auto from_socket = text(
                    member(link, "from_socket"));
                auto source = _context->raw_nodes.find(from_node);
                const auto to_node = text(member(link, "to_node"));
                const auto to_socket = text(member(link, "to_socket"));
                // Cycles excludes both unavailable endpoints from its socket
                // maps. Old exports lack this optional descriptive field.
                if ((source != _context->raw_nodes.end() &&
                     !boolean(member(raw_output(source->second, from_socket),
                                     "available"), true)) ||
                    !boolean(member(raw_input(raw_node(to_node), to_socket),
                                    "available"), true)) {
                    continue;
                }
                if (source != _context->raw_nodes.end() &&
                    !muted_output_has_bypass(
                        source->second, from_socket)) {
                    // Cycles does not put an un-bypassed muted output in
                    // its output map, so every external link from that
                    // socket is disconnected and the consumer retains its
                    // own input default.
                    continue;
                }
                _context->links.insert_or_assign(
                    RawOutputKey{
                        .node = to_node,
                        .socket = to_socket},
                    RawOutputKey{
                        .node = std::move(from_node),
                        .socket = std::move(from_socket)});
            }
        }
    }

    [[nodiscard]] std::optional<RawOutputKey> input_source(
        yyjson_val *node,
        std::string_view identifier) const override {
        const auto key = RawOutputKey{
            .node = text(member(node, "name")),
            .socket = std::string{identifier}};
        auto iter = _context->links.find(key);
        return iter == _context->links.end()
                   ? std::nullopt
                   : std::optional<RawOutputKey>{iter->second};
    }

    [[nodiscard]] bool output_is_linked(
        yyjson_val *node,
        std::string_view identifier) const override {
        const auto key = RawOutputKey{
            .node = text(member(node, "name")),
            .socket = std::string{identifier}};
        return std::any_of(
            _context->links.begin(),
            _context->links.end(),
            [&key](const auto &link) {
                return link.second == key;
            });
    }

    [[nodiscard]] std::string node_property_text(
        yyjson_val *node,
        const char *name,
        std::string fallback = {}) const override {
        return text(
            member(member(node, "properties"), name),
            std::move(fallback));
    }

    [[nodiscard]] float node_property_number(
        yyjson_val *node,
        const char *name,
        float fallback = 0.0f) const noexcept override {
        return number(
            member(member(node, "properties"), name),
            fallback);
    }

    [[nodiscard]] bool node_property_bool(
        yyjson_val *node,
        const char *name,
        bool fallback = false) const noexcept override {
        auto *value = member(member(node, "properties"), name);
        return value != nullptr && yyjson_is_bool(value)
                   ? yyjson_get_bool(value)
                   : fallback;
    }

    [[nodiscard]] static SocketValue literal(
        yyjson_val *value,
        contract::SocketType type) {
        using contract::SocketType;
        switch (type) {
            case SocketType::floating:
                return SocketValue::floating(number(value));
            case SocketType::color:
                return SocketValue::color(float3(value));
            case SocketType::normal:
                return SocketValue::normal(float3(value));
            case SocketType::point:
                return SocketValue::point(float3(value));
            case SocketType::vector:
            case SocketType::float3:
                return SocketValue::vector(float3(value));
            case SocketType::boolean:
                return SocketValue::boolean(
                    value != nullptr && yyjson_is_bool(value)
                        ? yyjson_get_bool(value)
                        : false);
            case SocketType::unsigned_integer:
                return SocketValue::unsigned_integer(
                    unsigned_number(value));
            case SocketType::integer:
                return SocketValue::integer(
                    static_cast<std::int64_t>(number(value)));
            case SocketType::string:
                return SocketValue::string(text(value));
            default:
                return SocketValue::floating(0.0f);
        }
    }

    [[nodiscard]] TypedOutput
    default_image_coordinates() override {
        if (!_default_image_coordinates) {
            const auto coordinate = _graph.add_node(
                compiler::node_type::texture_coordinate,
                "Default Image Coordinates");
            _default_image_coordinates = conversion(
                {.ref = {.node = coordinate, .socket = "UV"},
                 .type = contract::SocketType::point},
                contract::SocketType::vector);
        }
        return *_default_image_coordinates;
    }

    [[nodiscard]] TypedOutput
    default_generated_coordinates() override {
        if (!_default_generated_coordinates) {
            const auto coordinate = _graph.add_node(
                compiler::node_type::texture_coordinate,
                "Default Generated Coordinates");
            _default_generated_coordinates = conversion(
                {.ref = {.node = coordinate, .socket = "Generated"},
                 .type = contract::SocketType::point},
                contract::SocketType::vector);
        }
        return *_default_generated_coordinates;
    }

    [[nodiscard]] TypedOutput geometry_output(
        std::string socket,
        contract::SocketType type) override {
        if (!_geometry) {
            _geometry = _graph.add_node(
                compiler::node_type::geometry,
                "Geometry");
        }
        return {
            .ref = {
                .node = *_geometry,
                .socket = std::move(socket)},
            .type = type};
    }

    [[nodiscard]] TypedOutput conversion(
        TypedOutput source,
        contract::SocketType target) override {
        using contract::SocketType;
        if (source.type == target) {
            return source;
        }
        auto vector_like = [](SocketType type) {
            return type == SocketType::vector ||
                   type == SocketType::point ||
                   type == SocketType::normal ||
                   type == SocketType::float3;
        };

        const char *node_type = nullptr;
        std::string input;
        std::string output;
        if (source.type == SocketType::floating &&
            target == SocketType::color) {
            node_type = compiler::node_type::scalar_to_color;
            input = "Value";
            output = "Color";
        } else if (
            source.type == SocketType::floating &&
            target == SocketType::boolean) {
            // Blender Boolean sockets are Cycles INT sockets. ShaderGraph's
            // automatic FLOAT -> INT converter truncates toward zero before
            // the kernel observes the integer as a boolean. Keep that rule
            // explicit instead of applying Blender's geometry-node > 0 cast.
            node_type = compiler::node_type::scalar_to_boolean;
            input = "Value";
            output = "Boolean";
        } else if (
            source.type == SocketType::color &&
            target == SocketType::floating) {
            node_type = compiler::node_type::color_to_scalar;
            input = "Color";
            output = "Value";
        } else if (
            vector_like(source.type) &&
            target == SocketType::floating) {
            if (source.type != SocketType::vector) {
                source = conversion(source, SocketType::vector);
            }
            node_type = compiler::node_type::vector_to_scalar;
            input = "Vector";
            output = "Value";
        } else if (
            vector_like(source.type) &&
            target == SocketType::color) {
            // Cycles treats vector, point, normal, and float3 as one
            // component-preserving float3 family. Route the family through
            // our canonical vector type instead of enumerating pairwise
            // scene-specific casts.
            if (source.type != SocketType::vector) {
                source = conversion(source, SocketType::vector);
            }
            node_type = compiler::node_type::vector_to_color;
            input = "Vector";
            output = "Color";
        } else if (
            source.type == SocketType::color &&
            target == SocketType::vector) {
            node_type = compiler::node_type::color_to_vector;
            input = "Color";
            output = "Vector";
        } else if (
            (source.type == SocketType::color ||
             vector_like(source.type)) &&
            target == SocketType::normal) {
            if (source.type != SocketType::vector) {
                source = conversion(source, SocketType::vector);
            }
            node_type = compiler::node_type::vector_to_normal;
            input = "Vector";
            output = "Normal";
        } else if (
            (source.type == SocketType::color ||
             vector_like(source.type)) &&
            target == SocketType::point) {
            if (source.type != SocketType::vector) {
                source = conversion(source, SocketType::vector);
            }
            node_type = compiler::node_type::vector_to_point;
            input = "Vector";
            output = "Point";
        } else if (
            source.type == SocketType::normal &&
            target == SocketType::vector) {
            node_type = compiler::node_type::normal_to_vector;
            input = "Normal";
            output = "Vector";
        } else if (
            source.type == SocketType::point &&
            target == SocketType::vector) {
            node_type = compiler::node_type::point_to_vector;
            input = "Point";
            output = "Vector";
        } else if (
            source.type == SocketType::float3 &&
            target == SocketType::vector) {
            node_type = compiler::node_type::float3_to_vector;
            input = "Value";
            output = "Vector";
        } else if (
            source.type == SocketType::floating &&
            target == SocketType::vector) {
            return conversion(
                conversion(source, SocketType::color),
                target);
        } else if (
            source.type == SocketType::floating &&
            target == SocketType::normal) {
            return conversion(
                conversion(source, SocketType::vector),
                target);
        } else if (
            source.type == SocketType::floating &&
            target == SocketType::point) {
            return conversion(
                conversion(source, SocketType::vector),
                target);
        } else if (
            source.type == SocketType::boolean &&
            target == SocketType::floating) {
            node_type = compiler::node_type::boolean_to_scalar;
            input = "Boolean";
            output = "Value";
        } else if (
            source.type == SocketType::boolean &&
            (target == SocketType::color || vector_like(target))) {
            return conversion(
                conversion(source, SocketType::floating),
                target);
        } else if (
            (source.type == SocketType::color || vector_like(source.type)) &&
            target == SocketType::boolean) {
            return conversion(
                conversion(source, SocketType::floating),
                SocketType::boolean);
        } else if (
            source.type == SocketType::floating &&
            target == SocketType::integer) {
            node_type = compiler::node_type::scalar_to_integer;
            input = "Value";
            output = "Integer";
        } else if (
            source.type == SocketType::integer &&
            target == SocketType::floating) {
            node_type = compiler::node_type::integer_to_scalar;
            input = "Integer";
            output = "Value";
        } else if (
            source.type == SocketType::integer &&
            (target == SocketType::color || vector_like(target) ||
             target == SocketType::boolean ||
             target == SocketType::closure)) {
            return conversion(
                conversion(source, SocketType::floating),
                target);
        } else if (
            (source.type == SocketType::color || vector_like(source.type) ||
             source.type == SocketType::boolean) &&
            target == SocketType::integer) {
            return conversion(
                conversion(source, SocketType::floating),
                SocketType::integer);
        } else if (
            (source.type == SocketType::color ||
             vector_like(source.type) ||
             source.type == SocketType::floating ||
             source.type == SocketType::boolean) &&
            target == SocketType::closure) {
            const auto color = conversion(source, SocketType::color);
            const auto emission = _graph.add_node(
                compiler::node_type::emission,
                "Implicit Emission");
            static_cast<void>(_graph.set_input(
                emission,
                "Strength",
                SocketValue::floating(1.0f)));
            static_cast<void>(_graph.connect(
                color.ref,
                emission,
                "Color"));
            return {
                .ref = {.node = emission, .socket = "Closure"},
                .type = SocketType::closure};
        }

        if (node_type == nullptr) {
            warn_once(
                "conversion:" +
                    std::to_string(
                        static_cast<std::uint32_t>(source.type)) +
                    ":" +
                    std::to_string(
                        static_cast<std::uint32_t>(target)),
                "unsupported implicit socket conversion; "
                "using a zero literal");
            if (target == SocketType::closure) {
                return null_closure("Invalid Surface Conversion");
            }
            if (target == SocketType::volume_closure) {
                return null_volume("Invalid Volume Conversion");
            }
            if (target == SocketType::floating ||
                target == SocketType::boolean) {
                const auto constant = _graph.add_node(
                    compiler::node_type::constant_float);
                static_cast<void>(_graph.set_input(
                    constant,
                    "Value",
                    SocketValue::floating(0.0f)));
                TypedOutput zero_float{
                    .ref = {.node = constant, .socket = "Value"},
                    .type = SocketType::floating};
                return target == SocketType::boolean
                           ? conversion(zero_float, target)
                           : zero_float;
            }
            const auto constant = _graph.add_node(
                compiler::node_type::constant_color);
            static_cast<void>(_graph.set_input(
                constant,
                "Color",
                SocketValue::color({0.0f, 0.0f, 0.0f})));
            TypedOutput zero_color{
                .ref = {.node = constant, .socket = "Color"},
                .type = SocketType::color};
            if (target == SocketType::vector ||
                target == SocketType::point ||
                target == SocketType::normal) {
                return conversion(zero_color, target);
            }
            return zero_color;
        }

        const auto converted =
            _graph.add_node(node_type, "Implicit Conversion");
        _graph.find(converted)->blender_compat = contract::BlenderNodeCompatMeta{
            .origin = contract::BlenderNodeCompatMeta::Origin::implicit_conversion};
        static_cast<void>(_graph.connect(
            source.ref, converted, input));
        return {
            .ref = {
                .node = converted,
                .socket = std::move(output)},
            .type = target,
            .hidden_input_default = source.hidden_input_default &&
                vector_like(source.type) && vector_like(target)};
    }

    [[nodiscard]] TypedOutput null_closure(std::string label) {
        const auto id = _graph.add_node(
            compiler::node_type::null_closure,
            std::move(label));
        return {
            .ref = {.node = id, .socket = "Closure"},
            .type = contract::SocketType::closure};
    }

    [[nodiscard]] TypedOutput null_volume(std::string label) {
        const auto id = _graph.add_node(
            compiler::node_type::null_volume,
            std::move(label));
        return {
            .ref = {.node = id, .socket = "Volume"},
            .type = contract::SocketType::volume_closure};
    }

    [[nodiscard]] bool bind(
        contract::NodeId destination,
        std::string target_socket,
        yyjson_val *raw_destination,
        std::string_view raw_input_name,
        contract::SocketType target_type) override {
        // shader.cpp skips unavailable inputs before set_default_value().
        // Do not replace the Cycles node prototype default with a hidden
        // authored value (for example Map Range Steps outside STEPPED).
        if (!boolean(member(raw_input(raw_destination, raw_input_name),
                            "available"), true)) {
            return true;
        }
        if (auto source =
                input_source(
                    raw_destination, raw_input_name)) {
            auto *raw_source = raw_node(source->node);
            if (raw_source != nullptr &&
                text(member(raw_source, "type")) == "MIX" &&
                node_property_text(
                    raw_source,
                    "data_type",
                    "FLOAT") == "ROTATION") {
                // Blender 4.5.10's Cycles adapter creates a MixFloatNode
                // for ROTATION but does not map A_Rotation,
                // B_Rotation, or Result_Rotation. The link is therefore
                // absent from the Cycles graph and the destination keeps
                // its own socket default.
                warn_once(
                    "mix-data:ROTATION",
                    "Cycles 4.5.10 does not map Mix ROTATION sockets; "
                    "using the destination socket default");
                auto *socket =
                    raw_input(raw_destination, raw_input_name);
                return _graph.set_input(
                    destination,
                    std::move(target_socket),
                    literal(
                        member(socket, "default"),
                        target_type));
            }
            auto output = lower_output(
                source->node,
                source->socket,
                target_type);
            if (output.hidden_input_default &&
                boolean(member(raw_input(raw_destination, raw_input_name),
                               "hide_value"))) {
                // ShaderNodesInliner::set_input_socket_value leaves the
                // destination unlinked iff both it and the originating
                // InputSocketValue have SOCK_HIDE_VALUE. Its own default
                // survives; Cycles' LINK_* default_inputs run afterwards.
                // A linked zero vector has no such provenance and must not
                // be discarded, nor may a computed/converted primitive be.
                return _graph.set_input(
                    destination, std::move(target_socket),
                    literal(member(raw_input(raw_destination, raw_input_name),
                                   "default"), target_type));
            }
            if (target_type != contract::SocketType::closure &&
                target_type != contract::SocketType::volume_closure) {
                // Cycles copies Blender's socket value even when the socket
                // is linked. Keep the same fallback for constant-fold graph
                // rewrites which later disconnect that link.
                auto *socket =
                    raw_input(raw_destination, raw_input_name);
                static_cast<void>(_graph.set_input(
                    destination,
                    target_socket,
                    literal(member(socket, "default"), target_type)));
            }
            return _graph.connect(
                output.ref,
                destination,
                std::move(target_socket));
        }
        auto *socket =
            raw_input(raw_destination, raw_input_name);
        if (target_type == contract::SocketType::closure) {
            auto source = null_closure(
                text(member(raw_destination, "name")) +
                " Empty Closure");
            return _graph.connect(
                source.ref,
                destination,
                std::move(target_socket));
        }
        if (
            target_type ==
            contract::SocketType::volume_closure) {
            auto source = null_volume(
                text(member(raw_destination, "name")) +
                " Empty Volume");
            return _graph.connect(
                source.ref,
                destination,
                std::move(target_socket));
        }
        return _graph.set_input(
            destination,
            std::move(target_socket),
            literal(member(socket, "default"), target_type));
    }

    [[nodiscard]] std::string color_ramp_table(
        yyjson_val *node) const override {
        auto *ramp = member(
            member(node, "special"), "color_ramp");
        auto *samples = member(ramp, "samples");
        if (samples != nullptr && yyjson_is_arr(samples) &&
            yyjson_arr_size(samples) >= 2u) {
            std::ostringstream stream;
            stream << std::setprecision(9);
            const auto count = yyjson_arr_size(samples);
            for (std::size_t i = 0u; i < count; ++i) {
                auto *color = yyjson_arr_get(samples, i);
                if (i != 0u) {
                    stream << ';';
                }
                stream
                    << static_cast<double>(i) /
                           static_cast<double>(count - 1u)
                    << ',' << number(yyjson_arr_get(color, 0u))
                    << ',' << number(yyjson_arr_get(color, 1u))
                    << ',' << number(yyjson_arr_get(color, 2u))
                    << ',' << number(
                           yyjson_arr_get(color, 3u), 1.0f);
            }
            return stream.str();
        }
        auto *elements = member(ramp, "elements");
        std::ostringstream stream;
        stream << std::setprecision(9);
        if (elements != nullptr && yyjson_is_arr(elements)) {
            yyjson_arr_iter iterator =
                yyjson_arr_iter_with(elements);
            bool first = true;
            while (auto *element =
                       yyjson_arr_iter_next(&iterator)) {
                auto color = member(element, "color");
                if (!first) {
                    stream << ';';
                }
                first = false;
                stream
                    << number(member(element, "position"))
                    << ',' << number(yyjson_arr_get(color, 0u))
                    << ',' << number(yyjson_arr_get(color, 1u))
                    << ',' << number(yyjson_arr_get(color, 2u))
                    << ',' << number(yyjson_arr_get(color, 3u), 1.0f);
            }
        }
        return stream.str();
    }

    [[nodiscard]] std::string sampled_curve_table(
        yyjson_val *node,
        std::size_t component_count) const override {
        auto *mapping = member(
            member(node, "special"), "curve_mapping");
        auto *samples = member(mapping, "samples");
        if (samples == nullptr || !yyjson_is_arr(samples) ||
            yyjson_arr_size(samples) < 2u ||
            component_count == 0u) {
            return {};
        }
        std::ostringstream stream;
        stream << std::setprecision(9);
        const auto count = yyjson_arr_size(samples);
        for (std::size_t i = 0u; i < count; ++i) {
            auto *sample = yyjson_arr_get(samples, i);
            if (i != 0u) {
                stream << ';';
            }
            stream << static_cast<double>(i) /
                          static_cast<double>(count - 1u);
            if (component_count == 1u) {
                if (!yyjson_is_num(sample)) {
                    return {};
                }
                stream << ',' << number(sample);
                continue;
            }
            if (!yyjson_is_arr(sample) ||
                yyjson_arr_size(sample) != component_count) {
                return {};
            }
            for (std::size_t component = 0u;
                 component < component_count;
                 ++component) {
                auto *value = yyjson_arr_get(sample, component);
                if (!yyjson_is_num(value)) {
                    return {};
                }
                stream << ',' << number(value);
            }
        }
        return stream.str();
    }

    [[nodiscard]] TypedOutput constant_from_socket(
        yyjson_val *socket,
        std::string label,
        contract::SocketType type,
        bool input_value = false) {
        using contract::SocketType;
        if (type == SocketType::closure) {
            return null_closure(std::move(label));
        }
        if (type == SocketType::volume_closure) {
            return null_volume(std::move(label));
        }
        if (type == SocketType::floating ||
            type == SocketType::boolean ||
            type == SocketType::integer ||
            type == SocketType::unsigned_integer) {
            const auto id = _graph.add_node(
                compiler::node_type::constant_float,
                std::move(label));
            if (input_value) {
                _graph.find(id)->blender_compat = contract::BlenderNodeCompatMeta{
                    .origin = contract::BlenderNodeCompatMeta::Origin::input_value};
            }
            static_cast<void>(_graph.set_input(
                id,
                "Value",
                SocketValue::floating(number(
                    member(socket, "default")))));
            return {
                .ref = {.node = id, .socket = "Value"},
                .type = SocketType::floating};
        }
        const auto id = _graph.add_node(
            compiler::node_type::constant_color,
            std::move(label));
        if (input_value) {
            _graph.find(id)->blender_compat = contract::BlenderNodeCompatMeta{
                .origin = contract::BlenderNodeCompatMeta::Origin::input_value};
        }
        static_cast<void>(_graph.set_input(
            id,
            "Color",
            literal(
                member(socket, "default"),
                SocketType::color)));
        TypedOutput result{
            .ref = {.node = id, .socket = "Color"},
            .type = SocketType::color};
        return type == SocketType::color
                   ? result
                   : conversion(result, type);
    }

    [[nodiscard]] TypedOutput constant_from_output(
        yyjson_val *node,
        std::string_view socket,
        contract::SocketType type) override {
        return constant_from_socket(
            raw_output(node, socket),
            text(member(node, "name")),
            type);
    }

    [[nodiscard]] TypedOutput default_from_input(
        yyjson_val *socket, std::string label, contract::SocketType type) {
        auto output = constant_from_socket(socket, std::move(label), type, true);
        output.hidden_input_default = boolean(member(socket, "hide_value"));
        return output;
    }

    [[nodiscard]] SocketValue output_default(
        yyjson_val *node,
        std::string_view socket,
        contract::SocketType type) const override {
        return literal(
            member(raw_output(node, socket), "default"),
            type);
    }

    [[nodiscard]] std::optional<TypedOutput> shared_output(
        std::string_view raw_node_name,
        std::string_view semantic) const override {
        const auto iter = _context->shared_outputs.find(SharedOutputKey{
            .node = std::string{raw_node_name},
            .semantic = std::string{semantic}});
        return iter == _context->shared_outputs.end()
                   ? std::nullopt
                   : std::optional<TypedOutput>{iter->second};
    }

    void remember_shared_output(
        std::string raw_node_name,
        std::string semantic,
        TypedOutput output) override {
        auto key = SharedOutputKey{
            .node = std::move(raw_node_name),
            .semantic = std::move(semantic)};
        if (const auto iter = _context->shared_outputs.find(key);
            iter != _context->shared_outputs.end()) {
            if (iter->second.ref == output.ref &&
                iter->second.type == output.type) {
                return;
            }
            // A semantic output is single-assignment within one normalized
            // node-tree scope. Violating this invariant would make output
            // request order change graph identity.
            std::abort();
        }
        _context->shared_outputs.emplace(std::move(key), std::move(output));
    }

    [[nodiscard]] std::optional<TypedOutput>
    lower_muted_output(
        yyjson_val *node,
        const std::string &socket,
        contract::SocketType requested) {
        using contract::SocketType;
        if (!boolean(member(node, "mute"))) {
            return std::nullopt;
        }

        auto output_type = socket_type(
            raw_output(node, socket));
        if (output_type == SocketType::closure &&
            requested == SocketType::volume_closure) {
            output_type = SocketType::volume_closure;
        }

        if (muted_output_has_bypass(node, socket)) {
            auto *internal_links = member(
                node, "internal_links");
            yyjson_arr_iter iterator =
                yyjson_arr_iter_with(internal_links);
            while (auto *link =
                       yyjson_arr_iter_next(&iterator)) {
                if (text(member(link, "to_socket")) != socket) {
                    continue;
                }
                const auto input = text(
                    member(link, "from_socket"));
                if (auto source = input_source(node, input)) {
                    // Cycles represents a muted internal link with a
                    // same-type proxy whose type is the output socket's
                    // type. Requesting that type here preserves all normal
                    // implicit conversion rules at the proxy boundary.
                    return lower_output(
                        source->node,
                        source->socket,
                        output_type);
                }

                // Cycles does not copy a muted node input's UI default into
                // its proxy. An unconnected proxy is the zero value of the
                // output type.
                return constant_from_socket(
                    nullptr,
                    text(member(node, "name")) +
                        " / Muted " + socket,
                    output_type);
            }
        }

        // An output without an internal link is absent from Cycles' muted
        // proxy map. A root has no destination default to retain, so model
        // the disconnected value as the zero value of its declared type and
        // keep the concrete node dead.
        warn_once(
            "muted-output:" +
                text(member(node, "name")) + ":" + socket,
            "muted node output '" + socket +
                "' has no internal bypass; using a disconnected zero");
        return constant_from_socket(
            nullptr,
            text(member(node, "name")) +
                " / Disconnected " + socket,
            output_type);
    }

    [[nodiscard]] TypedOutput lower_natural_output(
        const std::string &node_name,
        const std::string &socket,
        contract::SocketType requested) {
        using contract::SocketType;
        auto *node = raw_node(node_name);
        if (node == nullptr) {
            warn_once(
                "missing:" + node_name,
                "node '" + node_name + "' is missing");
            return constant_from_output(
                nullptr, {}, SocketType::color);
        }
        const auto type = text(member(node, "type"));

        if (auto muted = lower_muted_output(
                node, socket, requested)) {
            return *std::move(muted);
        }

        if (type == "REROUTE") {
            auto source = input_source(node, "Input");
            if (source) {
                return lower_output(
                    source->node,
                    source->socket,
                    requested);
            }
            return constant_from_output(
                node, socket, requested);
        }
        if (type != "GROUP" && type != "GROUP_INPUT" &&
            type != "NodeEvaluateClosure" && type != "NodeClosureInput") {
            // Blender 5.2 ShaderNodesInliner::ensure_node_inputs pushes
            // available inputs in socket order onto a LIFO stack. Producers
            // are therefore materialized in reverse input order, before the
            // consumer is copied. These creation IDs subsequently break
            // Sethi-Ullman scheduling ties in Cycles' SVMCompiler. Letting
            // each lowering component recurse in its own bind order changes
            // both the native node order and the allocated stack addresses.
            // Muted/reroute/group forwarding keeps its own socket semantics.
            if (!_context->building.emplace(node_name).second) {
                warn_once(
                    "cycle:" + node_name,
                    "recursive node dependency detected at '" +
                        node_name + "'");
                return constant_from_output(
                    node, socket, SocketType::color);
            }
            auto *inputs = member(node, "inputs");
            for (auto i = yyjson_arr_size(inputs); i != 0u; --i) {
                auto *input = yyjson_arr_get(inputs, i - 1u);
                const auto source = input_source(
                    node, text(member(input, "identifier")));
                if (!source) {
                    continue;
                }
                auto input_type = socket_type(input);
                if (input_type == SocketType::closure &&
                    requested == SocketType::volume_closure) {
                    input_type = SocketType::volume_closure;
                }
                static_cast<void>(lower_output(
                    source->node, source->socket, input_type));
            }
            _context->building.erase(node_name);
        }
        if (type == "DISPLACEMENT") {
            const auto displacement = _graph.add_node(
                compiler::node_type::displacement,
                node_name);
            static_cast<void>(bind(
                displacement, "Height", node, "Height",
                SocketType::floating));
            static_cast<void>(bind(
                displacement, "Midlevel", node, "Midlevel",
                SocketType::floating));
            static_cast<void>(bind(
                displacement, "Scale", node, "Scale",
                SocketType::floating));
            const auto normal_linked =
                input_source(node, "Normal").has_value();
            static_cast<void>(bind(
                displacement, "Normal", node, "Normal",
                SocketType::normal));
            static_cast<void>(_graph.set_property(
                displacement,
                "Space",
                SocketValue::string(
                    node_property_text(node, "space", "OBJECT"))));
            static_cast<void>(_graph.set_property(
                displacement,
                "NormalLinked",
                SocketValue::boolean(normal_linked)));
            return {
                .ref = {
                    .node = displacement,
                    .socket = "Displacement"},
                .type = SocketType::vector};
        }
        if (type == "VECTOR_DISPLACEMENT") {
            const auto displacement = _graph.add_node(
                compiler::node_type::vector_displacement,
                node_name);
            static_cast<void>(bind(
                displacement, "Vector", node, "Vector",
                SocketType::color));
            static_cast<void>(bind(
                displacement, "Midlevel", node, "Midlevel",
                SocketType::floating));
            static_cast<void>(bind(
                displacement, "Scale", node, "Scale",
                SocketType::floating));
            static_cast<void>(_graph.set_property(
                displacement,
                "Space",
                SocketValue::string(
                    node_property_text(node, "space", "TANGENT"))));
            // Cycles 5.2.1's Blender adapter does not expose a UV-map
            // selector on this node and always sets the attribute empty.
            static_cast<void>(_graph.set_property(
                displacement,
                "Attribute",
                SocketValue::string("")));
            static_cast<void>(_graph.set_property(
                displacement,
                "AttributeNamed",
                SocketValue::boolean(false)));
            static_cast<void>(_graph.set_property(
                displacement,
                "AttributeId",
                SocketValue::unsigned_integer(0u)));
            return {
                .ref = {
                    .node = displacement,
                    .socket = "Displacement"},
                .type = SocketType::vector};
        }
        if (type == "BUMP") {
            const auto id = _graph.add_node(
                compiler::node_type::bump,
                node_name);
            static_cast<void>(_graph.set_property(
                id,
                "NormalLinked",
                SocketValue::boolean(
                    input_source(node, "Normal").has_value())));
            static_cast<void>(bind(
                id,
                "Height",
                node,
                "Height",
                SocketType::floating));
            static_cast<void>(bind(
                id,
                "Strength",
                node,
                "Strength",
                SocketType::floating));
            static_cast<void>(bind(
                id,
                "Distance",
                node,
                "Distance",
                SocketType::floating));
            static_cast<void>(bind(
                id,
                "FilterWidth",
                node,
                "Filter Width",
                SocketType::floating));
            static_cast<void>(bind(
                id,
                "Normal",
                node,
                "Normal",
                SocketType::normal));
            static_cast<void>(_graph.set_property(
                id,
                "Invert",
                SocketValue::boolean(node_property_bool(
                    node, "invert"))));
            return {
                .ref = {.node = id, .socket = "Normal"},
                .type = SocketType::normal};
        }
        if (type == "GROUP_INPUT") {
            if (_context->parent != nullptr) {
                auto *instance = _context->instance;
                auto *input = raw_input(instance, socket);
                auto input_type = socket_type(input);
                if (input_type == SocketType::closure &&
                    requested == SocketType::volume_closure) {
                    input_type = SocketType::volume_closure;
                }
                // Follow only this Group Input in its parent's context.
                // Linked/primitive conversion remains at the existing
                // Blender boundary; unused instance inputs are never read.
                ContextScope parent{*this, _context->parent};
                if (auto source = input_source(instance, socket)) {
                    return lower_output(source->node, source->socket, input_type);
                }
                return default_from_input(
                    input, text(member(instance, "name")) + " / " + socket,
                    input_type);
            }
            auto *output = raw_output(node, socket);
            warn_once(
                "group-input:" + node_name + ":" + socket,
                "node group input '" + socket +
                    "' has no instance binding; using its default");
            return constant_from_socket(
                output,
                node_name + " / " + socket,
                socket_type(output));
        }
        if (type == "NodeClosureInput") {
            if (_context->closure_caller != nullptr &&
                _context->closure_eval_node != nullptr &&
                (_context->closure_input_node == nullptr ||
                 _context->closure_input_node == node)) {
                auto *eval_node = _context->closure_eval_node;
                auto *ci_out = raw_output(node, socket);
                const auto ci_name = text(member(ci_out, "name"));
                auto *eval_in = find_closure_socket(
                    eval_node, "inputs", ci_name, socket, "Closure");
                if (eval_in != nullptr) {
                    const auto eval_in_id =
                        text(member(eval_in, "identifier"));
                    const auto in_type = socket_type(
                        eval_in, socket_type(ci_out, requested));
                    ContextScope caller{*this, _context->closure_caller};
                    if (auto source = input_source(eval_node, eval_in_id)) {
                        return lower_output(
                            source->node, source->socket, in_type);
                    }
                    return default_from_input(
                        eval_in,
                        text(member(eval_node, "name")) + " / " + eval_in_id,
                        in_type);
                }
            }
            auto *output = raw_output(node, socket);
            warn_once(
                "closure-input:" + node_name + ":" + socket,
                "closure input '" + socket +
                    "' has no evaluation binding; using its default");
            return constant_from_socket(
                output, node_name + " / " + socket,
                socket_type(output, requested));
        }
        if (type == "GROUP") {
            return lower_group_output(
                node, socket, requested);
        }
        if (type == "NodeEvaluateClosure") {
            return lower_evaluate_closure(
                node, socket, requested);
        }

        if (!_context->building.emplace(node_name).second) {
            warn_once(
                "cycle:" + node_name,
                "recursive node dependency detected at '" +
                    node_name + "'");
            return constant_from_output(
                node, socket, SocketType::color);
        }
        const std::function<TypedOutput(TypedOutput)> finish =
            [&](TypedOutput output) {
                _context->building.erase(node_name);
                return output;
            };

        const auto request = BlenderNodeLoweringRequest{
            .node_name = node_name,
            .socket = socket,
            .requested = requested,
            .node = node,
            .type = type,
            .finish = finish};
        for (const auto &component :
             _lowering_components) {
            if (auto output =
                    component->lower(*this, request)) {
                return *std::move(output);
            }
        }
        auto *output = raw_output(node, socket);
        const auto socket_type =
            text(member(output, "type"));
        auto fallback_type =
            socket_type.find("Float") != std::string::npos
                ? SocketType::floating
                : SocketType::color;
        warn_once(
            "unsupported:" + type,
            "node type '" + type +
                "' is not yet lowered; using its output default");
        return finish(constant_from_output(
            node, socket, fallback_type));
    }

    void lower_displacement_roots() {
        using contract::SocketType;
        auto *root = member(_context->tree, "displacement_root");
        const auto node = text(member(root, "node"));
        const auto socket = text(member(root, "socket"));
        if (node.empty() || socket.empty() ||
            (!_automatic_bump_from_displacement &&
             !_true_displacement)) {
            return;
        }

        const auto displacement = lower_output(
            node, socket, SocketType::vector);
        // Cycles retains Output.Displacement and compiles its entry even for
        // BUMP-only materials. The material policy controls mesh evaluation;
        // it does not erase this graph domain before SVM finalization.
        _graph.set_root(ShaderDomain::displacement, displacement.ref);
        if (!_automatic_bump_from_displacement) {
            return;
        }
        const auto normal = geometry_output(
            "Normal", SocketType::normal);
        const auto normal_vector = conversion(
            normal, SocketType::vector);
        const auto dot = _graph.add_node(
            compiler::node_type::vector_math,
            "Automatic Bump Displacement Height");
        static_cast<void>(_graph.connect(
            displacement.ref, dot, "A"));
        static_cast<void>(_graph.connect(
            normal_vector.ref, dot, "B"));
        static_cast<void>(_graph.set_property(
            dot,
            "Operation",
            SocketValue::string("DOT_PRODUCT")));

        const auto bump = _graph.add_node(
            compiler::node_type::bump,
            "Automatic Bump from Displacement");
        static_cast<void>(_graph.connect(
            {.node = dot, .socket = "Value"},
            bump,
            "Height"));
        static_cast<void>(_graph.set_input(
            bump,
            "Strength",
            SocketValue::floating(1.0f)));
        static_cast<void>(_graph.set_input(
            bump,
            "Distance",
            SocketValue::floating(1.0f)));
        static_cast<void>(_graph.set_input(
            bump,
            "FilterWidth",
            SocketValue::floating(0.1f)));
        static_cast<void>(_graph.connect(
            normal.ref, bump, "Normal"));
        static_cast<void>(_graph.set_property(
            bump,
            "Invert",
            SocketValue::boolean(false)));
        static_cast<void>(_graph.set_property(
            bump,
            "NormalLinked",
            SocketValue::boolean(true)));
        static_cast<void>(_graph.set_property(
            bump,
            "UseObjectSpace",
            SocketValue::boolean(_true_displacement)));

        const auto bump_vector = conversion(
            TypedOutput{
                .ref = {.node = bump, .socket = "Normal"},
                .type = SocketType::normal},
            SocketType::vector);
        _graph.set_root(
            ShaderDomain::surface_normal, bump_vector.ref);
    }

    [[nodiscard]] TypedOutput lower_output(
        const std::string &node,
        const std::string &socket,
        contract::SocketType requested) {
        // One Blender output has one natural producer, independently of the
        // conversions requested by its consumers. In particular, preparing a
        // vector input before a color consumer must not copy the same curve
        // (or any other value node) a second time. The contract's surface and
        // volume closure projections remain distinct domains.
        auto source_type = socket_type(
            raw_output(raw_node(node), socket), requested);
        if (source_type == contract::SocketType::closure &&
            requested == contract::SocketType::volume_closure) {
            source_type = contract::SocketType::volume_closure;
        }
        const auto key = LoweredOutputKey{
            .raw = {.node = node, .socket = socket},
            .source_type = source_type};
        auto &context = *_context;
        auto iter = context.outputs.find(key);
        if (iter == context.outputs.end()) {
            // A true socket dependency cycle can cross a group boundary.
            // Suspended sibling instances of the same definition are not
            // cycles; only a repeated active (context, socket) is one.
            if (!context.active_outputs.emplace(key).second) {
                warn_once("cycle-output:" + node + ":" + socket,
                          "recursive socket dependency at '" + node + "." + socket + "'");
                return constant_from_output(raw_node(node), socket, source_type);
            }
            try {
                const auto value = lower_natural_output(node, socket, source_type);
                context.active_outputs.erase(key);
                iter = context.outputs.emplace(key, value).first;
            } catch (...) {
                context.active_outputs.erase(key);
                throw;
            }
        }
        return conversion(iter->second, requested);
    }

    [[nodiscard]] static yyjson_val *find_closure_socket(
        yyjson_val *node,
        const char *array_key,
        std::string_view name,
        std::string_view identifier,
        std::string_view skip_identifier = {}) {
        auto *sockets = member(node, array_key);
        if (sockets != nullptr && yyjson_is_arr(sockets)) {
            if (!name.empty()) {
                yyjson_arr_iter it = yyjson_arr_iter_with(sockets);
                while (auto *sock = yyjson_arr_iter_next(&it)) {
                    const auto id = text(member(sock, "identifier"));
                    if (id == "__extend__" || id == skip_identifier) {
                        continue;
                    }
                    if (text(member(sock, "name")) == name) {
                        return sock;
                    }
                }
            }
            yyjson_arr_iter it = yyjson_arr_iter_with(sockets);
            while (auto *sock = yyjson_arr_iter_next(&it)) {
                const auto id = text(member(sock, "identifier"));
                if (id == "__extend__" || id == skip_identifier) {
                    continue;
                }
                if (id == identifier) {
                    return sock;
                }
            }
        }
        return nullptr;
    }

    [[nodiscard]] std::optional<std::pair<TreeContext *, yyjson_val *>>
    resolve_closure_source(
        TreeContext *ctx,
        yyjson_val *node,
        std::string_view input_socket) {
        for (int depth = 0; depth < 64 && ctx != nullptr && node != nullptr;
             ++depth) {
            const auto key = RawOutputKey{
                .node = text(member(node, "name")),
                .socket = std::string{input_socket}};
            const auto link_it = ctx->links.find(key);
            if (link_it == ctx->links.end()) {
                return std::nullopt;
            }
            const auto src_it = ctx->raw_nodes.find(link_it->second.node);
            if (src_it == ctx->raw_nodes.end()) {
                return std::nullopt;
            }
            auto *src_node = src_it->second;
            const auto src_type = text(member(src_node, "type"));
            if (src_type == "NodeClosureOutput") {
                return std::pair{ctx, src_node};
            }
            if (src_type == "REROUTE") {
                node = src_node;
                input_socket = "Input";
                continue;
            }
            if (src_type == "GROUP_INPUT") {
                if (ctx->parent == nullptr) {
                    return std::nullopt;
                }
                node = ctx->instance;
                input_socket = link_it->second.socket;
                ctx = ctx->parent;
                continue;
            }
            if (src_type == "GROUP") {
                const auto group_name = text(member(src_node, "node_tree"));
                const auto group = _node_groups.find(group_name);
                if (group == _node_groups.end()) {
                    return std::nullopt;
                }
                auto &child = ctx->children[text(member(src_node, "name"))];
                const auto initialize = !child;
                if (initialize) {
                    child = std::make_unique<TreeContext>();
                    child->parent = ctx;
                    child->instance = src_node;
                    ContextScope scope{*this, child.get()};
                    load_tree_context(group->second);
                }
                yyjson_val *active_output = nullptr;
                yyjson_val *fallback_output = nullptr;
                for (const auto &[name, gn] : child->raw_nodes) {
                    static_cast<void>(name);
                    if (text(member(gn, "type")) != "GROUP_OUTPUT") {
                        continue;
                    }
                    fallback_output = gn;
                    if (node_property_bool(gn, "is_active_output")) {
                        active_output = gn;
                        break;
                    }
                }
                if (active_output == nullptr) {
                    active_output = fallback_output;
                }
                if (active_output == nullptr) {
                    return std::nullopt;
                }
                ctx = child.get();
                node = active_output;
                input_socket = link_it->second.socket;
                continue;
            }
            if (src_type == "NodeClosureInput") {
                if (ctx->closure_caller == nullptr ||
                    ctx->closure_eval_node == nullptr) {
                    return std::nullopt;
                }
                auto *ci_out = raw_output(src_node, link_it->second.socket);
                auto *matched = find_closure_socket(
                    ctx->closure_eval_node, "inputs",
                    text(member(ci_out, "name")),
                    link_it->second.socket, "Closure");
                if (matched == nullptr) {
                    return std::nullopt;
                }
                node = ctx->closure_eval_node;
                input_socket = text(member(matched, "identifier"));
                ctx = ctx->closure_caller;
                continue;
            }
            return std::nullopt;
        }
        return std::nullopt;
    }

    [[nodiscard]] TypedOutput lower_evaluate_closure(
        yyjson_val *eval_node,
        const std::string &socket,
        contract::SocketType requested) {
        using contract::SocketType;
        const auto resolved = resolve_closure_source(_context, eval_node, "Closure");
        if (!resolved) {
            warn_once(
                "closure-unresolved:" + text(member(eval_node, "name")),
                "Evaluate Closure '" + text(member(eval_node, "name")) +
                    "' has no resolvable closure source; using its output default");
            return constant_from_output(eval_node, socket, requested);
        }
        auto [def_ctx, closure_output] = *resolved;
        yyjson_val *paired_input = nullptr;
        const auto paired_name = node_property_text(closure_output, "paired_input");
        if (!paired_name.empty()) {
            const auto it = def_ctx->raw_nodes.find(paired_name);
            if (it != def_ctx->raw_nodes.end() &&
                text(member(it->second, "type")) == "NodeClosureInput") {
                paired_input = it->second;
            }
        }
        if (paired_input == nullptr) {
            yyjson_val *sole_input = nullptr;
            std::size_t input_count = 0u;
            for (const auto &[name, cand] : def_ctx->raw_nodes) {
                static_cast<void>(name);
                if (text(member(cand, "type")) == "NodeClosureInput") {
                    sole_input = cand;
                    ++input_count;
                }
            }
            if (input_count == 1u) {
                paired_input = sole_input;
            }
        }

        const auto child_key = text(member(eval_node, "name")) + "\x01closure";
        auto &closure_ctx = _context->children[child_key];
        const auto initialize = !closure_ctx;
        if (initialize) {
            closure_ctx = std::make_unique<TreeContext>();
            closure_ctx->parent = def_ctx->parent;
            closure_ctx->instance = def_ctx->instance;
            closure_ctx->closure_caller = _context;
            closure_ctx->closure_eval_node = eval_node;
            closure_ctx->closure_input_node = paired_input;
        }
        ContextScope scope{*this, closure_ctx.get()};
        if (initialize) {
            load_tree_context(def_ctx->tree);
        }

        auto *eval_out = raw_output(eval_node, socket);
        const auto out_name = text(member(eval_out, "name"));
        auto *matched_in = find_closure_socket(
            closure_output, "inputs", out_name, socket);
        if (matched_in == nullptr) {
            return constant_from_output(eval_node, socket, requested);
        }
        const auto out_in_id = text(member(matched_in, "identifier"));
        const auto out_type = socket_type(eval_out, requested);
        if (auto source = input_source(closure_output, out_in_id)) {
            return lower_output(source->node, source->socket, out_type);
        }
        return default_from_input(
            matched_in,
            text(member(closure_output, "name")) + " / " + out_in_id,
            out_type);
    }

    [[nodiscard]] TypedOutput lower_group_output(
        yyjson_val *instance,
        const std::string &socket,
        contract::SocketType requested) {
        using contract::SocketType;
        const auto instance_name =
            text(member(instance, "name"));
        const auto group_name =
            text(member(instance, "node_tree"));
        auto *instance_output = raw_output(instance, socket);
        const auto natural_result_type =
            socket_type(instance_output);
        const auto result_type =
            natural_result_type == SocketType::closure &&
                    requested == SocketType::volume_closure
                ? SocketType::volume_closure
                : natural_result_type;

        auto group = _node_groups.find(group_name);
        if (group == _node_groups.end()) {
            warn_once(
                "group-missing:" + group_name,
                "node group '" + group_name +
                    "' was not exported; using the output default");
            return constant_from_socket(
                instance_output,
                instance_name + " / " + socket,
                result_type);
        }
        for (auto *ancestor = _context; ancestor != nullptr;
             ancestor = ancestor->parent) {
            if (ancestor->tree == group->second) {
                warn_once(
                    "group-recursion:" + group_name,
                    "recursive node group '" + group_name + "' is unsupported");
                return constant_from_socket(
                    instance_output,
                    instance_name + " / " + socket,
                    result_type);
            }
        }

        auto &child = _context->children[instance_name];
        const auto initialize = !child;
        if (initialize) {
            child = std::make_unique<TreeContext>();
            child->parent = _context;
            child->instance = instance;
        }
        ContextScope scope{*this, child.get()};
        if (initialize) {
            load_tree_context(group->second);
        }

        yyjson_val *active_output = nullptr;
        yyjson_val *fallback_output = nullptr;
        for (const auto &[name, node] : _context->raw_nodes) {
            static_cast<void>(name);
            if (text(member(node, "type")) != "GROUP_OUTPUT") {
                continue;
            }
            fallback_output = node;
            if (node_property_bool(node, "is_active_output")) {
                active_output = node;
                break;
            }
        }
        if (active_output == nullptr) {
            active_output = fallback_output;
        }
        if (active_output == nullptr) {
            warn_once("group-output:" + group_name,
                      "node group '" + group_name + "' has no Group Output node");
            return constant_from_socket(
                instance_output, instance_name + " / " + socket, result_type);
        }
        if (auto source = input_source(active_output, socket)) {
            return lower_output(source->node, source->socket, result_type);
        }
        auto *group_output = raw_input(active_output, socket);
        warn_once(
            "group-output-unlinked:" + group_name + ":" + socket,
            "node group '" + group_name + "' output '" + socket +
                "' is unlinked; using its default");
        return default_from_input(
            group_output, group_name + " / " + socket, result_type);
    }

public:
    BlenderGraphNormalizer(
        yyjson_val *tree,
        std::string material_name,
        const std::map<std::string, ImageId, std::less<>> &
            image_ids,
        const std::map<
            std::string,
            ImageColorSpace,
            std::less<>> &image_color_spaces,
        const std::map<
            std::string,
            ImageAlphaType,
            std::less<>> &image_alpha_types,
        const NodeGroupMap &node_groups,
        std::vector<BlenderSceneDiagnostic> &diagnostics,
        bool automatic_bump_from_displacement,
        bool true_displacement)
        : _material_name{std::move(material_name)},
          _image_ids{image_ids},
          _image_color_spaces{image_color_spaces},
          _image_alpha_types{image_alpha_types},
          _node_groups{node_groups},
          _diagnostics{diagnostics},
          _lowering_components{
              make_blender_node_lowering_components()},
          _automatic_bump_from_displacement{
              automatic_bump_from_displacement},
          _true_displacement{true_displacement} {
        load_tree_context(tree);
    }

    [[nodiscard]] ShaderGraph build() {
        // Cycles installs automatic bump as a SetNormal-like side effect
        // before closure setup, while true displacement is evaluated in a
        // separate mesh-update kernel. They intentionally remain distinct
        // roots so BOTH composes the two semantics without conflating them.
        lower_displacement_roots();

        auto *raw_volume_root =
            member(_context->tree, "volume_root");
        const auto volume_node =
            text(member(raw_volume_root, "node"));
        const auto volume_socket =
            text(member(raw_volume_root, "socket"));
        const auto has_volume_root =
            !volume_node.empty() && !volume_socket.empty();

        auto *root = member(_context->tree, "surface_root");
        const auto node = text(member(root, "node"));
        const auto socket = text(member(root, "socket"));
        if ((node.empty() || socket.empty()) && has_volume_root) {
            // Cycles leaves Output.Surface disconnected. Its volume boundary
            // behavior comes from SD_HAS_ONLY_VOLUME, not an invented BSDF in
            // the surface SVM stream. Preserve the absent closure explicitly.
            _graph.set_root(ShaderDomain::surface,
                            null_closure("Unconnected Volume Surface").ref);
        } else if (node.empty() || socket.empty()) {
            // A genuinely empty material surface is an opaque black path
            // terminator in the contract's legacy surface evaluator.
            const auto closure = _graph.add_node(
                compiler::node_type::diffuse_bsdf, "Unconnected Surface");
            static_cast<void>(_graph.set_input(
                closure,
                "Color",
                SocketValue::color(Vec3f{0.0f, 0.0f, 0.0f})));
            static_cast<void>(_graph.set_input(
                closure,
                "Roughness",
                SocketValue::floating(0.0f)));
            static_cast<void>(_graph.set_input(
                closure,
                "Normal",
                SocketValue::normal({0.0f, 0.0f, 0.0f})));
            _graph.set_root(
                ShaderDomain::surface,
                contract::OutputRef{
                    closure, "Closure"});
        } else {
            auto output = lower_output(
                node, socket, contract::SocketType::closure);
            _graph.set_root(
                ShaderDomain::surface, output.ref);
        }

        if (has_volume_root) {
            auto output = lower_output(
                volume_node,
                volume_socket,
                contract::SocketType::volume_closure);
            _graph.set_root(
                ShaderDomain::volume, output.ref);
        }
        return std::move(_graph);
    }
};

[[nodiscard]] ShaderGraph normalized_material_graph(
    yyjson_val *material,
    const std::map<std::string, ImageId, std::less<>> &image_ids,
    const std::map<
        std::string,
        ImageColorSpace,
        std::less<>> &image_color_spaces,
    const std::map<
        std::string,
        ImageAlphaType,
        std::less<>> &image_alpha_types,
    const std::map<
        std::string,
        yyjson_val *,
        std::less<>> &node_groups,
    std::vector<BlenderSceneDiagnostic> &diagnostics) {
    const auto material_name = text(member(material, "name"));
    auto *tree = member(material, "node_tree");
    if (tree == nullptr || yyjson_is_null(tree)) {
        return diffuse_graph({0.0f, 0.0f, 0.0f}, 0.0f);
    }
    const auto connected_root =
        [tree](const char *name) noexcept {
            auto *root = member(tree, name);
            return root != nullptr && !yyjson_is_null(root) &&
                   !text(member(root, "node")).empty() &&
                   !text(member(root, "socket")).empty();
        };
    const auto has_displacement =
        connected_root("displacement_root");
    const auto displacement_method = text(
        member(material, "displacement_method"), "BUMP");
    const auto automatic_bump =
        has_displacement &&
        (displacement_method == "BUMP" ||
         displacement_method == "BOTH");
    const auto true_displacement =
        has_displacement &&
        (displacement_method == "DISPLACEMENT" ||
         displacement_method == "BOTH");
    if (has_displacement &&
        !automatic_bump && !true_displacement) {
        diagnostics.emplace_back(BlenderSceneDiagnostic{
            .severity =
                BlenderSceneDiagnosticSeverity::error,
            .message =
                "shader '" + material_name +
                "' requests Blender displacement method '" +
                displacement_method +
                "', which is not a Cycles displacement policy"});
    }
    return BlenderGraphNormalizer{
        tree,
        material_name,
        image_ids,
        image_color_spaces,
        image_alpha_types,
        node_groups,
        diagnostics,
        automatic_bump,
        true_displacement}
        .build();
}

}// namespace psycles::adapter::blender::detail
