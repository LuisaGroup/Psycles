#include "graph_lowering_component.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <tuple>
#include <utility>

namespace psycles::adapter::blender::detail {
namespace {

class ProceduralNodeLoweringComponent final
    : public BlenderNodeLoweringComponent {

public:
    [[nodiscard]] std::optional<TypedOutput> lower(
        BlenderNodeLoweringContext &context,
        const BlenderNodeLoweringRequest &request) const override {
        using contract::SocketType;
        [[maybe_unused]] const auto &node_name = request.node_name;
        [[maybe_unused]] const auto &socket = request.socket;
        [[maybe_unused]] const auto requested = request.requested;
        [[maybe_unused]] auto *node = request.node;
        [[maybe_unused]] const auto &type = request.type;
        [[maybe_unused]] const auto &finish = request.finish;
        if (type == "TEX_NOISE") {
            const auto id = context.graph().add_node(
                compiler::node_type::noise_texture,
                node_name);
            for (const auto &[target, source] : {
                     std::pair{"Vector", "Vector"},
                     std::pair{"W", "W"},
                     std::pair{"Scale", "Scale"},
                     std::pair{"Detail", "Detail"},
                     std::pair{"Roughness", "Roughness"},
                     std::pair{"Lacunarity", "Lacunarity"},
                     std::pair{"Offset", "Offset"},
                     std::pair{"Gain", "Gain"},
                     std::pair{"Distortion", "Distortion"}}) {
                const auto target_type =
                    std::string_view{target} == "Vector"
                        ? SocketType::vector
                        : SocketType::floating;
                if (target_type == SocketType::vector) {
                    bind_blender_texture_vector(
                        context,
                        id,
                        node,
                        context.default_generated_coordinates());
                } else {
                    static_cast<void>(context.bind(
                        id,
                        target,
                        node,
                        source,
                        target_type));
                }
            }
            const auto dimensions =
                context.node_property_text(
                    node, "noise_dimensions", "3D");
            static_cast<void>(context.graph().set_property(
                id,
                "Dimensions",
                SocketValue::unsigned_integer(
                    dimensions == "1D"
                        ? 1u
                        : dimensions == "2D"
                              ? 2u
                              : dimensions == "4D" ? 4u : 3u)));
            static_cast<void>(context.graph().set_property(
                id,
                "Normalize",
                SocketValue::boolean(context.node_property_bool(
                    node, "normalize"))));
            static_cast<void>(context.graph().set_property(
                id,
                "NoiseType",
                SocketValue::string(context.node_property_text(
                    node, "noise_type", "FBM"))));
            static_cast<void>(context.graph().set_property(
                id,
                "NeedsColor",
                SocketValue::boolean(socket == "Color")));
            return finish({
                .ref = {
                    .node = id,
                    .socket =
                        socket == "Color" ? "Color" : "Factor"},
                .type =
                    socket == "Color"
                        ? SocketType::color
                        : SocketType::floating});
        }
        if (type == "TEX_WHITE_NOISE") {
            const auto id = context.graph().add_node(
                compiler::node_type::white_noise_texture,
                node_name);
            static_cast<void>(context.bind(
                id,
                "Vector",
                node,
                "Vector",
                SocketType::vector));
            static_cast<void>(context.bind(
                id,
                "W",
                node,
                "W",
                SocketType::floating));
            const auto dimensions =
                context.node_property_text(
                    node, "noise_dimensions", "3D");
            static_cast<void>(context.graph().set_property(
                id,
                "Dimensions",
                SocketValue::unsigned_integer(
                    dimensions == "1D"
                        ? 1u
                        : dimensions == "2D"
                              ? 2u
                              : dimensions == "4D" ? 4u : 3u)));
            static_cast<void>(context.graph().set_property(
                id,
                "NeedsColor",
                SocketValue::boolean(socket == "Color")));
            return finish({
                .ref = {
                    .node = id,
                    .socket =
                        socket == "Color" ? "Color" : "Value"},
                .type =
                    socket == "Color"
                        ? SocketType::color
                        : SocketType::floating});
        }
        if (type == "TEX_CHECKER") {
            const auto id = context.graph().add_node(
                compiler::node_type::checker_texture,
                node_name);
            for (const auto &[target, source] : {
                     std::pair{"Vector", "Vector"},
                     std::pair{"Color1", "Color1"},
                     std::pair{"Color2", "Color2"},
                     std::pair{"Scale", "Scale"}}) {
                const auto target_view =
                    std::string_view{target};
                const auto target_type =
                    target_view == "Vector"
                        ? SocketType::vector
                        : target_view == "Color1" ||
                                  target_view == "Color2"
                              ? SocketType::color
                              : SocketType::floating;
                if (target_type == SocketType::vector) {
                    bind_blender_texture_vector(
                        context,
                        id,
                        node,
                        context.default_generated_coordinates());
                } else {
                    static_cast<void>(context.bind(
                        id,
                        target,
                        node,
                        source,
                        target_type));
                }
            }
            return finish({
                .ref = {
                    .node = id,
                    .socket =
                        socket == "Fac" ? "Factor" : "Color"},
                .type =
                    socket == "Fac"
                        ? SocketType::floating
                        : SocketType::color});
        }
        if (type == "TEX_BRICK") {
            const auto id = context.graph().add_node(
                compiler::node_type::brick_texture,
                node_name);
            for (const auto &[target, source] : {
                     std::pair{"Vector", "Vector"},
                     std::pair{"Color1", "Color1"},
                     std::pair{"Color2", "Color2"},
                     std::pair{"Mortar", "Mortar"},
                     std::pair{"Scale", "Scale"},
                     std::pair{"MortarSize", "Mortar Size"},
                     std::pair{"MortarSmooth", "Mortar Smooth"},
                     std::pair{"Bias", "Bias"},
                     std::pair{"BrickWidth", "Brick Width"},
                     std::pair{"RowHeight", "Row Height"}}) {
                const auto target_view =
                    std::string_view{target};
                const auto target_type =
                    target_view == "Vector"
                        ? SocketType::vector
                        : target_view == "Color1" ||
                                  target_view == "Color2" ||
                                  target_view == "Mortar"
                              ? SocketType::color
                              : SocketType::floating;
                if (target_type == SocketType::vector) {
                    bind_blender_texture_vector(
                        context,
                        id,
                        node,
                        context.default_generated_coordinates());
                } else {
                    static_cast<void>(context.bind(
                        id,
                        target,
                        node,
                        source,
                        target_type));
                }
            }
            static_cast<void>(context.graph().set_property(
                id,
                "OffsetAmount",
                SocketValue::floating(context.node_property_number(
                    node, "offset", 0.5f))));
            static_cast<void>(context.graph().set_property(
                id,
                "OffsetFrequency",
                SocketValue::unsigned_integer(
                    static_cast<std::uint64_t>(std::max(
                        context.node_property_number(
                            node, "offset_frequency", 2.0f),
                        0.0f)))));
            static_cast<void>(context.graph().set_property(
                id,
                "SquashAmount",
                SocketValue::floating(context.node_property_number(
                    node, "squash", 1.0f))));
            static_cast<void>(context.graph().set_property(
                id,
                "SquashFrequency",
                SocketValue::unsigned_integer(
                    static_cast<std::uint64_t>(std::max(
                        context.node_property_number(
                            node, "squash_frequency", 2.0f),
                        0.0f)))));
            return finish({
                .ref = {
                    .node = id,
                    .socket =
                        socket == "Fac" ? "Factor" : "Color"},
                .type =
                    socket == "Fac"
                        ? SocketType::floating
                        : SocketType::color});
        }
        if (type == "TEX_MAGIC") {
            const auto id = context.graph().add_node(
                compiler::node_type::magic_texture,
                node_name);
            bind_blender_texture_vector(
                context,
                id,
                node,
                context.default_generated_coordinates());
            for (const auto *name : {"Scale", "Distortion"}) {
                static_cast<void>(context.bind(
                    id,
                    name,
                    node,
                    name,
                    SocketType::floating));
            }
            const auto depth = static_cast<std::uint64_t>(
                std::clamp(
                    context.node_property_number(
                        node, "turbulence_depth", 2.0f),
                    0.0f,
                    10.0f));
            static_cast<void>(context.graph().set_property(
                id,
                "Depth",
                SocketValue::unsigned_integer(depth)));
            const auto factor =
                socket == "Fac" || socket == "Factor";
            static_cast<void>(context.graph().set_property(
                id,
                "NeedsColor",
                SocketValue::boolean(!factor)));
            return finish({
                .ref = {
                    .node = id,
                    .socket = factor ? "Factor" : "Color"},
                .type = factor
                            ? SocketType::floating
                            : SocketType::color});
        }
        if (type == "TEX_GRADIENT") {
            const auto id = context.graph().add_node(
                compiler::node_type::gradient_texture,
                node_name);
            bind_blender_texture_vector(
                context,
                id,
                node,
                context.default_generated_coordinates());
            static_cast<void>(context.graph().set_property(
                id,
                "GradientType",
                SocketValue::string(context.node_property_text(
                    node, "gradient_type", "LINEAR"))));
            const auto factor =
                socket == "Fac" || socket == "Factor";
            return finish({
                .ref = {
                    .node = id,
                    .socket = factor ? "Factor" : "Color"},
                .type = factor
                            ? SocketType::floating
                            : SocketType::color});
        }
        if (type == "TEX_GABOR") {
            static constexpr auto outputs = std::array{
                std::pair{std::string_view{"Value"},
                          SocketType::floating},
                std::pair{std::string_view{"Phase"},
                          SocketType::floating},
                std::pair{std::string_view{"Intensity"},
                          SocketType::floating}};
            const auto selected = std::ranges::find_if(
                outputs, [&](const auto &entry) noexcept {
                    return entry.first == socket;
                });
            if (selected == outputs.end()) {
                return std::nullopt;
            }
            const auto semantic =
                std::string{"gabor."} + std::string{selected->first};
            if (auto output = context.shared_output(node_name, semantic)) {
                return finish(*output);
            }

            const auto id = context.graph().add_node(
                compiler::node_type::gabor_texture,
                node_name);
            bind_blender_texture_vector(
                context,
                id,
                node,
                context.default_generated_coordinates());
            for (const auto &[name, input_type] : {
                     std::pair{"Scale", SocketType::floating},
                     std::pair{"Frequency", SocketType::floating},
                     std::pair{"Anisotropy", SocketType::floating},
                     std::pair{"Orientation 2D", SocketType::floating},
                     std::pair{"Orientation 3D", SocketType::vector}}) {
                static_cast<void>(context.bind(
                    id, name, node, name, input_type));
            }
            static_cast<void>(context.graph().set_property(
                id,
                "Type",
                SocketValue::string(context.node_property_text(
                    node, "gabor_type", "2D"))));
            for (const auto &[name, output_type] : outputs) {
                context.remember_shared_output(
                    node_name,
                    std::string{"gabor."} + std::string{name},
                    TypedOutput{.ref = {.node = id, .socket = std::string{name}},
                                .type = output_type});
            }
            const auto output = context.shared_output(node_name, semantic);
            if (!output) {
                std::abort();
            }
            return finish(*output);
        }
        if (type == "RADIAL_TILING" || type == "ShaderNodeRadialTiling") {
            static constexpr auto outputs = std::array{
                std::pair{std::string_view{"Segment Coordinates"},
                          SocketType::vector},
                std::pair{std::string_view{"Segment ID"},
                          SocketType::floating},
                std::pair{std::string_view{"Segment Width"},
                          SocketType::floating},
                std::pair{std::string_view{"Segment Rotation"},
                          SocketType::floating}};
            const auto selected = std::ranges::find_if(
                outputs, [&](const auto &entry) noexcept {
                    return entry.first == socket;
                });
            if (selected == outputs.end()) {
                return std::nullopt;
            }
            const auto semantic =
                std::string{"radial_tiling."} + std::string{selected->first};
            if (auto output = context.shared_output(node_name, semantic)) {
                return finish(*output);
            }

            const auto id = context.graph().add_node(
                compiler::node_type::radial_tiling,
                node_name);
            for (const auto &[name, input_type] : {
                     std::pair{"Vector", SocketType::vector},
                     std::pair{"Sides", SocketType::floating},
                     std::pair{"Roundness", SocketType::floating}}) {
                static_cast<void>(context.bind(
                    id, name, node, name, input_type));
            }
            static_cast<void>(context.graph().set_property(
                id,
                "Normalize",
                SocketValue::boolean(context.node_property_bool(
                    node, "normalize"))));
            for (const auto &[name, output_type] : outputs) {
                context.remember_shared_output(
                    node_name,
                    std::string{"radial_tiling."} + std::string{name},
                    TypedOutput{.ref = {.node = id, .socket = std::string{name}},
                                .type = output_type});
            }
            const auto output = context.shared_output(node_name, semantic);
            if (!output) {
                std::abort();
            }
            return finish(*output);
        }
        if (type == "TEX_VORONOI") {
            static constexpr auto outputs = std::array{
                std::pair{std::string_view{"Distance"},
                          SocketType::floating},
                std::pair{std::string_view{"Color"}, SocketType::color},
                std::pair{std::string_view{"Position"}, SocketType::vector},
                std::pair{std::string_view{"W"}, SocketType::floating},
                std::pair{std::string_view{"Radius"},
                          SocketType::floating}};
            const auto selected = std::ranges::find_if(
                outputs, [&](const auto &entry) noexcept {
                    return entry.first == socket;
                });
            if (selected == outputs.end()) {
                return std::nullopt;
            }
            const auto semantic =
                std::string{"voronoi."} + std::string{selected->first};
            if (auto output = context.shared_output(node_name, semantic)) {
                return finish(*output);
            }

            const auto id = context.graph().add_node(
                compiler::node_type::voronoi_texture,
                node_name);
            bind_blender_texture_vector(
                context,
                id,
                node,
                context.default_generated_coordinates());
            for (const auto *name : {
                     "W",
                     "Scale",
                     "Detail",
                     "Roughness",
                     "Lacunarity",
                     "Smoothness",
                     "Exponent",
                     "Randomness"}) {
                static_cast<void>(context.bind(
                    id,
                    name,
                    node,
                    name,
                    SocketType::floating));
            }
            const auto dimensions =
                context.node_property_text(
                    node, "voronoi_dimensions", "3D");
            static_cast<void>(context.graph().set_property(
                id,
                "Dimensions",
                SocketValue::unsigned_integer(
                    dimensions == "1D"
                        ? 1u
                        : dimensions == "2D"
                              ? 2u
                              : dimensions == "4D" ? 4u : 3u)));
            static_cast<void>(context.graph().set_property(
                id,
                "Feature",
                SocketValue::string(context.node_property_text(
                    node, "feature", "F1"))));
            static_cast<void>(context.graph().set_property(
                id,
                "DistanceMetric",
                SocketValue::string(context.node_property_text(
                    node, "distance", "EUCLIDEAN"))));
            static_cast<void>(context.graph().set_property(
                id,
                "Normalize",
                SocketValue::boolean(context.node_property_bool(
                    node, "normalize"))));
            for (const auto &[name, output_type] : outputs) {
                context.remember_shared_output(
                    node_name,
                    std::string{"voronoi."} + std::string{name},
                    TypedOutput{.ref = {.node = id, .socket = std::string{name}},
                                .type = output_type});
            }
            const auto output = context.shared_output(node_name, semantic);
            if (!output) {
                std::abort();
            }
            return finish(*output);
        }
        if (type == "TEX_WAVE") {
            const auto id = context.graph().add_node(
                compiler::node_type::wave_texture,
                node_name);
            bind_blender_texture_vector(
                context,
                id,
                node,
                context.default_generated_coordinates());
            for (const auto &[target, source] : {
                     std::pair{"Scale", "Scale"},
                     std::pair{"Distortion", "Distortion"},
                     std::pair{"Detail", "Detail"},
                     std::pair{"DetailScale", "Detail Scale"},
                     std::pair{"DetailRoughness", "Detail Roughness"},
                     std::pair{"PhaseOffset", "Phase Offset"}}) {
                static_cast<void>(context.bind(
                    id,
                    target,
                    node,
                    source,
                    SocketType::floating));
            }
            for (const auto &[target, source, fallback] : {
                     std::tuple{"WaveType", "wave_type", "BANDS"},
                     std::tuple{
                         "BandsDirection", "bands_direction", "X"},
                     std::tuple{
                         "RingsDirection", "rings_direction", "X"},
                     std::tuple{"Profile", "wave_profile", "SIN"}}) {
                static_cast<void>(context.graph().set_property(
                    id,
                    target,
                    SocketValue::string(context.node_property_text(
                        node, source, fallback))));
            }
            const auto factor = socket == "Fac" || socket == "Factor";
            static_cast<void>(context.graph().set_property(
                id,
                "NeedsColor",
                SocketValue::boolean(!factor)));
            return finish({
                .ref = {
                    .node = id,
                    .socket = factor ? "Factor" : "Color"},
                .type = factor
                            ? SocketType::floating
                            : SocketType::color});
        }
        if (type == "VERTEX_COLOR") {
            const auto id = context.graph().add_node(
                compiler::node_type::vertex_color,
                node_name);
            const auto layer_name = context.node_property_text(
                node, "layer_name");
            static_cast<void>(context.graph().set_property(
                id,
                "Layer Name",
                SocketValue::string(layer_name)));
            static_cast<void>(context.graph().set_property(
                id,
                "AttributeId",
                SocketValue::unsigned_integer(
                    contract::attribute_id(layer_name))));
            return finish({
                .ref = {
                    .node = id,
                    .socket =
                        socket == "Alpha" ? "Alpha" : "Color"},
                .type =
                    socket == "Alpha"
                        ? SocketType::floating
                        : SocketType::color});
        }
        if (type == "ATTRIBUTE" &&
            context.node_property_text(
                node, "attribute_type", "GEOMETRY") ==
                "GEOMETRY") {
            const auto name = context.node_property_text(
                node, "attribute_name");
            if (socket == "Color" || socket == "Vector" ||
                 socket == "Fac" || socket == "Factor" ||
                 socket == "Alpha") {
                const auto id = context.graph().add_node(
                    compiler::node_type::attribute,
                    node_name);
                static_cast<void>(context.graph().set_property(
                    id,
                    "Attribute",
                    SocketValue::string(name)));
                static_cast<void>(context.graph().set_property(
                    id,
                    "AttributeId",
                    SocketValue::unsigned_integer(
                        contract::attribute_id(name))));
                return finish({
                    .ref = {
                        .node = id,
                        .socket =
                            socket == "Factor" ? "Fac" : socket},
                    .type =
                        socket == "Color"
                            ? SocketType::color
                            : socket == "Vector"
                                  ? SocketType::vector
                                  : SocketType::floating});
            }
        }
        if (type == "SEPARATE_COLOR") {
            const auto id = context.graph().add_node(
                compiler::node_type::separate_color,
                node_name);
            static_cast<void>(context.bind(
                id, "Color", node, "Color", SocketType::color));
            static_cast<void>(context.graph().set_property(
                id,
                "Mode",
                SocketValue::string(context.node_property_text(
                    node, "mode", "RGB"))));
            const auto output =
                socket == "Red"
                    ? "R"
                    : socket == "Green" ? "G" : "B";
            return finish({
                .ref = {.node = id, .socket = output},
                .type = SocketType::floating});
        }
        if (type == "SEPXYZ") {
            const auto id = context.graph().add_node(
                compiler::node_type::separate_xyz,
                node_name);
            static_cast<void>(context.bind(
                id,
                "Vector",
                node,
                "Vector",
                SocketType::color));
            return finish({
                .ref = {.node = id, .socket = std::string{socket}},
                .type = SocketType::floating});
        }
        if (type == "SEPRGB" || type == "SEPHSV") {
            const auto id = context.graph().add_node(
                compiler::node_type::separate_color,
                node_name);
            const auto input_name =
                type == "SEPRGB"
                    ? "Image"
                    : "Color";
            static_cast<void>(context.bind(
                id,
                "Color",
                node,
                input_name,
                SocketType::color));
            static_cast<void>(context.graph().set_property(
                id,
                "Mode",
                SocketValue::string(
                    type == "SEPHSV" ? "HSV" : "RGB")));
            const auto output =
                socket == "R" || socket == "H"
                    ? "R"
                    : socket == "G" || socket == "S"
                          ? "G"
                          : "B";
            return finish({
                .ref = {.node = id, .socket = output},
                .type = SocketType::floating});
        }
        if (type == "COMBINE_COLOR") {
            const auto mode =
                context.node_property_text(node, "mode", "RGB");
            const auto id = context.graph().add_node(
                compiler::node_type::combine_color,
                node_name);
            static_cast<void>(context.bind(
                id, "R", node, "Red", SocketType::floating));
            static_cast<void>(context.bind(
                id, "G", node, "Green", SocketType::floating));
            static_cast<void>(context.bind(
                id, "B", node, "Blue", SocketType::floating));
            static_cast<void>(context.graph().set_property(
                id,
                "Mode",
                SocketValue::string(mode)));
            return finish({
                .ref = {.node = id, .socket = "Color"},
                .type = SocketType::color});
        }
        if (type == "COMBXYZ") {
            const auto id = context.graph().add_node(
                compiler::node_type::combine_xyz,
                node_name);
            for (const auto *component : {"X", "Y", "Z"}) {
                static_cast<void>(context.bind(
                    id,
                    component,
                    node,
                    component,
                    SocketType::floating));
            }
            return finish({
                .ref = {.node = id, .socket = "Vector"},
                .type = SocketType::vector});
        }
        if (type == "COMBRGB" || type == "COMBHSV") {
            const auto id = context.graph().add_node(
                compiler::node_type::combine_color,
                node_name);
            const auto first =
                type == "COMBRGB"
                    ? "R"
                    : "H";
            const auto second =
                type == "COMBRGB"
                    ? "G"
                    : "S";
            const auto third =
                type == "COMBRGB"
                    ? "B"
                    : "V";
            static_cast<void>(context.bind(
                id,
                "R",
                node,
                first,
                SocketType::floating));
            static_cast<void>(context.bind(
                id,
                "G",
                node,
                second,
                SocketType::floating));
            static_cast<void>(context.bind(
                id,
                "B",
                node,
                third,
                SocketType::floating));
            static_cast<void>(context.graph().set_property(
                id,
                "Mode",
                SocketValue::string(
                    type == "COMBHSV" ? "HSV" : "RGB")));
            TypedOutput result{
                .ref = {.node = id, .socket = "Color"},
                .type = SocketType::color};
            return finish(result);
        }
        if (type == "TEX_SKY") {
            const auto sky_type = context.node_property_text(
                node, "sky_type", "NISHITA");
            if (sky_type == "HOSEK_WILKIE" || sky_type == "PREETHAM") {
                const auto id = context.graph().add_node(
                    sky_type == "PREETHAM" ? compiler::node_type::preetham_sky
                                           : compiler::node_type::hosek_wilkie_sky,
                    node_name);
                bind_blender_texture_vector(
                    context,
                    id,
                    node,
                    context.default_generated_coordinates());
                const auto sun_direction = float3(
                    member(
                        member(node, "properties"),
                        "sun_direction"),
                    {0.0f, 0.0f, 1.0f});
                for (const auto &[property, value] : {
                         std::pair{
                             "SunDirectionX", sun_direction.x},
                         std::pair{
                             "SunDirectionY", sun_direction.y},
                         std::pair{
                             "SunDirectionZ", sun_direction.z},
                         std::pair{
                             "Turbidity",
                             context.node_property_number(
                                 node, "turbidity", 2.2f)},
                         std::pair{
                             "GroundAlbedo",
                             context.node_property_number(
                                 node, "ground_albedo", 0.3f)}}) {
                    static_cast<void>(context.graph().set_property(
                        id,
                        property,
                        SocketValue::floating(value)));
                }
                return finish({
                    .ref = {.node = id, .socket = "Color"},
                    .type = SocketType::color});
            }
            const auto id = context.graph().add_node(
                compiler::node_type::nishita_sky,
                node_name);
            bind_blender_texture_vector(
                context,
                id,
                node,
                context.default_generated_coordinates());
            constexpr auto pi = 3.14159265358979323846f;
            constexpr auto two_pi = 2.0f * pi;
            auto elevation = std::fmod(
                context.node_property_number(
                    node, "sun_elevation", 0.7853982f),
                two_pi);
            auto rotation = context.node_property_number(
                node, "sun_rotation", 0.0f);
            if (std::abs(elevation) >= pi) {
                elevation -= std::copysign(two_pi, elevation);
            }
            if (elevation >= pi * 0.5f ||
                elevation <= -pi * 0.5f) {
                elevation =
                    std::copysign(pi, elevation) - elevation;
                rotation += pi;
            }
            rotation = std::fmod(rotation, two_pi);
            if (rotation < 0.0f) {
                rotation += two_pi;
            }
            rotation = two_pi - rotation;
            static_cast<void>(context.graph().set_input(
                id,
                "SunElevation",
                SocketValue::floating(elevation)));
            static_cast<void>(context.graph().set_input(
                id,
                "SunRotation",
                SocketValue::floating(rotation)));
            const auto sun_disc = context.node_property_bool(
                node, "sun_disc", true);
            const auto authored_sun_size =
                context.node_property_number(
                    node, "sun_size", 0.00918043f);
            static_cast<void>(context.graph().set_property(
                id,
                "SkyType",
                SocketValue::string(
                    sky_type == "MULTIPLE_SCATTERING"
                        ? "MULTIPLE_SCATTERING"
                        : "SINGLE_SCATTERING")));
            static_cast<void>(context.graph().set_property(
                id,
                "SunDisc",
                SocketValue::boolean(sun_disc)));
            static_cast<void>(context.graph().set_property(
                id,
                "AuthoredSunSize",
                SocketValue::floating(authored_sun_size)));
            static_cast<void>(context.graph().set_input(
                id,
                "SunSize",
                SocketValue::floating(
                    sun_disc ? authored_sun_size : -1.0f)));
            for (const auto &[target, property_name, fallback] : {
                     std::tuple{
                         "SunIntensity",
                         "sun_intensity",
                         1.0f},
                     std::tuple{
                         "Altitude", "altitude", 0.0f},
                     std::tuple{
                         "AirDensity", "air_density", 1.0f},
                     std::tuple{
                         "DustDensity",
                         "aerosol_density",
                         context.node_property_number(
                             node,
                             "dust_density",
                             1.0f)},
                     std::tuple{
                         "OzoneDensity",
                         "ozone_density",
                         1.0f}}) {
                static_cast<void>(context.graph().set_input(
                    id,
                    target,
                    SocketValue::floating(
                        context.node_property_number(
                            node,
                            property_name,
                            fallback))));
            }
            return finish({
                .ref = {.node = id, .socket = "Color"},
                .type = SocketType::color});
        }
        return std::nullopt;
    }
};

}// namespace

std::unique_ptr<BlenderNodeLoweringComponent>
make_blender_procedural_lowering_component() {
    return std::make_unique<ProceduralNodeLoweringComponent>();
}

}// namespace psycles::adapter::blender::detail
