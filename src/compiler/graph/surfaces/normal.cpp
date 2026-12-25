#include <psycles/compiler/graph/surfaces/normal.h>

#include <psycles/compiler/graph/core_nodes.h>

#include <utility>

namespace psycles::compiler::surfaces {

using scene::OutputRef;
using scene::SocketValue;

OutputRef reorient_normal(graph::ValueBuilder &ops, OutputRef base, OutputRef grain) {
    // Reoriented normal mapping. Rotate the detail vector from +Z
    // onto the primary normal. Multiply through by (1 + base.z)
    // before normalizing to avoid a division at grazing angles.
    const auto axis = ops.vector_math("base_axis", "ADD", base, {},
                                      std::nullopt, {0.f, 0.f, 1.f});
    const auto reflected = ops.vector_math("detail_axis", "MULTIPLY", grain, {},
                                           std::nullopt, {-1.f, -1.f, 1.f});
    auto dot = ops.vector_math("axis_dot", "DOT_PRODUCT", axis, {}, reflected, {});
    dot.socket = "Value";
    auto z = ops.vector_math("axis_z", "DOT_PRODUCT", axis, {},
                             std::nullopt, {0.f, 0.f, 1.f});
    z.socket = "Value";
    const auto a = ops.vector_math("project", "SCALE", axis, {}, std::nullopt,
                                   {}, std::nullopt, {}, dot);
    const auto b = ops.vector_math("tangent", "SCALE", reflected, {}, std::nullopt,
                                   {}, std::nullopt, {}, z);
    const auto rotated = ops.vector_math("reorient", "SUBTRACT", a, {}, b, {});
    return ops.vector_math("combined_normal", "NORMALIZE", rotated, {},
                                     std::nullopt, {});
}

OutputRef tangent_normal(scene::ShaderGraph &graph, std::string label, OutputRef encoded,
                         bool flip_v, std::string attribute) {
    const auto map = graph.add_node(node_type::normal_map, std::move(label));
    static_cast<void>(graph.set_property(
        map, "Convention", SocketValue::string(flip_v ? "DIRECTX" : "OPENGL")));
    static_cast<void>(graph.set_property(map, "Space", SocketValue::string("TANGENT")));
    static_cast<void>(graph.set_property(map, "Base", SocketValue::string("ORIGINAL")));
    if (!attribute.empty()) {
        static_cast<void>(graph.set_property(
            map, "Attribute", SocketValue::string(std::move(attribute))));
    }
    static_cast<void>(graph.connect(std::move(encoded), map, "Color"));
    return {map, "Normal"};
}

} // namespace psycles::compiler::surfaces
