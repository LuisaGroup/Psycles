#include "context.h"

#include <psycles/compiler/graph/osl/script.h>

namespace psycles::adapter::usd::graph::detail {

[[nodiscard]] SocketType BuildContext::osl_output_type(
    const Node &node,
    std::string_view out_name) const noexcept {
    if (const auto *it = find_any_input(node, {"outputTypes", "OutputTypes"});
        it != nullptr && it->value) {
        const auto spec = value_as_string(*it->value).value_or("");
        if (const auto type = scene::dynamic_socket_type(spec, out_name)) return *type;
    }
    return SocketType::color;
}

[[nodiscard]] std::optional<NodeId> BuildContext::add_osl_script_node(
    const Node &node,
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

    const compiler::osl::ScriptNode script{
        .name = script_name,
        .bytecode = bytecode,
        .inputs = scene::parse_dynamic_sockets(in_types),
        .outputs = scene::parse_dynamic_sockets(out_types),
        .strings = compiler::osl::parse_string_parameters(str_params)};
    const auto osl = script.add_to(graph, node.name);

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

} // namespace psycles::adapter::usd::graph::detail
