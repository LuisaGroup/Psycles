#pragma once

#include <psycles/scene/dynamic_sockets.h>

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace psycles::compiler::osl {

using StringParameters = std::vector<std::pair<std::string, std::string>>;

[[nodiscard]] StringParameters parse_string_parameters(std::string_view encoded);

// A script contributes one graph node. The adapter supplies the declared
// interface. Edges and literal socket values use the ordinary ShaderGraph API.
struct ScriptNode {
    std::string name;
    std::string bytecode;
    std::vector<scene::DynamicSocket> inputs;
    std::vector<scene::DynamicSocket> outputs;
    StringParameters strings;

    [[nodiscard]] scene::NodeId add_to(scene::ShaderGraph &graph, std::string label) const;
};

[[nodiscard]] scene::NodeSchema script_schema();

} // namespace psycles::compiler::osl
