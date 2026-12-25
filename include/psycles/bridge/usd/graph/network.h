#pragma once

#include <psycles/core/math.h>

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace psycles::adapter::usd::graph {

struct Asset {
    std::string path;
};

using Value = std::variant<
    float,
    double,
    std::int64_t,
    bool,
    Vec2f,
    Vec3f,
    std::string,
    Asset,
    Vec4f>;

struct Connection {
    std::string node;
    std::string output;
};

struct Input {
    std::optional<Value> value;
    std::optional<Connection> connection;
};

struct Node {
    std::string name;
    std::string shader_id;
    std::map<std::string, Input, std::less<>> inputs;
};

struct Network {
    std::string material_name{"UsdMaterial"};
    std::optional<Connection> surface_output;
    std::optional<Connection> volume_output;
    std::optional<Connection> displacement_output;
    std::map<std::string, Input, std::less<>> material_inputs;
    std::vector<Node> nodes;

    [[nodiscard]] Node *find_node(std::string_view node_name) noexcept;
    [[nodiscard]] const Node *find_node(
        std::string_view node_name) const noexcept;
    Node &add_node(std::string name, std::string shader_id);
};

} // namespace psycles::adapter::usd::graph
