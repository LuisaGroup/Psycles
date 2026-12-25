#pragma once

#include <psycles/scene/shader_graph.h>

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace psycles::scene {

// Serialized node metadata lists dynamic sockets in declaration order.
// Both validation and graph lowering use the same spelling for each type.
struct DynamicSocket {
    std::string name;
    SocketType type;
    bool operator==(const DynamicSocket &) const = default;
};

[[nodiscard]] std::string encode_dynamic_sockets(std::span<const DynamicSocket> sockets);
[[nodiscard]] std::vector<DynamicSocket> parse_dynamic_sockets(std::string_view spec);
[[nodiscard]] std::optional<SocketType> dynamic_socket_type(
    std::string_view spec, std::string_view name) noexcept;

} // namespace psycles::scene
