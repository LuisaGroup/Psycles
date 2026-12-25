#include <psycles/scene/dynamic_sockets.h>

namespace psycles::scene {

namespace {

struct SocketToken {
    SocketType type;
    std::string_view text;
};

constexpr SocketToken tokens[] = {
    {SocketType::floating, "float"},
    {SocketType::integer, "int"},
    {SocketType::boolean, "bool"},
    {SocketType::unsigned_integer, "uint"},
    {SocketType::float2, "float2"},
    {SocketType::float3, "float3"},
    {SocketType::color, "color"},
    {SocketType::spectrum, "spectrum"},
    {SocketType::vector, "vector"},
    {SocketType::point, "point"},
    {SocketType::normal, "normal"},
    {SocketType::transform, "transform"},
    {SocketType::string, "string"},
    {SocketType::closure, "closure"},
    {SocketType::volume_closure, "volume_closure"},
};

[[nodiscard]] std::optional<SocketType> decode_type(std::string_view text) noexcept {
    for (const auto &token : tokens) {
        if (token.text == text) return token.type;
    }
    return std::nullopt;
}

template<typename Visitor>
void visit_sockets(std::string_view spec, Visitor visit) {
    while (!spec.empty()) {
        const auto end = spec.find(';');
        const auto entry = spec.substr(0, end);
        const auto equals = entry.find('=');
        if (equals != std::string_view::npos &&
            !visit(entry.substr(0, equals), entry.substr(equals + 1))) {
            return;
        }
        if (end == std::string_view::npos) return;
        spec.remove_prefix(end + 1);
    }
}

} // namespace

std::string encode_dynamic_sockets(std::span<const DynamicSocket> sockets) {
    std::string spec;
    for (const auto &socket : sockets) {
        for (const auto &token : tokens) {
            if (token.type != socket.type) continue;
            if (!spec.empty()) spec += ';';
            spec += socket.name;
            spec += '=';
            spec += token.text;
            break;
        }
    }
    return spec;
}

std::vector<DynamicSocket> parse_dynamic_sockets(std::string_view spec) {
    std::vector<DynamicSocket> result;
    visit_sockets(spec, [&](std::string_view name, std::string_view token) {
        if (const auto type = decode_type(token)) {
            result.push_back({std::string{name}, *type});
        }
        return true;
    });
    return result;
}

std::optional<SocketType> dynamic_socket_type(
    std::string_view spec, std::string_view name) noexcept {
    std::optional<SocketType> result;
    visit_sockets(spec, [&](std::string_view key, std::string_view token) {
        if (key != name) return true;
        result = decode_type(token);
        return false;
    });
    return result;
}

} // namespace psycles::scene
