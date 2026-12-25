#pragma once

#include <psycles/scene/shader_graph.h>

#include <optional>
#include <string>
#include <utility>
#include <variant>

namespace psycles::compiler::graph {

// A literal or an already built upstream output. This never holds a pointer
// into the node vector, which can reallocate as an adapter visits its inputs.
class Signal {
    std::variant<scene::SocketValue, scene::OutputRef> source;

public:
    Signal(scene::SocketValue value) : source{std::move(value)} {}
    Signal(float value) : Signal{scene::SocketValue::floating(value)} {}
    Signal(Vec3f value) : Signal{scene::SocketValue::color(value)} {}
    Signal(scene::OutputRef ref) : source{std::move(ref)} {}
    Signal(scene::NodeId node, std::string socket)
        : Signal{scene::OutputRef{node, std::move(socket)}} {}

    [[nodiscard]] const scene::SocketValue *literal() const noexcept {
        return std::get_if<scene::SocketValue>(&source);
    }
    [[nodiscard]] const scene::OutputRef &output() const {
        return std::get<scene::OutputRef>(source);
    }
    [[nodiscard]] std::optional<float> number() const noexcept;
    [[nodiscard]] bool is(float value) const noexcept;
    [[nodiscard]] bool bind(
        scene::ShaderGraph &graph, scene::NodeId destination, std::string input) const;
};

} // namespace psycles::compiler::graph
