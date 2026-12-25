#include <psycles/compiler/graph/signal.h>

namespace psycles::compiler::graph {

std::optional<float> Signal::number() const noexcept {
    if (const auto *v = literal()) {
        if (const auto *f = std::get_if<float>(&v->value)) { return *f; }
    }
    return std::nullopt;
}

bool Signal::is(float value) const noexcept {
    const auto *v = literal();
    if (!v) { return false; }
    if (const auto *f = std::get_if<float>(&v->value)) { return *f == value; }
    if (const auto *rgb = std::get_if<Vec3f>(&v->value)) {
        return *rgb == Vec3f{value, value, value};
    }
    return false;
}

bool Signal::bind(scene::ShaderGraph &graph, scene::NodeId node, std::string input) const {
    if (const auto *v = literal()) { return graph.set_input(node, std::move(input), *v); }
    return graph.connect(output(), node, std::move(input));
}

} // namespace psycles::compiler::graph
