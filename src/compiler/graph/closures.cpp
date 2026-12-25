#include <psycles/compiler/graph/closures.h>

#include <psycles/compiler/graph/core_nodes.h>

#include <stdexcept>
#include <utility>

namespace psycles::compiler::graph {

using scene::OutputRef;
using scene::ShaderGraph;
using scene::SocketType;

namespace {

TypedOutput pair(ShaderGraph &graph, SocketType type, std::string label,
                 const char *surface, const char *volume) {
    if (type == SocketType::closure) {
        return {{graph.add_node(surface, std::move(label)), "Closure"}, type};
    }
    if (type == SocketType::volume_closure) {
        return {{graph.add_node(volume, std::move(label)), "Volume"}, type};
    }
    throw std::invalid_argument{"Expected a surface or volume closure socket"};
}

void connect_pair(ShaderGraph &graph, scene::NodeId node, OutputRef a, OutputRef b) {
    if (!graph.connect(std::move(a), node, "A") || !graph.connect(std::move(b), node, "B")) {
        throw std::invalid_argument{"Cannot connect closure branches"};
    }
}

} // namespace

TypedOutput make_mix(ShaderGraph &graph, SocketType type, std::string label) {
    return pair(graph, type, std::move(label), node_type::mix_closure, node_type::mix_volume);
}

TypedOutput make_add(ShaderGraph &graph, SocketType type, std::string label) {
    return pair(graph, type, std::move(label), node_type::add_closure, node_type::add_volume);
}

OutputRef mix(ShaderGraph &graph, OutputRef a, OutputRef b,
              const Signal &factor, std::string label) {
    auto output = make_mix(graph, SocketType::closure, std::move(label)).ref;
    connect_pair(graph, output.node, std::move(a), std::move(b));
    if (!factor.bind(graph, output.node, "Factor")) {
        throw std::invalid_argument{"Cannot connect closure factor"};
    }
    return output;
}

OutputRef add(ShaderGraph &graph, OutputRef a, OutputRef b, std::string label) {
    auto output = make_add(graph, SocketType::closure, std::move(label)).ref;
    connect_pair(graph, output.node, std::move(a), std::move(b));
    return output;
}

} // namespace psycles::compiler::graph
