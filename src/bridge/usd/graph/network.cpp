#include <psycles/bridge/usd/graph/network.h>

#include <utility>

namespace psycles::adapter::usd::graph {

Node *Network::find_node(std::string_view node_name) noexcept {
    for (auto &node : nodes) {
        if (node.name == node_name) {
            return &node;
        }
    }
    return nullptr;
}

const Node *Network::find_node(
    std::string_view node_name) const noexcept {
    for (const auto &node : nodes) {
        if (node.name == node_name) {
            return &node;
        }
    }
    return nullptr;
}

Node &Network::add_node(
    std::string name,
    std::string shader_id) {
    nodes.push_back(Node{
        .name = std::move(name),
        .shader_id = std::move(shader_id),
        .inputs = {}});
    return nodes.back();
}

} // namespace psycles::adapter::usd::graph
