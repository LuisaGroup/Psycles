#include "cycles_svm_imported_word_fixture.h"
#include <psycles/compiler/graph/core_nodes.h>
#include "../src/compiler/graph/graph.h"

namespace {
void check_private_node_types() {
  using namespace psycles::compiler;
  using namespace psycles::compiler::svm;
  const auto registry = make_core_node_registry();
  for (const auto *type :
       {lowered_node::output, lowered_node::default_coordinates,
        lowered_node::mix_weights, lowered_node::weight_add,
        lowered_node::auto_convert, lowered_node::set_normal,
        lowered_node::vector_map_range}) {
    psycles::test_support::require(registry.find(type) == nullptr,
        "A compiler-generated node escaped into the authored graph schema");
  }
  psycles::test_support::require(registry.find(node_type::texture_coordinate) &&
                                    registry.find(node_type::math),
      "Authored coordinate and math nodes must remain available");
}

void check_conversion_identity() {
  using namespace psycles::compiler::svm;
  const auto make = [](GraphSocketType target) {
    auto node = make_graph_node(lowered_node::auto_convert);
    node->type = lowered_node::auto_convert;
    node->inputs.push_back({.name = "value_float", .type = GraphSocketType::floating});
    node->outputs.push_back({.name = "value", .type = target});
    return node;
  };
  auto point = make(GraphSocketType::point);
  auto color = make(GraphSocketType::color);
  auto same_point = make(GraphSocketType::point);
  psycles::test_support::require(point->equals(*same_point) && !point->equals(*color),
      "ConvertNode identity must include both Cycles socket types");
}
}

int main() {
  try {
    check_private_node_types();
    check_conversion_identity();
    psycles::test_support::check_imported_words("cycles_socket_types", 27);
    std::cout << "27 typed texture-input graphs match Cycles\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
