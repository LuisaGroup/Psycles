#pragma once

#include "../graph.h"
#include "analysis.h"

#include <cstdint>
#include <string_view>
#include <vector>

namespace psycles::compiler::osl {

void project_sockets(const scene::ShaderNode &source,
                     std::vector<svm::GraphInput> &inputs,
                     std::vector<svm::GraphOutput> &outputs);

class ScriptGraphNode final : public svm::GraphNode {
  // Graph feature discovery precedes expansion. Analyze the original bytecode
  // at construction so attributes, slot planning and SVM emission agree.
  const ScriptAnalysis _analysis;
  [[nodiscard]] const svm::GraphOutput *closure_output() const noexcept;
  [[nodiscard]] const ClosureAnalysis &closures() const noexcept;

public:
  explicit ScriptGraphNode(const svm::GraphProperties &properties);

  void expand(svm::LoweredGraph &graph) override;
  [[nodiscard]] bool equals(const svm::GraphNode &other) const noexcept override;
  [[nodiscard]] svm::ShaderNodeType shader_node_type() const noexcept override;
  [[nodiscard]] bool has_spatial_varying() const noexcept override;
  [[nodiscard]] bool has_volume_spatial_varying() const noexcept override;
  [[nodiscard]] bool has_attribute_dependency() const noexcept override;
  [[nodiscard]] bool has_volume_support() const noexcept override;
  [[nodiscard]] bool has_surface_transparent() const noexcept override;
  [[nodiscard]] bool has_surface_emission() const noexcept override;
  [[nodiscard]] svm::ClosureBudget closure_budget() const noexcept override;
  [[nodiscard]] svm::ClosureUsage get_surface_closure_usage() const noexcept override;
  [[nodiscard]] std::uint32_t get_feature() const noexcept override;
  [[nodiscard]] std::uint32_t closure_features(svm::ShaderType entry) const noexcept override;
  void attributes(const svm::GraphAttributeContext &context,
                  svm::AttributeRequestSet &requests) const override;
  void compile(svm::SVMCompiler &compiler) override;
};

} // namespace psycles::compiler::osl
