/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "../graph/graph.h"

#include <psycles/compiler/svm/bytecode.h>
#include <psycles/compiler/svm/compiler.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace psycles::compiler::svm {

// Host graph compiler corresponding to Cycles 5.2.1 scene/SVMCompiler. Node
// emission stays on GraphNode::compile(SVMCompiler &), so virtual dispatch is
// resolved while constructing the bytecode and never reaches a device kernel.
class SVMCompiler {
protected:
  virtual void add_node_payload(GraphNode *node, ShaderNodeType type,
                                const void *payload,
                                std::size_t payload_size,
                                bool use_derivatives) = 0;
  virtual void add_node_data(const void *payload, std::size_t payload_size) = 0;
  virtual void add_bsdf_node_payload(const SVMNodeClosureBsdf &node,
                                     const void *payload,
                                     std::size_t payload_size) = 0;

public:
  virtual ~SVMCompiler() noexcept = default;

  virtual void fail(std::string diagnostic) = 0;
  [[nodiscard]] virtual SVMInputInt input_int(std::string_view name) = 0;
  [[nodiscard]] virtual SVMInputFloat input_float(std::string_view name) = 0;
  [[nodiscard]] virtual SVMInputFloat3 input_float3(std::string_view name) = 0;
  [[nodiscard]] SVMInputFloat3
  input_float3_from_offset(SVMStackOffset offset) const noexcept {
    return svm::input_float3(offset);
  }
  // Cycles SVMCompiler::stack_assign(ShaderInput *): unlike input_link(),
  // this materializes an unlinked socket default in the SVM stack. Texture
  // Mapping uses this transition because image coordinates are never encoded
  // as an immediate payload.
  [[nodiscard]] virtual SVMStackOffset input_stack(std::string_view name) = 0;
  [[nodiscard]] virtual SVMStackOffset input_link(std::string_view name) = 0;
  [[nodiscard]] virtual SVMStackOffset output(std::string_view name) = 0;
  [[nodiscard]] virtual SVMStackOffset stack_assign(GraphInput *input) = 0;
  [[nodiscard]] virtual SVMStackOffset stack_find_offset(GraphInput *input) = 0;
  virtual void stack_clear_offset(GraphInput *input,
                                  SVMStackOffset offset) = 0;
  virtual void stack_link(GraphInput *input, GraphOutput *output) = 0;
  [[nodiscard]] virtual std::uint32_t attribute(std::string_view name) = 0;
  [[nodiscard]] virtual std::uint32_t
  attribute(AttributeStandard standard) = 0;
  [[nodiscard]] std::uint32_t tangent_attribute(TangentAttribute tangent) {
    return tangent.layer.empty() ? attribute(tangent.standard())
                                 : attribute(tangent.name());
  }
  [[nodiscard]] virtual std::uint32_t
  attribute_standard(std::string_view name) = 0;
  [[nodiscard]] virtual std::uint8_t illuminant_slot(io::LinearLightSpace) = 0;
  [[nodiscard]] virtual std::int32_t image(
      std::uint64_t resource_id,
      ImageInterpolation interpolation,
      ImageExtension extension) = 0;
  [[nodiscard]] virtual std::int32_t
  image(NishitaImageBinding nishita) = 0;
  [[nodiscard]] virtual std::uint32_t ies(std::string_view content) = 0;
  [[nodiscard]] virtual std::uint32_t add_osl_script(compiler::osl::ScriptBinding binding) = 0;

  virtual void add_value_node(GraphNode *node, float value,
                              SVMStackOffset stack_offset) = 0;
  virtual void add_value_node(GraphNode *node, Vec3f value,
                              SVMStackOffset stack_offset) = 0;

  template<SvmPayload T>
  void add_node(GraphNode *node, ShaderNodeType type, const T &payload,
                bool use_derivatives = false) {
    add_node_payload(node, type, &payload, sizeof(T), use_derivatives);
  }

  template<SvmPayload T>
  void add_node_data(const T &payload) {
    add_node_data(static_cast<const void *>(&payload), sizeof(T));
  }

  void add_node_data_float(float value) {
    add_node_data(static_cast<const void *>(&value), sizeof(value));
  }

  [[nodiscard]] virtual std::size_t add_node(ShaderNodeType type) = 0;

  template<SvmPayload T>
  void add_bsdf_node(const SVMNodeClosureBsdf &node, const T &data) {
    add_bsdf_node_payload(node, &data, sizeof(data));
  }

  [[nodiscard]] virtual SVMStackOffset
  closure_mix_weight_offset() const noexcept = 0;
  [[nodiscard]] virtual SVMStackOffset
  get_bump_state_offset() const noexcept = 0;
  [[nodiscard]] virtual ShaderType output_type() const noexcept = 0;
  [[nodiscard]] virtual bool background() const noexcept = 0;
};

} // namespace psycles::compiler::svm
