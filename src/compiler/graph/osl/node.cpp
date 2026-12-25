#include "node.h"

#include "../properties.h"
#include "../../osl/closures.h"

#include <psycles/compiler/svm/compiler.h>
#include <psycles/scene/dynamic_sockets.h>

#include <algorithm>
#include <optional>
#include <utility>

namespace psycles::compiler::osl {
using namespace compiler::svm;

ScriptGraphNode::ScriptGraphNode(const GraphProperties &source)
    : _analysis{analyze_script(string_property(source, "Bytecode").value_or(""))},
      _has_closure_output{boolean_property(source, "HasClosureOutput").value_or(false)} {}

ShaderNodeType ScriptGraphNode::shader_node_type() const noexcept {
  return NODE_OSL_SCRIPT;
}

bool ScriptGraphNode::has_spatial_varying() const noexcept { return true; }

bool ScriptGraphNode::has_volume_spatial_varying() const noexcept {
  // A pure expression over literals and fixed parameters has constant
  // coefficients along the ray. Leave unproven inputs on the tracking path.
  return !_analysis.uniform_expression ||
         std::any_of(inputs.begin(), inputs.end(),
                     [](const GraphInput &input) { return input.link != nullptr; });
}

bool ScriptGraphNode::has_attribute_dependency() const noexcept {
  return _analysis.has_getattribute || !_analysis.attribute_names.empty() ||
         _analysis.needs_uv;
}

bool ScriptGraphNode::has_volume_support() const noexcept {
  // Both volume-only sockets and generic emission may reach a volume root.
  return _has_closure_output;
}

bool ScriptGraphNode::has_surface_transparent() const noexcept {
  return _has_closure_output && _analysis.has_bytecode &&
         (_analysis.has_transparent || _analysis.closure_calls == 0u);
}

bool ScriptGraphNode::has_surface_emission() const noexcept {
  return _has_closure_output && _analysis.has_bytecode &&
         (_analysis.has_emission || _analysis.closure_calls == 0u);
}

ClosureBudget ScriptGraphNode::closure_budget() const noexcept {
  if (!_has_closure_output) { return {}; }
  if (_analysis.has_medium) {
    // OSL absorption and emission update coefficients without allocating.
    const auto phases = _analysis.has_loop && _analysis.volume_phases != 0u
                            ? max_closures : std::min(_analysis.volume_phases, max_closures);
    return ClosureBudget::volume(phases);
  }
  const auto slots = _analysis.has_loop || _analysis.closure_calls == 0u
                         ? max_closures : std::min(_analysis.closure_slots, max_closures);
  return {.total = slots, .surface = slots};
}

ClosureUsage ScriptGraphNode::get_surface_closure_usage() const noexcept {
  if (!_has_closure_output) { return ClosureUsage::none(); }
  ClosureUsage usage{};
  usage.principled_mask = 0u;
  return usage;
}

std::uint32_t ScriptGraphNode::get_feature() const noexcept {
  return (_has_closure_output ? kernel_feature_node_emission : 0u) |
         (_analysis.has_trace ? kernel_feature_node_raytrace : 0u);
}

std::uint32_t ScriptGraphNode::closure_features(ShaderType entry) const noexcept {
  return get_feature() | (entry == SHADER_TYPE_VOLUME ? kernel_feature_node_volume
                                                     : kernel_feature_node_bsdf);
}

void ScriptGraphNode::attributes(const GraphAttributeContext &context,
                                 AttributeRequestSet &requests) const {
  for (const auto &attr : _analysis.attribute_names) {
    requests.add_standard(attr);
  }
  if (_analysis.needs_uv) { requests.add(ATTR_STD_UV); }
  if (_analysis.needs_generated) { requests.add(ATTR_STD_GENERATED); }
  GraphNode::attributes(context, requests);
}

void project_sockets(const scene::ShaderNode &source,
                     std::vector<GraphInput> &inputs,
                     std::vector<GraphOutput> &outputs) {
  const auto sockets = [&](std::string_view name) {
    const auto spec = string_property(source.properties, name);
    return spec ? scene::parse_dynamic_sockets(*spec) : std::vector<scene::DynamicSocket>{};
  };
  const auto dyn_inputs = sockets("InputTypes");
  inputs.reserve(dyn_inputs.size() + 2u);
  for (const auto &[sock_name, sock_type] : dyn_inputs) {
    const auto gtype = graph_socket_type(sock_type);
    if (!gtype) {
      continue;
    }
    const auto binding = source.inputs.find(sock_name);
    auto value = binding == source.inputs.end() ? std::nullopt
                                                : binding->second.value;
    inputs.emplace_back(GraphInput{
        .name = sock_name,
        .type = *gtype,
        .flags = graph_socket_none,
        .value = std::move(value),
    });
  }
  bool has_closure_out = boolean_property(source.properties, "HasClosureOutput").value_or(false);
  const auto dyn_outputs = sockets("OutputTypes");
  outputs.reserve(dyn_outputs.size());
  for (const auto &[sock_name, sock_type] : dyn_outputs) {
    const auto gtype = graph_socket_type(sock_type);
    if (!gtype) {
      continue;
    }
    if (*gtype == GraphSocketType::closure) {
      has_closure_out = true;
    }
    outputs.emplace_back(GraphOutput{
        .name = sock_name,
        .type = *gtype,
        .links = {},
    });
  }
  if (has_closure_out) {
    inputs.emplace_back(GraphInput{
        .name = "SurfaceMixWeight",
        .type = GraphSocketType::floating,
        .value = scene::SocketValue::floating(0.0f),
    });
    inputs.emplace_back(GraphInput{
        .name = "VolumeMixWeight",
        .type = GraphSocketType::floating,
        .value = scene::SocketValue::floating(0.0f),
    });
  }
}

} // namespace psycles::compiler::osl
