#include "../../graph/osl/node.h"

#include "../../graph/properties.h"
#include "../compiler_internal.h"

#include <psycles/compiler/graph/osl/script.h>

#include <cstdint>
#include <string>
#include <utility>
#include <variant>

namespace psycles::compiler::osl {
using namespace compiler::svm;
namespace {

[[nodiscard]] ParamKind kind_from_graph_socket(
    GraphSocketType type) noexcept {
  switch (type) {
    case GraphSocketType::floating:
      return ParamKind::floating;
    case GraphSocketType::integer:
      return ParamKind::integer;
    case GraphSocketType::color:
      return ParamKind::color;
    case GraphSocketType::vector:
      return ParamKind::vector;
    case GraphSocketType::point:
      return ParamKind::point;
    case GraphSocketType::normal:
      return ParamKind::normal;
    case GraphSocketType::closure:
      return ParamKind::closure;
  }
  return ParamKind::floating;
}

} // namespace

void ScriptGraphNode::compile(SVMCompiler &compiler) {
  const auto oso = string_property(this, "Bytecode");
  if (!oso || oso->empty()) {
    compiler.fail("OSL script node has empty .oso bytecode");
    return;
  }

  ScriptBinding binding;
  binding.script_name =
      std::string{string_property(this, "ScriptName").value_or("osl_script")};
  binding.oso_bytecode = std::string{*oso};
  const auto *closure = closure_output();
  if (closure) {
    const bool volume = compiler.output_type() == SHADER_TYPE_VOLUME;
    const auto &usage = closures();
    const auto &invalid = volume ? usage.invalid_volume_closure
                                 : usage.invalid_surface_closure;
    if (!invalid.empty()) {
      compiler.fail(binding.script_name + ": unsupported OSL " +
                    (volume ? "volume" : "surface") + " closure '" + invalid + "'");
      return;
    }
    binding.closure_output = compiler.output_type();
  }
  binding.outputs_have_derivatives =
      (compiler.output_type() != SHADER_TYPE_VOLUME) &&
      outputs_have_derivatives();

  for (const auto &in : inputs) {
    if (in.name == "SurfaceMixWeight" || in.name == "VolumeMixWeight") {
      continue;
    }
    ParamBinding param;
    param.name = in.name;
    param.is_output = false;
    const auto sym_it = _analysis.params.find(in.name);
    param.kind = sym_it != _analysis.params.end()
                     ? sym_it->second.kind
                     : kind_from_graph_socket(in.type);
    const bool oso_has_init =
        sym_it != _analysis.params.end() && sym_it->second.has_init;
    if (in.link != nullptr || in.constant_folded_in) {
      param.is_linked = true;
      param.has_derivatives =
          (compiler.output_type() != SHADER_TYPE_VOLUME) &&
          (in.link != nullptr && in.link->parent != nullptr &&
           in.link->parent->outputs_have_derivatives());
      param.stack_offset = compiler.input_link(in.name);
    } else {
      param.is_linked = false;
      param.use_oso_init = oso_has_init;
      if (!oso_has_init && in.value) {
        if (const auto *v3 = std::get_if<Vec3f>(&in.value->value)) {
          param.default_float3 = {v3->x, v3->y, v3->z};
        } else if (const auto *f = std::get_if<float>(&in.value->value)) {
          param.default_float3 = {*f, *f, *f};
        } else if (const auto *i =
                       std::get_if<std::int64_t>(&in.value->value)) {
          param.default_int = static_cast<std::int32_t>(*i);
          param.default_float3 = {static_cast<float>(*i),
                                  static_cast<float>(*i),
                                  static_cast<float>(*i)};
        } else if (const auto *u =
                       std::get_if<std::uint64_t>(&in.value->value)) {
          param.default_int = static_cast<std::int32_t>(*u);
        } else if (const auto *b = std::get_if<bool>(&in.value->value)) {
          param.default_int = *b ? 1 : 0;
        }
      }
    }
    binding.params.push_back(std::move(param));
  }

  if (const auto str_params = string_property(this, "StringParams")) {
    for (auto &[key, val] : parse_string_parameters(*str_params)) {
      ParamBinding param;
      param.name = std::move(key);
      param.kind = ParamKind::string;
      param.default_string = std::move(val);
      binding.params.push_back(std::move(param));
    }
  }

  for (const auto &out : outputs) {
    if (out.links.empty()) continue;
    if (out.type == GraphSocketType::closure) {
      // Closure parameters identify the live output in the callable cache.
      // They use a closure list, never an SVM stack slot.
      ParamBinding param;
      param.name = out.name;
      param.kind = ParamKind::closure;
      param.is_output = true;
      param.is_linked = true;
      binding.params.push_back(std::move(param));
      continue;
    }
    ParamBinding param;
    param.name = out.name;
    param.is_output = true;
    param.is_linked = true;
    const auto sym_it = _analysis.params.find(out.name);
    param.kind = sym_it != _analysis.params.end()
                     ? sym_it->second.kind
                     : kind_from_graph_socket(out.type);
    param.has_derivatives = binding.outputs_have_derivatives;
    param.stack_offset = compiler.output(out.name);
    binding.params.push_back(std::move(param));
  }

  for (const auto &attr_name : _analysis.attribute_names) {
    const auto attr_id = compiler.attribute_standard(attr_name);
    binding.attributes.push_back(AttrBinding{
        .name = attr_name,
        .attr_id = attr_id,
        .attr_i32 = static_cast<std::int32_t>(attr_id),
    });
  }
  if (_analysis.needs_uv) {
    const auto uv_id = compiler.attribute(ATTR_STD_UV);
    binding.attributes.push_back(AttrBinding{
        .name = "geom:uv",
        .attr_id = uv_id,
        .attr_i32 = static_cast<std::int32_t>(uv_id),
    });
  }
  if (_analysis.needs_generated) {
    const auto gen_id = compiler.attribute(ATTR_STD_GENERATED);
    binding.attributes.push_back(AttrBinding{
        .name = "geom:generated",
        .attr_id = gen_id,
        .attr_i32 = static_cast<std::int32_t>(gen_id),
    });
  }

  const auto script_id = compiler.add_osl_script(std::move(binding));
  const auto mix_weight_offset =
      closure ? compiler.closure_mix_weight_offset() : SVM_STACK_INVALID;
  compiler.add_node(
      this, NODE_OSL_SCRIPT,
      SVMNodeOslScript{
          .script_id = script_id,
          .mix_weight_offset = mix_weight_offset,
          ._pad = {0u, 0u, 0u},
      });
}

} // namespace psycles::compiler::osl
