#pragma once

#include <psycles/compiler/osl/binding.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace psycles::compiler::osl {

struct OsoParamDecl {
  ParamKind kind{ParamKind::floating};
  bool is_output{};
  bool has_init{};
};

struct ClosureAnalysis {
  std::string invalid_surface_closure;
  std::string invalid_volume_closure;
  std::uint32_t closure_calls{};
  std::uint32_t closure_slots{};
  std::uint32_t volume_phases{};
  bool has_medium{};
  bool has_transparent{};
  bool has_emission{};
};

struct ScriptAnalysis {
  std::unordered_map<std::string, OsoParamDecl> params;
  std::vector<std::string> attribute_names;
  ClosureAnalysis all;
  std::unordered_map<std::string, ClosureAnalysis> outputs;
  bool uniform_expression{true};
  bool has_bytecode{};
  bool has_loop{};
  bool has_trace{};
  bool has_getattribute{};
  bool needs_uv{};
  bool needs_generated{};
};

[[nodiscard]] ScriptAnalysis analyze_script(std::string_view bytecode);

} // namespace psycles::compiler::osl
