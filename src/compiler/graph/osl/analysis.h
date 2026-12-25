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

struct ScriptAnalysis {
  std::unordered_map<std::string, OsoParamDecl> params;
  std::vector<std::string> attribute_names;
  std::uint32_t closure_calls{};
  std::uint32_t closure_slots{};
  bool has_bytecode{};
  bool has_loop{};
  bool has_transparent{};
  bool has_emission{};
  bool has_trace{};
  bool has_getattribute{};
  bool needs_uv{};
  bool needs_generated{};
};

[[nodiscard]] ScriptAnalysis analyze_script(std::string_view bytecode);

} // namespace psycles::compiler::osl
