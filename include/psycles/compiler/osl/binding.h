#pragma once

#include <psycles/compiler/svm/node_types.h>
#include <psycles/compiler/svm/types.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace psycles::compiler::osl {

enum class ParamKind : std::uint8_t {
  floating = 0u,
  integer = 1u,
  color = 2u,
  vector = 3u,
  point = 4u,
  normal = 5u,
  closure = 6u,
  string = 7u,
};

struct ParamBinding {
  std::string name;
  ParamKind kind{ParamKind::floating};
  bool is_output{};
  bool is_linked{};
  bool has_derivatives{};
  bool use_oso_init{};
  svm::SVMStackOffset stack_offset{svm::SVM_STACK_INVALID};
  std::array<float, 3> default_float3{};
  std::int32_t default_int{};
  std::string default_string;

  bool operator==(const ParamBinding &) const noexcept = default;
};

struct AttrBinding {
  std::string name;
  std::uint64_t attr_id{};
  std::int32_t attr_i32{};

  bool operator==(const AttrBinding &) const noexcept = default;
};

struct ScriptBinding {
  std::string script_name;
  std::string oso_bytecode;
  // Numeric-only scripts leave this empty. A shared graph can bind the
  // same script separately for surface and volume evaluation.
  std::optional<svm::ShaderType> closure_output;
  bool outputs_have_derivatives{};
  std::vector<ParamBinding> params;
  std::vector<AttrBinding> attributes;

  bool operator==(const ScriptBinding &) const noexcept = default;
};

} // namespace psycles::compiler::osl
