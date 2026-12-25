#pragma once

#include "abi.h"
#include <luisa/ast/function_builder.h>

namespace psycles::compiler::osl {

static_assert(static_cast<std::uint32_t>(ClosureTag::generalized_schlick_bsdf) < 64u);

[[nodiscard]] constexpr std::uint64_t closure_tag_bit(ClosureTag tag) noexcept {
  return std::uint64_t{1ull} << static_cast<std::uint32_t>(tag);
}

struct CompiledScript {
  luisa::shared_ptr<const luisa::compute::detail::FunctionBuilder> ast;
  std::uint64_t emitted_closure_mask{0ull};
  std::uint32_t max_emitted_closures{max_closures};
  bool uses_transforms{false};
  bool uses_object_info{false};
  bool writes_N{false};
};

[[nodiscard]] CompiledScript
compile_callable(const ScriptBinding &script);

} // namespace psycles::compiler::osl
