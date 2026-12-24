#pragma once

#include "../../../render/shaders/osl/script.h"
#include <luisa/ast/function_builder.h>

namespace psycles::luisa_backend::cycles_svm::detail {

static_assert(static_cast<std::uint32_t>(OslClosureTag::generalized_schlick_bsdf) < 64u);

[[nodiscard]] constexpr std::uint64_t closure_tag_bit(OslClosureTag tag) noexcept {
  return std::uint64_t{1ull} << static_cast<std::uint32_t>(tag);
}

struct CompiledOslScript {
  luisa::shared_ptr<const luisa::compute::detail::FunctionBuilder> ast;
  std::uint64_t emitted_closure_mask{0ull};
  std::uint32_t max_emitted_closures{max_osl_closures};
  bool uses_transforms{false};
  bool uses_object_info{false};
  bool writes_N{false};
};

[[nodiscard]] CompiledOslScript
compile_osl_callable(const compiler::cycles_svm::OslScriptBinding &script);

} // namespace psycles::luisa_backend::cycles_svm::detail
