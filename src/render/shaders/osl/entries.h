#pragma once

#include "../context/evaluation.h"
#include "../../../compiler/osl/translator.h"

#include <algorithm>
#include <cstdint>

namespace psycles::render::shaders::detail {

template <typename Emit>
void for_each_osl_closure(const luisa::compute::Var<compiler::osl::ClosureList> &closures,
                          const compiler::osl::CompiledScript &compiled,
                          Emit &&emit_entry) noexcept {
  using namespace luisa::compute;
  const auto capped_closures =
      std::min(compiled.max_emitted_closures, compiler::osl::max_closures);
  if (capped_closures == 1u) {
    $if(closures.count != 0u) { emit_entry(closures.entries[0u]); };
  } else if (capped_closures <= 4u) {
    for (std::uint32_t k = 0u; k < capped_closures; ++k) {
      $if(k < closures.count) { emit_entry(closures.entries[k]); };
    }
  } else {
    const auto n_closures = min(closures.count, capped_closures);
    $for(i, n_closures) { emit_entry(closures.entries[i]); };
  }
}

void emit_osl_surface(const KernelGlobals &kernel_globals,
                      ShaderData &shader_data, const PathState &path_state,
                      std::uint32_t node_feature_mask,
                      luisa::compute::Expr<float> mix_weight,
                      const luisa::compute::Var<compiler::osl::ClosureList> &closures,
                      const compiler::osl::CompiledScript &compiled) noexcept;

void emit_osl_volume(const KernelGlobals &kg, ShaderData &sd, const PathState &path,
                     std::uint32_t node_feature_mask, luisa::compute::Expr<float> mix,
                     const luisa::compute::Var<compiler::osl::ClosureList> &closures,
                     const compiler::osl::CompiledScript &compiled,
                     const EvaluationTransition &transition) noexcept;

} // namespace psycles::render::shaders::detail
