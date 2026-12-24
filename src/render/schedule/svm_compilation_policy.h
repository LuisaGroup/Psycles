#pragma once

#include <psycles/platform/device_execution.h>

#include <psycles/compiler/lowering/translator.h>

#include <cstddef>

namespace psycles::render::detail {

struct SvmCompilationPolicy {
  compiler::lowering::SvmBackendStrategy strategy;
  bool outline_evaluation;
  std::size_t chunk_groups;
  std::size_t chunk_weight;
};

// Keep vectorized evaluation in small outlined chunks. A scalar JIT can
// compile larger chunks, while the device translator chooses its own limits.
[[nodiscard]] inline SvmCompilationPolicy svm_compilation_policy(
    const luisa::compute::Device &device, std::size_t wide_groups = 2u,
    std::size_t wide_weight = 180u) noexcept {
  const auto execution = platform::execution_policy(device);
  const bool wide = execution.is_wide_cpu();
  return {
      // Apply the translator's group and instruction budgets even when
      // evaluation is outlined. Chunking limits the size of each function,
      // but cannot bound the cost of generating all material variants.
      .strategy = compiler::lowering::SvmBackendStrategy::auto_select,
      .outline_evaluation = wide,
      .chunk_groups = wide ? wide_groups : (execution.is_scalar_cpu() ? 16u : 0u),
      .chunk_weight = wide ? wide_weight : 900u};
}

} // namespace psycles::render::detail
