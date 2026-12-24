#pragma once

#include "../../render/shaders/context/evaluation.h"

#include <cstdint>

namespace psycles::luisa_backend::cycles_svm::detail {

struct SvmNodeDispatchContext {
  compiler::cycles_svm::ShaderNodeType opcode;
  Cursor &cursor;
  Stack &stack;
  luisa::compute::Float3 &closure_weight;
  SpectralClosureWeight *spectral_weight{nullptr};
  ShaderData &shader_data;
  const PathState &path_state;
  const TransformState &transform_state;
  const KernelGlobals &kernel_globals;
  compiler::cycles_svm::ShaderType shader_type;
  std::uint32_t kernel_features{};
  std::uint32_t node_feature_mask{};
  compiler::cycles_svm::NoiseUsage noise_usage{};
  const EvaluationTransition &transition;
  bool diagnose_failures{false};
  bool shadow_eval_only{false};
  bool advance_inactive_cursor{false};
};

void dispatch_svm_node_op(const SvmNodeDispatchContext &ctx) noexcept;

} // namespace psycles::luisa_backend::cycles_svm::detail
