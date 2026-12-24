#pragma once

#include "../context/evaluation.h"

namespace psycles::luisa_backend::cycles_svm::detail {

void node_osl_script(Cursor &cursor, Stack &stack,
                     const KernelGlobals &kernel_globals,
                     const TransformState &transform_state,
                     ShaderData &shader_data, const PathState &path_state,
                     compiler::cycles_svm::ShaderType shader_type,
                     std::uint32_t kernel_features,
                     std::uint32_t node_feature_mask,
                     const EvaluationTransition &transition) noexcept;

} // namespace psycles::luisa_backend::cycles_svm::detail
