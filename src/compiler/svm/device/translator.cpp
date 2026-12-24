/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/compiler/lowering/translator.h>

#include "../../../render/shaders/context/evaluation.h"

#include <span>

namespace psycles::luisa_backend::cycles_svm {

using namespace compiler::cycles_svm;

void BytecodeVmTranslator::translate(
    const SvmTranslationRequest &request) const noexcept {
  struct OslTableKernelGlobals final : detail::DelegatingKernelGlobals {
    std::span<const OslScriptBinding> _scripts;
    OslTableKernelGlobals(const KernelGlobals &inner,
                          std::span<const OslScriptBinding> scripts) noexcept
        : DelegatingKernelGlobals{inner}, _scripts{scripts} {}
    [[nodiscard]] std::span<const OslScriptBinding>
    osl_scripts() const noexcept override {
      return _scripts;
    }
  };
  if (!request.table.osl_scripts.empty()) {
    const OslTableKernelGlobals scoped_kg{request.kernel_globals,
                                          request.table.osl_scripts};
    eval_nodes_assume_valid(scoped_kg, request.words, request.shader_type,
                            request.kernel_features, request.node_feature_mask,
                            request.node_types_used, request.transform_state,
                            request.shader_data, request.path_state,
                            request.stack_size, request.noise_usage);
    return;
  }
  eval_nodes_assume_valid(request.kernel_globals, request.words,
                          request.shader_type, request.kernel_features,
                          request.node_feature_mask, request.node_types_used,
                          request.transform_state, request.shader_data,
                          request.path_state, request.stack_size,
                          request.noise_usage);
}

} // namespace psycles::luisa_backend::cycles_svm
