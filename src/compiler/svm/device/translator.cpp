/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/compiler/lowering/translator.h>

#include "../../../render/shaders/context/evaluation.h"

#include <span>

namespace psycles::compiler::lowering {

using namespace compiler::svm;

void BytecodeVmTranslator::translate(
    const SvmTranslationRequest &request) const noexcept {
  struct OslTableKernelGlobals final : render::shaders::detail::DelegatingKernelGlobals {
    std::span<const compiler::osl::ScriptBinding> _scripts;
    OslTableKernelGlobals(const render::shaders::KernelGlobals &inner,
                          std::span<const compiler::osl::ScriptBinding> scripts) noexcept
        : DelegatingKernelGlobals{inner}, _scripts{scripts} {}
    [[nodiscard]] std::span<const compiler::osl::ScriptBinding>
    osl_scripts() const noexcept override {
      return _scripts;
    }
  };
  if (!request.table.osl_scripts.empty()) {
    const OslTableKernelGlobals scoped_kg{request.kernel_globals,
                                          request.table.osl_scripts};
    render::shaders::eval_nodes_assume_valid(scoped_kg, request.words, request.shader_type,
                            request.kernel_features, request.node_feature_mask,
                            request.node_types_used, request.transform_state,
                            request.shader_data, request.path_state,
                            request.stack_size, request.noise_usage);
    return;
  }
  render::shaders::eval_nodes_assume_valid(request.kernel_globals, request.words,
                          request.shader_type, request.kernel_features,
                          request.node_feature_mask, request.node_types_used,
                          request.transform_state, request.shader_data,
                          request.path_state, request.stack_size,
                          request.noise_usage);
}

} // namespace psycles::compiler::lowering
