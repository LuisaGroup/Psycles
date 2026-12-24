/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/compiler/lowering/translator.h>
#include <luisa/core/logging.h>

namespace psycles::luisa_backend::cycles_svm {

const SvmTranslator &svm_translator_for(SvmBackendStrategy strategy) noexcept {
  static const BytecodeVmTranslator vm_translator{};
  static const DirectJitTranslator jit_translator{};
  switch (strategy) {
    case SvmBackendStrategy::bytecode_vm:
      return vm_translator;
    case SvmBackendStrategy::direct_jit:
    case SvmBackendStrategy::auto_select:
      return jit_translator;
  }
  return jit_translator;
}

void translate_svm_nodes_assume_valid(const SvmTranslationRequest &request,
                                      SvmBackendStrategy preferred) noexcept {
#if !defined(PSYCLES_WITH_LUISA_OSL)
  const auto error = device_shader_error(request.table);
  LUISA_ASSERT(error.empty(), "{}", error);
#endif
  const auto resolved = resolve_svm_backend_strategy(request, preferred);
  svm_translator_for(resolved).translate(request);
}

} // namespace psycles::luisa_backend::cycles_svm
