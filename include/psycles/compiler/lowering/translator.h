/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/compiler/lowering/translator.h> through the Psycles::luisa target."
#endif

#include <psycles/compiler/svm/scene.h>
#include <psycles/render/shaders/context/shader.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string_view>

namespace psycles::luisa_backend::cycles_svm {

// Host-only capability check before recording either lowering strategy.
[[nodiscard]] inline std::string_view device_shader_error(
    const compiler::cycles_svm::ShaderTableImage &table) noexcept {
#if !defined(PSYCLES_WITH_LUISA_OSL)
  if (!table.osl_scripts.empty() ||
      table.node_types_used[compiler::cycles_svm::NODE_OSL_SCRIPT]) {
    return "Shader requires OSL. Build Psycles with PSYCLES_ENABLE_OSL=ON.";
  }
#else
  (void)table;
#endif
  return {};
}

// Pluggable backend lowering strategy for the unified Cycles SVM frontend
// representation (ShaderTableImage = SvmTableIr + linked word payload image).
enum class SvmBackendStrategy : std::uint8_t {
  auto_select = 0u,
  bytecode_vm = 1u,
  direct_jit = 2u,
};

struct SvmTranslationRequest {
  const KernelGlobals &kernel_globals;
  const compiler::cycles_svm::ShaderTableImage &table;
  luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>> words;
  compiler::cycles_svm::ShaderType shader_type;
  std::uint32_t kernel_features{};
  std::uint32_t node_feature_mask{};
  const std::array<bool, compiler::cycles_svm::NODE_NUM> &node_types_used;
  const TransformState &transform_state;
  ShaderData &shader_data;
  const PathState &path_state;
  std::size_t stack_size{SVM_STACK_SIZE};
  compiler::cycles_svm::NoiseUsage noise_usage{};
  // Optional per-shader reachability filter in [0, table.shader_count). Empty
  // means all shaders in the table may reach this call site.
  std::span<const std::uint8_t> active_shader_mask{};
  // Optional CPU outlining policy: max unique shader groups per $outline_when
  // chunk. Zero disables sub-chunk outlining.
  std::size_t max_groups_per_outlined_chunk{0u};
  // Optional weight budget per outlined chunk (default 900 matches scalar CPU).
  std::size_t max_chunk_jit_weight{900u};
  // When sub-chunk outlining is active, also outline the outer chunk binary
  // tree dispatcher. Setting false avoids double io_frame marshalling on SIMD.
  bool outline_chunk_dispatcher{true};
  // When true (shadow-transparency evaluation with no ClosurePool), only
  // transparency-capable closures (Transparent, Ray Portal, Principled alpha/thin-wall)
  // affect shader output, so opaque BSDFs and dead feeding graphs can be pruned.
  bool shadow_eval_only{false};
  bool dynamic_material_parameters{false};
  // Explicit JIT/translator tuning propagated from RenderTuningConfig (never getenv).
  bool structural_dedup{true};
  std::size_t direct_jit_max_shaders{80u};
  std::size_t direct_jit_max_weight{9000u};
  SvmBackendStrategy backend_override{SvmBackendStrategy::auto_select};
  std::optional<std::size_t> outline_chunk_groups_override;
  std::optional<std::size_t> outline_chunk_weight_override;
  bool allow_larger_outlined_programs{false};
};

// Re-targetable SVM backend translator interface. Concrete translators lower
// the same unified frontend representation into either a true loop-based VM or
// flat, per-shader JIT-specialized device AST.
class SvmTranslator {
public:
  virtual ~SvmTranslator() noexcept = default;

  [[nodiscard]] virtual SvmBackendStrategy strategy() const noexcept = 0;

  virtual void translate(const SvmTranslationRequest &request) const noexcept = 0;
};

// Lowers ShaderTableImage into the loop-based bytecode interpreter
// (while (pc) switch (opcode) over the device word buffer).
class BytecodeVmTranslator final : public SvmTranslator {
public:
  [[nodiscard]] SvmBackendStrategy strategy() const noexcept override {
    return SvmBackendStrategy::bytecode_vm;
  }

  void translate(const SvmTranslationRequest &request) const noexcept override;
};

// Lowers ShaderTableImage::ir directly into loop-free per-shader Luisa AST with
// compile-time operand folding, constant-indexed SSA stack promotion, routine
// deduplication across equivalent shader IDs, and per-instruction static
// specialization.
class DirectJitTranslator final : public SvmTranslator {
public:
  [[nodiscard]] SvmBackendStrategy strategy() const noexcept override {
    return SvmBackendStrategy::direct_jit;
  }

  void translate(const SvmTranslationRequest &request) const noexcept override;
};

[[nodiscard]] bool can_merge_svm_blocks_structurally(
    std::span<const std::uint32_t> words,
    const compiler::cycles_svm::SvmBlockIr &lhs,
    const compiler::cycles_svm::SvmBlockIr &rhs,
    bool shadow_eval_only,
    const std::function<
        std::optional<DirectImageSlotInfo>(std::int32_t)> &slot_query = {},
    bool allow_structural = true) noexcept;

[[nodiscard]] std::size_t svm_block_jit_weight(
    const compiler::cycles_svm::SvmBlockIr &block,
    std::uint32_t node_feature_mask = ~0u) noexcept;

[[nodiscard]] std::size_t svm_block_jit_weight(
    const compiler::cycles_svm::SvmBlockIr &block,
    std::span<const std::uint32_t> words,
    compiler::cycles_svm::ShaderType shader_type,
    std::uint32_t node_feature_mask = ~0u,
    bool shadow_eval_only = false) noexcept;

[[nodiscard]] std::size_t direct_jit_max_shaders() noexcept;

[[nodiscard]] std::size_t direct_jit_max_weight() noexcept;

[[nodiscard]] SvmBackendStrategy resolve_svm_backend_strategy(
    const SvmTranslationRequest &request,
    SvmBackendStrategy preferred = SvmBackendStrategy::auto_select) noexcept;

[[nodiscard]] const SvmTranslator &svm_translator_for(
    SvmBackendStrategy strategy) noexcept;

void translate_svm_nodes_assume_valid(
    const SvmTranslationRequest &request,
    SvmBackendStrategy preferred = SvmBackendStrategy::auto_select) noexcept;

} // namespace psycles::luisa_backend::cycles_svm
