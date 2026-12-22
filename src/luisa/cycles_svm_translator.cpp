/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/luisa/cycles_svm_translator.h>

#include "svm_translator/cycles_svm_op_dispatch.h"
#include "svm_translator/cycles_svm_translator_internal.h"

#include <algorithm>
#include <optional>
#include <span>
#include <utility>

#include <luisa/core/logging.h>
#include <luisa/dsl/sugar.h>
#include <luisa/dsl/syntax.h>

namespace psycles::luisa_backend::cycles_svm {

using namespace luisa::compute;
using namespace compiler::cycles_svm;
using namespace translator_internal;

namespace {

void emit_jit_instruction(
    const SvmTranslationRequest &req, const SvmInstructionIr &inst,
    detail::Stack &stack, Float3 &closure_weight,
    detail::SpectralClosureWeight *spectral_weight = nullptr,
    const CursorParamBinding *param_binding = nullptr,
    std::size_t leaf_idx = 0u) noexcept {
  const auto host_words = std::span<const std::uint32_t>{req.table.words};
  LUISA_ASSERT(
      static_cast<std::size_t>(inst.payload_offset) + inst.payload_word_count <=
          host_words.size(),
      "DirectJitTranslator instruction payload [{}, +{}) exceeds word table {}.",
      inst.payload_offset, inst.payload_word_count, host_words.size());
  const auto payload_span = host_words.subspan(
      static_cast<std::size_t>(inst.payload_offset),
      static_cast<std::size_t>(inst.payload_word_count));
  const std::uint32_t *param_indices_ptr = nullptr;
  std::optional<std::uint32_t> direct_ch_mode;
  if (param_binding != nullptr && param_binding->plan != nullptr &&
      leaf_idx < param_binding->plan->inst_param_indices.size()) {
    const auto &indices = param_binding->plan->inst_param_indices[leaf_idx];
    if (!indices.empty()) {
      LUISA_ASSERT(indices.size() == inst.payload_word_count,
                   "Parameterized Cursor index count {} != payload count {}.",
                   indices.size(), inst.payload_word_count);
      param_indices_ptr = indices.data();
    }
    direct_ch_mode = param_binding->plan->inst_direct_ch_mode[leaf_idx];
  }
  const std::uint64_t dynamic_mask =
      (req.dynamic_material_parameters || inst.opcode == NODE_TEX_SKY)
          ? dynamic_param_word_mask(inst, host_words, req.shadow_eval_only)
          : 0ull;
  detail::Cursor cursor{
      req.words,
      payload_span,
      inst.payload_offset,
        param_binding != nullptr ? param_binding->param_lut : nullptr,
        param_binding != nullptr ? param_binding->param_base : nullptr,
        param_indices_ptr,
        direct_ch_mode,
        dynamic_mask,
        param_binding != nullptr ? param_binding->param_buffer : nullptr};
  const InstructionScopedKernelGlobals kg{req.kernel_globals,
                                          inst.specialization,
                                          req.table.osl_scripts};
  const detail::EvaluationTransition transition{nullptr};
  switch (inst.opcode) {
    case NODE_END:
    case NODE_SHADER_JUMP:
    case NODE_JUMP_IF_ZERO:
    case NODE_JUMP_IF_ONE:
      return;
    default:
      break;
  }
  const NoiseUsage noise_usage =
      (inst.opcode == NODE_TEX_NOISE)
          ? NoiseUsage{.shape_mask = req.noise_usage.shape_mask &
                                     inst.specialization.noise_usage.shape_mask}
          : req.noise_usage;
  detail::dispatch_svm_node_op(detail::SvmNodeDispatchContext{
      .opcode = inst.opcode,
      .cursor = cursor,
      .stack = stack,
      .closure_weight = closure_weight,
      .spectral_weight = spectral_weight,
      .shader_data = req.shader_data,
      .path_state = req.path_state,
      .transform_state = req.transform_state,
      .kernel_globals = kg,
      .shader_type = req.shader_type,
      .kernel_features = req.kernel_features,
      .node_feature_mask = req.node_feature_mask,
      .noise_usage = noise_usage,
      .transition = transition,
      .diagnose_failures = false,
      .shadow_eval_only = req.shadow_eval_only,
      .advance_inactive_cursor = false});
}

[[nodiscard]] bool block_has_spectral_source(
    const SvmBlockIr &block, std::span<const std::uint32_t> words) noexcept {
  for (const auto &op : block) {
    if (op.is_conditional) {
      if (block_has_spectral_source(op.children, words)) {
        return true;
      }
    } else if (op.instruction.opcode == NODE_BLACKBODY ||
               op.instruction.opcode == NODE_WAVELENGTH ||
               ((op.instruction.opcode == NODE_TEXTURE_MAPPING ||
                 op.instruction.opcode == NODE_TEXTURE_MAPPING_DERIVATIVE) &&
                op.instruction.payload_offset < words.size() &&
                (words[op.instruction.payload_offset] & 0xff0000u) != 0u)) {
      return true;
    }
  }
  return false;
}

void emit_jit_block(
    const SvmTranslationRequest &req, const SvmBlockIr &block,
    detail::Stack &stack, Float3 &closure_weight,
    detail::SpectralClosureWeight *spectral_weight = nullptr,
    const CursorParamBinding *param_binding = nullptr,
    std::size_t *leaf_cursor = nullptr) noexcept {
  std::size_t local_leaf_cursor = 0u;
  if (leaf_cursor == nullptr) {
    leaf_cursor = &local_leaf_cursor;
  }
  for (const auto &op : block) {
    if (op.is_conditional) {
      if (op.children.empty()) {
        continue;
      }
      const auto cond_off = static_cast<std::uint32_t>(op.cond_stack_offset);
      if (const auto c_cond = stack.try_const_slot(cond_off)) {
        const bool take =
            op.jump_if_one ? !(*c_cond >= 1.0f) : !(*c_cond <= 0.0f);
        if (take) {
          emit_jit_block(req, op.children, stack, closure_weight,
                         spectral_weight, param_binding, leaf_cursor);
        } else {
          *leaf_cursor += count_leaf_ops(op.children);
        }
        continue;
      }
      const auto cond_val = detail::stack_load_float(stack, cond_off);
      const Bool take_children =
          op.jump_if_one ? !(cond_val >= 1.0f) : !(cond_val <= 0.0f);
      $if(take_children) {
        emit_jit_block(req, op.children, stack, closure_weight,
                       spectral_weight, param_binding, leaf_cursor);
      };
    } else {
      const auto cur_leaf = (*leaf_cursor)++;
      emit_jit_instruction(req, op.instruction, stack, closure_weight,
                           spectral_weight, param_binding, cur_leaf);
    }
  }
}


  [[nodiscard]] UInt resolve_group_local_index(
      const StructuralShaderGroup &group,
      Expr<luisa::uint> shader_index,
      const KernelGlobals &kernel_globals) noexcept {
  const auto G = group.shader_ids.size();
  if (G <= 1u) {
    return 0u;
  }
  if (G == 2u) {
    using ::operator==;
    return select(UInt{0u}, UInt{1u},
                  shader_index == def<luisa::uint>(group.shader_ids[1u]));
  }
  const auto min_id = group.shader_ids.front();
  const auto max_id = group.shader_ids.back();
  const auto span = static_cast<std::size_t>(max_id - min_id) + 1u;
  if (span == G) {
    return shader_index - def<luisa::uint>(min_id);
  }
    luisa::vector<luisa::uint> id_map(span, 0u);
    for (std::size_t s = 0u; s < G; ++s) {
      id_map[group.shader_ids[s] - min_id] = static_cast<luisa::uint>(s);
    }
    const UInt idx = min(shader_index - def<luisa::uint>(min_id),
                         def<luisa::uint>(static_cast<std::uint32_t>(span - 1u)));
    if (auto allocation = kernel_globals.allocate_jit_lut(id_map)) {
      return allocation->buffer.read(allocation->offset + idx);
    }
    Constant<luisa::uint> id_lut{id_map};
    return id_lut[idx];
}

void emit_jit_group_body(
    const SvmTranslationRequest &req,
    const StructuralShaderGroup &group,
    Expr<luisa::uint> shader_index,
    std::optional<GroupParameterPlan> plan = std::nullopt) noexcept {
  detail::DirectJitCaseCacheGuard attr_cache_guard;
  const bool has_spectral =
      req.shader_data.spectral_active() &&
      block_has_spectral_source(*group.representative(), req.table.words);
  const std::uint32_t spectral_dim =
      has_spectral ? req.shader_data.spectrum->dimension() : 0u;
  auto case_stack = detail::Stack::direct_jit(req.stack_size, spectral_dim);
  Float3 closure_weight = make_float3(0.0f);
  std::optional<detail::SpectralClosureWeight> spectral_weight;
  if (has_spectral) {
    spectral_weight.emplace(spectral_dim);
  }
  if (!plan.has_value() && group.shader_ids.size() > 1u &&
      !group.varying_keys.empty()) {
    plan = build_group_parameter_plan(req, group);
  }
    if (plan.has_value() && plan->has_params()) {
      const UInt local_idx =
          resolve_group_local_index(group, shader_index, req.kernel_globals);
      const UInt param_stride =
          static_cast<std::uint32_t>(plan->param_stride);
      if (auto allocation =
              req.kernel_globals.allocate_jit_lut(plan->param_data)) {
        const Expr<Buffer<luisa::uint>> param_buffer = allocation->buffer;
        const UInt param_base =
            local_idx * param_stride + allocation->offset;
        const CursorParamBinding binding{
            .param_lut = nullptr,
            .param_buffer = &param_buffer,
            .param_base = &param_base,
            .plan = &*plan};
        std::size_t leaf_cursor = 0u;
        emit_jit_block(req, *group.representative(), case_stack, closure_weight,
                       spectral_weight ? &*spectral_weight : nullptr, &binding,
                       &leaf_cursor);
      } else {
        const Constant<luisa::uint> param_lut{plan->param_data};
        const UInt param_base = local_idx * param_stride;
        const CursorParamBinding binding{
            .param_lut = &param_lut,
            .param_buffer = nullptr,
            .param_base = &param_base,
            .plan = &*plan};
        std::size_t leaf_cursor = 0u;
        emit_jit_block(req, *group.representative(), case_stack, closure_weight,
                       spectral_weight ? &*spectral_weight : nullptr, &binding,
                       &leaf_cursor);
      }
      return;
    }
  emit_jit_block(req, *group.representative(), case_stack, closure_weight,
                 spectral_weight ? &*spectral_weight : nullptr);
}

} // namespace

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

void DirectJitTranslator::translate(
    const SvmTranslationRequest &request) const noexcept {
  if (request.shader_type == SHADER_TYPE_BUMP) {
    return;
  }
  if (!can_direct_jit(request)) {
    BytecodeVmTranslator{}.translate(request);
    return;
  }
  LUISA_ASSERT(request.stack_size != 0u && request.stack_size <= SVM_STACK_SIZE,
               "Cycles SVM stack extent must be in [1, {}], got {}.",
               SVM_STACK_SIZE, request.stack_size);

  const auto shader_count =
      static_cast<std::size_t>(request.table.shader_count);
  const bool has_mask = request.active_shader_mask.size() == shader_count;
  const auto host_words = std::span<const std::uint32_t>{request.table.words};
  const bool allow_structural =
      request.structural_dedup && !request.dynamic_material_parameters;
  const DirectImageSlotQueryFn slot_query =
      [&request](std::int32_t image_id) noexcept {
        return request.kernel_globals.direct_image_slot_info(image_id);
      };

  luisa::vector<SvmBlockIr> pruned_routines(shader_count);
  luisa::vector<StructuralShaderGroup> groups;
  std::size_t active_empty_count = 0u;
  std::size_t active_nonempty_count = 0u;
  for (std::size_t i = 0u; i < shader_count; ++i) {
    if (has_mask && request.active_shader_mask[i] == 0u) {
      continue;
    }
    pruned_routines[i] = prune_svm_block_for_eval(
        request.table.ir.shaders[i].routine_for(request.shader_type),
        host_words, request.shader_type, request.node_feature_mask,
        request.shadow_eval_only);
    const auto &routine = pruned_routines[i];
    if (routine.empty()) {
      ++active_empty_count;
      continue;
    }
    ++active_nonempty_count;
    const auto sid = static_cast<std::uint32_t>(i);
    bool merged = false;
    for (auto &group : groups) {
      if (try_merge_into_group(group, sid, routine, host_words,
                               request.shadow_eval_only, slot_query,
                               allow_structural)) {
        merged = true;
        break;
      }
    }
    if (!merged) {
      groups.emplace_back(make_shader_group(sid, routine));
    }
  }

  std::size_t param_groups = 0u;
  std::size_t max_param_stride = 0u;
  for (const auto &g : groups) {
    if (!g.varying_keys.empty()) {
      ++param_groups;
      max_param_stride = std::max(max_param_stride, g.varying_keys.size());
    }
  }
  if (allow_structural && active_nonempty_count > groups.size() &&
      param_groups > 0u) {
    LUISA_INFO("DirectJit structural dedup: shader_type={} shadow_only={} "
               "active_nonempty={} groups={} param_groups={} max_param_stride={}.",
               static_cast<std::uint32_t>(request.shader_type),
               request.shadow_eval_only, active_nonempty_count, groups.size(),
               param_groups, max_param_stride);
  }

  std::size_t total_jit_weight = 0u;
  for (const auto &g : groups) {
    total_jit_weight += svm_block_jit_weight_impl(
        *g.representative(), request.node_feature_mask,
        request.shadow_eval_only, host_words);
  }

  const bool explicit_chunk_env =
      request.outline_chunk_groups_override.has_value();
  const auto configured_chunk_groups = [&]() noexcept -> std::size_t {
    if (request.outline_chunk_groups_override.has_value()) {
      return *request.outline_chunk_groups_override;
    }
    if (request.max_groups_per_outlined_chunk > 16u &&
        (groups.size() > 16u || total_jit_weight > 600u)) {
      return std::size_t{16u};
    }
    return request.max_groups_per_outlined_chunk;
  }();
  const std::size_t target_chunk_weight_budget = [&]() noexcept -> std::size_t {
    if (request.outline_chunk_weight_override.has_value() &&
        *request.outline_chunk_weight_override > 0u) {
      return *request.outline_chunk_weight_override;
    }
    return request.max_chunk_jit_weight > 0u ? request.max_chunk_jit_weight
                                             : std::size_t{900u};
  }();
  const bool should_outline_chunks =
      configured_chunk_groups > 0u &&
      (groups.size() > configured_chunk_groups ||
       (!explicit_chunk_env && groups.size() > 1u &&
        total_jit_weight > target_chunk_weight_budget));
  if (should_outline_chunks) {
    struct OutlinedChunk {
      std::uint32_t max_shader_id{};
      std::size_t weight{};
      luisa::vector<StructuralShaderGroup> groups;
    };
    luisa::vector<OutlinedChunk> chunks;
    OutlinedChunk current;
    for (std::size_t i = 0u; i < shader_count; ++i) {
      if (has_mask && request.active_shader_mask[i] == 0u) {
        continue;
      }
      const auto &routine = pruned_routines[i];
      if (routine.empty()) {
        continue;
      }
      const auto sid = static_cast<std::uint32_t>(i);
      bool merged_in_chunk = false;
      for (auto &group : current.groups) {
        if (try_merge_into_group(group, sid, routine, host_words,
                                 request.shadow_eval_only, slot_query,
                                 allow_structural)) {
          current.max_shader_id = sid;
          merged_in_chunk = true;
          break;
        }
      }
      if (merged_in_chunk) {
        continue;
      }
      const std::size_t routine_weight = svm_block_jit_weight_impl(
          routine, request.node_feature_mask, request.shadow_eval_only,
          host_words);
      const bool exceeds_weight =
          !explicit_chunk_env && !current.groups.empty() &&
          (current.weight + routine_weight > target_chunk_weight_budget);
      if (current.groups.size() >= configured_chunk_groups || exceeds_weight) {
        chunks.emplace_back(std::move(current));
        current = OutlinedChunk{};
      }
      current.max_shader_id = sid;
      current.weight += routine_weight;
      current.groups.emplace_back(make_shader_group(sid, routine));
    }
    if (!current.groups.empty()) {
      chunks.emplace_back(std::move(current));
    }
    if (chunks.size() > 1u) {
      const auto emit_dispatcher = [&]() noexcept {
        const UInt shader_index = request.shader_data.shader & shader_mask;
        const auto emit_range =
            [&](auto &&self, std::size_t lo, std::size_t hi) noexcept -> void {
          if (hi - lo == 1u) {
            const auto &chunk = chunks[lo];
            $outline_when_with_name(should_outline_chunks,
                                    "svm_eval_nodes_chunk") {
              if (chunk.groups.size() == 1u &&
                  chunk.groups.front().shader_ids.size() == 1u) {
                using ::operator==;
                $if(shader_index ==
                    def<luisa::uint>(chunk.groups.front().shader_ids.front())) {
                  emit_jit_group_body(request, chunk.groups.front(),
                                      shader_index);
                };
              } else {
                $switch(shader_index) {
                  for (const auto &group : chunk.groups) {
                    luisa::compute::detail::SwitchCaseStmtBuilder{
                        luisa::span<const std::uint32_t>{group.shader_ids}} %
                        [&]() noexcept {
                          emit_jit_group_body(request, group, shader_index);
                        };
                  }
                  $default {};
                };
              }
            };
            return;
          }
          const std::size_t mid = lo + (hi - lo) / 2u;
          $if(shader_index <= def<luisa::uint>(chunks[mid - 1u].max_shader_id)) {
            self(self, lo, mid);
          }
          $else {
            self(self, mid, hi);
          };
        };
        emit_range(emit_range, 0u, chunks.size());
      };
      if (request.outline_chunk_dispatcher) {
        $outline_when_with_name(should_outline_chunks, "svm_eval_nodes") {
          emit_dispatcher();
        };
      } else {
        emit_dispatcher();
      }
      return;
    }
  }

  $outline_with_name("svm_eval_nodes") {
    if (groups.empty()) {
      return;
    }
    const UInt shader_index = request.shader_data.shader & shader_mask;
    if (groups.size() == 1u && active_empty_count == 0u) {
      emit_jit_group_body(request, groups.front(), shader_index);
      return;
    }
    $switch(shader_index) {
      for (const auto &group : groups) {
        luisa::compute::detail::SwitchCaseStmtBuilder{
            luisa::span<const std::uint32_t>{group.shader_ids}} %
            [&]() noexcept {
              emit_jit_group_body(request, group, shader_index);
            };
      }
      $default {};
    };
  };
}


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
  const auto resolved = resolve_svm_backend_strategy(request, preferred);
  svm_translator_for(resolved).translate(request);
}

} // namespace psycles::luisa_backend::cycles_svm
