#include "cycles_svm_translator_internal.h"

#include <algorithm>
#include <span>

#include <luisa/core/logging.h>

namespace psycles::luisa_backend::cycles_svm {
namespace translator_internal {

using namespace compiler::cycles_svm;

[[nodiscard]] bool can_direct_jit(const SvmTranslationRequest &request) noexcept {
  return request.table.valid && request.table.ir.valid &&
         request.table.ir.shaders.size() ==
             static_cast<std::size_t>(request.table.shader_count);
}


[[nodiscard]] std::size_t svm_block_jit_weight_impl(
    const SvmBlockIr &block, std::uint32_t node_feature_mask,
    bool shadow_eval_only,
    std::span<const std::uint32_t> words) noexcept {
  std::size_t w = 0u;
  for (const auto &op : block) {
    if (op.is_conditional) {
      const auto cw = svm_block_jit_weight_impl(
          op.children, node_feature_mask, shadow_eval_only, words);
      if (cw > 0u) {
        w += 2u + cw;
      }
      continue;
    }
    switch (op.instruction.opcode) {
      case NODE_END:
      case NODE_SHADER_JUMP:
      case NODE_JUMP_IF_ZERO:
      case NODE_JUMP_IF_ONE:
      case NODE_NONE:
      case NODE_PAD1:
        break;
      case NODE_CLOSURE_EMISSION:
      case NODE_CLOSURE_BACKGROUND:
        if (!shadow_eval_only &&
            (node_feature_mask & kernel_feature_node_emission) != 0u) {
          w += 1u;
        }
        break;
      case NODE_CLOSURE_HOLDOUT:
        if (!shadow_eval_only) {
          w += 1u;
        }
        break;
      case NODE_CLOSURE_VOLUME:
      case NODE_VOLUME_COEFFICIENTS:
        if (!shadow_eval_only &&
            (node_feature_mask & kernel_feature_node_volume) != 0u) {
          w += 1u;
        }
        break;
      case NODE_PRINCIPLED_VOLUME:
        if (!shadow_eval_only &&
            (node_feature_mask & kernel_feature_node_volume) != 0u) {
          w += 20u;
        }
        break;
      case NODE_AMBIENT_OCCLUSION:
        if ((node_feature_mask & kernel_feature_node_raytrace) != 0u ||
            node_feature_mask == ~0u) {
          w += 20u;
        }
        break;
      case NODE_BEVEL:
        if ((node_feature_mask & kernel_feature_node_raytrace) != 0u ||
            node_feature_mask == ~0u) {
          w += 24u;
        }
        break;
      case NODE_TEX_VORONOI: w += 36u; break;
      case NODE_TEX_GABOR: w += 32u; break;
      case NODE_RADIAL_TILING: w += 16u; break;
      case NODE_TEX_SKY: w += 16u; break;
      case NODE_CLOSURE_BSDF: {
        if (shadow_eval_only) {
          w += 2u;
        } else {
          const auto bsdf =
              decode_op_payload<SVMNodeClosureBsdf>(op.instruction, words);
          w += (bsdf &&
                static_cast<ClosureType>(bsdf->closure_type) ==
                    CLOSURE_BSDF_PRINCIPLED_ID)
                   ? 80u
                   : 14u;
        }
        break;
      }
      case NODE_TEX_NOISE: w += 12u; break;
      case NODE_TEX_IMAGE_BOX:
      case NODE_TEX_IMAGE_BOX_DERIVATIVE: w += 12u; break;
      case NODE_TEX_BRICK:
      case NODE_TEX_WAVE: w += 10u; break;
      case NODE_TEX_IMAGE:
      case NODE_TEX_IMAGE_DERIVATIVE:
      case NODE_TEX_ENVIRONMENT:
      case NODE_TEX_ENVIRONMENT_DERIVATIVE: w += 5u; break;
      case NODE_NORMAL_MAP:
      case NODE_VECTOR_MATH_DERIVATIVE:
      case NODE_MAPPING_DERIVATIVE: w += 4u; break;
      case NODE_OSL_SCRIPT: w += 40u; break;
      default: w += 1u; break;
    }
  }
  return w;
}

[[nodiscard]] std::size_t count_active_nonempty_shaders(
    const SvmTranslationRequest &request) noexcept {
  if (!can_direct_jit(request)) {
    return 0u;
  }
  const auto shader_count =
      static_cast<std::size_t>(request.table.shader_count);
  const bool has_mask = request.active_shader_mask.size() == shader_count;
  const auto host_words = std::span<const std::uint32_t>{request.table.words};
  std::size_t nonempty = 0u;
  for (std::size_t i = 0u; i < shader_count; ++i) {
    if (has_mask && request.active_shader_mask[i] == 0u) {
      continue;
    }
    const auto &raw =
        request.table.ir.shaders[i].routine_for(request.shader_type);
    if (raw.empty()) {
      continue;
    }
    if (!prune_svm_block_for_eval(raw, host_words, request.shader_type,
                                  request.node_feature_mask,
                                  request.shadow_eval_only)
             .empty()) {
      ++nonempty;
    }
  }
  return nonempty;
}


} // namespace translator_internal

using namespace translator_internal;
using namespace compiler::cycles_svm;

std::size_t svm_block_jit_weight(
    const SvmBlockIr &block, std::uint32_t node_feature_mask) noexcept {
  return svm_block_jit_weight_impl(block, node_feature_mask, false);
}

std::size_t svm_block_jit_weight(
    const SvmBlockIr &block, std::span<const std::uint32_t> words,
    ShaderType shader_type, std::uint32_t node_feature_mask,
    bool shadow_eval_only) noexcept {
  const auto pruned = prune_svm_block_for_eval(
      block, words, shader_type, node_feature_mask, shadow_eval_only);
  return svm_block_jit_weight_impl(pruned, node_feature_mask, shadow_eval_only,
                                   words);
}

std::size_t direct_jit_max_shaders() noexcept {
  return default_auto_direct_jit_max_shaders;
}

std::size_t direct_jit_max_weight() noexcept {
  return default_auto_direct_jit_max_weight;
}


SvmBackendStrategy resolve_svm_backend_strategy(
    const SvmTranslationRequest &request,
    SvmBackendStrategy preferred) noexcept {
  const auto override_strategy = request.backend_override;
  const auto desired = override_strategy != SvmBackendStrategy::auto_select
                           ? override_strategy
                           : preferred;
  if (desired == SvmBackendStrategy::bytecode_vm) {
    return SvmBackendStrategy::bytecode_vm;
  }
  if (!can_direct_jit(request)) {
    return SvmBackendStrategy::bytecode_vm;
  }
  if (desired == SvmBackendStrategy::direct_jit) {
    return SvmBackendStrategy::direct_jit;
  }
  const auto sc = static_cast<std::size_t>(request.table.shader_count);
  const bool has_mask = request.active_shader_mask.size() == sc;
  const auto host_words = std::span<const std::uint32_t>{request.table.words};
  const bool allow_structural =
      request.structural_dedup && !request.dynamic_material_parameters;
  const DirectImageSlotQueryFn slot_query =
      [&request](std::int32_t image_id) noexcept {
        return request.kernel_globals.direct_image_slot_info(image_id);
      };
  luisa::vector<SvmBlockIr> pruned_routines(sc);
  luisa::vector<StructuralShaderGroup> unique_groups;
  std::size_t unique_jit_weight = 0u;
  for (std::size_t i = 0u; i < sc; ++i) {
    if (has_mask && request.active_shader_mask[i] == 0u) {
      continue;
    }
    pruned_routines[i] = prune_svm_block_for_eval(
        request.table.ir.shaders[i].routine_for(request.shader_type),
        host_words, request.shader_type, request.node_feature_mask,
        request.shadow_eval_only);
    const auto &pruned = pruned_routines[i];
    if (pruned.empty()) {
      continue;
    }
    const auto sid = static_cast<std::uint32_t>(i);
    bool merged = false;
    for (auto &g : unique_groups) {
      if (try_merge_into_group(g, sid, pruned, host_words,
                               request.shadow_eval_only, slot_query,
                               allow_structural)) {
        merged = true;
        break;
      }
    }
    if (!merged) {
      unique_jit_weight += svm_block_jit_weight_impl(
          pruned, request.node_feature_mask, request.shadow_eval_only,
          host_words);
      unique_groups.emplace_back(make_shader_group(sid, pruned));
    }
  }
  // A separate dispatcher and bounded shader chunks limit per-function
  // optimizer work. Only relax the default aggregate cap for programs that
  // actually split. Count repeated groups too, as chunk-local deduplication
  // can emit a globally shared group more than once.
  const bool over_budget = unique_groups.size() > request.direct_jit_max_shaders ||
                           unique_jit_weight > request.direct_jit_max_weight;
  const auto chunk_weight = request.max_chunk_jit_weight != 0u
                                ? request.max_chunk_jit_weight : 900u;
  if (over_budget && request.allow_larger_outlined_programs &&
      request.outline_chunk_dispatcher &&
      request.max_groups_per_outlined_chunk > 0u &&
      !request.outline_chunk_groups_override &&
      !request.outline_chunk_weight_override &&
      (unique_groups.size() > request.max_groups_per_outlined_chunk ||
       (unique_groups.size() > 1u && unique_jit_weight > chunk_weight))) {
    constexpr std::size_t scale = 4u;
    std::size_t remaining_groups = scale * default_auto_direct_jit_max_shaders;
    std::size_t remaining_weight = scale * default_auto_direct_jit_max_weight;
    for (const auto &routine : pruned_routines) {
      if (routine.empty()) { continue; }
      const auto weight = svm_block_jit_weight_impl(
          routine, request.node_feature_mask, request.shadow_eval_only, host_words);
      if (remaining_groups == 0u || weight > request.direct_jit_max_weight ||
          weight > remaining_weight) {
        return SvmBackendStrategy::bytecode_vm;
      }
      --remaining_groups;
      remaining_weight -= weight;
    }
    return SvmBackendStrategy::direct_jit;
  }
  if (unique_groups.size() > request.direct_jit_max_shaders) {
    return SvmBackendStrategy::bytecode_vm;
  }
  const auto max_weight = request.direct_jit_max_weight;
  if (unique_jit_weight > max_weight) {
    LUISA_INFO("Cycles SVM auto_select: falling back to BytecodeVm "
               "(unique_groups={}, unique_jit_weight={}, limit={}).",
               unique_groups.size(), unique_jit_weight, max_weight);
    return SvmBackendStrategy::bytecode_vm;
  }
  return SvmBackendStrategy::direct_jit;
}


} // namespace psycles::luisa_backend::cycles_svm
