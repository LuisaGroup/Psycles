#include "cycles_svm_translator_internal.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <optional>
#include <span>
#include <utility>

#include <luisa/core/logging.h>

namespace psycles::luisa_backend::cycles_svm {
namespace translator_internal {

using namespace luisa::compute;
using namespace compiler::cycles_svm;

namespace {

[[nodiscard]] WordMergeKind classify_word_merge(
    ShaderNodeType opcode,
    std::span<const std::uint32_t> wa,
    std::span<const std::uint32_t> wb,
    std::size_t word_idx,
    const CondStackOffsetMask &cond_offsets,
    bool shadow_eval_only,
    const DirectImageSlotQueryFn &slot_query) noexcept {
  if (wa[word_idx] == wb[word_idx]) {
    return WordMergeKind::identical;
  }
  const auto both_literal_float = [&](std::size_t idx) noexcept {
    return idx < wa.size() && idx < wb.size() &&
           !is_svm_input_stack_offset(wa[idx]) &&
           !is_svm_input_stack_offset(wb[idx]);
  };
  const auto both_input_float3_literal = [&](std::size_t base) noexcept {
    return base + 2u < wa.size() && base + 2u < wb.size() &&
           both_literal_float(base) && both_literal_float(base + 1u) &&
           both_literal_float(base + 2u);
  };
  const auto in_range = [](std::size_t idx, std::size_t lo,
                           std::size_t hi_incl) noexcept {
    return idx >= lo && idx <= hi_incl;
  };
  const auto float3_base_if_in = [&](std::size_t idx, std::size_t lo,
                                     std::size_t hi_incl) noexcept
      -> std::optional<std::size_t> {
    if (idx < lo || idx > hi_incl) {
      return std::nullopt;
    }
    const auto rel = idx - lo;
    return lo + (rel / 3u) * 3u;
  };

  switch (opcode) {
    case NODE_TEX_IMAGE:
    case NODE_TEX_IMAGE_DERIVATIVE: {
      if (word_idx == 0u && slot_query) {
        const auto id_a = std::bit_cast<std::int32_t>(wa[0u]);
        const auto id_b = std::bit_cast<std::int32_t>(wb[0u]);
        const auto info_a = slot_query(id_a);
        const auto info_b = slot_query(id_b);
        if (info_a && info_b && info_a->channel_mode == info_b->channel_mode) {
          return WordMergeKind::param_direct_image_slot;
        }
      }
      return WordMergeKind::incompatible;
    }
    case NODE_VALUE_F:
    case NODE_VALUE_F_DERIVATIVE: {
      if (word_idx == 0u && wa.size() >= 2u && !cond_offsets.contains(wa[1u] & 0xffu)) {
        return WordMergeKind::param_raw;
      }
      return WordMergeKind::incompatible;
    }
    case NODE_VALUE_V:
    case NODE_VALUE_V_DERIVATIVE:
      return in_range(word_idx, 1u, 3u) ? WordMergeKind::param_raw
                                        : WordMergeKind::incompatible;
    case NODE_CLOSURE_SET_WEIGHT:
      return in_range(word_idx, 0u, 2u) ? WordMergeKind::param_raw
                                        : WordMergeKind::incompatible;
    case NODE_EMISSION_WEIGHT:
      if (word_idx <= 2u) {
        return both_input_float3_literal(0u) ? WordMergeKind::param_raw
                                             : WordMergeKind::incompatible;
      }
      if (word_idx == 3u && both_literal_float(3u)) {
        return WordMergeKind::param_raw;
      }
      return WordMergeKind::incompatible;
    case NODE_CLOSURE_BSDF: {
      constexpr std::size_t h = sizeof(SVMNodeClosureBsdf) / sizeof(std::uint32_t);
      if (word_idx < h || wa[0u] != wb[0u] || wa[1u] != wb[1u]) {
        return WordMergeKind::incompatible;
      }
      const auto ct = static_cast<ClosureType>(wa[0u]);
      const std::size_t r = word_idx - h;
      switch (ct) {
        case CLOSURE_BSDF_DIFFUSE_ID: {
          if (r <= 2u) {
            return both_input_float3_literal(h) ? WordMergeKind::param_raw
                                                : WordMergeKind::incompatible;
          }
          if (r == 3u && both_literal_float(h + 3u)) {
            const float ra = decode_bits_as_float(wa[h + 3u]);
            const float rb = decode_bits_as_float(wb[h + 3u]);
            if (!std::isnan(ra) && !std::isnan(rb) &&
                (ra < 1.0e-5f) == (rb < 1.0e-5f)) {
              return WordMergeKind::param_raw;
            }
          }
          return WordMergeKind::incompatible;
        }
        case CLOSURE_BSDF_MICROFACET_GGX_ID:
        case CLOSURE_BSDF_MICROFACET_BECKMANN_ID:
        case CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID:
        case CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID: {
          if (r <= 2u) {
            return both_input_float3_literal(h) ? WordMergeKind::param_raw
                                                : WordMergeKind::incompatible;
          }
          if (in_range(r, 3u, 5u) && both_literal_float(word_idx)) {
            return WordMergeKind::param_raw;
          }
          return WordMergeKind::incompatible;
        }
        case CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID:
        case CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID:
        case CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID: {
          if (r <= 2u) {
            return both_input_float3_literal(h) ? WordMergeKind::param_raw
                                                : WordMergeKind::incompatible;
          }
          if ((r == 3u || r == 4u || r == 6u) && both_literal_float(word_idx)) {
            return WordMergeKind::param_raw;
          }
          return WordMergeKind::incompatible;
        }
        case CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID:
        case CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID:
          return (r <= 1u && both_literal_float(word_idx))
                     ? WordMergeKind::param_raw
                     : WordMergeKind::incompatible;
        case CLOSURE_BSDF_TRANSLUCENT_ID:
        case CLOSURE_BSDF_ASHIKHMIN_VELVET_ID:
          return (r == 0u && both_literal_float(word_idx))
                     ? WordMergeKind::param_raw
                     : WordMergeKind::incompatible;
        case CLOSURE_BSDF_PRINCIPLED_ID: {
          if (r == 1u) {
            if (!both_literal_float(word_idx)) {
              return WordMergeKind::incompatible;
            }
            const float va = decode_bits_as_float(wa[word_idx]);
            const float vb = decode_bits_as_float(wb[word_idx]);
            if (std::isfinite(va) && std::isfinite(vb) &&
                (va > 1.0f) == (vb > 1.0f)) {
              return WordMergeKind::param_raw;
            }
            return WordMergeKind::incompatible;
          }
          if (r == 11u) {
            if (!both_literal_float(word_idx)) {
              return WordMergeKind::incompatible;
            }
            if (shadow_eval_only) {
              const float va = decode_bits_as_float(wa[word_idx]);
              const float vb = decode_bits_as_float(wb[word_idx]);
              if (std::isnan(va) || std::isnan(vb) ||
                  (va >= 1.0f) != (vb >= 1.0f)) {
                return WordMergeKind::incompatible;
              }
            }
            return WordMergeKind::param_raw;
          }
          if (r == 6u) {
            if (!both_literal_float(word_idx)) {
              return WordMergeKind::incompatible;
            }
            if (shadow_eval_only) {
              const float va = decode_bits_as_float(wa[word_idx]);
              const float vb = decode_bits_as_float(wb[word_idx]);
              if (std::isnan(va) || std::isnan(vb) ||
                  (va <= 0.0f) != (vb <= 0.0f)) {
                return WordMergeKind::incompatible;
              }
            }
            return WordMergeKind::param_raw;
          }
          if (in_range(r, 8u, 10u) || in_range(r, 20u, 22u) ||
              in_range(r, 24u, 26u) || in_range(r, 28u, 30u) ||
              in_range(r, 34u, 36u)) {
            const auto base = float3_base_if_in(r, r <= 10u ? 8u
                                                   : (r <= 22u ? 20u
                                                      : (r <= 26u ? 24u
                                                         : (r <= 30u ? 28u
                                                                     : 34u))),
                                                36u);
            if (base && both_input_float3_literal(h + *base)) {
              return WordMergeKind::param_raw;
            }
            return WordMergeKind::incompatible;
          }
          if ((in_range(r, 2u, 5u) || r == 7u || r == 12u || r == 18u ||
               r == 19u || r == 23u || r == 27u || r == 31u || r == 32u ||
               in_range(r, 37u, 39u) || r == 41u) &&
              both_literal_float(word_idx)) {
            return WordMergeKind::param_raw;
          }
          return WordMergeKind::incompatible;
        }
        default:
          return WordMergeKind::incompatible;
      }
    }
    case NODE_NORMAL_MAP:
      if (in_range(word_idx, 5u, 7u)) {
        return both_input_float3_literal(5u) ? WordMergeKind::param_raw
                                             : WordMergeKind::incompatible;
      }
      return (word_idx == 8u && both_literal_float(8u))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_MAPPING:
    case NODE_MAPPING_DERIVATIVE:
      if (const auto base = float3_base_if_in(word_idx, 1u, 12u)) {
        if (in_range(word_idx, 7u, 9u) &&
            (((wa[word_idx] & 0x7fffffffu) == 0u) !=
             ((wb[word_idx] & 0x7fffffffu) == 0u))) {
          return WordMergeKind::incompatible;
        }
        return both_input_float3_literal(*base) ? WordMergeKind::param_raw
                                                : WordMergeKind::incompatible;
      }
      return WordMergeKind::incompatible;
    case NODE_MATH:
      return (in_range(word_idx, 1u, 3u) && both_literal_float(word_idx))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_VECTOR_MATH:
    case NODE_VECTOR_MATH_DERIVATIVE:
      if (const auto base = float3_base_if_in(word_idx, 1u, 9u)) {
        return both_input_float3_literal(*base) ? WordMergeKind::param_raw
                                                : WordMergeKind::incompatible;
      }
      return (word_idx == 10u && both_literal_float(10u))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_MIX:
    case NODE_MIX_COLOR:
      if (const auto base = float3_base_if_in(word_idx, 1u, 6u)) {
        return both_input_float3_literal(*base) ? WordMergeKind::param_raw
                                                : WordMergeKind::incompatible;
      }
      return (word_idx == 7u && both_literal_float(7u))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_MIX_FLOAT:
      return (word_idx <= 2u && both_literal_float(word_idx))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_MIX_VECTOR:
      if (const auto base = float3_base_if_in(word_idx, 0u, 5u)) {
        return both_input_float3_literal(*base) ? WordMergeKind::param_raw
                                                : WordMergeKind::incompatible;
      }
      return (word_idx == 6u && both_literal_float(6u))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_MIX_VECTOR_NON_UNIFORM:
      if (const auto base = float3_base_if_in(word_idx, 0u, 8u)) {
        return both_input_float3_literal(*base) ? WordMergeKind::param_raw
                                                : WordMergeKind::incompatible;
      }
      return WordMergeKind::incompatible;
    case NODE_MAP_RANGE:
      return (in_range(word_idx, 1u, 6u) && both_literal_float(word_idx))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_VECTOR_MAP_RANGE:
      if (const auto base = float3_base_if_in(word_idx, 2u, 19u)) {
        return both_input_float3_literal(*base) ? WordMergeKind::param_raw
                                                : WordMergeKind::incompatible;
      }
      return WordMergeKind::incompatible;
    case NODE_CLAMP:
      return (in_range(word_idx, 1u, 3u) && both_literal_float(word_idx))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_GAMMA:
      if (word_idx <= 2u) {
        return both_input_float3_literal(0u) ? WordMergeKind::param_raw
                                             : WordMergeKind::incompatible;
      }
      return (word_idx == 3u && both_literal_float(3u))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_BRIGHTCONTRAST:
      if (word_idx <= 2u) {
        return both_input_float3_literal(0u) ? WordMergeKind::param_raw
                                             : WordMergeKind::incompatible;
      }
      return ((word_idx == 3u || word_idx == 4u) && both_literal_float(word_idx))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_INVERT:
      if (word_idx <= 2u) {
        return both_input_float3_literal(0u) ? WordMergeKind::param_raw
                                             : WordMergeKind::incompatible;
      }
      return (word_idx == 3u && both_literal_float(3u))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_HSV:
      if (word_idx <= 2u) {
        return both_input_float3_literal(0u) ? WordMergeKind::param_raw
                                             : WordMergeKind::incompatible;
      }
      return (in_range(word_idx, 3u, 6u) && both_literal_float(word_idx))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_FRESNEL:
      return (word_idx == 0u && both_literal_float(0u))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_LAYER_WEIGHT:
      return (word_idx == 1u && both_literal_float(1u))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_SET_BUMP:
      if ((word_idx == 0u || word_idx == 1u) && both_literal_float(word_idx)) {
        return WordMergeKind::param_raw;
      }
      return (word_idx == 2u) ? WordMergeKind::param_raw
                              : WordMergeKind::incompatible;
    case NODE_MIX_CLOSURE: {
      if (word_idx == 0u && wa.size() >= 2u && both_literal_float(0u)) {
        const auto w1 = (wa[1u] >> 8u) & 0xffu;
        const auto w2 = (wa[1u] >> 16u) & 0xffu;
        if (!cond_offsets.contains(w1) && !cond_offsets.contains(w2)) {
          return WordMergeKind::param_raw;
        }
      }
      return WordMergeKind::incompatible;
    }
    case NODE_TEX_NOISE:
    case NODE_TEX_VORONOI:
      return (in_range(word_idx, 3u, 10u) && both_literal_float(word_idx))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_TEX_WAVE:
      return (in_range(word_idx, 4u, 9u) && both_literal_float(word_idx))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_TEX_CHECKER:
      if (const auto base = float3_base_if_in(word_idx, 0u, 5u)) {
        return both_input_float3_literal(*base) ? WordMergeKind::param_raw
                                                : WordMergeKind::incompatible;
      }
      return (word_idx == 6u && both_literal_float(6u))
                 ? WordMergeKind::param_raw
                 : WordMergeKind::incompatible;
    case NODE_TEX_BRICK:
      if (const auto base = float3_base_if_in(word_idx, 0u, 8u)) {
        return both_input_float3_literal(*base) ? WordMergeKind::param_raw
                                                : WordMergeKind::incompatible;
      }
      if (in_range(word_idx, 9u, 14u) && both_literal_float(word_idx)) {
        return WordMergeKind::param_raw;
      }
      if (word_idx == 15u || word_idx == 16u) {
        return WordMergeKind::param_raw;
      }
      return WordMergeKind::incompatible;
    default:
      return WordMergeKind::incompatible;
  }
}

[[nodiscard]] bool can_merge_inst_structurally(
    std::span<const std::uint32_t> words,
    const SvmInstructionIr &lhs,
    const SvmInstructionIr &rhs,
    const CondStackOffsetMask &cond_offsets,
    bool shadow_eval_only,
    const DirectImageSlotQueryFn &slot_query,
    std::size_t leaf_idx,
    luisa::vector<std::uint64_t> *out_diff_keys = nullptr) noexcept {
  if (lhs.opcode != rhs.opcode ||
      lhs.payload_word_count != rhs.payload_word_count ||
      lhs.specialization != rhs.specialization) {
    return false;
  }
  const auto a_end =
      static_cast<std::size_t>(lhs.payload_offset) + lhs.payload_word_count;
  const auto b_end =
      static_cast<std::size_t>(rhs.payload_offset) + rhs.payload_word_count;
  if (a_end > words.size() || b_end > words.size()) {
    return lhs.payload_offset == rhs.payload_offset;
  }
  const auto wa = words.subspan(lhs.payload_offset, lhs.payload_word_count);
  const auto wb = words.subspan(rhs.payload_offset, rhs.payload_word_count);
  for (std::size_t w = 0u; w < wa.size(); ++w) {
    if (wa[w] == wb[w]) {
      continue;
    }
    const auto kind = classify_word_merge(
        lhs.opcode, wa, wb, w, cond_offsets, shadow_eval_only, slot_query);
    if (kind == WordMergeKind::incompatible) {
      return false;
    }
    if (out_diff_keys != nullptr) {
      out_diff_keys->emplace_back(
          (static_cast<std::uint64_t>(leaf_idx) << 32u) |
          static_cast<std::uint64_t>(w));
    }
  }
  return true;
}

[[nodiscard]] bool can_merge_block_structurally_impl(
    std::span<const std::uint32_t> words,
    const SvmBlockIr &lhs,
    const SvmBlockIr &rhs,
    const CondStackOffsetMask &cond_offsets,
    bool shadow_eval_only,
    const DirectImageSlotQueryFn &slot_query,
    std::size_t &leaf_idx,
    luisa::vector<std::uint64_t> *out_diff_keys) noexcept {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (std::size_t i = 0u; i < lhs.size(); ++i) {
    const auto &a = lhs[i];
    const auto &b = rhs[i];
    if (a.is_conditional != b.is_conditional) {
      return false;
    }
    if (a.is_conditional) {
      if (a.jump_if_one != b.jump_if_one ||
          a.cond_stack_offset != b.cond_stack_offset ||
          !can_merge_block_structurally_impl(
              words, a.children, b.children, cond_offsets, shadow_eval_only,
              slot_query, leaf_idx, out_diff_keys)) {
        return false;
      }
      continue;
    }
    if (!can_merge_inst_structurally(
            words, a.instruction, b.instruction, cond_offsets, shadow_eval_only,
            slot_query, leaf_idx, out_diff_keys)) {
      return false;
    }
    ++leaf_idx;
  }
  return true;
}


} // namespace

[[nodiscard]] std::size_t count_leaf_ops(const SvmBlockIr &block) noexcept {
  std::size_t total = 0u;
  for (const auto &op : block) {
    if (op.is_conditional) {
      total += count_leaf_ops(op.children);
    } else {
      ++total;
    }
  }
  return total;
}

void flatten_leaf_instructions(
    const SvmBlockIr &block,
    luisa::vector<const SvmInstructionIr *> &out) noexcept {
  for (const auto &op : block) {
    if (op.is_conditional) {
      flatten_leaf_instructions(op.children, out);
    } else {
      out.push_back(&op.instruction);
    }
  }
}


[[nodiscard]] bool try_merge_into_group(
    StructuralShaderGroup &group,
    std::uint32_t sid,
    const SvmBlockIr &routine,
    std::span<const std::uint32_t> host_words,
    bool shadow_eval_only,
    const DirectImageSlotQueryFn &slot_query,
    bool allow_structural) noexcept {
  if (same_linked_svm_block(host_words, *group.representative(), routine)) {
    group.shader_ids.emplace_back(sid);
    group.routines.emplace_back(&routine);
    return true;
  }
  if (!allow_structural || group.shader_ids.empty()) {
    return false;
  }
  if (sid >= group.shader_ids.front() &&
      (sid - group.shader_ids.front()) >= max_group_id_lut_span) {
    return false;
  }
  luisa::vector<std::uint64_t> new_diffs;
  std::size_t leaf_idx = 0u;
  if (!can_merge_block_structurally_impl(
          host_words, *group.representative(), routine, group.cond_offsets,
          shadow_eval_only, slot_query, leaf_idx, &new_diffs)) {
    return false;
  }
  luisa::vector<std::uint64_t> merged_keys = group.varying_keys;
  for (const auto key : new_diffs) {
    if (std::find(merged_keys.begin(), merged_keys.end(), key) ==
        merged_keys.end()) {
      merged_keys.emplace_back(key);
    }
  }
  const auto new_stride = merged_keys.size();
  const auto new_count = group.shader_ids.size() + 1u;
  if (new_stride > max_group_param_stride ||
      new_count * new_stride > max_group_param_lut_words) {
    return false;
  }
  group.shader_ids.emplace_back(sid);
  group.routines.emplace_back(&routine);
  group.varying_keys = std::move(merged_keys);
  return true;
}

[[nodiscard]] StructuralShaderGroup make_shader_group(
    std::uint32_t sid, const SvmBlockIr &routine) noexcept {
  StructuralShaderGroup g;
  g.shader_ids.emplace_back(sid);
  g.routines.emplace_back(&routine);
  g.cond_offsets.collect(routine);
  return g;
}

[[nodiscard]] GroupParameterPlan build_group_parameter_plan(
    const SvmTranslationRequest &req,
    const StructuralShaderGroup &group) noexcept {
  GroupParameterPlan plan{};
  const auto G = group.routines.size();
  if (G <= 1u || group.varying_keys.empty()) {
    return plan;
  }
  const auto host_words = std::span<const std::uint32_t>{req.table.words};
  luisa::vector<luisa::vector<const SvmInstructionIr *>> leaf_insts(G);
  for (std::size_t s = 0u; s < G; ++s) {
    flatten_leaf_instructions(*group.routines[s], leaf_insts[s]);
  }
  const auto K = leaf_insts[0u].size();
  plan.inst_param_indices.resize(K);
  plan.inst_direct_ch_mode.resize(K, std::nullopt);

  struct ParamSource {
    std::size_t leaf_idx{};
    std::size_t word_idx{};
    bool direct_image_slot{};
  };
  luisa::vector<ParamSource> sources;

  for (std::size_t k = 0u; k < K; ++k) {
    const auto *inst0 = leaf_insts[0u][k];
    const auto wc = inst0->payload_word_count;
    bool inst_has_any_param = false;
    luisa::vector<std::uint32_t> indices(wc, ~0u);
    for (std::size_t w = 0u; w < wc; ++w) {
      const auto word0 = host_words[inst0->payload_offset + w];
      bool differs = false;
      for (std::size_t s = 1u; s < G; ++s) {
        if (host_words[leaf_insts[s][k]->payload_offset + w] != word0) {
          differs = true;
          break;
        }
      }
      if (!differs) {
        continue;
      }
      inst_has_any_param = true;
      const bool is_direct_img =
          (inst0->opcode == NODE_TEX_IMAGE ||
           inst0->opcode == NODE_TEX_IMAGE_DERIVATIVE) &&
          w == 0u;
      if (is_direct_img) {
        const auto info0 = req.kernel_globals.direct_image_slot_info(
            std::bit_cast<std::int32_t>(word0));
        LUISA_ASSERT(
            info0.has_value(),
            "Parameterized NODE_TEX_IMAGE missing DirectImageSlotInfo.");
        plan.inst_direct_ch_mode[k] = info0->channel_mode;
      }
      indices[w] = static_cast<std::uint32_t>(sources.size());
      sources.push_back(ParamSource{
          .leaf_idx = k,
          .word_idx = w,
          .direct_image_slot = is_direct_img});
    }
    if (inst_has_any_param) {
      plan.inst_param_indices[k] = std::move(indices);
    }
  }

  plan.param_stride = sources.size();
  if (plan.param_stride == 0u) {
    plan.inst_param_indices.clear();
    plan.inst_direct_ch_mode.clear();
    return plan;
  }
  plan.param_data.resize(G * plan.param_stride);
  for (std::size_t s = 0u; s < G; ++s) {
    for (std::size_t p = 0u; p < plan.param_stride; ++p) {
      const auto &src = sources[p];
      const auto raw =
          host_words[leaf_insts[s][src.leaf_idx]->payload_offset + src.word_idx];
      if (src.direct_image_slot) {
        const auto info = req.kernel_globals.direct_image_slot_info(
            std::bit_cast<std::int32_t>(raw));
        LUISA_ASSERT(
            info.has_value(),
            "Parameterized NODE_TEX_IMAGE shader {} missing DirectImageSlotInfo.",
            group.shader_ids[s]);
        plan.param_data[s * plan.param_stride + p] = info->texture_slot;
      } else {
        plan.param_data[s * plan.param_stride + p] = raw;
      }
    }
  }
  return plan;
}

std::uint64_t dynamic_param_word_mask(
    const SvmInstructionIr &inst,
    std::span<const std::uint32_t> host_words,
    bool shadow_eval_only) noexcept {
  const auto end =
      static_cast<std::size_t>(inst.payload_offset) + inst.payload_word_count;
  if (end > host_words.size() || inst.payload_word_count == 0u) {
    return 0ull;
  }
  const auto wa = host_words.subspan(
      static_cast<std::size_t>(inst.payload_offset),
      static_cast<std::size_t>(inst.payload_word_count));
  // The analytic sky's coefficients and the LUT sky's radiance and angles
  // are uniform data. Keep the model, stack layout and texture ID static.
  // Otherwise editing the sun bakes a new copy of every path stage that
  // evaluates the world, even when the graph and bindings are unchanged.
  if (inst.opcode == NODE_TEX_SKY) {
    constexpr auto first = sizeof(SVMNodeTexSky) / sizeof(std::uint32_t);
    constexpr auto analytic = sizeof(SVMNodeTexSkyPreethamData) / sizeof(std::uint32_t);
    constexpr auto lut = offsetof(SVMNodeTexSkyNishitaData, texture_id) / sizeof(std::uint32_t);
    static_assert(first + analytic < 64u && first + lut < 64u);
    const auto count = wa[0] == NODE_SKY_PREETHAM || wa[0] == NODE_SKY_HOSEK
                           ? analytic : lut;
    return wa.size() >= first + count ? ((1ull << count) - 1ull) << first : 0ull;
  }
  const auto is_lit = [&](std::size_t idx) noexcept {
    return idx < wa.size() && !is_svm_input_stack_offset(wa[idx]);
  };
  const auto is_lit_vec3 = [&](std::size_t base) noexcept {
    return base + 2u < wa.size() && is_lit(base) && is_lit(base + 1u) &&
           is_lit(base + 2u);
  };
  const auto in_range = [](std::size_t idx, std::size_t lo,
                           std::size_t hi_incl) noexcept {
    return idx >= lo && idx <= hi_incl;
  };
  const std::size_t n = std::min<std::size_t>(wa.size(), 64u);
  std::uint64_t mask = 0ull;
  for (std::size_t w = 0u; w < n; ++w) {
    bool is_dyn = false;
    switch (inst.opcode) {
      case NODE_VALUE_F:
      case NODE_VALUE_F_DERIVATIVE:
        is_dyn = (w == 0u);
        break;
      case NODE_VALUE_V:
      case NODE_VALUE_V_DERIVATIVE:
        is_dyn = in_range(w, 1u, 3u);
        break;
      case NODE_CLOSURE_SET_WEIGHT:
        is_dyn = (w <= 2u);
        break;
      case NODE_EMISSION_WEIGHT:
        is_dyn = (w <= 2u) ? is_lit_vec3(0u) : (w == 3u && is_lit(3u));
        break;
      case NODE_CLOSURE_BSDF: {
        constexpr std::size_t h = sizeof(SVMNodeClosureBsdf) / sizeof(std::uint32_t);
        if (w >= h && !wa.empty()) {
          const auto ct = static_cast<ClosureType>(wa[0u]);
          const std::size_t r = w - h;
          switch (ct) {
            case CLOSURE_BSDF_DIFFUSE_ID:
              is_dyn = (r <= 2u) ? is_lit_vec3(h) : (r == 3u && is_lit(w));
              break;
            case CLOSURE_BSDF_MICROFACET_GGX_ID:
            case CLOSURE_BSDF_MICROFACET_BECKMANN_ID:
            case CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID:
            case CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID:
              is_dyn = (r <= 2u) ? is_lit_vec3(h)
                                 : (in_range(r, 3u, 5u) && is_lit(w));
              break;
            case CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID:
            case CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID:
            case CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID:
              is_dyn = (r <= 2u)
                           ? is_lit_vec3(h)
                           : ((r == 3u || r == 4u || r == 6u) && is_lit(w));
              break;
            case CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID:
            case CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID:
              is_dyn = (r <= 1u && is_lit(w));
              break;
            case CLOSURE_BSDF_TRANSLUCENT_ID:
            case CLOSURE_BSDF_ASHIKHMIN_VELVET_ID:
              is_dyn = (r == 0u && is_lit(w));
              break;
            case CLOSURE_BSDF_PRINCIPLED_ID:
              if (in_range(r, 8u, 10u) || in_range(r, 20u, 22u) ||
                  in_range(r, 24u, 26u) || in_range(r, 28u, 30u) ||
                  in_range(r, 34u, 36u)) {
                const std::size_t base =
                    r <= 10u ? 8u
                             : (r <= 22u ? 20u
                                         : (r <= 26u ? 24u
                                                     : (r <= 30u ? 28u : 34u)));
                is_dyn = is_lit_vec3(h + base);
              } else if (r == 1u || (!shadow_eval_only && (r == 6u || r == 11u)) ||
                         in_range(r, 2u, 5u) || r == 7u || r == 12u ||
                         r == 18u || r == 19u || r == 23u || r == 27u ||
                         r == 31u || r == 32u || in_range(r, 37u, 39u) ||
                         r == 41u) {
                is_dyn = is_lit(w);
              }
              break;
            default:
              break;
          }
        }
        break;
      }
      case NODE_HSV:
        is_dyn = (w <= 2u) ? is_lit_vec3(0u) : (in_range(w, 3u, 6u) && is_lit(w));
        break;
      case NODE_FRESNEL:
        is_dyn = (w == 0u && is_lit(0u));
        break;
      case NODE_LAYER_WEIGHT:
        is_dyn = (w == 1u && is_lit(1u));
        break;
      case NODE_SET_BUMP:
        is_dyn = ((w == 0u || w == 1u) && is_lit(w));
        break;
      case NODE_NORMAL_MAP:
        is_dyn = in_range(w, 5u, 7u) ? is_lit_vec3(5u) : (w == 8u && is_lit(8u));
        break;
      default:
        break;
    }
    if (is_dyn) {
      mask |= (std::uint64_t{1u} << w);
    }
  }
  return mask;
}


} // namespace translator_internal

using namespace translator_internal;

bool can_merge_svm_blocks_structurally(
    std::span<const std::uint32_t> words,
    const SvmBlockIr &lhs,
    const SvmBlockIr &rhs,
    bool shadow_eval_only,
    const std::function<
        std::optional<DirectImageSlotInfo>(std::int32_t)> &slot_query,
    bool allow_structural) noexcept {
  if (same_linked_svm_block(words, lhs, rhs)) {
    return true;
  }
  if (!allow_structural) {
    return false;
  }
  CondStackOffsetMask cond_offsets;
  cond_offsets.collect(lhs);
  std::size_t leaf_idx = 0u;
  return can_merge_block_structurally_impl(
      words, lhs, rhs, cond_offsets, shadow_eval_only, slot_query, leaf_idx,
      nullptr);
}


} // namespace psycles::luisa_backend::cycles_svm
