#include "cycles_svm_translator_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <optional>
#include <span>

namespace psycles::luisa_backend::cycles_svm::translator_internal {

using namespace compiler::cycles_svm;

[[nodiscard]] bool is_op_enabled_for_mask(
    const SvmOpIr &op, ShaderType shader_type, std::uint32_t node_feature_mask,
    bool shadow_eval_only) noexcept {
  const auto opcode = op.instruction.opcode;
  switch (opcode) {
    case NODE_END:
    case NODE_SHADER_JUMP:
    case NODE_JUMP_IF_ZERO:
    case NODE_JUMP_IF_ONE:
    case NODE_NONE:
    case NODE_PAD1:
      return false;
    case NODE_CLOSURE_EMISSION:
    case NODE_CLOSURE_BACKGROUND:
      return !shadow_eval_only &&
             (node_feature_mask & kernel_feature_node_emission) != 0u;
    case NODE_CLOSURE_HOLDOUT:
      return !shadow_eval_only;
    case NODE_CLOSURE_VOLUME:
    case NODE_VOLUME_COEFFICIENTS:
    case NODE_PRINCIPLED_VOLUME:
      return !shadow_eval_only &&
             (node_feature_mask & kernel_feature_node_volume) != 0u &&
             shader_type == SHADER_TYPE_VOLUME;
    case NODE_CLOSURE_SET_NORMAL:
      return (node_feature_mask & kernel_feature_node_bump) != 0u;
    case NODE_ENTER_BUMP_EVAL:
    case NODE_LEAVE_BUMP_EVAL:
      return (node_feature_mask & kernel_feature_node_bump_state) != 0u;
    case NODE_AOV_START:
    case NODE_AOV_COLOR:
    case NODE_AOV_VALUE:
      return !shadow_eval_only &&
             (node_feature_mask & kernel_feature_node_aov) != 0u;
    case NODE_AMBIENT_OCCLUSION:
    case NODE_BEVEL:
      return !shadow_eval_only &&
             (node_feature_mask & kernel_feature_node_raytrace) != 0u;
    default:
      return true;
  }
}


namespace {

[[nodiscard]] bool is_const_float_ge(SVMInputFloat in,
                                     float threshold) noexcept {
  if ((in.bits >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
    return false;
  }
  float value = 0.0f;
  std::memcpy(&value, &in.bits, sizeof(value));
  return !std::isnan(value) && value >= threshold;
}

[[nodiscard]] bool is_const_float_le(SVMInputFloat in,
                                     float threshold) noexcept {
  if ((in.bits >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
    return false;
  }
  float value = 0.0f;
  std::memcpy(&value, &in.bits, sizeof(value));
  return !std::isnan(value) && value <= threshold;
}

struct SvmLivenessState {
  std::array<bool, SVM_STACK_SIZE> stack{};
  bool closure_weight{false};
  bool normal{false};

  void mark_all() noexcept {
    stack.fill(true);
    closure_weight = true;
    normal = true;
  }

  void merge_from(const SvmLivenessState &other) noexcept {
    for (std::size_t i = 0u; i < SVM_STACK_SIZE; ++i) {
      stack[i] = stack[i] || other.stack[i];
    }
    closure_weight = closure_weight || other.closure_weight;
    normal = normal || other.normal;
  }

  [[nodiscard]] bool any_slot(SVMStackOffset off,
                              std::uint32_t count = 1u) const noexcept {
    if (off >= SVM_STACK_INVALID || count == 0u) {
      return false;
    }
    const std::size_t begin = off;
    const std::size_t end =
        std::min<std::size_t>(begin + count, SVM_STACK_INVALID);
    for (std::size_t i = begin; i < end; ++i) {
      if (stack[i]) {
        return true;
      }
    }
    return false;
  }

  void read_slot(SVMStackOffset off, std::uint32_t count = 1u) noexcept {
    if (off >= SVM_STACK_INVALID || count == 0u) {
      return;
    }
    const std::size_t begin = off;
    const std::size_t end =
        std::min<std::size_t>(begin + count, SVM_STACK_INVALID);
    for (std::size_t i = begin; i < end; ++i) {
      stack[i] = true;
    }
  }

  void kill_slot(SVMStackOffset off, std::uint32_t count = 1u) noexcept {
    if (off >= SVM_STACK_INVALID || count == 0u) {
      return;
    }
    const std::size_t begin = off;
    const std::size_t end =
        std::min<std::size_t>(begin + count, SVM_STACK_INVALID);
    for (std::size_t i = begin; i < end; ++i) {
      stack[i] = false;
    }
  }

  void read_input(SVMInputFloat in, std::uint32_t count = 1u) noexcept {
    if ((in.bits >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
      read_slot(static_cast<SVMStackOffset>(in.bits & 0xffu), count);
    }
  }

  void read_input3(SVMInputFloat3 in, std::uint32_t count = 3u) noexcept {
    if ((in.x.bits >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
      read_slot(static_cast<SVMStackOffset>(in.x.bits & 0xffu), count);
    }
  }
};

void filter_enabled_block(const SvmBlockIr &in_block, ShaderType shader_type,
                          std::uint32_t node_feature_mask,
                          bool shadow_eval_only,
                          SvmBlockIr &out_block) noexcept {
  out_block.clear();
  out_block.reserve(in_block.size());
  for (const auto &op : in_block) {
    if (op.is_conditional) {
      SvmOpIr filtered = op;
      filtered.children.clear();
      filter_enabled_block(op.children, shader_type, node_feature_mask,
                           shadow_eval_only, filtered.children);
      if (!filtered.children.empty()) {
        out_block.emplace_back(std::move(filtered));
      }
      continue;
    }
    if (is_op_enabled_for_mask(op, shader_type, node_feature_mask,
                               shadow_eval_only)) {
      out_block.push_back(op);
    }
  }
}

[[nodiscard]] bool is_principled_shadow_thin_wall_inactive(
    const SVMNodePrincipledBsdfData &data) noexcept {
  if (data.thin_wall.offset == SVM_STACK_INVALID && data.thin_wall.value == 0) {
    return true;
  }
  return is_const_float_le(data.transmission_weight, 0.0f);
}

[[nodiscard]] bool is_principled_shadow_opaque(
    const SVMNodePrincipledBsdfData &data) noexcept {
  return is_principled_shadow_thin_wall_inactive(data) &&
         is_const_float_ge(data.alpha, 1.0f);
}

void run_shadow_dce_block(const SvmBlockIr &in_block,
                          std::span<const std::uint32_t> words,
                          SvmLivenessState &live,
                          SvmBlockIr &out_block) noexcept {
  luisa::vector<SvmOpIr> reversed;
  reversed.reserve(in_block.size());

  for (auto it = in_block.rbegin(); it != in_block.rend(); ++it) {
    const auto &op = *it;
    if (op.is_conditional) {
      SvmLivenessState child_live = live;
      SvmBlockIr pruned_children;
      run_shadow_dce_block(op.children, words, child_live, pruned_children);
      if (!pruned_children.empty()) {
        SvmOpIr kept = op;
        kept.children = std::move(pruned_children);
        live.merge_from(child_live);
        live.read_slot(op.cond_stack_offset, 1u);
        reversed.emplace_back(std::move(kept));
      }
      continue;
    }

    const auto &inst = op.instruction;
    const auto keep_unknown = [&]() noexcept {
      live.mark_all();
      reversed.push_back(op);
    };

    switch (inst.opcode) {
      case NODE_END:
      case NODE_SHADER_JUMP:
      case NODE_JUMP_IF_ZERO:
      case NODE_JUMP_IF_ONE:
      case NODE_NONE:
      case NODE_PAD1:
      case NODE_CLOSURE_EMISSION:
      case NODE_CLOSURE_BACKGROUND:
      case NODE_CLOSURE_HOLDOUT:
      case NODE_CLOSURE_VOLUME:
      case NODE_VOLUME_COEFFICIENTS:
      case NODE_PRINCIPLED_VOLUME:
      case NODE_AOV_START:
      case NODE_AOV_COLOR:
      case NODE_AOV_VALUE:
      case NODE_BEVEL:
        break;

      case NODE_CLOSURE_BSDF: {
        const auto bsdf = decode_op_payload<SVMNodeClosureBsdf>(inst, words);
        if (!bsdf) {
          keep_unknown();
          break;
        }
        constexpr std::size_t hdr_words =
            sizeof(SVMNodeClosureBsdf) / sizeof(std::uint32_t);
        const auto ct = static_cast<ClosureType>(bsdf->closure_type);
        if (ct == CLOSURE_BSDF_TRANSPARENT_ID) {
          live.read_slot(bsdf->mix_weight_offset, 1u);
          live.closure_weight = true;
          reversed.push_back(op);
        } else if (ct == CLOSURE_BSDF_RAY_PORTAL_ID) {
          const auto portal = decode_op_payload<SVMNodeRayPortalBsdfData>(
              inst, words, hdr_words);
          if (!portal) {
            keep_unknown();
            break;
          }
          live.read_slot(bsdf->mix_weight_offset, 1u);
          live.closure_weight = true;
          live.read_input3(portal->direction, 3u);
          live.read_slot(portal->position_offset, 3u);
          live.normal = true;
          reversed.push_back(op);
        } else if (ct == CLOSURE_BSDF_PRINCIPLED_ID) {
          const auto p = decode_op_payload<SVMNodePrincipledBsdfData>(
              inst, words, hdr_words);
          if (!p) {
            keep_unknown();
            break;
          }
          if (!is_principled_shadow_thin_wall_inactive(*p)) {
            keep_unknown();
          } else if (!is_const_float_ge(p->alpha, 1.0f)) {
            live.read_slot(bsdf->mix_weight_offset, 1u);
            live.read_input(p->alpha, 1u);
            reversed.push_back(op);
          }
        } else {
          switch (ct) {
            case CLOSURE_BSDF_DIFFUSE_ID:
            case CLOSURE_BSDF_TRANSLUCENT_ID:
            case CLOSURE_BSDF_ASHIKHMIN_VELVET_ID:
            case CLOSURE_BSDF_SHEEN_ID:
            case CLOSURE_BSDF_PHYSICAL_CONDUCTOR:
            case CLOSURE_BSDF_F82_CONDUCTOR:
            case CLOSURE_BSDF_MICROFACET_GGX_ID:
            case CLOSURE_BSDF_MICROFACET_BECKMANN_ID:
            case CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID:
            case CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID:
            case CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID:
            case CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID:
            case CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID:
            case CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID:
            case CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID:
            case CLOSURE_BSDF_SCATTERING_DIELECTRIC_ID:
            case CLOSURE_BSDF_SCATTERING_THIN_DIELECTRIC_ID:
            case CLOSURE_BSDF_SCATTERING_CONDUCTOR_ID:
            case CLOSURE_BSDF_SCATTERING_COATED_DIFFUSE_ID:
            case CLOSURE_BSDF_SCATTERING_COATED_CONDUCTOR_ID:
            case CLOSURE_BSDF_SCATTERING_FIBER_ID:
            case CLOSURE_BSDF_SCATTERING_SUBSURFACE_ID:
            case CLOSURE_BSDF_SCATTERING_DIFFUSE_TRANSMISSION_ID:
            case CLOSURE_BSDF_MEASURED_ID:
            case CLOSURE_BSDF_GLOSSY_TOON_ID:
            case CLOSURE_BSDF_DIFFUSE_TOON_ID:
            case CLOSURE_BSDF_HAIR_REFLECTION_ID:
            case CLOSURE_BSDF_HAIR_TRANSMISSION_ID:
            case CLOSURE_BSDF_HAIR_CHIANG_ID:
            case CLOSURE_BSDF_HAIR_HUANG_ID:
            case CLOSURE_BSSRDF_BURLEY_ID:
            case CLOSURE_BSSRDF_RANDOM_WALK_ID:
            case CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID:
            case CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID:
              break;
            default:
              keep_unknown();
              break;
          }
        }
        break;
      }

      case NODE_CLOSURE_SET_WEIGHT: {
        if (live.closure_weight) {
          live.closure_weight = false;
          reversed.push_back(op);
        }
        break;
      }
      case NODE_CLOSURE_WEIGHT: {
        const auto n = decode_op_payload<SVMNodeClosureWeight>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.closure_weight) {
          live.closure_weight = false;
          live.read_slot(n->weight_offset, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_EMISSION_WEIGHT: {
        const auto n = decode_op_payload<SVMNodeEmissionWeight>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.closure_weight) {
          live.closure_weight = false;
          live.read_input3(n->color, 3u);
          live.read_input(n->strength, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_MIX_CLOSURE: {
        const auto n = decode_op_payload<SVMNodeMixClosure>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->weight1_offset, 1u) ||
            live.any_slot(n->weight2_offset, 1u)) {
          live.kill_slot(n->weight1_offset, 1u);
          live.kill_slot(n->weight2_offset, 1u);
          live.read_input(n->fac, 1u);
          live.read_slot(n->in_weight_offset, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_CLOSURE_SET_NORMAL: {
        const auto n = decode_op_payload<SVMNodeClosureSetNormal>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.normal || live.any_slot(n->normal_offset, 3u)) {
          live.normal = false;
          live.kill_slot(n->normal_offset, 3u);
          live.read_slot(n->direction_offset, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_SET_BUMP: {
        const auto n = decode_op_payload<SVMNodeSetBump>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->out_offset, 3u)) {
          live.kill_slot(n->out_offset, 3u);
          live.read_input(n->scale, 1u);
          live.read_input(n->strength, 1u);
          live.read_slot(n->normal_offset, 3u);
          if (n->normal_offset == SVM_STACK_INVALID) {
            live.normal = true;
          }
          live.read_slot(n->center_offset, 1u);
          live.read_slot(n->dx_offset, 1u);
          live.read_slot(n->dy_offset, 1u);
          if (n->bump_state_offset != SVM_STACK_INVALID) {
            live.read_slot(
                static_cast<SVMStackOffset>(
                    std::min<std::uint32_t>(n->bump_state_offset + 4u, 254u)),
                6u);
          }
          reversed.push_back(op);
        }
        break;
      }
      case NODE_ENTER_BUMP_EVAL: {
        const auto n = decode_op_payload<SVMNodeEnterBumpEval>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        live.kill_slot(n->state_offset, SVM_BUMP_EVAL_STATE_SIZE);
        live.normal = true;
        reversed.push_back(op);
        break;
      }
      case NODE_LEAVE_BUMP_EVAL: {
        const auto n = decode_op_payload<SVMNodeLeaveBumpEval>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        live.read_slot(n->state_offset, SVM_BUMP_EVAL_STATE_SIZE);
        reversed.push_back(op);
        break;
      }
      case NODE_MATH: {
        const auto n = decode_op_payload<SVMNodeMath>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->result_offset, 1u)) {
          live.kill_slot(n->result_offset, 1u);
          live.read_input(n->value1, 1u);
          live.read_input(n->value2, 1u);
          live.read_input(n->value3, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_CLAMP: {
        const auto n = decode_op_payload<SVMNodeClamp>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->result_offset, 1u)) {
          live.kill_slot(n->result_offset, 1u);
          live.read_input(n->min, 1u);
          live.read_input(n->max, 1u);
          live.read_input(n->value, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_MAPPING:
      case NODE_MAPPING_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeMapping>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        const std::uint32_t s =
            inst.opcode == NODE_MAPPING_DERIVATIVE ? 9u : 3u;
        if (live.any_slot(n->result_offset, s)) {
          live.kill_slot(n->result_offset, s);
          live.read_input3(n->vector, s);
          live.read_input3(n->location, s);
          live.read_input3(n->rotation, s);
          live.read_input3(n->scale, s);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TEXTURE_MAPPING:
      case NODE_TEXTURE_MAPPING_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeTextureMapping>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        const std::uint32_t s =
            inst.opcode == NODE_TEXTURE_MAPPING_DERIVATIVE ? 9u : 3u;
        if (live.any_slot(n->out_offset, s)) {
          live.kill_slot(n->out_offset, s);
          live.read_slot(n->vec_offset, s);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_MIN_MAX: {
        const auto n = decode_op_payload<SVMNodeMinMax>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->out_offset, 3u)) {
          live.kill_slot(n->out_offset, 3u);
          live.read_slot(n->vec_offset, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_NORMAL_MAP: {
        const auto n = decode_op_payload<SVMNodeNormalMap>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->normal_offset, 3u)) {
          live.kill_slot(n->normal_offset, 3u);
          live.read_input3(n->color, 3u);
          live.read_input(n->strength, 1u);
          live.normal = true;
          reversed.push_back(op);
        }
        break;
      }
      case NODE_VALUE_F:
      case NODE_VALUE_F_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeValueF>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        const std::uint32_t s =
            inst.opcode == NODE_VALUE_F_DERIVATIVE ? 3u : 1u;
        if (live.any_slot(n->out_offset, s)) {
          live.kill_slot(n->out_offset, s);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_VALUE_V:
      case NODE_VALUE_V_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeValueV>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        const std::uint32_t s =
            inst.opcode == NODE_VALUE_V_DERIVATIVE ? 9u : 3u;
        if (live.any_slot(n->out_offset, s)) {
          live.kill_slot(n->out_offset, s);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_CONVERT:
      case NODE_CONVERT_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeConvert>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        const bool deriv = inst.opcode == NODE_CONVERT_DERIVATIVE;
        std::uint32_t in_slots = 1u;
        std::uint32_t out_slots = 1u;
        switch (n->convert_type) {
          case NODE_CONVERT_FV:
            in_slots = deriv ? 3u : 1u;
            out_slots = deriv ? 9u : 3u;
            break;
          case NODE_CONVERT_IV:
            in_slots = 1u;
            out_slots = deriv ? 9u : 3u;
            break;
          case NODE_CONVERT_CF:
          case NODE_CONVERT_VF:
            in_slots = deriv ? 9u : 3u;
            out_slots = deriv ? 3u : 1u;
            break;
          case NODE_CONVERT_CI:
          case NODE_CONVERT_VI:
            in_slots = 3u;
            out_slots = 1u;
            break;
          case NODE_CONVERT_IF:
            in_slots = 1u;
            out_slots = deriv ? 3u : 1u;
            break;
          default:
            in_slots = 1u;
            out_slots = 1u;
            break;
        }
        if (live.any_slot(n->to_offset, out_slots)) {
          live.kill_slot(n->to_offset, out_slots);
          live.read_slot(n->from_offset, in_slots);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_GEOMETRY:
      case NODE_GEOMETRY_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeGeometry>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        const std::uint32_t s =
            (inst.opcode == NODE_GEOMETRY_DERIVATIVE &&
             n->store_derivatives != 0u)
                ? 9u
                : 3u;
        if (live.any_slot(n->out_offset, s)) {
          live.kill_slot(n->out_offset, s);
          if (n->geom_type == NODE_GEOM_N || n->geom_type == NODE_GEOM_T ||
              n->geom_type == NODE_GEOM_I) {
            live.normal = true;
          }
          reversed.push_back(op);
        }
        break;
      }
      case NODE_OBJECT_INFO:
      case NODE_PARTICLE_INFO:
      case NODE_HAIR_INFO:
      case NODE_POINT_INFO:
      case NODE_LIGHT_PATH: {
        static_assert(sizeof(SVMNodeObjectInfo) == sizeof(SVMNodeParticleInfo) &&
                      sizeof(SVMNodeObjectInfo) == sizeof(SVMNodeHairInfo) &&
                      sizeof(SVMNodeObjectInfo) == sizeof(SVMNodePointInfo) &&
                      sizeof(SVMNodeObjectInfo) == sizeof(SVMNodeLightPath));
        const auto n = decode_op_payload<SVMNodeObjectInfo>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        std::uint32_t slots = 1u;
        if (inst.opcode == NODE_OBJECT_INFO) {
          if (n->info_type == NODE_INFO_OB_LOCATION ||
              n->info_type == NODE_INFO_OB_COLOR) {
            slots = 3u;
          }
        } else if (inst.opcode == NODE_PARTICLE_INFO) {
          const auto pt = static_cast<NodeParticleInfo>(n->info_type);
          if (pt == NODE_INFO_PAR_LOCATION || pt == NODE_INFO_PAR_VELOCITY ||
              pt == NODE_INFO_PAR_ANGULAR_VELOCITY) {
            slots = 3u;
          }
        } else if (inst.opcode == NODE_HAIR_INFO) {
          if (static_cast<NodeHairInfo>(n->info_type) ==
              NODE_INFO_CURVE_TANGENT_NORMAL) {
            slots = 3u;
          }
        } else if (inst.opcode == NODE_POINT_INFO) {
          if (static_cast<NodePointInfo>(n->info_type) ==
              NODE_INFO_POINT_POSITION) {
            slots = 3u;
          }
        }
        if (live.any_slot(n->out_offset, slots)) {
          live.kill_slot(n->out_offset, slots);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_ATTR:
      case NODE_ATTR_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeAttr>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        const bool deriv =
            inst.opcode == NODE_ATTR_DERIVATIVE && n->store_derivatives != 0u;
        const std::uint32_t s =
            (n->output_type == NODE_ATTR_OUTPUT_FLOAT3 ? 3u : 1u) *
            (deriv ? 3u : 1u);
        if (live.any_slot(n->out_offset, s)) {
          live.kill_slot(n->out_offset, s);
          live.normal = true;
          reversed.push_back(op);
        }
        break;
      }
      case NODE_VERTEX_COLOR:
      case NODE_VERTEX_COLOR_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeVertexColor>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->color_offset, 3u) ||
            live.any_slot(n->alpha_offset, 1u)) {
          live.kill_slot(n->color_offset, 3u);
          live.kill_slot(n->alpha_offset, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TEX_COORD:
      case NODE_TEX_COORD_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeTexCoord>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        const std::uint32_t s =
            (inst.opcode == NODE_TEX_COORD_DERIVATIVE &&
             n->store_derivatives != 0u)
                ? 9u
                : 3u;
        if (live.any_slot(n->out_offset, s)) {
          live.kill_slot(n->out_offset, s);
          if (n->texco_type == NODE_TEXCO_NORMAL ||
              n->texco_type == NODE_TEXCO_REFLECTION) {
            live.normal = true;
          }
          reversed.push_back(op);
        }
        break;
      }
      case NODE_GAMMA: {
        const auto n = decode_op_payload<SVMNodeGamma>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->out_offset, 3u)) {
          live.kill_slot(n->out_offset, 3u);
          live.read_input3(n->color, 3u);
          live.read_input(n->gamma, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_BRIGHTCONTRAST: {
        const auto n = decode_op_payload<SVMNodeBrightContrast>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->out_offset, 3u)) {
          live.kill_slot(n->out_offset, 3u);
          live.read_input3(n->color, 3u);
          live.read_input(n->bright, 1u);
          live.read_input(n->contrast, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_INVERT: {
        const auto n = decode_op_payload<SVMNodeInvert>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->out_offset, 3u)) {
          live.kill_slot(n->out_offset, 3u);
          live.read_input3(n->color, 3u);
          live.read_input(n->fac, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_FRESNEL: {
        const auto n = decode_op_payload<SVMNodeFresnel>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->out_offset, 1u)) {
          live.kill_slot(n->out_offset, 1u);
          live.read_input(n->ior, 1u);
          live.read_slot(n->normal_offset, 3u);
          if (n->normal_offset == SVM_STACK_INVALID) {
            live.normal = true;
          }
          reversed.push_back(op);
        }
        break;
      }
      case NODE_LAYER_WEIGHT: {
        const auto n = decode_op_payload<SVMNodeLayerWeight>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->out_offset, 1u)) {
          live.kill_slot(n->out_offset, 1u);
          live.read_input(n->blend, 1u);
          live.read_slot(n->normal_offset, 3u);
          if (n->normal_offset == SVM_STACK_INVALID) {
            live.normal = true;
          }
          reversed.push_back(op);
        }
        break;
      }
      case NODE_HSV: {
        const auto n = decode_op_payload<SVMNodeHSV>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->out_color_offset, 3u)) {
          live.kill_slot(n->out_color_offset, 3u);
          live.read_input3(n->color, 3u);
          live.read_input(n->hue, 1u);
          live.read_input(n->sat, 1u);
          live.read_input(n->val, 1u);
          live.read_input(n->fac, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_CAMERA: {
        const auto n = decode_op_payload<SVMNodeCamera>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->vector_offset, 3u) ||
            live.any_slot(n->zdepth_offset, 1u) ||
            live.any_slot(n->distance_offset, 1u)) {
          live.kill_slot(n->vector_offset, 3u);
          live.kill_slot(n->zdepth_offset, 1u);
          live.kill_slot(n->distance_offset, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_BLACKBODY: {
        const auto n = decode_op_payload<SVMNodeBlackbody>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->color_offset, 3u)) {
          live.kill_slot(n->color_offset, 3u);
          live.read_input(n->temperature, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_WAVELENGTH: {
        const auto n = decode_op_payload<SVMNodeWavelength>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->color_offset, 3u)) {
          live.kill_slot(n->color_offset, 3u);
          live.read_input(n->wavelength, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_VECTOR_MATH:
      case NODE_VECTOR_MATH_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeVectorMath>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        const bool deriv = inst.opcode == NODE_VECTOR_MATH_DERIVATIVE;
        const std::uint32_t f1 = deriv ? 3u : 1u;
        const std::uint32_t f3 = deriv ? 9u : 3u;
        if (live.any_slot(n->value_offset, f1) ||
            live.any_slot(n->vector_offset, f3)) {
          live.kill_slot(n->value_offset, f1);
          live.kill_slot(n->vector_offset, f3);
          live.read_input3(n->a, f3);
          live.read_input3(n->b, f3);
          live.read_input3(n->c, f3);
          live.read_input(n->param1, f1);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_VECTOR_ROTATE: {
        const auto n = decode_op_payload<SVMNodeVectorRotate>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->result_offset, 3u)) {
          live.kill_slot(n->result_offset, 3u);
          live.read_input3(n->vector, 3u);
          live.read_input3(n->center, 3u);
          live.read_input3(n->axis, 3u);
          live.read_input3(n->rotation, 3u);
          live.read_input(n->angle, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_VECTOR_TRANSFORM: {
        const auto n = decode_op_payload<SVMNodeVectorTransform>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->vector_out_offset, 3u)) {
          live.kill_slot(n->vector_out_offset, 3u);
          live.read_input3(n->vector_in, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_SEPARATE_VECTOR:
      case NODE_SEPARATE_VECTOR_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeSeparateVector>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        const bool deriv = inst.opcode == NODE_SEPARATE_VECTOR_DERIVATIVE;
        const std::uint32_t f1 = deriv ? 3u : 1u;
        const std::uint32_t f3 = deriv ? 9u : 3u;
        if (live.any_slot(n->out_offset, f1)) {
          live.kill_slot(n->out_offset, f1);
          live.read_input3(n->vector, f3);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_COMBINE_VECTOR:
      case NODE_COMBINE_VECTOR_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeCombineVector>(inst, words);
        if (!n || n->vector_index >= 3u) {
          keep_unknown();
          break;
        }
        const bool deriv = inst.opcode == NODE_COMBINE_VECTOR_DERIVATIVE;
        if (n->out_offset < SVM_STACK_INVALID) {
          const auto s0 = static_cast<SVMStackOffset>(
              std::min<std::uint32_t>(n->out_offset + n->vector_index, 255u));
          bool used = live.any_slot(s0, 1u);
          if (deriv) {
            const auto s3 = static_cast<SVMStackOffset>(
                std::min<std::uint32_t>(s0 + 3u, 255u));
            const auto s6 = static_cast<SVMStackOffset>(
                std::min<std::uint32_t>(s0 + 6u, 255u));
            used = used || live.any_slot(s3, 1u) || live.any_slot(s6, 1u);
          }
          if (used) {
            live.kill_slot(s0, 1u);
            if (deriv) {
              if (s0 + 3u < SVM_STACK_INVALID) {
                live.kill_slot(static_cast<SVMStackOffset>(s0 + 3u), 1u);
              }
              if (s0 + 6u < SVM_STACK_INVALID) {
                live.kill_slot(static_cast<SVMStackOffset>(s0 + 6u), 1u);
              }
            }
            live.read_input(n->in, deriv ? 3u : 1u);
            reversed.push_back(op);
          }
        }
        break;
      }
      case NODE_SEPARATE_COLOR: {
        const auto n = decode_op_payload<SVMNodeSeparateColor>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->red_offset, 1u) ||
            live.any_slot(n->green_offset, 1u) ||
            live.any_slot(n->blue_offset, 1u)) {
          live.kill_slot(n->red_offset, 1u);
          live.kill_slot(n->green_offset, 1u);
          live.kill_slot(n->blue_offset, 1u);
          live.read_input3(n->color, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_COMBINE_COLOR: {
        const auto n = decode_op_payload<SVMNodeCombineColor>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->color_offset, 3u)) {
          live.kill_slot(n->color_offset, 3u);
          live.read_input(n->red, 1u);
          live.read_input(n->green, 1u);
          live.read_input(n->blue, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_MIX_COLOR: {
        const auto n = decode_op_payload<SVMNodeMixColor>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->result_offset, 3u)) {
          live.kill_slot(n->result_offset, 3u);
          live.read_input3(n->a, 3u);
          live.read_input3(n->b, 3u);
          live.read_input(n->fac, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_MIX_FLOAT: {
        const auto n = decode_op_payload<SVMNodeMixFloat>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->result_offset, 1u)) {
          live.kill_slot(n->result_offset, 1u);
          live.read_input(n->fac, 1u);
          live.read_input(n->a, 1u);
          live.read_input(n->b, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_MIX: {
        const auto n = decode_op_payload<SVMNodeMix>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->result_offset, 3u)) {
          live.kill_slot(n->result_offset, 3u);
          live.read_input3(n->c1, 3u);
          live.read_input3(n->c2, 3u);
          live.read_input(n->fac, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_MIX_VECTOR: {
        const auto n = decode_op_payload<SVMNodeMixVector>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->result_offset, 3u)) {
          live.kill_slot(n->result_offset, 3u);
          live.read_input3(n->a, 3u);
          live.read_input3(n->b, 3u);
          live.read_input(n->fac, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_MIX_VECTOR_NON_UNIFORM: {
        const auto n =
            decode_op_payload<SVMNodeMixVectorNonUniform>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->result_offset, 3u)) {
          live.kill_slot(n->result_offset, 3u);
          live.read_input3(n->a, 3u);
          live.read_input3(n->b, 3u);
          live.read_input3(n->fac, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_MAP_RANGE: {
        const auto n = decode_op_payload<SVMNodeMapRange>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->result_offset, 1u)) {
          live.kill_slot(n->result_offset, 1u);
          live.read_input(n->value, 1u);
          live.read_input(n->from_min, 1u);
          live.read_input(n->from_max, 1u);
          live.read_input(n->to_min, 1u);
          live.read_input(n->to_max, 1u);
          live.read_input(n->steps, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_VECTOR_MAP_RANGE: {
        const auto n = decode_op_payload<SVMNodeVectorMapRange>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->result_offset, 3u)) {
          live.kill_slot(n->result_offset, 3u);
          live.read_input3(n->value, 3u);
          live.read_input3(n->from_min, 3u);
          live.read_input3(n->from_max, 3u);
          live.read_input3(n->to_min, 3u);
          live.read_input3(n->to_max, 3u);
          live.read_input3(n->steps, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_NORMAL: {
        const auto n = decode_op_payload<SVMNodeNormal>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->out_normal_offset, 3u) ||
            live.any_slot(n->out_dot_offset, 1u)) {
          live.kill_slot(n->out_normal_offset, 3u);
          live.kill_slot(n->out_dot_offset, 1u);
          live.read_input3(n->in_normal, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TEX_NOISE: {
        const auto n = decode_op_payload<SVMNodeTexNoise>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->value_offset, 1u) ||
            live.any_slot(n->color_offset, 3u)) {
          live.kill_slot(n->value_offset, 1u);
          live.kill_slot(n->color_offset, 3u);
          live.read_input(n->w, 1u);
          live.read_input(n->scale, 1u);
          live.read_input(n->detail, 1u);
          live.read_input(n->roughness, 1u);
          live.read_input(n->lacunarity, 1u);
          live.read_input(n->offset, 1u);
          live.read_input(n->gain, 1u);
          live.read_input(n->distortion, 1u);
          live.read_slot(n->vector, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TEX_VORONOI: {
        const auto n = decode_op_payload<SVMNodeTexVoronoi>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->distance_offset, 1u) ||
            live.any_slot(n->color_offset, 3u) ||
            live.any_slot(n->position_offset, 3u) ||
            live.any_slot(n->w_out_offset, 1u) ||
            live.any_slot(n->radius_offset, 1u)) {
          live.kill_slot(n->distance_offset, 1u);
          live.kill_slot(n->color_offset, 3u);
          live.kill_slot(n->position_offset, 3u);
          live.kill_slot(n->w_out_offset, 1u);
          live.kill_slot(n->radius_offset, 1u);
          live.read_input(n->w, 1u);
          live.read_input(n->scale, 1u);
          live.read_input(n->detail, 1u);
          live.read_input(n->roughness, 1u);
          live.read_input(n->lacunarity, 1u);
          live.read_input(n->smoothness, 1u);
          live.read_input(n->exponent, 1u);
          live.read_input(n->randomness, 1u);
          live.read_slot(n->coord, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TEX_GABOR: {
        const auto n = decode_op_payload<SVMNodeTexGabor>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->value_offset, 1u) ||
            live.any_slot(n->phase_offset, 1u) ||
            live.any_slot(n->intensity_offset, 1u)) {
          live.kill_slot(n->value_offset, 1u);
          live.kill_slot(n->phase_offset, 1u);
          live.kill_slot(n->intensity_offset, 1u);
          live.read_input3(n->orientation_3d, 3u);
          live.read_input(n->scale, 1u);
          live.read_input(n->frequency, 1u);
          live.read_input(n->anisotropy, 1u);
          live.read_input(n->orientation_2d, 1u);
          live.read_slot(n->coordinates, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TEX_WAVE: {
        const auto n = decode_op_payload<SVMNodeTexWave>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->color_offset, 3u) ||
            live.any_slot(n->fac_offset, 1u)) {
          live.kill_slot(n->color_offset, 3u);
          live.kill_slot(n->fac_offset, 1u);
          live.read_input(n->scale, 1u);
          live.read_input(n->distortion, 1u);
          live.read_input(n->detail, 1u);
          live.read_input(n->dscale, 1u);
          live.read_input(n->droughness, 1u);
          live.read_input(n->phase, 1u);
          live.read_slot(n->co, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TEX_MAGIC: {
        const auto n = decode_op_payload<SVMNodeTexMagic>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->color_offset, 3u) ||
            live.any_slot(n->fac_offset, 1u)) {
          live.kill_slot(n->color_offset, 3u);
          live.kill_slot(n->fac_offset, 1u);
          live.read_input(n->scale, 1u);
          live.read_input(n->distortion, 1u);
          live.read_slot(n->co, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TEX_CHECKER: {
        const auto n = decode_op_payload<SVMNodeTexChecker>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->color_offset, 3u) ||
            live.any_slot(n->fac_offset, 1u)) {
          live.kill_slot(n->color_offset, 3u);
          live.kill_slot(n->fac_offset, 1u);
          live.read_input3(n->color1, 3u);
          live.read_input3(n->color2, 3u);
          live.read_input(n->scale, 1u);
          live.read_slot(n->co, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TEX_BRICK: {
        const auto n = decode_op_payload<SVMNodeTexBrick>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->color_offset, 3u) ||
            live.any_slot(n->fac_offset, 1u)) {
          live.kill_slot(n->color_offset, 3u);
          live.kill_slot(n->fac_offset, 1u);
          live.read_input3(n->color1, 3u);
          live.read_input3(n->color2, 3u);
          live.read_input3(n->mortar, 3u);
          live.read_input(n->scale, 1u);
          live.read_input(n->mortar_size, 1u);
          live.read_input(n->bias, 1u);
          live.read_input(n->brick_width, 1u);
          live.read_input(n->row_height, 1u);
          live.read_input(n->mortar_smooth, 1u);
          live.read_slot(n->co, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TEX_WHITE_NOISE: {
        const auto n = decode_op_payload<SVMNodeTexWhiteNoise>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->value_offset, 1u) ||
            live.any_slot(n->color_offset, 3u)) {
          live.kill_slot(n->value_offset, 1u);
          live.kill_slot(n->color_offset, 3u);
          live.read_input3(n->vector, 3u);
          live.read_input(n->w, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TEX_GRADIENT: {
        const auto n = decode_op_payload<SVMNodeTexGradient>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->fac_offset, 1u) ||
            live.any_slot(n->color_offset, 3u)) {
          live.kill_slot(n->fac_offset, 1u);
          live.kill_slot(n->color_offset, 3u);
          live.read_slot(n->co, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TEX_IMAGE:
      case NODE_TEX_IMAGE_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeTexImage>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        const std::uint32_t in_s =
            inst.opcode == NODE_TEX_IMAGE_DERIVATIVE ? 9u : 3u;
        if (live.any_slot(n->out_offset, 3u) ||
            live.any_slot(n->alpha_offset, 1u)) {
          live.kill_slot(n->out_offset, 3u);
          live.kill_slot(n->alpha_offset, 1u);
          live.read_slot(n->co, in_s);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TEX_IMAGE_BOX:
      case NODE_TEX_IMAGE_BOX_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeTexImageBox>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        const std::uint32_t in_s =
            inst.opcode == NODE_TEX_IMAGE_BOX_DERIVATIVE ? 9u : 3u;
        if (live.any_slot(n->out_offset, 3u) ||
            live.any_slot(n->alpha_offset, 1u)) {
          live.kill_slot(n->out_offset, 3u);
          live.kill_slot(n->alpha_offset, 1u);
          live.read_slot(n->co, in_s);
          live.normal = true;
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TEX_ENVIRONMENT:
      case NODE_TEX_ENVIRONMENT_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeTexEnvironment>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        const std::uint32_t in_s =
            inst.opcode == NODE_TEX_ENVIRONMENT_DERIVATIVE ? 9u : 3u;
        if (live.any_slot(n->out_offset, 3u) ||
            live.any_slot(n->alpha_offset, 1u)) {
          live.kill_slot(n->out_offset, 3u);
          live.kill_slot(n->alpha_offset, 1u);
          live.read_slot(n->co, in_s);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TEX_SKY: {
        const auto n = decode_op_payload<SVMNodeTexSky>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->out_offset, 3u)) {
          live.kill_slot(n->out_offset, 3u);
          live.read_slot(n->dir_offset, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_RGB_RAMP: {
        const auto n = decode_op_payload<SVMNodeRGBRamp>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->color_offset, 3u) ||
            live.any_slot(n->alpha_offset, 1u)) {
          live.kill_slot(n->color_offset, 3u);
          live.kill_slot(n->alpha_offset, 1u);
          live.read_input(n->fac, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_CURVES: {
        const auto n = decode_op_payload<SVMNodeCurves>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->out_offset, 3u)) {
          live.kill_slot(n->out_offset, 3u);
          live.read_input3(n->color, 3u);
          live.read_input(n->fac, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_FLOAT_CURVE: {
        const auto n = decode_op_payload<SVMNodeFloatCurve>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->out_offset, 1u)) {
          live.kill_slot(n->out_offset, 1u);
          live.read_input(n->value_in, 1u);
          live.read_input(n->fac, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_TANGENT:
      case NODE_TANGENT_DERIVATIVE: {
        const auto n = decode_op_payload<SVMNodeTangent>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        const std::uint32_t s =
            inst.opcode == NODE_TANGENT_DERIVATIVE ? 9u : 3u;
        if (live.any_slot(n->tangent_offset, s)) {
          live.kill_slot(n->tangent_offset, s);
          live.normal = true;
          reversed.push_back(op);
        }
        break;
      }
      case NODE_WIREFRAME: {
        const auto n = decode_op_payload<SVMNodeWireframe>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->out_fac_offset, 1u)) {
          live.kill_slot(n->out_fac_offset, 1u);
          live.read_input(n->in_size, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_IES: {
        const auto n = decode_op_payload<SVMNodeIES>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->fac_offset, 1u)) {
          live.kill_slot(n->fac_offset, 1u);
          live.read_input(n->strength, 1u);
          live.read_slot(n->vector_offset, 3u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_LIGHT_FALLOFF: {
        const auto n = decode_op_payload<SVMNodeLightFalloff>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->out_offset, 1u)) {
          live.kill_slot(n->out_offset, 1u);
          live.read_input(n->strength, 1u);
          live.read_input(n->smooth, 1u);
          reversed.push_back(op);
        }
        break;
      }
      case NODE_AMBIENT_OCCLUSION: {
        const auto n = decode_op_payload<SVMNodeAmbientOcclusion>(inst, words);
        if (!n) {
          keep_unknown();
          break;
        }
        if (live.any_slot(n->out_ao_offset, 1u) ||
            live.any_slot(n->out_color_offset, 3u)) {
          live.kill_slot(n->out_ao_offset, 1u);
          live.kill_slot(n->out_color_offset, 3u);
          live.read_input3(n->color, 3u);
          live.read_input(n->dist, 1u);
          live.read_slot(n->normal_offset, 3u);
          if (n->normal_offset == SVM_STACK_INVALID) {
            live.normal = true;
          }
          reversed.push_back(op);
        }
        break;
      }
      default:
        keep_unknown();
        break;
    }
  }

  out_block.assign(reversed.rbegin(), reversed.rend());
}

[[nodiscard]] bool strip_empty_bump_eval_pairs(
    SvmBlockIr &block, std::span<const std::uint32_t> words) noexcept {
  bool removed_any = false;
  for (auto &op : block) {
    if (op.is_conditional) {
      removed_any =
          strip_empty_bump_eval_pairs(op.children, words) || removed_any;
    }
  }
  SvmBlockIr cleaned;
  cleaned.reserve(block.size());
  for (std::size_t i = 0u; i < block.size(); ++i) {
    if (i + 1u < block.size() && !block[i].is_conditional &&
        !block[i + 1u].is_conditional &&
        block[i].instruction.opcode == NODE_ENTER_BUMP_EVAL &&
        block[i + 1u].instruction.opcode == NODE_LEAVE_BUMP_EVAL) {
      const auto enter = decode_op_payload<SVMNodeEnterBumpEval>(
          block[i].instruction, words);
      const auto leave = decode_op_payload<SVMNodeLeaveBumpEval>(
          block[i + 1u].instruction, words);
      if (enter && leave && enter->state_offset == leave->state_offset) {
        removed_any = true;
        ++i;
        continue;
      }
    }
    cleaned.emplace_back(std::move(block[i]));
  }
  block = std::move(cleaned);
  return removed_any;
}


} // namespace

[[nodiscard]] SvmBlockIr prune_svm_block_for_eval(
    const SvmBlockIr &block, std::span<const std::uint32_t> words,
    ShaderType shader_type, std::uint32_t node_feature_mask,
    bool shadow_eval_only) noexcept {
  SvmBlockIr enabled;
  filter_enabled_block(block, shader_type, node_feature_mask, shadow_eval_only,
                       enabled);
  if (!shadow_eval_only || shader_type != SHADER_TYPE_SURFACE ||
      enabled.empty()) {
    return enabled;
  }
  SvmBlockIr pruned;
  SvmLivenessState live{};
  run_shadow_dce_block(enabled, words, live, pruned);
  bool stripped = false;
  while (strip_empty_bump_eval_pairs(pruned, words)) {
    stripped = true;
  }
  if (stripped && !pruned.empty()) {
    SvmBlockIr rerun;
    SvmLivenessState live2{};
    run_shadow_dce_block(pruned, words, live2, rerun);
    return rerun;
  }
  return pruned;
}


} // namespace psycles::luisa_backend::cycles_svm::translator_internal
