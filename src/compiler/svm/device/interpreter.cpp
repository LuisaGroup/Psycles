/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/render/shaders/context/shader.h>

#include "../../../render/shaders/context/evaluation.h"
#include "../../../render/shaders/closures/volume.h"
#include "../../lowering/op_dispatch.h"

#include <optional>

#include <luisa/dsl/sugar.h>

#define PSYCLES_SVM_CASE(node) $case(static_cast<std::uint32_t>(node))
#define PSYCLES_SVM_OUTLINE_NODE(name, ...)                                      \
  do {                                                                           \
    __VA_ARGS__;                                                                 \
  } while (false)

namespace psycles::luisa_backend::cycles_svm {

using namespace luisa::compute;
using namespace compiler::cycles_svm;

template<bool diagnose_failures>
void eval_nodes_impl(
    const KernelGlobals &kernel_globals, Expr<Buffer<luisa::uint>> words,
    ShaderType shader_type, std::uint32_t kernel_features,
    std::uint32_t node_feature_mask,
    const std::array<bool, NODE_NUM> &node_types_used,
    const TransformState &transform_state, ShaderData &shader_data,
    const PathState &path_state, EvaluationResult *result,
    std::size_t stack_size, NoiseUsage noise_usage) noexcept {
  LUISA_ASSERT(stack_size != 0u && stack_size <= SVM_STACK_SIZE,
               "Cycles SVM stack extent must be in [1, {}], got {}.",
               SVM_STACK_SIZE, stack_size);
  const bool has_spectral =
      shader_data.spectral_active() &&
      (node_types_used[NODE_BLACKBODY] || node_types_used[NODE_WAVELENGTH] ||
       ((node_types_used[NODE_TEXTURE_MAPPING] ||
         node_types_used[NODE_TEXTURE_MAPPING_DERIVATIVE]) &&
        shader_data.spectrum->tables() &&
        shader_data.spectrum->tables()->illuminants));
  const std::uint32_t spectral_dim =
      has_spectral ? shader_data.spectrum->dimension() : 0u;
  detail::Stack stack{stack_size, spectral_dim};
  Float3 closure_weight = make_float3(0.0f);
  std::optional<detail::SpectralClosureWeight> spectral_weight;
  if (has_spectral) {
    spectral_weight.emplace(spectral_dim);
  }
  auto *const spectral_weight_ptr =
      spectral_weight ? &*spectral_weight : nullptr;
  const UInt jump_base = (shader_data.shader & shader_mask) *
                         (1u + static_cast<std::uint32_t>(
                                   sizeof(SVMNodeShaderJump) /
                                   sizeof(std::uint32_t)));
  UInt offset =
      diagnose_failures
          ? jump_base
          : words.read(jump_base +
                       (shader_type == SHADER_TYPE_SURFACE        ? 1u
                        : shader_type == SHADER_TYPE_VOLUME       ? 2u
                        : shader_type == SHADER_TYPE_DISPLACEMENT ? 3u
                                                                  : 0u));
  std::optional<Bool> diagnostic_active;
  if constexpr (diagnose_failures) {
    diagnostic_active.emplace(true);
    result->status = static_cast<std::uint32_t>(EvaluationStatus::running);
  }

  const auto evaluate_one_node = [&]() noexcept {
    const auto node_type = words.read(offset);
    offset += 1u;
    detail::Cursor cursor{words, offset};
    std::optional<Bool> diagnostic_supported;
    if constexpr (diagnose_failures) {
      diagnostic_supported.emplace(true);
    }
    const detail::EvaluationTransition transition{
        diagnose_failures ? &*diagnostic_supported : nullptr};

    $switch(node_type) {
      if (node_types_used[NODE_END]) {
        PSYCLES_SVM_CASE(NODE_END) {
          if constexpr (diagnose_failures) {
            result->status =
                static_cast<std::uint32_t>(EvaluationStatus::ended);
            *diagnostic_active = false;
          } else {
            $return();
          }
        };
      }
      if constexpr (diagnose_failures) {
        if (node_types_used[NODE_SHADER_JUMP]) {
          PSYCLES_SVM_CASE(NODE_SHADER_JUMP) {
            const auto offset_surface = cursor.word();
            const auto offset_volume = cursor.word();
            const auto offset_displacement = cursor.word();
            switch (shader_type) {
            case SHADER_TYPE_SURFACE:
              offset = offset_surface;
              break;
            case SHADER_TYPE_VOLUME:
              offset = offset_volume;
              break;
            case SHADER_TYPE_DISPLACEMENT:
              offset = offset_displacement;
              break;
            case SHADER_TYPE_BUMP:
              result->status =
                  static_cast<std::uint32_t>(EvaluationStatus::ended);
              *diagnostic_active = false;
              break;
            }
          };
        }
      }
      if (node_types_used[NODE_JUMP_IF_ZERO]) {
        PSYCLES_SVM_CASE(NODE_JUMP_IF_ZERO) {
          const auto jump_offset = cursor.word();
          const auto packed = cursor.word();
          const auto stack_offset = cursor.byte(packed, 0u);
          $if(detail::stack_load_float(stack, stack_offset) <= 0.0f) {
            offset += jump_offset;
          };
        };
      }
      if (node_types_used[NODE_JUMP_IF_ONE]) {
        PSYCLES_SVM_CASE(NODE_JUMP_IF_ONE) {
          const auto jump_offset = cursor.word();
          const auto packed = cursor.word();
          const auto stack_offset = cursor.byte(packed, 0u);
          $if(detail::stack_load_float(stack, stack_offset) >= 1.0f) {
            offset += jump_offset;
          };
        };
      }
      struct VmDispatchEntry {
        ShaderNodeType op;
        std::uint32_t required_kernel_feature;
      };
      static constexpr std::array kVmDispatchTable{
          VmDispatchEntry{NODE_CLOSURE_BSDF, 0u},
          VmDispatchEntry{NODE_CLOSURE_EMISSION, 0u},
          VmDispatchEntry{NODE_CLOSURE_VOLUME, 0u},
          VmDispatchEntry{NODE_VOLUME_COEFFICIENTS, 0u},
          VmDispatchEntry{NODE_PRINCIPLED_VOLUME, 0u},
          VmDispatchEntry{NODE_CLOSURE_HOLDOUT, 0u},
          VmDispatchEntry{NODE_CLOSURE_BACKGROUND, 0u},
          VmDispatchEntry{NODE_CLOSURE_SET_WEIGHT, 0u},
          VmDispatchEntry{NODE_CLOSURE_WEIGHT, 0u},
          VmDispatchEntry{NODE_EMISSION_WEIGHT, 0u},
          VmDispatchEntry{NODE_MIX_CLOSURE, 0u},
          VmDispatchEntry{NODE_GEOMETRY, 0u},
          VmDispatchEntry{NODE_GEOMETRY_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_CAMERA, 0u},
          VmDispatchEntry{NODE_FRESNEL, 0u},
          VmDispatchEntry{NODE_LAYER_WEIGHT, 0u},
          VmDispatchEntry{NODE_TEX_COORD, 0u},
          VmDispatchEntry{NODE_TEX_COORD_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_TEX_IMAGE, 0u},
          VmDispatchEntry{NODE_TEX_IMAGE_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_TEX_IMAGE_BOX, 0u},
          VmDispatchEntry{NODE_TEX_IMAGE_BOX_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_TEX_NOISE, 0u},
          VmDispatchEntry{NODE_TEX_WHITE_NOISE, 0u},
          VmDispatchEntry{NODE_TEX_GRADIENT, 0u},
          VmDispatchEntry{NODE_TEX_VORONOI, 0u},
          VmDispatchEntry{NODE_TEX_GABOR, 0u},
          VmDispatchEntry{NODE_RADIAL_TILING, 0u},
          VmDispatchEntry{NODE_TEX_WAVE, 0u},
          VmDispatchEntry{NODE_TEX_MAGIC, 0u},
          VmDispatchEntry{NODE_TEX_CHECKER, 0u},
          VmDispatchEntry{NODE_TEX_BRICK, 0u},
          VmDispatchEntry{NODE_RGB_RAMP, 0u},
          VmDispatchEntry{NODE_CURVES, 0u},
          VmDispatchEntry{NODE_FLOAT_CURVE, 0u},
          VmDispatchEntry{NODE_TEX_ENVIRONMENT, 0u},
          VmDispatchEntry{NODE_TEX_ENVIRONMENT_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_TEX_SKY, 0u},
          VmDispatchEntry{NODE_ATTR, 0u},
          VmDispatchEntry{NODE_ATTR_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_VERTEX_COLOR, 0u},
          VmDispatchEntry{NODE_VERTEX_COLOR_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_CONVERT, 0u},
          VmDispatchEntry{NODE_CONVERT_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_VALUE_F, 0u},
          VmDispatchEntry{NODE_VALUE_F_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_VALUE_V, 0u},
          VmDispatchEntry{NODE_VALUE_V_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_MAPPING, 0u},
          VmDispatchEntry{NODE_MAPPING_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_TEXTURE_MAPPING, 0u},
          VmDispatchEntry{NODE_TEXTURE_MAPPING_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_MIN_MAX, 0u},
          VmDispatchEntry{NODE_VECTOR_MATH, 0u},
          VmDispatchEntry{NODE_VECTOR_MATH_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_SET_BUMP, 0u},
          VmDispatchEntry{NODE_CLOSURE_SET_NORMAL, 0u},
          VmDispatchEntry{NODE_ENTER_BUMP_EVAL, 0u},
          VmDispatchEntry{NODE_LEAVE_BUMP_EVAL, 0u},
          VmDispatchEntry{NODE_SET_DISPLACEMENT, 0u},
          VmDispatchEntry{NODE_DISPLACEMENT, 0u},
          VmDispatchEntry{NODE_VECTOR_DISPLACEMENT, 0u},
          VmDispatchEntry{NODE_HSV, 0u},
          VmDispatchEntry{NODE_MATH, 0u},
          VmDispatchEntry{NODE_GAMMA, 0u},
          VmDispatchEntry{NODE_BRIGHTCONTRAST, 0u},
          VmDispatchEntry{NODE_WAVELENGTH, 0u},
          VmDispatchEntry{NODE_BLACKBODY, 0u},
          VmDispatchEntry{NODE_LIGHT_PATH, 0u},
          VmDispatchEntry{NODE_OBJECT_INFO, 0u},
          VmDispatchEntry{NODE_PARTICLE_INFO, 0u},
          VmDispatchEntry{NODE_HAIR_INFO, kernel_feature_hair},
          VmDispatchEntry{NODE_POINT_INFO, kernel_feature_pointcloud},
          VmDispatchEntry{NODE_AMBIENT_OCCLUSION, kernel_feature_node_raytrace},
          VmDispatchEntry{NODE_BEVEL, kernel_feature_node_raytrace},
          VmDispatchEntry{NODE_INVERT, 0u},
          VmDispatchEntry{NODE_MIX, 0u},
          VmDispatchEntry{NODE_SEPARATE_COLOR, 0u},
          VmDispatchEntry{NODE_COMBINE_COLOR, 0u},
          VmDispatchEntry{NODE_SEPARATE_VECTOR, 0u},
          VmDispatchEntry{NODE_SEPARATE_VECTOR_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_COMBINE_VECTOR, 0u},
          VmDispatchEntry{NODE_COMBINE_VECTOR_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_VECTOR_ROTATE, 0u},
          VmDispatchEntry{NODE_VECTOR_TRANSFORM, 0u},
          VmDispatchEntry{NODE_NORMAL, 0u},
          VmDispatchEntry{NODE_NORMAL_MAP, 0u},
          VmDispatchEntry{NODE_TANGENT, 0u},
          VmDispatchEntry{NODE_TANGENT_DERIVATIVE, 0u},
          VmDispatchEntry{NODE_LIGHT_FALLOFF, 0u},
          VmDispatchEntry{NODE_IES, 0u},
          VmDispatchEntry{NODE_WIREFRAME, 0u},
          VmDispatchEntry{NODE_MAP_RANGE, 0u},
          VmDispatchEntry{NODE_VECTOR_MAP_RANGE, 0u},
          VmDispatchEntry{NODE_CLAMP, 0u},
          VmDispatchEntry{NODE_MIX_COLOR, 0u},
          VmDispatchEntry{NODE_MIX_FLOAT, 0u},
          VmDispatchEntry{NODE_MIX_VECTOR, 0u},
          VmDispatchEntry{NODE_MIX_VECTOR_NON_UNIFORM, 0u},
#if defined(PSYCLES_WITH_LUISA_OSL)
          VmDispatchEntry{NODE_OSL_SCRIPT, 0u},
#endif
      };
      for (const auto &entry : kVmDispatchTable) {
        if (!node_types_used[entry.op]) {
          continue;
        }
        if (entry.required_kernel_feature != 0u &&
            (kernel_features & entry.required_kernel_feature) == 0u) {
          continue;
        }
        if (entry.op == NODE_JUMP_IF_ZERO || entry.op == NODE_JUMP_IF_ONE) {
          continue;
        }
        PSYCLES_SVM_CASE(entry.op) {
          detail::dispatch_svm_node_op(detail::SvmNodeDispatchContext{
              .opcode = entry.op,
              .cursor = cursor,
              .stack = stack,
              .closure_weight = closure_weight,
              .spectral_weight = spectral_weight_ptr,
              .shader_data = shader_data,
              .path_state = path_state,
              .transform_state = transform_state,
              .kernel_globals = kernel_globals,
              .shader_type = shader_type,
              .kernel_features = kernel_features,
              .node_feature_mask = node_feature_mask,
              .noise_usage = noise_usage,
              .transition = transition,
              .diagnose_failures = diagnose_failures,
              .shadow_eval_only = false,
              .advance_inactive_cursor = true});
        };
      }
      // Note: jump cases (NODE_END, NODE_SHADER_JUMP, NODE_JUMP_IF_ZERO, NODE_JUMP_IF_ONE) stay inline above!
      $default {
        if constexpr (diagnose_failures) {
          result->status =
              static_cast<std::uint32_t>(EvaluationStatus::invalid_node);
          *diagnostic_active = false;
        } else {
          dsl::unreachable(
              "invalid node in compiler-validated Cycles SVM stream");
        }
      };
    };

    if constexpr (diagnose_failures) {
      $if(!*diagnostic_supported) {
        result->status =
            static_cast<std::uint32_t>(EvaluationStatus::unsupported_node);
        *diagnostic_active = false;
      };
    }
  };

  if constexpr (diagnose_failures) {
    $while(*diagnostic_active) { evaluate_one_node(); };
  } else {
    $loop { evaluate_one_node(); };
  };

  if constexpr (diagnose_failures) {
    result->final_offset = offset;
    result->closure_weight = closure_weight;
  }
}

void eval_nodes(const KernelGlobals &kernel_globals,
                Expr<Buffer<luisa::uint>> words,
                ShaderType shader_type, std::uint32_t kernel_features,
                std::uint32_t node_feature_mask,
                const std::array<bool, NODE_NUM> &node_types_used,
                const TransformState &transform_state, ShaderData &shader_data,
                const PathState &path_state,
                EvaluationResult &result, std::size_t stack_size,
                NoiseUsage noise_usage) noexcept {
  eval_nodes_impl<true>(kernel_globals, words, shader_type, kernel_features,
                        node_feature_mask, node_types_used, transform_state,
                        shader_data, path_state, &result, stack_size,
                        noise_usage);
}

void eval_nodes_assume_valid(
    const KernelGlobals &kernel_globals, Expr<Buffer<luisa::uint>> words,
    ShaderType shader_type, std::uint32_t kernel_features,
    std::uint32_t node_feature_mask,
    const std::array<bool, NODE_NUM> &node_types_used,
    const TransformState &transform_state, ShaderData &shader_data,
    const PathState &path_state, std::size_t stack_size,
    NoiseUsage noise_usage) noexcept {
  if (shader_type == SHADER_TYPE_BUMP) {
    return;
  }
  $outline_with_name("svm_eval_nodes") {
    eval_nodes_impl<false>(kernel_globals, words, shader_type, kernel_features,
                           node_feature_mask, node_types_used, transform_state,
                           shader_data, path_state, nullptr, stack_size,
                           noise_usage);
  };
}

} // namespace psycles::luisa_backend::cycles_svm

#undef PSYCLES_SVM_CASE
#undef PSYCLES_SVM_OUTLINE_NODE
