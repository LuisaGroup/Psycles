#pragma once

#include <psycles/luisa/cycles_svm_translator.h>

#include "../cycles_svm_internal.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <span>
#include <utility>

#include <luisa/dsl/syntax.h>

namespace psycles::luisa_backend::cycles_svm::translator_internal {

inline constexpr std::size_t default_auto_direct_jit_max_shaders = 80u;
inline constexpr std::size_t default_auto_direct_jit_max_weight = 9000u;
inline constexpr std::size_t max_group_param_stride = 64u;
inline constexpr std::size_t max_group_param_lut_words = 4096u;
inline constexpr std::size_t max_group_id_lut_span = 4096u;

[[nodiscard]] constexpr bool
is_svm_input_stack_offset(std::uint32_t bits) noexcept {
  return (bits >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u);
}

[[nodiscard]] inline float decode_bits_as_float(std::uint32_t bits) noexcept {
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

template<typename T>
[[nodiscard]] inline std::optional<T> decode_op_payload(
    const compiler::cycles_svm::SvmInstructionIr &inst,
    std::span<const std::uint32_t> words,
    std::size_t extra_word_offset = 0u) noexcept {
  static_assert(sizeof(T) % sizeof(std::uint32_t) == 0u);
  constexpr std::size_t need_words = sizeof(T) / sizeof(std::uint32_t);
  if (words.empty() ||
      inst.payload_word_count < extra_word_offset + need_words) {
    return std::nullopt;
  }
  const std::size_t start =
      static_cast<std::size_t>(inst.payload_offset) + extra_word_offset;
  if (start + need_words > words.size()) {
    return std::nullopt;
  }
  T out{};
  std::memcpy(&out, words.data() + start, sizeof(T));
  return out;
}

enum class WordMergeKind : std::uint8_t {
  identical = 0u,
  param_raw = 1u,
  param_direct_image_slot = 2u,
  incompatible = 3u,
};

struct CondStackOffsetMask {
  std::array<bool, 256u> used{};

  void collect(const compiler::cycles_svm::SvmBlockIr &block) noexcept {
    for (const auto &op : block) {
      if (op.is_conditional) {
        used[op.cond_stack_offset] = true;
        collect(op.children);
      }
    }
  }

  [[nodiscard]] bool contains(std::uint32_t offset) const noexcept {
    return offset < used.size() && used[offset];
  }
};

using DirectImageSlotQueryFn =
    std::function<std::optional<DirectImageSlotInfo>(std::int32_t)>;

struct GroupParameterPlan {
  std::size_t param_stride{};
  luisa::vector<luisa::uint> param_data;
  luisa::vector<luisa::vector<std::uint32_t>> inst_param_indices;
  luisa::vector<std::optional<std::uint32_t>> inst_direct_ch_mode;

  [[nodiscard]] bool has_params() const noexcept { return param_stride > 0u; }
};

struct CursorParamBinding {
  const luisa::compute::Constant<luisa::uint> *param_lut{nullptr};
  const luisa::compute::UInt *param_base{nullptr};
  const GroupParameterPlan *plan{nullptr};
};

struct StructuralShaderGroup {
  luisa::vector<std::uint32_t> shader_ids;
  luisa::vector<const compiler::cycles_svm::SvmBlockIr *> routines;
  CondStackOffsetMask cond_offsets;
  luisa::vector<std::uint64_t> varying_keys;

  [[nodiscard]] const compiler::cycles_svm::SvmBlockIr *
  representative() const noexcept {
    return routines.front();
  }
};

class InstructionScopedKernelGlobals final
    : public detail::DelegatingKernelGlobals {
  const compiler::cycles_svm::SvmInstructionSpecialization &_spec;
  std::span<const compiler::cycles_svm::OslScriptBinding> _table_osl_scripts;

public:
  InstructionScopedKernelGlobals(
      const KernelGlobals &inner,
      const compiler::cycles_svm::SvmInstructionSpecialization &spec,
      std::span<const compiler::cycles_svm::OslScriptBinding>
          table_osl_scripts) noexcept
      : DelegatingKernelGlobals{inner},
        _spec{spec},
        _table_osl_scripts{table_osl_scripts} {}

  [[nodiscard]] std::span<const compiler::cycles_svm::OslScriptBinding>
  osl_scripts() const noexcept override {
    if (!_table_osl_scripts.empty()) {
      return _table_osl_scripts;
    }
    return _inner.osl_scripts();
  }

  [[nodiscard]] bool may_have_thin_film() const noexcept override {
    return _inner.may_have_thin_film() && _spec.may_have_thin_film;
  }

  [[nodiscard]] compiler::cycles_svm::ClosureUsage closure_usage() const noexcept override {
    const auto base = _inner.closure_usage();
    return {
        .svm_bsdf_node_mask =
            base.svm_bsdf_node_mask & _spec.closure_usage.svm_bsdf_node_mask,
        .surface_closure_mask = base.surface_closure_mask &
                                _spec.closure_usage.surface_closure_mask,
        .microfacet_fresnel_mask = base.microfacet_fresnel_mask &
                                   _spec.closure_usage.microfacet_fresnel_mask,
        .principled_mask =
            base.principled_mask & _spec.closure_usage.principled_mask,
        .diffuse_node_mask =
            base.diffuse_node_mask & _spec.closure_usage.diffuse_node_mask};
  }

  [[nodiscard]] NormalMapUsage normal_map_usage() const noexcept override {
    const auto base = _inner.normal_map_usage();
    return {.space_mask = base.space_mask & _spec.normal_map_space_mask,
            .uses_original_base =
                base.uses_original_base && _spec.normal_map_uses_original_base};
  }

  [[nodiscard]] std::uint32_t mix_blend_mask() const noexcept override {
    return _inner.mix_blend_mask() & _spec.mix_blend_mask;
  }

  [[nodiscard]] NoiseStaticOptions
  noise_static_options() const noexcept override {
    const auto base = _inner.noise_static_options();
    return {.may_have_distortion = base.may_have_distortion &&
                                   _spec.noise_may_have_distortion,
            .may_need_color =
                base.may_need_color && _spec.noise_may_need_color};
  }

  [[nodiscard]] std::uint32_t tex_coord_mask() const noexcept override {
    return _inner.tex_coord_mask() & _spec.tex_coord_mask;
  }

  [[nodiscard]] bool bump_uses_object_space() const noexcept override {
    return _inner.bump_uses_object_space() && _spec.bump_uses_object_space;
  }

  [[nodiscard]] bool curves_may_extrapolate() const noexcept override {
    return _inner.curves_may_extrapolate() && _spec.curves_may_extrapolate;
  }

  [[nodiscard]] std::uint64_t math_type_mask() const noexcept override {
    return _inner.math_type_mask() & _spec.math_type_mask;
  }

  [[nodiscard]] std::uint64_t vector_math_type_mask() const noexcept override {
    return _inner.vector_math_type_mask() & _spec.vector_math_type_mask;
  }

  [[nodiscard]] MappingStaticOptions
  mapping_static_options() const noexcept override {
    const auto base = _inner.mapping_static_options();
    return {.type_mask = base.type_mask & _spec.mapping_type_mask,
            .may_rotate = base.may_rotate && _spec.mapping_may_rotate};
  }

  [[nodiscard]] std::uint32_t map_range_type_mask() const noexcept override {
    return _inner.map_range_type_mask() & _spec.map_range_type_mask;
  }

  [[nodiscard]] VoronoiStaticOptions
  voronoi_static_options() const noexcept override {
    const auto base = _inner.voronoi_static_options();
    return {.dimension_mask =
                base.dimension_mask & _spec.voronoi_dimension_mask,
            .feature_mask = base.feature_mask & _spec.voronoi_feature_mask,
            .metric_mask = base.metric_mask & _spec.voronoi_metric_mask,
            .may_have_detail =
                base.may_have_detail && _spec.voronoi_may_have_detail,
            .may_normalize =
                base.may_normalize && _spec.voronoi_may_normalize,
            .may_need_color =
                base.may_need_color && _spec.voronoi_may_need_color,
            .may_need_position =
                base.may_need_position && _spec.voronoi_may_need_position,
            .may_need_radius =
                base.may_need_radius && _spec.voronoi_may_need_radius};
  }

  [[nodiscard]] WaveStaticOptions
  wave_static_options() const noexcept override {
    const auto base = _inner.wave_static_options();
    return {.type_mask = base.type_mask & _spec.wave_type_mask,
            .profile_mask = base.profile_mask & _spec.wave_profile_mask,
            .may_have_distortion = base.may_have_distortion &&
                                   _spec.wave_may_have_distortion};
  }
};


[[nodiscard]] bool is_op_enabled_for_mask(
    const compiler::cycles_svm::SvmOpIr &op,
    compiler::cycles_svm::ShaderType shader_type,
    std::uint32_t node_feature_mask,
    bool shadow_eval_only) noexcept;

[[nodiscard]] compiler::cycles_svm::SvmBlockIr prune_svm_block_for_eval(
    const compiler::cycles_svm::SvmBlockIr &block,
    std::span<const std::uint32_t> words,
    compiler::cycles_svm::ShaderType shader_type,
    std::uint32_t node_feature_mask,
    bool shadow_eval_only) noexcept;

[[nodiscard]] std::size_t count_leaf_ops(
    const compiler::cycles_svm::SvmBlockIr &block) noexcept;

void flatten_leaf_instructions(
    const compiler::cycles_svm::SvmBlockIr &block,
    luisa::vector<const compiler::cycles_svm::SvmInstructionIr *> &out) noexcept;

[[nodiscard]] bool try_merge_into_group(
    StructuralShaderGroup &group,
    std::uint32_t sid,
    const compiler::cycles_svm::SvmBlockIr &routine,
    std::span<const std::uint32_t> host_words,
    bool shadow_eval_only,
    const DirectImageSlotQueryFn &slot_query,
    bool allow_structural) noexcept;

[[nodiscard]] StructuralShaderGroup make_shader_group(
    std::uint32_t sid,
    const compiler::cycles_svm::SvmBlockIr &routine) noexcept;

[[nodiscard]] GroupParameterPlan build_group_parameter_plan(
    const SvmTranslationRequest &req,
    const StructuralShaderGroup &group) noexcept;

[[nodiscard]] std::uint64_t dynamic_param_word_mask(
    const compiler::cycles_svm::SvmInstructionIr &inst,
    std::span<const std::uint32_t> host_words,
    bool shadow_eval_only) noexcept;

[[nodiscard]] bool can_direct_jit(
    const SvmTranslationRequest &request) noexcept;

[[nodiscard]] std::size_t svm_block_jit_weight_impl(
    const compiler::cycles_svm::SvmBlockIr &block,
    std::uint32_t node_feature_mask,
    bool shadow_eval_only,
    std::span<const std::uint32_t> words = {}) noexcept;

[[nodiscard]] std::size_t count_active_nonempty_shaders(
    const SvmTranslationRequest &request) noexcept;

} // namespace psycles::luisa_backend::cycles_svm::translator_internal
