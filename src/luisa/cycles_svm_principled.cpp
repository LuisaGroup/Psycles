/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "cycles_svm_principled.h"

#include "../render/surfaces/bssrdf.h"
#include "../render/surfaces/microfacet.h"
#include "../render/surfaces/sheen.h"
#include "../render/surfaces/simple_closure.h"

#include <psycles/luisa/cycles_closure.h>
#include <psycles/luisa/cycles_fast_math.h>
#include <psycles/luisa/cycles_sample_mapping.h>
#include <psycles/luisa/native_vector_math.h>

#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::cycles_svm::detail {

using namespace luisa::compute;
using namespace compiler::cycles_svm;

namespace {

struct AnisotropicLobeParams {
  Expr<float> alpha_x;
  Expr<float> alpha_y;
  Expr<float3> tangent;
};

// OpenPBR maintains the RMS of the two widths. At the line limit a
// zero minor axis would make the product test collapse the broad axis
// into a delta as well. Match the minimum width of the Adobe OpenPBR
// BSDF unless the product would collapse to a singularity. Since the
// major axis is at least alpha, delta / alpha suffices for the latter.
[[nodiscard]] auto open_pbr_widths(Expr<float> alpha, Expr<float> anisotropy) noexcept {
  const auto q = 1.0f - anisotropy;
  const auto sum_squares = 2.0f * alpha * alpha;
  const auto ax = sqrt(sum_squares / (1.0f + q * q));
  constexpr auto delta = cycles_closure::microfacet_singular_alpha_product;
  constexpr float min_axis = 1.e-6f;
  const auto lower_bound = max(min_axis, delta / max(alpha, min_axis));
  const auto ay = max(q * ax, min(alpha, lower_bound));
  return make_float2(sqrt(sum_squares - ay * ay), ay);
}

[[nodiscard]] Float3 rotate_around_axis_turns(
    Expr<luisa::float3> point, Expr<luisa::float3> axis,
    Expr<float> turns) noexcept {
  const auto sc = cycles_fast_math::sine_cosine_cycles(turns);
  const auto cosine = sc.cosine;
  const auto sine = sc.sine;
  const auto one_minus_cosine = 1.0f - cosine;
  return make_float3(
      ((cosine + one_minus_cosine * axis.x * axis.x) * point.x) +
          ((one_minus_cosine * axis.x * axis.y - axis.z * sine) * point.y) +
          ((one_minus_cosine * axis.x * axis.z + axis.y * sine) * point.z),
      ((one_minus_cosine * axis.x * axis.y + axis.z * sine) * point.x) +
          ((cosine + one_minus_cosine * axis.y * axis.y) * point.y) +
          ((one_minus_cosine * axis.y * axis.z - axis.x * sine) * point.z),
      ((one_minus_cosine * axis.x * axis.z - axis.y * sine) * point.x) +
          ((one_minus_cosine * axis.y * axis.z + axis.x * sine) * point.y) +
          ((cosine + one_minus_cosine * axis.z * axis.z) * point.z));
}

/* Named word indices are the formal projection of
 * SVMNodePrincipledBsdfData. They deliberately replace positional parsing
 * with the same typed field boundary used by Cycles' svm_node_get<T>(). */
class PrincipledDataView final {
private:
  Cursor &_cursor;

  static constexpr std::uint32_t distribution_word = 0u;
  static constexpr std::uint32_t ior_word = 1u;
  static constexpr std::uint32_t roughness_word = 2u;
  static constexpr std::uint32_t sheen_weight_word = 3u;
  static constexpr std::uint32_t coat_weight_word = 4u;
  static constexpr std::uint32_t metallic_word = 5u;
  static constexpr std::uint32_t transmission_weight_word = 6u;
  static constexpr std::uint32_t subsurface_weight_word = 7u;
  static constexpr std::uint32_t base_color_word = 8u;
  static constexpr std::uint32_t alpha_word = 11u;
  static constexpr std::uint32_t diffuse_roughness_word = 12u;
  static constexpr std::uint32_t normal_offsets_word = 13u;
  static constexpr std::uint32_t specular_tint_word = 14u;
  static constexpr std::uint32_t specular_ior_level_word = 17u;
  static constexpr std::uint32_t anisotropic_word = 18u;
  static constexpr std::uint32_t anisotropic_rotation_word = 19u;
  static constexpr std::uint32_t emission_color_word = 20u;
  static constexpr std::uint32_t emission_strength_word = 23u;
  static constexpr std::uint32_t sheen_tint_word = 24u;
  static constexpr std::uint32_t sheen_roughness_word = 27u;
  static constexpr std::uint32_t coat_tint_word = 28u;
  static constexpr std::uint32_t coat_roughness_word = 31u;
  static constexpr std::uint32_t coat_ior_word = 32u;
  static constexpr std::uint32_t subsurface_method_word = 33u;
  static constexpr std::uint32_t subsurface_radius_word = 34u;
  static constexpr std::uint32_t subsurface_scale_word = 37u;
  static constexpr std::uint32_t subsurface_ior_word = 38u;
  static constexpr std::uint32_t subsurface_anisotropy_word = 39u;
  static constexpr std::uint32_t thin_film_thickness_word = 40u;
  static constexpr std::uint32_t thin_film_ior_word = 41u;
  static constexpr std::uint32_t thin_wall_value_word = 42u;
  static constexpr std::uint32_t thin_wall_offset_word = 43u;

  [[nodiscard]] Float input_float(Stack &stack,
                                  std::uint32_t word) const noexcept {
    return stack_load_input_float(stack, _cursor.word_at(word));
  }

  [[nodiscard]] Float3 input_float3(Stack &stack,
                                    std::uint32_t word) const noexcept {
    return stack_load_input_float3(stack, _cursor.word_at(word),
                                   _cursor.word_at(word + 1u),
                                   _cursor.word_at(word + 2u));
  }

public:
  struct NormalOffsets {
    Expr<std::uint32_t> normal;
    Expr<std::uint32_t> tangent;
    Expr<std::uint32_t> coat_normal;
  };

  explicit PrincipledDataView(Cursor &cursor) noexcept : _cursor{cursor} {}

  [[nodiscard]] Expr<std::uint32_t> distribution() const noexcept {
    return _cursor.word_at(distribution_word);
  }
  [[nodiscard]] Expr<std::uint32_t> flags() const noexcept {
    return _cursor.byte(_cursor.word_at(normal_offsets_word), 3u);
  }
  [[nodiscard]] Float ior(Stack &stack) const noexcept {
    return input_float(stack, ior_word);
  }
  [[nodiscard]] Float roughness(Stack &stack) const noexcept {
    return input_float(stack, roughness_word);
  }
  [[nodiscard]] Float sheen_weight(Stack &stack) const noexcept {
    return input_float(stack, sheen_weight_word);
  }
  [[nodiscard]] Float coat_weight(Stack &stack) const noexcept {
    return input_float(stack, coat_weight_word);
  }
  [[nodiscard]] Float metallic(Stack &stack) const noexcept {
    return input_float(stack, metallic_word);
  }
  [[nodiscard]] Float transmission_weight(Stack &stack) const noexcept {
    return input_float(stack, transmission_weight_word);
  }
  [[nodiscard]] Float subsurface_weight(Stack &stack) const noexcept {
    return input_float(stack, subsurface_weight_word);
  }
  [[nodiscard]] Float3 base_color(Stack &stack) const noexcept {
    return input_float3(stack, base_color_word);
  }
  [[nodiscard]] Float alpha(Stack &stack) const noexcept {
    return input_float(stack, alpha_word);
  }
  [[nodiscard]] Float diffuse_roughness(Stack &stack) const noexcept {
    return input_float(stack, diffuse_roughness_word);
  }
  [[nodiscard]] NormalOffsets normal_offsets() const noexcept {
    const auto packed = _cursor.word_at(normal_offsets_word);
    return {.normal = _cursor.byte(packed, 0u),
            .tangent = _cursor.byte(packed, 1u),
            .coat_normal = _cursor.byte(packed, 2u)};
  }
  [[nodiscard]] Float3 specular_tint(Stack &stack) const noexcept {
    return input_float3(stack, specular_tint_word);
  }
  [[nodiscard]] Float specular_ior_level(Stack &stack) const noexcept {
    return input_float(stack, specular_ior_level_word);
  }
  [[nodiscard]] Float anisotropic(Stack &stack) const noexcept {
    return input_float(stack, anisotropic_word);
  }
  [[nodiscard]] Float anisotropic_rotation(Stack &stack) const noexcept {
    return input_float(stack, anisotropic_rotation_word);
  }
  [[nodiscard]] Expr<std::uint32_t> emission_color_input_word() const noexcept {
    return _cursor.word_at(emission_color_word);
  }
  [[nodiscard]] Float3 emission_color(Stack &stack) const noexcept {
    return input_float3(stack, emission_color_word);
  }
  [[nodiscard]] Float emission_strength(Stack &stack) const noexcept {
    return input_float(stack, emission_strength_word);
  }
  [[nodiscard]] Float3 sheen_tint(Stack &stack) const noexcept {
    return input_float3(stack, sheen_tint_word);
  }
  [[nodiscard]] Float sheen_roughness(Stack &stack) const noexcept {
    return input_float(stack, sheen_roughness_word);
  }
  [[nodiscard]] Float3 coat_tint(Stack &stack) const noexcept {
    return input_float3(stack, coat_tint_word);
  }
  [[nodiscard]] Float coat_roughness(Stack &stack) const noexcept {
    return input_float(stack, coat_roughness_word);
  }
  [[nodiscard]] Float coat_ior(Stack &stack) const noexcept {
    return input_float(stack, coat_ior_word);
  }
  [[nodiscard]] Expr<std::uint32_t> subsurface_method() const noexcept {
    return _cursor.word_at(subsurface_method_word);
  }
  [[nodiscard]] Float3 subsurface_radius(Stack &stack) const noexcept {
    return input_float3(stack, subsurface_radius_word);
  }
  [[nodiscard]] Float subsurface_scale(Stack &stack) const noexcept {
    return input_float(stack, subsurface_scale_word);
  }
  [[nodiscard]] Float subsurface_ior(Stack &stack) const noexcept {
    return input_float(stack, subsurface_ior_word);
  }
  [[nodiscard]] Float subsurface_anisotropy(Stack &stack) const noexcept {
    return input_float(stack, subsurface_anisotropy_word);
  }
  [[nodiscard]] Float thin_film_thickness(Stack &stack) const noexcept {
    return input_float(stack, thin_film_thickness_word);
  }
  [[nodiscard]] Float thin_film_ior(Stack &stack) const noexcept {
    return input_float(stack, thin_film_ior_word);
  }
  [[nodiscard]] Float3 subsurface_color(Stack &stack) const noexcept {
    const auto offset = _cursor.byte(_cursor.word_at(thin_wall_offset_word),
                                     SVMNodePrincipledBsdfData::subsurface_color_byte);
    return stack_load_float3_default(stack, offset, make_float3(0.8f));
  }
  [[nodiscard]] Float3 coat_base_attenuation(Stack &stack) const noexcept {
    const auto encoded = _cursor.byte(_cursor.word_at(thin_wall_offset_word),
                                      SVMNodePrincipledBsdfData::coat_base_attenuation_byte);
    // Decode literal offsets on the host to preserve direct JIT stack indexing.
    if (const auto c = try_const_uint(encoded)) {
      if (*c == 0u) return make_float3(1.0f);
      return stack_load_float3(stack, *c - 1u);
    }
    return stack_load_float3_default(stack, (encoded - 1u) & 0xffu, make_float3(1.0f));
  }
  [[nodiscard]] Float3 transmission_tint(Stack &stack) const noexcept {
    const auto offset = _cursor.byte(_cursor.word_at(thin_wall_offset_word),
                                     SVMNodePrincipledBsdfData::transmission_tint_byte);
    return stack_load_float3_default(stack, offset, make_float3(1.0f));
  }
  [[nodiscard]] Int thin_wall(Stack &stack) const noexcept {
    const auto offset =
        _cursor.byte(_cursor.word_at(thin_wall_offset_word), 0u);
    if (const auto c = try_const_uint(offset)) {
      if (*c == static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
        return _cursor.word_at(thin_wall_value_word).bitcast<std::int32_t>();
      }
      return stack_load_int(stack, *c);
    }
    Int value = _cursor.word_at(thin_wall_value_word).bitcast<std::int32_t>();
    $if(offset != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      value = stack_load_int(stack, offset);
    };
    return value;
  }

  [[nodiscard]] std::optional<std::int32_t>
  try_const_thin_wall() const noexcept {
    const auto offset =
        _cursor.byte(_cursor.word_at(thin_wall_offset_word), 0u);
    const auto c = try_const_uint(offset);
    if (!c || *c != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      return std::nullopt;
    }
    const auto v = try_const_uint(_cursor.word_at(thin_wall_value_word));
    if (!v) {
      return std::nullopt;
    }
    return std::bit_cast<std::int32_t>(*v);
  }

  void advance() noexcept {
    _cursor.advance(static_cast<std::uint32_t>(
        sizeof(SVMNodePrincipledBsdfData) / sizeof(std::uint32_t)));
  }

  [[nodiscard]] bool is_static_pure_dielectric_specular() const noexcept {
    if (!_cursor.is_static()) {
      return false;
    }
    // A refractive surface can present the inverse IOR on its exit side.
    const auto offsets = _cursor.static_word_at(normal_offsets_word);
    if (offsets && (*offsets >> 24u) != 0u) { return false; }
    const auto read_const_float =
        [&](std::uint32_t word) noexcept -> std::optional<float> {
      const auto bits = try_const_uint(_cursor.word_at(word));
      if (!bits || (*bits >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
        return std::nullopt;
      }
      float value = 0.0f;
      std::memcpy(&value, &*bits, sizeof(value));
      if (!std::isfinite(value)) {
        return std::nullopt;
      }
      return value;
    };
    const auto read_ior_word_const_float =
        [&](std::uint32_t word) noexcept -> std::optional<float> {
      const auto bits = _cursor.static_word_at(word);
      if (!bits || (*bits >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
        return std::nullopt;
      }
      float value = 0.0f;
      std::memcpy(&value, &*bits, sizeof(value));
      if (!std::isfinite(value)) {
        return std::nullopt;
      }
      return value;
    };
    const auto ior_val = read_ior_word_const_float(ior_word);
    const auto spec_ior_val = read_const_float(specular_ior_level_word);
    const auto tint_r = read_const_float(specular_tint_word);
    const auto tint_g = read_const_float(specular_tint_word + 1u);
    const auto tint_b = read_const_float(specular_tint_word + 2u);
    const auto tf_val = read_const_float(thin_film_thickness_word);
    return ior_val && *ior_val > 1.0f && spec_ior_val &&
           *spec_ior_val == 0.5f && tint_r && tint_g && tint_b &&
           *tint_r == 1.0f && *tint_g == 1.0f && *tint_b == 1.0f &&
           tf_val && *tf_val <= THINFILM_THICKNESS_CUTOFF;
  }
};

[[nodiscard]] Float square(Expr<float> value) noexcept { return value * value; }

[[nodiscard]] Float3 color_power(Expr<luisa::float3> value,
                                 Expr<float> exponent) noexcept {
  return make_float3(pow(value.x, exponent), pow(value.y, exponent),
                     pow(value.z, exponent));
}

[[nodiscard]] Float f0_from_ior(Expr<float> ior) noexcept {
  return square((ior - 1.0f) / (ior + 1.0f));
}

[[nodiscard]] Float ior_from_f0(Expr<float> f0) noexcept {
  const auto root = sqrt(clamp(f0, 0.0f, 0.99f));
  return (1.0f + root) / (1.0f - root);
}

[[nodiscard]] Float safe_divide(Expr<float> numerator,
                                Expr<float> denominator) noexcept {
  return select(0.0f, numerator / denominator, denominator != 0.0f);
}

[[nodiscard]] Float3
closure_layering_weight(Expr<luisa::float3> layer_albedo,
                        Expr<luisa::float3> weight) noexcept {
  const auto relative_albedo =
      make_float3(safe_divide(layer_albedo.x, weight.x),
                  safe_divide(layer_albedo.y, weight.y),
                  safe_divide(layer_albedo.z, weight.z));
  const auto yz_maximum = select(relative_albedo.z, relative_albedo.y,
                                 relative_albedo.y > relative_albedo.z);
  const auto maximum =
      select(yz_maximum, relative_albedo.x, relative_albedo.x > yz_maximum);
  return weight * clamp(1.0f - maximum, 0.0f, 1.0f);
}

void emission_setup(ShaderData &shader_data,
                    Expr<luisa::float3> weight,
                    const SampledSpectrum *spectral_weight) noexcept {
  $if((shader_data.flag & shader_data_emission) != 0u) {
    shader_data.closure_emission_background += weight;
    if (spectral_weight != nullptr &&
        shader_data.spectral_emission_background.has_value()) {
      *shader_data.spectral_emission_background += *spectral_weight;
    }
  }
  $else {
    shader_data.flag |= shader_data_emission;
    shader_data.closure_emission_background = weight;
    if (spectral_weight != nullptr &&
        shader_data.spectral_emission_background.has_value()) {
      *shader_data.spectral_emission_background = *spectral_weight;
    }
  };
}

} // namespace

void node_principled_bsdf(const KernelGlobals &kernel_globals, Cursor &cursor,
                          Stack &stack, Expr<float> mix_weight,
                          Expr<std::uint32_t> closure_options,
                          bool evaluate_bsdf, bool subsurface_enabled,
                          ShaderData &shader_data,
                          const PathState &path_state,
                          const EvaluationTransition &transition) noexcept {
  PrincipledDataView data{cursor};
  const auto usage = kernel_globals.closure_usage();
  const bool has_alpha = usage.has_principled(ClosureUsage::principled_alpha);
  const bool has_alpha_transmission =
      has_alpha && usage.has_principled(ClosureUsage::principled_alpha_transmission);
  const bool has_sheen = usage.has_principled(ClosureUsage::principled_sheen);
  const bool has_coat = usage.has_principled(ClosureUsage::principled_coat);
  const bool has_emission =
      usage.has_principled(ClosureUsage::principled_emission);
  const bool has_anisotropic =
      usage.has_principled(ClosureUsage::principled_anisotropic);
  const bool has_anisotropic_transmission =
      usage.has_principled(ClosureUsage::principled_anisotropic_transmission);
  const bool has_metallic =
      usage.has_principled(ClosureUsage::principled_metallic);
  const bool has_constant_metal =
      usage.has_principled(ClosureUsage::principled_metal_constant_color);
  const bool has_rgb_f0 =
      usage.has_principled(ClosureUsage::principled_specular_rgb_f0);
  const bool has_transmission =
      usage.has_principled(ClosureUsage::principled_transmission);
  const bool has_thin_wall =
      usage.has_principled(ClosureUsage::principled_thin_wall);
  const bool has_thin_film =
      kernel_globals.may_have_thin_film() &&
      usage.has_principled(ClosureUsage::principled_thin_film);
  const bool has_oren_nayar =
      usage.has_principled(ClosureUsage::principled_oren_nayar);
  const bool has_single_ggx =
      usage.has_principled(ClosureUsage::principled_single_ggx);
  const bool has_multi_ggx =
      usage.has_principled(ClosureUsage::principled_multi_ggx);
  const bool compiler_validated_dist =
      usage.principled_mask != ClosureUsage::principled_all &&
      (has_single_ggx != has_multi_ggx);
  const bool has_coat_tint =
      usage.has_principled(ClosureUsage::principled_coat_tint);
  const bool has_open_pbr_layers =
      usage.has_principled(ClosureUsage::principled_open_pbr_layers);
  const bool separate_sheet_tint =
      has_open_pbr_layers && has_transmission && has_thin_wall && has_coat && has_coat_tint;
  const auto uses_open_pbr_layers = [&]() noexcept -> Bool {
    using Data = SVMNodePrincipledBsdfData;
    if (!has_open_pbr_layers) { return false; }
    return (cursor.byte(closure_options, Data::options_byte) &
            unsigned(Data::open_pbr_layers)) != 0u;
  };
  const bool has_coat_normal =
      usage.has_principled(ClosureUsage::principled_coat_normal);
  const bool has_nondefault_specular_ior =
      usage.has_principled(ClosureUsage::principled_nondefault_specular_ior);
  const bool has_specular_tint =
      usage.has_principled(ClosureUsage::principled_specular_tint);
  const bool has_weighted_reflection =
      usage.has_principled(ClosureUsage::principled_weighted_reflection);
  // Thin sheets use two surface lobes and allocate no BSSRDF. A scene
  // containing only thin sheets can legitimately omit the BSSRDF kernel.
  const bool has_subsurface =
      (subsurface_enabled || has_thin_wall) &&
      usage.has_principled(ClosureUsage::principled_subsurface);
  const auto const_thin_wall =
      (has_thin_wall && (has_transmission || has_subsurface))
          ? data.try_const_thin_wall()
          : std::nullopt;
  const bool thin_wall_always_on =
      const_thin_wall.has_value() && *const_thin_wall != 0;
  const bool thin_wall_always_off =
      const_thin_wall.has_value() && *const_thin_wall == 0;
  constexpr std::uint64_t bssrdf_closure_mask =
      ClosureUsage::bit(CLOSURE_BSSRDF_BURLEY_ID) |
      ClosureUsage::bit(CLOSURE_BSSRDF_RANDOM_WALK_ID) |
      ClosureUsage::bit(CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID) |
      ClosureUsage::bit(CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID);
  const bool may_emit_bssrdf =
      (usage.surface_closure_mask & bssrdf_closure_mask) != 0ull;

  Float sheen_weight = 0.0f;
  if (has_sheen) {
    sheen_weight = max(data.sheen_weight(stack), 0.0f);
  }
  Float coat_weight = 0.0f;
  if (has_coat) {
    coat_weight = max(data.coat_weight(stack), 0.0f);
  }
  Bool subset_supported = true;
  Float metallic = 0.0f;
  Float transmission_weight = 0.0f;
  Float subsurface_weight = 0.0f;
  Int thin_wall = 0;
  Bool preserve_energy = Bool{has_multi_ggx};
  if (evaluate_bsdf) {
    if (has_metallic) {
      metallic = clamp(data.metallic(stack), 0.0f, 1.0f);
    }
    if (has_transmission) {
      transmission_weight = clamp(data.transmission_weight(stack), 0.0f, 1.0f);
    }
    if (has_subsurface) {
      subsurface_weight = clamp(data.subsurface_weight(stack), 0.0f, 1.0f);
    }
    if (has_thin_wall && (has_transmission || has_subsurface) &&
        !const_thin_wall.has_value()) {
      thin_wall = data.thin_wall(stack);
    }
    if (has_subsurface && !subsurface_enabled && !thin_wall_always_on) {
      // A dynamic ThinWall input can still select the opaque case.
      subsurface_weight = select(0.0f, subsurface_weight, thin_wall != 0);
    }
    if (!compiler_validated_dist) {
      const auto distribution = data.distribution();
      const Bool valid_distribution =
          (distribution ==
           static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID)) |
          (distribution == static_cast<std::uint32_t>(
                               CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID));
      subset_supported &= valid_distribution;
      preserve_energy =
          distribution ==
          static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID);
    }
  }

  const auto diffuse_visibility =
      (path_state.visibility & path_ray_visibility_diffuse) != 0u;
  const Bool reflective_caustics =
      kernel_globals.caustics_reflective() | !diffuse_visibility;
  const Bool refractive_caustics =
      kernel_globals.caustics_refractive() | !diffuse_visibility;

  $if(subset_supported) {
    const auto normal_offsets = data.normal_offsets();
    auto normal =
        stack_load_float3_default(stack, normal_offsets.normal, shader_data.N);
    normal =
        native_vector_math::safe_normalize_nonzero_or(normal, shader_data.N);

    // Presence scales the entire stack. Optical transparency leaves
    // emission, metal, clearcoat and dielectric reflection intact. A
    // refractive boundary is traversed by the BSDF continuation. Also
    // making it a transparent shadow would count that connection twice.
    Float3 weight = make_float3(mix_weight);
    Float optical_transmission = 0.0f;
    if (has_alpha) {
      const auto alpha = clamp(data.alpha(stack), 0.0f, 1.0f);
      const auto coverage = [&] {
        transparent_setup(shader_data, path_state, weight * (1.0f - alpha));
        weight *= alpha;
      };
      $if(alpha < 1.0f) {
        if (has_alpha_transmission) {
          $if((data.flags() & static_cast<std::uint32_t>(
                                 SVMNodePrincipledBsdfData::alpha_transmission)) != 0u) {
            optical_transmission = 1.0f - alpha;
          }
          $else { coverage(); };
        } else {
          coverage();
        }
      };
    }

    /* First layer: Sheen. Cycles blends its normal toward Coat Normal before
     * LTC setup, even though Coat itself is the next layer. */
    if (has_sheen) {
      $if(sheen_weight > CLOSURE_WEIGHT_CUTOFF) {
        const auto sheen_tint = max(data.sheen_tint(stack), make_float3(0.0f));
        const auto sheen_roughness =
            clamp(data.sheen_roughness(stack), 0.0f, 1.0f);
        Float3 sheen_normal = normal;
        if (has_coat_normal) {
          const auto coat_normal = native_vector_math::safe_normalize_nonzero_or(
              stack_load_float3_default(stack, normal_offsets.coat_normal,
                                        normal),
              shader_data.N);
          sheen_normal = native_vector_math::safe_normalize_nonzero(
              lerp(normal, coat_normal, clamp(coat_weight, 0.0f, 1.0f)));
        }
        const auto layer_albedo = principled_sheen_setup(
            kernel_globals, shader_data, path_state,
            sheen_weight * sheen_tint * weight, sheen_normal, sheen_roughness,
            uses_open_pbr_layers(), sheen_weight * weight);
        weight = closure_layering_weight(layer_albedo, weight);
      };
    }

    Float3 sheet_weight = weight;
    /* Second layer: Coat. The reflective dielectric closure and the tinted
     * medium attenuation are distinct Cycles transitions: disabling
     * reflective caustics skips only the former. */
    const auto valid_reflection_normal =
        (evaluate_bsdf || (has_coat && !has_coat_normal))
            ? maybe_ensure_valid_specular_reflection(shader_data, normal)
            : normal;
    if (has_coat) {
      $if(coat_weight > CLOSURE_WEIGHT_CUTOFF) {
        const auto coat_roughness =
            clamp(data.coat_roughness(stack), 0.0f, 1.0f);
        const auto coat_ior = max(data.coat_ior(stack), 1.0f);
        Float3 valid_coat_normal = valid_reflection_normal;
        if (has_coat_normal) {
          const auto coat_normal = native_vector_math::safe_normalize_nonzero_or(
              stack_load_float3_default(stack, normal_offsets.coat_normal,
                                        normal),
              shader_data.N);
          valid_coat_normal =
              maybe_ensure_valid_specular_reflection(shader_data, coat_normal);
        }

        $if(reflective_caustics) {
          const auto coat = [&]() noexcept -> AnisotropicLobeParams {
            const auto alpha = clamp(square(coat_roughness), 0.0f, 1.0f);
            if (!usage.has_principled(ClosureUsage::principled_coat_anisotropic)) {
              return {alpha, alpha, make_float3(0.0f)};
            }
            using Data = SVMNodePrincipledBsdfData;
            Float2 axes = make_float2(alpha);
            Float3 tangent = make_float3(0.0f);
            $if((cursor.byte(closure_options, Data::options_byte) &
                 unsigned(Data::coat_anisotropy)) != 0u) {
              const auto amount = stack_load_float_default(
                  stack, cursor.byte(closure_options, Data::coat_anisotropy_byte), 0.0f);
              $if(amount > 0.0f) {
                const auto t = stack_load_float3_default(
                    stack, cursor.byte(closure_options, Data::coat_tangent_byte),
                    make_float3(0.0f));
                tangent = cycles_sample_mapping::make_orthonormals_safe_tangent(
                    valid_coat_normal, t).tangent;
                axes = open_pbr_widths(alpha, min(amount, 1.0f));
              };
            };
            return {axes.x, axes.y, tangent};
          }();
          const auto layer_albedo = principled_coat_setup(
              kernel_globals, shader_data, path_state, coat_weight * weight,
              valid_coat_normal, coat.tangent, coat.alpha_x, coat.alpha_y, coat_ior);
          weight = closure_layering_weight(layer_albedo, weight);
        };

        if (has_coat_tint) {
          if (separate_sheet_tint) { sheet_weight = weight; }
          const auto coat_tint = max(data.coat_tint(stack), make_float3(0.0f));
          $if(any(coat_tint != make_float3(1.0f))) {
            const auto cosine_incoming = dot(shader_data.wi, valid_coat_normal);
            const auto cos2_t =
                1.0f - (1.0f / square(coat_ior)) *
                           (1.0f - square(cosine_incoming));
            // coat_ior >= 1 keeps cos2_t >= 0; native rsqrt replaces the
            // scalar 1 / sqrt normalization while preserving +inf at 0.
            const Bool nonzero_cos2_t = cos2_t != 0.0f;
            const auto optical_depth = select(
                std::numeric_limits<float>::infinity(),
                rsqrt(select(1.0f, cos2_t, nonzero_cos2_t)),
                nonzero_cos2_t);
            const auto round_trip = color_power(coat_tint, optical_depth);
            if (separate_sheet_tint) {
              // The OpenPBR sheet BTDF crosses the exterior coat once.
              // Keep a separate weight so black tint needs no division.
              sheet_weight *= lerp(make_float3(1.0f), sqrt(round_trip), coat_weight);
            }
            weight *= lerp(make_float3(1.0f), round_trip, coat_weight);
          };
        }
      };
    }

    if (has_emission) {
      const auto emission_strength_val = data.emission_strength(stack);
      const auto emission = data.emission_color(stack) * emission_strength_val;
      const bool has_spectral =
          shader_data.spectral_active() &&
          shader_data.spectral_emission_background.has_value();
      $if(any(emission != make_float3(0.0f))) {
        std::optional<SampledSpectrum> spectral_emission;
        if (has_spectral) {
          const auto &spec = *shader_data.spectrum;
          const auto &swl = *shader_data.wavelengths;
          spectral_emission.emplace(
              spec.decode_illuminant_eval(emission * weight, swl));
          if (stack.is_spectral()) {
            const auto em_bits = data.emission_color_input_word();
            const auto apply_direct = [&](Expr<std::uint32_t> off) noexcept {
              auto slot_spd = spec.zero();
              $if(stack.try_load_spectral_slot(off, slot_spd)) {
                const auto layer_atten =
                    spec.decode_reflectance_eval(weight, swl);
                *spectral_emission =
                    slot_spd * emission_strength_val * layer_atten;
              };
            };
            if (const auto c = try_const_uint(em_bits)) {
              if ((*c >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
                apply_direct(*c & 0xffu);
              }
            } else if (!stack.is_direct_jit()) {
              $if((em_bits >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
                apply_direct(em_bits & 0xffu);
              };
            }
          }
        }
        emission_setup(shader_data, emission * weight,
                       spectral_emission ? &*spectral_emission : nullptr);
      };
    }

    const auto emit_opacity_transmission = [&](Expr<luisa::float3> remaining, Expr<float> ior) {
      const auto allocated = bsdf_allocate_typed(
          shader_data, remaining * optical_transmission,
          static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID),
          valid_reflection_normal);
      $if(allocated.valid) {
        const auto back = (shader_data.flag & shader_data_backfacing) != 0u;
        shader_data.closure->set_microfacet_param(allocated.index, MicrofacetParam{
            .alpha_x = 0.0f,
            .alpha_y = 0.0f,
            .ior = select(ior, 1.f / ior, back),
            .energy_scale = 1.0f,
            .fresnel_type = static_cast<std::uint32_t>(MicrofacetFresnel::none),
            .T = make_float3(0.0f)});
        shader_data.flag |= shader_data_bsdf | shader_data_bsdf_has_transmission;
      };
    };
    const auto principled_base = [&] {
      // Internal coat reflections attenuate all substrate BSDFs together.
      // Coat reflection, sheen, emission and opacity stay outside this term.
      if (has_coat && usage.has_principled(ClosureUsage::principled_coat_base_attenuation)) {
        const auto attenuation = data.coat_base_attenuation(stack);
        weight *= attenuation;
        if (separate_sheet_tint) { sheet_weight *= attenuation; }
      }
      const auto base_color = max(data.base_color(stack), make_float3(0.0f));
      const auto relative_ior = max(data.ior(stack), 1.0e-5f);
      Float ior = relative_ior;
      Float window_ior = relative_ior;
      if (has_open_pbr_layers && has_thin_wall && has_transmission && has_coat) {
        const Bool sheet = thin_wall_always_on ? Bool{true} : thin_wall != 0;
        $if(uses_open_pbr_layers() & sheet & (coat_weight > 0.0f)) {
          const auto outside = lerp(1.0f, max(data.coat_ior(stack), 1.0e-5f), coat_weight);
          window_ior = relative_ior * outside;
          // A coat does not bend the ray explicitly. Suppress spurious
          // total internal reflection for a lower-index base inside it.
          $if((relative_ior < 1.0f) & (window_ior >= 1.0f)) {
            ior = 1.0f / relative_ior;
          };
        };
      }
      const auto roughness = clamp(data.roughness(stack), 0.0f, 1.0f);
      const auto base_alpha = square(roughness);
      // A reflection layer scales the dielectric lobe at all angles. Ordinary
      // Principled materials adjust F0 instead. Keep the two interpretations
      // separate even when they occur in the same shader table.
      struct SpecularParams {
        Expr<float> level;
        Expr<luisa::float3> f0_tint;
        Expr<luisa::float3> reflectance_scale;
        Expr<luisa::float3> metal_edge;
      };
      const auto specular = [&]() noexcept -> SpecularParams {
        const auto white = make_float3(1.0f);
        const Float3 tint = has_specular_tint
                                ? max(data.specular_tint(stack), make_float3(0.0f))
                                : white;
        Float level = 0.5f;
        if (has_nondefault_specular_ior) {
          level = max(data.specular_ior_level(stack), 0.0f);
        }
        if (!has_weighted_reflection) { return {level, tint, white, tint}; }
        const auto weighted = (data.flags() & unsigned(
            SVMNodePrincipledBsdfData::weighted_reflection)) != 0u;
        const auto scale = tint * (2.0f * level);
        return {select(level, 0.5f, weighted), select(tint, white, weighted),
                select(white, scale, weighted), select(tint, scale, weighted)};
      }();
      struct ThinFilmParams {
        Expr<float> thickness;
        Expr<float> ior;
      };
      const auto film = [&]() noexcept -> ThinFilmParams {
        if (!has_thin_film) {
          return {0.0f, 0.0f};
        }
        const Float thickness = data.thin_film_thickness(stack);
        return {thickness,
                select(0.0f, max(data.thin_film_ior(stack), 1.0e-5f),
                       thickness > THINFILM_THICKNESS_CUTOFF)};
      }();
      const Expr<float> thin_film_thickness = film.thickness;
      const Expr<float> thin_film_ior = film.ior;

      // Isotropic materials keep alpha/tangent in SSA registers instead of
      // extending mutable Var live ranges across every BSDF lobe.
      const auto aniso = [&]() noexcept -> AnisotropicLobeParams {
        if (!has_anisotropic) {
          return {base_alpha, base_alpha, make_float3(0.0f)};
        }
        Float ax = base_alpha;
        Float ay = base_alpha;
        Float3 tan = make_float3(0.0f);
        const auto anisotropic = clamp(data.anisotropic(stack), 0.0f, 1.0f);
        const auto tangent_offset = normal_offsets.tangent;
        $if((anisotropic > 0.0f) &
            (tangent_offset != static_cast<std::uint32_t>(SVM_STACK_INVALID))) {
          tan = stack_load_float3(stack, tangent_offset);
          const auto aspect = sqrt(1.0f - anisotropic * 0.9f);
          ax /= aspect;
          ay *= aspect;
          if (has_anisotropic_transmission) {
            using Data = SVMNodePrincipledBsdfData;
            const auto flags = data.flags();
            $if((flags & unsigned(Data::anisotropic_transmission)) != 0u) {
              tan = cycles_sample_mapping::make_orthonormals_safe_tangent(
                        valid_reflection_normal, tan).tangent;
              $if((flags & unsigned(Data::open_pbr_anisotropy)) != 0u) {
                const auto axes = open_pbr_widths(base_alpha, anisotropic);
                ax = axes.x;
                ay = axes.y;
              };
            };
          }
            const auto rotation = data.anisotropic_rotation(stack);
            $if(rotation != 0.0f) {
              tan = rotate_around_axis_turns(tan, normal, rotation);
            };
        };
        return {ax, ay, tan};
      }();
      const Expr<float> alpha_x = aniso.alpha_x;
      const Expr<float> alpha_y = aniso.alpha_y;
      const Expr<float3> tangent = aniso.tangent;
      // Keep Blender's original isotropic glass in a mixed shader.
      // Only MaterialX base interfaces share the anisotropic NDF.
      const auto glass = [&]() noexcept -> AnisotropicLobeParams {
        if (!has_anisotropic_transmission) {
          return {base_alpha, base_alpha, make_float3(0.0f)};
        }
        const auto shared = (data.flags() & unsigned(
            SVMNodePrincipledBsdfData::anisotropic_transmission)) != 0u;
        return {select(base_alpha, alpha_x, shared), select(base_alpha, alpha_y, shared),
                select(make_float3(0.0f), tangent, shared)};
      }();

      /* Metallic component. Cycles' closure allocation is conditional on
       * reflective caustics, but attenuation of all lower BSDF components is
       * unconditional. */
      if (has_metallic) {
        $if(metallic > CLOSURE_WEIGHT_CUTOFF) {
          $if(reflective_caustics) {
            Float3 metal_weight = metallic * weight;
            Float3 metal_f0 = base_color;
            Float3 metal_tint = specular.metal_edge;
            if (has_constant_metal) {
              // A GGX mirror of unit Fresnel times the RGB reflectance
              // keeps F0 == F90, including at grazing incidence. Match the
              // diffuse branch for scene-linear albedos above one. The
              // closure weight carries this gain, never the Fresnel fit.
              const auto constant = (data.flags() & static_cast<std::uint32_t>(
                  SVMNodePrincipledBsdfData::metal_constant_color)) != 0u;
              metal_weight = select(metal_weight,
                                    metal_weight * base_color, constant);
              metal_f0 = select(metal_f0, make_float3(1.f), constant);
              metal_tint = select(metal_tint, make_float3(1.f), constant);
            }
            principled_metallic_setup(
                kernel_globals, shader_data, metal_weight,
                valid_reflection_normal, tangent, alpha_x, alpha_y, metal_f0,
                metal_tint, thin_film_thickness, thin_film_ior,
                preserve_energy);
          };
          weight *= 1.0f - metallic;
          if (separate_sheet_tint) { sheet_weight *= 1.0f - metallic; }
        };
      }

      /* Transmission component. Cycles' thin-walled branch first resolves
       * the two-interface Fresnel series into two independent closures;
       * thick walls retain the generalized-Schlick glass closure. */
      if (has_transmission) {
        $if(transmission_weight > CLOSURE_WEIGHT_CUTOFF) {
          $if(reflective_caustics | refractive_caustics) {
            // Cycles splits its base tint over two interfaces. A material
            // with an independent BTDF supplies a per-interface color instead.
            const auto clamped = min(base_color, make_float3(1.0f));
            Float3 sheet_tint = clamped;
            Float3 interface_tint = sqrt(clamped);
            if (usage.has_principled(ClosureUsage::principled_independent_transmission)) {
              $if((data.flags() & unsigned(SVMNodePrincipledBsdfData::independent_transmission)) != 0u) {
                sheet_tint = max(data.transmission_tint(stack), make_float3(0.0f));
                interface_tint = sheet_tint;
              };
            }
            const auto emit_sheet = [&] {
              const auto open_pbr = uses_open_pbr_layers();
              // A homogeneous material set selects one model at recording
              // time. A mixed set resolves it from this instruction.
              using Data = SVMNodePrincipledBsdfData;
              const auto modes = usage.principled_mask & ClosureUsage::principled_sheet_modes;
              const auto uses_model = [&](unsigned flag, unsigned option) -> Bool {
                if (modes == 0u) { return option == Data::sheet_cycles; }
                if ((modes & flag) == 0u) { return false; }
                if (modes == flag) { return true; }
                const auto bits = cursor.byte(closure_options, Data::options_byte);
                return (bits & unsigned(Data::sheet_mask)) == option;
              };
              const auto transmitted = separate_sheet_tint
                  ? select(weight, sheet_weight, open_pbr) : weight;
              principled_thin_wall_setup(
                  kernel_globals, shader_data, path_state,
                  transmission_weight * weight, transmission_weight * transmitted,
                  open_pbr,
                  uses_model(ClosureUsage::principled_sheet_multi, Data::sheet_multi),
                  uses_model(ClosureUsage::principled_sheet_cycles, Data::sheet_cycles),
                  valid_reflection_normal, glass.tangent, glass.alpha_x, glass.alpha_y,
                  ior, window_ior, reflective_caustics, refractive_caustics, specular.f0_tint,
                  specular.reflectance_scale, sheet_tint,
                  thin_film_thickness, thin_film_ior);
            };
            if (has_thin_wall && thin_wall_always_on) {
              emit_sheet();
            } else if (has_thin_wall && !thin_wall_always_off) {
              $if(thin_wall != 0) { emit_sheet(); }
              $else {
                principled_transmission_setup(
                    kernel_globals, shader_data, transmission_weight * weight,
                    valid_reflection_normal, glass.tangent, glass.alpha_x, glass.alpha_y, ior,
                    reflective_caustics, refractive_caustics, specular.f0_tint,
                    specular.reflectance_scale, interface_tint, thin_film_thickness,
                    thin_film_ior, preserve_energy);
              };
            } else {
              principled_transmission_setup(
                  kernel_globals, shader_data, transmission_weight * weight,
                  valid_reflection_normal, glass.tangent, glass.alpha_x, glass.alpha_y, ior, reflective_caustics,
                  refractive_caustics, specular.f0_tint,
                  specular.reflectance_scale, interface_tint,
                  thin_film_thickness, thin_film_ior, preserve_energy);
            }
          };
          weight *= 1.0f - transmission_weight;
        };
      }

      Float base_eta = ior;
      if (has_alpha_transmission) {
        $if((optical_transmission > 0.0f) &
            ((shader_data.flag & shader_data_backfacing) != 0u)) {
          base_eta = 1.0f / ior;
        };
      }
      struct SpecularIorParams {
        Expr<float> eta;
        Expr<float> level;
      };
      const auto specular_ior = [&]() noexcept -> SpecularIorParams {
        if (!has_nondefault_specular_ior) {
          return {base_eta, 0.5f};
        }
        const auto level = specular.level;
        Float adjusted_eta = base_eta;
        $if(level != 0.5f) {
          const auto adjusted_f0 = f0_from_ior(base_eta) * (2.0f * level);
          adjusted_eta = ior_from_f0(adjusted_f0);
          $if(ior < 1.0f) { adjusted_eta = 1.0f / adjusted_eta; };
        };
        return {adjusted_eta, level};
      }();
      const Expr<float> eta = specular_ior.eta;
      const Expr<float> specular_ior_level = specular_ior.level;

      Bool rgb_f0 = false;
      if (has_rgb_f0) {
        rgb_f0 = (data.flags() & static_cast<std::uint32_t>(
            SVMNodePrincipledBsdfData::specular_rgb_f0)) != 0u;
      }
      const Bool specular_active =
          has_thin_film
              ? (reflective_caustics &
                 ((eta != 1.0f) | rgb_f0 |
                  (thin_film_thickness > THINFILM_THICKNESS_CUTOFF)))
              : (reflective_caustics & ((eta != 1.0f) | rgb_f0));
      $if(specular_active) {
        // Defer F0's scalar division until the specular lobe is live.
        // SpecularTint carries the authored RGB F0 in this model.
        const auto f0 = select(f0_from_ior(eta), 1.0f, rgb_f0);
        const auto layer_albedo = principled_specular_setup(
            kernel_globals, shader_data, weight * specular.reflectance_scale,
            valid_reflection_normal, tangent, alpha_x, alpha_y, eta, f0, specular.f0_tint,
            thin_film_thickness, thin_film_ior, preserve_energy,
            cursor.is_static(), data.is_static_pure_dielectric_specular(),
            specular_ior_level, rgb_f0);
        weight = closure_layering_weight(layer_albedo, weight);
      };

      // Split the energy remaining below reflection. A smooth, untinted
      // refracted lobe sits alongside diffuse, independent of reflective
      // roughness. The reflection layer has already accounted for Fresnel.
      if (has_alpha_transmission && shader_data.closure != nullptr) {
        $if(optical_transmission > 0.0f) {
          $if(refractive_caustics) {
            emit_opacity_transmission(weight, ior);
          };
          weight *= 1.f - optical_transmission;
        };
      }

      if (has_subsurface) {
        /* Diffuse/Subsurface component. Thin Wall emits ordinary surface
         * lobes; thick walls allocate and finalize the typed Bssrdf record. */
        $if(subsurface_weight > CLOSURE_WEIGHT_CUTOFF) {
          // The diffuse and subsurface albedos can be independent. A single
          // premixed color would apply the mix factor twice to both lobes.
          Float3 albedo = min(base_color, make_float3(1.0f));
          if (usage.has_principled(ClosureUsage::principled_independent_subsurface)) {
            $if((data.flags() & unsigned(SVMNodePrincipledBsdfData::independent_subsurface)) != 0u) {
              albedo = clamp(data.subsurface_color(stack), make_float3(0.0f), make_float3(1.0f));
            };
          }
          const auto subsurface_anisotropy = data.subsurface_anisotropy(stack);
          const auto closure_weight =
              albedo * subsurface_weight * weight;
          const auto emit_thin_subsurface = [&] {
            thin_subsurface_setup(
                shader_data, normal, closure_weight, subsurface_anisotropy,
                clamp(data.diffuse_roughness(stack), 0.0f, 1.0f),
                albedo);
          };
          const auto emit_thick_subsurface = [&] {
            if (!may_emit_bssrdf) {
              diffuse_setup(shader_data, valid_reflection_normal,
                            closure_weight);
              return;
            }
            const auto method = data.subsurface_method();
            Float subsurface_ior = eta;
            $if(method == static_cast<std::uint32_t>(
                              CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID)) {
              subsurface_ior = data.subsurface_ior(stack);
            };
            bssrdf_setup(
                shader_data, path_state, method, closure_weight,
                max(data.subsurface_radius(stack) *
                        data.subsurface_scale(stack),
                    make_float3(0.0f)),
                albedo, valid_reflection_normal,
                base_alpha, subsurface_ior, subsurface_anisotropy);
          };
          if (!subsurface_enabled || thin_wall_always_on) {
            emit_thin_subsurface();
          } else if (has_thin_wall && !thin_wall_always_off) {
            $if(thin_wall != 0) { emit_thin_subsurface(); }
            $else { emit_thick_subsurface(); };
          } else {
            emit_thick_subsurface();
          }
        };
      }

      const auto diffuse_weight =
          base_color * (1.0f - subsurface_weight) * weight;
      if (has_oren_nayar) {
        const auto diffuse_roughness =
            clamp(data.diffuse_roughness(stack), 0.0f, 1.0f);
        $if(diffuse_roughness < 1.0e-5f) {
          diffuse_setup(shader_data, normal, diffuse_weight);
        }
        $else {
          oren_nayar_setup(shader_data, normal, diffuse_weight,
                           diffuse_roughness, base_color);
        };
      } else {
        diffuse_setup(shader_data, normal, diffuse_weight);
      }
    };
    if (evaluate_bsdf) {
      if (has_constant_metal || has_rgb_f0) {
        using Data = SVMNodePrincipledBsdfData;
        const auto flags = data.flags();
        const auto is_metal_workflow =
            (flags & static_cast<std::uint32_t>(Data::metal_constant_color)) != 0u;
        const auto is_spec_workflow =
            (flags & static_cast<std::uint32_t>(Data::specular_rgb_f0)) != 0u;
        // Only a transmitting dielectric uses the coupled interface. In a
        // metallic mixture the base reflection still has a single GGX alpha.
        const auto mixed_metal = is_metal_workflow & (metallic > 0.0f);
        $if ((is_metal_workflow | is_spec_workflow) &
             ((optical_transmission == 0.0f) | mixed_metal) & (transmission_weight == 0.0f)) {
          // Preview Surface adds one reflective GGX lobe to the diffuse
          // substrate. Layer attenuation from coat has already been applied.
          const auto base = max(data.base_color(stack), make_float3(0.0f));
          $if (reflective_caustics) {
            const auto metal = min(base, make_float3(1.0f));
            const auto dielectric = make_float3(f0_from_ior(
                max(data.ior(stack), 0.0f)));
            Float3 f0 = lerp(dielectric, metal, metallic);
            if (has_rgb_f0) {
              const auto spec = clamp(data.specular_tint(stack),
                                      make_float3(0.0f), make_float3(1.0f));
              f0 = select(f0, spec, is_spec_workflow);
            }
            const auto f90 = lerp(make_float3(1.0f), metal, metallic);
            preview_specular_setup(kernel_globals, shader_data, weight,
                                   valid_reflection_normal, data.roughness(stack),
                                   f0, f90);
          };
          const auto substrate = weight * (1.0f - metallic);
          if (has_alpha_transmission && shader_data.closure != nullptr) {
            $if ((optical_transmission > 0.0f) & (metallic < 1.0f) & refractive_caustics) {
              const auto ior = max(data.ior(stack), 1.0e-5f);
              Float3 remaining = substrate;
              $if (reflective_caustics & (ior != 1.0f)) {
                const auto back = (shader_data.flag & shader_data_backfacing) != 0u;
                const auto eta = select(ior, 1.0f / ior, back);
                const auto albedo = dielectric_interface_albedo(
                    kernel_globals, shader_data.wi, valid_reflection_normal, eta,
                    clamp(data.roughness(stack), 0.0f, 1.0f), preserve_energy);
                remaining = closure_layering_weight(substrate * albedo, substrate);
              };
              emit_opacity_transmission(remaining, ior);
            };
          }
          diffuse_setup(shader_data, normal, substrate * (1.0f - optical_transmission) * base);
        }
        $else { principled_base(); };
      } else {
        principled_base();
      }
    }
  }
  $else { transition.unsupported(); };

  data.advance();
}

} // namespace psycles::luisa_backend::cycles_svm::detail
