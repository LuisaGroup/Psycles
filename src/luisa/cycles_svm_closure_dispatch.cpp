/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "../render/surfaces/bssrdf.h"
#include "cycles_svm_closure_layout.h"
#include "../render/surfaces/hair.h"
#include "../render/shaders/context/evaluation.h"
#include "../render/surfaces/microfacet.h"
#include "../render/surfaces/measured.h"
#include "../render/surfaces/scattering.h"
#include "cycles_svm_principled.h"
#include "cycles_svm_principled_hair.h"
#include "../render/surfaces/ray_portal.h"
#include "../render/surfaces/sheen.h"
#include "../render/surfaces/simple_closure.h"
#include "../render/surfaces/toon.h"

#include <psycles/luisa/native_vector_math.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>

#include <luisa/dsl/sugar.h>

#define PSYCLES_SVM_CASE(node) $case(static_cast<std::uint32_t>(node))

namespace psycles::luisa_backend::cycles_svm {

using namespace luisa::compute;
using namespace compiler::cycles_svm;

namespace detail {

void node_closure_set_weight(Cursor &cursor, Float3 &closure_weight,
                             SpectralClosureWeight *spectral_weight) noexcept {
  const auto x = cursor.floating();
  const auto y = cursor.floating();
  const auto z = cursor.floating();
  closure_weight = make_float3(x, y, z);
  if (spectral_weight != nullptr) {
    spectral_weight->valid = 0u;
  }
}

void node_closure_weight(Cursor &cursor, Stack &stack, Float3 &closure_weight,
                         SpectralClosureWeight *spectral_weight) noexcept {
  const auto packed = cursor.word();
  const auto offset = cursor.byte(packed, 0u);
  closure_weight = stack_load_float3(stack, offset);
  if (spectral_weight != nullptr && stack.is_spectral()) {
    const Bool found =
        stack.try_load_spectral_slot(offset, spectral_weight->spd);
    spectral_weight->valid = select(0u, 1u, found);
  }
}

void node_emission_weight(Cursor &cursor, Stack &stack, Float3 &closure_weight,
                          SpectralClosureWeight *spectral_weight) noexcept {
  const auto color_x = cursor.word();
  const auto color_y = cursor.word();
  const auto color_z = cursor.word();
  const auto strength = cursor.word();
  const auto strength_val = stack_load_input_float(stack, strength);
  closure_weight =
      stack_load_input_float3(stack, color_x, color_y, color_z) * strength_val;
  if (spectral_weight != nullptr && stack.is_spectral()) {
    const std::uint32_t dim = spectral_weight->spd.dim();
    spectral_weight->valid = 0u;
    spectral_weight->spd = SampledSpectrum::zero(dim);
    if (const auto cx = try_const_uint(color_x)) {
      if ((*cx >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
        auto spd = SampledSpectrum::zero(dim);
        const Bool found = stack.try_load_spectral_slot(*cx & 0xffu, spd);
        spectral_weight->spd =
            spec_select(spectral_weight->spd, spd * strength_val, found);
        spectral_weight->valid = select(0u, 1u, found);
      }
    } else if (!stack.is_direct_jit()) {
      $if((color_x >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
        auto spd = SampledSpectrum::zero(dim);
        const Bool found = stack.try_load_spectral_slot(color_x & 0xffu, spd);
        spectral_weight->spd =
            spec_select(spectral_weight->spd, spd * strength_val, found);
        spectral_weight->valid = select(0u, 1u, found);
      };
    }
  }
}

[[nodiscard]] SampledSpectrum resolve_spectral_emission_weight(
    const ShaderData &shader_data, Expr<luisa::float3> weight,
    Expr<float> weight_scale,
    const SpectralClosureWeight *spectral_weight) noexcept {
  const auto &spec = *shader_data.spectrum;
  const auto &swl = *shader_data.wavelengths;
  if (spectral_weight == nullptr) {
    return spec.decode_illuminant_eval(weight, swl);
  }
  auto w_spec = spec.zero();
  $if(spectral_weight->valid != 0u) {
    w_spec = spectral_weight->spd * weight_scale;
  }
  $else {
    w_spec = spec.decode_illuminant_eval(weight, swl);
  };
  return w_spec;
}

void node_mix_closure(Cursor &cursor, Stack &stack) noexcept {
  const auto factor = cursor.word();
  const auto packed_offsets = cursor.word();
  const auto input_weight_offset = cursor.byte(packed_offsets, 0u);
  const auto weight1_offset = cursor.byte(packed_offsets, 1u);
  const auto weight2_offset = cursor.byte(packed_offsets, 2u);

  const Float weight = clamp(stack_load_input_float(stack, factor), 0.0f, 1.0f);
  const auto input_weight =
      stack_load_float_default(stack, input_weight_offset, 1.0f);
  if (const auto w1 = try_const_uint(weight1_offset)) {
    if (*w1 != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      stack_store_float(stack, *w1, input_weight * (1.0f - weight));
    }
  } else {
    $if(weight1_offset != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      stack_store_float(stack, weight1_offset, input_weight * (1.0f - weight));
    };
  }
  if (const auto w2 = try_const_uint(weight2_offset)) {
    if (*w2 != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      stack_store_float(stack, *w2, input_weight * weight);
    }
  } else {
    $if(weight2_offset != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      stack_store_float(stack, weight2_offset, input_weight * weight);
    };
  }
}

void node_closure_emission(
    const KernelGlobals &kernel_globals, Cursor &cursor, Stack &stack,
    Expr<luisa::float3> closure_weight, ShaderData &shader_data,
    const EvaluationTransition &transition,
    const SpectralClosureWeight *spectral_weight) noexcept {
  const auto packed = cursor.word();
  const auto mix_weight_offset = cursor.byte(packed, 0u);
  Float3 weight = closure_weight;
  Float weight_scale = 1.0f;
  Bool active = true;

  if (const auto mwo = try_const_uint(mix_weight_offset)) {
    if (*mwo != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      const auto mix_weight = stack_load_float(stack, *mwo);
      $if(mix_weight == 0.0f) { active = false; }
      $else {
        weight *= mix_weight;
        weight_scale *= mix_weight;
      };
    }
  } else {
    $if(mix_weight_offset != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      const auto mix_weight = stack_load_float(stack, mix_weight_offset);
      $if(mix_weight == 0.0f) { active = false; }
      $else {
        weight *= mix_weight;
        weight_scale *= mix_weight;
      };
    };
  }

  $if(active) {
    $if((shader_data.flag & shader_data_is_volume_shader_eval) != 0u) {
      if (const auto density =
              kernel_globals.object_volume_density(shader_data.object)) {
        weight *= *density;
        weight_scale *= *density;
      } else {
        $if(shader_data.object != object_none) {
          active = false;
          transition.unsupported();
        };
      }
    };
    $if(active) {
      const bool has_spectral =
          shader_data.spectral_active() &&
          shader_data.spectral_emission_background.has_value();
      std::optional<SampledSpectrum> w_spec;
      if (has_spectral) {
        w_spec.emplace(resolve_spectral_emission_weight(
            shader_data, weight, weight_scale, spectral_weight));
      }
      $if((shader_data.flag & shader_data_emission) != 0u) {
        shader_data.closure_emission_background += weight;
        if (w_spec.has_value()) {
          *shader_data.spectral_emission_background += *w_spec;
        }
      }
      $else {
        shader_data.flag |= shader_data_emission;
        shader_data.closure_emission_background = weight;
        if (w_spec.has_value()) {
          *shader_data.spectral_emission_background = *w_spec;
        }
      };
    };
  };
}

void node_closure_holdout(Cursor &cursor, Stack &stack,
                         Expr<luisa::float3> closure_weight,
                         ShaderData &shader_data) noexcept {
  const auto mix_weight_offset = cursor.byte(cursor.word(), 0u);
  Float3 weight = closure_weight;
  Bool active = true;
  if (const auto mwo = try_const_uint(mix_weight_offset)) {
    if (*mwo != static_cast<unsigned>(SVM_STACK_INVALID)) {
      const auto mix_weight = stack_load_float(stack, *mwo);
      $if(mix_weight == 0.0f) { active = false; }
      $else { weight *= mix_weight; };
    }
  } else {
    $if(mix_weight_offset != static_cast<unsigned>(SVM_STACK_INVALID)) {
      const auto mix_weight = stack_load_float(stack, mix_weight_offset);
      $if(mix_weight == 0.0f) { active = false; }
      $else { weight *= mix_weight; };
    };
  }
  $if(active) {
    if (shader_data.closure != nullptr) {
      static_cast<void>(shader_data.closure->allocate(
          static_cast<unsigned>(CLOSURE_HOLDOUT_ID), weight));
    }
    // Native closure_alloc failure does not suppress this flag; only the
    // exactly-zero linked mix weight exits before it.
    shader_data.flag |= static_cast<unsigned>(SD_HOLDOUT);
  };
}

void node_closure_background(
    Cursor &cursor, Stack &stack, Expr<luisa::float3> closure_weight,
    ShaderData &shader_data,
    const SpectralClosureWeight *spectral_weight) noexcept {
  const auto packed = cursor.word();
  const auto mix_weight_offset = cursor.byte(packed, 0u);
  Float3 weight = closure_weight;
  Float weight_scale = 1.0f;
  Bool active = true;

  if (const auto mwo = try_const_uint(mix_weight_offset)) {
    if (*mwo != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      const auto mix_weight = stack_load_float(stack, *mwo);
      $if(mix_weight == 0.0f) { active = false; }
      $else {
        weight *= mix_weight;
        weight_scale *= mix_weight;
      };
    }
  } else {
    $if(mix_weight_offset != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      const auto mix_weight = stack_load_float(stack, mix_weight_offset);
      $if(mix_weight == 0.0f) { active = false; }
      $else {
        weight *= mix_weight;
        weight_scale *= mix_weight;
      };
    };
  }

  $if(active) {
    const bool has_spectral =
        shader_data.spectral_active() &&
        shader_data.spectral_emission_background.has_value();
    std::optional<SampledSpectrum> w_spec;
    if (has_spectral) {
      w_spec.emplace(resolve_spectral_emission_weight(
          shader_data, weight, weight_scale, spectral_weight));
    }
    $if((shader_data.flag & shader_data_emission) != 0u) {
      shader_data.closure_emission_background += weight;
      if (w_spec.has_value()) {
        *shader_data.spectral_emission_background += *w_spec;
      }
    }
    $else {
      shader_data.flag |= shader_data_emission;
      shader_data.closure_emission_background = weight;
      if (w_spec.has_value()) {
        *shader_data.spectral_emission_background = *w_spec;
      }
    };
  };
}

void node_closure_bsdf(const KernelGlobals &kernel_globals, Cursor &cursor,
                       Stack &stack, Expr<luisa::float3> closure_weight,
                       ShaderType shader_type, std::uint32_t kernel_features,
                       std::uint32_t node_feature_mask,
                       ShaderData &shader_data, const PathState &path_state,
                       const EvaluationTransition &transition,
                       const SpectralClosureWeight *spectral_weight) noexcept {
  const auto closure_type = cursor.word();
  const auto packed = cursor.word();
  const auto mix_weight_offset = cursor.byte(packed, 0u);
  const auto const_ct = try_const_uint(closure_type);
  const auto const_mwo = try_const_uint(mix_weight_offset);
  const bool unit_mix_weight =
      const_mwo.has_value() &&
      *const_mwo == static_cast<std::uint32_t>(SVM_STACK_INVALID);
  const auto mix_weight =
      stack_load_float_default(stack, mix_weight_offset, 1.0f);

  if (shader_type != SHADER_TYPE_SURFACE) {
    if (!cursor.is_static()) {
      node_closure_bsdf_skip(cursor, closure_type);
    }
    return;
  }

  const auto usage = kernel_globals.closure_usage();
  const auto node_mask = usage.svm_bsdf_node_mask;

  const auto with_spectral_bsdf_weight = [&](auto &&emit_fn) noexcept {
    if (spectral_weight != nullptr && shader_data.spectral_active() &&
        shader_data.closure != nullptr && shader_data.closure->is_spectral()) {
      auto &pool = *shader_data.closure;
      const UInt prev_count = pool.count();
      emit_fn();
      $if((spectral_weight->valid != 0u) & (pool.count() == prev_count + 1u)) {
        const auto &spec = *shader_data.spectrum;
        const auto &swl = *shader_data.wavelengths;
        const auto illum = spec_max(spec.illuminant_spd_eval(swl), 0.1f);
        const auto spec_refl =
            clamp_nonnegative((spectral_weight->spd / illum) * mix_weight);
        pool.set_spectral_weight(prev_count, spec_refl);
      };
      return;
    }
    emit_fn();
  };

  const auto emit_diffuse = [&]() noexcept {
    with_spectral_bsdf_weight([&]() noexcept {
      const auto color_x = cursor.word();
      const auto color_y = cursor.word();
      const auto color_z = cursor.word();
      const auto roughness_input = cursor.word();
      const auto normal_packed = cursor.word();
      const auto normal_offset = cursor.byte(normal_packed, 0u);
      auto normal =
          stack_load_float3_default(stack, normal_offset, shader_data.N);
      normal = native_vector_math::safe_normalize_nonzero_or(normal,
                                                             shader_data.N);

      const auto weight = closure_weight * mix_weight;
      const auto lambertian = [&]() noexcept {
        static_assert(CLOSURE_BSDF_FRAME_DIFFUSE_ID == cycles_closure::type_frame_diffuse);
        if (!(usage.surface_closure_mask & ClosureUsage::bit(CLOSURE_BSDF_FRAME_DIFFUSE_ID))) {
          diffuse_setup(shader_data, normal, weight);
          return;
        }
        // Retain the policy on each closure. A mixture can contain both
        // hemispheres. An unconnected normal still uses the smooth normal.
        const Bool frame = cursor.byte(normal_packed, 1u) != 0u;
        const Float mu = dot(normal, shader_data.wi);
        const Float3 n = select(normal, -normal, frame & (mu < 0.0f));
        const UInt type = select(unsigned(CLOSURE_BSDF_DIFFUSE_ID),
                                 unsigned(CLOSURE_BSDF_FRAME_DIFFUSE_ID), frame);
        const auto allocated = bsdf_allocate_typed(
            shader_data, select(weight, make_float3(0.f), frame & (mu == 0.f)), type, n);
        $if(allocated.valid) {
          shader_data.flag |= shader_data_bsdf | shader_data_bsdf_has_eval;
          // The light tree (and MIS replay) must also consider lights on the
          // far side of the smooth normal. This is a support flag only.
          shader_data.flag |= select(0u, unsigned(shader_data_bsdf_has_transmission),
                                     frame & !all(n == shader_data.N));
        };
      };
      const bool may_lambertian =
          (usage.diffuse_node_mask & ClosureUsage::diffuse_lambertian) != 0u;
      const bool may_oren_nayar =
          (usage.diffuse_node_mask & ClosureUsage::diffuse_oren_nayar) != 0u;
      if (may_lambertian && !may_oren_nayar) {
        static_cast<void>(color_x);
        static_cast<void>(color_y);
        static_cast<void>(color_z);
        static_cast<void>(roughness_input);
        lambertian();
      } else {
        const auto roughness = stack_load_input_float(stack, roughness_input);
        if (!may_lambertian && may_oren_nayar) {
          const auto color = clamp(
              stack_load_input_float3(stack, color_x, color_y, color_z), 0.0f,
              1.0f);
          oren_nayar_setup(shader_data, normal, weight, roughness, color);
        } else {
          $if(roughness < 1.0e-5f) {
            lambertian();
          }
          $else {
            const auto color = clamp(
                stack_load_input_float3(stack, color_x, color_y, color_z), 0.0f,
                1.0f);
            oren_nayar_setup(shader_data, normal, weight, roughness, color);
          };
        }
      }
    });
  };

  const auto emit_translucent = [&]() noexcept {
    with_spectral_bsdf_weight([&]() noexcept {
      const auto unused_param = cursor.word();
      const auto normal_packed = cursor.word();
      static_cast<void>(unused_param);
      const auto normal_offset = cursor.byte(normal_packed, 0u);
      auto normal =
          stack_load_float3_default(stack, normal_offset, shader_data.N);
      normal = native_vector_math::safe_normalize_nonzero_or(normal,
                                                             shader_data.N);
      const auto weight = closure_weight * mix_weight;
      translucent_setup(shader_data,
                        detail::maybe_ensure_valid_specular_reflection(
                            shader_data, normal),
                        weight);
    });
  };

  const auto emit_transparent = [&]() noexcept {
    const auto unused_param = cursor.word();
    const auto unused_normal = cursor.word();
    static_cast<void>(unused_param);
    static_cast<void>(unused_normal);
    transparent_setup(shader_data, path_state, closure_weight * mix_weight);
  };

  const auto emit_glossy = [&](Expr<std::uint32_t> type) noexcept {
    with_spectral_bsdf_weight([&]() noexcept {
      node_glossy_bsdf(kernel_globals, cursor, stack, type, mix_weight,
                       closure_weight, shader_data, path_state);
    });
  };

  const auto emit_refraction = [&](Expr<std::uint32_t> type) noexcept {
    with_spectral_bsdf_weight([&]() noexcept {
      node_refraction_bsdf(kernel_globals, cursor, stack, type, mix_weight,
                           closure_weight, shader_data, path_state);
    });
  };

  const auto emit_scattering = [&](Expr<std::uint32_t> type) noexcept {
    node_scattering(cursor, stack, type, closure_weight, mix_weight, shader_data, path_state.flag);
  };

  const auto emit_static_bsdf = [&](std::uint32_t ct) noexcept {
    switch (static_cast<ClosureType>(ct)) {
      case CLOSURE_BSDF_PRINCIPLED_ID:
        node_principled_bsdf(
            kernel_globals, cursor, stack, mix_weight, packed, true,
            (kernel_features & kernel_feature_subsurface) != 0u, shader_data,
            path_state, transition);
        return;
      case CLOSURE_BSDF_DIFFUSE_ID:
        emit_diffuse();
        return;
      case CLOSURE_BSDF_TRANSLUCENT_ID:
        emit_translucent();
        return;
      case CLOSURE_BSDF_TRANSPARENT_ID:
        emit_transparent();
        return;
      case CLOSURE_BSDF_PHYSICAL_CONDUCTOR:
      case CLOSURE_BSDF_F82_CONDUCTOR:
        node_metallic_bsdf(kernel_globals, cursor, stack, ct, mix_weight,
                           shader_data, path_state);
        return;
      case CLOSURE_BSDF_RAY_PORTAL_ID:
        node_ray_portal(cursor, stack, closure_weight, mix_weight, shader_data);
        return;
      case CLOSURE_BSDF_MICROFACET_GGX_ID:
      case CLOSURE_BSDF_MICROFACET_BECKMANN_ID:
      case CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID:
      case CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID:
        emit_glossy(ct);
        return;
      case CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID:
      case CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID:
        emit_refraction(ct);
        return;
      case CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID:
      case CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID:
      case CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID:
        node_glass_bsdf(kernel_globals, cursor, stack, ct, mix_weight,
                        shader_data, path_state);
        return;
      case CLOSURE_BSDF_ASHIKHMIN_VELVET_ID:
      case CLOSURE_BSDF_SHEEN_ID:
        node_sheen(kernel_globals, cursor, stack, ct, closure_weight,
                   mix_weight, shader_data);
        return;
      case CLOSURE_BSDF_SCATTERING_DIELECTRIC_ID:
      case CLOSURE_BSDF_SCATTERING_THIN_DIELECTRIC_ID:
      case CLOSURE_BSDF_SCATTERING_CONDUCTOR_ID:
      case CLOSURE_BSDF_SCATTERING_COATED_DIFFUSE_ID:
      case CLOSURE_BSDF_SCATTERING_COATED_CONDUCTOR_ID:
      case CLOSURE_BSDF_SCATTERING_FIBER_ID:
      case CLOSURE_BSDF_SCATTERING_SUBSURFACE_ID:
      case CLOSURE_BSDF_SCATTERING_DIFFUSE_TRANSMISSION_ID:
        emit_scattering(ct);
        return;
      case CLOSURE_BSDF_MEASURED_ID:
        node_measured(kernel_globals, cursor, stack, closure_weight,
                      mix_weight, shader_data, path_state);
        return;
      case CLOSURE_BSDF_GLOSSY_TOON_ID:
      case CLOSURE_BSDF_DIFFUSE_TOON_ID:
        node_toon(kernel_globals, cursor, stack, ct, closure_weight, mix_weight,
                  shader_data, path_state);
        return;
      case CLOSURE_BSDF_HAIR_CHIANG_ID:
      case CLOSURE_BSDF_HAIR_HUANG_ID:
        if ((kernel_features & kernel_feature_hair) != 0u &&
            (kernel_features & kernel_feature_node_principled_hair) != 0u) {
          node_principled_hair(kernel_globals, cursor, stack, ct,
                               closure_weight, mix_weight, shader_data,
                               path_state);
          return;
        }
        break;
      case CLOSURE_BSDF_HAIR_REFLECTION_ID:
      case CLOSURE_BSDF_HAIR_TRANSMISSION_ID:
        if ((kernel_features & kernel_feature_hair) != 0u) {
          node_hair(cursor, stack, ct, closure_weight, mix_weight, shader_data);
          return;
        }
        break;
      case CLOSURE_BSSRDF_BURLEY_ID:
      case CLOSURE_BSSRDF_RANDOM_WALK_ID:
      case CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID:
      case CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID:
        if ((kernel_features & kernel_feature_subsurface) != 0u) {
          node_bssrdf(cursor, stack, ct, closure_weight, mix_weight,
                      shader_data, path_state);
          return;
        }
        break;
      default:
        break;
    }
    if (!cursor.is_static()) {
      node_closure_bsdf_skip(cursor, closure_type, node_mask);
    }
    transition.unsupported();
  };

  if ((node_feature_mask & kernel_feature_node_bsdf) != 0u) {
    if (const_ct.has_value()) {
      if (unit_mix_weight) {
        emit_static_bsdf(*const_ct);
      } else {
        $if(mix_weight != 0.0f) { emit_static_bsdf(*const_ct); }
        $else {
          if (!cursor.is_static()) {
            node_closure_bsdf_skip(cursor, closure_type, node_mask);
          }
        };
      }
      return;
    }

    const auto cases = [&](std::initializer_list<ClosureType> types,
                           auto &&body) noexcept {
      luisa::vector<std::uint32_t> enabled;
      enabled.reserve(types.size());
      for (const auto type : types) {
        const auto id = static_cast<std::uint32_t>(type);
        if (usage.has_bsdf_node(id)) {
          enabled.emplace_back(id);
        }
      }
      if (!enabled.empty()) {
        luisa::compute::detail::SwitchCaseStmtBuilder{
            luisa::span<const std::uint32_t>{enabled}} %
            std::forward<decltype(body)>(body);
      }
    };

    $if(mix_weight == 0.0f) {
      node_closure_bsdf_skip(cursor, closure_type, node_mask);
    }
    $else {
      // Cycles dispatches the payload type once, preserving shared case bodies.
      // A missing physical pool still permits transparent/portal/Principled
      // shader-state effects; each native setup owns its allocation guard.
      $switch(closure_type) {
        if (usage.has_bsdf_node(CLOSURE_BSDF_PRINCIPLED_ID)) {
          PSYCLES_SVM_CASE(CLOSURE_BSDF_PRINCIPLED_ID) {
            node_principled_bsdf(
                kernel_globals, cursor, stack, mix_weight, packed, true,
                (kernel_features & kernel_feature_subsurface) != 0u,
                shader_data, path_state, transition);
          };
        }
        if (usage.has_bsdf_node(CLOSURE_BSDF_DIFFUSE_ID)) {
          PSYCLES_SVM_CASE(CLOSURE_BSDF_DIFFUSE_ID) { emit_diffuse(); };
        }
        if (usage.has_bsdf_node(CLOSURE_BSDF_TRANSLUCENT_ID)) {
          PSYCLES_SVM_CASE(CLOSURE_BSDF_TRANSLUCENT_ID) { emit_translucent(); };
        }
        if (usage.has_bsdf_node(CLOSURE_BSDF_TRANSPARENT_ID)) {
          PSYCLES_SVM_CASE(CLOSURE_BSDF_TRANSPARENT_ID) { emit_transparent(); };
        }
        cases({CLOSURE_BSDF_PHYSICAL_CONDUCTOR, CLOSURE_BSDF_F82_CONDUCTOR},
              [&] {
                node_metallic_bsdf(kernel_globals, cursor, stack, closure_type,
                                   mix_weight, shader_data, path_state);
              });
        if (usage.has_bsdf_node(CLOSURE_BSDF_RAY_PORTAL_ID)) {
          PSYCLES_SVM_CASE(CLOSURE_BSDF_RAY_PORTAL_ID) {
            node_ray_portal(cursor, stack, closure_weight, mix_weight,
                            shader_data);
          };
        }
        cases({CLOSURE_BSDF_MICROFACET_GGX_ID,
               CLOSURE_BSDF_MICROFACET_BECKMANN_ID,
               CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID,
               CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID},
              [&] { emit_glossy(closure_type); });
        cases({CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID,
               CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID},
              [&] { emit_refraction(closure_type); });
        cases({CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID,
               CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID,
               CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID},
              [&] {
                node_glass_bsdf(kernel_globals, cursor, stack, closure_type,
                                mix_weight, shader_data, path_state);
              });
        if (usage.has_bsdf_node(CLOSURE_BSDF_ASHIKHMIN_VELVET_ID)) {
          PSYCLES_SVM_CASE(CLOSURE_BSDF_ASHIKHMIN_VELVET_ID) {
            node_sheen(
                kernel_globals, cursor, stack,
                static_cast<std::uint32_t>(CLOSURE_BSDF_ASHIKHMIN_VELVET_ID),
                closure_weight, mix_weight, shader_data);
          };
        }
        if (usage.has_bsdf_node(CLOSURE_BSDF_SHEEN_ID)) {
          PSYCLES_SVM_CASE(CLOSURE_BSDF_SHEEN_ID) {
            node_sheen(kernel_globals, cursor, stack,
                       static_cast<std::uint32_t>(CLOSURE_BSDF_SHEEN_ID),
                       closure_weight, mix_weight, shader_data);
          };
        }
        cases({CLOSURE_BSDF_SCATTERING_DIELECTRIC_ID,
               CLOSURE_BSDF_SCATTERING_THIN_DIELECTRIC_ID,
               CLOSURE_BSDF_SCATTERING_CONDUCTOR_ID,
               CLOSURE_BSDF_SCATTERING_COATED_DIFFUSE_ID,
               CLOSURE_BSDF_SCATTERING_COATED_CONDUCTOR_ID,
               CLOSURE_BSDF_SCATTERING_FIBER_ID,
               CLOSURE_BSDF_SCATTERING_SUBSURFACE_ID,
               CLOSURE_BSDF_SCATTERING_DIFFUSE_TRANSMISSION_ID},
              [&] { emit_scattering(closure_type); });
        cases({CLOSURE_BSDF_MEASURED_ID}, [&] {
          node_measured(kernel_globals, cursor, stack, closure_weight,
                        mix_weight, shader_data, path_state);
        });
        cases({CLOSURE_BSDF_GLOSSY_TOON_ID, CLOSURE_BSDF_DIFFUSE_TOON_ID}, [&] {
          node_toon(kernel_globals, cursor, stack, closure_type, closure_weight,
                    mix_weight, shader_data, path_state);
        });
        if ((kernel_features & kernel_feature_hair) != 0u) {
          if ((kernel_features & kernel_feature_node_principled_hair) != 0u) {
            cases({CLOSURE_BSDF_HAIR_CHIANG_ID, CLOSURE_BSDF_HAIR_HUANG_ID},
                  [&] {
                    node_principled_hair(kernel_globals, cursor, stack,
                                         closure_type, closure_weight,
                                         mix_weight, shader_data, path_state);
                  });
          }
          cases({CLOSURE_BSDF_HAIR_REFLECTION_ID,
                 CLOSURE_BSDF_HAIR_TRANSMISSION_ID},
                [&] {
                  node_hair(cursor, stack, closure_type, closure_weight,
                            mix_weight, shader_data);
                });
        }
        if ((kernel_features & kernel_feature_subsurface) != 0u) {
          cases({CLOSURE_BSSRDF_BURLEY_ID, CLOSURE_BSSRDF_RANDOM_WALK_ID,
                 CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID,
                 CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID},
                [&] {
                  node_bssrdf(cursor, stack, closure_type, closure_weight,
                              mix_weight, shader_data, path_state);
                });
        }
        $default {
          node_closure_bsdf_skip(cursor, closure_type, node_mask);
          transition.unsupported();
        };
      };
    };
    return;
  }

  if ((node_feature_mask & kernel_feature_node_emission) != 0u) {
    if (const_ct.has_value()) {
      if (*const_ct != static_cast<std::uint32_t>(CLOSURE_BSDF_PRINCIPLED_ID) ||
          !usage.has_bsdf_node(CLOSURE_BSDF_PRINCIPLED_ID)) {
        if (!cursor.is_static()) {
          node_closure_bsdf_skip(cursor, closure_type, node_mask);
        }
        return;
      }
      if (unit_mix_weight) {
        node_principled_bsdf(kernel_globals, cursor, stack, mix_weight, packed, false,
                             false, shader_data, path_state, transition);
      } else {
        $if(mix_weight != 0.0f) {
          node_principled_bsdf(kernel_globals, cursor, stack, mix_weight, packed, false,
                               false, shader_data, path_state, transition);
        }
        $else {
          if (!cursor.is_static()) {
            node_closure_bsdf_skip(cursor, closure_type, node_mask);
          }
        };
      }
      return;
    }
    if (!usage.has_bsdf_node(CLOSURE_BSDF_PRINCIPLED_ID)) {
      node_closure_bsdf_skip(cursor, closure_type, node_mask);
      return;
    }
    $if((mix_weight == 0.0f) |
        (closure_type !=
         static_cast<std::uint32_t>(CLOSURE_BSDF_PRINCIPLED_ID))) {
      node_closure_bsdf_skip(cursor, closure_type, node_mask);
    }
    $else {
      // Cycles evaluates Principled emission with num_closure_left == 0.
      // Sheen/coat still use local BSDF values for layer attenuation, but
      // neither their evaluation nor transparency requires a closure array.
      node_principled_bsdf(kernel_globals, cursor, stack, mix_weight, packed, false,
                           false, shader_data, path_state, transition);
    };
    return;
  }

  if (!cursor.is_static()) {
    node_closure_bsdf_skip(cursor, closure_type, node_mask);
  }
}

void node_closure_bsdf_skip(Cursor &cursor,
                            Expr<std::uint32_t> closure_type,
                            std::uint64_t svm_bsdf_node_mask) noexcept {
  UInt words = static_cast<std::uint32_t>(sizeof(SVMNodeSimpleBsdfData) /
                                          sizeof(std::uint32_t));
  const auto skip_cases = [&](std::initializer_list<ClosureType> types,
                              std::uint32_t word_count) noexcept {
    luisa::vector<std::uint32_t> enabled;
    enabled.reserve(types.size());
    for (const auto type : types) {
      const auto id = static_cast<std::uint32_t>(type);
      if (id >= 64u || (svm_bsdf_node_mask & (std::uint64_t{1u} << id)) != 0ull) {
        enabled.emplace_back(id);
      }
    }
    if (!enabled.empty()) {
      luisa::compute::detail::SwitchCaseStmtBuilder{
          luisa::span<const std::uint32_t>{enabled}} %
          [&] { words = word_count; };
    }
  };
  $switch(closure_type) {
    skip_cases({CLOSURE_BSDF_PRINCIPLED_ID},
               sizeof(SVMNodePrincipledBsdfData) / sizeof(std::uint32_t));
    skip_cases({CLOSURE_BSDF_HAIR_CHIANG_ID, CLOSURE_BSDF_HAIR_HUANG_ID},
               sizeof(SVMNodePrincipledHairBsdfData) / sizeof(std::uint32_t));
    skip_cases({CLOSURE_BSDF_PHYSICAL_CONDUCTOR, CLOSURE_BSDF_F82_CONDUCTOR},
               sizeof(SVMNodeMetallicBsdfData) / sizeof(std::uint32_t));
    skip_cases({CLOSURE_BSDF_DIFFUSE_ID, CLOSURE_BSDF_OREN_NAYAR_ID,
                CLOSURE_BSDF_BURLEY_ID},
               sizeof(SVMNodeDiffuseBsdfData) / sizeof(std::uint32_t));
    skip_cases({CLOSURE_BSDF_RAY_PORTAL_ID},
               sizeof(SVMNodeRayPortalBsdfData) / sizeof(std::uint32_t));
    skip_cases({CLOSURE_BSDF_MICROFACET_GGX_ID,
                CLOSURE_BSDF_MICROFACET_BECKMANN_ID,
                CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID,
                CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID},
               sizeof(SVMNodeGlossyBsdfData) / sizeof(std::uint32_t));
    skip_cases({CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID,
                CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID},
               sizeof(SVMNodeRefractionBsdfData) / sizeof(std::uint32_t));
    skip_cases({CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID,
                CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID,
                CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID},
               sizeof(SVMNodeGlassBsdfData) / sizeof(std::uint32_t));
    skip_cases({CLOSURE_BSDF_SCATTERING_DIELECTRIC_ID,
                CLOSURE_BSDF_SCATTERING_THIN_DIELECTRIC_ID,
                CLOSURE_BSDF_SCATTERING_CONDUCTOR_ID,
                CLOSURE_BSDF_SCATTERING_COATED_DIFFUSE_ID,
                CLOSURE_BSDF_SCATTERING_COATED_CONDUCTOR_ID,
                CLOSURE_BSDF_SCATTERING_FIBER_ID,
                CLOSURE_BSDF_SCATTERING_SUBSURFACE_ID,
               CLOSURE_BSDF_SCATTERING_DIFFUSE_TRANSMISSION_ID},
               sizeof(SVMNodeScatteringBsdfData) / sizeof(std::uint32_t));
    skip_cases({CLOSURE_BSDF_MEASURED_ID},
               sizeof(SVMNodeMeasuredBsdfData) / sizeof(std::uint32_t));
    skip_cases({CLOSURE_BSDF_GLOSSY_TOON_ID, CLOSURE_BSDF_DIFFUSE_TOON_ID},
               sizeof(SVMNodeToonBsdfData) / sizeof(std::uint32_t));
    skip_cases({CLOSURE_BSDF_HAIR_REFLECTION_ID,
                CLOSURE_BSDF_HAIR_TRANSMISSION_ID},
               sizeof(SVMNodeHairBsdfData) / sizeof(std::uint32_t));
    skip_cases({CLOSURE_BSSRDF_BURLEY_ID, CLOSURE_BSSRDF_RANDOM_WALK_ID,
                CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID},
               sizeof(SVMNodeBssrdfData) / sizeof(std::uint32_t));
    $default{};
  };
  cursor.advance(words);
}

void node_closure_bsdf_shadow_only(const KernelGlobals &kernel_globals,
                                   Cursor &cursor, Stack &stack,
                                   Expr<luisa::float3> closure_weight,
                                   ShaderType shader_type,
                                   std::uint32_t kernel_features,
                                   std::uint32_t node_feature_mask,
                                   ShaderData &shader_data,
                                   const PathState &path_state,
                                   const EvaluationTransition &transition) noexcept {
  if (shader_type != SHADER_TYPE_SURFACE || !cursor.is_static()) {
    node_closure_bsdf(kernel_globals, cursor, stack, closure_weight, shader_type,
                      kernel_features, node_feature_mask, shader_data,
                      path_state, transition);
    return;
  }
  const auto const_ct = try_const_uint(cursor.word_at(0u));
  if (!const_ct) {
    node_closure_bsdf(kernel_globals, cursor, stack, closure_weight, shader_type,
                      kernel_features, node_feature_mask, shader_data,
                      path_state, transition);
    return;
  }

  static_cast<void>(cursor.word()); // closure_type
  const auto packed = cursor.word();
  const auto mix_weight_offset = cursor.byte(packed, 0u);
  const auto mix_weight =
      stack_load_float_default(stack, mix_weight_offset, 1.0f);

  const auto is_const_float_at_least = [](std::uint32_t bits,
                                          float threshold) noexcept {
    if ((bits >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
      return false;
    }
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return !(value < threshold) && (value == value);
  };
  const auto is_const_float_at_most = [](std::uint32_t bits,
                                         float threshold) noexcept {
    if ((bits >> 8u) == (SVM_INPUT_STACK_OFFSET_MASK >> 8u)) {
      return false;
    }
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value <= threshold;
  };

  const auto ct = static_cast<ClosureType>(*const_ct);
  if (ct == CLOSURE_BSDF_TRANSPARENT_ID) {
    cursor.advance(static_cast<std::uint32_t>(sizeof(SVMNodeSimpleBsdfData) /
                                              sizeof(std::uint32_t)));
    transparent_setup(shader_data, path_state, closure_weight * mix_weight);
    return;
  }
  if (ct == CLOSURE_BSDF_RAY_PORTAL_ID) {
    node_ray_portal(cursor, stack, closure_weight, mix_weight, shader_data);
    return;
  }
  if (ct == CLOSURE_BSDF_PRINCIPLED_ID) {
    constexpr std::uint32_t alpha_word = static_cast<std::uint32_t>(
        offsetof(SVMNodePrincipledBsdfData, alpha) / sizeof(std::uint32_t));
    constexpr std::uint32_t trans_word = static_cast<std::uint32_t>(
        offsetof(SVMNodePrincipledBsdfData, transmission_weight) /
        sizeof(std::uint32_t));
    constexpr std::uint32_t thin_wall_word = static_cast<std::uint32_t>(
        offsetof(SVMNodePrincipledBsdfData, thin_wall) / sizeof(std::uint32_t));
    constexpr std::uint32_t total_words = static_cast<std::uint32_t>(
        sizeof(SVMNodePrincipledBsdfData) / sizeof(std::uint32_t));

    const auto tw_val = try_const_uint(cursor.word_at(thin_wall_word));
    const auto tw_off = try_const_uint(cursor.word_at(thin_wall_word + 1u));
    const auto trans_bits = try_const_uint(cursor.word_at(trans_word));
    const bool thin_wall_inactive =
        (tw_val && tw_off &&
         (*tw_off & 0xffu) == static_cast<std::uint32_t>(SVM_STACK_INVALID) &&
         *tw_val == 0u) ||
        (trans_bits && is_const_float_at_most(*trans_bits, 0.0f));
    if (!thin_wall_inactive) {
      node_principled_bsdf(
          kernel_globals, cursor, stack, mix_weight, packed, true,
          (kernel_features & kernel_feature_subsurface) != 0u, shader_data,
          path_state, transition);
      return;
    }

    const auto alpha_bits = try_const_uint(cursor.word_at(alpha_word));
    if (alpha_bits && is_const_float_at_least(*alpha_bits, 1.0f)) {
      cursor.advance(total_words);
      return;
    }
    const auto alpha =
        clamp(stack_load_input_float(stack, cursor.word_at(alpha_word)), 0.0f,
              1.0f);
    cursor.advance(total_words);
    $if(alpha < 1.0f) {
      transparent_setup(shader_data, path_state,
                        make_float3(mix_weight) * (1.0f - alpha));
    };
    return;
  }

  std::uint32_t skip_words = 0u;
  switch (ct) {
    case CLOSURE_BSDF_DIFFUSE_ID:
    case CLOSURE_BSDF_TRANSLUCENT_ID:
      skip_words = static_cast<std::uint32_t>(
          sizeof(SVMNodeDiffuseBsdfData) / sizeof(std::uint32_t));
      break;
    case CLOSURE_BSDF_ASHIKHMIN_VELVET_ID:
    case CLOSURE_BSDF_SHEEN_ID:
      skip_words = static_cast<std::uint32_t>(
          sizeof(SVMNodeSimpleBsdfData) / sizeof(std::uint32_t));
      break;
    case CLOSURE_BSDF_PHYSICAL_CONDUCTOR:
    case CLOSURE_BSDF_F82_CONDUCTOR:
      skip_words = static_cast<std::uint32_t>(
          sizeof(SVMNodeMetallicBsdfData) / sizeof(std::uint32_t));
      break;
    case CLOSURE_BSDF_MICROFACET_GGX_ID:
    case CLOSURE_BSDF_MICROFACET_BECKMANN_ID:
    case CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID:
    case CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID:
      skip_words = static_cast<std::uint32_t>(
          sizeof(SVMNodeGlossyBsdfData) / sizeof(std::uint32_t));
      break;
    case CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID:
    case CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID:
      skip_words = static_cast<std::uint32_t>(
          sizeof(SVMNodeRefractionBsdfData) / sizeof(std::uint32_t));
      break;
    case CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID:
    case CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID:
    case CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID:
      skip_words = static_cast<std::uint32_t>(
          sizeof(SVMNodeGlassBsdfData) / sizeof(std::uint32_t));
      break;
    case CLOSURE_BSDF_SCATTERING_DIELECTRIC_ID:
    case CLOSURE_BSDF_SCATTERING_THIN_DIELECTRIC_ID:
    case CLOSURE_BSDF_SCATTERING_CONDUCTOR_ID:
    case CLOSURE_BSDF_SCATTERING_COATED_DIFFUSE_ID:
    case CLOSURE_BSDF_SCATTERING_COATED_CONDUCTOR_ID:
    case CLOSURE_BSDF_SCATTERING_FIBER_ID:
    case CLOSURE_BSDF_SCATTERING_SUBSURFACE_ID:
      case CLOSURE_BSDF_SCATTERING_DIFFUSE_TRANSMISSION_ID:
      skip_words = static_cast<std::uint32_t>(
          sizeof(SVMNodeScatteringBsdfData) / sizeof(std::uint32_t));
      break;
    case CLOSURE_BSDF_MEASURED_ID:
      skip_words = static_cast<std::uint32_t>(
          sizeof(SVMNodeMeasuredBsdfData) / sizeof(std::uint32_t));
      break;
    case CLOSURE_BSDF_GLOSSY_TOON_ID:
    case CLOSURE_BSDF_DIFFUSE_TOON_ID:
      skip_words = static_cast<std::uint32_t>(
          sizeof(SVMNodeToonBsdfData) / sizeof(std::uint32_t));
      break;
    case CLOSURE_BSDF_HAIR_REFLECTION_ID:
    case CLOSURE_BSDF_HAIR_TRANSMISSION_ID:
      skip_words = static_cast<std::uint32_t>(
          sizeof(SVMNodeHairBsdfData) / sizeof(std::uint32_t));
      break;
    case CLOSURE_BSDF_HAIR_CHIANG_ID:
    case CLOSURE_BSDF_HAIR_HUANG_ID:
      skip_words = static_cast<std::uint32_t>(
          sizeof(SVMNodePrincipledHairBsdfData) / sizeof(std::uint32_t));
      break;
    case CLOSURE_BSSRDF_BURLEY_ID:
    case CLOSURE_BSSRDF_RANDOM_WALK_ID:
    case CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID:
    case CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID:
      skip_words = static_cast<std::uint32_t>(
          sizeof(SVMNodeBssrdfData) / sizeof(std::uint32_t));
      break;
    default:
      break;
  }
  cursor.advance(skip_words);
}

} // namespace detail

} // namespace psycles::luisa_backend::cycles_svm

#undef PSYCLES_SVM_CASE
