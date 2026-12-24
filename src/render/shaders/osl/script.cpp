#include "../../../compiler/osl/device/compile.h"

#include "../../../luisa/cycles_svm_bsdf.h"
#include "../../../luisa/cycles_svm_internal.h"
#include "../../../luisa/cycles_svm_microfacet.h"
#include "../../../luisa/cycles_svm_microfacet_fresnel.h"
#include "../../../luisa/cycles_svm_sheen.h"
#include "../../../luisa/cycles_svm_simple_closure.h"
#include "../../../luisa/cycles_svm_toon.h"
#include "../../surfaces/microfacet_albedo.h"

#include <psycles/luisa/cycles_bsdf_tables.h>
#include <psycles/luisa/cycles_closure.h>
#include <psycles/luisa/cycles_sample_mapping.h>
#include <psycles/luisa/native_vector_math.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <luisa/ast/function_builder.h>
#include <luisa/core/logging.h>

namespace psycles::luisa_backend::cycles_svm::detail {
namespace {

using namespace luisa::compute;
using namespace compiler::cycles_svm;
namespace table_detail = ::psycles::luisa_backend::detail;

inline constexpr float half_pi = 1.57079632679489661923f;

[[nodiscard]] Float average(Expr<luisa::float3> value) noexcept {
  return (value.x + value.y + value.z) * (1.0f / 3.0f);
}

[[nodiscard]] Float square(Expr<float> value) noexcept { return value * value; }

[[nodiscard]] Var<OslAttrInput>
fetch_osl_attribute(const KernelGlobals &kernel_globals,
                    const ShaderData &shader_data, const OslAttrBinding &attr,
                    bool want_derivs) noexcept {
  Var<OslAttrInput> result;
  result.val = make_float4(0.0f);
  result.dx = make_float4(0.0f);
  result.dy = make_float4(0.0f);
  result.found = 0;

  const auto summary = kernel_globals.attribute_summary_for_id(attr.attr_id);
  const auto is_uv =
      attr.attr_id == static_cast<std::uint64_t>(ATTR_STD_UV) ||
      attr.name == "geom:uv" || attr.name == "uv";
  const auto is_generated =
      attr.attr_id == static_cast<std::uint64_t>(ATTR_STD_GENERATED) ||
      attr.name == "geom:generated";

  if (summary.element_mask == 0u) {
    if (is_uv) {
      $if(shader_data.type == primitive_lamp) {
        result.val = make_float4(1.0f - shader_data.u - shader_data.v,
                                 shader_data.u, 0.0f, 1.0f);
        if (want_derivs) {
          result.dx =
              make_float4(-shader_data.du.dx - shader_data.dv.dx,
                          shader_data.du.dx, 0.0f, 0.0f);
          result.dy =
              make_float4(-shader_data.du.dy - shader_data.dv.dy,
                          shader_data.du.dy, 0.0f, 0.0f);
        }
        result.found = 1;
      };
    } else if (is_generated) {
      if (want_derivs) {
        const auto dP = shading_position_dual(shader_data);
        const auto gen =
            kernel_globals.object_inverse_position_transform_if_object_derivative(
                shader_data, dP);
        result.val = make_float4(gen.val, 1.0f);
        result.dx = make_float4(gen.dx, 0.0f);
        result.dy = make_float4(gen.dy, 0.0f);
      } else {
        const auto gen =
            kernel_globals.object_inverse_position_transform_if_object(
                shader_data, shader_data.P);
        result.val = make_float4(gen, 1.0f);
      }
      result.found = 1;
    }
    return result;
  }

  const auto descriptor = find_attribute(
      kernel_globals, shader_data,
      Expr<luisa::ulong>{static_cast<luisa::ulong>(attr.attr_id)});
  const bool may_float = (summary.type_mask & (1u << NODE_ATTR_FLOAT)) != 0u;
  const bool may_float2 = (summary.type_mask & (1u << NODE_ATTR_FLOAT2)) != 0u;
  const bool may_float4 =
      (summary.type_mask & ((1u << NODE_ATTR_FLOAT4) | (1u << NODE_ATTR_RGBA))) !=
      0u;
  const bool may_float3 = (summary.type_mask & (1u << NODE_ATTR_FLOAT3)) != 0u;

  auto eval_found = [&]() noexcept {
    Bool handled = false;
    if (may_float) {
      $if(descriptor.type == static_cast<std::uint32_t>(NODE_ATTR_FLOAT)) {
        if (want_derivs) {
          const auto d = primitive_surface_attribute_float_derivative(
              kernel_globals, shader_data, descriptor);
          result.val = make_float4(d.val, 0.0f, 0.0f, 1.0f);
          result.dx = make_float4(d.dx, 0.0f, 0.0f, 0.0f);
          result.dy = make_float4(d.dy, 0.0f, 0.0f, 0.0f);
        } else {
          const auto v = primitive_surface_attribute_float(
              kernel_globals, shader_data, descriptor);
          result.val = make_float4(v, 0.0f, 0.0f, 1.0f);
        }
        handled = true;
      };
    }
    if (may_float2) {
      $if((!handled) &
          (descriptor.type == static_cast<std::uint32_t>(NODE_ATTR_FLOAT2))) {
        if (want_derivs) {
          const auto d = primitive_surface_attribute_float2_derivative(
              kernel_globals, shader_data, descriptor);
          result.val = make_float4(d.val, 0.0f, 1.0f);
          result.dx = make_float4(d.dx, 0.0f, 0.0f);
          result.dy = make_float4(d.dy, 0.0f, 0.0f);
        } else {
          const auto v = primitive_surface_attribute_float2(
              kernel_globals, shader_data, descriptor);
          result.val = make_float4(v, 0.0f, 1.0f);
        }
        handled = true;
      };
    }
    if (may_float4) {
      $if((!handled) &
          ((descriptor.type == static_cast<std::uint32_t>(NODE_ATTR_FLOAT4)) |
           (descriptor.type == static_cast<std::uint32_t>(NODE_ATTR_RGBA)))) {
        if (want_derivs) {
          const auto d = primitive_surface_attribute_float4_derivative(
              kernel_globals, shader_data, descriptor);
          result.val = d.val;
          result.dx = d.dx;
          result.dy = d.dy;
        } else {
          result.val = primitive_surface_attribute_float4(
              kernel_globals, shader_data, descriptor);
        }
        handled = true;
      };
    }
    if (may_float3) {
      $if(!handled) {
        if (want_derivs) {
          const auto d = primitive_surface_attribute_float3_derivative(
              kernel_globals, shader_data, descriptor);
          result.val = make_float4(d.val, 1.0f);
          result.dx = make_float4(d.dx, 0.0f);
          result.dy = make_float4(d.dy, 0.0f);
        } else {
          const auto v = primitive_surface_attribute_float3(
              kernel_globals, shader_data, descriptor);
          result.val = make_float4(v, 1.0f);
        }
      };
    }
  };

  $if(descriptor.offset != static_cast<std::int32_t>(ATTR_STD_NOT_FOUND)) {
    eval_found();
    result.found = 1;
  }
  $else {
    if (is_uv) {
      $if(shader_data.type == primitive_lamp) {
        result.val = make_float4(1.0f - shader_data.u - shader_data.v,
                                 shader_data.u, 0.0f, 1.0f);
        if (want_derivs) {
          result.dx =
              make_float4(-shader_data.du.dx - shader_data.dv.dx,
                          shader_data.du.dx, 0.0f, 0.0f);
          result.dy =
              make_float4(-shader_data.du.dy - shader_data.dv.dy,
                          shader_data.du.dy, 0.0f, 0.0f);
        }
        result.found = 1;
      };
    } else if (is_generated) {
      if (want_derivs) {
        const auto dP = shading_position_dual(shader_data);
        const auto gen =
            kernel_globals.object_inverse_position_transform_if_object_derivative(
                shader_data, dP);
        result.val = make_float4(gen.val, 1.0f);
        result.dx = make_float4(gen.dx, 0.0f);
        result.dy = make_float4(gen.dy, 0.0f);
      } else {
        const auto gen =
            kernel_globals.object_inverse_position_transform_if_object(
                shader_data, shader_data.P);
        result.val = make_float4(gen, 1.0f);
      }
      result.found = 1;
    }
  };
  return result;
}

void emit_osl_closures(const KernelGlobals &kernel_globals,
                       ShaderData &shader_data, const PathState &path_state,
                       std::uint32_t kernel_features,
                       std::uint32_t node_feature_mask,
                       Expr<float> mix_weight,
                       const Var<OslClosureList> &closures,
                       const EvaluationTransition &,
                       std::uint64_t allowed_tag_mask = ~0ull,
                       std::uint32_t max_closures = max_osl_closures) noexcept {
  const auto capped_closures =
      std::min<std::uint32_t>(max_closures, max_osl_closures);
  if (allowed_tag_mask == 0ull || capped_closures == 0u) {
    return;
  }

  constexpr std::uint64_t kNeedSpecNMask =
      closure_tag_bit(OslClosureTag::translucent) |
      closure_tag_bit(OslClosureTag::microfacet_ggx) |
      closure_tag_bit(OslClosureTag::microfacet_beckmann) |
      closure_tag_bit(OslClosureTag::ashikhmin_shirley) |
      closure_tag_bit(OslClosureTag::microfacet_multi_ggx) |
      closure_tag_bit(OslClosureTag::reflection) |
      closure_tag_bit(OslClosureTag::microfacet_ggx_refraction) |
      closure_tag_bit(OslClosureTag::microfacet_beckmann_refraction) |
      closure_tag_bit(OslClosureTag::refraction) |
      closure_tag_bit(OslClosureTag::microfacet_ggx_glass) |
      closure_tag_bit(OslClosureTag::microfacet_beckmann_glass) |
      closure_tag_bit(OslClosureTag::microfacet_multi_ggx_glass) |
      closure_tag_bit(OslClosureTag::dielectric_bsdf) |
      closure_tag_bit(OslClosureTag::generalized_schlick_bsdf) |
      closure_tag_bit(OslClosureTag::conductor_bsdf);
  constexpr std::uint64_t kNeedPlainNMask =
      closure_tag_bit(OslClosureTag::diffuse) |
      closure_tag_bit(OslClosureTag::oren_nayar) |
      closure_tag_bit(OslClosureTag::sheen) |
      closure_tag_bit(OslClosureTag::ashikhmin_velvet) |
      closure_tag_bit(OslClosureTag::diffuse_toon) |
      closure_tag_bit(OslClosureTag::glossy_toon);
  const bool need_norm_N =
      (allowed_tag_mask & (kNeedSpecNMask | kNeedPlainNMask)) != 0ull;
  const bool need_spec_N = (allowed_tag_mask & kNeedSpecNMask) != 0ull;

  const Bool bsdf_allowed = (node_feature_mask & kernel_feature_node_bsdf) != 0u;
  const Bool emission_allowed =
      (node_feature_mask & kernel_feature_node_emission) != 0u;
  const Bool diffuse_vis =
      (path_state.visibility & path_ray_visibility_diffuse) != 0u;
  const Bool reflective_caustics =
      kernel_globals.caustics_reflective() | !diffuse_vis;
  const Bool refractive_caustics =
      kernel_globals.caustics_refractive() | !diffuse_vis;

  auto emit_entry = [&](const Var<OslClosureEntry> &entry) noexcept {
    const Float3 raw_w = max(entry.weight * mix_weight, make_float3(0.0f));
    const Float3 N =
        need_norm_N
            ? native_vector_math::safe_normalize_nonzero_or(entry.N, shader_data.N)
            : shader_data.N;
    const Float3 spec_N =
        need_spec_N ? maybe_ensure_valid_specular_reflection(shader_data, N)
                    : N;

    auto emit_body = [&](bool use_switch) noexcept {
      auto add_cases = [&](auto &&body, auto... tags) noexcept {
        std::uint64_t group_mask = 0ull;
        ((group_mask |= closure_tag_bit(tags)), ...);
        if ((allowed_tag_mask & group_mask) == 0ull) {
          return;
        }
        if (!use_switch) {
          body();
          return;
        }
        ::luisa::compute::detail::SwitchCaseStmtBuilder::create_with_comment(
            ::luisa::compute::dsl_detail::format_source_location(__FILE__,
                                                                 __LINE__),
            static_cast<std::uint32_t>(tags)...) %
            [&]() noexcept -> void { body(); };
      };

      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed) { diffuse_setup(shader_data, N, raw_w); };
          },
          OslClosureTag::diffuse);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed) {
              const Float3 w = raw_w;
              $if(entry.p0 < 1.0e-5f) { diffuse_setup(shader_data, N, w); }
              $else {
                oren_nayar_setup(shader_data, N, w, entry.p0,
                                 clamp(entry.color_arg, 0.0f, 1.0f));
              };
            };
          },
          OslClosureTag::oren_nayar);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed) { translucent_setup(shader_data, spec_N, raw_w); };
          },
          OslClosureTag::translucent);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed) {
              transparent_setup(shader_data, path_state, raw_w);
            };
          },
          OslClosureTag::transparent);
      add_cases(
          [&]() noexcept {
            $if(emission_allowed) {
              Float3 ew = raw_w;
              $if((shader_data.flag & shader_data_is_volume_shader_eval) != 0u) {
                if (const auto density =
                        kernel_globals.object_volume_density(shader_data.object)) {
                  ew *= *density;
                }
              };
              $if(any(ew > 0.0f)) {
                $if((shader_data.flag & shader_data_emission) != 0u) {
                  shader_data.closure_emission_background += ew;
                }
                $else {
                  shader_data.flag |= shader_data_emission;
                  shader_data.closure_emission_background = ew;
                };
              };
            };
          },
          OslClosureTag::emission);
      add_cases(
          [&]() noexcept {
            $if(emission_allowed & any(raw_w > 0.0f)) {
              $if((shader_data.flag & shader_data_emission) != 0u) {
                shader_data.closure_emission_background += raw_w;
              }
              $else {
                shader_data.flag |= shader_data_emission;
                shader_data.closure_emission_background = raw_w;
              };
            };
          },
          OslClosureTag::background);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed & any(raw_w > 0.0f)) {
              if (shader_data.closure != nullptr) {
                static_cast<void>(shader_data.closure->allocate(
                    static_cast<std::uint32_t>(CLOSURE_HOLDOUT_ID), raw_w));
              }
              shader_data.flag |= static_cast<std::uint32_t>(SD_HOLDOUT);
            };
          },
          OslClosureTag::holdout);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed & reflective_caustics) {
              if (shader_data.closure != nullptr) {
                auto &pool = *shader_data.closure;
                const auto is_refl =
                    entry.tag ==
                    static_cast<std::uint32_t>(OslClosureTag::reflection);
                const auto is_beckmann =
                    entry.tag ==
                    static_cast<std::uint32_t>(
                        OslClosureTag::microfacet_beckmann);
                const auto is_ashikhmin =
                    entry.tag ==
                    static_cast<std::uint32_t>(
                        OslClosureTag::ashikhmin_shirley);
                const auto is_multi =
                    entry.tag ==
                    static_cast<std::uint32_t>(
                        OslClosureTag::microfacet_multi_ggx);

                const Float ax = select(
                    select(clamp(entry.p0, 0.0f, 1.0f),
                           clamp(entry.p0, 1.0e-4f, 1.0f), is_ashikhmin),
                    Float{0.0f}, is_refl);
                const Float ay = select(
                    select(clamp(entry.p1, 0.0f, 1.0f),
                           clamp(entry.p1, 1.0e-4f, 1.0f), is_ashikhmin),
                    Float{0.0f}, is_refl);
                const Float raw_eta = select(entry.p2, entry.p0, is_refl);
                const Bool has_dielectric_fresnel = raw_eta > 0.0f;
                const auto backfacing =
                    (shader_data.flag & shader_data_backfacing) != 0u;
                const Float eta = select(max(raw_eta, 1.0e-5f),
                                         1.0f / max(raw_eta, 1.0e-5f),
                                         backfacing);

                const auto allocated = bsdf_allocate(shader_data, raw_w);
                $if(allocated.valid) {
                  UInt ctype =
                      static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_GGX_ID);
                  $if(is_beckmann) {
                    ctype = static_cast<std::uint32_t>(
                        CLOSURE_BSDF_MICROFACET_BECKMANN_ID);
                  }
                  $elif(is_ashikhmin) {
                    ctype = static_cast<std::uint32_t>(
                        CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID);
                  };
                  MicrofacetParam microfacet{
                      .alpha_x = ax,
                      .alpha_y = ay,
                      .ior = select(1.0f, eta, has_dielectric_fresnel),
                      .energy_scale = 1.0f,
                      .fresnel_type = select(
                          static_cast<std::uint32_t>(MicrofacetFresnel::none),
                          static_cast<std::uint32_t>(
                              MicrofacetFresnel::dielectric),
                          has_dielectric_fresnel),
                      .T = entry.T};
                  pool.set_type(allocated.index, ctype);
                  pool.set_normal(allocated.index, spec_N);
                  const auto common = pool.common(allocated.index);
                  $if(has_dielectric_fresnel) {
                    const auto albedo =
                        table_detail::microfacet_dielectric_reflection_albedo(
                            kernel_globals, shader_data.wi, spec_N, ax, ay, eta);
                    pool.set_sample_weight(allocated.index,
                                           common.sample_weight * albedo);
                  };
                  $if(is_multi) {
                    const auto mu = dot(shader_data.wi, spec_N);
                    const auto table_roughness = sqrt(sqrt(ax * ay));
                    const auto energy = table_detail::cycles_table_2d(
                        kernel_globals, table_roughness, mu,
                        UInt{cycles45_tables::ggx_e_offset}, 32u, 32u);
                    const auto missing_factor = (1.0f - energy) / energy;
                    microfacet.energy_scale = 1.0f + missing_factor;
                    const auto c = max(entry.color_arg, make_float3(0.0f));
                    $if(!all(c == make_float3(1.0f))) {
                      const auto avg_e = table_detail::cycles_table_1d(
                          kernel_globals, table_roughness,
                          UInt{cycles45_tables::ggx_eavg_offset}, 32u);
                      const auto ms_fres =
                          c * avg_e / (make_float3(1.0f) - c * (1.0f - avg_e));
                      const auto dark =
                          (make_float3(1.0f) + ms_fres * missing_factor) /
                          microfacet.energy_scale;
                      const auto cur_c = pool.common(allocated.index);
                      pool.set_weight_and_type(allocated.index,
                                               cur_c.weight * dark, ctype);
                      pool.set_sample_weight(allocated.index,
                                             cur_c.sample_weight *
                                                 average(dark));
                    };
                  };
                  pool.set_microfacet_param(allocated.index, microfacet);
                  UInt flags = shader_data_bsdf;
                  $if(is_ashikhmin | ((ax * ay) > 2.0e-10f)) {
                    flags |= shader_data_bsdf_has_eval;
                  };
                  shader_data.flag |= flags;
                };
              }
            };
          },
          OslClosureTag::microfacet_ggx, OslClosureTag::microfacet_beckmann,
          OslClosureTag::ashikhmin_shirley, OslClosureTag::microfacet_multi_ggx,
          OslClosureTag::reflection);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed & refractive_caustics) {
              if (shader_data.closure != nullptr) {
                const auto allocated = bsdf_allocate(shader_data, raw_w);
                $if(allocated.valid) {
                  auto &pool = *shader_data.closure;
                  const auto is_refr =
                      entry.tag ==
                      static_cast<std::uint32_t>(OslClosureTag::refraction);
                  const auto is_beckmann =
                      entry.tag ==
                      static_cast<std::uint32_t>(
                          OslClosureTag::microfacet_beckmann_refraction);
                  const Float ax =
                      select(clamp(entry.p0, 0.0f, 1.0f), Float{0.0f}, is_refr);
                  const Float ay =
                      select(clamp(entry.p1, 0.0f, 1.0f), Float{0.0f}, is_refr);
                  const Float orig_ior =
                      max(select(entry.p2, entry.p0, is_refr), 1.0e-5f);
                  const auto backfacing =
                      (shader_data.flag & shader_data_backfacing) != 0u;
                  const Float eta = select(orig_ior, 1.0f / orig_ior, backfacing);
                  const UInt ctype = select(
                      UInt{static_cast<std::uint32_t>(
                          CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID)},
                      UInt{static_cast<std::uint32_t>(
                          CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID)},
                      is_beckmann);
                  pool.set_type(allocated.index, ctype);
                  pool.set_normal(allocated.index, spec_N);
                  pool.set_microfacet_param(
                      allocated.index,
                      {.alpha_x = ax,
                       .alpha_y = ay,
                       .ior = eta,
                       .energy_scale = 1.0f,
                       .fresnel_type =
                           static_cast<std::uint32_t>(MicrofacetFresnel::none),
                       .T = entry.T});
                  UInt flags = shader_data_bsdf | shader_data_bsdf_has_transmission;
                  $if((ax * ay) > 2.0e-10f) {
                    flags |= shader_data_bsdf_has_eval;
                  };
                  shader_data.flag |= flags;
                };
              }
            };
          },
          OslClosureTag::microfacet_ggx_refraction,
          OslClosureTag::microfacet_beckmann_refraction,
          OslClosureTag::refraction);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed & (reflective_caustics | refractive_caustics)) {
              if (shader_data.closure != nullptr) {
                auto &pool = *shader_data.closure;
                const auto sample_w = abs(average(raw_w));
                $if((sample_w >= cycles_closure::closure_weight_cutoff) &
                    (sample_w > 0.0f) & (pool.left() >= 2u)) {
                  const auto is_beckmann =
                      entry.tag ==
                      static_cast<std::uint32_t>(
                          OslClosureTag::microfacet_beckmann_glass);
                  const UInt ctype = select(
                      UInt{static_cast<std::uint32_t>(
                          CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID)},
                      UInt{static_cast<std::uint32_t>(
                          CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID)},
                      is_beckmann);
                  const auto allocated = pool.allocate(ctype, make_float3(1.0f));
                  const auto extra_ok = pool.allocate_extra(allocated, 1u);
                  $if(extra_ok) {
                    const auto orig_ior = max(entry.p2, 1.0e-5f);
                    const auto backfacing =
                        (shader_data.flag & shader_data_backfacing) != 0u;
                    const auto eta =
                        select(orig_ior, 1.0f / orig_ior, backfacing);
                    const auto ax = clamp(entry.p0, 0.0f, 1.0f);
                    const auto ay = clamp(entry.p1, 0.0f, 1.0f);
                    const FresnelGeneralizedSchlick fresnel{
                        .thin_film = {.thickness = 0.0f, .ior = 1.33f},
                        .reflection_tint =
                            select(make_float3(0.0f), raw_w, reflective_caustics),
                        .transmission_tint =
                            select(make_float3(0.0f), raw_w, refractive_caustics),
                        .f0 = clamp(make_float3(f0_from_ior(orig_ior)), 0.0f,
                                    1.0f),
                        .f90 = make_float3(1.0f),
                        .exponent = -orig_ior};
                    const MicrofacetParam microfacet{
                        .alpha_x = ax,
                        .alpha_y = ay,
                        .ior = eta,
                        .energy_scale = 1.0f,
                        .fresnel_type = static_cast<std::uint32_t>(
                            MicrofacetFresnel::generalized_schlick),
                        .T = entry.T};
                    pool.set_generalized_schlick(allocated.index, fresnel);
                    const auto albedo =
                        table_detail::microfacet_generalized_schlick_albedo(
                            kernel_globals, shader_data.wi, spec_N, ax, ay, eta,
                            0.0f, 1.33f, fresnel.reflection_tint,
                            fresnel.transmission_tint, fresnel.f0, fresnel.f90,
                            fresnel.exponent, true, true,
                            kernel_globals.may_have_thin_film());
                    pool.set_sample_weight_and_normal(allocated.index,
                                                      average(albedo), spec_N);
                    pool.set_microfacet_param(allocated.index, microfacet);
                    UInt flags =
                        shader_data_bsdf | shader_data_bsdf_has_transmission;
                    $if((ax * ay) > 2.0e-10f) {
                      flags |= shader_data_bsdf_has_eval;
                    };
                    shader_data.flag |= flags;
                  };
                };
              }
            };
          },
          OslClosureTag::microfacet_ggx_glass,
          OslClosureTag::microfacet_beckmann_glass,
          OslClosureTag::microfacet_multi_ggx_glass);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed & (reflective_caustics | refractive_caustics)) {
              if (shader_data.closure != nullptr) {
                auto &pool = *shader_data.closure;
                const Float3 r_tint =
                    max(entry.color_arg * raw_w, make_float3(0.0f));
                const Float3 t_tint =
                    max(entry.color_arg2 * raw_w, make_float3(0.0f));
                const Float sample_w = abs(average(r_tint + t_tint));
                $if((sample_w >= cycles_closure::closure_weight_cutoff) &
                    (sample_w > 0.0f) & (pool.left() >= 2u)) {
                  const bool is_gen = false;
                  (void)is_gen;
                  const auto has_t = any(t_tint > 0.0f);
                  const UInt ctype = select(
                      UInt{static_cast<std::uint32_t>(
                          CLOSURE_BSDF_MICROFACET_GGX_ID)},
                      UInt{static_cast<std::uint32_t>(
                          CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID)},
                      has_t);
                  const auto allocated = pool.allocate(ctype, make_float3(1.0f));
                  const auto extra_ok = pool.allocate_extra(allocated, 1u);
                  $if(extra_ok) {
                    const auto is_dielectric =
                        entry.tag ==
                        static_cast<std::uint32_t>(
                            OslClosureTag::dielectric_bsdf);
                    const auto orig_ior =
                        select(1.5f, max(entry.p2, 1.0e-5f), is_dielectric);
                    const auto backfacing =
                        (shader_data.flag & shader_data_backfacing) != 0u;
                    const auto eta =
                        select(orig_ior, 1.0f / orig_ior, backfacing);
                    const auto ax = clamp(square(entry.p0), 0.0f, 1.0f);
                    const auto ay = clamp(square(entry.p1), 0.0f, 1.0f);
                    const FresnelGeneralizedSchlick fresnel{
                        .thin_film = {.thickness = entry.p3,
                                      .ior = select(entry.p4,
                                                    entry.p4 / orig_ior,
                                                    backfacing)},
                        .reflection_tint = select(make_float3(0.0f), r_tint,
                                                  reflective_caustics),
                        .transmission_tint = select(make_float3(0.0f), t_tint,
                                                    refractive_caustics),
                        .f0 = select(clamp(entry.color_arg, 0.0f, 1.0f),
                                     clamp(make_float3(f0_from_ior(orig_ior)),
                                           0.0f, 1.0f),
                                     is_dielectric),
                        .f90 = make_float3(1.0f),
                        .exponent = select(-max(entry.p2, 0.0f), -orig_ior,
                                           is_dielectric)};
                    const MicrofacetParam microfacet{
                        .alpha_x = ax,
                        .alpha_y = ay,
                        .ior = eta,
                        .energy_scale = 1.0f,
                        .fresnel_type = static_cast<std::uint32_t>(
                            MicrofacetFresnel::generalized_schlick),
                        .T = entry.T};
                    pool.set_generalized_schlick(allocated.index, fresnel);
                    const auto albedo =
                        table_detail::microfacet_generalized_schlick_albedo(
                            kernel_globals, shader_data.wi, spec_N, ax, ay, eta,
                            fresnel.thin_film.thickness, fresnel.thin_film.ior,
                            fresnel.reflection_tint, fresnel.transmission_tint,
                            fresnel.f0, fresnel.f90, fresnel.exponent, true,
                            has_t, kernel_globals.may_have_thin_film());
                    pool.set_sample_weight_and_normal(allocated.index,
                                                      average(albedo), spec_N);
                    pool.set_microfacet_param(allocated.index, microfacet);
                    UInt flags = shader_data_bsdf;
                    $if(has_t) { flags |= shader_data_bsdf_has_transmission; };
                    $if((ax * ay) > 2.0e-10f) {
                      flags |= shader_data_bsdf_has_eval;
                    };
                    shader_data.flag |= flags;
                  };
                };
              }
            };
          },
          OslClosureTag::dielectric_bsdf,
          OslClosureTag::generalized_schlick_bsdf);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed & reflective_caustics) {
              if (shader_data.closure != nullptr) {
                auto &pool = *shader_data.closure;
                const auto allocated = bsdf_allocate(shader_data, raw_w);
                $if(allocated.valid) {
                  const auto extra_ok = pool.allocate_extra(allocated, 1u);
                  $if(extra_ok) {
                    const auto ax = clamp(square(entry.p0), 0.0f, 1.0f);
                    const auto ay = clamp(square(entry.p1), 0.0f, 1.0f);
                    const FresnelConductor fresnel{
                        .thin_film = {.thickness = max(entry.p3, 1.0e-5f),
                                      .ior = max(entry.p4, 1.0e-5f)},
                        .ior = max(entry.color_arg, make_float3(0.0f)),
                        .extinction = max(entry.color_arg2, make_float3(0.0f))};
                    const MicrofacetParam microfacet{
                        .alpha_x = ax,
                        .alpha_y = ay,
                        .ior = 1.0f,
                        .energy_scale = 1.0f,
                        .fresnel_type = static_cast<std::uint32_t>(
                            MicrofacetFresnel::conductor),
                        .T = entry.T};
                    pool.set_type(allocated.index,
                                  static_cast<std::uint32_t>(
                                      CLOSURE_BSDF_MICROFACET_GGX_ID));
                    pool.set_normal(allocated.index, spec_N);
                    pool.set_fresnel_conductor(allocated.index, fresnel);
                    const auto albedo =
                        table_detail::microfacet_conductor_albedo(
                            kernel_globals, shader_data.wi, spec_N,
                            fresnel.thin_film.thickness, fresnel.thin_film.ior,
                            fresnel.ior, fresnel.extinction,
                            kernel_globals.may_have_thin_film());
                    const auto common = pool.common(allocated.index);
                    pool.set_sample_weight(allocated.index,
                                           common.sample_weight *
                                               average(albedo));
                    pool.set_microfacet_param(allocated.index, microfacet);
                    UInt flags = shader_data_bsdf;
                    $if((ax * ay) > 2.0e-10f) {
                      flags |= shader_data_bsdf_has_eval;
                    };
                    shader_data.flag |= flags;
                  };
                };
              }
            };
          },
          OslClosureTag::conductor_bsdf);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed) {
              if (shader_data.closure != nullptr) {
                const auto allocated = bsdf_allocate(shader_data, raw_w);
                $if(allocated.valid) {
                  auto &pool = *shader_data.closure;
                  const auto rough = clamp(entry.p0, 1.0e-3f, 1.0f);
                  const auto cosine = dot(N, shader_data.wi);
                  const auto basis =
                      cycles_sample_mapping::make_orthonormals_safe_tangent(
                          N, shader_data.wi);
                  const auto ta = table_detail::cycles_table_2d(
                      kernel_globals, cosine, rough,
                      UInt{cycles45_tables::sheen_ltc_offset}, 32u, 32u);
                  const auto tb = table_detail::cycles_table_2d(
                      kernel_globals, cosine, rough,
                      UInt{cycles45_tables::sheen_ltc_offset + 32u * 32u}, 32u,
                      32u);
                  const auto alb = table_detail::cycles_table_2d(
                      kernel_globals, cosine, rough,
                      UInt{cycles45_tables::sheen_ltc_offset + 2u * 32u * 32u},
                      32u, 32u);
                  pool.set_normal(allocated.index, N);
                  pool.set_type(allocated.index,
                                static_cast<std::uint32_t>(
                                    CLOSURE_BSDF_SHEEN_ID));
                  pool.set_sheen_param(allocated.index,
                                       {.roughness = rough,
                                        .transform_a = ta,
                                        .transform_b = tb,
                                        .T = basis.tangent,
                                        .B = basis.bitangent});
                  $if((abs(ta) < 1.0e-5f) | (alb < 1.0e-5f)) {
                    pool.set_type(allocated.index,
                                  static_cast<std::uint32_t>(CLOSURE_NONE_ID));
                    pool.set_sample_weight(allocated.index, 0.0f);
                  }
                  $else {
                    const auto common = pool.common(allocated.index);
                    pool.set_weight(allocated.index, common.weight * alb);
                    pool.set_sample_weight(allocated.index,
                                           common.sample_weight * alb);
                    shader_data.flag |=
                        shader_data_bsdf | shader_data_bsdf_has_eval;
                  };
                };
              }
            };
          },
          OslClosureTag::sheen);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed) {
              if (shader_data.closure != nullptr) {
                const auto allocated = bsdf_allocate(shader_data, raw_w);
                $if(allocated.valid) {
                  auto &pool = *shader_data.closure;
                  const auto sigma = clamp(entry.p0, 0.0f, 1.0f);
                  const auto cs = max(sigma, 0.01f);
                  pool.set_normal(allocated.index, N);
                  pool.set_velvet_param(
                      allocated.index,
                      {.sigma = sigma, .invsigma2 = 1.0f / (cs * cs)});
                  pool.set_type(allocated.index,
                                static_cast<std::uint32_t>(
                                    CLOSURE_BSDF_ASHIKHMIN_VELVET_ID));
                  shader_data.flag |=
                      shader_data_bsdf | shader_data_bsdf_has_eval;
                };
              }
            };
          },
          OslClosureTag::ashikhmin_velvet);
      add_cases(
          [&]() noexcept {
            const auto is_glossy =
                entry.tag ==
                static_cast<std::uint32_t>(OslClosureTag::glossy_toon);
            $if(bsdf_allowed & (!is_glossy | reflective_caustics)) {
              if (shader_data.closure != nullptr) {
                const auto allocated = bsdf_allocate(shader_data, raw_w);
                $if(allocated.valid) {
                  auto &pool = *shader_data.closure;
                  const auto sz = clamp(entry.p0, 1.0e-5f, 1.0f) * half_pi;
                  const auto sm = clamp(entry.p1, 0.0f, 1.0f) * half_pi;
                  pool.set_normal(allocated.index, N);
                  pool.set_toon_param(allocated.index,
                                      {.size = sz, .smooth = sm});
                  pool.set_type(allocated.index,
                                select(UInt{static_cast<std::uint32_t>(
                                           CLOSURE_BSDF_DIFFUSE_TOON_ID)},
                                       UInt{static_cast<std::uint32_t>(
                                           CLOSURE_BSDF_GLOSSY_TOON_ID)},
                                       is_glossy));
                  shader_data.flag |=
                      shader_data_bsdf | shader_data_bsdf_has_eval;
                };
              }
            };
          },
          OslClosureTag::diffuse_toon, OslClosureTag::glossy_toon);
    };

    if (std::has_single_bit(allowed_tag_mask)) {
      const auto only_tag =
          static_cast<std::uint32_t>(std::countr_zero(allowed_tag_mask));
      $if(entry.tag == only_tag) { emit_body(false); };
    } else {
      $switch(entry.tag) {
        emit_body(true);
        $default {};
      };
    }
  };

  if (capped_closures == 1u) {
    $if(closures.count != 0u) { emit_entry(closures.entries[0u]); };
  } else if (capped_closures <= 4u) {
    for (std::uint32_t k = 0u; k < capped_closures; ++k) {
      $if(k < closures.count) { emit_entry(closures.entries[k]); };
    }
  } else {
    const auto n_closures = min(closures.count, capped_closures);
    $for(i, n_closures) { emit_entry(closures.entries[i]); };
  }
}

void eval_one_osl_script(const OslScriptBinding &script, Stack &stack,
                         const KernelGlobals &kernel_globals,
                         const TransformState &transform_state,
                         ShaderData &shader_data, const PathState &path_state,
                         ShaderType shader_type, std::uint32_t kernel_features,
                         std::uint32_t node_feature_mask,
                         Expr<float> mix_weight,
                         const EvaluationTransition &transition) noexcept {
  const auto compiled = compile_osl_callable(script);

  Var<OslEvalGlobals> globals;
  const auto dP = shading_position_dual(shader_data);
  const auto dI = differential_from_compact(shader_data.wi, shader_data.dI);
  globals.P = dP.val;
  globals.dPdx = dP.dx;
  globals.dPdy = dP.dy;
  // Blender/Cycles OSL sets I = sd->wi (from the shading point toward the
  // viewer), see node_geometry.osl and node_layer_weight.osl.
  globals.I = shader_data.wi;
  globals.dIdx = dI.dx;
  globals.dIdy = dI.dy;
  globals.N = shader_data.N;
  globals.Ng = shader_data.Ng;
  globals.dPdu = shader_data.dPdu;
  globals.dPdv = shader_data.dPdv;
  globals.u = shader_data.u;
  globals.dudx = shader_data.du.dx;
  globals.dudy = shader_data.du.dy;
  globals.v = shader_data.v;
  globals.dvdx = shader_data.dv.dx;
  globals.dvdy = shader_data.dv.dy;
  globals.time = shader_data.time;
  globals.dtime = 0.0f;
  globals.ray_length = shader_data.ray_length;
  globals.ray_visibility = path_state.visibility;
  globals.shader_raw = shader_data.shader;
  globals.sd_flag = shader_data.flag;
  globals.prim_type = shader_data.type;
  globals.bounce = path_state.bounce;
  globals.diffuse_bounce = path_state.diffuse_bounce;
  globals.glossy_bounce = path_state.glossy_bounce;
  globals.transmission_bounce = path_state.transmission_bounce;
  globals.transparent_bounce = path_state.transparent_bounce;
  globals.backfacing =
      select(Int{0}, Int{1}, (shader_data.flag & shader_data_backfacing) != 0u);
  if (compiled.uses_object_info) {
    if (const auto *info = kernel_globals.info_services()) {
      globals.object_index = info->object_pass_id(shader_data.object);
      globals.object_random = info->object_random_number(shader_data.object);
      globals.object_alpha = info->object_alpha(shader_data.object);
      globals.material_index = info->shader_pass_id(shader_data);
      globals.object_location = info->object_location(shader_data);
      globals.object_color = info->object_color(shader_data.object);
    } else {
      globals.object_index = 0.0f;
      globals.object_random = 0.0f;
      globals.object_alpha = 1.0f;
      globals.material_index = 0.0f;
      globals.object_location = make_float3(0.0f);
      globals.object_color = make_float3(1.0f);
    }
  } else {
    globals.object_index = 0.0f;
    globals.object_random = 0.0f;
    globals.object_alpha = 1.0f;
    globals.material_index = 0.0f;
    globals.object_location = make_float3(0.0f);
    globals.object_color = make_float3(1.0f);
  }

  Var<OslTransformGlobals> transforms;
  if (compiled.uses_transforms) {
    Float4x4 o2w = make_float4x4(1.0f);
    Float4x4 w2o = make_float4x4(1.0f);
    $if(shader_data.object != object_none) {
      if ((kernel_features & kernel_feature_object_motion) != 0u) {
        $if((shader_data.object_flag & shader_data_object_motion) != 0u) {
          o2w = shader_data.ob_tfm_motion;
          w2o = shader_data.ob_itfm_motion;
        }
        $else {
          o2w = transform_state.fetch_object_to_world();
          w2o = transform_state.fetch_world_to_object();
        };
      } else {
        o2w = transform_state.fetch_object_to_world();
        w2o = transform_state.fetch_world_to_object();
      }
    };
    transforms.object_to_world = o2w;
    transforms.world_to_object = w2o;
    transforms.camera_to_world = transform_state.camera_to_world;
    transforms.world_to_camera = transform_state.world_to_camera;
  } else {
    const auto id = make_float4x4(1.0f);
    transforms.object_to_world = id;
    transforms.world_to_object = id;
    transforms.camera_to_world = id;
    transforms.world_to_camera = id;
  }

  luisa::vector<Var<OslAttrInput>> attrs;
  attrs.reserve(script.attributes.size());
  for (const auto &attr : script.attributes) {
    attrs.emplace_back(fetch_osl_attribute(
        kernel_globals, shader_data, attr, shader_type != SHADER_TYPE_VOLUME));
  }

  struct OutputStorage {
    const OslParamBinding *param{nullptr};
    luisa::optional<Var<float>> f;
    luisa::optional<Var<float>> f_dx;
    luisa::optional<Var<float>> f_dy;
    luisa::optional<Var<std::int32_t>> i;
    luisa::optional<Var<luisa::float3>> v;
    luisa::optional<Var<luisa::float3>> v_dx;
    luisa::optional<Var<luisa::float3>> v_dy;
  };
  luisa::vector<OutputStorage> outputs;

  luisa::vector<const luisa::compute::Expression *> arg_exprs;
  arg_exprs.push_back(globals.expression());
  arg_exprs.push_back(transforms.expression());
  for (const auto &a : attrs) {
    arg_exprs.push_back(a.expression());
  }

  for (const auto &p : script.params) {
    if (p.is_output || !p.is_linked || p.kind == OslParamKind::string ||
        p.kind == OslParamKind::closure) {
      continue;
    }
    const auto off = static_cast<std::uint32_t>(p.stack_offset);
    switch (p.kind) {
      case OslParamKind::floating: {
        arg_exprs.push_back(stack_load_float(stack, off).expression());
        if (p.has_derivatives) {
          arg_exprs.push_back(stack_load_float(stack, off + 1u).expression());
          arg_exprs.push_back(stack_load_float(stack, off + 2u).expression());
        }
        break;
      }
      case OslParamKind::integer:
        arg_exprs.push_back(stack_load_int(stack, off).expression());
        break;
      case OslParamKind::color:
      case OslParamKind::vector:
      case OslParamKind::point:
      case OslParamKind::normal: {
        arg_exprs.push_back(stack_load_float3(stack, off).expression());
        if (p.has_derivatives) {
          arg_exprs.push_back(stack_load_float3(stack, off + 3u).expression());
          arg_exprs.push_back(stack_load_float3(stack, off + 6u).expression());
        }
        break;
      }
      case OslParamKind::closure:
      case OslParamKind::string:
        break;
    }
  }

  Var<OslMutableState> mut_state;
  mut_state.N = shader_data.N;
  mut_state.wrote_N = 0u;
  arg_exprs.push_back(mut_state.expression());

  for (const auto &p : script.params) {
    if (!p.is_output || p.kind == OslParamKind::closure ||
        p.kind == OslParamKind::string) {
      continue;
    }
    auto &out = outputs.emplace_back();
    out.param = &p;
    switch (p.kind) {
      case OslParamKind::floating:
        out.f.emplace(0.0f);
        arg_exprs.push_back(out.f->expression());
        if (p.has_derivatives) {
          out.f_dx.emplace(0.0f);
          out.f_dy.emplace(0.0f);
          arg_exprs.push_back(out.f_dx->expression());
          arg_exprs.push_back(out.f_dy->expression());
        }
        break;
      case OslParamKind::integer:
        out.i.emplace(0);
        arg_exprs.push_back(out.i->expression());
        break;
      case OslParamKind::color:
      case OslParamKind::vector:
      case OslParamKind::point:
      case OslParamKind::normal:
        out.v.emplace(make_float3(0.0f));
        arg_exprs.push_back(out.v->expression());
        if (p.has_derivatives) {
          out.v_dx.emplace(make_float3(0.0f));
          out.v_dy.emplace(make_float3(0.0f));
          arg_exprs.push_back(out.v_dx->expression());
          arg_exprs.push_back(out.v_dy->expression());
        }
        break;
      case OslParamKind::closure:
      case OslParamKind::string:
        break;
    }
  }

  luisa::optional<Var<OslClosureList>> closures;
  if (script.has_closure_output) {
    closures.emplace();
    closures->count = 0u;
    arg_exprs.push_back(closures->expression());
  }

  luisa::compute::detail::FunctionBuilder::current()->call(
      compiled.ast->function(), arg_exprs);

  if (compiled.writes_N) {
    $if(mut_state.wrote_N != 0u) {
      shader_data.N = safe_normalize_cycles(mut_state.N);
    };
  }

  for (const auto &out : outputs) {
    const auto off = static_cast<std::uint32_t>(out.param->stack_offset);
    if (off == static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      continue;
    }
    switch (out.param->kind) {
      case OslParamKind::floating:
        if (out.param->has_derivatives && out.f_dx && out.f_dy) {
          stack_store_dual1(
              stack, off,
              {.val = *out.f, .dx = *out.f_dx, .dy = *out.f_dy});
        } else {
          stack_store_float(stack, off, *out.f);
        }
        break;
      case OslParamKind::integer:
        stack_store_int(stack, off, *out.i);
        break;
      case OslParamKind::color:
      case OslParamKind::vector:
      case OslParamKind::point:
      case OslParamKind::normal:
        if (out.param->has_derivatives && out.v_dx && out.v_dy) {
          stack_store_dual3(
              stack, off,
              {.val = *out.v, .dx = *out.v_dx, .dy = *out.v_dy});
        } else {
          stack_store_float3(stack, off, *out.v);
        }
        break;
      case OslParamKind::closure:
      case OslParamKind::string:
        break;
    }
  }

  if (script.has_closure_output && shader_type == SHADER_TYPE_SURFACE &&
      closures && compiled.emitted_closure_mask != 0ull &&
      compiled.max_emitted_closures != 0u) {
    $if(mix_weight != 0.0f) {
      emit_osl_closures(kernel_globals, shader_data, path_state,
                        kernel_features, node_feature_mask, mix_weight,
                        *closures, transition, compiled.emitted_closure_mask,
                        compiled.max_emitted_closures);
    };
  }
}

} // namespace

void node_osl_script(Cursor &cursor, Stack &stack,
                     const KernelGlobals &kernel_globals,
                     const TransformState &transform_state,
                     ShaderData &shader_data, const PathState &path_state,
                     ShaderType shader_type, std::uint32_t kernel_features,
                     std::uint32_t node_feature_mask,
                     const EvaluationTransition &transition) noexcept {
  const auto script_id = cursor.word();
  const auto packed = cursor.word();
  const auto mix_weight_offset = cursor.byte(packed, 0u);
  const auto scripts = kernel_globals.osl_scripts();
  if (scripts.empty()) {
    transition.unsupported();
    return;
  }

  auto run_script = [&](const OslScriptBinding &script) noexcept {
    const Float mix_weight =
        script.has_closure_output
            ? stack_load_float_default(stack, mix_weight_offset, 1.0f)
            : Float{1.0f};
    eval_one_osl_script(script, stack, kernel_globals, transform_state,
                        shader_data, path_state, shader_type, kernel_features,
                        node_feature_mask, mix_weight, transition);
  };

  if (const auto const_id = try_const_uint(script_id)) {
    if (*const_id >= scripts.size()) {
      transition.unsupported();
      return;
    }
    run_script(scripts[*const_id]);
    return;
  }

  $switch(script_id) {
    for (std::size_t i = 0u; i < scripts.size(); ++i) {
      $case(static_cast<std::uint32_t>(i)) { run_script(scripts[i]); };
    }
    $default { transition.unsupported(); };
  };
}

} // namespace psycles::luisa_backend::cycles_svm::detail
