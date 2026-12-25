#include "entries.h"

#include "../closures/allocation.h"
#include "../closures/microfacet.h"
#include <psycles/render/shaders/closures/microfacet_fresnel.h>
#include "../closures/sheen.h"
#include "../closures/basic.h"
#include "../closures/microfacet_albedo.h"

#include <psycles/render/shaders/closures/bsdf_tables.h>
#include <psycles/render/shaders/closures/fresnel.h>
#include <psycles/render/shaders/closures/closure.h>
#include <psycles/core/device/vector_math.h>

#include <bit>
#include <cstdint>

namespace psycles::render::shaders::detail {

using namespace luisa::compute;
using namespace compiler::svm;
namespace table_detail = ::psycles::render::detail;

using core::vector_math::average;
using core::vector_math::square;

void emit_osl_surface(const KernelGlobals &kernel_globals,
                      ShaderData &shader_data, const PathState &path_state,
                      std::uint32_t node_feature_mask,
                      luisa::compute::Expr<float> mix_weight,
                      const luisa::compute::Var<compiler::osl::ClosureList> &closures,
                      const compiler::osl::CompiledScript &compiled) noexcept {
  const auto allowed_tag_mask = compiled.emitted_closure_mask;
  constexpr std::uint64_t kNeedSpecNMask =
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::translucent) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::microfacet_ggx) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::microfacet_beckmann) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::ashikhmin_shirley) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::microfacet_multi_ggx) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::reflection) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::microfacet_ggx_refraction) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::microfacet_beckmann_refraction) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::refraction) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::microfacet_ggx_glass) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::microfacet_beckmann_glass) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::microfacet_multi_ggx_glass) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::dielectric_bsdf) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::generalized_schlick_bsdf) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::conductor_bsdf);
  constexpr std::uint64_t kNeedPlainNMask =
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::diffuse) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::oren_nayar) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::sheen) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::ashikhmin_velvet) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::diffuse_toon) |
      compiler::osl::closure_tag_bit(compiler::osl::ClosureTag::glossy_toon);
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

  auto emit_entry = [&](const Var<compiler::osl::ClosureEntry> &entry) noexcept {
    const Float3 raw_w = max(entry.weight * mix_weight, make_float3(0.0f));
    const Float3 N =
        need_norm_N
            ? core::vector_math::safe_normalize_nonzero_or(entry.N, shader_data.N)
            : shader_data.N;
    const Float3 spec_N =
        need_spec_N ? maybe_ensure_valid_specular_reflection(shader_data, N)
                    : N;

    auto emit_body = [&](bool use_switch) noexcept {
      auto add_cases = [&](auto &&body, auto... tags) noexcept {
        std::uint64_t group_mask = 0ull;
        ((group_mask |= compiler::osl::closure_tag_bit(tags)), ...);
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
          compiler::osl::ClosureTag::diffuse);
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
          compiler::osl::ClosureTag::oren_nayar);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed) { translucent_setup(shader_data, spec_N, raw_w); };
          },
          compiler::osl::ClosureTag::translucent);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed) {
              transparent_setup(shader_data, path_state, raw_w);
            };
          },
          compiler::osl::ClosureTag::transparent);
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
                emission_setup(shader_data, ew);
              };
            };
          },
          compiler::osl::ClosureTag::emission);
      add_cases(
          [&]() noexcept {
            $if(emission_allowed & any(raw_w > 0.0f)) {
              emission_setup(shader_data, raw_w);
            };
          },
          compiler::osl::ClosureTag::background);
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
          compiler::osl::ClosureTag::holdout);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed & reflective_caustics) {
              if (shader_data.closure != nullptr) {
                auto &pool = *shader_data.closure;
                const auto is_refl =
                    entry.tag ==
                    static_cast<std::uint32_t>(compiler::osl::ClosureTag::reflection);
                const auto is_beckmann =
                    entry.tag ==
                    static_cast<std::uint32_t>(
                        compiler::osl::ClosureTag::microfacet_beckmann);
                const auto is_ashikhmin =
                    entry.tag ==
                    static_cast<std::uint32_t>(
                        compiler::osl::ClosureTag::ashikhmin_shirley);
                const auto is_multi =
                    entry.tag ==
                    static_cast<std::uint32_t>(
                        compiler::osl::ClosureTag::microfacet_multi_ggx);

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
                    const auto energy = table_detail::sample_lut_2d(
                        kernel_globals, table_roughness, mu,
                        UInt{shaders::closure::bsdf_lut::ggx_e_offset}, 32u, 32u);
                    const auto missing_factor = (1.0f - energy) / energy;
                    microfacet.energy_scale = 1.0f + missing_factor;
                    const auto c = max(entry.color_arg, make_float3(0.0f));
                    $if(!all(c == make_float3(1.0f))) {
                      const auto avg_e = table_detail::sample_lut_1d(
                          kernel_globals, table_roughness,
                          UInt{shaders::closure::bsdf_lut::ggx_eavg_offset}, 32u);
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
          compiler::osl::ClosureTag::microfacet_ggx, compiler::osl::ClosureTag::microfacet_beckmann,
          compiler::osl::ClosureTag::ashikhmin_shirley, compiler::osl::ClosureTag::microfacet_multi_ggx,
          compiler::osl::ClosureTag::reflection);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed & refractive_caustics) {
              if (shader_data.closure != nullptr) {
                const auto allocated = bsdf_allocate(shader_data, raw_w);
                $if(allocated.valid) {
                  auto &pool = *shader_data.closure;
                  const auto is_refr =
                      entry.tag ==
                      static_cast<std::uint32_t>(compiler::osl::ClosureTag::refraction);
                  const auto is_beckmann =
                      entry.tag ==
                      static_cast<std::uint32_t>(
                          compiler::osl::ClosureTag::microfacet_beckmann_refraction);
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
          compiler::osl::ClosureTag::microfacet_ggx_refraction,
          compiler::osl::ClosureTag::microfacet_beckmann_refraction,
          compiler::osl::ClosureTag::refraction);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed & (reflective_caustics | refractive_caustics)) {
              if (shader_data.closure != nullptr) {
                auto &pool = *shader_data.closure;
                const auto sample_w = abs(average(raw_w));
                $if((sample_w >= shaders::closure::closure_weight_cutoff) &
                    (sample_w > 0.0f) & (pool.left() >= 2u)) {
                  const auto is_beckmann =
                      entry.tag ==
                      static_cast<std::uint32_t>(
                          compiler::osl::ClosureTag::microfacet_beckmann_glass);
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
                        .f0 = clamp(make_float3(shaders::closure::f0_from_ior(orig_ior)), 0.0f,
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
          compiler::osl::ClosureTag::microfacet_ggx_glass,
          compiler::osl::ClosureTag::microfacet_beckmann_glass,
          compiler::osl::ClosureTag::microfacet_multi_ggx_glass);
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
                $if((sample_w >= shaders::closure::closure_weight_cutoff) &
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
                            compiler::osl::ClosureTag::dielectric_bsdf);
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
                                     clamp(make_float3(shaders::closure::f0_from_ior(orig_ior)),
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
          compiler::osl::ClosureTag::dielectric_bsdf,
          compiler::osl::ClosureTag::generalized_schlick_bsdf);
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
          compiler::osl::ClosureTag::conductor_bsdf);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed) {
              if (shader_data.closure != nullptr) {
                const auto allocated = bsdf_allocate(shader_data, raw_w);
                $if(allocated.valid) {
                  sheen_setup(kernel_globals, shader_data, allocated.index, N,
                              entry.p0);
                };
              }
            };
          },
          compiler::osl::ClosureTag::sheen);
      add_cases(
          [&]() noexcept {
            $if(bsdf_allowed) {
              if (shader_data.closure != nullptr) {
                const auto allocated = bsdf_allocate(shader_data, raw_w);
                $if(allocated.valid) {
                  velvet_setup(shader_data, allocated.index, N,
                               clamp(entry.p0, 0.0f, 1.0f));
                };
              }
            };
          },
          compiler::osl::ClosureTag::ashikhmin_velvet);
      add_cases(
          [&]() noexcept {
            const auto is_glossy =
                entry.tag ==
                static_cast<std::uint32_t>(compiler::osl::ClosureTag::glossy_toon);
            $if(bsdf_allowed & (!is_glossy | reflective_caustics)) {
              if (shader_data.closure != nullptr) {
                const auto allocated = bsdf_allocate(shader_data, raw_w);
                $if(allocated.valid) {
                  const auto type = select(
                      UInt{static_cast<std::uint32_t>(CLOSURE_BSDF_DIFFUSE_TOON_ID)},
                      UInt{static_cast<std::uint32_t>(CLOSURE_BSDF_GLOSSY_TOON_ID)},
                      is_glossy);
                  toon_setup(shader_data, allocated.index, type, N, entry.p0, entry.p1);
                };
              }
            };
          },
          compiler::osl::ClosureTag::diffuse_toon, compiler::osl::ClosureTag::glossy_toon);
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

  for_each_osl_closure(closures, compiled, emit_entry);
}

} // namespace psycles::render::shaders::detail
