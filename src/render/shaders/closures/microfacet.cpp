/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "microfacet.h"
#include <psycles/render/path_flags.h>
#include <psycles/render/shaders/closures/fresnel.h>
#include "allocation.h"
#include "basic.h"
#include <psycles/render/shaders/closures/microfacet_energy.h>
#include <psycles/render/shaders/closures/microfacet_fresnel.h>
#include "thin_film_fresnel.h"

#include <psycles/core/device/recording.h>
#include <psycles/render/shaders/closures/bsdf_tables.h>
#include <psycles/render/shaders/closures/closure.h>
#include <psycles/core/device/vector_math.h>

#include <luisa/dsl/sugar.h>

namespace psycles::render::shaders::detail {

using namespace luisa::compute;
using namespace compiler::svm;
namespace table_detail = ::psycles::render::detail;
using core::vector_math::average;
using core::vector_math::safe_sqrt;
using core::vector_math::square;
using namespace shaders::closure::microfacet_energy;

namespace {

void apply_multi_ggx_energy(ClosurePool &pool,
                            const ClosurePool::Allocation &allocation,
                            MicrofacetParam &microfacet,
                            const MultiGgxEnergyAdjustment &adjustment) noexcept {
  microfacet.energy_scale = adjustment.energy_scale;
  $if (adjustment.applies_darkening) {
    const auto common = pool.common(allocation.index);
    pool.set_weight(allocation.index, common.weight * adjustment.darkening);
    pool.set_sample_weight(
        allocation.index,
        common.sample_weight * average(adjustment.darkening));
  };
}

[[nodiscard]] Float3 reflect_direction(Expr<luisa::float3> incident,
                                       Expr<luisa::float3> normal) noexcept {
    return incident - 2.0f * normal * dot(incident, normal);
}

[[nodiscard]] Float3
ensure_valid_specular_reflection(Expr<luisa::float3> geometric_normal,
                                 Expr<luisa::float3> incident,
                                 Expr<luisa::float3> normal) noexcept {
    const auto callable = core::device::record_once([]() noexcept {
        Callable fn{[](Float3 ng, Float3 wi, Float3 n) noexcept {
            Float3 result = n;
            const auto reflection = 2.0f * dot(n, wi) * n - wi;
            const auto incident_z = dot(wi, ng);
            const auto threshold = min(0.9f * incident_z, 0.01f);
            $if (dot(ng, reflection) < threshold) {
                const auto x_axis = core::vector_math::safe_normalize_nonzero_or(
                    n - dot(n, ng) * ng, n);
                const auto incident_x = dot(wi, x_axis);
                const auto a = square(incident_x) + square(incident_z);
                const auto b = 2.0f * (a + incident_z * threshold);
                const auto c = square(threshold + incident_z);
                const auto root = safe_sqrt(square(b) - 4.0f * a * c);
                const auto normal_z_squared =
                    0.25f * select(b - root, b + root, incident_x < 0.0f) / a;
                const auto normal_x = safe_sqrt(1.0f - normal_z_squared);
                const auto normal_z = safe_sqrt(normal_z_squared);
                result = normal_x * x_axis + normal_z * ng;
            };
            return result;
        }};
        fn.set_name("ensure_valid_specular_reflection");
        return fn;
    });
    return callable(geometric_normal, incident, normal);
}

} // namespace

void preserve_multi_ggx_glass_energy(
    const KernelGlobals &kernel_globals, ClosurePool &pool,
    const ClosurePool::Allocation &allocation, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, MicrofacetParam &microfacet,
    const FresnelGeneralizedSchlick &fresnel) noexcept {
    const auto adjustment = multi_ggx_glass_energy(
        kernel_globals, incoming, normal, microfacet, fresnel);
    apply_multi_ggx_energy(pool, allocation, microfacet, adjustment);
}

void preserve_multi_ggx_reflection_energy(
    const KernelGlobals &kernel_globals, ClosurePool &pool,
    const ClosurePool::Allocation &allocation, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, MicrofacetParam &microfacet,
    Expr<luisa::float3> color) noexcept {
  const auto adjustment = multi_ggx_reflection_energy(
      kernel_globals, incoming, normal, microfacet, color);
    apply_multi_ggx_energy(pool, allocation, microfacet, adjustment);
}

// Fast register-resident overload for callers that already hold the closure's
// weight and sample_weight in SSA registers, avoiding all local-memory reloads.
void preserve_multi_ggx_reflection_energy_known(
    const KernelGlobals &kernel_globals, ClosurePool &pool,
    const ClosurePool::Allocation &allocation, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, MicrofacetParam &microfacet,
    Expr<luisa::float3> color, Float3 &weight_in_out,
    Expr<float> sample_weight) noexcept {
  const auto adjustment = multi_ggx_reflection_energy(
      kernel_globals, incoming, normal, microfacet, color);
  microfacet.energy_scale = adjustment.energy_scale;
  $if (adjustment.applies_darkening) {
    weight_in_out = weight_in_out * adjustment.darkening;
    pool.set_weight(allocation.index, weight_in_out);
    pool.set_sample_weight(
        allocation.index, sample_weight * average(adjustment.darkening));
  };
}

Float3 rotate_around_axis(Expr<luisa::float3> point,
                          Expr<luisa::float3> axis,
                          Expr<float> angle) noexcept {
    const auto cosine = cos(angle);
    const auto sine = sin(angle);
    const auto one_minus_cosine = 1.0f - cosine;
    Float3 result;
    result.x =
        (cosine + one_minus_cosine * axis.x * axis.x) * point.x +
        (one_minus_cosine * axis.x * axis.y - axis.z * sine) * point.y +
        (one_minus_cosine * axis.x * axis.z + axis.y * sine) * point.z;
    result.y =
        (one_minus_cosine * axis.x * axis.y + axis.z * sine) * point.x +
        (cosine + one_minus_cosine * axis.y * axis.y) * point.y +
        (one_minus_cosine * axis.y * axis.z - axis.x * sine) * point.z;
    result.z =
        (one_minus_cosine * axis.x * axis.z - axis.y * sine) * point.x +
        (one_minus_cosine * axis.y * axis.z + axis.x * sine) * point.y +
        (cosine + one_minus_cosine * axis.z * axis.z) * point.z;
    return result;
}

void preview_specular_setup(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    Expr<luisa::float3> weight, Expr<luisa::float3> normal,
    Expr<float> roughness, Expr<luisa::float3> f0,
    Expr<luisa::float3> f90) noexcept {
    if (!shader_data.closure) { return; }
    auto &pool = *shader_data.closure;
    $if (pool.left() >= 2u) {
        const auto allocated = bsdf_allocate_typed(
            shader_data, weight,
            static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_GGX_ID), normal);
        $if (allocated.valid) {
            const auto extra = pool.allocate_extra(allocated, 1u);
            $if (extra) {
                // The opaque Preview Surface lobe takes alpha, not perceptual
                // roughness. Table coordinates are perceptual roughness.
                const auto alpha = clamp(roughness, 0.001f, 1.0f);
                const auto mu = clamp(dot(shader_data.wi, normal), 0.0f, 1.0f);
                const auto energy = table_detail::sample_lut_2d(
                    kernel_globals, sqrt(alpha), mu,
                    UInt{shaders::closure::bsdf_lut::ggx_e_offset}, 32u, 32u);
                const MicrofacetParam param{
                    .alpha_x = alpha, .alpha_y = alpha, .ior = 1.0f,
                    .energy_scale = select(1.0f, 1.0f / clamp(energy, 0.01f, 1.0f),
                                           alpha >= 0.0016f),
                    .fresnel_type = static_cast<std::uint32_t>(
                        MicrofacetFresnel::turquin_schlick),
                    .T = make_float3(0.0f)};
                const FresnelGeneralizedSchlick schlick{
                    .thin_film = {.thickness = 0.0f, .ior = 0.0f},
                    .reflection_tint = make_float3(1.0f),
                    .transmission_tint = make_float3(0.0f),
                    .f0 = f0, .f90 = f90, .exponent = 5.0f};
                pool.set_generalized_schlick(allocated.index, schlick);
                pool.set_microfacet_param(allocated.index, param);
                const auto albedo = generalized_schlick_albedo(
                    kernel_globals, shader_data.wi, normal, param, schlick,
                    true, false);
                pool.set_sample_weight_and_normal(
                    allocated.index, average(weight) * average(albedo), normal);
                shader_data.flag |= shader_data_bsdf | shader_data_bsdf_has_eval;
            };
        };
    };
}

Float3 principled_specular_setup(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    Expr<luisa::float3> weight, Expr<luisa::float3> normal,
    Expr<luisa::float3> tangent, Expr<float> alpha_x,
    Expr<float> alpha_y, Expr<float> eta, Expr<float> f0,
    Expr<luisa::float3> specular_tint, Expr<float> thin_film_thickness,
    Expr<float> thin_film_ior, Expr<bool> preserve_energy,
    bool cursor_is_static, bool node_static_pure_dielectric,
    Expr<float> specular_ior_level, Expr<bool> rgb_f0) noexcept {
    if (shader_data.closure == nullptr) {
        return make_float3(0.0f);
    }
    using Usage = compiler::svm::ClosureUsage;
    const auto usage = kernel_globals.closure_usage();
    const bool may_multi_ggx =
        usage.has_principled(Usage::principled_multi_ggx);
    const bool may_single_ggx =
        usage.has_principled(Usage::principled_single_ggx);
    const bool has_thin_film =
        kernel_globals.may_have_thin_film() &&
        usage.has_principled(Usage::principled_thin_film);
    const bool has_specular_tint =
        usage.has_principled(Usage::principled_specular_tint);
    const bool has_nondefault_specular_ior =
        usage.has_principled(Usage::principled_nondefault_specular_ior);
    const bool has_rgb_f0 = usage.has_principled(Usage::principled_specular_rgb_f0);
    auto &pool = *shader_data.closure;
    Float3 layer_albedo = make_float3(0.0f);
    const Float3 clamped_weight = max(weight, make_float3(0.0f));
    const Float initial_sample_weight = abs(average(clamped_weight));
    const Bool survives_cutoff =
        (initial_sample_weight >= CLOSURE_WEIGHT_CUTOFF) |
        ((shader_data.flag & shader_data_is_volume_shader_eval) != 0u);

    const auto emit_dielectric_specular = [&] {
        $if (survives_cutoff & (initial_sample_weight > 0.0f) & (pool.left() >= 1u)) {
            const auto allocated = pool.allocate(
                static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_GGX_ID),
                clamped_weight);
            $if (allocated.valid) {
                MicrofacetParam microfacet{
                    .alpha_x = clamp(alpha_x, 0.0f, 1.0f),
                    .alpha_y = clamp(alpha_y, 0.0f, 1.0f),
                    .ior = eta,
                    .energy_scale = 1.0f,
                    .fresnel_type = static_cast<std::uint32_t>(
                        MicrofacetFresnel::dielectric),
                    .T = tangent};
                const auto albedo = dielectric_reflection_albedo(
                    kernel_globals, shader_data.wi, normal, microfacet);
                const Float sample_weight = initial_sample_weight * albedo;
                pool.set_sample_weight_and_normal(
                    allocated.index, sample_weight, normal);
                Float3 effective_weight = clamped_weight;
                const auto run_dielectric_preserve = [&] {
                    const auto real_f0 = shaders::closure::f0_from_ior(eta);
                    const auto real_fss = fresnel_dielectric_fss(eta);
                    const auto interpolation =
                        clamp((real_fss - real_f0) / (1.0f - real_f0), 0.0f, 1.0f);
                    const auto average_fresnel =
                        make_float3(lerp(real_f0, 1.0f, interpolation));
                    preserve_multi_ggx_reflection_energy_known(
                        kernel_globals, pool, allocated, shader_data.wi, normal,
                        microfacet, average_fresnel, effective_weight, sample_weight);
                };
                if (may_multi_ggx) {
                    if (!may_single_ggx) {
                        run_dielectric_preserve();
                    } else {
                        $if (preserve_energy) { run_dielectric_preserve(); };
                    }
                }
                pool.set_microfacet_param(allocated.index, microfacet);

                UInt flags = shader_data_bsdf;
                $if ((microfacet.alpha_x * microfacet.alpha_y) > 2.0e-10f) {
                    flags |= shader_data_bsdf_has_eval;
                };
                shader_data.flag |= flags;
                layer_albedo = effective_weight * make_float3(albedo);
            };
        };
    };

    const auto emit_generalized_schlick_specular = [&] {
        $if (survives_cutoff & (initial_sample_weight > 0.0f) & (pool.left() >= 2u)) {
            const auto allocated = pool.allocate(
                static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_GGX_ID),
                clamped_weight);
            const auto extra_allocated = pool.allocate_extra(allocated, 1u);
            $if (extra_allocated) {
                MicrofacetParam microfacet{
                    .alpha_x = clamp(alpha_x, 0.0f, 1.0f),
                    .alpha_y = clamp(alpha_y, 0.0f, 1.0f),
                    .ior = eta,
                    .energy_scale = 1.0f,
                    .fresnel_type = static_cast<std::uint32_t>(
                        MicrofacetFresnel::generalized_schlick),
                    .T = tangent};
                const FresnelGeneralizedSchlick fresnel{
                    .thin_film = {.thickness = thin_film_thickness,
                                  .ior = thin_film_ior},
                    .reflection_tint = make_float3(1.0f),
                    .transmission_tint = make_float3(0.0f),
                    .f0 = clamp(make_float3(f0) * specular_tint,
                                make_float3(0.0f), make_float3(1.0f)),
                    .f90 = make_float3(1.0f),
                    .exponent = has_rgb_f0 ? select(-eta, 5.0f, rgb_f0) : -eta};

                pool.set_generalized_schlick(allocated.index, fresnel);

                const auto albedo = generalized_schlick_albedo(
                    kernel_globals, shader_data.wi, normal, microfacet, fresnel, true,
                    true);
                const Float sample_weight = initial_sample_weight * average(albedo);
                pool.set_sample_weight_and_normal(
                    allocated.index, sample_weight, normal);
                Float3 effective_weight = clamped_weight;
                const auto run_preserve = [&] {
                    const auto real_f0 = shaders::closure::f0_from_ior(eta);
                    const auto real_fss = fresnel_dielectric_fss(eta);
                    Float interpolation =
                        clamp((real_fss - real_f0) / (1.0f - real_f0), 0.0f, 1.0f);
                    if (has_rgb_f0) {
                        // Cosine-weighted mean of Schlick's (1 - cos)^5.
                        interpolation = select(interpolation, 1.0f / 21.0f, rgb_f0);
                    }
                    const auto average_fresnel = fresnel.reflection_tint *
                                                 lerp(fresnel.f0, fresnel.f90,
                                                      interpolation);
                    preserve_multi_ggx_reflection_energy_known(
                        kernel_globals, pool, allocated, shader_data.wi, normal,
                        microfacet, average_fresnel, effective_weight, sample_weight);
                };
                if (may_multi_ggx) {
                    if (!may_single_ggx) {
                        run_preserve();
                    } else {
                        $if (preserve_energy) { run_preserve(); };
                    }
                }
                pool.set_microfacet_param(allocated.index, microfacet);

                UInt flags = shader_data_bsdf;
                $if ((microfacet.alpha_x * microfacet.alpha_y) > 2.0e-10f) {
                    flags |= shader_data_bsdf_has_eval;
                };
                shader_data.flag |= flags;
                layer_albedo = effective_weight * albedo;
            };
        };
    };

    if (!usage.has_principled(Usage::principled_generalized_specular)) {
        static_cast<void>(cursor_is_static);
        static_cast<void>(node_static_pure_dielectric);
        static_cast<void>(specular_ior_level);
        static_cast<void>(f0);
        static_cast<void>(specular_tint);
        static_cast<void>(thin_film_thickness);
        static_cast<void>(thin_film_ior);
        emit_dielectric_specular();
    } else if (usage.principled_mask == Usage::principled_all) {
        static_cast<void>(cursor_is_static);
        static_cast<void>(node_static_pure_dielectric);
        static_cast<void>(specular_ior_level);
        emit_generalized_schlick_specular();
    } else if (cursor_is_static) {
        static_cast<void>(specular_ior_level);
        if (node_static_pure_dielectric) {
            emit_dielectric_specular();
        } else {
            emit_generalized_schlick_specular();
        }
    } else {
        Bool is_pure_dielectric = eta > 1.0f;
        if (has_rgb_f0) { is_pure_dielectric &= !rgb_f0; }
        if (has_specular_tint) {
            is_pure_dielectric &= all(specular_tint == make_float3(1.0f));
        }
        if (has_thin_film) {
            is_pure_dielectric &=
                thin_film_thickness <= table_detail::thin_film_thickness_cutoff;
        }
        if (has_nondefault_specular_ior) {
            is_pure_dielectric &= (specular_ior_level == 0.5f);
        }
        $if (is_pure_dielectric) {
            emit_dielectric_specular();
        }
        $else {
            emit_generalized_schlick_specular();
        };
    }
    return layer_albedo;
}

Float3 principled_coat_setup(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    const PathState &path_state, Expr<luisa::float3> input_weight,
    Expr<luisa::float3> normal, Expr<luisa::float3> tangent,
    Expr<float> alpha_x, Expr<float> alpha_y,
    Expr<float> ior) noexcept {
    const Float3 weight = max(input_weight, make_float3(0.0f));
    const Float sample_weight = abs(average(weight));
    const Bool survives_cutoff =
        ((sample_weight >= CLOSURE_WEIGHT_CUTOFF) |
         ((shader_data.flag & shader_data_is_volume_shader_eval) != 0u)) &
        (sample_weight > 0.0f);
    const Bool emission_path = (path_state.flag & path_flag::emission) != 0u;

    ClosurePool::Allocation allocated{.index = 0u, .valid = false};
    Bool setup_active = false;
    $if (emission_path) { setup_active = survives_cutoff; }
    $else {
        allocated = bsdf_allocate(shader_data, weight);
        setup_active = allocated.valid;
    };

    Float3 layer_albedo = make_float3(0.0f);
    $if (setup_active) {
        MicrofacetParam microfacet{
            .alpha_x = alpha_x,
            .alpha_y = alpha_y,
            .ior = ior,
            .energy_scale = 1.0f,
            .fresnel_type =
                static_cast<std::uint32_t>(MicrofacetFresnel::dielectric),
            .T = tangent};
        const auto albedo = dielectric_reflection_albedo(
            kernel_globals, shader_data.wi, normal, microfacet);
        Float3 adjusted_weight = weight;
        Float adjusted_sample_weight = sample_weight * albedo;

        /* bsdf_microfacet_setup_fresnel_dielectric unconditionally preserves
         * GGX energy, including the single-scatter darkening term. */
        const auto energy = multi_ggx_reflection_energy(
            kernel_globals, shader_data.wi, normal, microfacet,
            make_float3(fresnel_dielectric_fss(microfacet.ior)));
        microfacet.energy_scale = energy.energy_scale;
        $if (energy.applies_darkening) {
            adjusted_weight *= energy.darkening;
            adjusted_sample_weight *= average(energy.darkening);
        };

        if (shader_data.closure != nullptr) {
            auto &pool = *shader_data.closure;
            $if (!emission_path) {
                pool.set_weight_and_type(
                    allocated.index, adjusted_weight,
                    static_cast<std::uint32_t>(
                        CLOSURE_BSDF_MICROFACET_GGX_ID));
                pool.set_sample_weight_and_normal(
                    allocated.index, adjusted_sample_weight, normal);
                pool.set_microfacet_param(allocated.index, microfacet);
            };
        }

        UInt flags = shader_data_bsdf;
        $if ((microfacet.alpha_x * microfacet.alpha_y) > 2.0e-10f) {
            flags |= shader_data_bsdf_has_eval;
        };
        shader_data.flag |= flags;
        layer_albedo = adjusted_weight * albedo;
    };
    return layer_albedo;
}

void principled_metallic_setup(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    Expr<luisa::float3> weight, Expr<luisa::float3> normal,
    Expr<luisa::float3> tangent, Expr<float> alpha_x, Expr<float> alpha_y,
    Expr<luisa::float3> base_color, Expr<luisa::float3> f82_tint,
    Expr<float> thin_film_thickness, Expr<float> thin_film_ior,
    Expr<bool> preserve_energy) noexcept {
    if (shader_data.closure == nullptr) {
        return;
    }
    using Usage = compiler::svm::ClosureUsage;
    const auto usage = kernel_globals.closure_usage();
    const bool may_multi_ggx =
        usage.has_principled(Usage::principled_multi_ggx);
    const bool may_single_ggx =
        usage.has_principled(Usage::principled_single_ggx);
    const bool may_tint =
        usage.has_principled(Usage::principled_specular_tint);
    auto &pool = *shader_data.closure;
    const Float3 clamped_weight = max(weight, make_float3(0.0f));
    const Float initial_sample_weight = abs(average(clamped_weight));
    const Bool survives_cutoff =
        (initial_sample_weight >= CLOSURE_WEIGHT_CUTOFF) |
        ((shader_data.flag & shader_data_is_volume_shader_eval) != 0u);
    $if (survives_cutoff & (initial_sample_weight > 0.0f) & (pool.left() >= 2u)) {
        const auto allocated = pool.allocate(
            static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_GGX_ID),
            clamped_weight);
        const auto extra_allocated = pool.allocate_extra(allocated, 1u);
        $if (extra_allocated) {
        MicrofacetParam microfacet{
            .alpha_x = clamp(alpha_x, 0.0f, 1.0f),
            .alpha_y = clamp(alpha_y, 0.0f, 1.0f),
            .ior = 1.0f,
            .energy_scale = 1.0f,
            .fresnel_type =
                static_cast<std::uint32_t>(MicrofacetFresnel::f82_tint),
            .T = tangent};
        const auto f0 = clamp(base_color, make_float3(0.0f),
                              make_float3(1.0f));
        Float3 b = make_float3(0.0f);
        if (may_tint) {
            const auto tint = clamp(f82_tint, make_float3(0.0f),
                                    make_float3(1.0f));
            $if (!all(tint == make_float3(1.0f))) {
                b = fresnel_f82_tint_b(f0, tint);
            };
        }
        const FresnelF82Tint fresnel{
            .thin_film = {.thickness = thin_film_thickness,
                          .ior = thin_film_ior},
            .f0 = f0,
            .b = b};

        pool.set_fresnel_f82_tint(allocated.index, fresnel);
        const auto albedo = f82_tint_albedo(
            kernel_globals, shader_data.wi, normal, microfacet, fresnel);
        pool.set_sample_weight_and_normal(
            allocated.index, initial_sample_weight * average(albedo), normal);
        if (may_multi_ggx) {
            if (!may_single_ggx) {
                preserve_multi_ggx_reflection_energy(
                    kernel_globals, pool, allocated, shader_data.wi, normal,
                    microfacet, fresnel_f82_fss(fresnel.f0, fresnel.b));
            } else {
                $if (preserve_energy) {
                    preserve_multi_ggx_reflection_energy(
                        kernel_globals, pool, allocated, shader_data.wi, normal,
                        microfacet, fresnel_f82_fss(fresnel.f0, fresnel.b));
                };
            }
        }
        pool.set_microfacet_param(allocated.index, microfacet);

        UInt flags = shader_data_bsdf;
        $if ((microfacet.alpha_x * microfacet.alpha_y) > 2.0e-10f) {
            flags |= shader_data_bsdf_has_eval;
        };
        shader_data.flag |= flags;
        };
    };
}

void principled_transmission_setup(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    Expr<luisa::float3> weight, Expr<luisa::float3> normal,
    Expr<luisa::float3> tangent, Expr<float> alpha_x, Expr<float> alpha_y, Expr<float> ior,
    Expr<bool> reflective_caustics, Expr<bool> refractive_caustics,
    Expr<luisa::float3> specular_tint, Expr<luisa::float3> reflectance_scale,
    Expr<luisa::float3> transmission_tint,
    Expr<float> thin_film_thickness, Expr<float> thin_film_ior,
    Expr<bool> preserve_energy) noexcept {
    if (shader_data.closure == nullptr) {
        return;
    }
    auto &pool = *shader_data.closure;
    const Float3 clamped_weight = max(weight, make_float3(0.0f));
    const Float initial_sample_weight = abs(average(clamped_weight));
    const Bool survives_cutoff =
        (initial_sample_weight >= CLOSURE_WEIGHT_CUTOFF) |
        ((shader_data.flag & shader_data_is_volume_shader_eval) != 0u);
    $if (survives_cutoff & (initial_sample_weight > 0.0f) & (pool.left() >= 2u)) {
        const auto allocated = pool.allocate(
            static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID),
            clamped_weight);
        const auto extra_allocated = pool.allocate_extra(allocated, 1u);
        $if (extra_allocated) {
        const auto backfacing =
            (shader_data.flag & shader_data_backfacing) != 0u;
        const auto adjusted_ior = select(ior, 1.0f / ior, backfacing);
        const auto adjusted_film_ior =
            select(thin_film_ior, thin_film_ior * adjusted_ior, backfacing);
        MicrofacetParam microfacet{
            .alpha_x = clamp(alpha_x, 0.0f, 1.0f),
            .alpha_y = clamp(alpha_y, 0.0f, 1.0f),
            .ior = adjusted_ior,
            .energy_scale = 1.0f,
            .fresnel_type = static_cast<std::uint32_t>(
                MicrofacetFresnel::generalized_schlick),
            .T = tangent};
        const FresnelGeneralizedSchlick fresnel{
            .thin_film = {.thickness = thin_film_thickness,
                          .ior = adjusted_film_ior},
            .reflection_tint =
                select(make_float3(0.0f), reflectance_scale, reflective_caustics),
            .transmission_tint =
                select(make_float3(0.0f), transmission_tint,
                       refractive_caustics),
            .f0 = make_float3(shaders::closure::f0_from_ior(ior)) * specular_tint,
            .f90 = make_float3(1.0f),
            .exponent = -ior};

        pool.set_generalized_schlick(allocated.index, fresnel);
        const auto albedo = generalized_schlick_albedo(
            kernel_globals, shader_data.wi, normal, microfacet, fresnel, true,
            true);
        pool.set_sample_weight_and_normal(
            allocated.index, initial_sample_weight * average(albedo), normal);
        $if (preserve_energy) {
            preserve_multi_ggx_glass_energy(
                kernel_globals, pool, allocated, shader_data.wi, normal,
                microfacet, fresnel);
        };
        pool.set_microfacet_param(allocated.index, microfacet);

        UInt flags = shader_data_bsdf | shader_data_bsdf_has_transmission;
        $if ((microfacet.alpha_x * microfacet.alpha_y) > 2.0e-10f) {
            flags |= shader_data_bsdf_has_eval;
        };
        shader_data.flag |= flags;
        };
    };
}

void principled_thin_wall_setup(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    const PathState &path_state, Expr<luisa::float3> weight,
    Expr<luisa::float3> transmitted_weight, Expr<bool> open_pbr_sheet,
    Expr<bool> dielectric_energy, Expr<bool> default_sheet_energy,
    Expr<luisa::float3> normal, Expr<luisa::float3> tangent,
    Expr<float> alpha_x, Expr<float> alpha_y, Expr<float> ior, Expr<float> window_ior,
    Expr<bool> reflective_caustics, Expr<bool> refractive_caustics,
    Expr<luisa::float3> specular_tint, Expr<luisa::float3> reflectance_scale,
    Expr<luisa::float3> transmission_tint,
    Expr<float> thin_film_thickness, Expr<float> thin_film_ior) noexcept {
    const auto cosine = dot(normal, shader_data.wi);
    const auto default_window = [&] {
        return principled_thin_glass_fresnel(
            kernel_globals, cosine, ior, reflective_caustics, refractive_caustics,
            specular_tint, transmission_tint, thin_film_thickness, thin_film_ior);
    };
    const auto fresnel = [&] {
        if (!kernel_globals.closure_usage().has_principled(
                ClosureUsage::principled_open_pbr_layers)) {
            return default_window();
        }
        ThinGlassFresnel value{make_float3(0.0f), make_float3(0.0f)};
        $if(open_pbr_sheet & (thin_film_thickness <= table_detail::thin_film_thickness_cutoff)) {
            value = open_pbr_window_fresnel(abs(cosine), ior, window_ior,
                                            reflective_caustics, refractive_caustics,
                                            specular_tint, transmission_tint);
        }
        $else { value = default_window(); };
        return value;
    }();

    WindowEnergy energy{1.0f, 0.0f};
    const auto modes = kernel_globals.closure_usage().principled_mask &
                       ClosureUsage::principled_sheet_modes;
    const bool may_return_energy = (modes & ClosureUsage::principled_sheet_multi) != 0u;
    const bool may_use_default_sheet = modes == 0u || (modes & ClosureUsage::principled_sheet_default) != 0u;
    if (shader_data.closure != nullptr && may_return_energy) {
        $if(dielectric_energy & (alpha_x * alpha_y > 2.0e-10f)) {
            energy = thin_glass_energy(kernel_globals, abs(cosine), window_ior, alpha_x, alpha_y);
        };
    }
    if (shader_data.closure != nullptr) {
        auto &pool = *shader_data.closure;
        const auto reflection = fresnel.reflectance * reflectance_scale;
        $if(any(reflection != make_float3(0.0f))) {
            const auto allocated = bsdf_allocate_typed(
                shader_data, reflection * weight,
                static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_GGX_ID),
                normal);
            $if(allocated.valid) {
                MicrofacetParam microfacet{
                    .alpha_x = select(clamp(alpha_x, 0.0f, 1.0f), alpha_x, open_pbr_sheet),
                    .alpha_y = select(clamp(alpha_y, 0.0f, 1.0f), alpha_y, open_pbr_sheet),
                    .ior = 1.0f,
                    .energy_scale = 1.0f,
                    .fresnel_type =
                        static_cast<std::uint32_t>(MicrofacetFresnel::none),
                    .T = tangent};
                if (may_return_energy) {
                    microfacet.energy_scale = energy.reflected_scale;
                }
                if (may_use_default_sheet) {
                    $if(default_sheet_energy) {
                        preserve_multi_ggx_reflection_energy(
                            kernel_globals, pool, allocated, shader_data.wi, normal,
                            microfacet, specular_tint);
                    };
                }
                pool.set_microfacet_param(allocated.index, microfacet);

                UInt flags = shader_data_bsdf;
                $if((microfacet.alpha_x * microfacet.alpha_y) > 2.0e-10f) {
                    flags |= shader_data_bsdf_has_eval;
                };
                shader_data.flag |= flags;
            };
        };
    }

    // Cycles lowers sufficiently sharp thin-wall transmission to Transparent
    // for non-camera rays, including shadow TinyStorage with no closures.
    $if(any(fresnel.transmittance != make_float3(0.0f))) {
        const auto ior_squared = square(ior);
        // Adobe OpenPBR uses the reflected NDF, flipped about the
        // surface. Cycles also scales both axes with the relative IOR.
        const auto default_roughness_scale = sqrt(3.4f * max(ior - 1.0f, 0.0f) * square(ior - 0.5f) /
                                       (ior_squared * ior));
        // Each OpenPBR axis can exceed one even when the RMS is bounded.
        const auto transmitted_axis = [&](Expr<float> axis) {
            return select(clamp(axis * default_roughness_scale, 0.0f, 1.0f), axis, open_pbr_sheet);
        };
        const auto transmission_alpha_x = transmitted_axis(alpha_x);
        const auto transmission_alpha_y = transmitted_axis(alpha_y);
        const auto area = transmission_alpha_x * transmission_alpha_y;
        const auto non_camera =
            (path_state.visibility & path_ray_visibility_camera) == 0u;
        const auto almost_specular = area <= 2.0e-10f;
        $if(non_camera & almost_specular) {
            transparent_setup(shader_data, path_state,
                              fresnel.transmittance * transmitted_weight);
        }
        $else {
            if (shader_data.closure != nullptr) {
                auto &pool = *shader_data.closure;
                const auto transmission_normal = -normal;
                const auto allocated = bsdf_allocate_typed(
                    shader_data, fresnel.transmittance * transmitted_weight,
                    static_cast<std::uint32_t>(
                        CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID),
                    transmission_normal);
                $if(allocated.valid) {
                    MicrofacetParam microfacet{
                        .alpha_x = transmission_alpha_x,
                        .alpha_y = transmission_alpha_y,
                        .ior = 1.0f,
                        .energy_scale = 1.0f,
                        .fresnel_type =
                            static_cast<std::uint32_t>(MicrofacetFresnel::none),
                        .T = tangent};
                    // In a mixed shader table also initialize Cycles slots.
                    if (may_return_energy) {
                        pool.set_thin_glass_scatter(allocated.index, energy.transmitted_scatter);
                    }
                    if (may_use_default_sheet) {
                        $if(default_sheet_energy) {
                            preserve_multi_ggx_reflection_energy(
                                kernel_globals, pool, allocated,
                                reflect_direction(shader_data.wi, normal),
                                transmission_normal, microfacet, make_float3(1.0f));
                        };
                    }
                    pool.set_microfacet_param(allocated.index, microfacet);

                    UInt flags =
                        shader_data_bsdf | shader_data_bsdf_has_transmission;
                    $if(area > 2.0e-10f) {
                        flags |= shader_data_bsdf_has_eval;
                    };
                    shader_data.flag |= flags;
                };
            }
        };
    };
}

Float3
maybe_ensure_valid_specular_reflection(const ShaderData &shader_data,
                                       Expr<luisa::float3> normal) noexcept {
    Float3 result = normal;
    $if ((shader_data.flag & shader_data_use_bump_map_correction) != 0u) {
        const auto is_curve =
            (shader_data.type & static_cast<std::uint32_t>(PRIMITIVE_CURVE)) != 0u;
        $if (!is_curve & !all(shader_data.Ng == normal)) {
            result = ensure_valid_specular_reflection(shader_data.Ng, shader_data.wi,
                                                      normal);
        };
    };
    return result;
}

}  // namespace psycles::render::shaders::detail
