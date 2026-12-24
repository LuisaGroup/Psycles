/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "cycles_svm_microfacet.h"
#include "cycles_svm_scattering.h"
#include "../render/shaders/context/node_data.h"

#include "cycles_svm_microfacet_fresnel.h"
#include "cycles_svm_simple_closure.h"
#include "../render/surfaces/microfacet_albedo.h"
#include "../render/surfaces/thin_film_fresnel.h"

#include <psycles/luisa/cycles_bsdf_tables.h>
#include <psycles/luisa/cycles_closure.h>
#include <psycles/luisa/native_vector_math.h>

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::cycles_svm::detail {

using namespace luisa::compute;
using namespace compiler::cycles_svm;
namespace table_detail = ::psycles::luisa_backend::detail;
namespace closure_type = ::psycles::luisa_backend::cycles_closure;

namespace {

inline constexpr float two_pi = 6.28318530717958647692f;

[[nodiscard]] Float average(Expr<luisa::float3> value) noexcept {
    return (value.x + value.y + value.z) * (1.0f / 3.0f);
}

[[nodiscard]] Float square(Expr<float> value) noexcept { return value * value; }

[[nodiscard]] Float safe_sqrt(Expr<float> value) noexcept {
    return sqrt(max(value, 0.0f));
}

[[nodiscard]] Float3 color_power(Expr<luisa::float3> value,
                                 Expr<float> exponent) noexcept {
    return make_float3(pow(value.x, exponent), pow(value.y, exponent),
                       pow(value.z, exponent));
}

[[nodiscard]] Float3 safe_divide(Expr<luisa::float3> numerator,
                                 Expr<luisa::float3> denominator) noexcept {
    return make_float3(
        select(0.0f, numerator.x / denominator.x, denominator.x != 0.0f),
        select(0.0f, numerator.y / denominator.y, denominator.y != 0.0f),
        select(0.0f, numerator.z / denominator.z, denominator.z != 0.0f));
}

[[nodiscard]] Float3 reflect_direction(Expr<luisa::float3> incident,
                                       Expr<luisa::float3> normal) noexcept {
    return incident - 2.0f * normal * dot(incident, normal);
}

struct GeneralizedSchlickEvaluation {
    Float3 reflectance;
    Float3 transmittance;
    Float cosine_transmitted;
};

[[nodiscard]] GeneralizedSchlickEvaluation
principled_generalized_schlick_fresnel(
    const KernelGlobals &kernel_globals, Expr<float> endpoint_ior,
    Expr<float> evaluation_ior, Expr<float> cosine_incoming,
    Expr<bool> reflective_caustics, Expr<bool> refractive_caustics,
    Expr<luisa::float3> reflection_tint,
    Expr<luisa::float3> transmission_tint,
    Expr<float> thin_film_thickness,
    Expr<float> thin_film_ior) noexcept {
    const auto f0 = make_float3(f0_from_ior(endpoint_ior)) * reflection_tint;
    Float3 fresnel;
    Float cosine_transmitted;
    const auto without_thin_film = [&] {
        const auto dielectric =
            fresnel_dielectric(cosine_incoming, evaluation_ior);
        const auto real_f0 = f0_from_ior(evaluation_ior);
        const auto interpolation =
            clamp((dielectric.reflectance - real_f0) / (1.0f - real_f0),
                  0.0f, 1.0f);
        fresnel = lerp(f0, make_float3(1.0f), interpolation);
        cosine_transmitted = dielectric.cosine_transmitted;
    };
    if (kernel_globals.may_have_thin_film()) {
        $if (thin_film_thickness > table_detail::thin_film_thickness_cutoff) {
            const auto film = table_detail::thin_film_dielectric_fresnel(
                kernel_globals, thin_film_thickness, thin_film_ior,
                evaluation_ior, f0, cosine_incoming);
            fresnel = film.reflectance;
            cosine_transmitted = film.cosine_transmitted;
        }
        $else { without_thin_film(); };
    } else {
        without_thin_film();
    }
    return {
        .reflectance =
            fresnel * select(make_float3(0.0f), make_float3(1.0f),
                             reflective_caustics),
        .transmittance =
            (make_float3(1.0f) - fresnel) *
            select(make_float3(0.0f), transmission_tint,
                   refractive_caustics),
        .cosine_transmitted = cosine_transmitted};
}

struct ThinGlassFresnel {
    Float3 reflectance;
    Float3 transmittance;
};

[[nodiscard]] ThinGlassFresnel principled_thin_glass_fresnel(
    const KernelGlobals &kernel_globals, Expr<float> cosine_incoming,
    Expr<float> ior, Expr<bool> reflective_caustics,
    Expr<bool> refractive_caustics,
    Expr<luisa::float3> reflection_tint,
    Expr<luisa::float3> transmission_tint,
    Expr<float> thin_film_thickness,
    Expr<float> thin_film_ior) noexcept {
    const auto front = principled_generalized_schlick_fresnel(
        kernel_globals, ior, ior, cosine_incoming, reflective_caustics,
        refractive_caustics, reflection_tint, make_float3(1.0f),
        thin_film_thickness, thin_film_ior);
    ThinGlassFresnel result{.reflectance = make_float3(0.0f),
                            .transmittance = make_float3(0.0f)};
    $if (any(front.reflectance != make_float3(0.0f)) |
         any(front.transmittance != make_float3(0.0f))) {
        Float3 back_reflectance = front.reflectance;
        Float3 back_transmittance = front.transmittance;
        if (kernel_globals.may_have_thin_film()) {
            $if (thin_film_thickness >
                 table_detail::thin_film_thickness_cutoff) {
                const auto inverse_ior = 1.0f / ior;
                const auto back = principled_generalized_schlick_fresnel(
                    kernel_globals, ior, inverse_ior,
                    -front.cosine_transmitted, reflective_caustics,
                    refractive_caustics, reflection_tint, make_float3(1.0f),
                    thin_film_thickness, thin_film_ior * inverse_ior);
                back_reflectance = back.reflectance;
                back_transmittance = back.transmittance;
            };
        }

        const auto nonzero_cosine = front.cosine_transmitted != 0.0f;
        const auto safe_cosine =
            select(-1.0f, front.cosine_transmitted, nonzero_cosine);
        const auto absorption = select(
            make_float3(0.0f),
            color_power(transmission_tint, -1.0f / safe_cosine),
            nonzero_cosine);
        const auto round_trip = back_reflectance * absorption;
        result.transmittance = safe_divide(
            absorption * front.transmittance * back_transmittance,
            make_float3(1.0f) - round_trip * round_trip);
        result.reflectance =
            front.reflectance +
            result.transmittance * back_reflectance * absorption;
    };
    return result;
}

// OpenPBR models the two sides as a dielectric window. Dye attenuates
// the transmitted lobe. The reflected lobe uses the specular color alone.
[[nodiscard]] ThinGlassFresnel open_pbr_window_fresnel(
    Expr<float> cosine, Expr<float> interface_ior, Expr<float> window_ior,
    Expr<bool> reflect, Expr<bool> transmit,
    Expr<luisa::float3> specular, Expr<luisa::float3> dye) noexcept {
    const auto front = fresnel_dielectric(cosine, interface_ior).reflectance;
    const auto through = fresnel_dielectric(cosine, window_ior);
    const auto cosine_t = abs(through.cosine_transmitted);
    const auto filtered = color_power(dye, 1.0f / max(cosine_t, 1.0e-6f));
    const auto r = 2.0f * front / (1.0f + front);
    const auto t = (1.0f - through.reflectance) / (1.0f + through.reflectance);
    return {.reflectance = select(make_float3(0.0f), specular * r, reflect),
            .transmittance = select(make_float3(0.0f), filtered * t,
                                    transmit & (cosine_t > 0.0f))};
}

[[nodiscard]] Float fresnel_dielectric_fss(Expr<float> ior) noexcept {
    const Float eta = ior;
    const Float lo =
        0.997118f + eta * (0.1014f - eta * (0.965241f + eta * 0.130607f));
    const Float hi = (eta - 1.0f) / (4.08567f + 1.00071f * eta);
    return select(hi, lo, eta < 1.0f);
}

[[nodiscard]] Float3 fresnel_f82_tint_b(
    Expr<luisa::float3> f0, Expr<luisa::float3> tint) noexcept {
    constexpr float f = 6.0f / 7.0f;
    constexpr float f5 = f * f * f * f * f;
    const auto schlick = lerp(f0, make_float3(1.0f), f5);
    return schlick * (7.0f / (f5 * f)) * (make_float3(1.0f) - tint);
}

[[nodiscard]] Float3 fresnel_f82_fss(
    Expr<luisa::float3> f0, Expr<luisa::float3> b) noexcept {
    return lerp(f0, make_float3(1.0f), 1.0f / 21.0f) - b * (1.0f / 126.0f);
}

[[nodiscard]] Float3 fresnel_f82_b(
    Expr<luisa::float3> f0, Expr<luisa::float3> f82) noexcept {
    constexpr float f = 6.0f / 7.0f;
    constexpr float f5 = f * f * f * f * f;
    return (7.0f / (f5 * f)) *
           (lerp(f0, make_float3(1.0f), f5) - f82);
}

[[nodiscard]] Float3 fresnel_conductor_fss(
    Expr<luisa::float3> ior,
    Expr<luisa::float3> extinction) noexcept {
    const auto f0 = fresnel_conductor(1.0f, ior, extinction);
    const auto f82 = fresnel_conductor(1.0f / 7.0f, ior, extinction);
    return clamp(fresnel_f82_fss(f0, fresnel_f82_b(f0, f82)),
                 make_float3(0.0f), make_float3(1.0f));
}

[[nodiscard]] Float3
ensure_valid_specular_reflection(Expr<luisa::float3> geometric_normal,
                                 Expr<luisa::float3> incident,
                                 Expr<luisa::float3> normal) noexcept {
    static auto callable = []() noexcept {
        Callable fn{[](Float3 ng, Float3 wi, Float3 n) noexcept {
            Float3 result = n;
            const auto reflection = 2.0f * dot(n, wi) * n - wi;
            const auto incident_z = dot(wi, ng);
            const auto threshold = min(0.9f * incident_z, 0.01f);
            $if (dot(ng, reflection) < threshold) {
                const auto x_axis = native_vector_math::safe_normalize_nonzero_or(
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
        fn.set_name("cycles_ensure_valid_specular_reflection");
        return fn;
    }();
    return callable(geometric_normal, incident, normal);
}

[[nodiscard]] Float3 generalized_schlick_albedo(
    const KernelGlobals &kernel_globals, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, const MicrofacetParam &microfacet,
    const FresnelGeneralizedSchlick &fresnel, Expr<bool> eval_reflection,
    Expr<bool> eval_transmission) noexcept {
    return table_detail::microfacet_generalized_schlick_albedo(
        kernel_globals,
        Float3{incoming},
        Float3{normal},
        microfacet.alpha_x,
        microfacet.alpha_y,
        microfacet.ior,
        fresnel.thin_film.thickness,
        fresnel.thin_film.ior,
        fresnel.reflection_tint,
        fresnel.transmission_tint,
        fresnel.f0,
        fresnel.f90,
        fresnel.exponent,
        Bool{eval_reflection},
        Bool{eval_transmission},
        kernel_globals.may_have_thin_film());
}

struct MultiGgxEnergyAdjustment {
    Float energy_scale;
    Float3 darkening;
    Bool applies_darkening;
};

[[nodiscard]] MultiGgxEnergyAdjustment multi_ggx_energy_adjustment(
    Expr<float> energy, Expr<float> average_energy,
    Expr<luisa::float3> average_fresnel) noexcept {
    const auto missing_factor = (1.0f - energy) / energy;
    MultiGgxEnergyAdjustment result{
        .energy_scale = 1.0f + missing_factor,
        .darkening = make_float3(1.0f),
        .applies_darkening = !all(average_fresnel == make_float3(1.0f))};
    $if (result.applies_darkening) {
        const auto multiple_scatter_fresnel =
            average_fresnel * average_energy /
            (make_float3(1.0f) -
             average_fresnel * (1.0f - average_energy));
        result.darkening =
            (make_float3(1.0f) +
             multiple_scatter_fresnel * missing_factor) /
            result.energy_scale;
    };
    return result;
}

[[nodiscard]] MultiGgxEnergyAdjustment reflection_energy_at(
    const KernelGlobals &kernel_globals, Expr<float> mu, Expr<float> table_roughness,
    Expr<luisa::float3> average_fresnel) noexcept {
    const auto energy = table_detail::cycles_table_2d(
        kernel_globals, table_roughness, mu,
        UInt{cycles45_tables::ggx_e_offset}, 32u, 32u);
    const auto average_energy = table_detail::cycles_table_1d(
        kernel_globals, table_roughness,
        UInt{cycles45_tables::ggx_eavg_offset}, 32u);
    return multi_ggx_energy_adjustment(energy, average_energy,
                                      average_fresnel);
}

[[nodiscard]] MultiGgxEnergyAdjustment multi_ggx_reflection_energy(
    const KernelGlobals &kernel_globals, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, const MicrofacetParam &microfacet,
    Expr<luisa::float3> average_fresnel) noexcept {
    const auto mu = dot(incoming, normal);
    const auto table_roughness =
        sqrt(sqrt(microfacet.alpha_x * microfacet.alpha_y));
    return reflection_energy_at(kernel_globals, mu, table_roughness, average_fresnel);
}

struct GlassDirectionalEnergy {
    Float energy, z;
    UInt average_offset;
};

[[nodiscard]] GlassDirectionalEnergy glass_directional_energy(
    const KernelGlobals &kernel_globals, Expr<float> mu, Expr<float> table_roughness,
    Expr<float> ior) noexcept {
    Float lookup_ior = ior;
    UInt energy_offset = cycles45_tables::ggx_glass_e_offset;
    UInt average_offset = cycles45_tables::ggx_glass_eavg_offset;
    $if (lookup_ior < 1.0f) {
        lookup_ior = 1.0f / lookup_ior;
        energy_offset = cycles45_tables::ggx_glass_inv_e_offset;
        average_offset = cycles45_tables::ggx_glass_inv_eavg_offset;
    };
    const auto z = sqrt(abs((lookup_ior - 1.0f) / (lookup_ior + 1.0f)));
    const auto energy = table_detail::cycles_table_3d(
        kernel_globals, table_roughness, mu, z, energy_offset, 16u, 16u, 16u);
    return {energy, z, average_offset};
}

void apply_multi_ggx_energy(ClosurePool &pool,
                            const ClosurePool::Allocation &allocation,
                            MicrofacetParam &microfacet, Expr<float> energy,
                            Expr<float> average_energy,
                            Expr<luisa::float3> average_fresnel) noexcept {
  const auto adjustment = multi_ggx_energy_adjustment(
      energy, average_energy, average_fresnel);
  microfacet.energy_scale = adjustment.energy_scale;
  $if (adjustment.applies_darkening) {
    const auto common = pool.common(allocation.index);
    pool.set_weight(allocation.index, common.weight * adjustment.darkening);
    pool.set_sample_weight(
        allocation.index,
        common.sample_weight * average(adjustment.darkening));
  };
}

void preserve_multi_ggx_glass_energy(
    const KernelGlobals &kernel_globals, ClosurePool &pool,
    const ClosurePool::Allocation &allocation, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, MicrofacetParam &microfacet,
    const FresnelGeneralizedSchlick &fresnel) noexcept {
    const auto mu = dot(incoming, normal);
    const auto table_roughness =
        sqrt(sqrt(microfacet.alpha_x * microfacet.alpha_y));
    const auto [energy, z, average_offset] = glass_directional_energy(
        kernel_globals, mu, table_roughness, microfacet.ior);
    const auto average_energy = table_detail::cycles_table_2d(
        kernel_globals, table_roughness, z, average_offset, 16u, 16u);

    Float3 average_fresnel = make_float3(1.0f);
    $if (all(fresnel.transmission_tint == make_float3(0.0f))) {
        Float interpolation;
        $if (fresnel.exponent < 0.0f) {
            const auto real_f0 = f0_from_ior(microfacet.ior);
            const auto real_fss = fresnel_dielectric_fss(microfacet.ior);
            interpolation =
                clamp((real_fss - real_f0) / (1.0f - real_f0), 0.0f, 1.0f);
        }
        $else {
            interpolation =
                2.0f / ((fresnel.exponent + 3.0f) * fresnel.exponent + 2.0f);
        };
        average_fresnel =
            fresnel.reflection_tint * lerp(fresnel.f0, fresnel.f90, interpolation);
    }
    $else { average_fresnel = fresnel.transmission_tint; };

    apply_multi_ggx_energy(pool, allocation, microfacet, energy,
                           average_energy, average_fresnel);
}

void preserve_multi_ggx_reflection_energy(
    const KernelGlobals &kernel_globals, ClosurePool &pool,
    const ClosurePool::Allocation &allocation, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, MicrofacetParam &microfacet,
    Expr<luisa::float3> color) noexcept {
  const auto adjustment = multi_ggx_reflection_energy(
      kernel_globals, incoming, normal, microfacet, color);
  microfacet.energy_scale = adjustment.energy_scale;
  $if (adjustment.applies_darkening) {
    const auto common = pool.common(allocation.index);
    pool.set_weight(allocation.index, common.weight * adjustment.darkening);
    pool.set_sample_weight(
        allocation.index,
        common.sample_weight * average(adjustment.darkening));
  };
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

[[nodiscard]] Float dielectric_reflection_albedo(
    const KernelGlobals &kernel_globals, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, const MicrofacetParam &microfacet) noexcept {
    return table_detail::microfacet_dielectric_reflection_albedo(
        kernel_globals,
        Float3{incoming},
        Float3{normal},
        microfacet.alpha_x,
        microfacet.alpha_y,
        microfacet.ior);
}

[[nodiscard]] Float3 f82_tint_albedo(
    const KernelGlobals &kernel_globals, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, const MicrofacetParam &microfacet,
    const FresnelF82Tint &fresnel) noexcept {
    return table_detail::microfacet_f82_tint_albedo(
        kernel_globals,
        Float3{incoming},
        Float3{normal},
        microfacet.alpha_x,
        microfacet.alpha_y,
        fresnel.thin_film.thickness,
        fresnel.thin_film.ior,
        fresnel.f0,
        fresnel.b,
        kernel_globals.may_have_thin_film());
}

[[nodiscard]] Float3 conductor_albedo(
    const KernelGlobals &kernel_globals, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, const FresnelConductor &fresnel) noexcept {
    return table_detail::microfacet_conductor_albedo(
        kernel_globals,
        Float3{incoming},
        Float3{normal},
        fresnel.thin_film.thickness,
        fresnel.thin_film.ior,
        fresnel.ior,
        fresnel.extinction,
        kernel_globals.may_have_thin_film());
}

}// namespace

Float scattering_glass_energy_scale(const KernelGlobals &kg, Float mu, Float roughness,
                                    Float eta) noexcept {
    // A bare dielectric has unit transmission tint, hence Fms = 1.
    const auto energy = glass_directional_energy(kg, mu, roughness, eta).energy;
    return 1.f + (1.f - energy) / energy;
}

Float3 scattering_conductor_energy_scale(const KernelGlobals &kg, Float mu, Float roughness,
                                         Float3 n, Float3 k) noexcept {
    const auto adjustment = reflection_energy_at(kg, mu, roughness, fresnel_conductor_fss(n, k));
    // Cycles applies the two factors to the closure and BSDF separately.
    // A spectral interface must defer both until n and k are evaluated.
    return adjustment.energy_scale * adjustment.darkening;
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

Float3 bsdf_microfacet_estimate_albedo(
    const KernelGlobals &kernel_globals, const MicrofacetClosure &closure,
    Expr<luisa::float3> wi, Expr<bool> reflection,
    Expr<bool> transmission) noexcept {
    using Usage = compiler::cycles_svm::ClosureUsage;
    const auto usage = kernel_globals.closure_usage();
    const auto reflection_weight = select(0.0f, 1.0f, reflection);
    const auto transmission_weight = select(0.0f, 1.0f, transmission);
    Float3 result = make_float3(0.0f);

    const bool has_thin_glass =
        (usage.surface_closure_mask &
         Usage::bit(CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID)) != 0ull;
    const auto emit_fallback = [&]() noexcept {
        if (has_thin_glass) {
            $if (closure.common.type ==
                 closure_type::type_thin_glass_transmission) {
                result = make_float3(transmission_weight);
            }
            $else {
                if (usage.has_fresnel(Usage::fresnel_dielectric |
                                      Usage::fresnel_none |
                                      Usage::fresnel_conductor |
                                      Usage::fresnel_f82_tint)) {
                    const auto fresnel = microfacet_fresnel(
                        kernel_globals, closure, dot(wi, closure.common.N));
                    result = fresnel.reflectance * reflection_weight +
                             fresnel.transmittance * transmission_weight;
                }
            };
        } else if (usage.has_fresnel(Usage::fresnel_dielectric |
                                     Usage::fresnel_none |
                                     Usage::fresnel_conductor |
                                     Usage::fresnel_f82_tint)) {
            const auto fresnel = microfacet_fresnel(
                kernel_globals, closure, dot(wi, closure.common.N));
            result = fresnel.reflectance * reflection_weight +
                     fresnel.transmittance * transmission_weight;
        }
    };

    // Dispatch directly on the Fresnel tag instead of a serial !handled chain.
    $switch (closure.param.fresnel_type) {
        if (usage.has_fresnel(Usage::fresnel_generalized_schlick)) {
            $case(static_cast<std::uint32_t>(
                MicrofacetFresnel::generalized_schlick)) {
                const auto fresnel = closure.load_generalized_schlick();
                result = generalized_schlick_albedo(
                    kernel_globals, wi, closure.common.N, closure.param,
                    fresnel, reflection, transmission);
            };
        }
        if (usage.has_fresnel(Usage::fresnel_turquin_schlick)) {
            $case(static_cast<std::uint32_t>(
                MicrofacetFresnel::turquin_schlick)) {
                const auto fresnel = closure.load_generalized_schlick();
                result = generalized_schlick_albedo(
                    kernel_globals, wi, closure.common.N, closure.param,
                    fresnel, reflection, transmission);
            };
        }
        if (usage.has_fresnel(Usage::fresnel_dielectric)) {
            $case(static_cast<std::uint32_t>(MicrofacetFresnel::dielectric)) {
                $if (closure.param.ior > 1.0f) {
                    const auto fresnel = dielectric_reflection_albedo(
                        kernel_globals, wi, closure.common.N, closure.param);
                    result = make_float3(fresnel * reflection_weight);
                    $if (closure_type::is_glass_microfacet(
                             closure.common.type)) {
                        result +=
                            make_float3((1.0f - fresnel) * transmission_weight);
                    };
                }
                $else { emit_fallback(); };
            };
        }
        $default { emit_fallback(); };
    };
    return result;
}

Float3 bsdf_microfacet_estimate_albedo(
    const KernelGlobals &kernel_globals,
    const MicrofacetConductorClosure &closure, Expr<luisa::float3> wi,
    Expr<bool> reflection, Expr<bool> transmission) noexcept {
    const auto fresnel = microfacet_fresnel(
        kernel_globals, closure, dot(wi, closure.common.N));
    return fresnel.reflectance * select(0.0f, 1.0f, reflection) +
           fresnel.transmittance * select(0.0f, 1.0f, transmission);
}

Float3 bsdf_microfacet_estimate_albedo(
    const KernelGlobals &kernel_globals,
    const MicrofacetF82TintClosure &closure, Expr<luisa::float3> wi,
    Expr<bool> reflection, Expr<bool>) noexcept {
    return f82_tint_albedo(kernel_globals, wi, closure.common.N,
                           closure.param, closure.f82_tint) *
           select(0.0f, 1.0f, reflection);
}

ClosurePool::Allocation
bsdf_allocate(ShaderData &shader_data,
              Expr<luisa::float3> input_weight) noexcept {
    // A missing array is the host/JIT representation of Cycles' closure-free
    // shader storage: count == left == 0, hence closure_alloc always fails.
    if (shader_data.closure == nullptr) {
        return {.index = 0u, .valid = false};
    }
    auto &pool = *shader_data.closure;
    const Float3 weight = max(input_weight, make_float3(0.0f));
    const Float sample_weight = abs(average(weight));
    const Bool survives_cutoff =
        (sample_weight >= CLOSURE_WEIGHT_CUTOFF) |
        ((shader_data.flag & shader_data_is_volume_shader_eval) != 0u);
    ClosurePool::Allocation result{.index = 0u, .valid = false};
    $if (survives_cutoff & (sample_weight > 0.0f)) {
        const auto allocated =
            pool.allocate(static_cast<std::uint32_t>(CLOSURE_NONE_ID), weight);
        result.index = allocated.index;
        result.valid = allocated.valid;
        $if (allocated.valid) {
            pool.set_sample_weight(allocated.index, sample_weight);
        };
    };
    return result;
}

ClosurePool::Allocation bsdf_allocate_typed(
    ShaderData &shader_data, Expr<luisa::float3> input_weight,
    Expr<std::uint32_t> closure_type, Expr<luisa::float3> normal) noexcept {
    if (shader_data.closure == nullptr) {
        return {.index = 0u, .valid = false};
    }
    auto &pool = *shader_data.closure;
    const Float3 weight = max(input_weight, make_float3(0.0f));
    const Float sample_weight = abs(average(weight));
    const Bool survives_cutoff =
        (sample_weight >= CLOSURE_WEIGHT_CUTOFF) |
        ((shader_data.flag & shader_data_is_volume_shader_eval) != 0u);
    ClosurePool::Allocation result{.index = 0u, .valid = false};
    $if (survives_cutoff & (sample_weight > 0.0f)) {
        const auto allocated = pool.allocate(closure_type, weight);
        result.index = allocated.index;
        result.valid = allocated.valid;
        $if (allocated.valid) {
            pool.set_sample_weight_and_normal(allocated.index, sample_weight,
                                              normal);
        };
    };
    return result;
}

// Compute the dielectric part of the original layer attenuation without
// allocating a second reflection closure for the same mixed interface.
Float3 dielectric_interface_albedo(
    const KernelGlobals &kernel_globals, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, Expr<float> eta, Expr<float> roughness,
    Expr<bool> preserve_energy) noexcept {
    const MicrofacetParam param{
        .alpha_x = square(roughness), .alpha_y = square(roughness),
        .ior = eta, .energy_scale = 1.0f,
        .fresnel_type = static_cast<std::uint32_t>(MicrofacetFresnel::dielectric),
        .T = make_float3(0.0f)};
    Float3 result = make_float3(dielectric_reflection_albedo(
        kernel_globals, incoming, normal, param));
    $if (preserve_energy) {
        const auto f0 = f0_from_ior(eta);
        const auto t = clamp((fresnel_dielectric_fss(eta) - f0) / (1.0f - f0), 0.0f, 1.0f);
        result *= multi_ggx_reflection_energy(
            kernel_globals, incoming, normal, param, make_float3(lerp(f0, 1.0f, t))).darkening;
    };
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
                const auto energy = table_detail::cycles_table_2d(
                    kernel_globals, sqrt(alpha), mu,
                    UInt{cycles45_tables::ggx_e_offset}, 32u, 32u);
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
    using Usage = compiler::cycles_svm::ClosureUsage;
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
                    const auto real_f0 = f0_from_ior(eta);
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
                    const auto real_f0 = f0_from_ior(eta);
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
    const Bool emission_path = (path_state.flag & path_ray_emission) != 0u;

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
    using Usage = compiler::cycles_svm::ClosureUsage;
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
            .f0 = make_float3(f0_from_ior(ior)) * specular_tint,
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

// The two lobes sample the same GGX distribution. A sheet only returns
// the energy lost at a *dielectric* interface, not all of the energy
// missing from an ideal mirror. Split this return with the same window
// Fresnel factors as the single scatter. The reflected approximation
// reuses the GGX peak. The transmission approximation is a cosine lobe.
struct WindowEnergy {
    Float reflected_scale;
    Float transmitted_scatter;
};

[[nodiscard]] static WindowEnergy thin_glass_energy(
    const KernelGlobals &kernel_globals, Expr<float> mu, Expr<float> ior,
    Expr<float> alpha_x, Expr<float> alpha_y) noexcept {
    const auto roughness = sqrt(sqrt(0.5f * (square(alpha_x) + square(alpha_y))));
    const auto z = sqrt(abs((ior - 1.0f) / (ior + 1.0f)));
    const auto offset = select(UInt{cycles45_tables::ggx_glass_e_offset},
                               UInt{cycles45_tables::ggx_glass_inv_e_offset}, ior < 1.0f);
    const auto dielectric = table_detail::cycles_table_3d(
        kernel_globals, roughness, mu, z, offset, 16u, 16u, 16u);
    const auto mirror = table_detail::cycles_table_2d(
        kernel_globals, roughness, mu, UInt{cycles45_tables::ggx_e_offset}, 32u, 32u);
    const auto loss = max(0.0f, min(1.0f - mirror, 1.0f - dielectric));
    return {1.0f + loss / max(mirror, 1.0e-6f), loss};
}

void principled_thin_wall_setup(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    const PathState &path_state, Expr<luisa::float3> weight,
    Expr<luisa::float3> transmitted_weight, Expr<bool> open_pbr_sheet,
    Expr<bool> dielectric_energy, Expr<bool> cycles_energy,
    Expr<luisa::float3> normal, Expr<luisa::float3> tangent,
    Expr<float> alpha_x, Expr<float> alpha_y, Expr<float> ior, Expr<float> window_ior,
    Expr<bool> reflective_caustics, Expr<bool> refractive_caustics,
    Expr<luisa::float3> specular_tint, Expr<luisa::float3> reflectance_scale,
    Expr<luisa::float3> transmission_tint,
    Expr<float> thin_film_thickness, Expr<float> thin_film_ior) noexcept {
    const auto cosine = dot(normal, shader_data.wi);
    const auto cycles_window = [&] {
        return principled_thin_glass_fresnel(
            kernel_globals, cosine, ior, reflective_caustics, refractive_caustics,
            specular_tint, transmission_tint, thin_film_thickness, thin_film_ior);
    };
    const auto fresnel = [&] {
        if (!kernel_globals.closure_usage().has_principled(
                ClosureUsage::principled_open_pbr_layers)) {
            return cycles_window();
        }
        ThinGlassFresnel value{make_float3(0.0f), make_float3(0.0f)};
        $if(open_pbr_sheet & (thin_film_thickness <= table_detail::thin_film_thickness_cutoff)) {
            value = open_pbr_window_fresnel(abs(cosine), ior, window_ior,
                                            reflective_caustics, refractive_caustics,
                                            specular_tint, transmission_tint);
        }
        $else { value = cycles_window(); };
        return value;
    }();

    WindowEnergy energy{1.0f, 0.0f};
    const auto modes = kernel_globals.closure_usage().principled_mask &
                       ClosureUsage::principled_sheet_modes;
    const bool may_return_energy = (modes & ClosureUsage::principled_sheet_multi) != 0u;
    const bool may_use_cycles = modes == 0u || (modes & ClosureUsage::principled_sheet_cycles) != 0u;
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
                if (may_use_cycles) {
                    $if(cycles_energy) {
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
        const auto cycles_scale = sqrt(3.4f * max(ior - 1.0f, 0.0f) * square(ior - 0.5f) /
                                       (ior_squared * ior));
        // Each OpenPBR axis can exceed one even when the RMS is bounded.
        const auto transmitted_axis = [&](Expr<float> axis) {
            return select(clamp(axis * cycles_scale, 0.0f, 1.0f), axis, open_pbr_sheet);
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
                    if (may_use_cycles) {
                        $if(cycles_energy) {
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

void node_glass_bsdf(const KernelGlobals& kernel_globals, Cursor& cursor,
                     Stack& stack, Expr<std::uint32_t> input_type,
                     Expr<float> mix_weight, ShaderData& shader_data,
                     const PathState& path_state) noexcept {
  using Data = SVMNodeGlassBsdfData;
  const NodeDataView<Data> data{cursor};
  if (shader_data.closure == nullptr) {
    return;
  }
  const auto diffuse_visibility =
      (path_state.visibility & path_ray_visibility_diffuse) != 0u;
  const Bool reflective_caustics =
      kernel_globals.caustics_reflective() | !diffuse_visibility;
  const Bool refractive_caustics =
      kernel_globals.caustics_refractive() | !diffuse_visibility;

  $if(reflective_caustics | refractive_caustics) {
    const auto normal_offset =
        data.stack_offset<offsetof(Data, normal_offset)>();
    auto normal =
        stack_load_float3_default(stack, normal_offset, shader_data.N);
    normal =
        native_vector_math::safe_normalize_nonzero_or(normal, shader_data.N);
    const auto thin_film_thickness =
        data.load_float<offsetof(Data, thin_film_thickness)>(stack);
    const auto thin_film_ior =
        max(data.load_float<offsetof(Data, thin_film_ior)>(stack), 1.0e-5f);
    auto& pool = *shader_data.closure;
    const Float3 clamped_weight = max(make_float3(mix_weight), make_float3(0.0f));
    const Float initial_sample_weight = abs(average(clamped_weight));
    const Bool survives_cutoff =
        (initial_sample_weight >= CLOSURE_WEIGHT_CUTOFF) |
        ((shader_data.flag & shader_data_is_volume_shader_eval) != 0u);
    $if(survives_cutoff & (initial_sample_weight > 0.0f) & (pool.left() >= 2u)) {
      const auto output_type = select(
          UInt{
              static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID)},
          UInt{static_cast<std::uint32_t>(
              CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID)},
          input_type == static_cast<std::uint32_t>(
                            CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID));
      const auto allocated = pool.allocate(output_type, clamped_weight);
      const auto extra_allocated = pool.allocate_extra(allocated, 1u);
      $if(extra_allocated) {
        const auto original_ior =
            max(data.load_float<offsetof(Data, ior)>(stack), 1.0e-5f);
        const auto backfacing = (shader_data.flag & shader_data_backfacing) != 0u;
        const auto adjusted_ior =
            select(original_ior, 1.0f / original_ior, backfacing);
        const auto alpha = square(
            clamp(data.load_float<offsetof(Data, roughness)>(stack), 0.0f, 1.0f));
        const auto valid_normal =
            maybe_ensure_valid_specular_reflection(shader_data, normal);

        const auto color = data.load_float3<offsetof(Data, color)>(stack);
        // Apply independent tint *after* computing the dielectric Fresnel
        // split. A dark reflection cannot make the other lobe brighter.
        const auto tinted = [&]<std::size_t index>() -> Expr<luisa::float3> {
          if (!kernel_globals.closure_usage().has_fresnel(
                  compiler::cycles_svm::ClosureUsage::fresnel_split_glass_tint)) {
            return color;
          }
          const auto encoded = data.stack_offset<offsetof(Data, _pad) + index>();
          // Decode static addresses on the host. A DSL subtraction here
          // would turn a literal into an unsupported dynamic DirectJIT load.
          if (const auto slot = try_const_uint(encoded)) {
            if (*slot == 0u) { return color; }
            return color * stack_load_float3(stack, *slot - 1u);
          }
          const auto offset = (encoded - 1u) & 0xffu;
          return color * stack_load_float3_default(stack, offset, make_float3(1.0f));
        };
        const auto reflect = tinted.template operator()<Data::reflection_tint>();
        const auto transmit = tinted.template operator()<Data::transmission_tint>();
        FresnelGeneralizedSchlick fresnel{
            .thin_film = {.thickness = thin_film_thickness,
                          .ior =
                              select(thin_film_ior, thin_film_ior / original_ior,
                                     backfacing)},
            .reflection_tint =
                select(make_float3(0.0f), max(reflect, make_float3(0.0f)),
                       reflective_caustics),
            .transmission_tint =
                select(make_float3(0.0f), max(transmit, make_float3(0.0f)),
                       refractive_caustics),
            .f0 = clamp(make_float3(f0_from_ior(original_ior)), make_float3(0.0f),
                        make_float3(1.0f)),
            .f90 = make_float3(1.0f),
            .exponent = -original_ior};
        MicrofacetParam microfacet{.alpha_x = alpha,
                                   .alpha_y = alpha,
                                   .ior = adjusted_ior,
                                   .energy_scale = 1.0f,
                                   .fresnel_type = static_cast<std::uint32_t>(
                                       MicrofacetFresnel::generalized_schlick),
                                   .T = make_float3(0.0f)};

        pool.set_generalized_schlick(allocated.index, fresnel);

        const auto albedo = generalized_schlick_albedo(
            kernel_globals, shader_data.wi, valid_normal, microfacet, fresnel,
            true, true);
        pool.set_sample_weight_and_normal(
            allocated.index, initial_sample_weight * average(albedo),
            valid_normal);

        $if(input_type == static_cast<std::uint32_t>(
                              CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID)) {
          preserve_multi_ggx_glass_energy(kernel_globals, pool, allocated,
                                          shader_data.wi, valid_normal,
                                          microfacet, fresnel);
        };
        pool.set_microfacet_param(allocated.index, microfacet);

        UInt flags = shader_data_bsdf | shader_data_bsdf_has_transmission;
        $if((microfacet.alpha_x * microfacet.alpha_y) > 2.0e-10f) {
          flags |= shader_data_bsdf_has_eval;
        };
        shader_data.flag |= flags;
      };
    };
  };
}

void node_glossy_bsdf(const KernelGlobals& kernel_globals, Cursor& cursor,
                      Stack& stack, Expr<std::uint32_t> input_type,
                      Expr<float> mix_weight,
                      Expr<luisa::float3> closure_weight,
                      ShaderData& shader_data,
                      const PathState& path_state) noexcept {
  using Data = SVMNodeGlossyBsdfData;
  const NodeDataView<Data> data{cursor};
  if (shader_data.closure == nullptr) {
    return;
  }
  const auto diffuse_visibility =
      (path_state.visibility & path_ray_visibility_diffuse) != 0u;
  const Bool reflective_caustics =
      kernel_globals.caustics_reflective() | !diffuse_visibility;

  $if(reflective_caustics) {
    const auto normal_offset =
        data.stack_offset<offsetof(Data, normal_offset)>();
    auto normal =
        stack_load_float3_default(stack, normal_offset, shader_data.N);
    normal =
        native_vector_math::safe_normalize_nonzero_or(normal, shader_data.N);
    auto& pool = *shader_data.closure;
    const Float3 weight = max(closure_weight * mix_weight, make_float3(0.0f));
    const Float sample_weight = abs(average(weight));
    const Bool survives_cutoff =
        (sample_weight >= CLOSURE_WEIGHT_CUTOFF) |
        ((shader_data.flag & shader_data_is_volume_shader_eval) != 0u);
    $if(survives_cutoff & (sample_weight > 0.0f) & (pool.left() != 0u)) {
      const auto valid_normal =
          maybe_ensure_valid_specular_reflection(shader_data, normal);
      const auto alpha = square(
          clamp(data.load_float<offsetof(Data, roughness)>(stack), 0.0f, 1.0f));
      MicrofacetParam microfacet{
          .alpha_x = alpha,
          .alpha_y = alpha,
          .ior = 1.0f,
          .energy_scale = 1.0f,
          .fresnel_type = static_cast<std::uint32_t>(MicrofacetFresnel::none),
          .T = make_float3(0.0f)};
      if (kernel_globals.closure_usage().has_fresnel(
              compiler::cycles_svm::ClosureUsage::fresnel_anisotropic)) {
        const auto clamped_anisotropy = clamp(
            data.load_float<offsetof(Data, anisotropy)>(stack), -0.99f, 0.99f);
        const auto tangent_offset =
            data.stack_offset<offsetof(Data, tangent_offset)>();
        $if((tangent_offset != static_cast<std::uint32_t>(SVM_STACK_INVALID)) &
            (abs(clamped_anisotropy) > 1.0e-4f)) {
          microfacet.T = stack_load_float3(stack, tangent_offset);
          const auto rotation =
              data.load_float<offsetof(Data, rotation)>(stack);
          $if(rotation != 0.0f) {
            microfacet.T = rotate_around_axis(microfacet.T, valid_normal,
                                              rotation * two_pi);
          };
          $if(clamped_anisotropy < 0.0f) {
            microfacet.alpha_x = alpha / (1.0f + clamped_anisotropy);
            microfacet.alpha_y = alpha * (1.0f + clamped_anisotropy);
          }
          $else {
            microfacet.alpha_x = alpha * (1.0f - clamped_anisotropy);
            microfacet.alpha_y = alpha / (1.0f - clamped_anisotropy);
          };
        };
      }

      UInt output_type =
          static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_GGX_ID);
      Bool always_has_eval = false;
      $if(input_type ==
          static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_BECKMANN_ID)) {
        microfacet.alpha_x = clamp(microfacet.alpha_x, 0.0f, 1.0f);
        microfacet.alpha_y = clamp(microfacet.alpha_y, 0.0f, 1.0f);
        output_type =
            static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_BECKMANN_ID);
      }
      $elif(input_type ==
            static_cast<std::uint32_t>(CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID)) {
        microfacet.alpha_x = clamp(microfacet.alpha_x, 1.0e-4f, 1.0f);
        microfacet.alpha_y = clamp(microfacet.alpha_y, 1.0e-4f, 1.0f);
        output_type =
            static_cast<std::uint32_t>(CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID);
        always_has_eval = true;
      }
      $else {
        microfacet.alpha_x = clamp(microfacet.alpha_x, 0.0f, 1.0f);
        microfacet.alpha_y = clamp(microfacet.alpha_y, 0.0f, 1.0f);
      };

      const auto allocated = pool.allocate(output_type, weight);
      pool.set_sample_weight_and_normal(allocated.index, sample_weight,
                                        valid_normal);
      $if(input_type ==
          static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID)) {
        preserve_multi_ggx_reflection_energy(
            kernel_globals, pool, allocated, shader_data.wi, valid_normal,
            microfacet,
            max(data.load_float3<offsetof(Data, color)>(stack),
                make_float3(0.0f)));
      };
      pool.set_microfacet_param(allocated.index, microfacet);

      UInt flags = shader_data_bsdf;
      $if(always_has_eval |
          ((microfacet.alpha_x * microfacet.alpha_y) > 2.0e-10f)) {
        flags |= shader_data_bsdf_has_eval;
      };
      shader_data.flag |= flags;
    };
  };
}

void node_refraction_bsdf(const KernelGlobals& kernel_globals, Cursor& cursor,
                          Stack& stack, Expr<std::uint32_t> input_type,
                          Expr<float> mix_weight,
                          Expr<luisa::float3> closure_weight,
                          ShaderData& shader_data,
                          const PathState& path_state) noexcept {
  using Data = SVMNodeRefractionBsdfData;
  const NodeDataView<Data> data{cursor};
  if (shader_data.closure == nullptr) {
    return;
  }
  const auto diffuse_visibility =
      (path_state.visibility & path_ray_visibility_diffuse) != 0u;
  const Bool refractive_caustics =
      kernel_globals.caustics_refractive() | !diffuse_visibility;

  $if(refractive_caustics) {
    const auto normal_offset =
        data.stack_offset<offsetof(Data, normal_offset)>();
    auto normal =
        stack_load_float3_default(stack, normal_offset, shader_data.N);
    normal =
        native_vector_math::safe_normalize_nonzero_or(normal, shader_data.N);
    auto& pool = *shader_data.closure;
    const Float3 weight = max(closure_weight * mix_weight, make_float3(0.0f));
    const Float sample_weight = abs(average(weight));
    const Bool survives_cutoff =
        (sample_weight >= CLOSURE_WEIGHT_CUTOFF) |
        ((shader_data.flag & shader_data_is_volume_shader_eval) != 0u);
    $if(survives_cutoff & (sample_weight > 0.0f) & (pool.left() != 0u)) {
      const auto backfacing = (shader_data.flag & shader_data_backfacing) != 0u;
      const auto original_ior =
          max(data.load_float<offsetof(Data, ior)>(stack), 1.0e-5f);
      const auto adjusted_ior =
          select(original_ior, 1.0f / original_ior, backfacing);
      const auto alpha =
          clamp(square(data.load_float<offsetof(Data, roughness)>(stack)), 0.0f,
                1.0f);
      const auto beckmann =
          input_type == static_cast<std::uint32_t>(
                            CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID);
      const auto output_type =
          select(UInt{static_cast<std::uint32_t>(
                     CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID)},
                 UInt{static_cast<std::uint32_t>(
                     CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID)},
                 beckmann);
      const auto valid_normal =
          maybe_ensure_valid_specular_reflection(shader_data, normal);
      const MicrofacetParam microfacet{
          .alpha_x = alpha,
          .alpha_y = alpha,
          .ior = adjusted_ior,
          .energy_scale = 1.0f,
          .fresnel_type = static_cast<std::uint32_t>(MicrofacetFresnel::none),
          .T = make_float3(0.0f)};
      const auto allocated = pool.allocate(output_type, weight);
      pool.set_sample_weight_and_normal(allocated.index, sample_weight,
                                        valid_normal);
      pool.set_microfacet_param(allocated.index, microfacet);

      UInt flags = shader_data_bsdf | shader_data_bsdf_has_transmission;
      $if((microfacet.alpha_x * microfacet.alpha_y) > 2.0e-10f) {
        flags |= shader_data_bsdf_has_eval;
      };
      shader_data.flag |= flags;
    };
  };
}

void node_metallic_bsdf(const KernelGlobals& kernel_globals, Cursor& cursor,
                        Stack& stack, Expr<std::uint32_t> input_type,
                        Expr<float> mix_weight, ShaderData& shader_data,
                        const PathState& path_state) noexcept {
  using Data = SVMNodeMetallicBsdfData;
  const NodeDataView<Data> data{cursor};
  if (shader_data.closure == nullptr) {
    return;
  }
  const auto diffuse_visibility =
      (path_state.visibility & path_ray_visibility_diffuse) != 0u;
  const Bool reflective_caustics =
      kernel_globals.caustics_reflective() | !diffuse_visibility;

  $if(reflective_caustics) {
    auto& pool = *shader_data.closure;
    const auto allocated = bsdf_allocate(shader_data, make_float3(mix_weight));
    $if(allocated.valid) {
      const auto normal_offset =
          data.stack_offset<offsetof(Data, normal_offset)>();
      auto normal =
          stack_load_float3_default(stack, normal_offset, shader_data.N);
      normal =
          native_vector_math::safe_normalize_nonzero_or(normal, shader_data.N);
      const auto valid_normal =
          maybe_ensure_valid_specular_reflection(shader_data, normal);
      const auto saturated_anisotropy =
          clamp(data.load_float<offsetof(Data, anisotropy)>(stack), 0.0f, 1.0f);
      const auto alpha = square(
          clamp(data.load_float<offsetof(Data, roughness)>(stack), 0.0f, 1.0f));
      MicrofacetParam microfacet{
          .alpha_x = alpha,
          .alpha_y = alpha,
          .ior = 1.0f,
          .energy_scale = 1.0f,
          .fresnel_type = static_cast<std::uint32_t>(MicrofacetFresnel::none),
          .T = make_float3(0.0f)};
      const auto tangent_offset =
          data.stack_offset<offsetof(Data, tangent_offset)>();
      $if((saturated_anisotropy > 0.0f) &
          (tangent_offset != static_cast<std::uint32_t>(SVM_STACK_INVALID))) {
        microfacet.T = stack_load_float3(stack, tangent_offset);
        const auto aspect = sqrt(1.0f - saturated_anisotropy * 0.9f);
        microfacet.alpha_x /= aspect;
        microfacet.alpha_y *= aspect;
        const auto rotation = data.load_float<offsetof(Data, rotation)>(stack);
        $if(rotation != 0.0f) {
          // Cycles rotates the standalone Metallic tangent around
          // the authored N, not the bump-corrected BSDF normal.
          microfacet.T =
              rotate_around_axis(microfacet.T, normal, rotation * two_pi);
        };
      };

      microfacet.alpha_x = clamp(microfacet.alpha_x, 0.0f, 1.0f);
      microfacet.alpha_y = clamp(microfacet.alpha_y, 0.0f, 1.0f);
      const auto thin_film_thickness =
          data.load_float<offsetof(Data, thin_film_thickness)>(stack);
      const auto thin_film_ior =
          data.load_float<offsetof(Data, thin_film_ior)>(stack);
      const auto distribution = data.word<offsetof(Data, distribution)>();
      const auto beckmann =
          distribution ==
          static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_BECKMANN_ID);
      const auto output_type = select(
          UInt{static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_GGX_ID)},
          UInt{static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_BECKMANN_ID)},
          beckmann);
      pool.set_normal(allocated.index, valid_normal);
      pool.set_type(allocated.index, output_type);
      pool.set_microfacet_param(allocated.index, microfacet);

      // In Cycles the distribution setup precedes closure_alloc_extra.
      // Consequently these flags survive an extra-allocation rollback.
      UInt flags = shader_data_bsdf;
      $if((microfacet.alpha_x * microfacet.alpha_y) > 2.0e-10f) {
        flags |= shader_data_bsdf_has_eval;
      };
      shader_data.flag |= flags;

      const auto extra_allocated = pool.allocate_extra(allocated, 1u);
      $if(extra_allocated) {
        const FresnelThinFilm thin_film{
            .thickness = max(thin_film_thickness, 1.0e-5f),
            .ior = max(thin_film_ior, 1.0e-5f)};
        const auto preserve_energy =
            distribution ==
            static_cast<std::uint32_t>(CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID);
        const auto common = pool.common(allocated.index);
        $if(input_type ==
            static_cast<std::uint32_t>(CLOSURE_BSDF_PHYSICAL_CONDUCTOR)) {
          const FresnelConductor fresnel{
              .thin_film = thin_film,
              .ior = max(data.load_float3<offsetof(Data, base_ior)>(stack),
                         make_float3(0.0f)),
              .extinction =
                  max(data.load_float3<offsetof(Data, edge_tint_k)>(stack),
                      make_float3(0.0f))};
          microfacet.fresnel_type =
              static_cast<std::uint32_t>(MicrofacetFresnel::conductor);
          pool.set_fresnel_conductor(allocated.index, fresnel);
          const auto albedo = conductor_albedo(kernel_globals, shader_data.wi,
                                               valid_normal, fresnel);
          pool.set_sample_weight(allocated.index,
                                 common.sample_weight * average(albedo));
          $if(preserve_energy) {
            preserve_multi_ggx_reflection_energy(
                kernel_globals, pool, allocated, shader_data.wi, valid_normal,
                microfacet,
                fresnel_conductor_fss(fresnel.ior, fresnel.extinction));
          };
        }
        $else {
          const auto f0 =
              clamp(data.load_float3<offsetof(Data, base_ior)>(stack),
                    make_float3(0.0f), make_float3(1.0f));
          const auto tint =
              clamp(data.load_float3<offsetof(Data, edge_tint_k)>(stack),
                    make_float3(0.0f), make_float3(1.0f));
          Float3 b;
          $if(all(tint == make_float3(1.0f))) { b = make_float3(0.0f); }
          $else { b = fresnel_f82_tint_b(f0, tint); };
          const FresnelF82Tint fresnel{
              .thin_film = thin_film, .f0 = f0, .b = b};
          microfacet.fresnel_type =
              static_cast<std::uint32_t>(MicrofacetFresnel::f82_tint);
          pool.set_fresnel_f82_tint(allocated.index, fresnel);
          const auto albedo =
              f82_tint_albedo(kernel_globals, shader_data.wi, valid_normal,
                              microfacet, fresnel);
          pool.set_sample_weight(allocated.index,
                                 common.sample_weight * average(albedo));
          $if(preserve_energy) {
            preserve_multi_ggx_reflection_energy(
                kernel_globals, pool, allocated, shader_data.wi, valid_normal,
                microfacet, fresnel_f82_fss(fresnel.f0, fresnel.b));
          };
        };
        pool.set_microfacet_param(allocated.index, microfacet);
      };
    };
  };
}

}  // namespace psycles::luisa_backend::cycles_svm::detail
