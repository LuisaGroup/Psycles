/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "scattering_closure.h"
#include "fresnel.h"
#include <psycles/render/shaders/context/shader.h>
#include "microfacet_energy.h"

#include "microfacet_fresnel.h"
#include "microfacet_albedo.h"
#include "thin_film_fresnel.h"

#include <psycles/render/surfaces/bsdf_tables.h>
#include <psycles/render/shaders/closures/closure.h>
#include <psycles/platform/vector_math.h>

#include <luisa/dsl/sugar.h>

namespace psycles::render::surfaces {

using namespace luisa::compute;
using namespace compiler::svm;
namespace table_detail = ::psycles::render::detail;
namespace closure_type = ::psycles::render::shaders::closure;

namespace microfacet_energy {

using platform::vector_math::average;
using platform::vector_math::square;
using platform::vector_math::safe_sqrt;

[[nodiscard]] Float3 color_power(Expr<luisa::float3> value,
                                 Expr<float> exponent) noexcept {
    return make_float3(pow(value.x, exponent), pow(value.y, exponent),
                       pow(value.z, exponent));
}

using platform::vector_math::safe_divide;

struct GeneralizedSchlickEvaluation {
    Float3 reflectance;
    Float3 transmittance;
    Float cosine_transmitted;
};

[[nodiscard]] GeneralizedSchlickEvaluation
principled_generalized_schlick_fresnel(
    const shaders::KernelGlobals &kernel_globals, Expr<float> endpoint_ior,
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

[[nodiscard]] ThinGlassFresnel principled_thin_glass_fresnel(
    const shaders::KernelGlobals &kernel_globals, Expr<float> cosine_incoming,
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

[[nodiscard]] Float3 generalized_schlick_albedo(
    const shaders::KernelGlobals &kernel_globals, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, const shaders::MicrofacetParam &microfacet,
    const shaders::FresnelGeneralizedSchlick &fresnel, Expr<bool> eval_reflection,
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
    const shaders::KernelGlobals &kernel_globals, Expr<float> mu, Expr<float> table_roughness,
    Expr<luisa::float3> average_fresnel) noexcept {
    const auto energy = table_detail::cycles_table_2d(
        kernel_globals, table_roughness, mu,
        UInt{surfaces::bsdf_lut::ggx_e_offset}, 32u, 32u);
    const auto average_energy = table_detail::cycles_table_1d(
        kernel_globals, table_roughness,
        UInt{surfaces::bsdf_lut::ggx_eavg_offset}, 32u);
    return multi_ggx_energy_adjustment(energy, average_energy,
                                      average_fresnel);
}

[[nodiscard]] MultiGgxEnergyAdjustment multi_ggx_reflection_energy(
    const shaders::KernelGlobals &kernel_globals, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, const shaders::MicrofacetParam &microfacet,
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
    const shaders::KernelGlobals &kernel_globals, Expr<float> mu, Expr<float> table_roughness,
    Expr<float> ior) noexcept {
    Float lookup_ior = ior;
    UInt energy_offset = surfaces::bsdf_lut::ggx_glass_e_offset;
    UInt average_offset = surfaces::bsdf_lut::ggx_glass_eavg_offset;
    $if (lookup_ior < 1.0f) {
        lookup_ior = 1.0f / lookup_ior;
        energy_offset = surfaces::bsdf_lut::ggx_glass_inv_e_offset;
        average_offset = surfaces::bsdf_lut::ggx_glass_inv_eavg_offset;
    };
    const auto z = sqrt(abs((lookup_ior - 1.0f) / (lookup_ior + 1.0f)));
    const auto energy = table_detail::cycles_table_3d(
        kernel_globals, table_roughness, mu, z, energy_offset, 16u, 16u, 16u);
    return {energy, z, average_offset};
}

[[nodiscard]] MultiGgxEnergyAdjustment multi_ggx_glass_energy(
    const shaders::KernelGlobals &kernel_globals, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, const shaders::MicrofacetParam &microfacet,
    const shaders::FresnelGeneralizedSchlick &fresnel) noexcept {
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

    return multi_ggx_energy_adjustment(energy, average_energy, average_fresnel);
}

[[nodiscard]] WindowEnergy thin_glass_energy(
    const shaders::KernelGlobals &kernel_globals, Expr<float> mu, Expr<float> ior,
    Expr<float> alpha_x, Expr<float> alpha_y) noexcept {
    const auto roughness = sqrt(sqrt(0.5f * (square(alpha_x) + square(alpha_y))));
    const auto z = sqrt(abs((ior - 1.0f) / (ior + 1.0f)));
    const auto offset = select(UInt{surfaces::bsdf_lut::ggx_glass_e_offset},
                               UInt{surfaces::bsdf_lut::ggx_glass_inv_e_offset}, ior < 1.0f);
    const auto dielectric = table_detail::cycles_table_3d(
        kernel_globals, roughness, mu, z, offset, 16u, 16u, 16u);
    const auto mirror = table_detail::cycles_table_2d(
        kernel_globals, roughness, mu, UInt{surfaces::bsdf_lut::ggx_e_offset}, 32u, 32u);
    const auto loss = max(0.0f, min(1.0f - mirror, 1.0f - dielectric));
    return {1.0f + loss / max(mirror, 1.0e-6f), loss};
}

[[nodiscard]] Float dielectric_reflection_albedo(
    const shaders::KernelGlobals &kernel_globals, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, const shaders::MicrofacetParam &microfacet) noexcept {
    return table_detail::microfacet_dielectric_reflection_albedo(
        kernel_globals,
        Float3{incoming},
        Float3{normal},
        microfacet.alpha_x,
        microfacet.alpha_y,
        microfacet.ior);
}

[[nodiscard]] Float3 f82_tint_albedo(
    const shaders::KernelGlobals &kernel_globals, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, const shaders::MicrofacetParam &microfacet,
    const shaders::FresnelF82Tint &fresnel) noexcept {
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
    const shaders::KernelGlobals &kernel_globals, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, const shaders::FresnelConductor &fresnel) noexcept {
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

} // namespace microfacet_energy

using namespace microfacet_energy;

Float scattering_glass_energy_scale(const shaders::KernelGlobals &kg, Float mu, Float roughness,
                                    Float eta) noexcept {
    // A bare dielectric has unit transmission tint, hence Fms = 1.
    const auto energy = glass_directional_energy(kg, mu, roughness, eta).energy;
    return 1.f + (1.f - energy) / energy;
}

Float3 scattering_conductor_energy_scale(const shaders::KernelGlobals &kg, Float mu, Float roughness,
                                         Float3 n, Float3 k) noexcept {
    const auto adjustment = reflection_energy_at(kg, mu, roughness, fresnel_conductor_fss(n, k));
    // Cycles applies the two factors to the closure and BSDF separately.
    // A spectral interface must defer both until n and k are evaluated.
    return adjustment.energy_scale * adjustment.darkening;
}

Float3 bsdf_microfacet_estimate_albedo(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    Expr<luisa::float3> wi, Expr<bool> reflection,
    Expr<bool> transmission) noexcept {
    using Usage = compiler::svm::ClosureUsage;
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
                shaders::MicrofacetFresnel::generalized_schlick)) {
                const auto fresnel = closure.load_generalized_schlick();
                result = generalized_schlick_albedo(
                    kernel_globals, wi, closure.common.N, closure.param,
                    fresnel, reflection, transmission);
            };
        }
        if (usage.has_fresnel(Usage::fresnel_turquin_schlick)) {
            $case(static_cast<std::uint32_t>(
                shaders::MicrofacetFresnel::turquin_schlick)) {
                const auto fresnel = closure.load_generalized_schlick();
                result = generalized_schlick_albedo(
                    kernel_globals, wi, closure.common.N, closure.param,
                    fresnel, reflection, transmission);
            };
        }
        if (usage.has_fresnel(Usage::fresnel_dielectric)) {
            $case(static_cast<std::uint32_t>(shaders::MicrofacetFresnel::dielectric)) {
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
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetConductorClosure &closure, Expr<luisa::float3> wi,
    Expr<bool> reflection, Expr<bool> transmission) noexcept {
    const auto fresnel = microfacet_fresnel(
        kernel_globals, closure, dot(wi, closure.common.N));
    return fresnel.reflectance * select(0.0f, 1.0f, reflection) +
           fresnel.transmittance * select(0.0f, 1.0f, transmission);
}

Float3 bsdf_microfacet_estimate_albedo(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetF82TintClosure &closure, Expr<luisa::float3> wi,
    Expr<bool> reflection, Expr<bool>) noexcept {
    return f82_tint_albedo(kernel_globals, wi, closure.common.N,
                           closure.param, closure.f82_tint) *
           select(0.0f, 1.0f, reflection);
}

// Compute the dielectric part of the original layer attenuation without
// allocating a second reflection closure for the same mixed interface.
Float3 dielectric_interface_albedo(
    const shaders::KernelGlobals &kernel_globals, Expr<luisa::float3> incoming,
    Expr<luisa::float3> normal, Expr<float> eta, Expr<float> roughness,
    Expr<bool> preserve_energy) noexcept {
    const shaders::MicrofacetParam param{
        .alpha_x = square(roughness), .alpha_y = square(roughness),
        .ior = eta, .energy_scale = 1.0f,
        .fresnel_type = static_cast<std::uint32_t>(shaders::MicrofacetFresnel::dielectric),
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

} // namespace psycles::render::surfaces
