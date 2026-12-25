/* SPDX-FileCopyrightText: 2011-2024 Blender Foundation
 * SPDX-FileCopyrightText: 2023 Blender Authors
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/render/shaders/closures/parameters.h>

namespace psycles::render::shaders {
class KernelGlobals;
} // namespace psycles::render::shaders

namespace psycles::render::shaders::closure::microfacet_energy {

// Shared by layered surface setup and standalone microfacet nodes. The
// functions take resolved physical parameters, never stack or bytecode data.
struct MultiGgxEnergyAdjustment {
    luisa::compute::Float energy_scale;
    luisa::compute::Float3 darkening;
    luisa::compute::Bool applies_darkening;
};

[[nodiscard]] MultiGgxEnergyAdjustment multi_ggx_reflection_energy(
    const shaders::KernelGlobals &kernel_globals, luisa::compute::Expr<luisa::float3> incoming,
    luisa::compute::Expr<luisa::float3> normal, const shaders::MicrofacetParam &microfacet,
    luisa::compute::Expr<luisa::float3> average_fresnel) noexcept;

[[nodiscard]] MultiGgxEnergyAdjustment multi_ggx_glass_energy(
    const shaders::KernelGlobals &kernel_globals, luisa::compute::Expr<luisa::float3> incoming,
    luisa::compute::Expr<luisa::float3> normal, const shaders::MicrofacetParam &microfacet,
    const shaders::FresnelGeneralizedSchlick &fresnel) noexcept;

struct ThinGlassFresnel {
    luisa::compute::Float3 reflectance;
    luisa::compute::Float3 transmittance;
};

[[nodiscard]] ThinGlassFresnel principled_thin_glass_fresnel(
    const shaders::KernelGlobals &kernel_globals, luisa::compute::Expr<float> cosine_incoming,
    luisa::compute::Expr<float> ior, luisa::compute::Expr<bool> reflective_caustics,
    luisa::compute::Expr<bool> refractive_caustics,
    luisa::compute::Expr<luisa::float3> reflection_tint,
    luisa::compute::Expr<luisa::float3> transmission_tint,
    luisa::compute::Expr<float> thin_film_thickness,
    luisa::compute::Expr<float> thin_film_ior) noexcept;

[[nodiscard]] ThinGlassFresnel open_pbr_window_fresnel(
    luisa::compute::Expr<float> cosine, luisa::compute::Expr<float> interface_ior, luisa::compute::Expr<float> window_ior,
    luisa::compute::Expr<bool> reflect, luisa::compute::Expr<bool> transmit,
    luisa::compute::Expr<luisa::float3> specular, luisa::compute::Expr<luisa::float3> dye) noexcept;

// The two lobes sample the same GGX distribution. A sheet only returns
// the energy lost at a *dielectric* interface, not all of the energy
// missing from an ideal mirror. Split this return with the same window
// Fresnel factors as the single scatter. The reflected approximation
// reuses the GGX peak. The transmission approximation is a cosine lobe.
struct WindowEnergy {
    luisa::compute::Float reflected_scale;
    luisa::compute::Float transmitted_scatter;
};

[[nodiscard]] WindowEnergy thin_glass_energy(
    const shaders::KernelGlobals &kernel_globals, luisa::compute::Expr<float> mu, luisa::compute::Expr<float> ior,
    luisa::compute::Expr<float> alpha_x, luisa::compute::Expr<float> alpha_y) noexcept;

[[nodiscard]] luisa::compute::Float fresnel_dielectric_fss(luisa::compute::Expr<float> ior) noexcept;

[[nodiscard]] luisa::compute::Float dielectric_reflection_albedo(
    const shaders::KernelGlobals &kernel_globals, luisa::compute::Expr<luisa::float3> incoming,
    luisa::compute::Expr<luisa::float3> normal, const shaders::MicrofacetParam &microfacet) noexcept;

[[nodiscard]] luisa::compute::Float3 generalized_schlick_albedo(
    const shaders::KernelGlobals &kernel_globals, luisa::compute::Expr<luisa::float3> incoming,
    luisa::compute::Expr<luisa::float3> normal, const shaders::MicrofacetParam &microfacet,
    const shaders::FresnelGeneralizedSchlick &fresnel, luisa::compute::Expr<bool> eval_reflection,
    luisa::compute::Expr<bool> eval_transmission) noexcept;

[[nodiscard]] luisa::compute::Float3 f82_tint_albedo(
    const shaders::KernelGlobals &kernel_globals, luisa::compute::Expr<luisa::float3> incoming,
    luisa::compute::Expr<luisa::float3> normal, const shaders::MicrofacetParam &microfacet,
    const shaders::FresnelF82Tint &fresnel) noexcept;

[[nodiscard]] luisa::compute::Float3 conductor_albedo(
    const shaders::KernelGlobals &kernel_globals, luisa::compute::Expr<luisa::float3> incoming,
    luisa::compute::Expr<luisa::float3> normal, const shaders::FresnelConductor &fresnel) noexcept;

[[nodiscard]] luisa::compute::Float3 fresnel_conductor_fss(
    luisa::compute::Expr<luisa::float3> ior,
    luisa::compute::Expr<luisa::float3> extinction) noexcept;

[[nodiscard]] luisa::compute::Float3 fresnel_f82_fss(
    luisa::compute::Expr<luisa::float3> f0, luisa::compute::Expr<luisa::float3> b) noexcept;

[[nodiscard]] luisa::compute::Float3 fresnel_f82_tint_b(
    luisa::compute::Expr<luisa::float3> f0, luisa::compute::Expr<luisa::float3> tint) noexcept;

} // namespace psycles::render::shaders::closure::microfacet_energy

namespace psycles::render::shaders::closure {

// Directional Cycles Multi-GGX tables evaluated after wavelength lookup.
// No optional model may consume these unless directly requested by the material.
[[nodiscard]] luisa::compute::Float scattering_glass_energy_scale(
    const shaders::KernelGlobals &kg, luisa::compute::Float mu, luisa::compute::Float roughness,
    luisa::compute::Float eta) noexcept;
[[nodiscard]] luisa::compute::Float3 scattering_conductor_energy_scale(
    const shaders::KernelGlobals &kg, luisa::compute::Float mu, luisa::compute::Float roughness,
    luisa::compute::Float3 n, luisa::compute::Float3 k) noexcept;

/* Exact Cycles 5.2.1 bsdf_microfacet_estimate_albedo() projections for the
 * discriminated ClosurePool payload variants. The returned factor excludes
 * ShaderClosure::weight. */
[[nodiscard]] luisa::compute::Float3 bsdf_microfacet_estimate_albedo(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<bool> reflection,
    luisa::compute::Expr<bool> transmission) noexcept;

[[nodiscard]] luisa::compute::Float3 bsdf_microfacet_estimate_albedo(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetConductorClosure &closure,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<bool> reflection,
    luisa::compute::Expr<bool> transmission) noexcept;

[[nodiscard]] luisa::compute::Float3 bsdf_microfacet_estimate_albedo(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetF82TintClosure &closure,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<bool> reflection,
    luisa::compute::Expr<bool> transmission) noexcept;

[[nodiscard]] luisa::compute::Float3 dielectric_interface_albedo(
    const shaders::KernelGlobals &kernel_globals, luisa::compute::Expr<luisa::float3> incoming,
    luisa::compute::Expr<luisa::float3> normal, luisa::compute::Expr<float> eta,
    luisa::compute::Expr<float> roughness, luisa::compute::Expr<bool> preserve_energy) noexcept;

} // namespace psycles::render::shaders::closure
