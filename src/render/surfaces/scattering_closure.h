// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "bsdf.h"

namespace psycles::render::surfaces {

// Directional Cycles Multi-GGX tables evaluated after wavelength lookup.
// No optional model may consume these unless directly requested by the material.
[[nodiscard]] luisa::compute::Float scattering_glass_energy_scale(
    const shaders::KernelGlobals &kg, luisa::compute::Float mu, luisa::compute::Float roughness,
    luisa::compute::Float eta) noexcept;
[[nodiscard]] luisa::compute::Float3 scattering_conductor_energy_scale(
    const shaders::KernelGlobals &kg, luisa::compute::Float mu, luisa::compute::Float roughness,
    luisa::compute::Float3 n, luisa::compute::Float3 k) noexcept;

// Only the isolated subsurface entry sampler omits the table provider.
[[nodiscard]] BsdfSample scattering_sample(
    const shaders::ShaderData &sd, const shaders::ShaderClosureCommon &common, const shaders::ScatteringParam &p,
    luisa::compute::Expr<luisa::float3> random, ClosureTypeMask types, BsdfTransport transport,
    const shaders::KernelGlobals *kg = nullptr) noexcept;
[[nodiscard]] BsdfEvaluation scattering_eval(
    const shaders::ShaderData &sd, const shaders::ShaderClosureCommon &common, const shaders::ScatteringParam &p,
    luisa::compute::Expr<luisa::float3> next, ClosureTypeMask types, BsdfTransport transport,
    const shaders::KernelGlobals &kg) noexcept;

// Evaluate the optical functions at the wavelength packet before BSDF
// sampling. BSDF values may far exceed one and are not reflectance colors.
void scattering_sample_spectral(BsdfSpectralSample &result,const shaders::KernelGlobals &kg,
    const shaders::ShaderData &sd,const shaders::ShaderClosureCommon &common,shaders::ScatteringParam p,
    luisa::compute::Expr<luisa::float3> random,const SpectrumInstance &spectrum,
    const SampledWavelengths &swl,ClosureTypeMask types,BsdfTransport transport) noexcept;
void scattering_eval_spectral(BsdfSpectralEvaluation &result,const shaders::KernelGlobals &kg,
    const shaders::ShaderData &sd,const shaders::ShaderClosureCommon &common,shaders::ScatteringParam p,
    luisa::compute::Expr<luisa::float3> next,const SpectrumInstance &spectrum,
    const SampledWavelengths &swl,ClosureTypeMask types,BsdfTransport transport) noexcept;

} // namespace psycles::render::surfaces
