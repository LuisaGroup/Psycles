/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/render/shaders/closures/parameters.h>
#include <psycles/render/spectra/value.h>

namespace psycles::render {
class SpectrumInstance;
} // namespace psycles::render

namespace psycles::render::shaders {
class KernelGlobals;
} // namespace psycles::render::shaders

namespace psycles::render::shaders::closure {

struct DielectricFresnel {
  luisa::compute::Float reflectance;
  luisa::compute::Float cosine_transmitted;
};

struct MicrofacetFresnelEvaluation {
  luisa::compute::Float3 reflectance;
  luisa::compute::Float3 transmittance;
  luisa::compute::Float cosine_transmitted;
};

struct MicrofacetFresnelSpectralEvaluation {
  SampledSpectrum reflectance;
  SampledSpectrum transmittance;
  SampledSpectrum cosine_transmitted;
};

[[nodiscard]] DielectricFresnel
fresnel_dielectric(luisa::compute::Expr<float> cosine_incoming,
                   luisa::compute::Expr<float> ior) noexcept;

[[nodiscard]] luisa::compute::Float3
fresnel_conductor(luisa::compute::Expr<float> cosine_incoming,
                  luisa::compute::Expr<luisa::float3> ior,
                  luisa::compute::Expr<luisa::float3> extinction) noexcept;

[[nodiscard]] luisa::compute::Float3
fresnel_f82(luisa::compute::Expr<float> cosine_incoming,
            luisa::compute::Expr<luisa::float3> f0,
            luisa::compute::Expr<luisa::float3> b) noexcept;

/* Exact Cycles 5.2.1 MicrofacetFresnel dispatch for each retained typed
 * payload. The C++ overload is the tagged-union projection; only
 * MicrofacetClosure retains the runtime NONE/DIELECTRIC/GENERALIZED_SCHLICK
 * discriminator used by SVM. */
[[nodiscard]] MicrofacetFresnelEvaluation
microfacet_fresnel(const shaders::KernelGlobals &kernel_globals,
                   const shaders::MicrofacetClosure &closure,
                   luisa::compute::Expr<float> cosine_incoming,
                   bool may_transmit = true) noexcept;

[[nodiscard]] MicrofacetFresnelEvaluation
microfacet_fresnel(const shaders::KernelGlobals &kernel_globals,
                   const shaders::MicrofacetConductorClosure &closure,
                   luisa::compute::Expr<float> cosine_incoming,
                   bool may_transmit = false) noexcept;

[[nodiscard]] MicrofacetFresnelEvaluation
microfacet_fresnel(const shaders::KernelGlobals &kernel_globals,
                   const shaders::MicrofacetF82TintClosure &closure,
                   luisa::compute::Expr<float> cosine_incoming,
                   bool may_transmit = false) noexcept;

[[nodiscard]] MicrofacetFresnelSpectralEvaluation
microfacet_fresnel_spectral(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    luisa::compute::Expr<float> cosine_incoming,
    const SampledSpectrum &eta_lambda,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    luisa::compute::Expr<bool> is_dispersive,
    bool may_transmit = true) noexcept;

} // namespace psycles::render::shaders::closure
