/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "bsdf.h"

namespace psycles::render::shaders::bsdf {

[[nodiscard]] BsdfEvaluation bsdf_microfacet_ggx_eval(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfEvaluation bsdf_microfacet_ggx_eval(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetConductorClosure &closure,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfEvaluation bsdf_microfacet_ggx_eval(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetF82TintClosure &closure,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfSample bsdf_microfacet_ggx_sample(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> random) noexcept;

[[nodiscard]] BsdfSample bsdf_microfacet_ggx_sample(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetConductorClosure &closure,
    luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> random) noexcept;

[[nodiscard]] BsdfSample bsdf_microfacet_ggx_sample(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetF82TintClosure &closure,
    luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> random) noexcept;

[[nodiscard]] BsdfEvaluation bsdf_microfacet_beckmann_eval(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfEvaluation bsdf_microfacet_beckmann_eval(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetConductorClosure &closure,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfEvaluation bsdf_microfacet_beckmann_eval(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetF82TintClosure &closure,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfSample bsdf_microfacet_beckmann_sample(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> random) noexcept;

[[nodiscard]] BsdfSample bsdf_microfacet_beckmann_sample(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetConductorClosure &closure,
    luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> random) noexcept;

[[nodiscard]] BsdfSample bsdf_microfacet_beckmann_sample(
    const shaders::KernelGlobals &kernel_globals,
    const shaders::MicrofacetF82TintClosure &closure,
    luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> random) noexcept;

[[nodiscard]] BsdfEvaluation bsdf_thin_glass_transmission_eval(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfSample bsdf_thin_glass_transmission_sample(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> random) noexcept;

[[nodiscard]] BsdfSpectralEvaluation bsdf_microfacet_ggx_eval_spectral(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> wo,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    luisa::compute::Expr<float> dispersion_abbe) noexcept;

[[nodiscard]] BsdfSpectralSample bsdf_microfacet_ggx_sample_spectral(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> random,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    luisa::compute::Expr<float> dispersion_abbe) noexcept;

[[nodiscard]] BsdfSpectralEvaluation bsdf_microfacet_beckmann_eval_spectral(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> wo,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    luisa::compute::Expr<float> dispersion_abbe) noexcept;

[[nodiscard]] BsdfSpectralSample bsdf_microfacet_beckmann_sample_spectral(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> random,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    luisa::compute::Expr<float> dispersion_abbe) noexcept;

[[nodiscard]] BsdfSpectralEvaluation bsdf_thin_glass_transmission_eval_spectral(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> wo,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    luisa::compute::Expr<float> dispersion_abbe) noexcept;

[[nodiscard]] BsdfSpectralSample bsdf_thin_glass_transmission_sample_spectral(
    const shaders::KernelGlobals &kernel_globals, const shaders::MicrofacetClosure &closure,
    luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float3> random,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    luisa::compute::Expr<float> dispersion_abbe) noexcept;

} // namespace psycles::render::shaders::bsdf
