#pragma once

#include "../bsdf.h"

namespace psycles::render::bsdf {

struct MeasuredSpectralOutput {
    SampledSpectrum &value;
    const SpectrumInstance &spectrum;
    const SampledWavelengths &swl;
};

[[nodiscard]] BsdfEvaluation
bsdf_measured_eval(const shaders::KernelGlobals &globals, const shaders::MeasuredClosure &closure,
                   luisa::compute::Expr<luisa::float3> wi,
                   luisa::compute::Expr<luisa::float3> wo,luisa::compute::Expr<bool> back,
                   const MeasuredSpectralOutput *output=nullptr) noexcept;

[[nodiscard]] BsdfSample
bsdf_measured_sample(const shaders::KernelGlobals &globals, const shaders::MeasuredClosure &closure,
                     luisa::compute::Expr<luisa::float3> ng,
                     luisa::compute::Expr<luisa::float3> wi,
                     luisa::compute::Expr<luisa::float2> random,luisa::compute::Expr<bool> back,
                     const MeasuredSpectralOutput *output=nullptr) noexcept;

} // namespace psycles::render::bsdf
