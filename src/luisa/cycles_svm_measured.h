#pragma once

#include "cycles_svm_bsdf.h"
#include "../render/shaders/context/evaluation.h"

namespace psycles::luisa_backend::cycles_svm::detail {

struct MeasuredSpectralOutput {
    SampledSpectrum &value;
    const SpectrumInstance &spectrum;
    const SampledWavelengths &swl;
};

void node_measured(const KernelGlobals &globals, Cursor &cursor, Stack &stack,
                   luisa::compute::Expr<luisa::float3> weight,
                   luisa::compute::Expr<float> mix_weight, ShaderData &sd,
                   const PathState &path) noexcept;

[[nodiscard]] BsdfEvaluation
bsdf_measured_eval(const KernelGlobals &globals, const MeasuredClosure &closure,
                   luisa::compute::Expr<luisa::float3> wi,
                   luisa::compute::Expr<luisa::float3> wo,luisa::compute::Expr<bool> back,
                   const MeasuredSpectralOutput *output=nullptr) noexcept;

[[nodiscard]] BsdfSample
bsdf_measured_sample(const KernelGlobals &globals, const MeasuredClosure &closure,
                     luisa::compute::Expr<luisa::float3> ng,
                     luisa::compute::Expr<luisa::float3> wi,
                     luisa::compute::Expr<luisa::float2> random,luisa::compute::Expr<bool> back,
                     const MeasuredSpectralOutput *output=nullptr) noexcept;

} // namespace psycles::luisa_backend::cycles_svm::detail
