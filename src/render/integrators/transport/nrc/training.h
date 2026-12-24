#pragma once

#include "types.h"

namespace psycles::luisa_backend::detail::nrc {

using TraceTrainShader = Shader1D<
    Buffer<NrcTrainVertexGpu>,
    Buffer<NrcTrainChainMetaGpu>,
    Buffer<NrcQueryRecordGpu>,
    Buffer<luisa::uint>,
    Buffer<float>,
    luisa::uint,
    RenderKernelParameters,
    BidirCameraParams,
    luisa::uint,
    luisa::uint,
    luisa::uint,
    luisa::uint,
    float,
    float>;

// Stratified suffix generation is independent of the camera estimator.
// Training targets and EMA publication are separate ordered dispatches.
[[nodiscard]] TraceTrainShader compile_training(
    const std::shared_ptr<LuisaSceneData> &scene, CameraProjection proj,
    const BidirLightMeta &light_meta, const ShaderOption &option);

} // namespace psycles::luisa_backend::detail::nrc
