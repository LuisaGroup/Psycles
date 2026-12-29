#pragma once

#include "types.h"
#include "../../../schedule/coro/subpath_program.h"
#include "../bidir/residency.h"
#include "../bidir/surface.h"

namespace psycles::render::detail::nrc {

using TraceTrainShader = scheduler::SubpathProgram<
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
    const std::shared_ptr<SceneData> &scene, CameraProjection proj,
    const BidirLightMeta &light_meta, const PathKernelExecutorConfig &exec_cfg,
    const ShaderOption &option,
    bidir::BidirSurfaceContextOptions surf_opts = {});

} // namespace psycles::render::detail::nrc
