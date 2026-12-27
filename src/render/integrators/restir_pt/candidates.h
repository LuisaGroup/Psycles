#pragma once

#include "../../schedule/coro/subpath_program.h"
#include "../../schedule/executor.h"
#include "../transport/bidir/residency.h"
#include "../transport/bidir/surface.h"
#include "../transport/bidir/wavefront.h"
#include "../transport/ris/types.h"

#include <luisa/runtime/shader.h>

#include <cstdint>
#include <memory>
#include <optional>

namespace psycles::render::detail {
struct BackgroundSamplingDistribution;
}

namespace psycles::render::detail::restir_pt {

using luisa::compute::Buffer;

// Only the initial walk shades a new candidate. Reuse works on its finalized
// reservoirs and never records these programs.
struct CandidateKernels {
  void compile(const std::shared_ptr<SceneData> &scene, scene::CameraProjection projection,
               bool is_cpu, bool has_non_lambertian,
               const PathKernelExecutorConfig &execution,
               std::shared_ptr<const BackgroundSamplingDistribution> background_sampling = {},
               bool use_light_tree = false,
               bidir::BidirSurfaceContextOptions surf_opts = {});

  std::optional<bidir::ResidencyProgram1D<
      Buffer<bidir::WfTraceRayGpu>, Buffer<bidir::WfTraceHitGpu>, Buffer<ris::RestirInitWalkGpu>,
      Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::float4>,
      Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::uint4>,
      Buffer<luisa::uint>, Buffer<luisa::float2>, Buffer<float>, Buffer<float>, Buffer<luisa::uint>,
      Buffer<ris::RestirShadowRayGpu>, Buffer<luisa::float4>, Buffer<ris::RestirDiGeomGpu>,
      Buffer<luisa::uint>, std::uint32_t,
      RenderKernelParameters, std::uint32_t, std::uint32_t, float>> primary;

  std::optional<luisa::compute::Shader1D<
      Buffer<ris::RestirInitWalkGpu>, Buffer<luisa::uint>, Buffer<bidir::WfTraceHitGpu>,
      Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::float4>,
      Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::uint4>,
      Buffer<luisa::uint>, Buffer<luisa::float2>, Buffer<float>, Buffer<float>,
      Buffer<luisa::float4>, Buffer<ris::RestirDiGeomGpu>,
      Buffer<luisa::float4>, Buffer<ris::RestirGiGeomGpu>, Buffer<float>, Buffer<luisa::uint>,
      Buffer<ris::RestirRcMetaGpu>, Buffer<luisa::uint>, Buffer<float>, Buffer<float>,
      Buffer<luisa::uint>,
      Buffer<ris::RestirShadowRayGpu>, Buffer<ris::RestirDeepNeePayloadGpu>,
      Buffer<ris::RestirShadowRayGpu>, Buffer<ris::RestirDeepNeePayloadGpu>,
      Buffer<ris::RestirShadowRayGpu>, Buffer<luisa::float4>, Buffer<ris::RestirDiGeomGpu>,
      Buffer<luisa::uint>,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
      RenderKernelParameters, std::uint32_t, std::uint32_t, std::uint32_t, float, float>>
      indirect;

  std::optional<scheduler::SubpathProgram<
      Buffer<ris::RestirInitWalkGpu>, Buffer<luisa::uint>,
      Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::float4>,
      Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::uint4>,
      Buffer<luisa::uint>, Buffer<luisa::float2>, Buffer<float>, Buffer<float>,
      Buffer<luisa::float4>, Buffer<ris::RestirDiGeomGpu>,
      Buffer<luisa::float4>, Buffer<ris::RestirGiGeomGpu>, Buffer<float>, Buffer<luisa::uint>,
      Buffer<ris::RestirRcMetaGpu>, Buffer<luisa::uint>, Buffer<float>, Buffer<float>,
      Buffer<ris::RestirShadowRayGpu>, Buffer<ris::RestirDeepNeePayloadGpu>,
      Buffer<ris::RestirShadowRayGpu>, Buffer<luisa::float4>, Buffer<ris::RestirDiGeomGpu>,
      Buffer<luisa::uint>,
      std::uint32_t, std::uint32_t, std::uint32_t,
      RenderKernelParameters, std::uint32_t, std::uint32_t, float, float>>
      program;
};

} // namespace psycles::render::detail::restir_pt
