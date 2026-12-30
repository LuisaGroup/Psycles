#pragma once

#include "../../schedule/coro/subpath_program.h"
#include "../../schedule/executor.h"
#include "../transport/bidir/residency.h"
#include "../transport/bidir/surface.h"
#include "../transport/bidir/traversal.h"
#include "../transport/ris/types.h"

#include <cstdint>
#include <memory>

namespace psycles::render::detail {
struct BackgroundSamplingDistribution;
}

namespace psycles::render::detail::restir_pt {

using luisa::compute::Buffer;

// Only the initial walk shades a new candidate. Reuse works on its finalized
// reservoirs after the walk and all of its visibility tasks complete.
struct CandidateKernels {
  void compile(const std::shared_ptr<SceneData> &scene, scene::CameraProjection projection,
               bool is_cpu, bool has_non_lambertian,
               const PathKernelExecutorConfig &execution,
               std::shared_ptr<const BackgroundSamplingDistribution> background_sampling = {},
               bool use_light_tree = false,
               bidir::BidirSurfaceContextOptions surf_opts = {});

  scheduler::SubpathProgram<
      Buffer<luisa::float4>, Buffer<ris::RestirPrefixGpu>, Buffer<luisa::float4>,
      Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::uint4>,
      Buffer<luisa::uint>, Buffer<luisa::float2>, Buffer<float>, Buffer<float>,
      Buffer<luisa::float4>, Buffer<ris::RestirDiGeomGpu>,
      Buffer<luisa::float4>, Buffer<ris::RestirGiGeomGpu>, Buffer<float>, Buffer<luisa::uint>,
      Buffer<ris::RestirRcMetaGpu>, Buffer<luisa::uint>, Buffer<float>, Buffer<float>,
      Buffer<luisa::float4>, Buffer<ris::RestirDiGeomGpu>, Buffer<ris::RestirX2NeeGpu>,
      Buffer<float>, std::uint32_t, bidir::BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t,
      RenderKernelParameters, std::uint32_t, std::uint32_t, luisa::float2, float, float> program;
};

} // namespace psycles::render::detail::restir_pt
