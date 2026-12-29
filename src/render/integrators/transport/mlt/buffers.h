#pragma once

#include "batch.h"
#include "sampler.h"
#include "../../../schedule/memory/buffer_plan.h"
#include "../bidir/wavefront.h"

#include <psycles/platform/device_execution.h>
#include <psycles/render/schedule/memory/render_memory.h>

#include <type_traits>

namespace psycles::render::detail::mlt {

[[nodiscard]] inline Batch planned_batch(const RenderMemoryRequest &request) noexcept {
  return Batch::for_render(request.integrator, platform::execution_policy(request.device).is_scalar_cpu(),
                           request.pixels, request.samples, request.max_bounces);
}

struct CameraOnly {};

struct Connections {
  luisa::compute::Buffer<bidir::BidirVertexGpu> cam_verts;
  luisa::compute::Buffer<bidir::BidirVertexGpu> light_verts;
  luisa::compute::Buffer<luisa::uint> chain_depths;
};

// Path-local state and counts live in the scheduler. Only primary samples,
// chain state, bootstrap weights and reusable vertices persist here.
template<typename Chain, typename Paths>
struct Buffers {
  using ChainState = Chain;
  class MemoryProvider : public BoundedWavefrontProvider {
  public:
    [[nodiscard]] std::uint32_t wavefront_lane_limit(
        const scene::IntegratorConfig &config) const noexcept final {
      return Batch::staged_lane_limit(config);
    }
  };

  static constexpr bool paired = std::is_same_v<Paths, Connections>;
  bidir::BidirSplatFilm splat;
  luisa::compute::Buffer<float> boot_weights;
  luisa::compute::Buffer<bidir::PrimarySampleGpu> pss_buffer;
  luisa::compute::Buffer<Chain> chain_states;
  luisa::compute::Buffer<luisa::uint> chain_seeds;
  Paths paths;

  [[nodiscard]] static core::RenderMemoryPlan
  cold_plan(const RenderMemoryRequest &request) noexcept {
    return Buffers{}.plan(planned_batch(request));
  }

  [[nodiscard]] core::RenderMemoryPlan plan(Batch batch) const noexcept {
    core::RenderMemoryPlan result;
    visit(*this, batch, scheduler::MeasureBuffers{result});
    return result;
  }

  void reserve(luisa::compute::Device &device, Batch batch) {
    visit(*this, batch, scheduler::ReserveBuffers{device});
  }

private:
  template<typename Self, typename Request>
  static void visit(Self &self, Batch batch, Request request) {
    if (!batch.pixels) { return; }
    const std::size_t chains = batch.chains;
    const std::size_t depths = paired ? batch.depth + 1u : 1u;
    request(self.splat.buffer(), bidir::BidirSplatFilm::value_count(batch.pixels));
    request(self.boot_weights, depths * batch.bootstrap);
    request(self.pss_buffer, chains * bidir::kMaxPSSDims);
    request(self.chain_states, chains);
    request(self.chain_seeds, chains);
    if constexpr (paired) {
      auto &paths = self.paths;
      const auto vertices = batch.lanes() * std::size_t{std::min(batch.depth + 2u, bidir::kMaxSubpathVerts)};
      request(paths.cam_verts, vertices);
      request(paths.light_verts, vertices);
      request(paths.chain_depths, chains);
    }
  }
};

} // namespace psycles::render::detail::mlt
