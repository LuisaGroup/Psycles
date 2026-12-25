#pragma once

#include "batch.h"
#include "sampler.h"
#include "../../../schedule/coro/subpath_mode.h"
#include "../../../schedule/memory/buffer_plan.h"
#include "../../../schedule/queues/subpath.h"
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
  luisa::compute::Buffer<float> boot_L;
  luisa::compute::Buffer<bidir::BidirVertexGpu> cam_verts;
  luisa::compute::Buffer<bidir::BidirVertexGpu> light_verts;
  luisa::compute::Buffer<luisa::uint> cam_counts;
  luisa::compute::Buffer<luisa::uint> light_counts;
  luisa::compute::Buffer<luisa::uint> chain_depths;
};

// Keep persistent primary samples and states separate from transient
// traversal queues. Independent walks reuse storage after the prior drain.
template<typename Walk, typename Chain, typename Paths>
struct Buffers {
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
  luisa::compute::Buffer<Walk> walk_states;
  luisa::compute::Buffer<float> prop_L;
  luisa::compute::Buffer<luisa::uint> counters;
  luisa::compute::Buffer<bidir::WfShadowItemGpu> shadow_items;
  scheduler::SubpathQueues<bidir::WfTraceRayGpu, bidir::WfTraceHitGpu> closest;
  Paths paths;

  [[nodiscard]] static core::RenderMemoryPlan
  cold_plan(const RenderMemoryRequest &request) noexcept {
    const auto mode = scheduler::select_subpath_mode(request.device, request.scheduler);
    return Buffers{}.plan(planned_batch(request), mode == scheduler::SubpathMode::queued);
  }

  [[nodiscard]] core::RenderMemoryPlan plan(Batch batch, bool queued) const noexcept {
    core::RenderMemoryPlan result;
    visit(*this, batch, queued, scheduler::MeasureBuffers{result});
    return result;
  }

  void reserve(luisa::compute::Device &device, Batch batch, bool queued, bool shader_cache) {
    visit(*this, batch, queued, scheduler::ReserveBuffers{device});
    splat.initialize(device, batch.pixels, shader_cache);
  }

private:
  template<typename Self, typename Request>
  static void visit(Self &self, Batch batch, bool queued, Request request) {
    if (!batch.pixels) { return; }
    const std::size_t lanes = batch.lanes();
    const std::size_t chains = batch.chains;
    const std::size_t depths = paired ? batch.depth + 1u : 1u;
    request(self.splat.buffer(), bidir::BidirSplatFilm::value_count(batch.pixels));
    request(self.boot_weights, depths * batch.bootstrap);
    request(self.pss_buffer, chains * bidir::kMaxPSSDims);
    request(self.chain_states, chains);
    request(self.chain_seeds, chains);
    request(self.walk_states, lanes);
    request(self.prop_L, (paired ? chains : lanes) * 3u);
    if constexpr (paired) {
      auto &paths = self.paths;
      const auto vertices = lanes * std::min(batch.depth + 2u, bidir::kMaxSubpathVerts);
      request(paths.cam_verts, vertices);
      request(paths.light_verts, vertices);
      request(paths.cam_counts, lanes);
      request(paths.light_counts, lanes);
      request(paths.chain_depths, chains);
      request(paths.boot_L, lanes * depths * 3u);
    }
    if (queued || paired) {
      // The paired connection phase drains shadows after both walks,
      // including when the walks themselves are recorded as coroutines.
      request(self.counters, 4u);
      request(self.shadow_items, lanes * (paired ? 2u : 1u));
    }
    if (queued) { scheduler::visit_subpath_queues(self.closest, batch.lanes(), request); }
  }
};

} // namespace psycles::render::detail::mlt
