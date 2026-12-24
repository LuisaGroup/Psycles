#pragma once

#include "state.h"
#include "../../schedule/sample_waves.h"
#include "../../schedule/memory/buffer_plan.h"

#include <algorithm>
#include <cstdint>

namespace psycles::luisa_backend::detail::bdpt {

enum class Execution { scalar, queued, staged };

struct Shape {
  // The PCG stream uses the logical wave lane. Scheduler frame capacity
  // may be smaller, but must never change this partitioning.
  static constexpr std::uint32_t lane_limit = 131072u;
  Execution execution;
  scheduler::SampleWaves waves;
  std::uint32_t depth;

  [[nodiscard]] static constexpr Shape for_render(
      Execution mode, std::uint32_t pixels, std::uint32_t samples,
      std::uint32_t bounces) noexcept {
    return {mode, {pixels, samples, lane_limit}, std::clamp(bounces, 1u, 10u)};
  }
  [[nodiscard]] constexpr std::uint32_t max_vertices() const noexcept {
    return std::min(depth + 2u, bidir::kMaxSubpathVerts);
  }
  [[nodiscard]] constexpr std::uint32_t shadows() const noexcept {
    return waves.capacity() * 2u;
  }
};

struct Buffers {
  luisa::compute::Buffer<float> cam_rgb;
  luisa::compute::Buffer<float> splat_rgb;
  luisa::compute::Buffer<luisa::uint> counters;
  luisa::compute::Buffer<bidir::BidirVertexGpu> cam_verts;
  luisa::compute::Buffer<bidir::BidirVertexGpu> light_verts;
  luisa::compute::Buffer<luisa::uint> cam_counts;
  luisa::compute::Buffer<luisa::uint> light_counts;
  luisa::compute::Buffer<BdptWalkStateGpu> walk_states;
  luisa::compute::Buffer<luisa::uint> active_a;
  luisa::compute::Buffer<luisa::uint> active_b;
  luisa::compute::Buffer<bidir::WfTraceRayGpu> trace_rays;
  luisa::compute::Buffer<bidir::WfTraceHitGpu> trace_hits;
  luisa::compute::Buffer<bidir::WfShadowItemGpu> shadow_items;

  [[nodiscard]] core::RenderMemoryPlan plan(Shape shape) const noexcept {
    core::RenderMemoryPlan result;
    visit(*this, shape, scheduler::MeasureBuffers{result});
    return result;
  }

  void reserve(luisa::compute::Device &device, Shape shape) {
    visit(*this, shape, scheduler::ReserveBuffers{device});
  }

private:
  // The execution mode is immutable over a runner's lifetime. Only film,
  // lane and vertex counts can grow as later batches reuse this storage.
  template<typename Self, typename Request>
  static void visit(Self &self, Shape shape, Request request) {
    if (!shape.waves.pixels) { return; }
    const auto rgb = static_cast<std::size_t>(shape.waves.pixels) * 3u;
    request(self.splat_rgb, rgb);
    if (shape.execution == Execution::scalar) { return; }
    const auto lanes = shape.waves.capacity();
    const auto vertices = static_cast<std::size_t>(lanes) * shape.max_vertices();
    request(self.cam_rgb, rgb);
    request(self.counters, 4u);
    request(self.cam_verts, vertices);
    request(self.light_verts, vertices);
    request(self.cam_counts, lanes);
    request(self.light_counts, lanes);
    request(self.walk_states, lanes);
    request(self.shadow_items, shape.shadows());
    if (shape.execution == Execution::queued) {
      request(self.active_a, lanes);
      request(self.active_b, lanes);
      request(self.trace_rays, lanes);
      request(self.trace_hits, lanes);
    }
  }
};

} // namespace psycles::luisa_backend::detail::bdpt
