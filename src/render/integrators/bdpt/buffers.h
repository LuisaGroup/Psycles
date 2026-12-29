#pragma once

#include "state.h"
#include "../transport/bidir/depth.h"
#include "../../schedule/sample_waves.h"
#include "../../schedule/memory/buffer_plan.h"
#include "../../schedule/queues/subpath.h"

#include <algorithm>
#include <cstdint>

namespace psycles::render::detail::bdpt {

enum class Execution { scalar, queued, staged };

struct Shape {
  // Both walks share this logical wave. The scheduler may admit fewer
  // frames at once. Only full-raster pixel and sample IDs seed the path.
  static constexpr std::uint32_t lane_limit = 131072u;
  static constexpr std::uint32_t vertex_limit =
      std::min(bidir::subpath_depth(UINT32_MAX) + 2u, bidir::kMaxSubpathVerts);
  Execution execution;
  scheduler::SampleWaves waves;
  std::uint32_t depth;

  [[nodiscard]] static constexpr Shape for_render(
      Execution mode, std::uint32_t pixels, std::uint32_t samples,
      std::uint32_t bounces) noexcept {
    return {mode, {pixels, samples, lane_limit}, bidir::subpath_depth(bounces)};
  }
  [[nodiscard]] constexpr std::uint32_t max_vertices() const noexcept {
    return std::min(depth + 2u, vertex_limit);
  }
  [[nodiscard]] constexpr std::uint32_t shadows() const noexcept {
    return waves.capacity() * 8u;
  }
};

struct Buffers {
  luisa::compute::Buffer<float> cam_rgb;
  luisa::compute::Buffer<float> cam_transparency;
  luisa::compute::Buffer<float> splat_rgb;
  luisa::compute::Buffer<luisa::uint> counters;
  luisa::compute::Buffer<bidir::BidirVertexGpu> cam_verts;
  luisa::compute::Buffer<bidir::BidirVertexGpu> light_verts;
  luisa::compute::Buffer<luisa::uint> cam_counts;
  luisa::compute::Buffer<luisa::uint> light_counts;
  luisa::compute::Buffer<BdptWalkStateGpu> walk_states;
  scheduler::SubpathQueues<bidir::WfTraceRayGpu, bidir::WfTraceHitGpu> closest;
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
    request(self.cam_transparency, shape.waves.pixels);
    request(self.counters, 4u);
    request(self.cam_verts, vertices);
    request(self.light_verts, vertices);
    request(self.cam_counts, lanes);
    request(self.light_counts, lanes);
    request(self.walk_states, lanes);
    request(self.shadow_items, shape.shadows());
    if (shape.execution == Execution::queued) {
      scheduler::visit_subpath_queues(self.closest, lanes, request);
    }
  }
};

} // namespace psycles::render::detail::bdpt
