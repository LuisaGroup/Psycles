#pragma once

#include "state.h"
#include "../transport/bidir/depth.h"
#include "../../schedule/sample_waves.h"
#include "../../schedule/memory/buffer_plan.h"

#include <algorithm>
#include <cstdint>

namespace psycles::render::detail::bdpt {

struct Shape {
  // Both walks share this logical wave. The scheduler may admit fewer
  // frames at once. Only full-raster pixel and sample IDs seed the path.
  static constexpr std::uint32_t lane_limit = 131072u;
  static constexpr std::uint32_t vertex_limit =
      std::min(bidir::subpath_depth(UINT32_MAX) + 2u, bidir::kMaxSubpathVerts);
  scheduler::SampleWaves waves;
  std::uint32_t depth;

  [[nodiscard]] static constexpr Shape for_render(
      std::uint32_t pixels, std::uint32_t samples,
      std::uint32_t bounces, bool concurrent_planes) noexcept {
    return {scheduler::SampleWaves::for_paths(pixels, samples, lane_limit, concurrent_planes),
            bidir::subpath_depth(bounces)};
  }
  [[nodiscard]] constexpr std::uint32_t max_vertices() const noexcept {
    return std::min(depth + 2u, vertex_limit);
  }
};

struct Buffers {
  luisa::compute::Buffer<float> cam_rgb;
  luisa::compute::Buffer<float> cam_transparency;
  luisa::compute::Buffer<float> splat_rgb;
  luisa::compute::Buffer<bidir::BidirVertexGpu> cam_verts;
  luisa::compute::Buffer<bidir::BidirVertexGpu> light_verts;
  [[nodiscard]] core::RenderMemoryPlan plan(Shape shape) const noexcept {
    core::RenderMemoryPlan result;
    visit(*this, shape, scheduler::MeasureBuffers{result});
    return result;
  }

  void reserve(luisa::compute::Device &device, Shape shape) {
    visit(*this, shape, scheduler::ReserveBuffers{device});
  }

private:
  // Semantic vertices survive until both walks join and every connection
  // finishes. Temporary walk and segment state lives in scheduler frames.
  template<typename Self, typename Request>
  static void visit(Self &self, Shape shape, Request request) {
    if (!shape.waves.pixels) { return; }
    const auto rgb = static_cast<std::size_t>(shape.waves.pixels) * 3u;
    request(self.splat_rgb, rgb);
    const auto lanes = shape.waves.capacity();
    const auto vertices = static_cast<std::size_t>(lanes) * shape.max_vertices();
    request(self.cam_rgb, rgb);
    request(self.cam_transparency, shape.waves.pixels);
    request(self.cam_verts, vertices);
    request(self.light_verts, vertices);
  }
};

} // namespace psycles::render::detail::bdpt
