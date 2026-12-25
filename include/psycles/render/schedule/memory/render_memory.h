// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <psycles/core/render_memory.h>
#include <psycles/render/schedule/path_scheduler.h>

namespace luisa::compute { class Device; }
namespace psycles::scene { struct IntegratorConfig; }

namespace psycles::render {

struct RenderMemoryRequest {
  luisa::compute::Device &device;
  const scene::IntegratorConfig &integrator;
  std::uint32_t pixels;
  PathScheduler scheduler{};
  // Zero samples describes a progressive session with unknown batches.
  // The kernel limit includes direct illumination, after scene conversion.
  std::uint32_t samples{};
  std::uint32_t max_bounces{UINT32_MAX};
  // Unknown scene capabilities must reserve room for the larger layout.
  bool has_subsurface{true};
  std::uint32_t kernel_shader_count{};
};

// Optional host interface. A factory describes cold allocations, a live
// runner describes growth. Providers own only their buffers. The scheduler
// accounts for shared frames, queues and sort scratch independently.
class RenderMemoryProvider {
public:
  virtual ~RenderMemoryProvider() noexcept = default;
  // The scheduler asks the factory before reserving any shared frames.
  [[nodiscard]] virtual bool uses_wavefront_frames(
      const RenderMemoryRequest &) const noexcept {
    return true;
  }
  [[nodiscard]] virtual core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept = 0;
};

// Optional extension for factories whose Coro phases have a finite width.
// Report a positive upper bound over all phases, film extents and future
// sample batches for the configuration. The scheduler may use fewer slots.
class BoundedWavefrontProvider : public RenderMemoryProvider {
public:
  [[nodiscard]] virtual std::uint32_t wavefront_lane_limit(
      const scene::IntegratorConfig &config) const noexcept = 0;
};

} // namespace psycles::render
