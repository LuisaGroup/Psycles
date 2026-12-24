// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <psycles/core/render_memory.h>

namespace luisa::compute { class Device; }
namespace psycles::contract { struct IntegratorConfig; }

namespace psycles::luisa_backend {

enum class LuisaPathScheduler : std::uint8_t;

struct RenderMemoryRequest {
  luisa::compute::Device &device;
  const contract::IntegratorConfig &integrator;
  std::uint32_t pixels;
  LuisaPathScheduler scheduler{};
  // Zero samples describes a progressive session with unknown batches.
  // The kernel limit includes direct illumination, after scene conversion.
  std::uint32_t samples{};
  std::uint32_t max_bounces{UINT32_MAX};
};

// Optional host interface. A factory describes cold allocations, a live
// runner describes growth. Providers own only their buffers. The scheduler
// accounts for shared frames, queues and sort scratch independently.
class RenderMemoryProvider {
public:
  virtual ~RenderMemoryProvider() noexcept = default;
  // The scheduler asks the factory before reserving any shared frames.
  [[nodiscard]] virtual bool uses_wavefront_frames(
      const contract::IntegratorConfig &, LuisaPathScheduler) const noexcept {
    return true;
  }
  [[nodiscard]] virtual core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept = 0;
};

} // namespace psycles::luisa_backend
