// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <psycles/core/render_memory.h>

namespace luisa::compute { class Device; }
namespace psycles::contract { struct IntegratorConfig; }

namespace psycles::luisa_backend {

struct RenderMemoryRequest {
  luisa::compute::Device &device;
  const contract::IntegratorConfig &integrator;
  std::uint32_t pixels;
};

// Optional host interface. A factory describes cold allocations, a live
// runner describes growth. Providers own only their buffers. The scheduler
// accounts for shared frames, queues and sort scratch independently.
class RenderMemoryProvider {
public:
  virtual ~RenderMemoryProvider() noexcept = default;
  [[nodiscard]] virtual core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept = 0;
};

} // namespace psycles::luisa_backend
