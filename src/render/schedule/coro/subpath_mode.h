#pragma once

#include <psycles/platform/device_execution.h>
#include <psycles/render/schedule/path_scheduler.h>

namespace psycles::render::detail::scheduler {

enum class SubpathMode { scalar, queued, staged };

// An explicit wavefront remains available as an independent reference,
// including on scalar CPUs. A staged request on those CPUs stays serial.
[[nodiscard]] inline SubpathMode select_subpath_mode(
    const luisa::compute::Device &device, LuisaPathScheduler scheduler) noexcept {
  switch (scheduler) {
    case LuisaPathScheduler::megakernel:
    case LuisaPathScheduler::megakernel_per_sample:
      return SubpathMode::scalar;
    case LuisaPathScheduler::wavefront_staged:
      return platform::execution_policy(device).is_scalar_cpu() ? SubpathMode::scalar : SubpathMode::staged;
    default: return SubpathMode::queued;
  }
}

} // namespace psycles::render::detail::scheduler
