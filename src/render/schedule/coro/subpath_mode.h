#pragma once

#include <psycles/platform/device_execution.h>
#include <psycles/render/schedule/path_scheduler.h>

namespace psycles::render::detail::scheduler {

enum class SubpathMode { scalar, queued, staged };

// An explicit wavefront remains available as an independent reference,
// including on scalar CPUs. A staged request on those CPUs stays serial.
[[nodiscard]] inline SubpathMode select_subpath_mode(
    const luisa::compute::Device &device, PathScheduler scheduler) noexcept {
  switch (scheduler) {
    case PathScheduler::megakernel:
    case PathScheduler::megakernel_per_sample:
      return SubpathMode::scalar;
    case PathScheduler::wavefront_staged:
      return platform::execution_policy(device).is_scalar_cpu() ? SubpathMode::scalar : SubpathMode::staged;
    default: return SubpathMode::queued;
  }
}

[[nodiscard]] inline std::uint32_t staged_subpath_capacity(
    const luisa::compute::Device &device, PathScheduler scheduler,
    std::uint32_t capacity) noexcept {
  return select_subpath_mode(device, scheduler) == SubpathMode::staged ? capacity : 0u;
}

} // namespace psycles::render::detail::scheduler
