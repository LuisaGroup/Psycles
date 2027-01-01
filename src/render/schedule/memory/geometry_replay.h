#pragma once

#include "../coro/residency.h"
#include "../coro/subpath_mode.h"
#include "../executor.h"

#include <psycles/platform/device_execution.h>
#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/path_scheduler.h>

namespace psycles::render::detail {

// Installing the geometry replay extension and allowing eviction must
// agree. A staged dispatch by itself does not provide miss handling.
[[nodiscard]] constexpr bool supports_geometry_replay(
    PathScheduler scheduler, const IntegratorCapabilities &caps) noexcept {
  return (caps.uses_path_stage_partition || caps.supports_geometry_replay) &&
         (scheduler == PathScheduler::wavefront ||
          scheduler == PathScheduler::wavefront_staged);
}

[[nodiscard]] constexpr scheduler::ReplayStages intersect_replay_stages(
    scheduler::ReplayStages a, scheduler::ReplayStages b) noexcept {
  return {.textures = a.textures && b.textures,
          .geometry = a.geometry && b.geometry,
          .partitions = a.partitions && b.partitions};
}

class GeometryReplayRunner {
public:
  virtual ~GeometryReplayRunner() noexcept = default;
  [[nodiscard]] virtual scheduler::ReplayStages bound_replay_stages() const noexcept = 0;
};

class GeometryReplayFactory {
public:
  virtual ~GeometryReplayFactory() noexcept = default;
  [[nodiscard]] virtual bool will_bind_geometry_replay(
      const luisa::compute::Device &device,
      PathScheduler scheduler) const noexcept = 0;
};

[[nodiscard]] inline bool runner_replays_geometry(
    const CustomIntegratorRunner *runner) noexcept {
  const auto *replay = dynamic_cast<const GeometryReplayRunner *>(runner);
  return replay != nullptr && replay->bound_replay_stages().geometry;
}

[[nodiscard]] inline bool live_execution_replays_geometry(
    const CustomIntegratorRunner *custom_runner,
    const PathKernelExecutor &path_executor) noexcept {
  if (custom_runner && !runner_replays_geometry(custom_runner)) { return false; }
  return path_executor ? path_executor.bound_residency().geometry : custom_runner != nullptr;
}

[[nodiscard]] inline bool supports_upcoming_geometry_replay(
    const luisa::compute::Device &device,
    PathScheduler scheduler,
    const IntegratorInstance *integrator) noexcept {
  if (!integrator || platform::execution_policy(device).is_cpu()) {
    return false;
  }
  if (const auto *factory = dynamic_cast<const GeometryReplayFactory *>(integrator)) {
    return factory->will_bind_geometry_replay(device, scheduler);
  }
  return supports_geometry_replay(scheduler, integrator->capabilities());
}

} // namespace psycles::render::detail
