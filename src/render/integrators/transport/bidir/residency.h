#pragma once

#include "traversal.h"
#include "../../../schedule/coro/residency.h"
#include "../../../schedule/coro/scheduler_factory.h"
#include "../../../schedule/coro/subpath_mode.h"
#include "../../../schedule/coro/subpath_program.h"
#include "../../../schedule/memory/render_memory.h"
#include "../../../schedule/queues/command_batch.h"
#include "../../../schedule/transitions.h"

#include <luisa/coro/coro_scheduler.h>
#include <luisa/coro/schedulers/fused.h>
#include <luisa/dsl/coro_func.h>
#include <psycles/core/render_memory.h>
#include <psycles/platform/device_execution.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>

namespace psycles::render::detail::bidir {

enum class ResidencyDomain { rays_only, shading_only, rays_and_shading };

[[nodiscard]] inline scheduler::ReplayStages scene_replay_stages(
    const std::shared_ptr<SceneData> &scene,
    PathScheduler scheduler) noexcept {
  if (!scene ||
      platform::execution_policy(scene->device).is_scalar_cpu() ||
      !scheduler::uses_staged_subpath(scheduler)) {
    return {};
  }
  return {
      .textures = scene->virtual_texture_cache != nullptr &&
                  scene->virtual_texture_cache->has_virtual_images() &&
                  !scene->virtual_texture_cache->eager_fallback_active(),
      .geometry = scene->ooc_accel_cache != nullptr &&
                  scene->ooc_accel_cache->has_ooc_geometries(),
      .partitions = scene->ooc_instance_partition_cache != nullptr};
}

[[nodiscard]] inline scheduler::ReplayStages domain_replay_stages(
    const scheduler::ReplayStages &scene_stages,
    ResidencyDomain domain) noexcept {
  const bool uses_rays =
      domain == ResidencyDomain::rays_only ||
      domain == ResidencyDomain::rays_and_shading;
  const bool uses_shading =
      domain == ResidencyDomain::shading_only ||
      domain == ResidencyDomain::rays_and_shading;
  return {
      .textures = uses_shading && scene_stages.textures,
      .geometry = uses_rays && scene_stages.geometry,
      .partitions = uses_rays && scene_stages.partitions};
}

[[nodiscard]] constexpr scheduler::ReplayStages
intersect_domain_replay_stages(const scheduler::ReplayStages &current,
                               const scheduler::ReplayStages &bound,
                               ResidencyDomain domain) noexcept {
  return {
      .textures = (domain == ResidencyDomain::rays_only)
                      ? current.textures
                      : (current.textures && bound.textures),
      .geometry = (domain == ResidencyDomain::shading_only)
                      ? current.geometry
                      : (current.geometry && bound.geometry),
      .partitions = (domain == ResidencyDomain::shading_only)
                        ? current.partitions
                        : (current.partitions && bound.partitions)};
}

template<typename Program, typename Recorder>
[[nodiscard]] luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
quote_staged_subpath(
    const std::shared_ptr<SceneData> &scene,
    const PathKernelExecutorConfig &execution,
    Recorder &&recorder,
    std::initializer_list<const char *> refill = {path_transition::intersect_closest},
    scheduler::SubpathFrames frames = {}) {
  const auto replay = scene_replay_stages(scene, execution.scheduler);
  auto exec = execution;
  if (scheduler::uses_staged_subpath(execution.scheduler)) {
    exec.shader_option.name = "";
  }
  auto adapt = [&](PathCoroutineCutPolicy cuts) {
    if constexpr (std::is_invocable_v<Recorder &, PathCoroutineCutPolicy, scheduler::ReplayStages>) {
      return recorder(cuts, replay);
    } else if constexpr (std::is_invocable_v<Recorder &, PathCoroutineCutPolicy>) {
      return recorder(cuts);
    } else {
      return recorder;
    }
  };
  const bool any_filtered =
      (replay.textures && scene && scene->virtual_texture_cache &&
       scene->virtual_texture_cache->has_virtual_images() &&
       !scene->virtual_texture_cache->eager_fallback_active() &&
       scene->virtual_texture_cache->filtered_advance_enabled()) ||
      replay.geometry || replay.partitions;
  const bool any_blocking_async =
      replay.textures && scene && scene->virtual_texture_cache &&
      scene->virtual_texture_cache->async_worker_enabled();
  return Program::quote_memory(
      scene->device, adapt, exec, refill, frames, any_filtered, any_blocking_async);
}

template<typename Program, typename Recorder>
void compile_staged_subpath(
    Program &program,
    const std::shared_ptr<SceneData> &scene,
    const PathKernelExecutorConfig &execution,
    const char *label,
    Recorder &&recorder,
    std::initializer_list<const char *> refill = {path_transition::intersect_closest},
    scheduler::SubpathFrames frames = {}) {
  const auto replay = scene_replay_stages(scene, execution.scheduler);
  auto exec = execution;
  if (scheduler::uses_staged_subpath(execution.scheduler)) {
    exec.shader_option.name = "";
  }
  auto adapt = [&](PathCoroutineCutPolicy cuts) {
    if constexpr (std::is_invocable_v<Recorder &, PathCoroutineCutPolicy, scheduler::ReplayStages>) {
      return recorder(cuts, replay);
    } else if constexpr (std::is_invocable_v<Recorder &, PathCoroutineCutPolicy>) {
      return recorder(cuts);
    } else {
      return recorder;
    }
  };
  program.compile(scene->device, adapt, label, exec, refill, frames);
  if (replay.active()) {
    program.bind_residency(replay, *scene);
  }
}

template<typename... Args>
class ResidencyProgram1D {
  using Scalar = luisa::compute::Shader1D<Args...>;
  using Coro = luisa::compute::Coroutine<void(Args...)>;
  using Scheduler = luisa::compute::coro::CoroScheduler<Args...>;
  using Fused = luisa::compute::coro::FusedCoroScheduler<Args...>;
  std::unique_ptr<Scalar> _scalar;
  std::unique_ptr<Scheduler> _fused;
  std::uint32_t _capacity{0u};
  std::uint32_t _frame_bytes{0u};
  scheduler::ReplayStages _bound_residency{};

public:
  ResidencyProgram1D() = default;

  [[nodiscard]] explicit operator bool() const noexcept {
    return _scalar != nullptr || _fused != nullptr;
  }
  [[nodiscard]] bool uses_coro() const noexcept { return _fused != nullptr; }
  [[nodiscard]] bool uses_cut_runtime() const noexcept {
    return _fused != nullptr && static_cast<const Fused &>(*_fused).uses_cut_runtime();
  }
  [[nodiscard]] luisa::compute::coro::FusedCoroDispatchStats last_dispatch_stats() const noexcept {
    return _fused ? static_cast<const Fused &>(*_fused).last_dispatch_stats()
                  : luisa::compute::coro::FusedCoroDispatchStats{};
  }
  [[nodiscard]] luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
  device_memory_usage() const noexcept {
    return _fused ? _fused->device_memory_usage()
                  : luisa::compute::coro::CoroSchedulerDeviceMemoryUsage{};
  }
  [[nodiscard]] scheduler::ReplayStages bound_residency() const noexcept {
    return _bound_residency;
  }
  [[nodiscard]] bool replays_geometry() const noexcept { return _bound_residency.geometry; }
  [[nodiscard]] std::uint32_t capacity() const noexcept { return _capacity; }
  [[nodiscard]] std::uint32_t frame_bytes() const noexcept { return _frame_bytes; }
  [[nodiscard]] std::uint64_t live_frame_bytes() const noexcept {
    return device_memory_usage().resident_bytes();
  }

  template<typename Recorder>
  [[nodiscard]] static luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
  quote_memory(const std::shared_ptr<SceneData> &scene,
               const PathKernelExecutorConfig &execution,
               ResidencyDomain domain,
               std::uint32_t block_size,
               Recorder &&recorder,
               std::uint32_t max_frames = 65536u,
               std::optional<luisa::compute::ShaderOption> scalar_option = std::nullopt) {
    const auto scene_stages = scene_replay_stages(scene, execution.scheduler);
    const auto stages = domain_replay_stages(scene_stages, domain);
    if (!stages.active()) {
      return {};
    }
    const auto make_fn = [&]() {
      if constexpr (std::is_invocable_v<Recorder &, PathCoroutineCutPolicy, scheduler::ReplayStages>) {
        return recorder(PathCoroutineCutPolicy::none, stages);
      } else if constexpr (std::is_invocable_v<Recorder &, scheduler::ReplayStages>) {
        return recorder(stages);
      } else if constexpr (std::is_invocable_v<Recorder &, PathCoroutineCutPolicy>) {
        return recorder(PathCoroutineCutPolicy::none);
      } else {
        return recorder;
      }
    };
    const Coro program{make_fn()};
    scheduler::SchedulerFactoryConfig cfg{};
    cfg.kind = scheduler::SchedulerKind::fused;
    cfg.frame_capacity =
        std::min(std::max(1u, execution.wavefront_frame_capacity), max_frames);
    cfg.block_size = std::max(32u, (block_size / 32u) * 32u);
    cfg.shader_compile_threads =
        execution.tuning.shader_compile_threads != 0u
            ? execution.tuning.shader_compile_threads
            : std::clamp<std::uint32_t>(std::thread::hardware_concurrency(), 1u, 16u);
    cfg.shader_option = scalar_option.value_or(execution.shader_option);
    cfg.shader_option.name = "";
    return scheduler::quote_coro_scheduler_memory(
        scene->device, program, cfg, stages, *scene);
  }

  template<typename Recorder>
  void compile(const std::shared_ptr<SceneData> &scene,
               const PathKernelExecutorConfig &execution,
               ResidencyDomain domain,
               const char *label,
               std::uint32_t block_size,
               Recorder &&recorder,
               std::uint32_t max_frames = 65536u,
               std::optional<luisa::compute::ShaderOption> scalar_option = std::nullopt) {
    LUISA_ASSERT(!_scalar && !_fused,
                 "ResidencyProgram1D '{}' was already compiled.", label);
    const auto scene_stages = scene_replay_stages(scene, execution.scheduler);
    const auto stages = domain_replay_stages(scene_stages, domain);
    const auto make_fn = [&]() {
      if constexpr (std::is_invocable_v<Recorder &, PathCoroutineCutPolicy, scheduler::ReplayStages>) {
        return recorder(PathCoroutineCutPolicy::none, stages);
      } else if constexpr (std::is_invocable_v<Recorder &, scheduler::ReplayStages>) {
        return recorder(stages);
      } else if constexpr (std::is_invocable_v<Recorder &, PathCoroutineCutPolicy>) {
        return recorder(PathCoroutineCutPolicy::none);
      } else {
        return recorder;
      }
    };
    if (!stages.active()) {
      auto fn = make_fn();
      luisa::compute::Kernel1D k =
          [fn = std::move(fn), block_size](luisa::compute::Var<Args>... args) mutable noexcept {
            luisa::compute::set_block_size(block_size);
            fn(std::move(args)...);
          };
      k.function()->set_name(label);
      auto opt = scalar_option.value_or(execution.shader_option);
      _scalar = std::make_unique<Scalar>(scene->device.compile(k, opt));
      return;
    }

    // FusedCoroScheduler runs single-stage residency kernels straight in
    // registers and only spills frames when a lane actually hits an active
    // residency wait cut. Multi-bounce walks with PathCoroutineCutPolicy belong
    // on staged SubpathProgram instead.
    const Coro program{make_fn()};
    scheduler::SchedulerFactoryConfig cfg{};
    cfg.kind = scheduler::SchedulerKind::fused;
    cfg.frame_capacity =
        std::min(std::max(1u, execution.wavefront_frame_capacity), max_frames);
    cfg.block_size = std::max(32u, (block_size / 32u) * 32u);
    cfg.shader_compile_threads =
        execution.tuning.shader_compile_threads != 0u
            ? execution.tuning.shader_compile_threads
            : std::clamp<std::uint32_t>(std::thread::hardware_concurrency(), 1u, 16u);
    cfg.shader_option = scalar_option.value_or(execution.shader_option);
    cfg.shader_option.name = "";

    _fused = scheduler::make_coro_scheduler(scene->device, program, cfg);
    auto stream = scene->device.create_stream();
    scheduler::bind_scheduler_residency(
        *_fused, scheduler::SchedulerKind::fused, stream, stages, *scene);
    _fused->finalize();
    stream << luisa::compute::synchronize();
    _bound_residency = stages;
    const auto mem = _fused->device_memory_usage();
    if (uses_cut_runtime()) {
      _capacity = cfg.frame_capacity;
      _frame_bytes = static_cast<std::uint32_t>(program.frame().frame_type()->size());
    } else {
      _capacity = 0u;
      _frame_bytes = 0u;
    }
    LUISA_INFO("Psycles fused residency program '{}': cut_runtime={} frame_bytes={} capacity={} "
               "device_frames={} device_other={} dispatch_transient_peak={}.",
               label, uses_cut_runtime(), _frame_bytes, _capacity,
               mem.frame_bytes, mem.other_resident_bytes, mem.dispatch_transient_peak_bytes);
  }

  template<typename... Bound>
  void dispatch(luisa::compute::Stream &stream, std::uint32_t lanes, Bound &&...args) {
    if (lanes == 0u) { return; }
    if (_fused) {
      stream << (*_fused)(std::forward<Bound>(args)...).dispatch(lanes);
    } else if (_scalar) {
      stream << (*_scalar)(std::forward<Bound>(args)...).dispatch(lanes);
    }
  }

  template<typename Stream, typename List, typename... Bound>
  void dispatch(scheduler::CommandBatch<Stream, List> &batch,
                std::uint32_t lanes, Bound &&...args) {
    if (lanes == 0u) { return; }
    if (_fused) {
      batch.flush();
      batch.stream() << (*_fused)(std::forward<Bound>(args)...).dispatch(lanes);
    } else if (_scalar) {
      batch.push((*_scalar)(std::forward<Bound>(args)...).dispatch(lanes));
    }
  }
};

} // namespace psycles::render::detail::bidir
