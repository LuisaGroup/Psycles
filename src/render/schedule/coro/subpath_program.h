#pragma once

#include <psycles/platform/host_profiler.h>
#include "../memory/subpath_frames.h"
#include "../stage_policy.h"
#include "../subpath_policy.h"
#include "../transitions.h"
#include "../wavefront_config.h"
#include "frame_io.h"
#include "residency.h"
#include "subpath_mode.h"

#include <luisa/core/logging.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/luisa-compute.h>

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <utility>

namespace psycles::render::detail::scheduler {

// A logical lane runs the same recorder in both modes. The caller decides
// phase boundaries and retains all payload buffers until this stream drains.
// Bind any recorded residency extensions before dispatch. A program without
// replay stages requires resident inputs.
template<typename... Args>
class SubpathProgram {
  using Scalar = luisa::compute::Shader1D<Args...>;
  using Staged = luisa::compute::coro::WavefrontCoroScheduler<Args...>;
  std::unique_ptr<Scalar> _scalar;
  std::unique_ptr<Staged> _staged;
  std::uint32_t _subroutines{};
  std::uint32_t _frame_bytes{};
  std::uint32_t _capacity{};
  ReplayStages _bound_residency{};

public:
  template<typename Recorder>
  [[nodiscard]] static luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
  quote_memory(const luisa::compute::Device &device, Recorder record,
               const PathKernelExecutorConfig &execution,
               std::initializer_list<const char *> refill = {path_transition::intersect_closest},
               SubpathFrames frames = {},
               bool assume_filtered_advance = false,
               bool assume_side_blocking_async = false) {
    using namespace luisa::compute;
    if (select_subpath_mode(device, execution.scheduler) != SubpathMode::staged) {
      return {};
    }
    const typename Staged::Coro program{record(PathCoroutineCutPolicy::staged)};
    const auto block_size = staged_block_size(execution);
    coro::WavefrontCoroSchedulerConfig config;
    configure_wavefront(config, execution, block_size);
    const auto frame_bytes = static_cast<std::uint32_t>(program.frame().frame_type()->size());
    if (frames.capacity) {
      config.thread_count = std::min(config.thread_count, frames.admit(frame_bytes));
    }
    configure_staged_frames(config, execution);
    for (const auto *name : refill) {
      config.refill_continuations.emplace_back(name);
    }
    auto usage = Staged::quote_device_memory(
        device, program, config, assume_filtered_advance, assume_side_blocking_async);
    if (!assume_side_blocking_async) {
      usage.dispatch_transient_peak_bytes = 0ull;
    }
    return usage;
  }

  template<typename Recorder>
  void compile(luisa::compute::Device &device, Recorder record, const char *label,
               const PathKernelExecutorConfig &execution,
               std::initializer_list<const char *> refill = {path_transition::intersect_closest},
               SubpathFrames frames = {}) {
    using namespace luisa::compute;
    LUISA_ASSERT(!_scalar && !_staged, "Subpath program was already compiled.");
    if (select_subpath_mode(device, execution.scheduler) != SubpathMode::staged) {
      Kernel1D kernel = record(PathCoroutineCutPolicy::none);
      kernel.function()->set_name(label);
      _scalar = std::make_unique<Scalar>(device.compile(kernel, execution.shader_option));
      return;
    }
    LUISA_INFO("Psycles recording subpath '{}'...", label);
    const typename Staged::Coro program{record(PathCoroutineCutPolicy::staged)};
    const auto block_size = staged_block_size(execution);
    LUISA_ASSERT(execution.wavefront_frame_capacity > 0u &&
                     valid_execution_block_size(block_size),
                 "Invalid frame capacity or block size for staged subpath '{}'.", label);
    coro::WavefrontCoroSchedulerConfig config;
    configure_wavefront(config, execution, block_size);
    _frame_bytes = static_cast<std::uint32_t>(program.frame().frame_type()->size());
    if (frames.capacity) {
      config.thread_count = std::min(config.thread_count, frames.admit(_frame_bytes));
      LUISA_ASSERT(config.thread_count, "Subpath '{}' cannot admit one Coro frame.", label);
    }
    configure_staged_frames(config, execution);
    LUISA_ASSERT(refill.size() > 0u, "Missing subpath admission point for '{}'.", label);
    for (const auto *name : refill) {
      const auto *hit = program.graph().node_by_name(name);
      LUISA_ASSERT(hit && hit->index > 0u && hit->index < program.subroutine_count(),
                   "Staged subpath '{}' did not record continuation '{}'.", label, name);
      config.refill_continuations.emplace_back(name);
    }
    _subroutines = static_cast<std::uint32_t>(program.subroutine_count());
    _capacity = config.thread_count;
    LUISA_INFO("Psycles subpath '{}': subroutines={} frame_bytes={} capacity={} compact={}.",
               label, _subroutines, _frame_bytes, _capacity, config.frame_buffer_compaction);
    _staged = std::make_unique<Staged>(device, program, config);
    if (execution.tuning.dump_coroutine_frame) {
      LUISA_INFO("Psycles subpath '{}' frame layout:\n{}", label, program.frame().dump());
      log_frame_io(label, program.frame(), program.graph(), _staged->frame_io_plan());
    }
  }

  template<typename Stages, typename Scene>
  void bind_residency(const Stages &stages, Scene &scene) {
    if (!stages.active()) { return; }
    LUISA_ASSERT(_staged, "Residency extensions require staged traversal.");
    auto stream = scene.device.create_stream();
    stages.bind(*_staged, stream, scene);
    _staged->finalize();
    stream << luisa::compute::synchronize();
    _bound_residency = stages;
  }

  template<typename... Bound>
  void dispatch(luisa::compute::Stream &stream, std::uint32_t lanes, Bound &&...args) {
    if (lanes == 0u) { return; }
    [[maybe_unused]] auto zone = platform::host_profiler::zone(
        _staged ? "psycles.subpath.staged" : "psycles.subpath.scalar");
    if (_staged) {
      stream << (*_staged)(std::forward<Bound>(args)...).dispatch(lanes);
    } else {
      stream << (*_scalar)(std::forward<Bound>(args)...).dispatch(lanes);
    }
  }

  [[nodiscard]] std::uint32_t subroutine_count() const noexcept { return _subroutines; }
  [[nodiscard]] std::uint32_t frame_bytes() const noexcept { return _frame_bytes; }
  [[nodiscard]] std::uint32_t capacity() const noexcept { return _capacity; }
  [[nodiscard]] ReplayStages bound_residency() const noexcept { return _bound_residency; }
  [[nodiscard]] bool replays_geometry() const noexcept { return _bound_residency.geometry; }
  [[nodiscard]] luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
  device_memory_usage() const noexcept {
    return _staged ? _staged->device_memory_usage()
                   : luisa::compute::coro::CoroSchedulerDeviceMemoryUsage{};
  }
  [[nodiscard]] std::uint64_t live_frame_bytes() const noexcept {
    return device_memory_usage().resident_bytes();
  }
};

} // namespace psycles::render::detail::scheduler
