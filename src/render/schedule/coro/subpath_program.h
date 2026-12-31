#pragma once

#include <psycles/platform/host_profiler.h>
#include "../memory/subpath_frames.h"
#include "../stage_policy.h"
#include "../subpath_policy.h"
#include "../transitions.h"
#include "../wavefront_config.h"
#include "frame_io.h"
#include "residency.h"
#include "scheduler_factory.h"
#include "subpath_mode.h"

#include <luisa/core/logging.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/luisa-compute.h>

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <utility>

namespace psycles::render::detail::scheduler {

// Refill is a scheduling preference. A named root cut may cease to exist
// after constant propagation (for example when no ray can continue).
// Inspect the recorded program only on a miss so that a misspelt name or
// a suspension in a child scope still fails configuration.
[[nodiscard]] inline bool recorded_root_cut(luisa::compute::Function source,
                                             luisa::string_view name) noexcept {
  using namespace luisa::compute;
  unsigned nested = 0u;
  bool recorded = false;
  traverse_expressions<false>(
      source.body(), [](auto) noexcept {},
      [&](const Statement *stmt) noexcept {
        if (stmt->tag() == Statement::Tag::SPAWN) { ++nested; }
        if (!nested && stmt->tag() == Statement::Tag::SUSPEND) {
          recorded |= static_cast<const SuspendStmt *>(stmt)->name() == name;
        }
      },
      [&](const Statement *stmt) noexcept {
        if (stmt->tag() == Statement::Tag::SPAWN) { --nested; }
      });
  return recorded;
}

[[nodiscard]] inline bool resolve_subpath_refill(const auto &program, auto &config,
                                                  const char *name) noexcept {
  const auto *node = program.graph().node_by_name(name, 0u);
  if (!node) { return recorded_root_cut(program.function(), name); }
  if (node->index == 0u || node->index >= program.subroutine_count()) { return false; }
  config.refill_continuations.emplace_back(name);
  return true;
}

// One recorder handles resident scalar walks, serial walks with residency
// cuts and staged walks. Admission and construction use the same typed
// configuration, including exactly the extension bindings for this scene.
template<typename... Args>
class SubpathProgram {
  using Scalar = luisa::compute::Shader1D<Args...>;
  using Types = SchedulerTypes<void(Args...)>;
  using Staged = typename Types::Wavefront;
  using Fused = typename Types::Fused;
  using Usage = luisa::compute::coro::CoroSchedulerDeviceMemoryUsage;
  std::unique_ptr<Scalar> _scalar;
  std::unique_ptr<typename Types::Base> _scheduler;
  std::uint32_t _subroutines{};
  std::uint32_t _frame_bytes{};
  std::uint32_t _capacity{};
  ReplayStages _bound_residency{};

  template<typename Recorder, typename Visit>
  static Usage with_plan(const luisa::compute::Device &device, Recorder &record,
                         const PathKernelExecutorConfig &execution, bool staged,
                         std::initializer_list<const char *> refill, SubpathFrames frames,
                         const ReplayBindings &bindings, const char *label, Visit visit) {
    const auto admit = [&]<typename Scheduler>(const typename Scheduler::Coro &program,
                                               typename Scheduler::Config config) {
      const auto configure = [&](std::uint32_t count) {
        config.thread_count = count;
        if constexpr (std::is_same_v<Scheduler, Staged>) {
          configure_staged_frames(config, execution);
          config.refill_threshold = std::min(config.refill_threshold, count);
        }
      };
      const auto count = frames.admit(config.thread_count, [&](std::uint32_t lanes) {
        configure(lanes);
        return quote_coro_scheduler_memory<Scheduler>(device, program, config, bindings).peak_bytes();
      });
      LUISA_ASSERT(count, "Cannot admit one '{}' lane within {} bytes.", label, frames.budget);
      configure(count);
      return visit.template operator()<Scheduler>(program, config);
    };
    if (!staged) {
      const typename Fused::Coro program{record(PathCoroutineCutPolicy::none)};
      auto config = fused_config(execution, staged_block_size(execution), ~0u, std::nullopt);
      return admit.template operator()<Fused>(program, config);
    }
    const auto block_size = staged_block_size(execution);
    LUISA_ASSERT(execution.wavefront_frame_capacity > 0u &&
                     valid_execution_block_size(block_size),
                 "Invalid frame capacity or block size for staged subpath '{}'.", label);
    const typename Staged::Coro program{record(PathCoroutineCutPolicy::staged)};
    typename Staged::Config config;
    configure_wavefront(config, execution, block_size);
    LUISA_ASSERT(refill.size() > 0u, "Missing subpath admission point for '{}'.", label);
    for (const auto *name : refill) {
      const bool valid = resolve_subpath_refill(program, config, name);
      LUISA_ASSERT(valid, "Staged subpath '{}' did not record root continuation '{}'.", label, name);
    }
    return admit.template operator()<Staged>(program, config);
  }

  template<typename Recorder, typename Bind>
  void prepare(luisa::compute::Device &device, Recorder &record, const char *label,
               const PathKernelExecutorConfig &execution, ReplayStages replay,
               std::initializer_list<const char *> refill, SubpathFrames frames,
               const ReplayBindings &bindings, Bind bind) {
    using namespace luisa::compute;
    LUISA_ASSERT(!_scalar && !_scheduler, "Subpath program was already compiled.");
    const bool staged = select_subpath_mode(device, execution.scheduler) == SubpathMode::staged;
    if (!staged && !replay.active()) {
      Kernel1D kernel = record(PathCoroutineCutPolicy::none);
      kernel.function()->set_name(label);
      _scalar = std::make_unique<Scalar>(device.compile(kernel, execution.shader_option));
      return;
    }
    LUISA_INFO("Psycles recording subpath '{}'...", label);
    with_plan(device, record, execution, staged, refill, frames, bindings, label,
              [&]<typename Scheduler>(const auto &program, const auto &config) {
      _frame_bytes = static_cast<std::uint32_t>(program.frame().frame_type()->size());
      _subroutines = static_cast<std::uint32_t>(program.subroutine_count());
      _capacity = config.thread_count;
      auto runtime = make_coro_scheduler<Scheduler>(device, program, config);
      if (replay.active()) {
        if (execution.on_before_register_extensions) { execution.on_before_register_extensions(); }
        bind(*runtime);
        _bound_residency = replay;
      }
      const auto live = runtime->device_memory_usage();
      LUISA_INFO("Psycles subpath '{}': subroutines={} frame_bytes={} capacity={} "
                 "staged={} scheduler_peak={} budget={}.",
                 label, _subroutines, _frame_bytes, _capacity, staged,
                 live.peak_bytes(), frames.budget);
      if (frames.capacity) {
        const auto quoted = quote_coro_scheduler_memory<Scheduler>(device, program, config, bindings);
        LUISA_ASSERT(quoted == live && live.peak_bytes() <= frames.budget,
                     "Subpath '{}' exceeded its bound scheduler reservation.", label);
      }
      if constexpr (std::is_same_v<Scheduler, Staged>) {
        if (execution.tuning.dump_coroutine_frame) {
          LUISA_INFO("Psycles subpath '{}' frame layout:\n{}", label, program.frame().dump());
          log_frame_io(label, program, *runtime);
        }
      }
      _scheduler = std::move(runtime);
      return live;
    });
  }

public:
  template<typename Scene, typename Recorder>
  [[nodiscard]] static Usage quote_memory(
      const Scene &scene, Recorder record, const PathKernelExecutorConfig &execution,
      ReplayStages replay,
      std::initializer_list<const char *> refill = {path_transition::intersect_closest},
      SubpathFrames frames = {}) {
    const auto &device = scene.device;
    const bool staged = select_subpath_mode(device, execution.scheduler) == SubpathMode::staged;
    if (!staged && !replay.active()) { return {}; }
    const auto bindings = replay.memory_bindings(scene);
    return with_plan(device, record, execution, staged, refill, frames, bindings, "memory quote",
                     [&]<typename Scheduler>(const auto &program, const auto &config) {
      return quote_coro_scheduler_memory<Scheduler>(device, program, config, bindings);
    });
  }

  template<typename Recorder>
  void compile(luisa::compute::Device &device, Recorder record, const char *label,
               const PathKernelExecutorConfig &execution,
               std::initializer_list<const char *> refill = {path_transition::intersect_closest},
               SubpathFrames frames = {}) {
    prepare(device, record, label, execution, {}, refill, frames, {}, [](auto &) {});
  }

  template<typename Scene, typename Recorder>
  void compile(Scene &scene, Recorder record, const char *label,
               const PathKernelExecutorConfig &execution, ReplayStages replay,
               std::initializer_list<const char *> refill, SubpathFrames frames = {}) {
    prepare(scene.device, record, label, execution, replay, refill, frames,
            replay.memory_bindings(scene), [&](auto &scheduler) {
      auto stream = scene.device.create_stream();
      replay.bind(scheduler, stream, scene);
      scheduler.finalize();
      stream << luisa::compute::synchronize();
    });
  }

  template<typename... Bound>
  void dispatch(luisa::compute::Stream &stream, std::uint32_t lanes, Bound &&...args) {
    if (lanes == 0u) { return; }
    [[maybe_unused]] auto zone = platform::host_profiler::zone(
        _scheduler ? "psycles.subpath.scheduled" : "psycles.subpath.scalar");
    if (_scheduler) {
      stream << (*_scheduler)(std::forward<Bound>(args)...).dispatch(lanes);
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
    return _scheduler ? _scheduler->device_memory_usage()
                   : luisa::compute::coro::CoroSchedulerDeviceMemoryUsage{};
  }
  [[nodiscard]] std::uint64_t live_frame_bytes() const noexcept {
    return device_memory_usage().resident_bytes();
  }
};

} // namespace psycles::render::detail::scheduler
