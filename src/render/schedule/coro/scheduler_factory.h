// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "residency.h"
#include "../executor.h"
#include "residency_contract.h"

#include <luisa/core/logging.h>
#include <luisa/coro/coro_scheduler.h>
#include <luisa/coro/schedulers/fused.h>
#include <luisa/coro/schedulers/graph_wavefront.h>
#include <luisa/coro/schedulers/persistent_threads.h>
#include <luisa/coro/schedulers/state_machine.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <thread>
#include <string>
#include <type_traits>
#include <vector>

namespace psycles::render::detail::scheduler {

template <typename Signature> struct SchedulerTypes;

template <typename... Args> struct SchedulerTypes<void(Args...)> {
  using Base = luisa::compute::coro::CoroScheduler<Args...>;
  using Fused = luisa::compute::coro::FusedCoroScheduler<Args...>;
  using Wavefront = luisa::compute::coro::WavefrontCoroScheduler<Args...>;
  using GraphWavefront = luisa::compute::coro::GraphWavefrontCoroScheduler<Args...>;
  using Persistent = luisa::compute::coro::PersistentThreadsCoroScheduler<Args...>;
  using StateMachine = luisa::compute::coro::StateMachineCoroScheduler<Args...>;
};

enum class SchedulerKind : std::uint8_t {
  state_machine = 0u,
  persistent_threads = 1u,
  fused = 2u,
  wavefront = 3u,
  graph_wavefront = 4u,
};

[[nodiscard]] constexpr const char *scheduler_kind_name(SchedulerKind kind) noexcept {
  switch (kind) {
    case SchedulerKind::state_machine: return "state_machine";
    case SchedulerKind::persistent_threads: return "persistent_threads";
    case SchedulerKind::fused: return "fused";
    case SchedulerKind::wavefront: return "wavefront";
    case SchedulerKind::graph_wavefront: return "graph_wavefront";
  }
  return "unknown";
}

struct SchedulerFactoryConfig {
  SchedulerKind kind{SchedulerKind::fused};
  std::uint32_t frame_capacity{65536u};
  std::uint32_t child_frame_capacity{0u};
  std::uint32_t block_size{256u};
  std::uint32_t persistent_thread_count{0u};
  bool global_memory_soa{true};
  bool frame_buffer_compaction{true};
  bool largest_continuation_first{true};
  bool incremental_continuation_counts{true};
  bool fused_continuation_counts{true};
  std::uint32_t shader_compile_threads{1u};
  bool report_stats{false};
  std::vector<std::string> refill_continuations{};
  std::vector<std::string> collect_continuations{};
  luisa::compute::ShaderOption shader_option{};
};

[[nodiscard]] inline luisa::compute::coro::FusedCoroSchedulerConfig fused_config(
    const PathKernelExecutorConfig &execution, std::uint32_t block_size, std::uint32_t max_frames,
    const std::optional<luisa::compute::ShaderOption> &scalar_option) {
  luisa::compute::coro::FusedCoroSchedulerConfig cfg{};
  cfg.thread_count = std::max(1u, std::min(execution.wavefront_frame_capacity, max_frames));
  cfg.execution_block_size = std::max(32u, (block_size / 32u) * 32u);
  cfg.block_size = luisa::make_uint3(cfg.execution_block_size, 1u, 1u);
  cfg.shader_compile_threads =
      execution.tuning.shader_compile_threads != 0u
          ? execution.tuning.shader_compile_threads
          : std::clamp<std::uint32_t>(std::thread::hardware_concurrency(), 1u, 16u);
  cfg.shader_option = scalar_option.value_or(execution.shader_option);
  cfg.shader_option.name = "";
  return cfg;
}

// Typed callers keep the full native configuration, including sort and
// admission policy. The dynamic entry point below uses the same creation and
// memory paths, and erases the type only after the scheduler is constructed.
template<typename Scheduler>
[[nodiscard]] std::unique_ptr<Scheduler> make_coro_scheduler(
    luisa::compute::Device &device, const typename Scheduler::Coro &program,
    const typename Scheduler::Config &config) {
  validate_request_sites(program.graph());
  return std::make_unique<Scheduler>(device, program, config);
}

template<typename Scheduler>
[[nodiscard]] luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
quote_coro_scheduler_memory(const luisa::compute::Device &device,
                            const typename Scheduler::Coro &program,
                            const typename Scheduler::Config &config,
                            const ReplayBindings &replay = {}) noexcept {
  namespace coro = luisa::compute::coro;
  validate_request_sites(program.graph());
  using Config = typename Scheduler::Config;
  if constexpr (std::is_same_v<Config, coro::FusedCoroSchedulerConfig>) {
    return Scheduler::quote_device_memory(program, config, replay.view());
  } else if constexpr (std::is_same_v<Config, coro::WavefrontCoroSchedulerConfig>) {
    return Scheduler::quote_device_memory(device, program, config, replay.view());
  } else if constexpr (std::is_same_v<Config, coro::GraphWavefrontCoroSchedulerConfig>) {
    return Scheduler::quote_device_memory(device, program, config);
  } else {
    return Scheduler::quote_device_memory(program, config);
  }
}

// Choose a capacity from complete scheduler plans. A child domain, sort
// scratch or an async ticket can change the footprint in discrete steps.
struct WavefrontPoolPlan {
  std::uint32_t capacity;
  luisa::compute::coro::CoroSchedulerDeviceMemoryUsage memory;
};

template<typename Quote>
[[nodiscard]] WavefrontPoolPlan plan_wavefront_pool(
    std::uint32_t requested, std::uint32_t minimum,
    std::uint64_t available, Quote &&quote) noexcept {
  LUISA_ASSERT(requested != 0u && minimum != 0u);
  auto result = WavefrontPoolPlan{requested, quote(requested)};
  if (result.memory.peak_bytes() <= available || requested <= minimum) {
    return result;
  }
  // Keep the user-selected upper bound and the planner's minimum. The
  // device can still report pressure at the minimum, which the caller
  // must surface instead of treating it as a successful budget fit.
  result = {minimum, quote(minimum)};
  if (result.memory.peak_bytes() > available) { return result; }
  auto high = requested;
  while (high - result.capacity > 1u) {
    const auto next = result.capacity + (high - result.capacity) / 2u;
    const auto memory = quote(next);
    if (memory.peak_bytes() <= available) {
      result = {next, memory};
    } else {
      high = next;
    }
  }
  return result;
}

// Materialize the same configuration for the cold quote and the live object.
template<typename... Args, typename Visit>
decltype(auto) with_scheduler_config(const SchedulerFactoryConfig &cfg, Visit visit) {
  namespace coro = luisa::compute::coro;
  const std::uint32_t block = std::max(32u, (cfg.block_size / 32u) * 32u);
  const std::uint32_t cap = std::max(1u, cfg.frame_capacity);
  switch (cfg.kind) {
    case SchedulerKind::state_machine: {
      coro::StateMachineCoroSchedulerConfig sc;
      sc.block_size = luisa::make_uint3(block, 1u, 1u);
      sc.shader_option = cfg.shader_option;
      return visit.template operator()<typename SchedulerTypes<void(Args...)>::StateMachine>(sc);
    }
    case SchedulerKind::persistent_threads: {
      coro::PersistentThreadsCoroSchedulerConfig pc;
      pc.thread_count = cfg.persistent_thread_count != 0u ? cfg.persistent_thread_count : cap;
      pc.block_size = block;
      pc.shader_option = cfg.shader_option;
      return visit.template operator()<typename SchedulerTypes<void(Args...)>::Persistent>(pc);
    }
    case SchedulerKind::fused: {
      coro::FusedCoroSchedulerConfig fc;
      fc.thread_count = cap;
      fc.child_frame_capacity = cfg.child_frame_capacity;
      fc.block_size = luisa::make_uint3(block, 1u, 1u);
      fc.execution_block_size = block;
      fc.global_memory_soa = cfg.global_memory_soa;
      fc.shader_compile_threads = std::max(1u, cfg.shader_compile_threads);
      fc.report_stats = cfg.report_stats;
      fc.shader_option = cfg.shader_option;
      return visit.template operator()<typename SchedulerTypes<void(Args...)>::Fused>(fc);
    }
    case SchedulerKind::wavefront: {
      coro::WavefrontCoroSchedulerConfig wc;
      wc.thread_count = cap;
      wc.child_frame_capacity = cfg.child_frame_capacity;
      wc.global_memory_soa = cfg.global_memory_soa;
      wc.frame_buffer_compaction = cfg.frame_buffer_compaction;
      wc.largest_continuation_first = cfg.largest_continuation_first;
      wc.incremental_continuation_counts =
          cfg.largest_continuation_first && cfg.incremental_continuation_counts;
      wc.fused_continuation_counts =
          wc.incremental_continuation_counts && cfg.fused_continuation_counts;
      wc.execution_block_size = block;
      wc.shader_compile_threads = std::max(1u, cfg.shader_compile_threads);
      wc.report_stats = cfg.report_stats;
      wc.shader_option = cfg.shader_option;
      for (const auto &name : cfg.refill_continuations) {
        wc.refill_continuations.emplace_back(name);
      }
      for (const auto &name : cfg.collect_continuations) {
        wc.collect_continuations.emplace_back(name);
      }
      return visit.template operator()<typename SchedulerTypes<void(Args...)>::Wavefront>(wc);
    }
    case SchedulerKind::graph_wavefront: {
      coro::GraphWavefrontCoroSchedulerConfig gc;
      gc.thread_count = cap;
      gc.execution_block_size = block;
      gc.global_memory_soa = cfg.global_memory_soa;
      gc.report_stats = cfg.report_stats;
      gc.shader_option = cfg.shader_option;
      for (const auto &name : cfg.refill_continuations) {
        gc.refill_continuations.emplace_back(name);
      }
      return visit.template operator()<typename SchedulerTypes<void(Args...)>::GraphWavefront>(gc);
    }
  }
  LUISA_ERROR_WITH_LOCATION("Unknown coroutine scheduler kind {}.", static_cast<int>(cfg.kind));
}

template<typename... Args, typename Bind>
[[nodiscard]] std::unique_ptr<luisa::compute::coro::CoroScheduler<Args...>>
make_coro_scheduler(luisa::compute::Device &device,
                    const luisa::compute::Coroutine<void(Args...)> &program,
                    const SchedulerFactoryConfig &cfg, Bind bind) {
  using Base = luisa::compute::coro::CoroScheduler<Args...>;
  return with_scheduler_config<Args...>(cfg, [&]<typename Scheduler>(const auto &config)
      -> std::unique_ptr<Base> {
    auto scheduler = make_coro_scheduler<Scheduler>(device, program, config);
    bind(*scheduler);
    return scheduler;
  });
}

template<typename... Args>
[[nodiscard]] auto make_coro_scheduler(luisa::compute::Device &device,
                                       const luisa::compute::Coroutine<void(Args...)> &program,
                                       const SchedulerFactoryConfig &cfg) {
  return make_coro_scheduler(device, program, cfg, [](auto &) {});
}

template<typename... Args, typename Scene>
[[nodiscard]] auto make_coro_scheduler(luisa::compute::Device &device,
                                       const luisa::compute::Coroutine<void(Args...)> &program,
                                       const SchedulerFactoryConfig &cfg,
                                       luisa::compute::Stream &stream,
                                       ReplayStages stages, Scene &scene) {
  return make_coro_scheduler(device, program, cfg, [&]<typename Scheduler>(Scheduler &scheduler) {
    if (!stages.active()) { return; }
    namespace coro = luisa::compute::coro;
    using Config = typename Scheduler::Config;
    if constexpr (std::is_same_v<Config, coro::FusedCoroSchedulerConfig> ||
                  std::is_same_v<Config, coro::WavefrontCoroSchedulerConfig>) {
      stages.bind(scheduler, stream, scene);
    } else {
      LUISA_ERROR_WITH_LOCATION("Scheduler '{}' does not support residency extension replay.",
                                scheduler_kind_name(cfg.kind));
    }
  });
}

template<typename... Args>
[[nodiscard]] luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
quote_coro_scheduler_memory(const luisa::compute::Device &device,
                            const luisa::compute::Coroutine<void(Args...)> &program,
                            const SchedulerFactoryConfig &cfg,
                            const ReplayBindings &replay = {}) noexcept {
  return with_scheduler_config<Args...>(cfg, [&]<typename Scheduler>(const auto &config) {
    return quote_coro_scheduler_memory<Scheduler>(device, program, config, replay);
  });
}

} // namespace psycles::render::detail::scheduler
