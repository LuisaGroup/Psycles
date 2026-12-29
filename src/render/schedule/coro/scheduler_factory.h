// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "residency.h"

#include <luisa/core/logging.h>
#include <luisa/coro/coro_scheduler.h>
#include <luisa/coro/schedulers/fused.h>
#include <luisa/coro/schedulers/persistent_threads.h>
#include <luisa/coro/schedulers/state_machine.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace psycles::render::detail::scheduler {

enum class SchedulerKind : std::uint8_t {
  state_machine = 0u,
  persistent_threads = 1u,
  fused = 2u,
  wavefront = 3u,
};

[[nodiscard]] constexpr const char *scheduler_kind_name(SchedulerKind kind) noexcept {
  switch (kind) {
    case SchedulerKind::state_machine: return "state_machine";
    case SchedulerKind::persistent_threads: return "persistent_threads";
    case SchedulerKind::fused: return "fused";
    case SchedulerKind::wavefront: return "wavefront";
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

template<typename... Args>
[[nodiscard]] std::unique_ptr<luisa::compute::coro::CoroScheduler<Args...>>
make_coro_scheduler(luisa::compute::Device &device,
                    const luisa::compute::Coroutine<void(Args...)> &program,
                    const SchedulerFactoryConfig &cfg) {
  namespace coro = luisa::compute::coro;
  const std::uint32_t block = std::max(32u, (cfg.block_size / 32u) * 32u);
  const std::uint32_t cap = std::max(1u, cfg.frame_capacity);
  switch (cfg.kind) {
    case SchedulerKind::state_machine: {
      coro::StateMachineCoroSchedulerConfig sc;
      sc.block_size = luisa::make_uint3(block, 1u, 1u);
      sc.shader_option = cfg.shader_option;
      return std::make_unique<coro::StateMachineCoroScheduler<Args...>>(device, program, sc);
    }
    case SchedulerKind::persistent_threads: {
      coro::PersistentThreadsCoroSchedulerConfig pc;
      pc.thread_count = cfg.persistent_thread_count != 0u ? cfg.persistent_thread_count : cap;
      pc.block_size = block;
      pc.shader_option = cfg.shader_option;
      return std::make_unique<coro::PersistentThreadsCoroScheduler<Args...>>(device, program, pc);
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
      return std::make_unique<coro::FusedCoroScheduler<Args...>>(device, program, fc);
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
      return std::make_unique<coro::WavefrontCoroScheduler<Args...>>(device, program, wc);
    }
  }
  LUISA_ERROR_WITH_LOCATION("Unknown coroutine scheduler kind {}.", static_cast<int>(cfg.kind));
}

template<typename... Args>
[[nodiscard]] luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
quote_coro_scheduler_memory(const luisa::compute::Device &device,
                            const luisa::compute::Coroutine<void(Args...)> &program,
                            const SchedulerFactoryConfig &cfg,
                            bool assume_extensions_active,
                            bool assume_filtered_advance,
                            bool assume_blocking_async) noexcept {
  namespace coro = luisa::compute::coro;
  const std::uint32_t block = std::max(32u, (cfg.block_size / 32u) * 32u);
  const std::uint32_t cap = std::max(1u, cfg.frame_capacity);
  switch (cfg.kind) {
    case SchedulerKind::state_machine: {
      coro::StateMachineCoroSchedulerConfig sc;
      sc.block_size = luisa::make_uint3(block, 1u, 1u);
      sc.shader_option = cfg.shader_option;
      return coro::StateMachineCoroScheduler<Args...>::quote_device_memory(program, sc);
    }
    case SchedulerKind::persistent_threads: {
      coro::PersistentThreadsCoroSchedulerConfig pc;
      pc.thread_count = cfg.persistent_thread_count != 0u ? cfg.persistent_thread_count : cap;
      pc.block_size = block;
      pc.shader_option = cfg.shader_option;
      return coro::PersistentThreadsCoroScheduler<Args...>::quote_device_memory(program, pc);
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
      auto usage = coro::FusedCoroScheduler<Args...>::quote_device_memory(
          program, fc, assume_extensions_active, assume_filtered_advance, assume_blocking_async);
      if (!assume_blocking_async) {
        usage.dispatch_transient_peak_bytes = 0ull;
      }
      return usage;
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
      auto usage = coro::WavefrontCoroScheduler<Args...>::quote_device_memory(
          device, program, wc, assume_filtered_advance, assume_blocking_async);
      if (!assume_blocking_async) {
        usage.dispatch_transient_peak_bytes = 0ull;
      }
      return usage;
    }
  }
  return {};
}

template<typename... Args, typename Scene>
[[nodiscard]] luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
quote_coro_scheduler_memory(const luisa::compute::Device &device,
                            const luisa::compute::Coroutine<void(Args...)> &program,
                            const SchedulerFactoryConfig &cfg,
                            const ReplayStages &stages,
                            const Scene &scene) noexcept {
  bool any_active_ext = false;
  bool any_filtered = false;
  bool any_blocking_async = false;
  if (stages.active()) {
    for (const auto &b : program.graph().boundaries()) {
      for (const auto &ext : b.extensions) {
        if (!ext) { continue; }
        const auto schema = ext->schema();
        if (stages.textures && schema == vt_extension_schema &&
            scene.virtual_texture_cache &&
            scene.virtual_texture_cache->has_virtual_images() &&
            !scene.virtual_texture_cache->eager_fallback_active()) {
          any_active_ext = true;
          if (scene.virtual_texture_cache->filtered_advance_enabled()) {
            any_filtered = true;
          }
          if (scene.virtual_texture_cache->async_worker_enabled()) {
            any_blocking_async = true;
          }
        } else if (stages.geometry && schema == ooc_accel_extension_schema &&
                   scene.ooc_accel_cache &&
                   scene.ooc_accel_cache->has_ooc_geometries()) {
          any_active_ext = true;
          any_filtered = true;
        } else if (stages.partitions && schema == ooc_part_extension_schema &&
                   scene.ooc_instance_partition_cache != nullptr) {
          any_active_ext = true;
          any_filtered = true;
        }
      }
    }
  }
  return quote_coro_scheduler_memory(
      device, program, cfg, any_active_ext, any_filtered, any_blocking_async);
}

template<typename... Args, typename Scene>
void bind_scheduler_residency(luisa::compute::coro::CoroScheduler<Args...> &sched,
                              SchedulerKind kind,
                              luisa::compute::Stream &stream,
                              const ReplayStages &stages,
                              Scene &scene) {
  if (!stages.active()) { return; }
  namespace coro = luisa::compute::coro;
  if (kind == SchedulerKind::fused) {
    stages.bind(static_cast<coro::FusedCoroScheduler<Args...> &>(sched), stream, scene);
  } else if (kind == SchedulerKind::wavefront) {
    stages.bind(static_cast<coro::WavefrontCoroScheduler<Args...> &>(sched), stream, scene);
  } else {
    LUISA_ERROR_WITH_LOCATION("Scheduler '{}' does not support residency extension replay.",
                              scheduler_kind_name(kind));
  }
}

} // namespace psycles::render::detail::scheduler
