#pragma once

#include "../path_kernel_executor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>

namespace psycles::luisa_backend::detail::scheduler {

[[nodiscard]] inline std::uint32_t staged_block_size(
    const PathKernelExecutorConfig &config) noexcept {
  const auto size = config.tuning.wavefront_execution_block_size_override;
  return size && valid_luisa_execution_block_size(*size)
             ? *size : config.wavefront_execution_block_size;
}

template<typename SchedulerConfig>
void configure_wavefront(SchedulerConfig &scheduler_config,
                         const PathKernelExecutorConfig &config,
                         std::uint32_t execution_block_size) noexcept {
  scheduler_config.thread_count = config.wavefront_frame_capacity;
  scheduler_config.execution_block_size = execution_block_size;
  scheduler_config.shader_compile_threads =
      std::clamp<std::uint32_t>(std::thread::hardware_concurrency(), 1u, 16u);
  if (config.tuning.shader_compile_threads != 0u) {
    scheduler_config.shader_compile_threads =
        config.tuning.shader_compile_threads;
  }
  scheduler_config.shader_option = config.shader_option;
}

// These settings apply to a staged program irrespective of estimator,
// resource extensions and the particular queues used for refill.
template<typename SchedulerConfig>
void configure_staged_frames(SchedulerConfig &scheduler_config,
                             const PathKernelExecutorConfig &config) noexcept {
  scheduler_config.largest_continuation_first = true;
  scheduler_config.incremental_continuation_counts = true;
  scheduler_config.fused_continuation_counts = true;
  scheduler_config.frame_buffer_compaction =
      config.tuning.wavefront_frame_compaction;
  const float refill_ratio =
      std::clamp(config.tuning.wavefront_refill_ratio, 0.0f, 1.0f);
  scheduler_config.refill_threshold =
      std::clamp<std::uint32_t>(
          static_cast<std::uint32_t>(
              std::lround(static_cast<double>(refill_ratio) *
                          static_cast<double>(
                              scheduler_config.thread_count))),
          1u, scheduler_config.thread_count);
  if (config.tuning.wavefront_refill_threshold.has_value()) {
      scheduler_config.refill_threshold =
          *config.tuning.wavefront_refill_threshold;
  }
}

} // namespace psycles::luisa_backend::detail::scheduler
