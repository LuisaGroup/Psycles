#pragma once

#include "../stage_policy.h"
#include "../../../luisa/path_kernel_transitions.h"
#include "../wavefront_config.h"

#include <luisa/core/logging.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/luisa-compute.h>

#include <cstdint>
#include <memory>
#include <utility>

namespace psycles::luisa_backend::detail::scheduler {

// Keep memory admission and recording on the same scheduler selection.
[[nodiscard]] constexpr bool uses_staged_subpath(LuisaPathScheduler scheduler) noexcept {
  return scheduler == LuisaPathScheduler::wavefront_staged;
}

// A logical lane runs the same recorder in both modes. The caller decides
// phase boundaries and retains all payload buffers until this stream drains.
// This program has no residency extensions. Only use it with resident inputs.
template<typename... Args>
class SubpathProgram {
  using Scalar = luisa::compute::Shader1D<Args...>;
  using Staged = luisa::compute::coro::WavefrontCoroScheduler<Args...>;
  std::unique_ptr<Scalar> _scalar;
  std::unique_ptr<Staged> _staged;
  std::uint32_t _subroutines{};
  std::uint32_t _frame_bytes{};
  std::uint32_t _capacity{};

public:
  template<typename Recorder>
  void compile(luisa::compute::Device &device, Recorder record, const char *label,
               const PathKernelExecutorConfig &execution) {
    using namespace luisa::compute;
    LUISA_ASSERT(!_scalar && !_staged, "Subpath program was already compiled.");
    if (!uses_staged_subpath(execution.scheduler)) {
      Kernel1D kernel = record(PathCoroutineCutPolicy::none);
      kernel.function()->set_name(label);
      _scalar = std::make_unique<Scalar>(device.compile(kernel, execution.shader_option));
      return;
    }
    const typename Staged::Coro program{record(PathCoroutineCutPolicy::cycles_wavefront)};
    const auto *hit = program.graph().node_by_name(path_transition::intersect_closest);
    LUISA_ASSERT(hit && hit->index > 0u && hit->index < program.subroutine_count(),
                 "Staged subpath '{}' did not record a closest-hit continuation.", label);
    const auto block_size = staged_block_size(execution);
    LUISA_ASSERT(execution.wavefront_frame_capacity > 0u &&
                     valid_luisa_execution_block_size(block_size),
                 "Invalid frame capacity or block size for staged subpath '{}'.", label);
    coro::WavefrontCoroSchedulerConfig config;
    configure_wavefront(config, execution, block_size);
    configure_staged_frames(config, execution);
    config.refill_continuations = {path_transition::intersect_closest};
    _subroutines = static_cast<std::uint32_t>(program.subroutine_count());
    _capacity = config.thread_count;
    _frame_bytes = static_cast<std::uint32_t>(program.frame().frame_type()->size());
    LUISA_INFO("Psycles subpath '{}': subroutines={} frame_bytes={} capacity={} compact={}.",
               label, _subroutines, _frame_bytes, _capacity, config.frame_buffer_compaction);
    _staged = std::make_unique<Staged>(device, program, config);
  }

  template<typename... Bound>
  void dispatch(luisa::compute::Stream &stream, std::uint32_t lanes, Bound &&...args) {
    if (_staged) {
      stream << (*_staged)(std::forward<Bound>(args)...).dispatch(lanes);
    } else {
      stream << (*_scalar)(std::forward<Bound>(args)...).dispatch(lanes);
    }
  }

  [[nodiscard]] std::uint32_t subroutine_count() const noexcept { return _subroutines; }
  [[nodiscard]] std::uint32_t frame_bytes() const noexcept { return _frame_bytes; }
  [[nodiscard]] std::uint32_t capacity() const noexcept { return _capacity; }
};

} // namespace psycles::luisa_backend::detail::scheduler
