#pragma once

#include "../coro/residency.h"

#include <luisa/coro/coro_scheduler.h>
#include <psycles/render/schedule/memory/render_memory.h>

#include <algorithm>
#include <cstdint>

namespace psycles::render {
class CustomIntegratorRunner;

namespace detail {

// Uniform schedule-layer accumulator for Luisa CoroScheduler-owned device
// memory inside RenderMemoryPlan:
// - Coexisting schedulers sum their resident bytes (frame + other resident).
// - Reused live schedulers charge resident bytes to `current` and `retained`.
// - Cold-compiled schedulers charge resident bytes to `additional` and `retained`.
// - Replaced schedulers charge `current += existing`, `additional += next`,
//   `retained += next` so peak covers the replacement overlap.
// - Sequential dispatches on the render stream do not overlap in time, so
//   dispatch-time transient buffers take `max(dispatch_transient_peak_bytes)`
//   on top of the post-replacement `retained` footprint without inflating
//   `current` or `retained`.
// - External scene caches (VT, OOC BLAS, partitions) and caller-owned queues
//   are excluded by CoroScheduler::device_memory_usage() and accounted separately.
class CoroSchedulerMemoryAccounting {
  core::RenderMemoryPlan &_plan;
  std::uint64_t _max_dispatch_transient{0ull};
  bool _finished{false};

  static constexpr std::uint64_t add(std::uint64_t a, std::uint64_t b) noexcept {
    return b > UINT64_MAX - a ? UINT64_MAX : a + b;
  }

public:
  explicit CoroSchedulerMemoryAccounting(core::RenderMemoryPlan &plan) noexcept
      : _plan{plan} {}

  void add_live(const luisa::compute::coro::CoroSchedulerDeviceMemoryUsage &usage,
                bool will_replace = false) noexcept {
    const auto resident = usage.resident_bytes();
    if (resident != 0ull) {
      if (will_replace) {
        _plan.merge({resident, resident, resident});
      } else {
        _plan.request(resident, resident);
      }
    }
    _max_dispatch_transient =
        std::max(_max_dispatch_transient, usage.dispatch_transient_peak_bytes);
  }

  void add_cold(const luisa::compute::coro::CoroSchedulerDeviceMemoryUsage &usage) noexcept {
    const auto resident = usage.resident_bytes();
    if (resident != 0ull) {
      _plan.request(0ull, resident);
    }
    _max_dispatch_transient =
        std::max(_max_dispatch_transient, usage.dispatch_transient_peak_bytes);
  }

  void add_replacement(
      const luisa::compute::coro::CoroSchedulerDeviceMemoryUsage &existing,
      const luisa::compute::coro::CoroSchedulerDeviceMemoryUsage &next) noexcept {
    const auto old_res = existing.resident_bytes();
    const auto new_res = next.resident_bytes();
    if (old_res != 0ull || new_res != 0ull) {
      _plan.merge({old_res, new_res, new_res});
    }
    _max_dispatch_transient =
        std::max(_max_dispatch_transient, next.dispatch_transient_peak_bytes);
  }

  void finish() noexcept {
    if (_finished) { return; }
    _finished = true;
    if (_max_dispatch_transient == 0ull) { return; }
    const auto dispatch_peak = add(_plan.retained, _max_dispatch_transient);
    const auto current_peak = _plan.peak();
    if (dispatch_peak > current_peak) {
      _plan.additional = add(_plan.additional, dispatch_peak - current_peak);
    }
  }

  ~CoroSchedulerMemoryAccounting() noexcept { finish(); }
};

struct AuxiliaryCoroFrameRequest {
  const RenderMemoryRequest &memory;
  std::uint32_t primary_frame_capacity{};
  std::uint64_t frame_bytes{};
  scheduler::ReplayStages replay{};
  bool transparent_or_holdout{false};
  bool has_non_lambertian{true};
  bool has_transparent_surfaces{true};
};

[[nodiscard]] std::uint32_t planned_wavefront_frames(
    const RenderMemoryRequest &request, std::uint32_t requested);

[[nodiscard]] std::uint64_t planned_auxiliary_coro_frame_bytes(
    const AuxiliaryCoroFrameRequest &req) noexcept;

[[nodiscard]] inline bool uses_wavefront_frames(const RenderMemoryRequest &request) {
  return planned_wavefront_frames(request, UINT32_MAX) != 0u;
}

[[nodiscard]] core::RenderMemoryPlan plan_integrator_memory(
    const RenderMemoryRequest &request, const CustomIntegratorRunner *live = nullptr);

} // namespace detail
} // namespace psycles::render
