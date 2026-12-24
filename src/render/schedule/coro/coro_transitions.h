#pragma once

#include "../stage_policy.h"
#include "../../../luisa/path_kernel_transitions.h"

#include <functional>
#include <utility>

#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::detail {

// Host-dispatch suspension helper: emits `$suspend(...)` when recording a
// coroutine scheduler (`is_coro == true`), and compiles to a host no-op when
// recording an unsplit megakernel loop (`is_coro == false`).
template <typename... Args>
inline void maybe_suspend(bool is_coro, Args &&...args) noexcept {
  if (is_coro) {
    $suspend(std::forward<Args>(args)...);
  }
}

inline void suspend_before_closest_intersection(
    PathCoroutineCutPolicy policy, bool has_subsurface,
    luisa::compute::Expr<bool> pending_subsurface_exit,
    const std::function<luisa::compute::CoroSuspendExtensionPtr()> &annotation = {}) noexcept {
  const auto emit_cut = [&] {
    if (annotation) {
      $suspend(path_transition::intersect_closest, annotation());
    } else {
      $suspend(path_transition::intersect_closest);
    }
  };
  if (policy == PathCoroutineCutPolicy::cycles_wavefront) {
    if (has_subsurface) {
      // Cycles subsurface_scatter already committed the next intersection
      // and schedules SHADE_SURFACE directly. The normal bounce setup below
      // consumes that stored hit without traversal. Do not insert a queue
      // visit (and frame round trip) merely to reach that bypass branch.
      $if(!pending_subsurface_exit) {
        emit_cut();
      };
    } else {
      // A scene without BSSRDF has no pending-hit state or dynamic cut guard.
      emit_cut();
    }
  }
}

} // namespace psycles::luisa_backend::detail
