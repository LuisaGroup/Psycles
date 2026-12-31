#pragma once

#include "../stage_policy.h"
#include "../transitions.h"

#include <functional>
#include <utility>

#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/sugar.h>

namespace psycles::render::detail {

// Host-dispatch suspension helper: emits `$suspend(...)` when recording a
// coroutine scheduler (`is_coro == true`), and compiles to a host no-op when
// recording an unsplit megakernel loop (`is_coro == false`).
template <typename... Args>
inline void maybe_suspend(bool is_coro, Args &&...args) noexcept {
  if (is_coro) {
    $suspend(std::forward<Args>(args)...);
  }
}

template <typename... Args>
inline void maybe_suspend(PathCoroutineCutPolicy policy, Args &&...args) noexcept {
  maybe_suspend(policy == PathCoroutineCutPolicy::staged, std::forward<Args>(args)...);
}

inline void emit_closest_intersection_cut(
    PathCoroutineCutPolicy policy,
    const std::function<luisa::compute::CoroSuspendExtensionPtr()> &annotation = {}) noexcept {
  if (policy != PathCoroutineCutPolicy::staged) {
    return;
  }
  if (annotation) {
    $suspend(path_transition::intersect_closest, annotation());
  } else {
    $suspend(path_transition::intersect_closest);
  }
}

inline void suspend_before_closest_intersection(
    PathCoroutineCutPolicy policy, bool has_subsurface,
    luisa::compute::Expr<bool> pending_subsurface_exit,
    const std::function<luisa::compute::CoroSuspendExtensionPtr()> &annotation = {}) noexcept {
  if (policy == PathCoroutineCutPolicy::staged) {
    if (has_subsurface) {
      // Cycles subsurface_scatter already committed the next intersection
      // and schedules SHADE_SURFACE directly. The normal bounce setup below
      // consumes that stored hit without traversal. Do not insert a queue
      // visit (and frame round trip) merely to reach that bypass branch.
      $if(!pending_subsurface_exit) {
        emit_closest_intersection_cut(policy, annotation);
      };
    } else {
      // A scene without BSSRDF has no pending-hit state or dynamic cut guard.
      emit_closest_intersection_cut(policy, annotation);
    }
  }
}

} // namespace psycles::render::detail
