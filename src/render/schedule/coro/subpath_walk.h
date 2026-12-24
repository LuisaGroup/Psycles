#pragma once

#include "coro_transitions.h"

#include <luisa/luisa-compute.h>

namespace psycles::luisa_backend::detail::scheduler {

// One lane may publish at most one successor per step. No publication
// completes the walk, including an invalid start or an absorbed ray.
// Use logical dispatch IDs for all payload addresses, never frame indices.
// Multiple walks and any global reduction stay outside this recorder.
template<typename Ray, typename Start, typename Intersect, typename Shade>
void record_subpath_walk(PathCoroutineCutPolicy cuts,
                         luisa::compute::UInt first_depth,
                         luisa::compute::UInt end_depth,
                         Start &&start, Intersect &&intersect, Shade &&shade) noexcept {
  using namespace luisa::compute;
  Var<Ray> pending{};
  Bool active = false;
  const auto emit = [&](const Var<Ray> &ray) noexcept {
    pending = ray;
    active = true;
  };
  start(emit);
  UInt depth = first_depth;
  $while(active & (depth < end_depth)) {
    suspend_before_closest_intersection(cuts, false, Bool{false});
    const auto hit = intersect(pending);
    active = false;
    shade(depth, hit, emit);
    depth += 1u;
  };
}

// Record a step with at most one visibility request. Shade may also emit
// a successor. Drain visibility before that successor or a phase barrier.
// The optional cut lives outside material evaluation and its nested scopes.
template<typename Task, typename Shade, typename Visible, typename Commit>
void record_shadow_step(PathCoroutineCutPolicy cuts, Shade &&shade,
                        Visible &&visible, Commit &&commit) noexcept {
  using namespace luisa::compute;
  Var<Task> pending{};
  Bool active = false;
  shade([&](const Var<Task> &task) noexcept {
    pending = task;
    active = true;
  });
  $if(active) {
    maybe_suspend(cuts == PathCoroutineCutPolicy::cycles_wavefront,
                  path_transition::intersect_shadow);
    $if(visible(pending)) { commit(pending); };
  };
}

} // namespace psycles::luisa_backend::detail::scheduler
