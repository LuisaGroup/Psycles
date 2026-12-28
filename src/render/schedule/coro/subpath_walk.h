#pragma once

#include "coro_transitions.h"

#include <luisa/luisa-compute.h>

#include <type_traits>

namespace psycles::render::detail::scheduler {

// Each statically distinct ray site needs a unique continuation. Multiple
// iterations of the same site reuse that queue. The trace callable owns
// geometry-specific payloads and skip/visibility rules.
template<typename Trace>
[[nodiscard]] auto record_intersection(PathCoroutineCutPolicy cuts, const char *queue,
                                       Trace &&trace) noexcept {
  maybe_suspend(cuts, queue);
  return trace();
}

// The recorder owns its lane-local payload. The continuation flag only
// signals that it has updated this payload. Keeping a second copy of the
// ray here would also spill it across any shadow suspension.
// Use logical dispatch IDs for all payload addresses, never frame indices.
// Multiple walks and any global reduction stay outside this recorder.
// Four-argument shade callbacks receive `(depth, hit, emit, emit_same_depth)`
// so transparent/portal pass-throughs can advance without consuming a bounce.
template<typename Start, typename Intersect, typename Shade>
void record_subpath_walk(PathCoroutineCutPolicy cuts,
                         luisa::compute::UInt first_depth,
                         luisa::compute::UInt end_depth,
                         Start &&start, Intersect &&intersect, Shade &&shade,
                         const char *queue = path_transition::intersect_closest,
                         luisa::compute::UInt max_extra_steps = 65536u) noexcept {
  using namespace luisa::compute;
  Bool active = false;
  Bool same_depth = false;
  const auto emit = [&]() noexcept {
    active = true;
    same_depth = false;
  };
  const auto emit_same_depth = [&]() noexcept {
    active = true;
    same_depth = true;
  };
  start(emit);
  UInt depth = first_depth;
  UInt extra_steps = 0u;
  $while(active & (depth < end_depth) & (extra_steps <= max_extra_steps)) {
    const auto hit = record_intersection(cuts, queue, intersect);
    active = false;
    same_depth = false;
    if constexpr (std::is_invocable_v<
                      Shade, UInt &, decltype(hit), decltype(emit),
                      decltype(emit_same_depth)>) {
      shade(depth, hit, emit, emit_same_depth);
    } else {
      shade(depth, hit, emit);
    }
    depth += select(1u, 0u, same_depth);
    extra_steps += select(0u, 1u, same_depth);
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
    maybe_suspend(cuts, path_transition::intersect_shadow);
    $if(visible(pending)) { commit(pending); };
  };
}

} // namespace psycles::render::detail::scheduler
