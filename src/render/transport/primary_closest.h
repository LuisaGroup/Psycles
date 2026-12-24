#pragma once

#include "../schedule/coro/coro_transitions.h"

#include <psycles/render/surfaces/surface_ray.h>

namespace psycles::luisa_backend::detail {

// The event refers to the caller's bounce. Primary-only programs have no
// stored subsurface exit and no previous analytic light to exclude.
template<typename Bounce, typename SetupStage, typename ClosestStage>
[[nodiscard]] inline auto emit_primary_closest(
    Bounce &bounce, const SetupStage &setup, const ClosestStage &closest,
    PathCoroutineCutPolicy cut_policy) noexcept {
  suspend_before_closest_intersection(
      cut_policy, /*has_subsurface=*/false, bounce.sample.pending_subsurface_exit);
  const auto next = setup.emit(bounce.sample, bounce.path_step);
  bounce.hit = next.hit;
  bounce.subsurface_exit = next.subsurface_exit;
  return closest.emit(bounce, luisa::compute::UInt{surface_ray::invalid_primitive});
}

} // namespace psycles::luisa_backend::detail
