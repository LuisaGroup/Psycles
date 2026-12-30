// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../../schedule/coro/tasks.h"

namespace psycles::render::detail {

struct SurfaceTaskPlacement {
  scheduler::TaskPlacement advance{scheduler::TaskPlacement::automatic};
  scheduler::TaskPlacement visibility{scheduler::TaskPlacement::automatic};
};

inline constexpr SurfaceTaskPlacement inline_surface_tasks{
    scheduler::TaskPlacement::inline_parent, scheduler::TaskPlacement::inline_parent};

// Both inputs are prepared before admission. All read access to the surface
// closure pool has ended. The caller consumes path state only after the join.
template<typename Continue, typename Visibility>
inline void await_surface_tasks(PathCoroutineCutPolicy cuts, SurfaceTaskPlacement placement,
                                luisa::string_view name,
                                Continue &&advance, Visibility &&visibility) noexcept {
  scheduler::await_tasks(cuts, [&](auto &&job) {
    job(name, advance, placement.advance);
    job("nee", visibility, placement.visibility);
  });
}

} // namespace psycles::render::detail
