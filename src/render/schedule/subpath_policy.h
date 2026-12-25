// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <psycles/render/schedule/path_scheduler.h>

namespace psycles::render::detail::scheduler {

// Keep memory admission and recording on the same scheduler selection.
[[nodiscard]] constexpr bool uses_staged_subpath(PathScheduler scheduler) noexcept {
  return scheduler == PathScheduler::wavefront_staged;
}

} // namespace psycles::render::detail::scheduler
