#pragma once

#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/renderer.h>

namespace psycles::luisa_backend::detail {

// Installing the geometry replay extension and allowing eviction must
// agree. A staged dispatch by itself does not provide miss handling.
[[nodiscard]] constexpr bool supports_geometry_replay(
    LuisaPathScheduler scheduler, const IntegratorCapabilities &caps) noexcept {
  return caps.uses_cycles_stage_partition &&
         (scheduler == LuisaPathScheduler::wavefront ||
          scheduler == LuisaPathScheduler::wavefront_staged);
}

} // namespace psycles::luisa_backend::detail
