#pragma once

#include "../runner.h"
#include "../../../schedule/coro/subpath_mode.h"

#include <psycles/render/schedule/memory/render_memory.h>

namespace psycles::luisa_backend::detail::mlt {

// All MLT estimators select the same traversal policy. Storage describes
// the distinct primary sample and path-space layouts without allocating.
template<typename Runner, typename Storage>
class Plugin final : public RunnerPlugin<Runner>, public RenderMemoryProvider {
public:
  [[nodiscard]] bool uses_wavefront_frames(
      const RenderMemoryRequest &request) const noexcept override {
    return scheduler::select_subpath_mode(request.device, request.scheduler) ==
           scheduler::SubpathMode::staged;
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return Storage::cold_plan(request);
  }
};

} // namespace psycles::luisa_backend::detail::mlt
