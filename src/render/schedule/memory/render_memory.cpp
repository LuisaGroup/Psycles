#include "render_memory.h"

#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/path_scheduler.h>

#include <algorithm>

namespace psycles::render::detail {

std::uint32_t planned_wavefront_frames(
    const RenderMemoryRequest &request, std::uint32_t requested) {
  const auto scheduler = request.scheduler;
  if (scheduler != PathScheduler::wavefront &&
      scheduler != PathScheduler::wavefront_graph &&
      scheduler != PathScheduler::wavefront_staged) {
    return 0u;
  }
  const auto plugin = IntegratorRegistry::instance().find(request.integrator);
  const auto *provider = dynamic_cast<const RenderMemoryProvider *>(plugin.get());
  if (provider && !provider->uses_wavefront_frames(request)) { return 0u; }
  if (const auto *bounded = dynamic_cast<const BoundedWavefrontProvider *>(provider)) {
    const auto lanes = bounded->wavefront_lane_limit(request.integrator);
    return std::min(requested, std::max(1u, lanes));
  }
  return requested;
}

core::RenderMemoryPlan plan_integrator_memory(const RenderMemoryRequest &request,
                                              const CustomIntegratorRunner *live) {
  if (request.pixels == 0u) { return {}; }
  // Preserve the existing plugin and runner vtables. This query never
  // records a shader or creates an integrator instance.
  if (live) {
    if (const auto *provider = dynamic_cast<const RenderMemoryProvider *>(live)) {
      return provider->plan_render_memory(request);
    }
    return {};
  }
  const auto plugin = IntegratorRegistry::instance().find(request.integrator);
  if (const auto *provider = dynamic_cast<const RenderMemoryProvider *>(plugin.get())) {
    return provider->plan_render_memory(request);
  }
  return {};
}

} // namespace psycles::render::detail
