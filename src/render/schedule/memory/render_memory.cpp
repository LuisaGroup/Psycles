#include "render_memory.h"

#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/renderer.h>

namespace psycles::luisa_backend::detail {

bool uses_wavefront_frames(const contract::IntegratorConfig &config,
                           LuisaPathScheduler scheduler) {
  if (scheduler != LuisaPathScheduler::wavefront &&
      scheduler != LuisaPathScheduler::wavefront_graph &&
      scheduler != LuisaPathScheduler::wavefront_staged) {
    return false;
  }
  const auto plugin = IntegratorRegistry::instance().find(config);
  const auto *provider = dynamic_cast<const RenderMemoryProvider *>(plugin.get());
  return !provider || provider->uses_wavefront_frames(config, scheduler);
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

} // namespace psycles::luisa_backend::detail
