#include "render_memory.h"

#include <psycles/luisa/integrator.h>

namespace psycles::luisa_backend::detail {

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
