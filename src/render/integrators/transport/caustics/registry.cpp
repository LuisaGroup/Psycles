#include "plugin.h"

#include "../../../world/scene_data.h"
#include <luisa/core/logging.h>

namespace psycles::luisa_backend::detail {

[[nodiscard]] std::shared_ptr<const CausticsSolverPlugin>
make_mnee_caustics_solver_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const CausticsSolverPlugin>
make_sms_caustics_solver_plugin() noexcept;

CausticsSolverRegistry::CausticsSolverRegistry() noexcept {
  register_plugin(make_mnee_caustics_solver_plugin());
  register_plugin(make_sms_caustics_solver_plugin());
}

CausticsSolverRegistry &CausticsSolverRegistry::instance() noexcept {
  static CausticsSolverRegistry registry;
  return registry;
}

// Resolve before recording so receiver tracking, queue admission and
// evaluation all use the same factory, including scene-specific fallbacks.
std::shared_ptr<const CausticsSolverPlugin>
CausticsSolverRegistry::resolve(std::string_view name, const LuisaSceneData &scene) const {
  if (name.empty() || !scene.scene_has_mnee_caustics()) return {};
  auto plugin = find(name);
  LUISA_ASSERT(plugin != nullptr, "Unknown manifold solver '{}'.", name);
  if (const auto fallback = plugin->fallback(scene); !fallback.empty()) {
    const auto selected = find(fallback);
    LUISA_ASSERT(selected != nullptr, "Unknown fallback '{}' for manifold solver '{}'.", fallback, name);
    return selected;
  }
  return plugin;
}

} // namespace psycles::luisa_backend::detail
