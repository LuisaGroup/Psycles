#include "../registry/camera_path.h"
#include "cache.h"

namespace psycles::render::detail {
namespace {

class PathIntegratorInstance final : public CameraPathInstance {
public:
  using CameraPathInstance::CameraPathInstance;
  static constexpr std::string_view key{"path"};

  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    auto stages = CameraPathInstance::capabilities();
    stages.requires_projective_sensor = _config.caches_path();
    return stages;
  }

  [[nodiscard]] std::shared_ptr<CustomIntegratorRunner>
  create_custom_runner(const PathKernelConfig &path,
                       const PathKernelExecutorConfig &execution) const override {
    return make_cached_path_runner(path, execution, _config);
  }
};

class PathIntegratorPlugin final : public BuiltinPlugin<PathIntegratorInstance>, public RenderMemoryProvider {
public:
  [[nodiscard]] IntegratorSupport support() const noexcept override {
    return {.tiled_film = true, .surface_cache = true};
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return plan_cached_path(request);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin>
make_path_integrator_plugin() noexcept {
  return std::make_shared<PathIntegratorPlugin>();
}

} // namespace psycles::render::detail
