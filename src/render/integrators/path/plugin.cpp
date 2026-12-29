#include "../registry/camera_path.h"
#include "../../schedule/coro/subpath_mode.h"
#include "../../schedule/memory/geometry_replay.h"
#include "cache.h"

#include <psycles/platform/device_execution.h>

namespace psycles::render::detail {
namespace {

class PathIntegratorInstance final : public CameraPathInstance, public GeometryReplayFactory {
public:
  using CameraPathInstance::CameraPathInstance;
  static constexpr std::string_view key{"path"};

  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    auto stages = CameraPathInstance::capabilities();
    stages.requires_projective_sensor = _config.caches_path();
    return stages;
  }

  [[nodiscard]] bool will_bind_geometry_replay(
      const luisa::compute::Device &device,
      PathScheduler scheduler) const noexcept override {
    if (platform::execution_policy(device).is_cpu()) {
      return false;
    }
    if (_config.caches_path()) {
      return scheduler::select_subpath_mode(device, scheduler) == scheduler::SubpathMode::staged;
    }
    return supports_geometry_replay(scheduler, capabilities());
  }

  [[nodiscard]] std::shared_ptr<CustomIntegratorRunner>
  create_custom_runner(const PathKernelConfig &path,
                       const PathKernelExecutorConfig &execution) const override {
    return make_cached_path_runner(path, execution, _config);
  }
};

class PathIntegratorPlugin final : public BuiltinPlugin<PathIntegratorInstance>,
                                   public RenderMemoryProvider,
                                   public AuxiliaryWavefrontProvider {
public:
  [[nodiscard]] IntegratorSupport support() const noexcept override {
    return {.tiled_film = true, .surface_cache = true, .spectral = true, .denoising_guides = true};
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return plan_cached_path(request);
  }

  [[nodiscard]] std::uint64_t auxiliary_wavefront_frames(
      const AuxiliaryWavefrontRequest &request) const noexcept override {
    return auxiliary_cached_path_frames(request);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin>
make_path_integrator_plugin() noexcept {
  return std::make_shared<PathIntegratorPlugin>();
}

} // namespace psycles::render::detail
