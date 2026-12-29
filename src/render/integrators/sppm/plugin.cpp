// SPDX-License-Identifier: Apache-2.0
#include "../registry/camera_path.h"
#include "../transport/photon/caustic.h"
#include "../../world/scene_data.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace psycles::render::detail {
namespace {

class SppmInstance final : public CameraPathInstance {
public:
  using CameraPathInstance::CameraPathInstance;
  static constexpr std::string_view key{"sppm"};
};

// A photon iteration always corresponds to one absolute camera sample,
// including when a progressive caller requests several samples at once.
// Both maps must be ready before the camera pass can gather either one.
class SppmIteration final : public CausticPhotonMap {
public:
  using CausticPhotonMap::CausticPhotonMap;

  void render(const PathKernelExecutor &executor, Stream &stream,
              const PathKernelDispatch &dispatch, bool reset_film) override {
    auto camera = dispatch;
    camera.samples = 1u;
    for (std::uint32_t i = 0u; i < dispatch.samples; ++i) {
      camera.sample_first = dispatch.sample_first + i;
      const auto replays = build(stream, camera, reset_film && i == 0u);
      executor.dispatch(stream, camera);
      report(stream, camera, replays);
    }
  }
};

class SppmPlugin final : public BuiltinPlugin<SppmInstance>, public PhotonProvider {
public:
  [[nodiscard]] IntegratorSupport support() const noexcept override {
    return {.spectral = true, .denoising_guides = true};
  }

  [[nodiscard]] std::shared_ptr<PhotonMap> create_map(
      const PathKernelConfig &path, const PathKernelExecutorConfig &options,
      bool record_pass, bool record_volume) const override {
    const bool volume = path.sppm.volume;
    if (!path.scene || !path.scene->has_caustics_casters ||
        (!path.scene->has_caustics_receivers && !volume) ||
        (!path.sppm.environment_only && !path.scene->has_caustics_lights &&
         !path.scene->photon_only_light_count) ||
        !path.scene->caustics_caster_triangles) {
        throw std::invalid_argument(
            "SPPM requires marked triangle casters, receivers or volume, and an enabled source");
    }
    if (path.sppm.environment_only) {
        if (!path.background_sampling || !path.scene->environment_in_light_distribution ||
            !path.scene->background_equal_area_frame || !path.next_event_estimation) {
            throw std::invalid_argument(
                "Environment SPPM requires NEE and a sampled, equal-area world map");
        }
        if (path.scene->has_caustics_lights || path.scene->photon_only_light_count ||
            path.sppm.guiding || path.sppm.ris_candidates != 1u) {
            throw std::invalid_argument(
                "Environment SPPM requires exclusive world selection without analytic RIS or guiding");
        }
    }
    if (record_volume && !volume) {
        throw std::invalid_argument("The volume photon pass requires volume caustics");
    }
    if (volume && (!path.volume_state || !path.scene->volume_metadata.has_volumes())) {
        throw std::invalid_argument("Volume caustics require an active medium and volume transport");
    }
    if (!path.sampler || path.path_trace_enabled) {
        throw std::invalid_argument("SPPM requires a complete path render");
    }
    if (!path.next_event_estimation && path.scene->has_caustics_lights) {
        throw std::invalid_argument("SPPM requires NEE for ordinary caustic emitters");
    }
    if (path.spectral_dimension() > 4u) {
        throw std::invalid_argument("SPPM photon storage supports at most four spectral lanes");
    }
    const auto r = path.sppm.initial_radius;
    if (!std::isfinite(r * r) || r * r <= 0.f || r <= 0.f ||
        std::max(path.sppm.photons_per_iteration, options.render_pixel_count) > (1u << 30u)) {
        throw std::invalid_argument("Invalid SPPM radius or photon domain");
    }
    const auto vr = path.sppm.volume_radius == 0.f ? r : path.sppm.volume_radius;
    if (volume && (!(vr > 0.f) || !std::isfinite(vr * vr * vr) || vr * vr * vr == 0.f)) {
        throw std::invalid_argument("Invalid SPPM volume radius");
    }
    return std::make_shared<SppmIteration>(path, options, record_pass, record_volume);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_sppm_integrator_plugin() noexcept {
  return std::make_shared<SppmPlugin>();
}

} // namespace psycles::render::detail
