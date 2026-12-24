#pragma once

#include "../../luisa/path_tracer_internal.h"

#include <span>
#include <string>

namespace psycles::luisa_backend::detail {

// Cycles partitions source lights before either the device table or the
// selection hierarchy is built. The roles are mutually exclusive:
//   regular: enabled direct-light emitter;
//   portal: environment proposal geometry, appended after regular lights;
//   background: accumulated environment contribution;
//   disabled: no host-proven contribution.
enum class AnalyticLightRole : std::uint8_t {
  disabled,
  regular,
  portal,
  background
};

[[nodiscard]] AnalyticLightRole
classify_analytic_light(const contract::LightDesc &light,
                        Vec3f shader_emission_estimate) noexcept;

struct AnalyticLightSceneUpload {
  // Keep the Cycles KernelLight prefix (regular lights, then portals).
  // An optional suffix is read only by the dedicated photon pass.
  luisa::vector<LightGpu> device_lights;
  // Host-only source identity for light-tree construction. Authored angles
  // do not need to remain in the device sampling table.
  luisa::vector<contract::LightId> regular_light_ids;
  luisa::vector<Vec3f> regular_shader_emission_estimates;
  Vec3f background{};
  std::uint32_t regular_count{};
  std::uint32_t portal_count{};
  std::uint32_t photon_only_count{};
  std::string diagnostic;

  [[nodiscard]] bool ok() const noexcept { return diagnostic.empty(); }

  [[nodiscard]] std::span<const LightGpu> regular_lights() const noexcept {
    return {device_lights.data(), regular_count};
  }

  [[nodiscard]] std::span<const LightGpu> portals() const noexcept {
    return {device_lights.data() + regular_count, portal_count};
  }
};

class AnalyticLightSceneComponent {

public:
  [[nodiscard]] AnalyticLightSceneUpload
  build(const contract::SceneSnapshot &snapshot,
        const LuisaSceneData &scene) const noexcept;
};

void mark_caustics_shadow_lights(AnalyticLightSceneUpload &upload,
                                 const LuisaSceneData &scene) noexcept;

} // namespace psycles::luisa_backend::detail
