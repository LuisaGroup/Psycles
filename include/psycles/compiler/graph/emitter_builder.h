#pragma once

#include <psycles/scene/scene.h>

#include <optional>
#include <string>

namespace psycles::compiler {

struct EmissiveMaterialParams {
    std::string name{"Emission"};
    Vec3f color{1.0f, 1.0f, 1.0f};
    float strength{1.0f};
};

struct BackgroundMaterialParams {
    std::string name{"World"};
    Vec3f color{0.05f, 0.05f, 0.05f};
    float strength{1.0f};
    std::optional<scene::ImageId> environment_image;
    bool environment_is_srgb{false};
    Vec3f environment_rotation_rad{0.0f, 0.0f, 0.0f};
};

class EmitterBuilder {
public:
    [[nodiscard]] scene::MaterialDesc build_emissive(
        const EmissiveMaterialParams &params) const;

    [[nodiscard]] scene::MaterialDesc build_background(
        const BackgroundMaterialParams &params) const;

    [[nodiscard]] scene::MaterialDesc build_dual_background(
        const BackgroundMaterialParams &env_params,
        const BackgroundMaterialParams &cam_params) const;
};

// Resolve Blender's authored sampling policy to the effective policy stored
// by Cycles after Shader::estimate_emission(). The estimate is metadata only:
// it controls emitter discovery and never replaces device-side graph
// evaluation. A value-to-closure conversion receives Cycles' 0.1 importance
// scale before the strict AUTO threshold is tested.
[[nodiscard]] scene::EmissionSampling
resolve_emission_sampling(
    scene::EmissionSampling authored,
    Vec3f emission_estimate,
    bool from_auto_conversion = false) noexcept;

} // namespace psycles::compiler
