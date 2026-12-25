#pragma once

#include <psycles/scene/scene.h>

#include <string>

namespace psycles::compiler {

struct PrincipledVolumeParams {
    std::string name{"PrincipledVolume"};
    Vec3f color{0.7f, 0.7f, 0.7f};
    float density{1.0f};
    float anisotropy{0.0f};
    Vec3f absorption_color{0.0f, 0.0f, 0.0f};
    float emission_strength{0.0f};
    Vec3f emission_color{1.0f, 1.0f, 1.0f};
    float blackbody_intensity{0.0f};
    Vec3f blackbody_tint{1.0f, 1.0f, 1.0f};
    float temperature{1000.0f};
    std::string density_attribute{"density"};
    std::string color_attribute{};
    std::string temperature_attribute{"temperature"};
};

class VolumeBuilder {
public:
    [[nodiscard]] scene::MaterialDesc build_principled_volume(
        const PrincipledVolumeParams &params) const;
};

} // namespace psycles::compiler
