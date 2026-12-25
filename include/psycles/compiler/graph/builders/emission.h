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

} // namespace psycles::compiler
