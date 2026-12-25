#pragma once

#include <psycles/scene/scene.h>

#include <optional>
#include <string>

namespace psycles::compiler {

struct PbrMaterialParams {
    std::string name{"PbrMaterial"};
    Vec3f base_color{0.8f, 0.8f, 0.8f};
    float metallic{0.0f};
    float roughness{0.5f};
    float diffuse_roughness{0.0f};
    float ior{1.5f};
    float specular_ior_level{0.5f};
    Vec3f specular_tint{1.0f, 1.0f, 1.0f};
    float anisotropic{0.0f};
    float anisotropic_rotation{0.0f};
    float transmission{0.0f};
    float coat_weight{0.0f};
    float coat_roughness{0.03f};
    float coat_ior{1.5f};
    Vec3f coat_tint{1.0f, 1.0f, 1.0f};
    float sheen_weight{0.0f};
    float sheen_roughness{0.5f};
    Vec3f sheen_tint{1.0f, 1.0f, 1.0f};
    float subsurface_weight{0.0f};
    Vec3f subsurface_radius{1.0f, 0.2f, 0.1f};
    float subsurface_scale{0.005f};
    float subsurface_ior{1.4f};
    float subsurface_anisotropy{0.0f};
    float thin_film_thickness{0.0f};
    float thin_film_ior{1.33f};
    float alpha{1.0f};
    bool thin_walled{false};
    Vec3f emission_color{1.0f, 1.0f, 1.0f};
    float emission_strength{0.0f};
    float dispersion_abbe{0.0f};
    std::optional<scene::ImageId> base_color_image;
    std::optional<scene::ImageId> roughness_image;
    std::optional<scene::ImageId> metallic_image;
    std::optional<scene::ImageId> normal_image;
    float normal_strength{1.0f};
    std::optional<scene::ImageId> emissive_image;
    bool base_color_is_srgb{true};
    bool emissive_is_srgb{true};
    std::string uv_map_name{};
};

namespace surfaces {

[[nodiscard]] scene::OutputRef principled(
    scene::ShaderGraph &graph, const PbrMaterialParams &params);

} // namespace surfaces
} // namespace psycles::compiler
