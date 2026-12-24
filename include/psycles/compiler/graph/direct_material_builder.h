#pragma once

#include <psycles/compiler/graph/shader_frontend.h>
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
    std::optional<contract::ImageId> base_color_image;
    std::optional<contract::ImageId> roughness_image;
    std::optional<contract::ImageId> metallic_image;
    std::optional<contract::ImageId> normal_image;
    float normal_strength{1.0f};
    std::optional<contract::ImageId> emissive_image;
    bool base_color_is_srgb{true};
    bool emissive_is_srgb{true};
    std::string uv_map_name{};
};

struct DiffuseMaterialParams {
    std::string name{"Diffuse"};
    Vec3f color{0.8f, 0.8f, 0.8f};
    float roughness{0.0f};
};

struct DispersiveGlassParams {
    std::string name{"DispersiveGlass"};
    Vec3f color{1.0f, 1.0f, 1.0f};
    float roughness{0.0f};
    float ior{1.5f};
    float abbe_number{30.0f};
    float thin_film_thickness{0.0f};
    float thin_film_ior{1.33f};
    std::string distribution{"GGX"};
};

struct ConductorMaterialParams {
    std::string name{"Conductor"};
    bool use_physical_nk{false};
    Vec3f base_color{0.944f, 0.776f, 0.373f};
    Vec3f edge_tint{0.998f, 0.981f, 0.751f};
    Vec3f ior_rgb{0.18f, 0.42f, 1.37f};
    Vec3f extinction_rgb{3.42f, 2.35f, 1.77f};
    float roughness{0.15f};
    float anisotropy{0.0f};
    float rotation{0.0f};
    float thin_film_thickness{0.0f};
    float thin_film_ior{1.33f};
    std::string distribution{"MULTI_GGX"};
};

struct ThinFilmMaterialParams {
    std::string name{"ThinFilm"};
    bool metallic_substrate{false};
    bool transmissive{false};
    Vec3f base_color{0.85f, 0.85f, 0.85f};
    Vec3f edge_tint{0.9f, 0.9f, 0.9f};
    float roughness{0.05f};
    float base_ior{1.5f};
    float film_thickness_nm{450.0f};
    float film_ior{1.38f};
    float dispersion_abbe{0.0f};
};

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

struct RandomWalkSssParams {
    std::string name{"RandomWalkSSS"};
    Vec3f color{0.85f, 0.55f, 0.45f};
    float scale{0.02f};
    Vec3f radius{1.0f, 0.35f, 0.2f};
    float ior{1.4f};
    float roughness{0.8f};
    float anisotropy{0.0f};
    bool principled{false};
};

struct EmissiveMaterialParams {
    std::string name{"Emission"};
    Vec3f color{1.0f, 1.0f, 1.0f};
    float strength{1.0f};
};

struct BackgroundMaterialParams {
    std::string name{"World"};
    Vec3f color{0.05f, 0.05f, 0.05f};
    float strength{1.0f};
    std::optional<contract::ImageId> environment_image;
    bool environment_is_srgb{false};
    Vec3f environment_rotation_rad{0.0f, 0.0f, 0.0f};
};

class DirectMaterialBuilder final : public ShaderGraphFrontend {
public:
    [[nodiscard]] std::string_view frontend_name() const noexcept override {
        return "direct";
    }

    [[nodiscard]] std::string_view
    frontend_description() const noexcept override {
        return "Direct typed C++/Python material builders targeting canonical ShaderGraph";
    }

    [[nodiscard]] contract::MaterialDesc build_pbr(
        const PbrMaterialParams &params) const;

    [[nodiscard]] contract::MaterialDesc build_diffuse(
        const DiffuseMaterialParams &params) const;

    [[nodiscard]] contract::MaterialDesc build_dispersive_glass(
        const DispersiveGlassParams &params) const;

    [[nodiscard]] contract::MaterialDesc build_conductor(
        const ConductorMaterialParams &params) const;

    [[nodiscard]] contract::MaterialDesc build_thin_film(
        const ThinFilmMaterialParams &params) const;

    [[nodiscard]] contract::MaterialDesc build_principled_volume(
        const PrincipledVolumeParams &params) const;

    [[nodiscard]] contract::MaterialDesc build_random_walk_sss(
        const RandomWalkSssParams &params) const;

    [[nodiscard]] contract::MaterialDesc build_emissive(
        const EmissiveMaterialParams &params) const;

    [[nodiscard]] contract::MaterialDesc build_background(
        const BackgroundMaterialParams &params) const;

    [[nodiscard]] contract::MaterialDesc build_dual_background(
        const BackgroundMaterialParams &env_params,
        const BackgroundMaterialParams &cam_params) const;
};

}// namespace psycles::compiler
