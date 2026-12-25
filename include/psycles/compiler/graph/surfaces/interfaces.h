#pragma once

#include <psycles/scene/shader_graph.h>

#include <string>

namespace psycles::compiler {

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

namespace surfaces {

[[nodiscard]] scene::OutputRef glass(
    scene::ShaderGraph &graph, const DispersiveGlassParams &params);

[[nodiscard]] scene::OutputRef conductor(
    scene::ShaderGraph &graph, const ConductorMaterialParams &params);

[[nodiscard]] scene::OutputRef thin_film(
    scene::ShaderGraph &graph, const ThinFilmMaterialParams &params);

} // namespace surfaces
} // namespace psycles::compiler
