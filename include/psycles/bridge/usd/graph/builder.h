#pragma once

#include <psycles/bridge/usd/graph/network.h>
#include <psycles/compiler/graph/shader_frontend.h>
#include <psycles/scene/scene.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace psycles::adapter::usd::graph {

using ImageResolver = std::function<std::optional<scene::ImageId>(
    std::string_view asset_path,
    scene::ImageColorSpace color_space)>;

// Affects only the thin dielectric reflection and transmission lobes.
// Coating, fuzz, material coverage and path depth are independent.
enum class OpenPbrThinScattering : std::uint8_t { multi, single, cycles };

struct BuildOptions {
    bool enable_ptex_textures{false};
    float meters_per_unit{1.0f};
    bool albedo_only_override{false};
    bool raw_ptex_only_override{false};
    bool strict{false};
    bool stage_y_up{true};
    scene::ImageColorSpace exr_color_space{scene::ImageColorSpace::linear};
    // Path tracing evaluates geometric visibility. Enable only to reproduce
    // baked diffuseColor * occlusion in assets that deliberately rely on it.
    bool multiply_baked_occlusion{false};
    OpenPbrThinScattering open_pbr_thin_scattering{OpenPbrThinScattering::multi};
    // Optional resolver for shader-defined missing tiles. UsdUVTexture
    // supplies its fallback input, and MDL texture lookups supply zero.
    std::function<std::optional<scene::ImageId>(
        std::string_view, scene::ImageColorSpace, Vec4f)> resolve_uv_texture;
};

class MaterialBuilder final : public compiler::ShaderGraphFrontend {
public:
    [[nodiscard]] static constexpr bool is_open_pbr_surface(std::string_view id) noexcept {
        return id == "ND_open_pbr_surface_surfaceshader" || id == "open_pbr_surface";
    }
    [[nodiscard]] static constexpr bool is_standard_surface(std::string_view id) noexcept {
        return id == "ND_standard_surface_surfaceshader" || id == "standard_surface";
    }

    [[nodiscard]] static constexpr bool is_surface_mix(std::string_view id) noexcept {
        return id == "ND_mix_surfaceshader";
    }
    [[nodiscard]] static constexpr bool is_materialx_surface(std::string_view id) noexcept {
        return is_open_pbr_surface(id) || is_standard_surface(id) || is_surface_mix(id);
    }

    [[nodiscard]] std::string_view frontend_name() const noexcept override {
        return "usd";
    }

    [[nodiscard]] std::string_view
    frontend_description() const noexcept override {
        return "OpenUSD UsdPreviewSurface, MaterialX/OpenPBR, RenderMan, and OSL frontend";
    }

    [[nodiscard]] compiler::ShaderFrontendResult build(
        const Network &network,
        const ImageResolver &image_resolver = {}) const;

    [[nodiscard]] compiler::ShaderFrontendResult build(
        const Network &network,
        const ImageResolver &image_resolver,
        const BuildOptions &options) const;
};

}// namespace psycles::adapter::usd::graph
