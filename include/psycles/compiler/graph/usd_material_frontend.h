#pragma once

#include <psycles/compiler/graph/shader_frontend.h>
#include <psycles/scene/scene.h>

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace psycles::compiler {

struct UsdShaderAsset {
    std::string path;
};

using UsdShaderValue = std::variant<
    float,
    double,
    std::int64_t,
    bool,
    Vec2f,
    Vec3f,
    std::string,
    UsdShaderAsset,
    Vec4f>;

struct UsdShaderConnection {
    std::string node;
    std::string output;
};

struct UsdShaderInput {
    std::optional<UsdShaderValue> value;
    std::optional<UsdShaderConnection> connection;
};

struct UsdShaderNode {
    std::string name;
    std::string shader_id;
    std::map<std::string, UsdShaderInput, std::less<>> inputs;
};

struct UsdShaderNetwork {
    std::string material_name{"UsdMaterial"};
    std::optional<UsdShaderConnection> surface_output;
    std::optional<UsdShaderConnection> volume_output;
    std::optional<UsdShaderConnection> displacement_output;
    std::map<std::string, UsdShaderInput, std::less<>> material_inputs;
    std::vector<UsdShaderNode> nodes;

    [[nodiscard]] UsdShaderNode *find_node(std::string_view node_name) noexcept;
    [[nodiscard]] const UsdShaderNode *find_node(
        std::string_view node_name) const noexcept;
    UsdShaderNode &add_node(std::string name, std::string shader_id);
};

using UsdImageResolver = std::function<std::optional<contract::ImageId>(
    std::string_view asset_path,
    contract::ImageColorSpace color_space)>;

// Affects only the thin dielectric reflection and transmission lobes.
// Coating, fuzz, material coverage and path depth are independent.
enum class OpenPbrThinScattering : std::uint8_t { multi, single, cycles };

struct UsdMaterialLowerOptions {
    bool enable_ptex_textures{false};
    float meters_per_unit{1.0f};
    bool albedo_only_override{false};
    bool raw_ptex_only_override{false};
    bool strict{false};
    bool stage_y_up{true};
    contract::ImageColorSpace exr_color_space{contract::ImageColorSpace::linear};
    // Path tracing evaluates geometric visibility. Enable only to reproduce
    // baked diffuseColor * occlusion in assets that deliberately rely on it.
    bool multiply_baked_occlusion{false};
    OpenPbrThinScattering open_pbr_thin_scattering{OpenPbrThinScattering::multi};
    // Optional resolver for shader-defined missing tiles. UsdUVTexture
    // supplies its fallback input, and MDL texture lookups supply zero.
    std::function<std::optional<contract::ImageId>(
        std::string_view, contract::ImageColorSpace, Vec4f)> resolve_uv_texture;
};

class UsdMaterialFrontend final : public ShaderGraphFrontend {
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

    [[nodiscard]] ShaderFrontendResult lower(
        const UsdShaderNetwork &network,
        const UsdImageResolver &image_resolver = {}) const;

    [[nodiscard]] ShaderFrontendResult lower(
        const UsdShaderNetwork &network,
        const UsdImageResolver &image_resolver,
        const UsdMaterialLowerOptions &options) const;
};

}// namespace psycles::compiler
