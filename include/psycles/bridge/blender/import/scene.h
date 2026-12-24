#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

namespace psycles::adapter::blender {

enum class BlenderSceneDiagnosticSeverity : std::uint8_t {
    warning,
    error
};

struct BlenderSceneDiagnostic {
    BlenderSceneDiagnosticSeverity severity{
        BlenderSceneDiagnosticSeverity::error};
    std::string message;
};

// Blender's display transform is intentionally kept outside the linear render
// contract. It is nevertheless part of a scene bundle so standalone tools can
// produce the same view as Blender without changing the path-tracing result.
struct BlenderColorManagement {
    std::string display_device{"sRGB"};
    std::string view_transform{"Standard"};
    std::string look{"None"};
    std::string sequencer_color_space{"sRGB"};
    float exposure{};
    float gamma{1.0f};
    bool use_curve_mapping{};
};

struct BlenderSceneImport {
    std::optional<contract::SceneSnapshot> scene;
    std::uint32_t width{};
    std::uint32_t height{};
    std::uint32_t samples{};
    std::uint32_t seed{};
    bool adaptive_sampling{};
    bool denoising{};
    bool transparent_background{};
    contract::PixelFilter pixel_filter{
        contract::PixelFilter::box};
    float filter_width{1.0f};
    float pass_alpha_threshold{0.5f};
    BlenderColorManagement color_management;
    contract::PathIntegratorSettings integrator;
    std::vector<BlenderSceneDiagnostic> diagnostics;

    [[nodiscard]] bool ok() const noexcept {
        if (!scene) {
            return false;
        }
        for (const auto &diagnostic : diagnostics) {
            if (diagnostic.severity ==
                BlenderSceneDiagnosticSeverity::error) {
                return false;
            }
        }
        return true;
    }
};

// Loads the deterministic bundle emitted by tools/export_psycles_scene.py.
// Shader nodes are normalized into Psycles' typed graph contract; no shader
// value is evaluated on the host.
[[nodiscard]] BlenderSceneImport load_blender_scene_bundle(
    const std::filesystem::path &directory);

[[nodiscard]] BlenderSceneImport load_blender_scene_memory(
    std::string_view scene_json,
    std::span<const std::byte> geometry_bin,
    const std::filesystem::path &asset_base_dir = {});

}// namespace psycles::adapter::blender
