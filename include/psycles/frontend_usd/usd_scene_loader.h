#pragma once

#include <psycles/contract/render.h>
#include <psycles/contract/scene.h>
#include <psycles/frontend_usd/usd_space.h>
#include <psycles/frontend_usd/usda_parser.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace psycles::frontend_usd {

struct UsdLoadResult {
    bool ok{false};
    UsdStageSpace space{};
    std::vector<std::string> diagnostics;
};

struct UsdDeltaUpdate {
    bool committed{false};
    contract::SceneDelta delta;
    std::uint64_t changes{0u};
    std::optional<contract::SceneUpdateResult> compiled_result;
    std::vector<std::string> diagnostics;
};

class UsdSceneSession {
private:
    contract::SceneDatabase _database;
    UsdStageSpace _space{};
    std::uint64_t _next_id{1u};
    std::map<std::string, contract::MaterialId, std::less<>> _material_ids;
    std::map<std::string, contract::ImageId, std::less<>> _image_ids;
    std::map<std::string, contract::GeometryId, std::less<>> _geometry_ids;
    std::map<std::string, contract::InstanceId, std::less<>> _instance_ids;
    std::map<std::string, contract::LightId, std::less<>> _light_ids;
    std::map<std::string, contract::CameraId, std::less<>> _camera_ids;

public:
    [[nodiscard]] const contract::SceneDatabase &database() const noexcept {
        return _database;
    }

    [[nodiscard]] const contract::SceneSnapshot &snapshot() const noexcept {
        return _database.snapshot();
    }

    [[nodiscard]] const UsdStageSpace &stage_space() const noexcept {
        return _space;
    }

    [[nodiscard]] std::optional<contract::InstanceId> find_instance(
        std::string_view prim_path) const noexcept;

    [[nodiscard]] std::optional<contract::LightId> find_light(
        std::string_view prim_path) const noexcept;

    [[nodiscard]] std::optional<contract::CameraId> find_camera(
        std::string_view prim_path) const noexcept;

    [[nodiscard]] std::optional<contract::MaterialId> find_material(
        std::string_view prim_path) const noexcept;

    [[nodiscard]] UsdLoadResult load_usda_stage(
        const UsdaStage &stage,
        const std::filesystem::path &asset_base_dir = {});

    [[nodiscard]] UsdLoadResult load_usda_string(
        std::string_view usda_text,
        const std::filesystem::path &asset_base_dir = {});

    [[nodiscard]] UsdLoadResult load_usda_file(
        const std::filesystem::path &usda_path);

    [[nodiscard]] UsdDeltaUpdate update_prim_transform(
        std::string_view prim_path,
        const Mat4f &usd_world_transform,
        contract::CompiledScene *compiled = nullptr);

    [[nodiscard]] UsdDeltaUpdate update_light(
        std::string_view light_path,
        Vec3f color,
        float intensity,
        float exposure = 0.0f,
        contract::CompiledScene *compiled = nullptr);

    [[nodiscard]] UsdDeltaUpdate update_camera(
        std::string_view camera_path,
        const Mat4f &usd_world_transform,
        std::optional<float> focal_length_mm = std::nullopt,
        contract::CompiledScene *compiled = nullptr);
};

}// namespace psycles::frontend_usd
