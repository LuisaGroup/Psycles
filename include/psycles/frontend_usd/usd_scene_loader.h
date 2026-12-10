#pragma once

#include <psycles/contract/render.h>
#include <psycles/contract/scene.h>
#include <psycles/frontend_usd/usd_space.h>
#include <psycles/frontend_usd/usda_parser.h>

#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace psycles::frontend_usd {

struct UsdLoadOptions {
    bool include_point_instancers{false};
    bool include_curves{false};
    bool include_volumes{false};
    bool enable_ptex_textures{false};
    bool enable_displacement{false};
    int subdiv_level{0};
    bool flat_cage{false};
    bool load_payloads{true};
    bool merge_static_meshes{true};
    std::uint32_t static_merge_max_tris{500000u};
    std::uint32_t texture_limit{2048u};
    std::string camera_name;
    std::string element_filter;
    std::string curves_elements;
    std::string instancers_elements;
    std::optional<Vec3f> debug_foliage_color;
    bool albedo_only_override{false};
    bool raw_ptex_only_override{false};
};

struct UsdLoadStats {
    double parse_ms{};
    std::uint64_t logical_meshes{};
    std::uint64_t logical_triangles{};
    std::uint64_t logical_curves{};
    std::uint64_t logical_volumes{};
    std::uint64_t logical_point_instancers{};
    std::uint64_t logical_point_instances{};
    std::uint64_t emitted_geometries{};
    std::uint64_t emitted_instances{};
    std::uint64_t emitted_triangles{};
    std::uint64_t emitted_materials{};
    std::uint64_t emitted_images{};
    std::uint64_t emitted_lights{};
    std::uint64_t emitted_cameras{};
    std::uint64_t skipped_point_instancers{};
    std::uint64_t skipped_curves{};
    std::uint64_t skipped_volumes{};
    std::vector<std::string> unknown_shader_ids;
};

struct UsdLoadResult {
    bool ok{false};
    UsdStageSpace space{};
    std::vector<std::string> diagnostics;
    UsdLoadStats stats{};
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

    [[nodiscard]] UsdLoadResult load_usd_file(
        const std::filesystem::path &usd_path,
        const UsdLoadOptions &options = {});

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

[[nodiscard]] bool inspect_usd_prims(
    const std::filesystem::path &usd_path,
    std::string_view element_filter,
    std::ostream &out,
    std::string *error = nullptr);

[[nodiscard]] bool inspect_ptex_file(
    const std::filesystem::path &ptex_path,
    std::ostream &out,
    std::string *error = nullptr);

}// namespace psycles::frontend_usd
