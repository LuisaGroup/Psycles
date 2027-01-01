#pragma once

#include <psycles/bridge/usd/graph/builder.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/bridge/usd/import/space.h>
#include <psycles/bridge/usd/import/usda_parser.h>

#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace psycles::adapter::usd {

namespace stage_detail {
struct ShaderArchive;
}

enum class UsdMaterialPurpose : std::uint8_t { all, preview, full };

struct UsdCurveUvPair {
    std::string u;
    std::string v;
};

struct UsdLoadOptions {
    bool include_point_instancers{false};
    bool include_curves{false};
    bool include_volumes{false};
    std::uint32_t volume_grid_max_dim{512u}; // 0 preserves the original axis-aligned lattice.
    bool enable_ptex_textures{false};
    bool enable_displacement{false};
    int subdiv_level{0};
    bool flat_cage{false};
    bool load_payloads{true};
    bool merge_static_meshes{true};
    // Reuse identical immutable prototype payloads across distinct placements.
    // Regular meshes can also share storage when static merging is disabled.
    bool share_identical_meshes{false};
    std::uint32_t static_merge_max_tris{500000u};
    std::string camera_name;
    std::string element_filter;
    std::string curves_elements;
    std::string instancers_elements;
    float pi_cull_frustum_margin_deg{-1.0f};
    bool pi_spatial_batch{true};
    std::uint64_t pi_bake_max_tris_per_pi{2'000'000ull};
    std::uint32_t pi_bake_max_tris_per_instance{128u};
    std::uint32_t pi_patch_target_tris{250'000u};
    std::uint64_t pi_nested_proto_bake_max_tris{8'000'000ull};
    bool pi_nested_fit_budget{false};
    std::uint64_t pi_max_instances_per_pi{0ull};
    std::uint32_t tlas_instance_limit{16777215u};
    std::string dump_material_substr;
    std::string no_shadow_elements;
    std::string caustics_casters;
    std::string caustics_receivers;
    std::string caustics_lights;
    std::string photon_only_lights;
    std::string disable_lights;
    std::optional<Vec3f> debug_material_color;
    std::string debug_material_match;
    bool albedo_only_override{false};
    bool raw_ptex_only_override{false};
    std::string reconcile_json_path;
    bool lossless_pi_partition{false};
    std::uint64_t pi_partition_threshold{50000ull};
    std::uint32_t pi_partition_max_cells{256u};
    std::uint32_t pi_partition_max_insts_per_cell{393216u};
    std::uint32_t pi_partition_page_records{};
    UsdMaterialPurpose material_purpose{UsdMaterialPurpose::all};
    // Only affects the primary ray on unmarked finite analytic lights.
    bool default_light_camera_visibility{true};
    std::optional<double> time_code;
    bool enable_depth_of_field{true};
    bool explicit_depth_of_field{false};
    bool strict{false};
    scene::ImageColorSpace exr_color_space{scene::ImageColorSpace::linear};
    bool multiply_baked_occlusion{false};
    graph::OpenPbrThinScattering open_pbr_thin_scattering{graph::OpenPbrThinScattering::multi};
    // Display width / height including pixel aspect, independent of a crop.
    // When set, expand the aperture to retain the entire authored camera gate.
    std::optional<double> camera_fit_aspect;
    // Opt in to supported lens metadata on the composed USD camera.
    bool use_authored_camera_model{false};
    // Keep the OpenUSD stage and animated prim tables resident for advance_frame().
    bool retain_stage_for_animation{false};
    // Explicit source for missing curve st. Never supersedes an authored st.
    std::optional<UsdCurveUvPair> curve_uv_pair;
    // Optional limit-surface tessellation. Pixel spacing uses the entire film.
    bool adaptive_subdivision{false};
    // With adaptive subdivision, retain the regular mesh rate outside
    // the full camera gate unless explicitly requesting adaptive rates.
    bool adaptive_offscreen{false};
    std::uint32_t film_width{};
    std::uint32_t film_height{};
    float subdivision_pixel_error{0.5f};
};

struct UsdReconcilePiEntry {
    std::string path;
    std::uint64_t raw_instances{};
    std::uint64_t authored_masked{};
    std::uint64_t active_depth0{};
    std::uint64_t nested_active{};
    std::uint64_t draw_items{};
    std::uint64_t renderer_culled{};
    std::uint64_t renderer_capped{};
    std::uint64_t skipped_empty_proto{};
    std::uint64_t skipped_invalid_proto_index{};
    std::uint64_t geometry_substitutions{};
    std::string depth0_sum_hex;
    std::string depth0_xor_hex;
    std::string nested_sum_hex;
    std::string nested_xor_hex;
};

struct UsdShaderFileStats {
    std::uint64_t files_read{};
    std::uint64_t documents_parsed{};
    std::uint64_t documents_reused{};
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
    std::uint64_t unsupported_curves{};
    std::uint64_t emitted_curves{};
    std::uint64_t emitted_curve_geometries{};
    std::uint64_t emitted_pi_instances{};
    std::uint64_t culled_pi_instances{};
    std::uint64_t authored_masked_pi_instances{};
    std::uint64_t renderer_culled_pi_instances{};
    std::uint64_t renderer_capped_pi_instances{};
    std::uint64_t skipped_empty_proto_instances{};
    std::uint64_t skipped_invalid_proto_index_instances{};
    std::uint64_t geometry_substitutions{};
    std::uint64_t partitioned_pi_instances{};
    std::uint64_t partitioned_cells{};
    std::uint64_t partitioned_templates{};
    std::uint64_t nested_pi_occurrences{};
    std::uint64_t skipped_volumes{};
    std::vector<UsdReconcilePiEntry> reconcile_pis;
    std::vector<std::string> unknown_shader_ids;
    UsdShaderFileStats mdl;
    UsdShaderFileStats material_x;
};

struct UsdStageTiming {
    bool has_time_range{false};
    double start_time_code{0.0};
    double end_time_code{0.0};
    double time_codes_per_second{24.0};
    double frames_per_second{24.0};
};

struct UsdLoadResult {
    bool ok{false};
    UsdStageSpace space{};
    UsdStageTiming timing{};
    std::vector<std::string> diagnostics;
    UsdLoadStats stats{};
};

struct UsdDeltaUpdate {
    bool committed{false};
    scene::SceneDelta delta;
    std::uint64_t changes{0u};
    std::optional<scene::SceneUpdateResult> compiled_result;
    std::vector<std::string> diagnostics;
};

class UsdSceneSession {
private:
    struct StageImport;
    scene::SceneDatabase _database;
    UsdStageSpace _space{};
    UsdStageTiming _timing{};
    std::uint64_t _next_id{1u};
    std::shared_ptr<void> _retained_openusd;
    // Immutable documents referenced by the last successful OpenUSD import.
    std::shared_ptr<const stage_detail::ShaderArchive> _shader_archive;
    std::map<std::string, scene::MaterialId, std::less<>> _material_ids;
    std::map<std::string, scene::ImageId, std::less<>> _image_ids;
    std::map<std::string, scene::GeometryId, std::less<>> _geometry_ids;
    std::map<std::string, scene::InstanceId, std::less<>> _instance_ids;
    std::map<std::string, scene::LightId, std::less<>> _light_ids;
    std::map<std::string, scene::CameraId, std::less<>> _camera_ids;

public:
    [[nodiscard]] const scene::SceneDatabase &database() const noexcept {
        return _database;
    }

    [[nodiscard]] const scene::SceneSnapshot &snapshot() const noexcept {
        return _database.snapshot();
    }

    // A one-shot compiler owns the arrays. Discard the session's stage,
    // lookup tables and update history together with the consumed database.
    [[nodiscard]] scene::SceneSnapshot take_snapshot() && {
        auto owned = std::move(_database).take_snapshot();
        *this = UsdSceneSession{};
        return owned;
    }

    [[nodiscard]] const UsdStageSpace &stage_space() const noexcept {
        return _space;
    }

    [[nodiscard]] UsdStageTiming stage_timing() const noexcept {
        return _timing;
    }

    [[nodiscard]] std::optional<scene::InstanceId> find_instance(
        std::string_view prim_path) const noexcept;

    [[nodiscard]] std::optional<scene::LightId> find_light(
        std::string_view prim_path) const noexcept;

    [[nodiscard]] std::optional<scene::CameraId> find_camera(
        std::string_view prim_path) const noexcept;

    [[nodiscard]] std::optional<scene::MaterialId> find_material(
        std::string_view prim_path) const noexcept;

    [[nodiscard]] UsdLoadResult load_usda_stage(
        const UsdaStage &stage,
        const std::filesystem::path &asset_base_dir = {},
        bool use_authored_camera_model = false);

    [[nodiscard]] UsdLoadResult load_usda_string(
        std::string_view usda_text,
        const std::filesystem::path &asset_base_dir = {},
        bool use_authored_camera_model = false);

    [[nodiscard]] UsdLoadResult load_usda_file(
        const std::filesystem::path &usda_path,
        bool use_authored_camera_model = false);

    [[nodiscard]] UsdLoadResult load_usd_file(
        const std::filesystem::path &usd_path,
        const UsdLoadOptions &options = {});

    [[nodiscard]] UsdDeltaUpdate update_prim_transform(
        std::string_view prim_path,
        const Mat4f &usd_world_transform,
        scene::CompiledScene *compiled = nullptr);

    [[nodiscard]] UsdDeltaUpdate update_light(
        std::string_view light_path,
        Vec3f color,
        float intensity,
        float exposure = 0.0f,
        scene::CompiledScene *compiled = nullptr);

    [[nodiscard]] UsdDeltaUpdate update_camera(
        std::string_view camera_path,
        const Mat4f &usd_world_transform,
        std::optional<float> focal_length_mm = std::nullopt,
        scene::CompiledScene *compiled = nullptr);

    [[nodiscard]] UsdDeltaUpdate advance_frame(
        double time_code,
        scene::CompiledScene *compiled = nullptr);
};

[[nodiscard]] bool inspect_usd_prims(
    const std::filesystem::path &usd_path,
    std::string_view element_filter,
    std::ostream &out,
    std::string *error = nullptr,
    UsdMaterialPurpose material_purpose = UsdMaterialPurpose::all,
    std::optional<double> time_code = std::nullopt);

[[nodiscard]] bool inspect_ptex_file(
    const std::filesystem::path &ptex_path,
    std::ostream &out,
    std::string *error = nullptr);

[[nodiscard]] bool verify_usd_reconciliation(
    const std::filesystem::path &usd_path,
    const std::filesystem::path &reconcile_json_path,
    const UsdLoadOptions &options,
    std::string *diagnostic = nullptr);

}// namespace psycles::adapter::usd
