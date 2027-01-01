#pragma once

#include <psycles/scene/scene.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace psycles::adapter::smaray {

struct SmarayLoadOptions {
    std::string camera;
    // Explicit shot overrides use exact source paths. An empty set loads all objects.
    std::set<std::string, std::less<>> hidden_objects;
    float meters_per_unit{1.f};
    bool strict{};
    // Optional mirror for missing/failed texture keys. Valid embedded pixels
    // take precedence. Never resolve an archive key as a host absolute path.
    std::filesystem::path texture_root;
    // Explicit diagnostic/economy override. Never reduce authored levels
    // implicitly for large assets or when a dependency is unavailable.
    bool control_mesh_only{};
    // Retain compact uniform cages for a consumer supporting indexed quads.
    bool defer_uniform_quads{};
    // Optional screen-error refinement. Use the whole film and the selected
    // camera, never a render window. Authored levels remain lower bounds.
    struct Adaptive {
        std::uint32_t width{}, height{};
        float pixel_error{0.25f};
    };
    std::optional<Adaptive> adaptive;
};

[[nodiscard]] bool subdivision_available() noexcept;

struct SmarayLoadStats {
    std::uint32_t version{};
    std::uint64_t file_bytes{};
    std::uint64_t parsed_bytes{};
    std::uint64_t mesh_records{};
    std::uint64_t vertices{};
    std::uint64_t polygons{};
    std::uint64_t corners{};
    std::uint64_t triangles{};
    std::uint64_t left_handed_meshes{};
    std::uint64_t face_varying_uv_meshes{};
    std::uint64_t subdivision_meshes{};
    std::uint64_t adaptive_evaluated{}, adaptive_raised{}, adaptive_offscreen{};
    std::uint64_t adaptive_extra_triangles{};
    std::uint32_t adaptive_max_level{};
    std::uint64_t refined_meshes{};
    std::uint64_t deferred_meshes{};
    std::uint64_t deferred_triangles{};
    std::uint64_t authored_triangles{};
    std::uint64_t placements{};
    std::uint64_t hidden_placements{};
    std::uint64_t incomplete_placements{};
    std::uint64_t curve_records{};
    std::uint64_t strands{};
    std::uint64_t keys{};
    std::uint64_t curve_segments{};
    std::uint64_t curve_placements{};
    std::uint64_t materials{};
    std::uint64_t texture_records{};
    std::uint64_t texture_bytes{};
    std::uint64_t udim_tiles{};
    std::uint64_t external_textures{};
    std::uint64_t lights{};
    std::uint64_t cameras{};
};

// Optional render metadata at the end of a standalone SMS stream. File
// settings never cause external files or plugins to be loaded.
struct SmarayRenderSettings {
    std::string configuration;
    std::int32_t filter{};
    float filter_radius{}, shadow_bias{};
    std::uint32_t depth{};
    bool color_management{};
    float ao_distance{}, filter_glossy{}, direct_clamp{}, indirect_clamp{};
    bool fog{};
    float fog_density{}, fog_direction{};
    std::uint32_t resource_optimization{}, photon_resolution{};
    bool photon_guide{}, infinite_samples{};
    std::int32_t data_format{};
    bool denoise{}, bloom{}, supersampling{}, lut{};
    float bloom_scale{}, bloom_intensity{}, bloom_threshold{};
};

struct SmarayLoadResult {
    bool ok{};
    SmarayLoadStats stats;
    std::vector<std::string> diagnostics;
    std::vector<std::string> aovs;
    std::optional<SmarayRenderSettings> render_settings;
};

class SmaraySceneSession {
    scene::SceneDatabase _database;
    std::map<std::string, scene::CameraId, std::less<>> _cameras;
    std::map<std::string, scene::MaterialId, std::less<>> _materials;

public:
    [[nodiscard]] const scene::SceneDatabase &database() const noexcept {
        return _database;
    }
    [[nodiscard]] const scene::SceneSnapshot &snapshot() const noexcept {
        return _database.snapshot();
    }
    [[nodiscard]] scene::SceneSnapshot take_snapshot() && {
        auto owned = std::move(_database).take_snapshot();
        _cameras.clear();
        _materials.clear();
        return owned;
    }
    [[nodiscard]] std::optional<scene::CameraId> find_camera(std::string_view name) const noexcept;
    [[nodiscard]] std::optional<scene::MaterialId> find_material(std::string_view name) const noexcept;

    // A failed load leaves the previous scene and all lookup tables intact.
    [[nodiscard]] SmarayLoadResult load_sms_file(
        const std::filesystem::path &path, const SmarayLoadOptions &options = {});
};

} // namespace psycles::adapter::smaray
