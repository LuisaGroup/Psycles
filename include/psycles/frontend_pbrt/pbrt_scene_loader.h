#pragma once

#include <psycles/contract/render.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace psycles::frontend_pbrt {

// The caller chooses whether non-identical translations (e.g. finite
// tessellation of analytic quadrics) are acceptable. Unknown dependencies,
// unimplemented features and invalid parameters are errors in both modes.
struct PbrtLoadOptions {
    bool parse_only{};
    bool require_exact{};
    std::uint32_t radial_segments{128u};
    // Optional contiguous triangle blocks for bounded acceleration builds.
    // All source triangles and all instance transforms are retained.
    std::uint32_t mesh_block_triangles{};
    // Explicit variant for uncoated rough interfaces. PBRT single scattering
    // stays the reference when this option is absent.
    bool multi_ggx{};
    // Optional compact blocks for independent surfaces. Requires a block limit.
    bool spatial_mesh_blocks{};
    // Mark supported interface and receiving meshes by their bound
    // material model, without changing the shader or triangle stream.
    bool mark_caustics{};
    // Optional sensor-space override for controlled film comparisons.
    std::optional<float> max_component_value;
    // Zero uses the file sampler count. Only affects displacement differences,
    // never camera rays, lens samples or ray differentials.
    std::uint32_t bump_samples{};
};

struct PbrtFilmSettings {
    std::string film{"rgb"}, camera{"perspective"}, sampler{"zsobol"};
    std::string integrator{"volpath"}, filter{"gaussian"}, color_space{"srgb"};
    std::string output_name;
    std::string gbuffer_coordinate_system{"camera"};
    std::uint32_t width{1280u}, height{720u}, samples{16u}, max_depth{5u};
    float iso{100.f}, shutter_open{}, shutter_close{1.f};
    float exposure{1.f};
    std::optional<contract::FilmSampleLimit> sample_limit;
    std::shared_ptr<const contract::SpectralDetector> detector;
    std::string sensor{"cie1931"};
    float white_balance{};
    bool interpolated_calibration{};
    float filter_radius{1.5f}, filter_sigma{.5f};
    [[nodiscard]] const char *sampler_label() const noexcept {
        if (sampler == "independent") { return "independent"; }
        if (sampler == "pmj02bn") { return "pmj02bn"; }
        return "tabulated_sobol";
    }
    Vec4f crop{0.f, 1.f, 0.f, 1.f};
};

struct PbrtStats {
    std::uint64_t directives{}, shapes{}, meshes{}, triangles{}, strands{}, spans{};
    std::uint64_t largest_mesh_triangles{}, second_mesh_triangles{}, largest_mesh_vertices{};
    std::uint64_t source_vertices{}, source_largest_mesh_triangles{}, split_shapes{};
    std::uint64_t persistent_vertices{}, persistent_triangles{};
    std::uint64_t curve_geometries{}, volume_grids{}, volume_instances{};
    // Source payload bytes count mesh data once, including dense grid headers.
    // Instance bytes additionally count every placement of those fields.
    std::uint64_t volume_payload_bytes{}, volume_instance_bytes{};
    std::uint64_t definitions{}, instance_uses{}, placements{}, materials{}, textures{};
    std::uint64_t lights{}, area_lights{}, infinite_lights{}, media{}, vertices{};
    std::uint64_t authored_materials{}, authored_textures{}, authored_lights{};
    std::map<std::string, std::uint64_t, std::less<>> features;
};

// Runs map block-local primitive ordinals to the final triangle stream of
// the source shape (after subdivision/displacement, before partitioning).
// No float conversion is used, including on meshes with >2^24 triangles.
struct PbrtSourceRun {
    std::uint32_t local{}, source{};
    bool operator==(const PbrtSourceRun &) const = default;
};

struct PbrtMeshBlock {
    std::uint64_t shape{}, geometry{}, first_triangle{}, triangles{};
    // Empty for a single contiguous range. Otherwise begins with local=0.
    std::vector<PbrtSourceRun> source_runs;
    [[nodiscard]] std::uint64_t source_triangle(std::uint64_t local) const {
        if (local>=triangles) { throw std::out_of_range("PBRT mesh block triangle"); }
        if (source_runs.empty()) { return first_triangle+local; }
        const auto next=std::upper_bound(source_runs.begin(),source_runs.end(),local,
            [](std::uint64_t i,const PbrtSourceRun &r) { return i<r.local; });
        const auto &run=*std::prev(next);
        return run.source + (local-run.local);
    }
};

struct PbrtLoadResult {
    bool parsed{}, assets_ok{}, built{}, ok{};
    PbrtStats stats;
    PbrtFilmSettings settings;
    std::vector<PbrtMeshBlock> mesh_blocks;
    // Absolute source and asset paths. The filename on Film is an output,
    // never a dependency and never an instruction to write into the corpus.
    std::vector<std::filesystem::path> dependencies;
    std::vector<std::string> diagnostics;
    std::vector<std::string> approximations;
    std::vector<std::string> missing;
};

class PbrtSceneSession {
    contract::SceneDatabase _database;
public:
    [[nodiscard]] const contract::SceneDatabase &database() const noexcept { return _database; }
    [[nodiscard]] const contract::SceneSnapshot &snapshot() const noexcept { return _database.snapshot(); }

    // A failed load or a parse-only inspection preserves the current scene.
    [[nodiscard]] PbrtLoadResult load_pbrt_file(const std::filesystem::path &path,
                                               const PbrtLoadOptions &options = {});
};

} // namespace psycles::frontend_pbrt
