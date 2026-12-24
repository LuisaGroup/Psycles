#pragma once

#include <psycles/core/math.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace Ptex {
inline namespace v2_4 {}
}

namespace psycles::adapter::usd {

struct PtexDisplacementTerm {
    std::filesystem::path ptex_path;
};

struct PtexDisplacementSpec {
    bool enabled{false};
    float amount{0.0f};
    int remap_mode{2};
    float center{0.5f};
    float height{1.0f};
    float depth{1.0f};
    std::vector<PtexDisplacementTerm> multiply_terms;
};

// A second texture lookup can have a different interpolation domain
// and different seam indices. Keep all channels on the same tessellation.
struct SubdivisionUV {
    enum class Domain { face_varying, vertex, varying };
    std::span<const Vec2f> corners;
    std::span<const int> indices;
    Domain domain{Domain::face_varying};
};

struct CatmullClarkInput {
    std::span<const Vec3f> positions;
    std::span<const int> face_vertex_counts;
    std::span<const int> face_vertex_indices;
    std::span<const int> crease_indices;
    std::span<const int> crease_lengths;
    std::span<const float> crease_sharpnesses;
    std::span<const int> corner_indices;
    std::span<const float> corner_sharpnesses;
    std::span<const std::uint32_t> face_ptex_ids;
    std::span<const Vec2f> corner_uvs;
    std::span<const SubdivisionUV> additional_uvs;
    std::string_view interpolate_boundary{"edgeAndCorner"};
    bool is_left_handed{false};
    bool transpose_ptex_uvs{false};
    int subdiv_level{0};
    bool compute_limit_normals{true};
    bool flat_cage{false};
    PtexDisplacementSpec displacement{};
    void *ptex_cache{nullptr};
};

struct CatmullClarkOutput {
    std::vector<Vec3f> positions;
    std::vector<std::uint32_t> face_vertex_counts;
    std::vector<std::uint32_t> face_vertex_indices;
    std::vector<std::uint32_t> face_ptex_ids;
    // {u0, v0, u1, v1} for each quad face (corners (u0,v0), (u1,v0), (u1,v1), (u0,v1)).
    std::vector<std::array<float, 4u>> face_ptex_uv_bounds;
    // Per-corner shading normals matching face_vertex_indices, empty when flat cage.
    std::vector<Vec3f> corner_normals;
    std::vector<std::uint8_t> face_smooth;
    std::vector<std::uint32_t> face_source_indices;
    std::vector<Vec2f> corner_uvs;
    std::vector<std::vector<Vec2f>> additional_uvs;
    // Non-uniform facets do not span axis-aligned rectangles in parameter space.
    std::vector<Vec2f> corner_parameters;
};

[[nodiscard]] bool subdivide_catmull_clark(
    const CatmullClarkInput &input,
    CatmullClarkOutput &output);

} // namespace psycles::adapter::usd
