#pragma once

#include "catmull_clark_subdiv.h"

#include <string>

namespace psycles::frontend_usd {

// The full camera gate is independent of a render crop and the sample schedule.
// One set of rates is shared by all placements of the same prototype.
struct SubdivisionView {
    Mat4f world_to_camera;
    float focal_pixels{};
    float near_clip{};
    float gate_cosine{};
    float tan_x{}, tan_y{}, lens_radius{};
};

struct AdaptiveSubdivision {
    enum class UV { face_varying, vertex, varying };
    SubdivisionView view;
    std::span<const Mat4f> placements;
    float pixel_error{0.5f};
    std::span<const int> holes;
    std::span<const int> uv_indices;
    UV uv_domain{UV::face_varying};
    std::string_view face_varying_linear{"cornersPlus1"};
    bool smooth_triangles{};
    bool parallel_faces{};
    // Segment counts, not logarithmic subdivision levels. Zero disables
    // the offscreen policy. The minimum is shared by all placements.
    int outside_rate{};
    int minimum_rate{1};
};

struct AdaptiveSubdivisionStats {
    std::uint64_t meshes{};
    std::uint64_t faces{};
    std::uint64_t triangles{};
    std::uint64_t varying_rate_faces{};
    std::uint64_t outside_faces{};
    std::uint32_t max_edge_rate{};
};

// Evaluate each base face at a conforming set of limit-surface coordinates.
// The caller owns material bindings, transforms, winding and UV channel names.
[[nodiscard]] bool tessellate_catmull_clark(
    const CatmullClarkInput &mesh, const AdaptiveSubdivision &settings,
    CatmullClarkOutput &output, AdaptiveSubdivisionStats &stats, std::string &error);

} // namespace psycles::frontend_usd
