#pragma once

#include <psycles/contract/scene.h>
#include <psycles/frontend_sms/sms_scene_loader.h>
#include <span>

namespace psycles::frontend_sms::detail {

struct SubdivisionCage {
    unsigned scheme{}, level{};
    bool smooth{}, preserve_edge{}, preserve_corner{};
    std::span<const std::uint32_t> degrees, indices;
    // Vertex UVs use vertex indices. Face-varying UVs retain a separate
    // topology, including seams between values with identical coordinates.
    std::vector<Vec2f> coordinates;
    std::vector<int> corner_values;
};

// Keep a uniform level per cage so that connected faces share every edge
// and all placements continue to use one indexed prototype.
[[nodiscard]] unsigned choose_level(const contract::TriangleMeshDesc &mesh,
                                    const SubdivisionCage &cage,
                                    std::span<const Mat4f> placements,
                                    const contract::CameraDesc &camera,
                                    const SmsLoadOptions::Adaptive &view,
                                    SmsLoadStats &stats);

struct RefinedQuads {
    std::vector<std::array<std::uint32_t, 4>> faces, uv_faces;
    std::vector<Vec2f> coordinates;
};

[[nodiscard]] std::shared_ptr<const contract::QuadRefinement>
defer_quads(SubdivisionCage cage, bool left_handed, std::string name);

// Finite uniform refinement, not evaluation on the limit surface. Positions
// and vertex attributes are replaced in-place. Winding is applied at fan
// triangulation, after interpolation in the original topology.
[[nodiscard]] RefinedQuads refine_mesh(contract::TriangleMeshDesc &mesh, SubdivisionCage cage);

} // namespace psycles::frontend_sms::detail
