#pragma once

#include <psycles/core/math.h>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace psycles::contract {

// Finite, indexed quads with a common point index for all attributes. Seams
// duplicate attribute records after computing the frame on the welded mesh.
// The two triangles of each face use corners (0,1,2) and (0,2,3).
struct RefinedQuadMesh {
    std::vector<Vec3f> positions;
    std::vector<Vec3f> normals;
    std::vector<Vec3f> tangents;
    std::vector<Vec2f> uv;
    std::vector<std::array<std::uint32_t, 4>> quads;
};

// A static, single-material surface can retain its cage in a scene snapshot.
// The consuming renderer must evaluate the finite topology for both primary
// and indirect rays. Evaluation is per prototype, never per instance or view.
class QuadRefinement {
public:
    virtual ~QuadRefinement() noexcept = default;
    [[nodiscard]] virtual std::uint64_t quad_count() const noexcept = 0;
    [[nodiscard]] virtual RefinedQuadMesh evaluate(std::span<const Vec3f> cage_positions) const = 0;

    // Nonzero opts into concurrent, repeatable evaluation of immutable cages.
    // Include temporary topology, attributes and the returned mesh. Providers
    // with shared mutable state or unknown memory needs stay on the caller.
    [[nodiscard]] virtual std::uint64_t parallel_working_bytes(std::uint64_t) const noexcept {
        return 0u;
    }
};

} // namespace psycles::contract
