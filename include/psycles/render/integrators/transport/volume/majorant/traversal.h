#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/integrators/transport/volume/majorant/traversal.h> through the Psycles::luisa target."
#endif

#include <psycles/core/device/types.h>
#include <psycles/render/integrators/transport/volume/majorant/hierarchy.h>

namespace psycles::render {

using namespace core::device::types;

class VolumeMajorantOverlapTraversal;

struct VolumeMajorantLeaf {
    Float minimum;
    Float maximum;
    Float sigma_minimum;
    Float sigma_maximum;
    UInt node;
    Bool valid;
};

// Single-octree hierarchical DDA matching the current Cycles bitwise [1, 2)
// traversal. Overlapping-stack reduction is deliberately a separate
// component; this object owns only one root and its adjacent-leaf sequence.
class VolumeMajorantTraversal {

  private:
    luisa::compute::Expr<
        luisa::compute::Buffer<
            VolumeMajorantNodeGpu>> _nodes;
    UInt _root_node;
    UInt _node;
    Float _ray_maximum;
    Float _support_begin;
    Float _support_end;
    Float _minimum;
    Float _maximum;
    Float3 _ray_origin;
    Float3 _ray_direction;
    luisa::compute::UInt3 _current_position;
    UInt _scale;
    UInt _next_scale;
    UInt _octant_mask;
    Bool _hierarchical;
    Bool _valid;

    VolumeMajorantTraversal(
        luisa::compute::Expr<
            luisa::compute::Buffer<
                VolumeMajorantNodeGpu>> nodes,
        Float ray_maximum) noexcept;

    [[nodiscard]] UInt _octant() const noexcept;
    void _descend() noexcept;
    [[nodiscard]] Float3 _floor_position()
        const noexcept;
    [[nodiscard]] Float _intersect_leaf()
        noexcept;
    void _select_from(
        Bool condition,
        const VolumeMajorantTraversal &source)
        noexcept;

    friend class VolumeMajorantOverlapTraversal;

  public:
    VolumeMajorantTraversal(
        luisa::compute::Expr<
            luisa::compute::Buffer<
                VolumeMajorantNodeGpu>> nodes,
        const luisa::compute::Var<
            VolumeMajorantRootGpu> &root,
        Float3 ray_origin,
        Float3 ray_direction,
        Float ray_minimum,
        Float ray_maximum) noexcept;

    [[nodiscard]] VolumeMajorantLeaf
    current() const noexcept;

    // Advances to the adjacent leaf, or to the root-majorant tail used by
    // Cycles when a still-active implicit medium extends beyond its bbox.
    // Proven compact fields instead expose vacuum segments outside support.
    [[nodiscard]] Bool advance() noexcept;
};

}// namespace psycles::render

LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(
    psycles::render::VolumeMajorantLeaf)
