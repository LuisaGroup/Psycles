#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/integrators/transport/volume/majorant/overlap.h> through the Psycles::luisa target."
#endif

#include <cstdint>

#include <psycles/render/integrators/transport/volume/majorant/traversal.h>
#include <psycles/render/integrators/transport/volume/stack.h>

namespace psycles::render {

struct VolumeMajorantEntrySpace {
    Float3 ray_origin;
    Float3 ray_direction;
    Float object_density;
};

struct VolumeMajorantRuntimeExtrema {
    Float minimum;
    Float maximum;
};

// Host-stage polymorphic boundary for object/world coordinates and the
// runtime extrema policy. The default extrema method is the common Cycles
// camera/no-Light-Path path. A production subclass can emit the exact
// interval re-evaluation for dynamic Light Path nodes without changing the
// overlap measure.
class VolumeMajorantEntryProvider {

  public:
    virtual ~VolumeMajorantEntryProvider() noexcept =
        default;

    [[nodiscard]] virtual VolumeMajorantEntrySpace
    entry_space(
        const VolumeStackEntry &entry,
        Float3 world_ray_origin,
        Float3 world_ray_direction) const noexcept = 0;

    [[nodiscard]] virtual VolumeMajorantRuntimeExtrema
    extrema(
        const VolumeStackEntry &entry,
        const VolumeMajorantLeaf &leaf,
        Float object_density,
        Float shade_offset,
        Float3 world_ray_origin,
        Float3 world_ray_direction) const noexcept;
};

struct VolumeMajorantSegment {
    Float minimum;
    Float maximum;
    Float sigma_minimum;
    Float sigma_maximum;
    UInt object;
    UInt shader;
    UInt node;
    Bool valid;
    Bool no_overlap;
    Bool lookup_complete;
};

// Host-stage interface consumed by the heterogeneous candidate walker.
// Implementations emit a monotone, finite segment sequence into the Luisa
// AST. Keeping this boundary abstract lets the transport state machine remain
// independent of hierarchy storage and gives regressions a device-side
// segment fixture without duplicating the ordered-overlap implementation.
class VolumeMajorantSegmentSequence {

  public:
    virtual ~VolumeMajorantSegmentSequence() noexcept =
        default;

    [[nodiscard]] virtual VolumeMajorantSegment
    current() const noexcept = 0;

    [[nodiscard]] virtual Bool advance(
        Float shade_offset) noexcept = 0;
};

// Exact ordered reduction of the per-entry Cycles hierarchical DDA states.
// One selected traversal persists across segments; every other stack entry is
// reconstructed at the new minimum. Extrema are accumulated in stack order,
// and <= selection deliberately makes the last equal endpoint active.
//
// The resource buffers must be nonempty. Declared counts are checked before
// every dynamic range and root-node lookup; hierarchy topology is validated
// before upload. Missing or malformed coverage invalidates the segment rather
// than silently treating a medium as zero.
class VolumeMajorantOverlapTraversal final
    : public VolumeMajorantSegmentSequence {

  private:
    struct RootLookup {
        luisa::compute::Var<
            VolumeMajorantRootGpu> root;
        Bool found;
    };

    luisa::compute::Expr<
        luisa::compute::Buffer<
            VolumeMajorantNodeGpu>> _nodes;
    luisa::compute::Expr<
        luisa::compute::Buffer<
            VolumeMajorantRootGpu>> _roots;
    luisa::compute::Expr<
        luisa::compute::Buffer<
            VolumeMajorantRootRangeGpu>> _ranges;
    std::uint32_t _node_count;
    std::uint32_t _root_count;
    std::uint32_t _range_count;
    std::uint32_t _world_range;
    const VolumeStack &_stack;
    const VolumeMajorantEntryProvider &_provider;
    Float3 _world_ray_origin;
    Float3 _world_ray_direction;
    Float _ray_maximum;

    VolumeMajorantTraversal _active;
    VolumeStackEntry _active_entry;
    Float _active_object_density;
    Float _sigma_minimum;
    Float _sigma_maximum;
    Bool _active_valid;
    Bool _no_overlap;
    Bool _lookup_complete;

    [[nodiscard]] RootLookup _find_root(
        const VolumeStackEntry &entry)
        const noexcept;
    void _select_entry(
        Bool condition,
        const VolumeStackEntry &entry,
        Float object_density) noexcept;
    [[nodiscard]] Bool _setup(
        Float shade_offset) noexcept;

  public:
    VolumeMajorantOverlapTraversal(
        luisa::compute::Expr<
            luisa::compute::Buffer<
                VolumeMajorantNodeGpu>> nodes,
        luisa::compute::Expr<
            luisa::compute::Buffer<
                VolumeMajorantRootGpu>> roots,
        luisa::compute::Expr<
            luisa::compute::Buffer<
                VolumeMajorantRootRangeGpu>> ranges,
        std::uint32_t node_count,
        std::uint32_t root_count,
        std::uint32_t range_count,
        std::uint32_t world_range,
        const VolumeStack &stack,
        const VolumeMajorantEntryProvider &provider,
        Float3 world_ray_origin,
        Float3 world_ray_direction,
        Float ray_minimum,
        Float ray_maximum,
        Float shade_offset) noexcept;

    [[nodiscard]] VolumeMajorantSegment
    current() const noexcept override;
    // Cycles draws one shade offset from the current tracking RNG state for
    // every setup/advance operation. All roots visited by that operation
    // share the value; the caller advances the RNG only after a candidate
    // collision and supplies the next value here.
    [[nodiscard]] Bool advance(
        Float shade_offset) noexcept override;
};

}// namespace psycles::render

LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(
    psycles::render::VolumeMajorantEntrySpace)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(
    psycles::render::VolumeMajorantRuntimeExtrema)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(
    psycles::render::VolumeMajorantSegment)
