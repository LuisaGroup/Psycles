#pragma once

#include <psycles/scene/scene.h>
#include <psycles/render/integrators/transport/surface/interaction.h>
#include <psycles/render/integrators/transport/volume/stack.h>

#include <cstdint>
#include <set>
#include <vector>

namespace psycles::render::detail {

struct WorldBounds {
    Vec3f minimum{};
    Vec3f maximum{};
    bool valid{};

    [[nodiscard]] bool
    intersects(const WorldBounds &other) const noexcept;
};

struct VolumeObjectMetadata {
    scene::InstanceId instance;
    WorldBounds bounds;
    bool intersects_volume{};
};

struct VolumeSceneMetadata {
    std::vector<VolumeObjectMetadata> objects;
    WorldBounds scene_bounds{};
    bool has_world_volume{};
    bool outgoing_medium{};
    // Zero is Psycles' host-specialization sentinel. A volume-enabled scene
    // stores Cycles' actual size, including background and terminator slots.
    std::uint32_t stack_size{};
    // Cycles' kernel_data.max_closures, specialized from reachable shader
    // graphs and capped by MAX_CLOSURE. Volume evaluation consumes this
    // global budget across every active stack entry.
    std::uint32_t closure_allocation_budget{1u};

    [[nodiscard]] bool has_volumes() const noexcept;
};

inline constexpr std::uint32_t
    max_closure_allocations =
        maximum_surface_closure_capacity;
inline constexpr std::uint32_t
    volume_node_closure_allocations =
        maximum_volume_stack_size;

struct CameraVolumeBoundsQuery {
    scene::CameraProjection projection{
        scene::CameraProjection::perspective};
    Mat4f transform;
    float aspect{1.0f};
    float horizontal_tangent{};
    float vertical_tangent{};
    // Full vertical span of the fitted orthographic viewplane. The source
    // camera scale is normalized once through orthographic_viewplane_span.
    float orthographic_vertical_span{1.0f};
    float shift_x{};
    float shift_y{};
    float near_clip{};
    float aperture_radius{};
    float focal_distance{};
    float aperture_ratio{1.0f};
};

// Host-side scene analysis matching Cycles' conservative stack allocation and
// camera-view-plane overlap test. This only specializes Luisa AST construction;
// it never evaluates radiance or acts as a reference renderer.
class VolumeSceneMetadataComponent {

  public:
    [[nodiscard]] VolumeSceneMetadata
    analyze(
        const scene::SceneSnapshot &snapshot,
        const std::set<scene::MaterialId>
            &volume_materials) const;

    [[nodiscard]] bool
    camera_may_be_inside_volume(
        const VolumeSceneMetadata &metadata,
        const CameraVolumeBoundsQuery &camera)
        const noexcept;
};

}// namespace psycles::render::detail
