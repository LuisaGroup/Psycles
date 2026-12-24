#pragma once

#include "../../schedule/session_internal.h"

#include <psycles/render/volumes/volume_stack.h>

#include <memory>

namespace psycles::luisa_backend::detail {

// Shared host-stage result for every operation which starts from a committed
// triangle. Keeping material override selection and Cycles identity assembly
// here makes ordinary surface shading and volume-only traversal use exactly
// the same semantic boundary.
struct TrianglePrimitiveContext {
    UInt instance_id;
    UInt primitive_id;
    Var<InstanceGpu> instance;
    Var<GeometryGpu> geometry;
    Var<Triangle> triangle;
    UInt material_slot;
    Bool smooth;
    Var<MaterialBindingGpu> material_binding;
    UInt cycles_surface_shader;
    UInt cycles_object_index;
    UInt cycles_primitive_index;
    Bool has_volume;
    Bool may_emit;
    Bool has_transparent_shadow;
    UInt triangle_emission_sampling;

    [[nodiscard]] VolumeStackEntry
    volume_stack_entry() const noexcept;
};

class TrianglePrimitiveComponent {

  public:
    virtual ~TrianglePrimitiveComponent() noexcept =
        default;

    [[nodiscard]] virtual TrianglePrimitiveContext
    emit(
        const std::shared_ptr<LuisaSceneData> &scene,
        Expr<std::uint32_t> instance_id,
        Expr<std::uint32_t> primitive_id)
        const noexcept = 0;
};

[[nodiscard]] inline luisa::compute::Float4x4 instance_normal_to_world(
    const std::shared_ptr<LuisaSceneData> &scene,
    Expr<std::uint32_t> instance_id,
    const Var<InstanceGpu> &instance) noexcept {
    // Compiled scenes always populate
    // InstanceGpu::cycles_world_to_object with
    // cycles_inverse_transform(instance.transform) during upload and delta
    // sync, regardless of cycles_transform_applied (see
    // path_tracer_scene_geometry.cpp build_cycles_instance_intersection_plan,
    // scene_instances_upload.cpp and scene_delta_sync.cpp). Non-partitioned
    // scenes therefore consume the stored inverse directly instead of
    // re-reading the TLAS transform and evaluating a 4x4 inverse on the GPU.
    // Partitioned template instances have distinct TLAS transforms, so they
    // keep the TLAS branch below. Hand-authored device fixtures which never
    // attach a Device (for example test_luisa_camera_volume_stack.cpp) may
    // leave the record at its identity default while authoring transforms
    // only on the accelerator; keep the legacy branch for those scenes.
    if (scene->ooc_instance_partition_cache == nullptr && scene->device) {
        return transpose(instance.cycles_world_to_object);
    }
    luisa::compute::Float4x4 normal_to_world =
        luisa::compute::make_float4x4(1.0f);
    $if(instance.cycles_transform_applied != 0u) {
        normal_to_world = transpose(instance.cycles_world_to_object);
    }
    $else {
        normal_to_world = transpose(
            inverse(scene->accel->instance_transform(instance_id)));
    };
    return normal_to_world;
}

[[nodiscard]]
std::shared_ptr<const TrianglePrimitiveComponent>
make_triangle_primitive_component();

}// namespace psycles::luisa_backend::detail
