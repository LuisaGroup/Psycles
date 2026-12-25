#pragma once

#include "binding.h"

#include <memory>

namespace psycles::render::detail {

// Triangle and curve hits share the same binding and volume-stack rules.
struct TrianglePrimitiveContext {
    UInt instance_id;
    UInt primitive_id;
    Var<InstanceGpu> instance;
    Var<GeometryGpu> geometry;
    Var<Triangle> triangle;
    UInt material_slot;
    Bool smooth;
    PrimitiveBinding material;
    UInt source_primitive_index;

    [[nodiscard]] VolumeStackEntry volume_stack_entry() const noexcept {
        return material.volume_stack_entry(instance_id);
    }
};

class TrianglePrimitiveComponent {

  public:
    virtual ~TrianglePrimitiveComponent() noexcept =
        default;

    [[nodiscard]] virtual TrianglePrimitiveContext
    emit(
        const std::shared_ptr<SceneData> &scene,
        Expr<std::uint32_t> instance_id,
        Expr<std::uint32_t> primitive_id)
        const noexcept = 0;
};

[[nodiscard]] inline luisa::compute::Float4x4 instance_normal_to_world(
    const std::shared_ptr<SceneData> &scene,
    Expr<std::uint32_t> instance_id,
    const Var<InstanceGpu> &instance) noexcept {
    // Upload and delta sync populate InstanceGpu::world_to_object even for
    // static transforms. Reuse it to avoid a TLAS read and a 4x4 inverse.
    // Partitioned template instances have distinct TLAS transforms, so they
    // keep the TLAS branch below. Hand-authored device fixtures which never
    // attach a Device (for example test_luisa_camera_volume_stack.cpp) may
    // leave the record at its identity default while authoring transforms
    // only on the accelerator; keep the legacy branch for those scenes.
    if (scene->ooc_instance_partition_cache == nullptr && scene->device) {
        return transpose(instance.world_to_object);
    }
    luisa::compute::Float4x4 normal_to_world =
        luisa::compute::make_float4x4(1.0f);
    $if(instance.static_transform_applied != 0u) {
        normal_to_world = transpose(instance.world_to_object);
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

}// namespace psycles::render::detail
