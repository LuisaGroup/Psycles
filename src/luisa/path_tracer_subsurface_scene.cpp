#include "../render/world/geometry/indexed_quads.h"
#include "path_tracer_subsurface_scene.h"

#include "path_tracer_scene_geometry.h"

namespace psycles::luisa_backend::detail {

bool SubsurfaceScenePlan::contains(
    std::uint32_t primary_instance) const noexcept {
    return primary_instance < triangle_instance_mask.size() &&
           triangle_instance_mask[primary_instance] != 0u;
}

SubsurfaceScenePlan SubsurfaceSceneComponent::plan(
    const contract::SceneSnapshot &snapshot,
    const std::set<contract::MaterialId> &
        bssrdf_materials) const {
    SubsurfaceScenePlan result;
    result.triangle_instance_mask.resize(snapshot.instances.size(), 0u);
    const auto selected =
        collect_triangle_instances_with_surface_materials(
            snapshot, bssrdf_materials);
    for (const auto primary_instance : selected) {
        if (primary_instance < result.triangle_instance_mask.size()) {
            result.triangle_instance_mask[primary_instance] = 1u;
        }
    }
    result.triangle_instance_count =
        static_cast<std::uint32_t>(selected.size());
    return result;
}

void SubsurfaceSceneComponent::initialize_accel(
    const std::shared_ptr<LuisaSceneData> &scene,
    const SubsurfaceScenePlan &plan) const {
    scene->subsurface_instance_count =
        plan.triangle_instance_count;
    scene->primary_to_subsurface_local_host.assign(
        plan.triangle_instance_mask.size(), ~luisa::uint{0u});
    if (scene->has_subsurface) {
        LUISA_INFO(
            "Psycles BSSRDF local-intersection domain: triangle_instances={}/{}.",
            plan.triangle_instance_count,
            plan.triangle_instance_mask.size());
    }
    if (plan.triangle_instance_count != 0u) {
        scene->subsurface_accel.emplace(
            scene->device.create_accel(static_scene_accel_option()));
    }
}

void SubsurfaceSceneComponent::append_triangle_instance(
    const std::shared_ptr<LuisaSceneData> &scene,
    const SubsurfaceScenePlan &plan,
    std::uint32_t primary_instance,
    std::uint32_t geometry_index,
    const Mat4f &transform) const {
    if (!plan.contains(primary_instance)) {
        return;
    }
    LUISA_ASSERT(
        scene->subsurface_accel &&
            geometry_index < scene->geometries.size(),
        "Invalid BSSRDF local-intersection scene plan.");
    const auto local_instance =
        static_cast<luisa::uint>(scene->subsurface_accel->size());
    if (primary_instance >= scene->primary_to_subsurface_local_host.size()) {
        scene->primary_to_subsurface_local_host.resize(
            static_cast<std::size_t>(primary_instance) + 1u, ~luisa::uint{0u});
    }
    scene->primary_to_subsurface_local_host[primary_instance] = local_instance;
    // Cycles local intersection ignores normal path visibility and traverses
    // the complete object BLAS. Retain programmable candidates for reservoir
    // and self filtering, and map the compact TLAS instance back to the
    // primary instance ordinal through its user id.
    if (scene->indexed_quads && scene->indexed_quads->primitives.at(geometry_index)) {
        scene->subsurface_accel->emplace_back(
            scene->indexed_quads->primitives[geometry_index], to_luisa(transform),
            static_cast<std::uint8_t>(1u << (local_instance & 7u)), primary_instance);
        return;
    }
    scene->subsurface_accel->emplace_back(
        scene->geometries[geometry_index].mesh,
        to_luisa(transform),
        static_cast<std::uint8_t>(1u << (local_instance & 7u)),
        false,
        primary_instance);
}

}// namespace psycles::luisa_backend::detail
