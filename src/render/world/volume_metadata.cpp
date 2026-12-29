#include "volume_metadata.h"

#include <psycles/render/integrators/transport/volume/stack.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <unordered_map>

namespace psycles::render::detail {
namespace {

[[nodiscard]] Vec3f transform_point(
    const Mat4f &transform,
    Vec3f point) noexcept {
    const auto &e = transform.elements;
    return {
        e[0u] * point.x +
            e[4u] * point.y +
            e[8u] * point.z +
            e[12u],
        e[1u] * point.x +
            e[5u] * point.y +
            e[9u] * point.z +
            e[13u],
        e[2u] * point.x +
            e[6u] * point.y +
            e[10u] * point.z +
            e[14u]};
}

void grow(
    WorldBounds &bounds,
    Vec3f point) noexcept {
    if (!bounds.valid) {
        bounds.minimum = point;
        bounds.maximum = point;
        bounds.valid = true;
        return;
    }
    bounds.minimum.x =
        std::min(bounds.minimum.x, point.x);
    bounds.minimum.y =
        std::min(bounds.minimum.y, point.y);
    bounds.minimum.z =
        std::min(bounds.minimum.z, point.z);
    bounds.maximum.x =
        std::max(bounds.maximum.x, point.x);
    bounds.maximum.y =
        std::max(bounds.maximum.y, point.y);
    bounds.maximum.z =
        std::max(bounds.maximum.z, point.z);
}

void grow(
    WorldBounds &bounds,
    Vec3f point,
    float radius) noexcept {
    const auto extent = std::max(radius, 0.0f);
    grow(
        bounds,
        Vec3f{
            point.x - extent,
            point.y - extent,
            point.z - extent});
    grow(
        bounds,
        Vec3f{
            point.x + extent,
            point.y + extent,
            point.z + extent});
}

[[nodiscard]] WorldBounds local_mesh_bounds(
    const scene::TriangleMeshDesc &geometry) noexcept {
    WorldBounds local;
    for (const auto point : geometry.positions) {
        grow(local, point);
    }
    return local;
}

[[nodiscard]] WorldBounds local_curve_bounds(
    const scene::CurveGeometryDesc &geometry) noexcept {
    WorldBounds local;
    for (const auto key : geometry.keys) {
        grow(local, Vec3f{key.x, key.y, key.z}, std::max(key.w, 0.0f));
    }
    return local;
}

[[nodiscard]] WorldBounds local_phasetree_bounds(
    const scene::PhaseTreeGeometryDesc &geometry) noexcept {
    WorldBounds local;
    grow(local, geometry.bounds_min);
    grow(local, geometry.bounds_max);
    return local;
}

[[nodiscard]] WorldBounds transform_world_bounds(
    const WorldBounds &local,
    const Mat4f &transform) noexcept {
    if (!local.valid) {
        return {};
    }
    WorldBounds world;
    for (const auto x :
         {local.minimum.x, local.maximum.x}) {
        for (const auto y :
             {local.minimum.y, local.maximum.y}) {
            for (const auto z :
                 {local.minimum.z,
                  local.maximum.z}) {
                grow(
                    world,
                    transform_point(
                        transform,
                        Vec3f{x, y, z}));
            }
        }
    }
    return world;
}

[[nodiscard]] WorldBounds object_bounds(
    const scene::TriangleMeshDesc &geometry,
    const Mat4f &transform) noexcept {
    return transform_world_bounds(local_mesh_bounds(geometry), transform);
}

[[nodiscard]] bool instance_has_volume(
    const scene::TriangleMeshDesc &geometry,
    const scene::InstanceDesc &instance,
    const std::set<scene::MaterialId>
        &volume_materials) noexcept {
    const auto slot_count =
        std::max(
            geometry.material_slots.size(),
            instance.material_overrides.size());
    for (auto slot = std::size_t{0u};
         slot < slot_count;
         ++slot) {
        std::optional<scene::MaterialId>
            material;
        if (slot <
            instance.material_overrides.size()) {
            material =
                instance.material_overrides[slot];
        } else if (
            !geometry.material_slots.empty()) {
            material =
                geometry.material_slots[
                    std::min(
                        slot,
                        geometry
                                .material_slots
                                .size() -
                            1u)];
        }
        if (material &&
            volume_materials.contains(*material)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] float maximum_aperture_radius(
    const CameraVolumeBoundsQuery &camera)
    noexcept {
    const auto ratio =
        std::max(camera.aperture_ratio, 1.0e-8f);
    return camera.aperture_radius /
           std::min(ratio, 1.0f);
}

[[nodiscard]] WorldBounds camera_bounds(
    const CameraVolumeBoundsQuery &camera)
    noexcept {
    WorldBounds bounds;
    const auto near_clip =
        std::max(camera.near_clip, 0.0f);
    const auto aperture =
        std::max(
            maximum_aperture_radius(camera),
            0.0f);
    if (camera.projection ==
        scene::CameraProjection::panorama) {
        grow(
            bounds,
            transform_point(
                camera.transform,
                Vec3f{}),
            aperture + near_clip);
        return bounds;
    }

    const auto scaled_dof =
        aperture > 0.0f &&
                camera.focal_distance > 0.0f
            ? aperture *
                  (near_clip /
                   camera.focal_distance)
            : 0.0f;
    const auto extend =
        aperture +
        std::max(near_clip, scaled_dof);
    const std::array screen_points{
        Vec2f{-1.0f + 2.0f * camera.shift_x,
              1.0f + 2.0f * camera.shift_y},
        Vec2f{-1.0f + 2.0f * camera.shift_x,
              -1.0f + 2.0f * camera.shift_y},
        Vec2f{1.0f + 2.0f * camera.shift_x,
              -1.0f + 2.0f * camera.shift_y},
        Vec2f{1.0f + 2.0f * camera.shift_x,
              1.0f + 2.0f * camera.shift_y},
        Vec2f{2.0f * camera.shift_x,
              2.0f * camera.shift_y}};
    const auto point_count =
        camera.projection ==
                scene::CameraProjection::
                    perspective
            ? screen_points.size()
            : screen_points.size() - 1u;
    for (auto index = std::size_t{0u};
         index < point_count;
         ++index) {
        const auto screen = screen_points[index];
        Vec3f local;
        if (camera.projection ==
            scene::CameraProjection::
                perspective) {
            local = {
                screen.x *
                    camera.horizontal_tangent *
                    near_clip,
                screen.y *
                    camera.vertical_tangent *
                    near_clip,
                -near_clip};
        } else {
            local = {
                screen.x *
                    camera.orthographic_vertical_span *
                    camera.aspect * 0.5f,
                screen.y *
                    camera.orthographic_vertical_span *
                    0.5f,
                -near_clip};
        }
        grow(
            bounds,
            transform_point(
                camera.transform, local),
            extend);
    }
    return bounds;
}

}// namespace

bool WorldBounds::intersects(
    const WorldBounds &other) const noexcept {
    return valid && other.valid &&
           minimum.x <= other.maximum.x &&
           maximum.x >= other.minimum.x &&
           minimum.y <= other.maximum.y &&
           maximum.y >= other.minimum.y &&
           minimum.z <= other.maximum.z &&
           maximum.z >= other.minimum.z;
}

bool VolumeSceneMetadata::has_volumes()
    const noexcept {
    return has_world_volume || !objects.empty();
}

VolumeSceneMetadata
VolumeSceneMetadataComponent::analyze(
    const scene::SceneSnapshot &snapshot,
    const std::set<scene::MaterialId>
        &volume_materials) const {
    VolumeSceneMetadata metadata;
    metadata.outgoing_medium = snapshot.medium_boundary_policy ==
        scene::MediumBoundaryPolicy::outgoing_side;
    metadata.has_world_volume =
        snapshot.world_shader &&
        volume_materials.contains(
            *snapshot.world_shader);
    std::unordered_map<std::uint64_t, WorldBounds> mesh_bounds_cache;
    std::unordered_map<std::uint64_t, WorldBounds> curve_bounds_cache;
    auto grow_scene = [&](const WorldBounds &b) noexcept {
        if (!b.valid) {
            return;
        }
        grow(metadata.scene_bounds, b.minimum);
        grow(metadata.scene_bounds, b.maximum);
    };
    for (const auto &[instance_id, instance] :
         snapshot.instances) {
        if (const auto geometry =
                snapshot.geometries.find(
                    instance.geometry);
            geometry != snapshot.geometries.end()) {
            auto [it, inserted] =
                mesh_bounds_cache.try_emplace(instance.geometry.value);
            if (inserted) {
                it->second = local_mesh_bounds(geometry->second);
            }
            const auto bounds =
                transform_world_bounds(it->second, instance.transform);
            grow_scene(bounds);
            if (!bounds.valid ||
                !instance_has_volume(
                    geometry->second,
                    instance,
                    volume_materials)) {
                continue;
            }
            metadata.objects.emplace_back(
                VolumeObjectMetadata{
                    .instance = instance_id,
                    .bounds = bounds,
                    .intersects_volume =
                        false});
        } else if (const auto curve =
                       snapshot.curve_geometries.find(
                           instance.geometry);
                   curve != snapshot.curve_geometries.end()) {
            auto [it, inserted] =
                curve_bounds_cache.try_emplace(instance.geometry.value);
            if (inserted) {
                it->second = local_curve_bounds(curve->second);
            }
            grow_scene(
                transform_world_bounds(it->second, instance.transform));
        } else if (const auto pt =
                       snapshot.phasetree_geometries.find(
                           instance.geometry);
                   pt != snapshot.phasetree_geometries.end()) {
            grow_scene(transform_world_bounds(
                local_phasetree_bounds(pt->second), instance.transform));
        }
    }
    if (snapshot.partitioned_instances) {
        for (const auto &cell : snapshot.partitioned_instances->cells) {
            grow(metadata.scene_bounds, cell.bounds_min);
            grow(metadata.scene_bounds, cell.bounds_max);
        }
    }
    for (const auto &[light_id, light] : snapshot.lights) {
        (void)light_id;
        if (light.type == scene::LightType::background ||
            light.type == scene::LightType::distant ||
            light.is_portal) {
            continue;
        }
        const auto &e = light.transform.elements;
        const Vec3f pos{e[12u], e[13u], e[14u]};
        const auto col_len = [&](std::size_t col) noexcept {
            const float x = e[col * 4u + 0u];
            const float y = e[col * 4u + 1u];
            const float z = e[col * 4u + 2u];
            return std::sqrt(x * x + y * y + z * z);
        };
        const float max_scale =
            std::max({col_len(0u), col_len(1u), col_len(2u), 1.0f});
        const float radius =
            std::max({light.size, light.size_y, 0.0f}) * max_scale;
        grow(metadata.scene_bounds, pos, radius);
    }
    if (snapshot.active_camera) {
        if (const auto cam_it = snapshot.cameras.find(*snapshot.active_camera);
            cam_it != snapshot.cameras.end()) {
            const auto &e = cam_it->second.transform.elements;
            grow(metadata.scene_bounds, Vec3f{e[12u], e[13u], e[14u]});
        }
    }
    for (auto first = std::size_t{0u};
         first < metadata.objects.size();
         ++first) {
        for (auto second = first + 1u;
             second < metadata.objects.size();
             ++second) {
            if (metadata.objects[first]
                    .bounds
                    .intersects(
                        metadata.objects[second]
                            .bounds)) {
                metadata.objects[first]
                    .intersects_volume = true;
                metadata.objects[second]
                    .intersects_volume = true;
            }
        }
    }
    if (!metadata.has_volumes()) {
        return metadata;
    }
    auto stack_size = std::uint32_t{2u};
    auto has_volume_object = false;
    for (const auto &object :
         metadata.objects) {
        if (object.intersects_volume ||
            !has_volume_object) {
            stack_size += 1u;
        }
        has_volume_object = true;
        if (stack_size ==
            maximum_volume_stack_size) {
            break;
        }
    }
    metadata.stack_size =
        std::min(
            stack_size,
            maximum_volume_stack_size);
    return metadata;
}

bool VolumeSceneMetadataComponent::
    camera_may_be_inside_volume(
        const VolumeSceneMetadata &metadata,
        const CameraVolumeBoundsQuery &camera)
        const noexcept {
    if (metadata.objects.empty()) {
        return false;
    }
    const auto viewplane =
        camera_bounds(camera);
    return std::any_of(
        metadata.objects.begin(),
        metadata.objects.end(),
        [&](const VolumeObjectMetadata &object) {
            return viewplane.intersects(
                object.bounds);
        });
}

}// namespace psycles::render::detail
