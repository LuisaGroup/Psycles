#include "geometry.h"
#include <psycles/core/transform.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <span>
#include <unordered_set>

namespace psycles::render::detail {

PrimitiveInterval
PrimitiveIntervalResolver::resolve(
    std::size_t triangle_count,
    std::optional<std::uint32_t> explicit_offset) noexcept {
    constexpr auto address_space_size =
        static_cast<std::uint64_t>(
            std::numeric_limits<std::uint32_t>::max()) +
        1u;
    const auto offset = explicit_offset
                            ? static_cast<std::uint64_t>(
                                  *explicit_offset)
                            : _end;
    if (explicit_offset && offset < _end) {
        return {
            .offset = std::nullopt,
            .error =
                PrimitiveIntervalError::overlap};
    }
    const auto count =
        static_cast<std::uint64_t>(triangle_count);
    if (offset >= address_space_size ||
        count > address_space_size - offset) {
        return {
            .offset = std::nullopt,
            .error =
                PrimitiveIntervalError::out_of_range};
    }
    _end = offset + count;
    return {
        .offset =
            static_cast<std::uint32_t>(offset)};
}

namespace {

[[nodiscard]] std::optional<scene::MaterialId>
resolve_surface_material(
    std::span<const scene::MaterialId> geometry_materials,
    std::span<const scene::MaterialId> material_overrides,
    std::uint32_t slot) noexcept {
    if (slot < material_overrides.size()) {
        return material_overrides[slot];
    }
    if (!geometry_materials.empty()) {
        return geometry_materials[std::min<std::size_t>(
            slot, geometry_materials.size() - 1u)];
    }
    return std::nullopt;
}

// Material reachability depends on a primitive only through its raw material
// slot. For geometry G and instance I, let S_G map primitives to slots and
// R_G,I resolve a slot through overrides and the geometry table. Then
// image(R_G,I ∘ S_G) = image(R_G,I | image(S_G)): duplicate primitive
// slots can be eliminated once per geometry before considering any instance.
// This changes the repeated work from instances * primitives to
// primitives + instances * distinct_slots without approximating reachability.
[[nodiscard]] std::vector<std::uint32_t>
collect_triangle_material_slot_image(
    const scene::TriangleMeshDesc &geometry) {
    std::vector<std::uint32_t> result;
    std::unordered_set<std::uint32_t> seen;
    seen.reserve(std::min<std::size_t>(geometry.triangles.size(), 64u));
    for (auto primitive = std::size_t{0u};
         primitive < geometry.triangles.size();
         ++primitive) {
        const auto slot =
            primitive < geometry.triangle_material_slots.size()
                ? geometry.triangle_material_slots[primitive]
                : 0u;
        if (seen.emplace(slot).second) {
            result.emplace_back(slot);
        }
    }
    std::ranges::sort(result);
    return result;
}

[[nodiscard]] std::vector<std::uint32_t>
collect_curve_material_slot_image(
    const scene::CurveGeometryDesc &geometry) {
    std::vector<std::uint32_t> result;
    std::unordered_set<std::uint32_t> seen;
    seen.reserve(std::min<std::size_t>(
        geometry.curve_first_key.size(), 64u));
    for (auto curve = std::size_t{0u};
         curve < geometry.curve_first_key.size();
         ++curve) {
        const auto first = static_cast<std::size_t>(
            geometry.curve_first_key[curve]);
        const auto end =
            curve + 1u < geometry.curve_first_key.size()
                ? static_cast<std::size_t>(
                      geometry.curve_first_key[curve + 1u])
                : geometry.keys.size();
        // Invalid and one-key curves generate no procedural primitive.
        if (first >= geometry.keys.size() ||
            end > geometry.keys.size() || end <= first ||
            end - first < 2u) {
            continue;
        }
        const auto slot =
            curve < geometry.curve_material_slots.size()
                ? geometry.curve_material_slots[curve]
                : 0u;
        if (seen.emplace(slot).second) {
            result.emplace_back(slot);
        }
    }
    std::ranges::sort(result);
    return result;
}

[[nodiscard]] std::vector<std::uint32_t>
collect_phasetree_material_slot_image(
    const scene::PhaseTreeGeometryDesc &geometry) {
    static_cast<void>(geometry);
    std::vector<std::uint32_t> result;
    result.reserve(scene::phasetree_max_phases);
    for (std::uint32_t phase = 0u; phase < scene::phasetree_max_phases; ++phase) {
        result.emplace_back(phase);
    }
    return result;
}

void include_geometry_material_slot_image(
    std::map<
        scene::GeometryId,
        std::set<scene::MaterialId>> &result,
    scene::GeometryId geometry,
    std::span<const std::uint32_t> slots,
    std::span<const scene::MaterialId> geometry_materials,
    std::span<const scene::MaterialId> material_overrides) {
    // The map is the sparse canonical representation of non-empty images.
    // Defer operator[] until a slot resolves so empty/unbound geometry cannot
    // create an observationally meaningless entry or perturb cache identity.
    for (const auto slot : slots) {
        if (const auto material = resolve_surface_material(
                geometry_materials, material_overrides, slot)) {
            result[geometry].emplace(*material);
        }
    }
}

[[nodiscard]] bool material_slot_image_intersects(
    std::span<const std::uint32_t> slots,
    std::span<const scene::MaterialId> geometry_materials,
    std::span<const scene::MaterialId> material_overrides,
    const std::set<scene::MaterialId> &materials) noexcept {
    for (const auto slot : slots) {
        const auto material = resolve_surface_material(
            geometry_materials, material_overrides, slot);
        if (material && materials.contains(*material)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool material_blocks_static_transform(
    const scene::SceneSnapshot &scene,
    scene::MaterialId material,
    const std::set<scene::MaterialId> &surface_bssrdf_materials) {
    if (surface_bssrdf_materials.contains(material)) {
        return true;
    }
    const auto iter = scene.materials.find(material);
    return iter != scene.materials.end() &&
           scene::uses_true_displacement(
               iter->second.displacement_method);
}

}// namespace

SceneMaterialReachability build_scene_material_reachability(
    const scene::SceneSnapshot &scene) {
    SceneMaterialReachability result;
    std::map<scene::GeometryId, std::vector<std::uint32_t>>
        triangle_slot_images;
    std::map<scene::GeometryId, std::vector<std::uint32_t>>
        curve_slot_images;
    std::map<scene::GeometryId, std::vector<std::uint32_t>>
        phasetree_slot_images;
    for (const auto &[instance_id, instance] : scene.instances) {
        static_cast<void>(instance_id);
        // Scene upload gives curve geometry precedence when an invalid scene
        // reuses an id in both geometry maps. Match that rule exactly so the
        // capability image cannot diverge from runtime material resolution.
        if (const auto curve =
                scene.curve_geometries.find(instance.geometry);
            curve != scene.curve_geometries.end()) {
            auto [slots, inserted] =
                curve_slot_images.try_emplace(instance.geometry);
            if (inserted) {
                slots->second =
                    collect_curve_material_slot_image(curve->second);
            }
            include_geometry_material_slot_image(
                result.surface_by_geometry, instance.geometry,
                slots->second,
                curve->second.material_slots,
                instance.material_overrides);
        } else if (const auto pt =
                       scene.phasetree_geometries.find(instance.geometry);
                   pt != scene.phasetree_geometries.end()) {
            auto [slots, inserted] =
                phasetree_slot_images.try_emplace(instance.geometry);
            if (inserted) {
                slots->second =
                    collect_phasetree_material_slot_image(pt->second);
            }
            include_geometry_material_slot_image(
                result.surface_by_geometry, instance.geometry,
                slots->second,
                pt->second.material_slots,
                instance.material_overrides);
        } else if (const auto mesh =
                       scene.geometries.find(instance.geometry);
                   mesh != scene.geometries.end()) {
            auto [slots, inserted] =
                triangle_slot_images.try_emplace(instance.geometry);
            if (inserted) {
                slots->second =
                    collect_triangle_material_slot_image(mesh->second);
            }
            include_geometry_material_slot_image(
                result.surface_by_geometry, instance.geometry,
                slots->second,
                mesh->second.material_slots,
                instance.material_overrides);
        }
    }
    for (const auto &[geometry, materials] :
         result.surface_by_geometry) {
        static_cast<void>(geometry);
        result.surface_materials.insert(
            materials.begin(), materials.end());
    }
    result.shader_materials = result.surface_materials;
    for (const auto &[light_id, light] : scene.lights) {
        static_cast<void>(light_id);
        if (light.shader) {
            result.shader_materials.emplace(*light.shader);
        }
    }
    if (scene.world_shader) {
        result.shader_materials.emplace(*scene.world_shader);
    }
    return result;
}

std::set<scene::MaterialId>
collect_reachable_surface_materials(
    const scene::SceneSnapshot &scene) {
    return build_scene_material_reachability(scene).surface_materials;
}

std::set<scene::MaterialId> collect_shader_materials(
    const scene::SceneSnapshot &scene) {
    std::set<scene::MaterialId> result;
    for (const auto &[geometry_id, geometry] : scene.geometries) {
        static_cast<void>(geometry_id);
        result.insert(
            geometry.material_slots.begin(), geometry.material_slots.end());
    }
    for (const auto &[geometry_id, geometry] : scene.curve_geometries) {
        static_cast<void>(geometry_id);
        result.insert(
            geometry.material_slots.begin(), geometry.material_slots.end());
    }
    for (const auto &[geometry_id, geometry] : scene.phasetree_geometries) {
        static_cast<void>(geometry_id);
        result.insert(
            geometry.material_slots.begin(), geometry.material_slots.end());
    }
    for (const auto &[instance_id, instance] : scene.instances) {
        static_cast<void>(instance_id);
        result.insert(instance.material_overrides.begin(),
                      instance.material_overrides.end());
    }
    for (const auto &[light_id, light] : scene.lights) {
        static_cast<void>(light_id);
        if (light.shader) {
            result.emplace(*light.shader);
        }
    }
    if (scene.world_shader) {
        result.emplace(*scene.world_shader);
    }
    return result;
}

std::vector<std::uint32_t>
collect_triangle_instances_with_surface_materials(
    const scene::SceneSnapshot &scene,
    const std::set<scene::MaterialId> &materials) {
    std::vector<std::uint32_t> result;
    std::map<scene::GeometryId, std::vector<std::uint32_t>>
        triangle_slot_images;
    auto instance_index = std::uint32_t{0u};
    for (const auto &[instance_id, instance] : scene.instances) {
        static_cast<void>(instance_id);
        // Match scene upload's curve precedence for malformed snapshots that
        // reuse a geometry id in both maps. Such an instance cannot enter the
        // triangle-only Cycles local-intersection domain.
        const auto is_curve =
            scene.curve_geometries.contains(instance.geometry) ||
            scene.phasetree_geometries.contains(instance.geometry);
        const auto geometry = scene.geometries.find(instance.geometry);
        if (!instance.hidden_in_primary_tlas &&
            !is_curve && geometry != scene.geometries.end()) {
            auto [slots, inserted] =
                triangle_slot_images.try_emplace(instance.geometry);
            if (inserted) {
                slots->second = collect_triangle_material_slot_image(
                    geometry->second);
            }
            if (material_slot_image_intersects(
                    slots->second, geometry->second.material_slots,
                    instance.material_overrides, materials)) {
                result.emplace_back(instance_index);
            }
        }
        ++instance_index;
    }
    return result;
}

float world_triangle_area(
    const Mat4f &transform,
    Vec3f p0,
    Vec3f p1,
    Vec3f p2) noexcept {
    p0 = core::transform::point(transform, p0);
    p1 = core::transform::point(transform, p1);
    p2 = core::transform::point(transform, p2);
    const Vec3f edge01{
        p1.x - p0.x,
        p1.y - p0.y,
        p1.z - p0.z};
    const Vec3f edge02{
        p2.x - p0.x,
        p2.y - p0.y,
        p2.z - p0.z};
    const Vec3f normal{
        edge01.y * edge02.z - edge01.z * edge02.y,
        edge01.z * edge02.x - edge01.x * edge02.z,
        edge01.x * edge02.y - edge01.y * edge02.x};
    return 0.5f * std::sqrt(
        normal.x * normal.x +
        normal.y * normal.y +
        normal.z * normal.z);
}

std::vector<InstanceIntersectionPlan>
build_instance_intersection_plan(
    const scene::SceneSnapshot &scene,
    const std::set<scene::MaterialId> &surface_bssrdf_materials) {
    std::map<scene::GeometryId, std::size_t> geometry_users;
    for (const auto &[id, instance] : scene.instances) {
        static_cast<void>(id);
        if (scene.geometries.contains(instance.geometry)) {
            ++geometry_users[instance.geometry];
        }
    }

    std::vector<InstanceIntersectionPlan> result;
    result.reserve(scene.instances.size());
    for (const auto &[id, instance] : scene.instances) {
        auto transform_applied = false;
        if (const auto geometry_iter = scene.geometries.find(instance.geometry);
            geometry_iter != scene.geometries.end()) {
            const auto &geometry = geometry_iter->second;
            auto blocked = geometry.uses_adaptive_subdivision || geometry.refinement ||
                           !instance.motion.empty() ||
                           instance.hidden_in_primary_tlas;
            for (const auto material : geometry.material_slots) {
                blocked |= material_blocks_static_transform(
                    scene, material, surface_bssrdf_materials);
            }
            for (const auto material : instance.material_overrides) {
                blocked |= material_blocks_static_transform(
                    scene, material, surface_bssrdf_materials);
            }
            transform_applied = geometry_users[instance.geometry] == 1u &&
                                !blocked;
        }
        result.emplace_back(InstanceIntersectionPlan{
            .instance = id,
            .transform_applied = transform_applied,
            .world_to_object = core::transform::inverse_affine_by_division(instance.transform)});
    }

    return result;
}

}// namespace psycles::render::detail
