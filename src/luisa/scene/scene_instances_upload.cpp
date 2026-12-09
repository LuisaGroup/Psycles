#include "scene_instances_upload.h"

#include "scene_caustics_upload.h"
#include "../cycles_shader_identity.h"
#include "../ooc_accel_cache.h"
#include "../path_tracer_light_sampling_scene.h"
#include "../path_tracer_scene_upload.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <vector>

namespace psycles::luisa_backend::detail {

namespace {

[[nodiscard]] luisa::float3 normalize_above_or_host(
    luisa::float3 value, luisa::float3 fallback,
    float min_length_squared = 1.0e-20f) noexcept {
    const float len_sq =
        value.x * value.x + value.y * value.y + value.z * value.z;
    if (len_sq > min_length_squared && std::isfinite(len_sq)) {
        const float inv = 1.0f / std::sqrt(len_sq);
        return luisa::make_float3(
            value.x * inv, value.y * inv, value.z * inv);
    }
    return fallback;
}

}// namespace

bool upload_scene_instances(SceneUploadBuildState &state,
                            const contract::SceneSnapshot &snapshot) {
    static_assert((emissive_geom_shader_mask & emissive_geom_sampling_mask) == 0u);
    static_assert((emissive_geom_shader_mask & emissive_geom_constant_bit) == 0u);
    static_assert((emissive_geom_sampling_mask & emissive_geom_constant_bit) == 0u);
    static_assert(((emissive_geom_shader_mask | emissive_geom_sampling_mask |
                    emissive_geom_constant_bit) &
                   ~cycles_shader_identity::shader_mask) == 0u);
    auto &data = state.data;
    auto &stream = *state.stream;
    const bool apply_static_mesh_bvh =
        state.delta_state->apply_static_mesh_bvh;

    const auto material_may_emit = collect_emission_sampling_materials(*data);

    data->accel = data->device.create_accel(
        data->ooc_accel_cache ? ooc_dynamic_tlas_accel_option()
                              : dynamic_tlas_accel_option());
    state.subsurface_scene.initialize_accel(data, state.subsurface_scene_plan);
    if (data->ooc_accel_cache) {
        std::uint32_t pre_instance_index = 0u;
        for (const auto &[inst_id, inst] : snapshot.instances) {
            const auto geom_it = state.geometry_indices.find(inst.geometry);
            if (geom_it == state.geometry_indices.end()) {
                continue;
            }
            if (!state.curve_upload.resource_indices.contains(inst.geometry)) {
                const bool is_sub =
                    state.subsurface_scene_plan.contains(pre_instance_index);
                const bool is_vol =
                    state.volume_object_instances.contains(inst_id);
                const bool is_ao_local =
                    pre_instance_index <
                        state.ao_local_pin_instance_mask.size() &&
                    state.ao_local_pin_instance_mask[pre_instance_index] != 0u;
                if (is_sub || is_vol || inst.is_caustics_caster ||
                    is_ao_local) {
                    data->ooc_accel_cache->pin_geometry(geom_it->second);
                }
            }
            ++pre_instance_index;
        }
        data->ooc_accel_cache->prepare_initial_residency(*data, stream);
    }
    std::size_t source_instance_index = 0u;
    for (const auto &[instance_id, instance] : snapshot.instances) {
        const auto &intersection_plan =
            state.cycles_instance_intersection_plan[source_instance_index++];
        const auto geometry_iter =
            state.geometry_indices.find(instance.geometry);
        if (geometry_iter == state.geometry_indices.end()) {
            diagnose(
                state.diagnostics,
                "Instance '" + instance.name +
                    "' references unavailable geometry.");
            continue;
        }
        const auto override_offset =
            static_cast<std::uint32_t>(state.override_materials.size());
        for (const auto material_id : instance.material_overrides) {
            const auto material_iter = data->material_bindings.find(material_id);
            state.override_materials.emplace_back(
                material_iter != data->material_bindings.end()
                    ? to_luisa(material_iter->second)
                    : inert_material_binding());
        }
        const auto instance_index =
            static_cast<std::uint32_t>(state.instances.size());
        const auto cycles_object_index =
            data->cycles_svm->object_identities.instance_indices.at(instance_id);
        if (state.ambient_occlusion_object_distances.size() <=
            cycles_object_index) {
            state.ambient_occlusion_object_distances.resize(
                static_cast<std::size_t>(cycles_object_index) + 1u, 0.0f);
        }
        state.ambient_occlusion_object_distances[cycles_object_index] =
            std::max(instance.ambient_occlusion_distance, 0.0f);
        state.has_ambient_occlusion_object_distance |=
            instance.ambient_occlusion_distance > 0.0f;
        const auto normalized_visibility =
            instance.visibility_mask == ~std::uint32_t{0u}
                ? contract::all_ray_visibility
                : instance.visibility_mask;
        state.instances.emplace_back(InstanceGpu{
            .geometry_index = geometry_iter->second,
            .override_offset = override_offset,
            .override_count = static_cast<std::uint32_t>(
                instance.material_overrides.size()),
            .visibility_mask = normalized_visibility,
            .object_random = std::clamp(instance.random, 0.0f, 1.0f),
            .particle_index = instance.particle_index,
            .shadow_terminator_geometry_offset =
                std::max(instance.shadow_terminator_geometry_offset, 0.0f),
            .cycles_object_index = cycles_object_index,
            .cycles_primitive_offset =
                state.geometry_gpu[geometry_iter->second]
                    .cycles_primitive_offset,
            .cycles_light_group = contract::cycles_light_group_of(instance),
            .is_shadow_catcher = instance.is_shadow_catcher ? 1u : 0u,
            .cycles_transform_applied =
                intersection_plan.transform_applied ? 1u : 0u,
            .cycles_world_to_object =
                to_luisa(intersection_plan.world_to_object)});

        if (const auto curve_resource =
                state.curve_upload.resource_indices.find(instance.geometry);
            curve_resource != state.curve_upload.resource_indices.end()) {
            const auto accel_index = data->accel.size();
            data->instance_id_to_accel_index.emplace(
                instance_id.value, accel_index);
            data->accel.emplace_back(
                data->curve_geometries[curve_resource->second].primitive,
                to_luisa(instance.transform),
                static_cast<std::uint8_t>(normalized_visibility),
                instance_index);
            state.delta_state->instances.emplace(
                instance_id,
                InstanceDeltaRecord{
                    .geometry_id = instance.geometry,
                    .transform = instance.transform,
                    .material_overrides = instance.material_overrides,
                    .visibility_mask = instance.visibility_mask,
                    .is_shadow_catcher = instance.is_shadow_catcher,
                    .is_caustics_caster = instance.is_caustics_caster,
                    .is_caustics_receiver = instance.is_caustics_receiver,
                    .ambient_occlusion_distance =
                        instance.ambient_occlusion_distance,
                    .random = instance.random,
                    .particle_index = instance.particle_index,
                    .transform_applied = false,
                    .has_emissive = false,
                    .in_subsurface = false,
                    .in_ao_local = false,
                    .in_volume = false,
                    .accel_index = static_cast<std::uint32_t>(accel_index),
                    .instance_index = instance_index,
                    .cycles_object_index = cycles_object_index});
            continue;
        }

        const auto &geometry = snapshot.geometries.at(instance.geometry);
        accumulate_caustics_caster_instance(
            state,
            instance,
            geometry,
            instance_index,
            geometry_iter->second,
            cycles_object_index);

        bool has_emissive = false;
        const auto light_visible =
            instance.visibility_mask == ~std::uint32_t{0u} ||
            (instance.visibility_mask & mesh_light_sampling_visibility) != 0u;
        if (light_visible) {
            const auto &upload = state.uploads[geometry_iter->second];
            const bool transform_applied = intersection_plan.transform_applied;
            const auto &isect_positions =
                upload.cycles_intersection_positions.empty()
                    ? upload.positions
                    : upload.cycles_intersection_positions;
            const luisa::float4x4 o2w = to_luisa(instance.transform);
            const luisa::float4x4 normal_to_world =
                transform_applied
                    ? luisa::transpose(to_luisa(intersection_plan.world_to_object))
                    : luisa::transpose(luisa::inverse(o2w));
            for (std::size_t primitive_index = 0u;
                 primitive_index < geometry.triangles.size();
                 ++primitive_index) {
                const auto material_slot =
                    primitive_index < geometry.triangle_material_slots.size()
                        ? geometry.triangle_material_slots[primitive_index]
                        : 0u;
                std::optional<contract::MaterialId> material_id;
                if (material_slot < instance.material_overrides.size()) {
                    material_id = instance.material_overrides[material_slot];
                } else if (!geometry.material_slots.empty()) {
                    material_id = geometry.material_slots[std::min<std::size_t>(
                        material_slot, geometry.material_slots.size() - 1u)];
                }
                if (!material_id || !material_may_emit.contains(*material_id)) {
                    continue;
                }
                const auto &triangle = geometry.triangles[primitive_index];
                if (triangle[0u] >= geometry.positions.size() ||
                    triangle[1u] >= geometry.positions.size() ||
                    triangle[2u] >= geometry.positions.size()) {
                    diagnose(
                        state.diagnostics,
                        "Instance '" + instance.name +
                            "' has an emissive triangle with "
                            "out-of-range vertex indices.");
                    break;
                }
                const auto tag_iter = data->material_bindings.find(*material_id);
                if (tag_iter == data->material_bindings.end()) {
                    diagnose(
                        state.diagnostics,
                        "Instance '" + instance.name +
                            "' has an unavailable emissive material.");
                    break;
                }
                const auto smooth =
                    primitive_index < geometry.triangle_smooth.size() &&
                    geometry.triangle_smooth[primitive_index] != 0u;
                const auto base_shader_index =
                    tag_iter->second.cycles_shader_index !=
                            cycles_shader_identity::invalid_index
                        ? tag_iter->second.cycles_shader_index
                        : tag_iter->second.material_identity;
                const auto tri_emission_sampling =
                    static_cast<std::uint32_t>(
                        tag_iter->second.emission_sampling);
                const auto tri_emission_is_constant =
                    (tag_iter->second.flags &
                     material_flag_constant_emission) != 0u
                        ? 1u
                        : 0u;
                const auto tri_cycles_primitive_index =
                    state.cycles_primitive_offsets.at(instance.geometry) +
                    static_cast<std::uint32_t>(primitive_index);
                const auto tri_cycles_shader_id =
                    cycles_shader_identity::emissive_triangle(
                        base_shader_index,
                        smooth,
                        normalized_visibility,
                        instance.is_shadow_catcher);
                const auto tri_cycles_shader_flags =
                    cycles_shader_identity::emissive_triangle_flags(
                        smooth,
                        normalized_visibility,
                        instance.is_shadow_catcher);
                state.emissive_triangles.emplace_back(EmissiveTriangleGpu{
                    .instance_index = instance_index,
                    .geometry_index = geometry_iter->second,
                    .primitive_index =
                        static_cast<std::uint32_t>(primitive_index),
                    .surface_tag = tag_iter->second.surface_tag,
                    .parameter_block = tag_iter->second.parameter_block,
                    .emission_sampling = tri_emission_sampling,
                    .emission_is_constant = tri_emission_is_constant,
                    .visibility_mask = normalized_visibility,
                    .cycles_primitive_index = tri_cycles_primitive_index,
                    .cycles_object_index = cycles_object_index,
                    .cycles_shader_id = tri_cycles_shader_id,
                    .cycles_shader_flags = tri_cycles_shader_flags,
                    .cycles_light_group =
                        contract::cycles_light_group_of(instance)});
                const luisa::float3 lp0 = upload.positions[triangle[0u]];
                const luisa::float3 lp1 = upload.positions[triangle[1u]];
                const luisa::float3 lp2 = upload.positions[triangle[2u]];
                luisa::float3 wp0 = isect_positions[triangle[0u]];
                luisa::float3 wp1 = isect_positions[triangle[1u]];
                luisa::float3 wp2 = isect_positions[triangle[2u]];
                if (!transform_applied) {
                    wp0 = (o2w * luisa::make_float4(lp0, 1.0f)).xyz();
                    wp1 = (o2w * luisa::make_float4(lp1, 1.0f)).xyz();
                    wp2 = (o2w * luisa::make_float4(lp2, 1.0f)).xyz();
                }
                const luisa::float3 local_n = normalize_above_or_host(
                    luisa::cross(lp1 - lp0, lp2 - lp0),
                    luisa::make_float3(0.0f, 0.0f, 1.0f));
                const luisa::float3 geom_n = normalize_above_or_host(
                    (normal_to_world * luisa::make_float4(local_n, 0.0f)).xyz(),
                    luisa::make_float3(0.0f, 0.0f, 1.0f));
                const float tri_area =
                    0.5f * luisa::length(luisa::cross(wp1 - wp0, wp2 - wp0));
                const bool tri_can_pack_meta =
                    (base_shader_index <= emissive_geom_shader_mask) &&
                    (tri_emission_sampling <= 7u) &&
                    ((tri_cycles_shader_flags &
                      cycles_shader_identity::shader_mask) == 0u) &&
                    (tri_cycles_shader_id ==
                     (base_shader_index | tri_cycles_shader_flags));
                state.emissive_triangle_geometry_has_packed_meta =
                    state.emissive_triangle_geometry_has_packed_meta &&
                    tri_can_pack_meta;
                const std::uint32_t packed_meta =
                    (base_shader_index & emissive_geom_shader_mask) |
                    ((tri_emission_sampling & 7u)
                     << emissive_geom_sampling_shift) |
                    (tri_emission_is_constant != 0u
                         ? emissive_geom_constant_bit
                         : 0u) |
                    (tri_cycles_shader_flags &
                     ~cycles_shader_identity::shader_mask);
                state.emissive_triangle_geometries.emplace_back(
                    EmissiveTriangleGeometryGpu{
                        .p0_area = luisa::make_uint4(
                            std::bit_cast<luisa::uint>(wp0.x),
                            std::bit_cast<luisa::uint>(wp0.y),
                            std::bit_cast<luisa::uint>(wp0.z),
                            std::bit_cast<luisa::uint>(tri_area)),
                        .p1_packed_meta = luisa::make_uint4(
                            std::bit_cast<luisa::uint>(wp1.x),
                            std::bit_cast<luisa::uint>(wp1.y),
                            std::bit_cast<luisa::uint>(wp1.z),
                            packed_meta),
                        .p2_object = luisa::make_uint4(
                            std::bit_cast<luisa::uint>(wp2.x),
                            std::bit_cast<luisa::uint>(wp2.y),
                            std::bit_cast<luisa::uint>(wp2.z),
                            cycles_object_index),
                        .normal_primitive = luisa::make_uint4(
                            std::bit_cast<luisa::uint>(geom_n.x),
                            std::bit_cast<luisa::uint>(geom_n.y),
                            std::bit_cast<luisa::uint>(geom_n.z),
                            tri_cycles_primitive_index)});
                state.emissive_triangle_areas.emplace_back(world_triangle_area(
                    instance.transform,
                    from_luisa(lp0),
                    from_luisa(lp1),
                    from_luisa(lp2)));
                has_emissive = true;
            }
        }

        const auto visibility =
            static_cast<std::uint8_t>(normalized_visibility);
        const auto accel_transform =
            (apply_static_mesh_bvh && intersection_plan.transform_applied)
                ? Mat4f{}
                : instance.transform;
        const auto accel_index = data->accel.size();
        data->instance_id_to_accel_index.emplace(instance_id.value, accel_index);
        if (data->ooc_accel_cache) {
            const auto geom_idx = geometry_iter->second;
            data->ooc_accel_cache->register_tlas_instance(
                geom_idx, static_cast<std::uint32_t>(accel_index));
            if (data->ooc_accel_cache->is_geometry_resident_host(geom_idx)) {
                data->accel.emplace_back(
                    data->geometries[geom_idx].mesh,
                    to_luisa(accel_transform),
                    visibility,
                    false,
                    instance_index);
            } else {
                data->accel.emplace_back(
                    data->ooc_accel_cache->proxy_primitive(geom_idx),
                    to_luisa(accel_transform),
                    visibility,
                    instance_index);
            }
        } else {
            data->accel.emplace_back(
                data->geometries[geometry_iter->second].mesh,
                to_luisa(accel_transform),
                visibility,
                false,
                instance_index);
        }

        const std::size_t sub_before =
            data->subsurface_accel ? data->subsurface_accel->size() : 0u;
        state.subsurface_scene.append_triangle_instance(
            data,
            state.subsurface_scene_plan,
            instance_index,
            geometry_iter->second,
            instance.transform);
        const bool in_subsurface =
            data->subsurface_accel &&
            data->subsurface_accel->size() > sub_before;

        const std::size_t ao_before =
            data->ambient_occlusion_local_accel
                ? data->ambient_occlusion_local_accel->size()
                : 0u;
        state.ambient_occlusion_scene->append_triangle_instance(
            data, instance_index, geometry_iter->second, accel_transform);
        const bool in_ao_local =
            data->ambient_occlusion_local_accel &&
            data->ambient_occlusion_local_accel->size() > ao_before;

        bool in_volume = false;
        if (data->volume_boundary_accel &&
            state.volume_object_instances.contains(instance_id)) {
            const auto local_vol_inst =
                static_cast<luisa::uint>(data->volume_boundary_accel->size());
            if (instance_index >= data->primary_to_volume_local_host.size()) {
                data->primary_to_volume_local_host.resize(
                    static_cast<std::size_t>(instance_index) + 1u,
                    ~luisa::uint{0u});
            }
            data->primary_to_volume_local_host[instance_index] = local_vol_inst;
            data->volume_boundary_accel->emplace_back(
                data->geometries[geometry_iter->second].mesh,
                to_luisa(accel_transform),
                visibility,
                false,
                instance_index);
            in_volume = true;
        }

        state.delta_state->instances.emplace(
            instance_id,
            InstanceDeltaRecord{
                .geometry_id = instance.geometry,
                .transform = instance.transform,
                .material_overrides = instance.material_overrides,
                .visibility_mask = instance.visibility_mask,
                .is_shadow_catcher = instance.is_shadow_catcher,
                .is_caustics_caster = instance.is_caustics_caster,
                .is_caustics_receiver = instance.is_caustics_receiver,
                .ambient_occlusion_distance =
                    instance.ambient_occlusion_distance,
                .random = instance.random,
                .particle_index = instance.particle_index,
                .transform_applied =
                    apply_static_mesh_bvh && intersection_plan.transform_applied,
                .has_emissive = has_emissive,
                .in_subsurface = in_subsurface,
                .in_ao_local = in_ao_local,
                .in_volume = in_volume,
                .accel_index = static_cast<std::uint32_t>(accel_index),
                .instance_index = instance_index,
                .cycles_object_index = cycles_object_index});
    }
    if (!state.diagnostics.empty()) {
        return false;
    }

    upload_caustics_caster_buffers(state);
    data->ambient_occlusion_object_distance_count =
        state.has_ambient_occlusion_object_distance
            ? static_cast<std::uint32_t>(
                  state.ambient_occlusion_object_distances.size())
            : 0u;

    if (state.instances.empty()) {
        data->ooc_accel_cache.reset();
        // Luisa requires at least one TLAS instance. Represent an empty
        // Cycles scene with a backend-only triangle whose visibility mask is
        // zero.
        luisa::vector<luisa::float3> dummy_positions;
        dummy_positions.emplace_back(luisa::make_float3(0.0f, 0.0f, 0.0f));
        dummy_positions.emplace_back(luisa::make_float3(1.0f, 0.0f, 0.0f));
        dummy_positions.emplace_back(luisa::make_float3(0.0f, 1.0f, 0.0f));
        luisa::vector<Triangle> dummy_triangles;
        dummy_triangles.emplace_back(Triangle{0u, 1u, 2u});
        auto &dummy = data->geometries.emplace_back();
        dummy.positions = data->device.create_buffer<luisa::float3>(
            dummy_positions.size());
        dummy.triangles = data->device.create_buffer<Triangle>(
            dummy_triangles.size());
        dummy.mesh = data->device.create_mesh(
            dummy.positions, dummy.triangles, static_scene_accel_option());
        stream << dummy.positions.copy_from(luisa::span{dummy_positions})
               << dummy.triangles.copy_from(luisa::span{dummy_triangles})
               << dummy.mesh.build();
        data->accel.emplace_back(
            dummy.mesh,
            to_luisa(Mat4f{}),
            std::uint8_t{0u},
            false,
            0u);
    }
    return true;
}

}// namespace psycles::luisa_backend::detail
