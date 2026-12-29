#include <psycles/platform/host_profiler.h>
#include "instances_upload.h"
#include <psycles/core/device/pack.h>
#include "geometry/indexed_quads.h"

#include "caustics_upload.h"
#include "../shaders/context/shader_identity.h"
#include "../schedule/memory/ooc/accel_cache.h"
#include "../schedule/memory/ooc/instance_partition_cache.h"
#include "lights/sampling.h"
#include "upload.h"

#include <luisa/core/logging.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace psycles::render::detail {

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
                            const scene::SceneSnapshot &snapshot) {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.scene.upload_instances");
    static_assert((emissive_geom_shader_mask & emissive_geom_sampling_mask) == 0u);
    static_assert((emissive_geom_shader_mask & emissive_geom_constant_bit) == 0u);
    static_assert((emissive_geom_sampling_mask & emissive_geom_constant_bit) == 0u);
    static_assert(((emissive_geom_shader_mask | emissive_geom_sampling_mask |
                    emissive_geom_constant_bit) &
                   ~shaders::identity::shader_mask) == 0u);
    auto &data = state.data;
    const bool apply_static_mesh_bvh =
        state.delta_state->apply_static_mesh_bvh;

    const auto material_may_emit = collect_emission_sampling_materials(*data);

    data->accel.initialize(data->device, snapshot.instances.size(),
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
            if (!state.curve_upload.resource_indices.contains(inst.geometry) &&
                !state.phasetree_upload.resource_indices.contains(inst.geometry)) {
                const bool is_sub =
                    state.subsurface_scene_plan.contains(pre_instance_index);
                const bool is_vol =
                    state.volume_object_instances.contains(inst_id);
                const bool is_ao_local =
                    pre_instance_index <
                        state.ao_local_pin_instance_mask.size() &&
                    state.ao_local_pin_instance_mask[pre_instance_index] != 0u;
                if (is_sub || is_vol) {
                    data->ooc_accel_cache->pin_geometry(geom_it->second, OocGeometryPin::required);
                } else if (is_ao_local) {
                    data->ooc_accel_cache->pin_geometry(geom_it->second, OocGeometryPin::auxiliary);
                }
            }
            ++pre_instance_index;
        }
        if (snapshot.partitioned_instances) {
            for (const auto &ptpl : snapshot.partitioned_instances->templates) {
                if (const auto geom_it = state.geometry_indices.find(ptpl.geometry);
                    geom_it != state.geometry_indices.end()) {
                    data->ooc_accel_cache->pin_geometry(geom_it->second, OocGeometryPin::required);
                }
            }
        }
        data->ooc_accel_cache->prepare_initial_residency(*data, *state.stream);
        *state.stream << synchronize();
        state.stream.reset();
        state.stream.emplace(data->device.create_stream());
        trace_vram(data->device, "ooc_prepare_initial_residency", nullptr);
    }
    using Clock = std::chrono::steady_clock;
    const auto elapsed_ms = [](Clock::time_point start, Clock::time_point end) {
        return std::chrono::duration<double, std::milli>(end - start).count();
    };
    const auto enabled = [](const char *name) {
        const auto *value = std::getenv(name);
        return value && std::string_view{value} == "1";
    };
    // The triangle loop can only select from base slots and overrides. Its
    // material membership test is independent of the TLAS storage layout.
    const auto *preload = std::getenv("PSYCLES_FAST_PART_PRELOAD");
    const bool fast_preload = !preload || std::string_view{preload} == "1";
    const bool profile = enabled("PSYCLES_VRAM_TRACE") ||
                         (snapshot.partitioned_instances &&
                          ((preload && fast_preload) || enabled("PSYCLES_OOC_PART_TELEMETRY")));
    const auto instance_start = Clock::now();
    std::uint64_t candidate_triangles = 0u, skipped_triangles = 0u;
    std::uint64_t skipped_instances = 0u;
    double emission_ms = 0.0;
    // Every triangle lookup below selects either an instance override or a
    // mesh slot, including the clamped fallback for out-of-range slot IDs.
    // Only a negative result for both sets can bypass the original scan.
    const auto slots_may_emit = [&](const auto &slots) {
        return std::any_of(slots.begin(), slots.end(), [&](const auto &id) {
            return material_may_emit.contains(id);
        });
    };
    std::unordered_map<std::uint64_t, std::uint32_t> partitioned_template_instance_indices;
    if (snapshot.partitioned_instances) {
        partitioned_template_instance_indices.reserve(
            snapshot.partitioned_instances->templates.size());
    }
    // Reserve the final mapped buffer before the CPU copies and acceleration
    // build records compete for host memory. The dense shading table also
    // includes the partition templates.
    state.delta_state->instances_mapped =
        map_shading_instances(*data, snapshot.instances.size());
    state.instances.reserve(snapshot.instances.size());
    state.delta_state->instances.reserve(snapshot.instances.size());
    luisa::vector<luisa::uint2> pt_instance_map;
    luisa::vector<luisa::uint> pt_phase_shaders;
    if (!state.phasetree_upload.resource_indices.empty()) {
        pt_instance_map.assign(
            snapshot.instances.size(),
            luisa::make_uint2(~luisa::uint{0u}, ~luisa::uint{0u}));
    }
    std::size_t source_instance_index = 0u;
    for (const auto &[instance_id, instance] : snapshot.instances) {
        const auto &intersection_plan =
            state.instance_intersection_plan[source_instance_index++];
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
                    ? pack_material_binding(material_iter->second)
                    : inert_material_binding());
        }
        const auto instance_index =
            static_cast<std::uint32_t>(state.instances.size());
        const auto source_object_index =
            data->shader_runtime->object_identities.instance_indices.at(instance_id);
        if (state.ambient_occlusion_object_distances.size() <=
            source_object_index) {
            state.ambient_occlusion_object_distances.resize(
                static_cast<std::size_t>(source_object_index) + 1u, 0.0f);
        }
        state.ambient_occlusion_object_distances[source_object_index] =
            std::max(instance.ambient_occlusion_distance, 0.0f);
        state.has_ambient_occlusion_object_distance |=
            instance.ambient_occlusion_distance > 0.0f;
        const bool sampled_only = scene::sampled_emission_only(instance.visibility_mask);
        const auto normalized_visibility = scene::instance_ray_visibility(instance.visibility_mask);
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
            .source_object_index = source_object_index,
            .source_primitive_offset =
                state.geometry_gpu[geometry_iter->second]
                    .source_primitive_offset,
            .source_light_group = scene::source_light_group_of(instance),
            .is_shadow_catcher = instance.is_shadow_catcher ? 1u : 0u,
            .static_transform_applied =
                intersection_plan.transform_applied ? 1u : 0u,
            .world_to_object =
                core::device::pack(intersection_plan.world_to_object)});

        if (const auto curve_resource =
                state.curve_upload.resource_indices.find(instance.geometry);
            curve_resource != state.curve_upload.resource_indices.end()) {
            const auto accel_index = data->accel.size();
            data->accel.emplace_back(
                data->curve_geometries[curve_resource->second].primitive,
                core::device::pack(instance.transform),
                static_cast<std::uint8_t>(normalized_visibility),
                instance_index);
            state.delta_state->instances.emplace_back(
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
                    .source_object_index = source_object_index});
            continue;
        }

        if (const auto pt_resource =
                state.phasetree_upload.resource_indices.find(instance.geometry);
            pt_resource != state.phasetree_upload.resource_indices.end()) {
            const auto &pt_desc = snapshot.phasetree_geometries.at(instance.geometry);
            const auto header_index =
                state.phasetree_upload.header_indices.at(instance.geometry);
            const auto pt_slot = static_cast<std::uint32_t>(
                pt_phase_shaders.size() / scene::phasetree_max_phases);
            if (instance_index < pt_instance_map.size()) {
                pt_instance_map[instance_index] =
                    luisa::make_uint2(header_index, pt_slot);
            }
            for (std::uint32_t phase = 0u; phase < scene::phasetree_max_phases; ++phase) {
                std::optional<scene::MaterialId> mat_id;
                if (phase < instance.material_overrides.size()) {
                    mat_id = instance.material_overrides[phase];
                } else if (!pt_desc.material_slots.empty()) {
                    mat_id = pt_desc.material_slots[std::min<std::size_t>(
                        phase, pt_desc.material_slots.size() - 1u)];
                }
                std::uint32_t shader_idx = 0u;
                if (mat_id) {
                    if (const auto sit = data->shader_runtime->material_shader_indices.find(*mat_id);
                        sit != data->shader_runtime->material_shader_indices.end()) {
                        shader_idx = sit->second;
                    }
                }
                pt_phase_shaders.emplace_back(
                    shaders::identity::surface(shader_idx, true));
            }
            const auto accel_index = data->accel.size();
            data->accel.emplace_back(
                data->phasetree_geometries[pt_resource->second].primitive,
                core::device::pack(instance.transform),
                static_cast<std::uint8_t>(normalized_visibility),
                instance_index);
            state.delta_state->instances.emplace_back(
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
                    .source_object_index = source_object_index});
            continue;
        }

        if (snapshot.partitioned_instances && instance.hidden_in_primary_tlas) {
            partitioned_template_instance_indices.emplace(
                instance_id.value, instance_index);
        }

        const auto &geometry = snapshot.geometries.at(instance.geometry);
        bool has_emissive = false;
        const bool hidden_in_primary = instance.hidden_in_primary_tlas;
        if (!hidden_in_primary) {
        accumulate_caustics_caster_instance(
            state,
            instance,
            geometry,
            instance_index,
            geometry_iter->second,
            source_object_index);

        // A sampling-only emitter has no camera or continuation hits, yet
        // diffuse, glossy, transmission and volume paths can sample it.
        const auto light_visibility =
            sampled_only ? scene::all_ray_visibility : normalized_visibility;
        const auto light_visible =
            (light_visibility & mesh_light_sampling_visibility) != 0u;
        const auto emission_start = profile && light_visible
                                        ? Clock::now() : Clock::time_point{};
        const bool skip_emission = light_visible && fast_preload &&
            (material_may_emit.empty() ||
             (!slots_may_emit(geometry.material_slots) &&
              !slots_may_emit(instance.material_overrides)));
        if (light_visible && !skip_emission) {
            const auto &upload = state.uploads[geometry_iter->second];
            const bool transform_applied = intersection_plan.transform_applied;
            const auto &isect_positions =
                upload.intersection_positions.empty()
                    ? upload.positions
                    : upload.intersection_positions;
            const luisa::float4x4 o2w = core::device::pack(instance.transform);
            const luisa::float4x4 normal_to_world =
                transform_applied
                    ? luisa::transpose(core::device::pack(intersection_plan.world_to_object))
                    : luisa::transpose(luisa::inverse(o2w));
            for (std::size_t primitive_index = 0u;
                 primitive_index < geometry.triangles.size();
                 ++primitive_index) {
                const auto material_slot =
                    primitive_index < geometry.triangle_material_slots.size()
                        ? geometry.triangle_material_slots[primitive_index]
                        : 0u;
                std::optional<scene::MaterialId> material_id;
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
                    tag_iter->second.source_shader_index !=
                            shaders::identity::invalid_index
                        ? tag_iter->second.source_shader_index
                        : tag_iter->second.material_identity;
                const auto tri_emission_sampling =
                    static_cast<std::uint32_t>(
                        tag_iter->second.emission_sampling);
                const auto tri_emission_is_constant =
                    (tag_iter->second.flags &
                     material_flag_constant_emission) != 0u
                        ? 1u
                        : 0u;
                const auto triangle_source_index =
                    state.source_primitive_offsets.at(instance.geometry) +
                    static_cast<std::uint32_t>(primitive_index);
                const auto triangle_shader_id =
                    shaders::identity::emissive_triangle(
                        base_shader_index,
                        smooth,
                        light_visibility,
                        instance.is_shadow_catcher,
                        !sampled_only);
                const auto triangle_shader_flags =
                    shaders::identity::emissive_triangle_flags(
                        smooth,
                        light_visibility,
                        instance.is_shadow_catcher,
                        !sampled_only);
                state.emissive_triangles.emplace_back(EmissiveTriangleGpu{
                    .instance_index = instance_index,
                    .geometry_index = geometry_iter->second,
                    .primitive_index =
                        static_cast<std::uint32_t>(primitive_index),
                    .surface_tag = tag_iter->second.surface_tag,
                    .parameter_block = tag_iter->second.parameter_block,
                    .emission_sampling = tri_emission_sampling,
                    .emission_is_constant = tri_emission_is_constant,
                    .visibility_mask = light_visibility,
                    .source_primitive_index = triangle_source_index,
                    .source_object_index = source_object_index,
                    .packed_shader_id = triangle_shader_id,
                    .source_shader_flags = triangle_shader_flags,
                    .source_light_group =
                        scene::source_light_group_of(instance)});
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
                    ((triangle_shader_flags &
                      shaders::identity::shader_mask) == 0u) &&
                    (triangle_shader_id ==
                     (base_shader_index | triangle_shader_flags));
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
                    (triangle_shader_flags &
                     ~shaders::identity::shader_mask);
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
                            source_object_index),
                        .normal_primitive = luisa::make_uint4(
                            std::bit_cast<luisa::uint>(geom_n.x),
                            std::bit_cast<luisa::uint>(geom_n.y),
                            std::bit_cast<luisa::uint>(geom_n.z),
                            triangle_source_index)});
                state.emissive_triangle_areas.emplace_back(world_triangle_area(
                    instance.transform,
                    core::device::unpack(lp0),
                    core::device::unpack(lp1),
                    core::device::unpack(lp2)));
                has_emissive = true;
            }
        }
        if (profile && light_visible) {
            emission_ms += elapsed_ms(emission_start, Clock::now());
            candidate_triangles += geometry.triangles.size();
            if (skip_emission) {
                ++skipped_instances;
                skipped_triangles += geometry.triangles.size();
            }
        }
        }

        const auto visibility =
            hidden_in_primary
                ? std::uint8_t{0u}
                : static_cast<std::uint8_t>(normalized_visibility);
        const auto accel_transform =
            (apply_static_mesh_bvh && intersection_plan.transform_applied)
                ? Mat4f{}
                : instance.transform;
        const auto accel_index = data->accel.size();
        if (geometry.refinement) {
            if (has_emissive || hidden_in_primary || !instance.motion.empty() ||
                state.volume_object_instances.contains(instance_id) ||
                (instance_index < state.ao_local_pin_instance_mask.size() &&
                 state.ao_local_pin_instance_mask[instance_index])) {
                const auto reason = has_emissive ? "mesh emitter" : hidden_in_primary ? "partition template"
                    : !instance.motion.empty() ? "motion" : state.volume_object_instances.contains(instance_id)
                    ? "volume boundary" : "local AO";
                diagnose(state.diagnostics, std::string{"Unsupported indexed "} + reason + " on " + instance.name);
                return false;
            }
            data->accel.emplace_back(
                data->indexed_quads->primitives.at(geometry_iter->second),
                core::device::pack(accel_transform), visibility, instance_index);
        } else if (data->ooc_accel_cache) {
            const auto geom_idx = geometry_iter->second;
            data->ooc_accel_cache->register_tlas_instance(
                geom_idx, static_cast<std::uint32_t>(accel_index));
            if (data->ooc_accel_cache->is_geometry_resident_host(geom_idx)) {
                data->accel.emplace_back(
                    data->geometries[geom_idx].mesh,
                    core::device::pack(accel_transform),
                    visibility,
                    false,
                    instance_index);
            } else {
                data->accel.emplace_back(
                    data->ooc_accel_cache->proxy_primitive(geom_idx),
                    core::device::pack(accel_transform),
                    visibility,
                    instance_index);
            }
        } else {
            data->accel.emplace_back(
                data->geometries[geometry_iter->second].mesh,
                core::device::pack(accel_transform),
                visibility,
                false,
                instance_index);
        }

        bool in_subsurface = false;
        bool in_ao_local = false;
        bool in_volume = false;
        if (!hidden_in_primary) {
            const std::size_t sub_before =
                data->subsurface_accel ? data->subsurface_accel->size() : 0u;
            state.subsurface_scene.append_triangle_instance(
                data,
                state.subsurface_scene_plan,
                instance_index,
                geometry_iter->second,
                instance.transform);
            in_subsurface =
                data->subsurface_accel &&
                data->subsurface_accel->size() > sub_before;

        }
        if (!hidden_in_primary && !geometry.refinement) {
            const std::size_t ao_before =
                data->ambient_occlusion_local_accel
                    ? data->ambient_occlusion_local_accel->size()
                    : 0u;
            state.ambient_occlusion_scene->append_triangle_instance(
                data, instance_index, geometry_iter->second, accel_transform);
            in_ao_local =
                data->ambient_occlusion_local_accel &&
                data->ambient_occlusion_local_accel->size() > ao_before;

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
                    core::device::pack(accel_transform),
                    visibility,
                    false,
                    instance_index);
                in_volume = true;
            }
        }

        state.delta_state->instances.emplace_back(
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
                .source_object_index = source_object_index});
    }
    if (!state.diagnostics.empty()) {
        return false;
    }

    if (!pt_phase_shaders.empty()) {
        if (pt_instance_map.empty()) {
            pt_instance_map.emplace_back(luisa::make_uint2(~luisa::uint{0u}, ~luisa::uint{0u}));
        }
        data->phasetree_instance_map_buffer.emplace(
            data->device.create_buffer<luisa::uint2>(pt_instance_map.size()));
        data->phasetree_phase_shader_buffer.emplace(
            data->device.create_buffer<luisa::uint>(pt_phase_shaders.size()));
        *state.stream << data->phasetree_instance_map_buffer->copy_from(pt_instance_map.data())
                      << data->phasetree_phase_shader_buffer->copy_from(pt_phase_shaders.data());
    }

    // Geometry upload has completed and all inverse transforms have been
    // copied into the shading records. Release the per-instance plans before
    // allocating the traversal tables and TLAS build scratch.
    decltype(state.instance_intersection_plan){}.swap(
        state.instance_intersection_plan);
    decltype(state.ao_local_pin_instance_mask){}.swap(state.ao_local_pin_instance_mask);
    const auto instances_done = Clock::now();
    if (profile && !snapshot.partitioned_instances) {
        LUISA_INFO("[Mesh lights] materials={} instances={} skipped_scans={} "
                   "triangle_visits={} skipped_visits={} emitters={} emission_ms={:.2f}",
                   material_may_emit.size(), snapshot.instances.size(), skipped_instances,
                   candidate_triangles - skipped_triangles, skipped_triangles,
                   state.emissive_triangles.size(), emission_ms);
    }
    state.delta_state->has_partitioned_instances =
        snapshot.partitioned_instances != nullptr;
    data->ooc_instance_partition_cache.reset();
    if (snapshot.partitioned_instances &&
        !snapshot.partitioned_instances->records.empty() &&
        !snapshot.partitioned_instances->cells.empty()) {
        if (!state.options.ooc_instance_partition.enabled) {
            diagnose(
                state.diagnostics,
                "Partitioned instances present while ooc_instance_partition is disabled.");
            return false;
        }
        luisa::vector<OocInstancePartitionTemplateInit> part_templates;
        part_templates.reserve(snapshot.partitioned_instances->templates.size());
        for (const auto &ptpl : snapshot.partitioned_instances->templates) {
            const auto geom_it = state.geometry_indices.find(ptpl.geometry);
            const auto inst_it = partitioned_template_instance_indices.find(
                ptpl.template_instance_id.value);
            if (geom_it == state.geometry_indices.end() ||
                geom_it->second >= data->geometries.size() ||
                !static_cast<bool>(data->geometries[geom_it->second].mesh) ||
                inst_it == partitioned_template_instance_indices.end()) {
                diagnose(
                    state.diagnostics,
                    "Partitioned instance template failed geometry/instance resolution.");
                return false;
            }
            const auto norm_vis =
                ptpl.ray_visibility == ~std::uint32_t{0u}
                    ? scene::all_ray_visibility
                    : ptpl.ray_visibility;
            part_templates.push_back(OocInstancePartitionTemplateInit{
                .mesh_handle = data->geometries[geom_it->second].mesh.handle(),
                .template_object_index = inst_it->second,
                .source_primitive_offset =
                    state.instances[inst_it->second].source_primitive_offset,
                .ray_visibility = static_cast<std::uint8_t>(norm_vis)});
        }
        const auto templates_done = Clock::now();
        data->ooc_instance_partition_cache =
            std::make_shared<OocInstancePartitionCache>(
                data->device, state.options.ooc_instance_partition,
                snapshot.partitioned_instances, std::move(part_templates), data->triangle_self_map);
        if (data->has_shadow_links) {
            data->ooc_instance_partition_cache->bind_shadow_scene(data);
        }
        const auto cache_ready = Clock::now();
        data->ooc_instance_partition_cache->preload_initial(*state.stream);
        if (profile) {
            const auto done = Clock::now();
            LUISA_INFO(
                "PSYCLES_PART_PRELOAD_JSON={{\"fast\":{},\"instances\":{},"
                "\"emission_materials\":{},\"candidate_triangle_visits\":{},"
                "\"skipped_triangle_visits\":{},\"skipped_instance_scans\":{},"
                "\"emissive_triangles\":{},\"instances_ms\":{:.3f},"
                "\"emission_in_instances_ms\":{:.3f},\"resolve_templates_ms\":{:.3f},"
                "\"cache_constructor_ms\":{:.3f},\"preload_initial_ms\":{:.3f},"
                "\"wall_ms\":{:.3f}}}",
                fast_preload, snapshot.instances.size(), material_may_emit.size(),
                candidate_triangles, skipped_triangles, skipped_instances,
                state.emissive_triangles.size(), elapsed_ms(instance_start, instances_done),
                emission_ms, elapsed_ms(instances_done, templates_done),
                elapsed_ms(templates_done, cache_ready), elapsed_ms(cache_ready, done),
                elapsed_ms(instance_start, done));
        }
        trace_vram(data->device, "ooc_part_preload_initial", nullptr);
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
        *state.stream << dummy.positions.copy_from(luisa::span{dummy_positions})
                      << dummy.triangles.copy_from(luisa::span{dummy_triangles})
                      << dummy.mesh.build();
        data->accel.emplace_back(
            dummy.mesh,
            core::device::pack(Mat4f{}),
            std::uint8_t{0u},
            false,
            0u);
    }
    trace_vram(data->device, "instances_emplaced", nullptr);
    return true;
}

}// namespace psycles::render::detail
