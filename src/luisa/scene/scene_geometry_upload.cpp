#include "scene_geometry_upload.h"

#include "scene_caustics_upload.h"
#include "../ooc_accel_cache.h"
#include "../path_tracer_displacement_scene.h"
#include "../path_tracer_generated_coordinates.h"
#include "../path_tracer_scene_upload.h"
#include "../path_tracer_tangent_space.h"

#include <luisa/backends/ext/accel_archive_ext_interface.h>
#include <psycles/contract/cycles_pointiness.h>
#include <psycles/core/parallel.h>

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace psycles::luisa_backend::detail {

bool upload_scene_geometry(SceneUploadBuildState &state,
                           const contract::SceneSnapshot &snapshot) {
    auto &data = state.data;
    auto &stream = *state.stream;
    const bool apply_static_mesh_bvh =
        state.delta_state->apply_static_mesh_bvh;

    struct MeshPrepEntry {
        contract::GeometryId id{};
        const contract::TriangleMeshDesc *geometry{};
        std::uint32_t primitive_offset{};
    };
    std::vector<MeshPrepEntry> mesh_entries;
    mesh_entries.reserve(snapshot.geometries.size());
    CyclesPrimitiveIntervalResolver cycles_primitive_intervals;
    for (const auto &[geometry_id, geometry] : snapshot.geometries) {
        if (geometry.positions.empty() || geometry.triangles.empty()) {
            diagnose(
                state.diagnostics,
                "Geometry '" + geometry.name + "' has no triangles.");
            continue;
        }
        const auto cycles_primitive_interval =
            cycles_primitive_intervals.resolve(
                geometry.triangles.size(),
                contract::cycles_primitive_offset_of(geometry));
        if (!cycles_primitive_interval.offset) {
            diagnose(
                state.diagnostics,
                "Geometry '" + geometry.name +
                    "' has an overlapping or out-of-range Cycles "
                    "primitive interval.");
            continue;
        }
        state.cycles_primitive_offsets.emplace(
            geometry_id, *cycles_primitive_interval.offset);
        mesh_entries.push_back(MeshPrepEntry{
            .id = geometry_id,
            .geometry = &geometry,
            .primitive_offset = *cycles_primitive_interval.offset});
    }
    if (!state.diagnostics.empty()) {
        return false;
    }

    state.uploads.resize(mesh_entries.size());
    std::vector<std::vector<std::string>> mesh_diags(mesh_entries.size());
    psycles::parallel_for(mesh_entries.size(), [&](std::size_t i) {
        const auto &entry = mesh_entries[i];
        const auto geometry_id = entry.id;
        const auto &geometry = *entry.geometry;
        auto &diags = mesh_diags[i];
        const auto &geometry_attribute_residency =
            state.attribute_residency.geometry(geometry_id);

        std::vector<float> pointiness_values;
        if (geometry.pointiness_source &&
            geometry_attribute_residency.contains(
                contract::cycles_pointiness_attribute_id)) {
            try {
                pointiness_values =
                    contract::make_cycles_pointiness_attribute(
                        geometry.positions,
                        geometry.pointiness_source->point_normals,
                        geometry.pointiness_source->edges);
            } catch (const std::invalid_argument &error) {
                diags.emplace_back(
                    "Geometry '" + geometry.name +
                    "' has an invalid Cycles Pointiness source: " +
                    error.what() + ".");
                return;
            }
        }

        auto &upload = state.uploads[i];
        upload.positions.reserve(geometry.positions.size());
        const auto generated_mapping =
            make_generated_coordinate_mapping(geometry);
        upload.generated_transform =
            to_luisa(generated_mapping.object_to_generated);
        for (const auto position : geometry.positions) {
            upload.positions.emplace_back(to_luisa(position));
        }
        if (const auto transform_iter =
                state.cycles_static_transform_by_geometry.find(geometry_id);
            transform_iter !=
            state.cycles_static_transform_by_geometry.end()) {
            upload.cycles_intersection_positions.reserve(
                geometry.positions.size());
            for (const auto position : geometry.positions) {
                upload.cycles_intersection_positions.emplace_back(
                    to_luisa(cycles_transform_point(
                        transform_iter->second, position)));
            }
        }
        const auto require_vertex_or_corner =
            [&](std::string_view name, contract::MeshAttributeDomain domain) {
                if (domain != contract::MeshAttributeDomain::point &&
                    domain != contract::MeshAttributeDomain::corner) {
                    diags.emplace_back(
                        "Geometry '" + geometry.name +
                        "' uses unsupported " + std::string{name} +
                        " domain. Cycles primary triangle attributes must "
                        "be point or corner.");
                    return false;
                }
                return true;
            };
        const auto normal_domain =
            geometry.normals.values.empty()
                ? contract::MeshAttributeDomain::point
                : geometry.normals.domain;
        const auto uv_domain =
            geometry.uv.values.empty()
                ? contract::MeshAttributeDomain::point
                : geometry.uv.domain;
        upload.default_uv_available =
            geometry.default_uv_available.value_or(!geometry.uv.values.empty());
        const auto uv_tangent_domain =
            geometry.uv_tangents.values.empty()
                ? contract::MeshAttributeDomain::point
                : geometry.uv_tangents.domain;
        const auto generated_domain =
            geometry.generated.values.empty()
                ? contract::MeshAttributeDomain::point
                : geometry.generated.domain;
        if (!require_vertex_or_corner("normal", normal_domain) ||
            !require_vertex_or_corner("UV", uv_domain) ||
            !require_vertex_or_corner("UV tangent", uv_tangent_domain) ||
            !require_vertex_or_corner("Generated", generated_domain)) {
            return;
        }
        upload.attribute_domains =
            (normal_domain == contract::MeshAttributeDomain::corner
                 ? geometry_normal_corner
                 : 0u) |
            (uv_domain == contract::MeshAttributeDomain::corner
                 ? geometry_uv_corner
                 : 0u) |
            (uv_tangent_domain == contract::MeshAttributeDomain::corner
                 ? geometry_uv_tangent_corner
                 : 0u) |
            (generated_domain == contract::MeshAttributeDomain::corner
                 ? geometry_generated_corner
                 : 0u);
        if (geometry.normals.values.empty()) {
            upload.normals.assign(
                geometry.positions.size(), luisa::make_float3(0.0f));
        } else {
            upload.normals.reserve(geometry.normals.values.size());
            for (const auto value : geometry.normals.values) {
                upload.normals.emplace_back(to_luisa(value));
            }
        }
        if (geometry.uv.values.empty()) {
            upload.uv.assign(
                geometry.positions.size(), luisa::make_float2(0.0f));
        } else {
            upload.uv.reserve(geometry.uv.values.size());
            for (const auto value : geometry.uv.values) {
                upload.uv.emplace_back(to_luisa(value));
            }
        }
        if (geometry.uv_tangents.values.empty()) {
            upload.uv_tangents.assign(
                geometry.positions.size(), luisa::make_float4(0.0f));
        } else {
            upload.uv_tangents.reserve(geometry.uv_tangents.values.size());
            for (const auto value : geometry.uv_tangents.values) {
                upload.uv_tangents.emplace_back(luisa::make_float4(
                    value.x, value.y, value.z, value.w));
            }
        }
        if (geometry.generated.values.empty()) {
            upload.generated.reserve(geometry.positions.size());
            for (const auto position : geometry.positions) {
                upload.generated.emplace_back(
                    to_luisa(generated_mapping.apply(position)));
            }
        } else {
            upload.generated.reserve(geometry.generated.values.size());
            for (const auto value : geometry.generated.values) {
                upload.generated.emplace_back(to_luisa(value));
            }
        }
        upload.attributes.reserve(
            geometry.color_attributes.size() +
            geometry.uv_layers.size() +
            geometry.uv_tangent_layers.size() * 2u +
            (pointiness_values.empty() ? 0u : 1u));
        if (!pointiness_values.empty()) {
            auto &attribute = upload.attributes.emplace_back();
            attribute.id = contract::cycles_pointiness_attribute_id;
            attribute.domain = attribute_domain_point;
            attribute.values.reserve(pointiness_values.size());
            for (const auto value : pointiness_values) {
                attribute.values.emplace_back(
                    luisa::make_float4(value, 0.0f, 0.0f, 0.0f));
            }
        }
        for (const auto &[name, source] : geometry.color_attributes) {
            const auto id = contract::attribute_id(name);
            if (!geometry_attribute_residency.contains(id)) {
                continue;
            }
            auto &attribute = upload.attributes.emplace_back();
            attribute.id = id;
            attribute.domain = encode_attribute_domain(source.domain);
            attribute.values.reserve(source.values.size());
            for (const auto value : source.values) {
                attribute.values.emplace_back(luisa::make_float4(
                    value.x, value.y, value.z, value.w));
            }
        }
        std::map<std::string, std::size_t, std::less<>> uv_attribute_indices;
        for (const auto &[name, source] : geometry.uv_layers) {
            const auto id = contract::uv_attribute_id(name);
            if (!geometry_attribute_residency.contains(id)) {
                continue;
            }
            uv_attribute_indices.emplace(name, upload.attributes.size());
            auto &attribute = upload.attributes.emplace_back();
            attribute.id = id;
            attribute.domain = encode_attribute_domain(source.domain);
            attribute.values.reserve(source.values.size());
            for (const auto value : source.values) {
                attribute.values.emplace_back(
                    luisa::make_float4(value.x, value.y, 0.0f, 0.0f));
            }
        }
        for (const auto &[name, source] : geometry.uv_tangent_layers) {
            const auto tangent_id = contract::uv_tangent_attribute_id(name);
            const auto undisplaced_tangent_id =
                contract::uv_undisplaced_tangent_attribute_id(name);
            const auto retain_tangent =
                geometry_attribute_residency.contains(tangent_id);
            const auto retain_undisplaced =
                geometry_attribute_residency.contains(undisplaced_tangent_id);
            if (!retain_tangent && !retain_undisplaced) {
                continue;
            }
            const auto uv = uv_attribute_indices.find(name);
            if (uv == uv_attribute_indices.end()) {
                diags.emplace_back(
                    "Geometry '" + geometry.name +
                    "' has a named tangent layer without its UV layer.");
                break;
            }
            std::optional<std::size_t> tangent_index;
            if (retain_tangent) {
                tangent_index = upload.attributes.size();
                auto &attribute = upload.attributes.emplace_back();
                attribute.id = tangent_id;
                attribute.domain = encode_attribute_domain(source.domain);
            }
            std::optional<std::size_t> undisplaced_index;
            if (retain_undisplaced) {
                undisplaced_index = upload.attributes.size();
                auto &undisplaced = upload.attributes.emplace_back();
                undisplaced.id = undisplaced_tangent_id;
                undisplaced.domain = encode_attribute_domain(source.domain);
            }
            upload.uv_tangent_layers.emplace_back(UvTangentLayerUpload{
                .uv_attribute_index = uv->second,
                .tangent_attribute_index = tangent_index,
                .undisplaced_tangent_attribute_index = undisplaced_index});
        }
        upload.triangles.reserve(geometry.triangles.size());
        upload.triangle_material_slots.reserve(geometry.triangles.size());
        upload.triangle_random_per_island.reserve(geometry.triangles.size());
        upload.triangle_smooth.reserve(geometry.triangles.size());
        const bool has_ptex_face_id =
            geometry.triangle_ptex_face_id.size() == geometry.triangles.size() &&
            !geometry.triangles.empty();
        const bool has_ptex_face_data =
            !has_ptex_face_id &&
            geometry.triangle_ptex_face_data.size() == geometry.triangles.size() &&
            !geometry.triangles.empty();
        if (has_ptex_face_id || has_ptex_face_data) {
            upload.triangle_ptex_face_id.reserve(geometry.triangles.size());
        }
        for (std::size_t tri_idx = 0u;
             tri_idx < geometry.triangles.size();
             ++tri_idx) {
            const auto triangle = geometry.triangles[tri_idx];
            if (triangle[0u] >= geometry.positions.size() ||
                triangle[1u] >= geometry.positions.size() ||
                triangle[2u] >= geometry.positions.size()) {
                diags.emplace_back(
                    "Geometry '" + geometry.name +
                    "' contains an out-of-range index.");
                break;
            }
            upload.triangles.emplace_back(
                Triangle{triangle[0u], triangle[1u], triangle[2u]});
            upload.triangle_material_slots.emplace_back(
                tri_idx < geometry.triangle_material_slots.size()
                    ? geometry.triangle_material_slots[tri_idx]
                    : 0u);
            upload.triangle_random_per_island.emplace_back(
                tri_idx < geometry.triangle_random_per_island.size()
                    ? geometry.triangle_random_per_island[tri_idx]
                    : 0.0f);
            upload.triangle_smooth.emplace_back(
                tri_idx < geometry.triangle_smooth.size() &&
                        geometry.triangle_smooth[tri_idx] != 0u
                    ? 1u
                    : 0u);
            if (has_ptex_face_id) {
                upload.triangle_ptex_face_id.emplace_back(
                    static_cast<float>(geometry.triangle_ptex_face_id[tri_idx]));
            } else if (has_ptex_face_data) {
                upload.triangle_ptex_face_id.emplace_back(static_cast<float>(
                    geometry.triangle_ptex_face_data[tri_idx] >> 1u));
            }
        }
        if (diags.empty() &&
            !geometry.triangles.empty() &&
            geometry.ptex_uv.domain == contract::MeshAttributeDomain::corner &&
            geometry.ptex_uv.values.size() == geometry.triangles.size() * 3u) {
            upload.ptex_uv_corner.reserve(geometry.ptex_uv.values.size());
            for (const auto &v : geometry.ptex_uv.values) {
                upload.ptex_uv_corner.emplace_back(
                    luisa::make_float2(v.x, v.y));
            }
        }
        if (!diags.empty()) {
            return;
        }
        recompute_cycles_tangent_space(upload);
        initialize_cycles_undisplaced_tangent_space(upload);
    });
    for (auto &diags : mesh_diags) {
        for (auto &msg : diags) {
            diagnose(state.diagnostics, std::move(msg));
        }
    }
    if (!state.diagnostics.empty()) {
        return false;
    }

    std::shared_ptr<OocAccelCache> ooc_cache;
    if (state.options.ooc_accel_cache.enabled && !mesh_entries.empty()) {
        auto candidate = std::make_shared<OocAccelCache>(
            data->device, state.options.ooc_accel_cache);
        if (candidate->supported()) {
            ooc_cache = std::move(candidate);
            data->ooc_accel_cache = ooc_cache;
        }
    }

    std::uint64_t queued_copy_bytes = 0u;
    constexpr std::uint64_t kMaxQueuedCopyBytes = 256ull * 1024ull * 1024ull;

    for (std::size_t i = 0u; i < mesh_entries.size(); ++i) {
        const auto &entry = mesh_entries[i];
        const auto geometry_id = entry.id;
        const auto &geometry = *entry.geometry;
        auto &upload = state.uploads[i];
        const auto index =
            static_cast<std::uint32_t>(data->geometries.size());
        const auto bindless_base = index * geometry_bindless_stride;
        const auto material_offset =
            static_cast<std::uint32_t>(state.geometry_materials.size());
        for (const auto material_id : geometry.material_slots) {
            const auto material_iter =
                data->material_bindings.find(material_id);
            state.geometry_materials.emplace_back(
                material_iter != data->material_bindings.end()
                    ? to_luisa(material_iter->second)
                    : inert_material_binding());
        }
        if (geometry.material_slots.empty()) {
            state.geometry_materials.emplace_back(inert_material_binding());
        }

        auto &resource = data->geometries.emplace_back();
        resource.positions = data->device.create_buffer<luisa::float3>(
            upload.positions.size());
        resource.triangles = data->device.create_buffer<Triangle>(
            upload.triangles.size());
        resource.triangle_material_slots = data->device.create_buffer<luisa::uint>(
            upload.triangle_material_slots.size());
        resource.triangle_smooth = data->device.create_buffer<luisa::uint>(
            upload.triangle_smooth.size());
        if (!upload.cycles_intersection_positions.empty()) {
            resource.cycles_intersection_positions.emplace(
                data->device.create_buffer<luisa::float3>(
                    upload.cycles_intersection_positions.size()));
        }
        if (!ooc_cache) {
            resource.mesh = data->device.create_mesh(
                (apply_static_mesh_bvh && resource.cycles_intersection_positions)
                    ? *resource.cycles_intersection_positions
                    : resource.positions,
                resource.triangles,
                static_scene_accel_option());
        }
        data->heap.emplace_on_update(bindless_base, resource.triangles);
        data->heap.emplace_on_update(bindless_base + 1u, resource.positions);
        data->heap.emplace_on_update(
            bindless_base + 4u, resource.triangle_material_slots);
        data->heap.emplace_on_update(
            bindless_base + 8u, resource.triangle_smooth);
        if (resource.cycles_intersection_positions) {
            data->heap.emplace_on_update(
                bindless_base + 9u, *resource.cycles_intersection_positions);
        } else {
            data->heap.emplace_on_update(
                bindless_base + 9u, resource.positions);
        }
        stream << resource.positions.copy_from(luisa::span{upload.positions})
               << resource.triangles.copy_from(luisa::span{upload.triangles})
               << resource.triangle_material_slots.copy_from(
                      luisa::span{upload.triangle_material_slots})
               << resource.triangle_smooth.copy_from(
                      luisa::span{upload.triangle_smooth});
        if (resource.cycles_intersection_positions) {
            stream << resource.cycles_intersection_positions->copy_from(
                luisa::span{upload.cycles_intersection_positions});
        }
        queued_copy_bytes +=
            static_cast<std::uint64_t>(upload.positions.size()) * sizeof(luisa::float3) +
            static_cast<std::uint64_t>(upload.triangles.size()) * sizeof(Triangle) +
            static_cast<std::uint64_t>(upload.triangle_material_slots.size()) * sizeof(luisa::uint) +
            static_cast<std::uint64_t>(upload.triangle_smooth.size()) * sizeof(luisa::uint) +
            static_cast<std::uint64_t>(upload.cycles_intersection_positions.size()) *
                sizeof(luisa::float3);
        if (queued_copy_bytes >= kMaxQueuedCopyBytes) {
            stream << synchronize();
            queued_copy_bytes = 0u;
        }
        state.geometry_indices.emplace(geometry_id, index);
        state.geometry_gpu.emplace_back(GeometryGpu{
            .bindless_base = bindless_base,
            .material_offset = material_offset,
            .material_count = static_cast<std::uint32_t>(
                std::max<std::size_t>(geometry.material_slots.size(), 1u)),
            .attribute_domains = upload.attribute_domains,
            .cycles_primitive_offset =
                state.cycles_primitive_offsets.at(geometry_id),
            .generated_transform = upload.generated_transform});
    }
    if (queued_copy_bytes > 0u) {
        stream << synchronize();
    }
    if (!state.diagnostics.empty()) {
        return false;
    }

    state.curve_upload = CurveSceneUploadComponent{}.upload(
        data,
        snapshot,
        stream,
        state.geometry_indices,
        state.geometry_gpu,
        state.geometry_materials,
        state.attribute_residency,
        state.next_attribute_slot);
    if (!state.curve_upload.ok()) {
        diagnose(state.diagnostics, state.curve_upload.diagnostic);
        return false;
    }

    const auto displacement = MeshDisplacementSceneComponent{}.build(
        data,
        stream,
        snapshot,
        state.cycles_instance_intersection_plan,
        state.geometry_indices,
        state.cycles_primitive_offsets,
        state.curve_upload.cycles_curve_offsets,
        state.uploads);
    if (!displacement.ok()) {
        diagnose(state.diagnostics, displacement.diagnostic);
        return false;
    }
    if (ooc_cache && !data->geometries.empty()) {
        std::vector<OocAccelGeometryInit> inits;
        inits.resize(data->geometries.size());
        psycles::parallel_for(
            data->geometries.size(), [&](std::size_t g) {
                const auto &res = data->geometries[g];
                const auto &up = state.uploads[g];
                const bool use_cycles_pos =
                    apply_static_mesh_bvh &&
                    static_cast<bool>(res.cycles_intersection_positions);
                const auto &pos_vec =
                    use_cycles_pos ? up.cycles_intersection_positions
                                   : up.positions;
                luisa::float3 bmin = luisa::make_float3(0.0f);
                luisa::float3 bmax = luisa::make_float3(0.0f);
                if (!pos_vec.empty()) {
                    bmin = pos_vec[0u];
                    bmax = pos_vec[0u];
                    for (const auto &p : pos_vec) {
                        bmin = luisa::min(bmin, p);
                        bmax = luisa::max(bmax, p);
                    }
                }
                const auto hash =
                    (!pos_vec.empty() && !up.triangles.empty())
                        ? luisa::compute::accel_archive::
                              compute_static_triangle_geometry_hash(
                                  pos_vec.data(), pos_vec.size(),
                                  sizeof(luisa::float3), up.triangles.data(),
                                  up.triangles.size())
                        : luisa::Hash128{};
                inits[g] = OocAccelGeometryInit{
                    .geometry_index = static_cast<std::uint32_t>(g),
                    .vertex_count = pos_vec.size(),
                    .triangle_count = up.triangles.size(),
                    .bounds_min = bmin,
                    .bounds_max = bmax,
                    .geometry_content_hash = hash,
                    .use_cycles_intersection_positions = use_cycles_pos};
            });
        ooc_cache->build_and_archive_all(*data, stream, inits);
    }
    if (!data->geometries.empty() || !data->curve_geometries.empty()) {
        // Sync BLAS builds before TLAS emplace so backends compact in place and
        // release build scratch buffers prior to TLAS allocation.
        stream << synchronize();
    }
    data->blas_build_count = 1u;

    std::string cycles_svm_geometry_diagnostic;
    if (!finalize_cycles_svm_scene_runtime(
            data,
            snapshot,
            state.cycles_instance_intersection_plan,
            state.uploads,
            state.geometry_indices,
            state.cycles_primitive_offsets,
            state.curve_upload.cycles_curve_offsets,
            cycles_svm_geometry_diagnostic)) {
        diagnose(state.diagnostics, std::move(cycles_svm_geometry_diagnostic));
        return false;
    }
    upload_cycles_svm_scene_runtime(stream, *data->cycles_svm);
    stream << synchronize();
    data->has_dispersive_materials =
        data->cycles_svm && data->cycles_svm->has_dispersive_materials;
    initialize_caustics_shader_masks(*data);
    for (auto &upload : state.uploads) {
        auto release = [](auto &vec) {
            std::remove_reference_t<decltype(vec)>{}.swap(vec);
        };
        release(upload.normals);
        release(upload.uv);
        release(upload.uv_tangents);
        release(upload.undisplaced_positions);
        release(upload.undisplaced_normals);
        release(upload.undisplaced_uv_tangents);
        release(upload.generated);
        release(upload.triangle_random_per_island);
        release(upload.triangle_smooth);
        release(upload.triangle_ptex_face_id);
        release(upload.ptex_uv_corner);
        release(upload.attributes);
        release(upload.uv_tangent_layers);
    }
    return true;
}

}// namespace psycles::luisa_backend::detail
