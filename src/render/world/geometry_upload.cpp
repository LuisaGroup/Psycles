#include <psycles/platform/host_profiler.h>
#include "geometry_upload.h"
#include <psycles/core/device/pack.h>
#include <psycles/core/transform.h>
#include "geometry/indexed_quads.h"
#include "../schedule/memory/persistent_mesh_budget.h"
#include "geometry/triangle_self_aliases.h"
#include "geometry/triangle_self_map.h"

#include "caustics_upload.h"
#include "../schedule/memory/ooc/accel_cache.h"
#include "displacement_plan.h"
#include "displacement.h"
#include "generated_coordinates.h"
#include "lights/sampling.h"
#include "upload.h"
#include "tangent_space.h"

#include <luisa/backends/ext/accel_archive_ext_interface.h>
#include <psycles/compiler/svm/geometry_scene.h>
#include <psycles/scene/pointiness.h>
#include <psycles/core/parallel.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace psycles::render::detail {

bool upload_scene_geometry(SceneUploadBuildState &state,
                           const scene::SceneSnapshot &snapshot) {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.scene.upload_geometry");
    auto &data = state.data;
    auto reset_upload_stream = [&]() {
        if (state.stream) {
            *state.stream << synchronize();
            state.stream.reset();
        }
        state.stream.emplace(data->device.create_stream());
    };
    trace_vram(data->device, "geom_upload_start", state.stream ? &(*state.stream) : nullptr);
    const bool apply_static_mesh_bvh =
        state.delta_state->apply_static_mesh_bvh;

    struct MeshPrepEntry {
        scene::GeometryId id{};
        const scene::TriangleMeshDesc *geometry{};
        scene::TriangleMeshDesc *mutable_geometry{};
        std::uint32_t primitive_offset{};
    };
    bool any_disp_material = false;
    for (const auto &[mat_id, mat] : snapshot.materials) {
        static_cast<void>(mat_id);
        if (scene::uses_true_displacement(mat.displacement_method) &&
            mat.shader.root(scene::ShaderDomain::displacement)) {
            any_disp_material = true;
            break;
        }
    }
    std::vector<MeshPrepEntry> mesh_entries;
    mesh_entries.reserve(snapshot.geometries.size());
    PrimitiveIntervalResolver primitive_intervals;
    for (const auto &[geometry_id, geometry] : snapshot.geometries) {
        if (geometry.refinement && (geometry.material_slots.size() != 1 ||
                                    geometry.uses_adaptive_subdivision || !geometry.volume_grids.empty())) {
            diagnose(state.diagnostics, "Indexed refinement needs a static, single-material surface.");
            return false;
        }
        if (geometry.positions.empty() || geometry.triangles.empty()) {
            diagnose(
                state.diagnostics,
                "Geometry '" + geometry.name + "' has no triangles.");
            continue;
        }
        const auto primitive_interval =
            primitive_intervals.resolve(
                geometry.triangles.size(),
                scene::source_primitive_offset_of(geometry));
        if (!primitive_interval.offset) {
            diagnose(
                state.diagnostics,
                "Geometry '" + geometry.name +
                    "' has an overlapping or out-of-range Cycles "
                    "primitive interval.");
            continue;
        }
        state.source_primitive_offsets.emplace(
            geometry_id, *primitive_interval.offset);
        scene::TriangleMeshDesc *mutable_geom = nullptr;
        if (state.mutable_snapshot != nullptr) {
            if (const auto mit = state.mutable_snapshot->geometries.find(geometry_id);
                mit != state.mutable_snapshot->geometries.end()) {
                mutable_geom = &mit->second;
            }
        }
        mesh_entries.push_back(MeshPrepEntry{
            .id = geometry_id,
            .geometry = &geometry,
            .mutable_geometry = mutable_geom,
            .primitive_offset = *primitive_interval.offset});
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
                scene::pointiness_attribute_id)) {
            try {
                pointiness_values =
                    scene::make_pointiness_attribute(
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
            core::device::pack(generated_mapping.object_to_generated);
        for (const auto position : geometry.positions) {
            upload.positions.emplace_back(core::device::pack(position));
        }
        if (const auto transform_iter =
                state.static_transform_by_geometry.find(geometry_id);
            transform_iter !=
            state.static_transform_by_geometry.end()) {
            upload.intersection_positions.reserve(
                geometry.positions.size());
            for (const auto position : geometry.positions) {
                upload.intersection_positions.emplace_back(
                    core::device::pack(core::transform::point(
                        transform_iter->second, position)));
            }
        }
        const auto require_vertex_or_corner =
            [&](std::string_view name, scene::MeshAttributeDomain domain) {
                if (domain != scene::MeshAttributeDomain::point &&
                    domain != scene::MeshAttributeDomain::corner) {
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
                ? scene::MeshAttributeDomain::point
                : geometry.normals.domain;
        const auto uv_domain =
            geometry.uv.values.empty()
                ? scene::MeshAttributeDomain::point
                : geometry.uv.domain;
        upload.default_uv_available = geometry.has_default_uv();
        const auto uv_tangent_domain =
            geometry.uv_tangents.values.empty()
                ? scene::MeshAttributeDomain::point
                : geometry.uv_tangents.domain;
        const auto generated_domain =
            geometry.generated.values.empty()
                ? scene::MeshAttributeDomain::point
                : geometry.generated.domain;
        if (!require_vertex_or_corner("normal", normal_domain) ||
            !require_vertex_or_corner("UV", uv_domain) ||
            !require_vertex_or_corner("UV tangent", uv_tangent_domain) ||
            !require_vertex_or_corner("Generated", generated_domain)) {
            return;
        }
        upload.attribute_domains =
            (normal_domain == scene::MeshAttributeDomain::corner
                 ? geometry_normal_corner
                 : 0u) |
            (uv_domain == scene::MeshAttributeDomain::corner
                 ? geometry_uv_corner
                 : 0u) |
            (uv_tangent_domain == scene::MeshAttributeDomain::corner
                 ? geometry_uv_tangent_corner
                 : 0u) |
            (generated_domain == scene::MeshAttributeDomain::corner
                 ? geometry_generated_corner
                 : 0u);
        if (geometry.normals.values.empty()) {
            upload.normals.assign(
                geometry.positions.size(), luisa::make_float3(0.0f));
        } else {
            upload.normals.reserve(geometry.normals.values.size());
            for (const auto value : geometry.normals.values) {
                upload.normals.emplace_back(core::device::pack(value));
            }
        }
        if (geometry.uv.values.empty()) {
            upload.uv.assign(
                geometry.positions.size(), luisa::make_float2(0.0f));
        } else {
            upload.uv.reserve(geometry.uv.values.size());
            for (const auto value : geometry.uv.values) {
                upload.uv.emplace_back(core::device::pack(value));
            }
        }
        // The shared Mikk generator overwrites the complete default corner
        // stream below. Keep the authored input on the mesh for validation,
        // without first making a redundant point-sized staging copy.
        if (geometry_attribute_residency.generated_needed) {
            if (geometry.generated.values.empty()) {
                upload.generated.reserve(geometry.positions.size());
                for (const auto position : geometry.positions) {
                    upload.generated.emplace_back(
                        core::device::pack(generated_mapping.apply(position)));
                }
            } else {
                upload.generated.reserve(geometry.generated.values.size());
                for (const auto value : geometry.generated.values) {
                    upload.generated.emplace_back(core::device::pack(value));
                }
            }
        }
        upload.attributes.reserve(
            geometry.color_attributes.size() +
            geometry.uv_layers.size() * 3u +
            (pointiness_values.empty() ? 0u : 1u));
        if (!pointiness_values.empty()) {
            auto &attribute = upload.attributes.emplace_back();
            attribute.id = scene::pointiness_attribute_id;
            attribute.domain = attribute_domain_point;
            attribute.values.reserve(pointiness_values.size());
            for (const auto value : pointiness_values) {
                attribute.values.emplace_back(
                    luisa::make_float4(value, 0.0f, 0.0f, 0.0f));
            }
        }
        for (const auto &[name, source] : geometry.color_attributes) {
            const auto id = scene::attribute_id(name);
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
        append_named_uv_layers(
            upload, geometry, geometry_attribute_residency, diags);
        upload.triangles.reserve(geometry.triangles.size());
        upload.triangle_material_slots.reserve(geometry.triangles.size());
        if (geometry_attribute_residency.random_per_island_needed) {
            upload.triangle_random_per_island.reserve(geometry.triangles.size());
        }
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
            if (geometry_attribute_residency.random_per_island_needed) {
                upload.triangle_random_per_island.emplace_back(
                    tri_idx < geometry.triangle_random_per_island.size()
                        ? geometry.triangle_random_per_island[tri_idx]
                        : 0.0f);
            }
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
            geometry.ptex_uv.domain == scene::MeshAttributeDomain::corner &&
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
        if ((upload.attribute_domains & geometry_normal_corner) != 0u &&
            !upload.triangles.empty() &&
            upload.normals.size() == upload.triangles.size() * 3u &&
            !upload.positions.empty()) {
            const std::size_t n_verts = upload.positions.size();
            const std::size_t n_tris = upload.triangles.size();
            std::vector<std::uint32_t> packed_vert(n_verts, 0u);
            std::vector<std::uint8_t> seen_vert(n_verts, 0u);
            luisa::vector<luisa::float3> vert_normals(
                n_verts, luisa::make_float3(0.0f, 0.0f, 1.0f));
            bool can_compact_normals = true;
            for (std::size_t t = 0u; t < n_tris; ++t) {
                const auto &tri = upload.triangles[t];
                const std::array<std::uint32_t, 3u> vi{
                    tri.i0, tri.i1, tri.i2};
                const std::array<luisa::float3, 3u> cn{
                    upload.normals[t * 3u + 0u],
                    upload.normals[t * 3u + 1u],
                    upload.normals[t * 3u + 2u]};
                for (std::size_t c = 0u; c < 3u; ++c) {
                    if (vi[c] >= n_verts) {
                        can_compact_normals = false;
                        break;
                    }
                    const auto pn =
                        compiler::svm::pack_geometry_normal(
                            {cn[c].x, cn[c].y, cn[c].z})
                            .value;
                    if (seen_vert[vi[c]] == 0u) {
                        seen_vert[vi[c]] = 1u;
                        packed_vert[vi[c]] = pn;
                        vert_normals[vi[c]] = cn[c];
                    } else if (packed_vert[vi[c]] != pn) {
                        can_compact_normals = false;
                        break;
                    }
                }
                if (!can_compact_normals) {
                    break;
                }
                if (t < upload.triangle_smooth.size() &&
                    upload.triangle_smooth[t] == 0u) {
                    const auto &p0 = upload.positions[tri.i0];
                    const auto &p1 = upload.positions[tri.i1];
                    const auto &p2 = upload.positions[tri.i2];
                    const auto e1 = luisa::make_float3(
                        p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
                    const auto e2 = luisa::make_float3(
                        p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);
                    const auto cr = luisa::make_float3(
                        e1.y * e2.z - e1.z * e2.y,
                        e1.z * e2.x - e1.x * e2.z,
                        e1.x * e2.y - e1.y * e2.x);
                    const float len2 =
                        cr.x * cr.x + cr.y * cr.y + cr.z * cr.z;
                    if (len2 > 1.0e-20f && std::isfinite(len2)) {
                        const float inv_len = 1.0f / std::sqrt(len2);
                        const auto ng = luisa::make_float3(
                            cr.x * inv_len, cr.y * inv_len, cr.z * inv_len);
                        const auto matches_ng = [&](const luisa::float3 &n) noexcept {
                            const float nl2 =
                                n.x * n.x + n.y * n.y + n.z * n.z;
                            if (!(nl2 > 1.0e-20f) || !std::isfinite(nl2)) {
                                return false;
                            }
                            const float inv_nl = 1.0f / std::sqrt(nl2);
                            const float d =
                                (n.x * ng.x + n.y * ng.y + n.z * ng.z) * inv_nl;
                            return d >= 0.9999f;
                        };
                        if (!matches_ng(cn[0u]) || !matches_ng(cn[1u]) ||
                            !matches_ng(cn[2u])) {
                            can_compact_normals = false;
                            break;
                        }
                    }
                }
            }
            if (can_compact_normals) {
                upload.normals = std::move(vert_normals);
                upload.attribute_domains &= ~geometry_normal_corner;
            }
        }
        recompute_tangent_space(
            upload, geometry_attribute_residency.default_tangents_needed);
        initialize_undisplaced_tangent_space(upload);
        if (diags.empty() && entry.mutable_geometry != nullptr &&
            !entry.mutable_geometry->refinement &&
            !entry.mutable_geometry->authoritative_vertex_normals) {
            auto release = [](auto &vec) {
                std::remove_reference_t<decltype(vec)>{}.swap(vec);
            };
            auto &mg = *entry.mutable_geometry;
            release(mg.normals.values);
            release(mg.uv.values);
            release(mg.uv_tangents.values);
            release(mg.generated.values);
            release(mg.triangle_ptex_face_id);
            release(mg.triangle_ptex_face_data);
            release(mg.ptex_uv.values);
            mg.pointiness_source.reset();
            if (!any_disp_material) {
                release(mg.positions);
                release(mg.triangles);
                release(mg.triangle_material_slots);
                release(mg.triangle_smooth);
            }
        }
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

    const bool can_release_redundant_mesh_buffers =
        ooc_cache && !ooc_cache->stats().backend_requires_geometry_rebind &&
        data->shader_runtime &&
        (data->volume_metadata.stack_size == 0u ||
         data->volume_boundary_accel.has_value());
    std::unordered_set<std::uint64_t> keep_bindless_geom_ids;
    if (can_release_redundant_mesh_buffers) {
        const auto emissive_materials =
            collect_emission_sampling_materials(*data);
        const auto has_volume_material = [&](scene::MaterialId mat) noexcept {
            const auto it = data->material_bindings.find(mat);
            return it != data->material_bindings.end() &&
                   (it->second.flags & material_flag_has_volume) != 0u;
        };
        const auto keeps_bindless = [&](scene::MaterialId mat) noexcept {
            return emissive_materials.contains(mat) ||
                   state.surface_bssrdf_materials.contains(mat) ||
                   has_volume_material(mat);
        };
        for (const auto &entry : mesh_entries) {
            if (!entry.geometry->volume_grids.empty()) {
                keep_bindless_geom_ids.insert(entry.id.value);
                continue;
            }
            for (const auto mat : entry.geometry->material_slots) {
                if (keeps_bindless(mat)) {
                    keep_bindless_geom_ids.insert(entry.id.value);
                    break;
                }
            }
        }
        for (const auto &[inst_id, inst] : snapshot.instances) {
            static_cast<void>(inst_id);
            if (keep_bindless_geom_ids.contains(inst.geometry.value)) {
                continue;
            }
            for (const auto mat : inst.material_overrides) {
                if (keeps_bindless(mat)) {
                    keep_bindless_geom_ids.insert(inst.geometry.value);
                    break;
                }
            }
        }
    }

    bool has_any_shader_displacement = false;
    if (can_release_redundant_mesh_buffers && any_disp_material) {
        std::unordered_map<std::uint64_t, const scene::InstanceDesc *>
            first_obj;
        for (const auto &[inst_id, inst] : snapshot.instances) {
            static_cast<void>(inst_id);
            first_obj.try_emplace(inst.geometry.value, &inst);
        }
        for (const auto &entry : mesh_entries) {
            const auto obj_it = first_obj.find(entry.id.value);
            const auto overrides =
                obj_it != first_obj.end() && obj_it->second != nullptr
                    ? std::span<const scene::MaterialId>{
                          obj_it->second->material_overrides}
                    : std::span<const scene::MaterialId>{};
            if (!make_mesh_displacement_plan(
                     *entry.geometry, snapshot.materials, overrides)
                     .empty()) {
                has_any_shader_displacement = true;
                break;
            }
        }
    }
    const bool defer_ooc_mesh_buffers =
        can_release_redundant_mesh_buffers && !has_any_shader_displacement;

    // The immediate/retained source decision precedes the first device
    // allocation. BLAS-only inputs use temporary batch buffers and are
    // budgeted separately by the acceleration cache.
    auto source_budget = PersistentMeshBudget::from_environment();
    const auto charge_source = [&](const GeometryUpload &up, bool fallback) {
        source_budget->charge(up.positions.size() * sizeof(luisa::float3));
        source_budget->charge(up.intersection_positions.size() * sizeof(luisa::float3));
        source_budget->charge(up.triangles.size() * sizeof(Triangle));
        if (!fallback) {
            source_budget->charge(up.triangle_material_slots.size() * sizeof(luisa::uint));
            source_budget->charge(up.triangle_smooth.size() * sizeof(luisa::uint));
        }
    };
    if (source_budget) {
        for (std::size_t i = 0u; i < mesh_entries.size(); ++i) {
            if (!defer_ooc_mesh_buffers || keep_bindless_geom_ids.contains(mesh_entries[i].id.value)) {
                charge_source(state.uploads[i], false);
            }
        }
        LUISA_INFO("PSYCLES_MESH_SOURCES deferred={} retained={} limit={}",
                   defer_ooc_mesh_buffers, source_budget->used(), source_budget->limit());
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
                    ? pack_material_binding(material_iter->second)
                    : inert_material_binding());
        }
        if (geometry.material_slots.empty()) {
            state.geometry_materials.emplace_back(inert_material_binding());
        }

        auto &resource = data->geometries.emplace_back();
        const bool skip_upfront_gpu_buffers =
            defer_ooc_mesh_buffers &&
            !keep_bindless_geom_ids.contains(geometry_id.value);
        if (!skip_upfront_gpu_buffers) {
            resource.positions = data->device.create_buffer<luisa::float3>(
                upload.positions.size());
            resource.triangles = data->device.create_buffer<Triangle>(
                upload.triangles.size());
            resource.triangle_material_slots =
                data->device.create_buffer<luisa::uint>(
                    upload.triangle_material_slots.size());
            resource.triangle_smooth = data->device.create_buffer<luisa::uint>(
                upload.triangle_smooth.size());
            if (!upload.intersection_positions.empty()) {
                resource.intersection_positions.emplace(
                    data->device.create_buffer<luisa::float3>(
                        upload.intersection_positions.size()));
            }
            if (!ooc_cache && !geometry.refinement) {
                resource.mesh = data->device.create_mesh(
                    (apply_static_mesh_bvh &&
                     resource.intersection_positions)
                        ? *resource.intersection_positions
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
            if (resource.intersection_positions) {
                data->heap.emplace_on_update(
                    bindless_base + 9u,
                    *resource.intersection_positions);
            } else {
                data->heap.emplace_on_update(
                    bindless_base + 9u, resource.positions);
            }
            auto *dstorage = data->dstorage_runtime.get();
            const auto ds_mode = data->tuning.scene_upload_dstorage;
            const auto ds_min = data->tuning.scene_upload_dstorage_min_bytes;
            platform::upload_buffer_span_maybe_dstorage(
                dstorage, *state.stream, resource.positions,
                luisa::span{upload.positions}, ds_mode, ds_min);
            platform::upload_buffer_span_maybe_dstorage(
                dstorage, *state.stream, resource.triangles,
                luisa::span{upload.triangles}, ds_mode, ds_min);
            platform::upload_buffer_span_maybe_dstorage(
                dstorage, *state.stream, resource.triangle_material_slots,
                luisa::span{upload.triangle_material_slots}, ds_mode, ds_min);
            platform::upload_buffer_span_maybe_dstorage(
                dstorage, *state.stream, resource.triangle_smooth,
                luisa::span{upload.triangle_smooth}, ds_mode, ds_min);
            if (resource.intersection_positions) {
                platform::upload_buffer_span_maybe_dstorage(
                    dstorage, *state.stream,
                    *resource.intersection_positions,
                    luisa::span{upload.intersection_positions},
                    ds_mode, ds_min);
            }
            queued_copy_bytes +=
                static_cast<std::uint64_t>(upload.positions.size()) *
                    sizeof(luisa::float3) +
                static_cast<std::uint64_t>(upload.triangles.size()) *
                    sizeof(Triangle) +
                static_cast<std::uint64_t>(
                    upload.triangle_material_slots.size()) *
                    sizeof(luisa::uint) +
                static_cast<std::uint64_t>(upload.triangle_smooth.size()) *
                    sizeof(luisa::uint) +
                static_cast<std::uint64_t>(
                    upload.intersection_positions.size()) *
                    sizeof(luisa::float3);
            if (queued_copy_bytes >= kMaxQueuedCopyBytes) {
                *state.stream << synchronize();
                queued_copy_bytes = 0u;
            }
        }
        state.geometry_indices.emplace(geometry_id, index);
        state.geometry_gpu.emplace_back(GeometryGpu{
            .bindless_base = bindless_base,
            .material_offset = material_offset,
            .material_count = static_cast<std::uint32_t>(
                std::max<std::size_t>(geometry.material_slots.size(), 1u)),
            .attribute_domains = upload.attribute_domains,
            .source_primitive_offset =
                state.source_primitive_offsets.at(geometry_id),
            .generated_transform = upload.generated_transform});
    }
    if (queued_copy_bytes > 0u) {
        *state.stream << synchronize();
    }
    if (!state.diagnostics.empty()) {
        return false;
    }
    reset_upload_stream();
    trace_vram(data->device, "mesh_attrs_uploaded", nullptr);

    auto run_ooc_build_and_archive = [&]() {
        if (!ooc_cache || data->geometries.empty()) {
            return;
        }
        std::vector<OocAccelGeometryInit> inits;
        inits.resize(data->geometries.size());
        psycles::parallel_for(
            data->geometries.size(), [&](std::size_t g) {
                if (mesh_entries[g].geometry->refinement) {
                    inits[g].geometry_index = static_cast<std::uint32_t>(g);
                    inits[g].external = true;
                    return;
                }
                const auto &up = state.uploads[g];
                const bool use_intersection_vertices =
                    apply_static_mesh_bvh &&
                    !up.intersection_positions.empty();
                const auto &pos_vec =
                    use_intersection_vertices ? up.intersection_positions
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
                    .use_intersection_positions = use_intersection_vertices,
                    .host_positions = pos_vec.empty() ? nullptr : pos_vec.data(),
                    .host_triangles =
                        up.triangles.empty() ? nullptr : up.triangles.data()};
            });
        ooc_cache->build_and_archive_all(*data, *state.stream, inits);
        trace_vram(data->device, "ooc_build_and_archive_done", nullptr);
        reset_upload_stream();
        trace_vram(data->device, "ooc_after_stream_reset", nullptr);
        if (defer_ooc_mesh_buffers) {
            if (source_budget) {
                // Check the complete fallback before enqueuing any copy. A
                // failed archive must never silently force all BLAS sources
                // back on device beyond the planned allocation.
                for (std::size_t i = 0u; i < mesh_entries.size(); ++i) {
                    const auto &entry = mesh_entries[i];
                    if (!keep_bindless_geom_ids.contains(entry.id.value) &&
                        !entry.geometry->refinement &&
                        !ooc_cache->has_archive(state.geometry_indices.at(entry.id))) {
                        charge_source(state.uploads[i], true);
                    }
                }
            }
            std::uint64_t fallback_copy_bytes = 0u;
            for (std::size_t entry_idx = 0u; entry_idx < mesh_entries.size();
                 ++entry_idx) {
                const auto geom_id = mesh_entries[entry_idx].id;
                if (keep_bindless_geom_ids.contains(geom_id.value)) {
                    continue;
                }
                const auto g = state.geometry_indices.at(geom_id);
                if (mesh_entries[entry_idx].geometry->refinement || ooc_cache->has_archive(g)) {
                    continue;
                }
                const auto &up = state.uploads[g];
                auto &res = data->geometries[g];
                res.positions = data->device.create_buffer<luisa::float3>(
                    up.positions.size());
                res.triangles =
                    data->device.create_buffer<Triangle>(up.triangles.size());
                *state.stream << res.positions.copy_from(luisa::span{up.positions})
                              << res.triangles.copy_from(luisa::span{up.triangles});
                fallback_copy_bytes +=
                    static_cast<std::uint64_t>(up.positions.size()) *
                        sizeof(luisa::float3) +
                    static_cast<std::uint64_t>(up.triangles.size()) *
                        sizeof(Triangle);
                if (!up.intersection_positions.empty()) {
                    res.intersection_positions.emplace(
                        data->device.create_buffer<luisa::float3>(
                            up.intersection_positions.size()));
                    *state.stream
                        << res.intersection_positions->copy_from(
                               luisa::span{up.intersection_positions});
                    fallback_copy_bytes +=
                        static_cast<std::uint64_t>(
                            up.intersection_positions.size()) *
                        sizeof(luisa::float3);
                }
                if (fallback_copy_bytes >= kMaxQueuedCopyBytes) {
                    *state.stream << synchronize();
                    fallback_copy_bytes = 0u;
                }
            }
            if (fallback_copy_bytes > 0u) {
                reset_upload_stream();
            }
            trace_vram(data->device, "ooc_released_redundant_mesh_buffers", nullptr);
        } else if (can_release_redundant_mesh_buffers) {
            for (std::size_t entry_idx = 0u; entry_idx < mesh_entries.size();
                 ++entry_idx) {
                const auto geom_id = mesh_entries[entry_idx].id;
                if (keep_bindless_geom_ids.contains(geom_id.value)) {
                    continue;
                }
                const auto g = state.geometry_indices.at(geom_id);
                if (!ooc_cache->has_archive(g)) {
                    continue;
                }
                const auto bindless_base = g * geometry_bindless_stride;
                for (const auto slot_offset :
                     std::array<std::uint32_t, 5u>{0u, 1u, 4u, 8u, 9u}) {
                    data->heap.remove_buffer_on_update(bindless_base +
                                                       slot_offset);
                }
                auto &res = data->geometries[g];
                res.positions = {};
                res.triangles = {};
                res.triangle_material_slots = {};
                res.triangle_smooth = {};
                res.intersection_positions.reset();
            }
            trace_vram(data->device, "ooc_released_redundant_mesh_buffers", nullptr);
        }
    };

    if (defer_ooc_mesh_buffers) {
        run_ooc_build_and_archive();
    }

    if (data->indexed_quads) {
        try {
            upload_indexed_quads(state, snapshot);
        } catch (const std::exception &e) {
            diagnose(state.diagnostics, std::string{"Indexed quad upload failed: "} + e.what());
            return false;
        }
        reset_upload_stream();
        trace_vram(data->device, "indexed_quads_uploaded", nullptr);
    }

    state.curve_upload = CurveSceneUploadComponent{}.upload(
        data,
        snapshot,
        *state.stream,
        state.geometry_indices,
        state.geometry_gpu,
        state.geometry_materials,
        state.attribute_residency,
        state.next_attribute_slot);
    if (!state.curve_upload.ok()) {
        diagnose(state.diagnostics, state.curve_upload.diagnostic);
        return false;
    }
    reset_upload_stream();
    trace_vram(data->device, "curves_uploaded", nullptr);

    if (!defer_ooc_mesh_buffers) {
        const auto displacement = MeshDisplacementSceneComponent{}.build(
            data,
            *state.stream,
            snapshot,
            state.instance_intersection_plan,
            state.geometry_indices,
            state.source_primitive_offsets,
            state.curve_upload.source_curve_offsets,
            state.uploads);
        if (!displacement.ok()) {
            diagnose(state.diagnostics, displacement.diagnostic);
            return false;
        }
        run_ooc_build_and_archive();
    }
    if (!data->geometries.empty() || !data->curve_geometries.empty()) {
        // Sync BLAS builds before TLAS emplace so backends compact in place and
        // release build scratch buffers prior to TLAS allocation.
        *state.stream << synchronize();
    }
    trace_vram(data->device, "geom_upload_post_sync", nullptr);
    data->blas_build_count = 1u;

    // Match displaced object-space coordinates. Baking a large translation
    // into a float BLAS can round distinct, very close surfaces together.
    // Leave every triangle in all acceleration and shading resources.
    std::vector<std::vector<TriangleSelfAlias>> aliases(mesh_entries.size());
    psycles::parallel_for(mesh_entries.size(), [&](std::size_t i) {
        // Explicit primitive intervals preserve the source renderer's per-face
        // identity. Coincident layers may shade and shadow each other.
        if (mesh_entries[i].geometry->refinement ||
            scene::source_primitive_offset_of(*mesh_entries[i].geometry)) { return; }
        const auto &mesh = state.uploads[i];
        aliases[i] = build_triangle_self_aliases(mesh.positions, mesh.triangles,
                                                  mesh.triangle_material_slots);
    });
    std::vector<luisa::uint> alias_words;
    if (std::any_of(aliases.begin(), aliases.end(), [](const auto &v) { return !v.empty(); })) {
        auto map = std::make_shared<TriangleSelfMap>();
        std::vector<TriangleSelfAlias> global;
        for (std::size_t i = 0u; i < aliases.size(); ++i) {
            if (aliases[i].empty()) { continue; }
            const auto base = mesh_entries[i].primitive_offset;
            map->geometry_offsets.emplace_back(base);
            for (const auto &[primitive, canonical] : aliases[i]) {
                global.push_back({base + primitive, base + canonical});
            }
        }
        alias_words = pack_triangle_self_map(global, map->page_count);
        if (alias_words.empty()) {
            diagnose(state.diagnostics, "Triangle exclusion table exceeds device index range.");
            return false;
        }
        LUISA_INFO("Coincident triangle self-exclusion: meshes={} aliases={} bytes={}",
                   map->geometry_offsets.size(), global.size(), alias_words.size() * sizeof(luisa::uint));
        map->deltas = data->device.create_buffer<luisa::uint>(alias_words.size());
        data->triangle_self_map = std::move(map);
    }

    std::string geometry_diagnostic;
    if (!finalize_shader_scene(
            data,
            snapshot,
            state.instance_intersection_plan,
            state.uploads,
            state.geometry_indices,
            state.source_primitive_offsets,
            state.curve_upload.source_curve_offsets,
            geometry_diagnostic,
            state.uploads,
            state.mutable_snapshot)) {
        diagnose(state.diagnostics, std::move(geometry_diagnostic));
        return false;
    }
    trace_vram(data->device, "svm_buffers_created", state.stream ? &(*state.stream) : nullptr);
    if (data->triangle_self_map) {
        *state.stream << data->triangle_self_map->deltas.copy_from(alias_words.data());
    }
    upload_shader_scene(*state.stream, *data->shader_runtime);
    reset_upload_stream();
    trace_vram(data->device, "svm_scene_uploaded", nullptr);
    data->has_dispersive_materials =
        data->shader_runtime && data->shader_runtime->has_dispersive_materials;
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

}// namespace psycles::render::detail
