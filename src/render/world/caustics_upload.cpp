#include "caustics_upload.h"
#include <psycles/core/device/pack.h>
#include <psycles/core/transform.h>

#include "../shaders/context/shader_identity.h"
#include "upload.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace psycles::render::detail {

void initialize_caustics_shader_masks(SceneData &data) {
    if (data.shader_runtime && data.shader_runtime->objects) {
        for (const auto flags :
             data.shader_runtime->objects->image.object_flags) {
            if ((flags & compiler::svm::SD_OBJECT_CAUSTICS_CASTER) !=
                0u) {
                data.has_caustics_casters = true;
            }
            if ((flags & compiler::svm::SD_OBJECT_CAUSTICS_RECEIVER) !=
                0u) {
                data.has_caustics_receivers = true;
            }
        }
    }
    if (data.shader_runtime && data.shader_runtime->compilation.table.valid) {
        const auto shader_count =
            data.shader_runtime->compilation.table.shader_count;
        data.caustics_caster_shader_mask.assign(shader_count, 0u);
        data.caustics_receiver_shader_mask.assign(shader_count, 0u);
    }
}

void accumulate_caustics_caster_instance(
    SceneUploadBuildState &state,
    const scene::InstanceDesc &instance,
    const scene::TriangleMeshDesc &geometry,
    std::uint32_t instance_index,
    std::uint32_t geometry_index,
    std::uint32_t source_object_index) {
    auto &data = *state.data;
    if (instance.is_caustics_caster || instance.is_caustics_receiver) {
        const auto mark_material_mask = [&](scene::MaterialId mat_id) {
            const auto it = data.material_bindings.find(mat_id);
            if (it == data.material_bindings.end()) {
                return;
            }
            const auto shader_idx =
                it->second.source_shader_index !=
                        shaders::identity::invalid_index
                    ? it->second.source_shader_index
                    : it->second.material_identity;
            if (instance.is_caustics_caster &&
                shader_idx < data.caustics_caster_shader_mask.size()) {
                data.caustics_caster_shader_mask[shader_idx] = 1u;
            }
            if (instance.is_caustics_receiver &&
                shader_idx < data.caustics_receiver_shader_mask.size()) {
                data.caustics_receiver_shader_mask[shader_idx] = 1u;
            }
        };
        for (const auto mat_id : geometry.material_slots) {
            mark_material_mask(mat_id);
        }
        for (const auto mat_id : instance.material_overrides) {
            mark_material_mask(mat_id);
        }
    }
    if (!instance.is_caustics_caster) {
        return;
    }

    const auto &caster_upload = state.uploads[geometry_index];
    const auto &caster_positions = caster_upload.positions;
    const auto tri_count = !caster_upload.triangles.empty()
                               ? caster_upload.triangles.size()
                               : geometry.triangles.size();
    const std::uint32_t obj_tri_offset =
        static_cast<std::uint32_t>(state.caustics_caster_tris.size());
    double obj_area = 0.0;
    std::vector<Vec3f> world_verts(caster_positions.size());
    std::vector<bool> vert_transformed(caster_positions.size(), false);
    Vec3f min_p{std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity()};
    Vec3f max_p{-std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity()};
    auto fetch_world_vert = [&](std::uint32_t v_idx) -> Vec3f {
        if (!vert_transformed[v_idx]) {
            const Vec3f wp = core::transform::point(
                instance.transform,
                core::device::unpack(caster_positions[v_idx]));
            world_verts[v_idx] = wp;
            vert_transformed[v_idx] = true;
            min_p.x = std::min(min_p.x, wp.x);
            min_p.y = std::min(min_p.y, wp.y);
            min_p.z = std::min(min_p.z, wp.z);
            max_p.x = std::max(max_p.x, wp.x);
            max_p.y = std::max(max_p.y, wp.y);
            max_p.z = std::max(max_p.z, wp.z);
        }
        return world_verts[v_idx];
    };
    for (std::size_t primitive_index = 0u;
         primitive_index < tri_count;
         ++primitive_index) {
        const std::array<std::uint32_t, 3u> triangle =
            primitive_index < caster_upload.triangles.size()
                ? std::array<std::uint32_t, 3u>{
                      caster_upload.triangles[primitive_index].i0,
                      caster_upload.triangles[primitive_index].i1,
                      caster_upload.triangles[primitive_index].i2}
                : geometry.triangles[primitive_index];
        if (triangle[0u] >= caster_positions.size() ||
            triangle[1u] >= caster_positions.size() ||
            triangle[2u] >= caster_positions.size()) {
            continue;
        }
        const Vec3f v0 = fetch_world_vert(triangle[0u]);
        const Vec3f v1 = fetch_world_vert(triangle[1u]);
        const Vec3f v2 = fetch_world_vert(triangle[2u]);
        const float ex = v1.x - v0.x;
        const float ey = v1.y - v0.y;
        const float ez = v1.z - v0.z;
        const float fx = v2.x - v0.x;
        const float fy = v2.y - v0.y;
        const float fz = v2.z - v0.z;
        const float cx = ey * fz - ez * fy;
        const float cy = ez * fx - ex * fz;
        const float cz = ex * fy - ey * fx;
        const float area =
            0.5f * std::sqrt(cx * cx + cy * cy + cz * cz);
        if (area > 0.0f) {
            obj_area += static_cast<double>(area);
            state.caustics_caster_tris.emplace_back(CausticsCasterTriangleGpu{
                .instance_id = instance_index,
                .primitive_id = static_cast<luisa::uint>(primitive_index),
                .source_object_index = source_object_index,
                .cdf = static_cast<float>(obj_area)});
        }
    }
    const std::uint32_t obj_tri_count =
        static_cast<std::uint32_t>(state.caustics_caster_tris.size()) -
        obj_tri_offset;
    if (obj_tri_count > 0u && obj_area > 0.0) {
        const double inv_obj_area = 1.0 / obj_area;
        for (std::size_t ti = obj_tri_offset;
             ti < state.caustics_caster_tris.size(); ++ti) {
            state.caustics_caster_tris[ti].cdf = static_cast<float>(
                static_cast<double>(state.caustics_caster_tris[ti].cdf) *
                inv_obj_area);
        }
        state.caustics_caster_tris.back().cdf = 1.0f;
        const Vec3f center{0.5f * (min_p.x + max_p.x),
                           0.5f * (min_p.y + max_p.y),
                           0.5f * (min_p.z + max_p.z)};
        float max_r2 = 0.0f;
        for (std::size_t vi = 0u; vi < world_verts.size(); ++vi) {
            if (!vert_transformed[vi]) {
                continue;
            }
            const float dx = world_verts[vi].x - center.x;
            const float dy = world_verts[vi].y - center.y;
            const float dz = world_verts[vi].z - center.z;
            max_r2 = std::max(max_r2, dx * dx + dy * dy + dz * dz);
        }
        const float radius = std::max(1.0e-4f, std::sqrt(max_r2));
        state.caustics_caster_objs.emplace_back(CausticsCasterObjectGpu{
            .center_radius = luisa::make_float4(center.x, center.y, center.z, radius),
            .tri_offset = obj_tri_offset,
            .tri_count = obj_tri_count,
            .area = static_cast<float>(obj_area),
            .source_object_index = source_object_index});
    }
}

void upload_caustics_caster_buffers(SceneUploadBuildState &state) {
    auto &data = state.data;
    auto &stream = *state.stream;
    if (!state.caustics_caster_tris.empty() &&
        !state.caustics_caster_objs.empty()) {
        data->caustics_caster_triangle_count =
            static_cast<std::uint32_t>(state.caustics_caster_tris.size());
        data->caustics_caster_triangles.emplace(
            data->device.create_buffer<CausticsCasterTriangleGpu>(
                state.caustics_caster_tris.size()));
        platform::upload_buffer_span_maybe_dstorage(
            data->dstorage_runtime.get(), stream,
            *data->caustics_caster_triangles,
            luisa::span{state.caustics_caster_tris},
            data->tuning.scene_upload_dstorage,
            data->tuning.scene_upload_dstorage_min_bytes);
        data->caustics_caster_object_count =
            static_cast<std::uint32_t>(state.caustics_caster_objs.size());
        data->caustics_caster_objects.emplace(
            data->device.create_buffer<CausticsCasterObjectGpu>(
                state.caustics_caster_objs.size()));
        platform::upload_buffer_span_maybe_dstorage(
            data->dstorage_runtime.get(), stream,
            *data->caustics_caster_objects,
            luisa::span{state.caustics_caster_objs},
            data->tuning.scene_upload_dstorage,
            data->tuning.scene_upload_dstorage_min_bytes);
    }
}

}// namespace psycles::render::detail
