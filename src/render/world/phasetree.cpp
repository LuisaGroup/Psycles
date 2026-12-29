#include "phasetree.h"

#include "bindings.h"
#include "geometry.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace psycles::render::detail {

PhaseTreeSceneUploadResult PhaseTreeSceneUploadComponent::upload(
    const std::shared_ptr<SceneData> &data,
    const scene::SceneSnapshot &snapshot,
    Stream &stream,
    std::map<scene::GeometryId, std::uint32_t> &geometry_indices,
    luisa::vector<GeometryGpu> &geometry_gpu,
    luisa::vector<MaterialBindingGpu> &geometry_materials) const {
    PhaseTreeSceneUploadResult result;
    if (snapshot.phasetree_geometries.empty()) {
        return result;
    }

    luisa::vector<PhaseTreeHeaderGpu> headers;
    luisa::vector<PhaseTreeOpGpu> ops;
    headers.reserve(snapshot.phasetree_geometries.size());
    data->phasetree_geometries.reserve(snapshot.phasetree_geometries.size());

    for (const auto &[geometry_id, pt] : snapshot.phasetree_geometries) {
        if (pt.ops.empty()) {
            result.diagnostic =
                "PhaseTree geometry '" + pt.name + "' contains zero SDF ops.";
            return result;
        }
        if (!(pt.bounds_max.x > pt.bounds_min.x &&
              pt.bounds_max.y > pt.bounds_min.y &&
              pt.bounds_max.z > pt.bounds_min.z)) {
            result.diagnostic =
                "PhaseTree geometry '" + pt.name + "' has invalid local bounds.";
            return result;
        }

        const auto op_offset = static_cast<std::uint32_t>(ops.size());
        const auto op_count = static_cast<std::uint32_t>(pt.ops.size());
        for (const auto &op : pt.ops) {
            ops.emplace_back(PhaseTreeOpGpu{
                .p0 = luisa::make_float4(op.p0[0], op.p0[1], op.p0[2], op.p0[3]),
                .p1 = luisa::make_float4(op.p1[0], op.p1[1], op.p1[2], op.p1[3]),
                .p2 = luisa::make_float4(op.p2[0], op.p2[1], op.p2[2], op.p2[3]),
                .meta = luisa::make_uint4(op.op_code, op.combine_op, op.mat_id, op.aux)});
        }

        const auto header_index = static_cast<std::uint32_t>(headers.size());
        headers.emplace_back(PhaseTreeHeaderGpu{
            .bounds_min_eps = luisa::make_float4(
                pt.bounds_min.x, pt.bounds_min.y, pt.bounds_min.z,
                std::max(pt.surface_epsilon, 1.0e-6f)),
            .bounds_max_neps = luisa::make_float4(
                pt.bounds_max.x, pt.bounds_max.y, pt.bounds_max.z,
                std::max(pt.normal_epsilon, 1.0e-5f)),
            .op_range_steps = luisa::make_uint4(
                op_offset,
                op_count,
                std::clamp(pt.max_steps, 16u, 512u),
                std::clamp(pt.refine_steps, 0u, 16u)),
            .phase_flags_lo = luisa::make_uint4(
                pt.phase_flags[0], pt.phase_flags[1], pt.phase_flags[2], pt.phase_flags[3]),
            .phase_flags_hi = luisa::make_uint4(
                pt.phase_flags[4], pt.phase_flags[5], pt.phase_flags[6], pt.phase_flags[7]),
            .step_params = luisa::make_float4(
                std::clamp(pt.step_relaxation, 0.25f, 1.0f), 0.0f, 0.0f, 0.0f)});

        std::vector<luisa::compute::AABB> aabbs;
        if (!pt.sub_bounds.empty()) {
            aabbs.reserve(pt.sub_bounds.size());
            for (const auto &sb : pt.sub_bounds) {
                aabbs.emplace_back(luisa::compute::AABB{
                    .packed_min = {sb[0].x, sb[0].y, sb[0].z},
                    .packed_max = {sb[1].x, sb[1].y, sb[1].z}});
            }
        } else {
            aabbs.emplace_back(luisa::compute::AABB{
                .packed_min = {pt.bounds_min.x, pt.bounds_min.y, pt.bounds_min.z},
                .packed_max = {pt.bounds_max.x, pt.bounds_max.y, pt.bounds_max.z}});
        }

        const auto resource_index =
            static_cast<std::uint32_t>(data->phasetree_geometries.size());
        auto &resource = data->phasetree_geometries.emplace_back();
        resource.bounds = data->device.create_buffer<luisa::compute::AABB>(aabbs.size());
        stream << resource.bounds.copy_from(aabbs.data());
        resource.primitive = data->device.create_procedural_primitive(
            resource.bounds.view(), static_scene_accel_option());
        stream << resource.primitive.build(luisa::compute::Accel::BuildRequest::FORCE_BUILD);

        const auto material_offset =
            static_cast<std::uint32_t>(geometry_materials.size());
        if (pt.material_slots.empty()) {
            geometry_materials.emplace_back(inert_material_binding());
        } else {
            for (const auto mat_id : pt.material_slots) {
                const auto iter = data->material_bindings.find(mat_id);
                geometry_materials.emplace_back(
                    iter != data->material_bindings.end()
                        ? pack_material_binding(iter->second)
                        : inert_material_binding());
            }
        }

        const auto geometry_index = static_cast<std::uint32_t>(geometry_gpu.size());
        geometry_gpu.emplace_back(GeometryGpu{
            .bindless_base = header_index,
            .material_offset = material_offset,
            .material_count = std::max<std::uint32_t>(
                static_cast<std::uint32_t>(pt.material_slots.size()), 1u),
            .attribute_domains = 0u,
            .source_primitive_offset = 0u,
            .source_segment_offset = 0u,
            .primitive_kind = geometry_kind_phasetree,
            .curve_shape = 0u,
            .curve_subdivision_level = 0u,
            .generated_transform = luisa::make_float4x4(1.0f)});

        geometry_indices.emplace(geometry_id, geometry_index);
        result.resource_indices.emplace(geometry_id, resource_index);
        result.header_indices.emplace(geometry_id, header_index);
    }

    data->phasetree_header_buffer.emplace(
        data->device.create_buffer<PhaseTreeHeaderGpu>(headers.size()));
    data->phasetree_op_buffer.emplace(
        data->device.create_buffer<PhaseTreeOpGpu>(ops.size()));
    stream << data->phasetree_header_buffer->copy_from(headers.data())
           << data->phasetree_op_buffer->copy_from(ops.data());
    return result;
}

} // namespace psycles::render::detail
