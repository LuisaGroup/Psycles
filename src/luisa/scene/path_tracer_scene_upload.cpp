#include "path_tracer_scene_upload.h"

#include "../../render/lights/cylinder_light_geometry.h"
#include "../../render/shaders/context/shader_identity.h"
#include "../../render/schedule/memory/geometry_residency_plan.h"
#include "../../render/schedule/memory/vram_residency_planner.h"
#include "../../render/schedule/memory/ooc/accel_cache.h"
#include "../../render/schedule/memory/ooc/instance_partition_cache.h"
#include <psycles/luisa/device_execution.h>
#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <luisa/runtime/rhi/device_memory_info.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <tuple>
#include <vector>

namespace psycles::luisa_backend::detail {

// The small, frequently probed traversal records stay local. Shading-only
// instance records can live in mapped memory if both memory budgets permit it.
[[nodiscard]] bool map_shading_instances(LuisaSceneData &scene, std::size_t count) {
    if (!scene.ooc_accel_cache || !count) { return false; }
    const auto *policy = std::getenv("PSYCLES_OOC_HOST_GEOMETRY");
    if (!host_geometry_enabled(policy)) { return false; }
    if (execution_policy(scene.device).is_cpu()) { return false; }
    const auto &ooc_stats = scene.ooc_accel_cache->stats();
    const auto telemetry = query_planner_budget_telemetry(
        scene.device, scene.ooc_accel_cache->peak_os_budget_bytes(),
        ooc_stats.gpu_budget_bytes > 0ull
            ? std::optional{ooc_stats.gpu_budget_bytes}
            : std::nullopt);
    const auto steady = compute_steady_local_ceiling(telemetry);
    if (steady.health == BudgetHealth::zero_budget_emergency) {
        // Defer cleanly to host if available below.
    }
    const auto info = scene.device.query<luisa::compute::DeviceMemoryInfo>();
    std::uint64_t headroom = steady.live_headroom_bytes;
    if (info && info->free_bytes.has_value()) {
        headroom = std::min(headroom, *info->free_bytes);
    }
    std::uint64_t remaining_reserve = scene.ooc_post_geometry_reserve;
    if (scene.vram_plan.initialized) {
        const auto ledger = scene.vram_plan.current_ledger(
            telemetry.local_usage_bytes.value_or(0ull), 0ull, 0ull);
        remaining_reserve = saturating_add_u64(
            ledger.stage_d_steady_bytes(),
            saturating_add_u64(ledger.stage_c_tables_bytes,
                               ledger.stage_c_tlas_persistent_bytes));
    }
    auto allowance = saturating_sub_u64(headroom, remaining_reserve);
    if (const auto *limit = std::getenv("PSYCLES_OOC_LOCAL_INSTANCE_LIMIT_MIB")) {
        const auto end = limit + std::strlen(limit);
        std::uint64_t mib{};
        const auto result = std::from_chars(limit, end, mib);
        if (result.ec == std::errc{} && result.ptr == end && mib <= (UINT64_MAX >> 20u)) {
            allowance = std::min(allowance, mib << 20u);
        } else {
            LUISA_WARNING("Invalid local instance limit, retaining device allowance.");
        }
    }
    const auto bytes = count * sizeof(InstanceGpu);
    if (bytes <= allowance) { return false; }
    auto *pinned = scene.device.extension<luisa::compute::PinnedMemoryExt>();
    if (!pinned || pinned->device() != scene.device.impl() ||
        !info || !info->discrete_host_mapping.value_or(0u) ||
        bytes > steady.host_svm_credit_bytes) {
        LUISA_WARNING("No mapped space for shading instances: bytes={} host_credit={}",
                      bytes, steady.host_svm_credit_bytes);
        return false;
    }
    auto buffer = pinned->allocate_pinned_memory<InstanceGpu>(
        count, {.write_combined = true, .prefer_host = true});
    if (!buffer || !buffer.native_handle() || buffer.size_bytes() != bytes) {
        LUISA_WARNING("Pinned allocation failed for {} shading instance bytes.", bytes);
        return false;
    }
    scene.instance_buffer = std::move(buffer);
    LUISA_INFO("Mapped shading instances: count={} bytes={} local_allowance={} host_credit={}",
               count, bytes, allowance, steady.host_svm_credit_bytes);
    return true;
}

namespace {

void provide_inert_storage(SceneTableUploadInput input) {
    if (input.light_distribution.empty()) {
        input.light_distribution.emplace_back(LightDistributionGpu{});
    }
    if (input.light_tree_nodes.empty()) {
        input.light_tree_nodes.emplace_back(LightTreeNodeGpu{});
    }
    if (input.light_tree_emitters.empty()) {
        input.light_tree_emitters.emplace_back(LightTreeEmitterGpu{});
    }
    if (input.light_tree_emitter_mappings.empty()) {
        input.light_tree_emitter_mappings.emplace_back(
            ~luisa::uint{0u}, ~luisa::uint{0u});
    }
    if (input.light_tree_triangle_emitter_mappings.empty()) {
        input.light_tree_triangle_emitter_mappings.emplace_back(
            ~luisa::uint{0u}, ~luisa::uint{0u});
    }
    if (input.light_tree_mesh_triangles.empty()) {
        input.light_tree_mesh_triangles.emplace_back(~luisa::uint{0u});
    }
    if (input.light_tree_triangle_lookup.empty()) {
        input.light_tree_triangle_lookup.emplace_back(
            ~luisa::uint{0u},
            ~luisa::uint{0u},
            ~luisa::uint{0u},
            0u);
    }
    if (input.lights.empty()) {
        input.lights.emplace_back(LightGpu{});
    }
    if (input.emissive_triangles.empty()) {
        input.emissive_triangles.emplace_back(EmissiveTriangleGpu{});
    }
    if (input.emissive_triangle_geometries.empty()) {
        input.emissive_triangle_geometries.emplace_back(
            EmissiveTriangleGeometryGpu{});
    }
    if (input.geometry_materials.empty()) {
        input.geometry_materials.emplace_back(inert_material_binding());
    }
    if (input.override_materials.empty()) {
        input.override_materials.emplace_back(inert_material_binding());
    }
    // Empty-world renders are valid Cycles scenes. Luisa buffers cannot be
    // zero-sized; these records stay unreachable without a committed hit.
    if (input.geometries.empty()) {
        input.geometries.emplace_back(GeometryGpu{});
    }
    if (input.instances.empty()) {
        input.instances.emplace_back(InstanceGpu{});
    }
    if (input.ambient_occlusion_object_distances.empty()) {
        input.ambient_occlusion_object_distances.emplace_back(0.0f);
    }
}

}// namespace

SceneTraversalTableBuildResult
build_scene_traversal_tables(SceneTraversalTableBuildInput input) {
    SceneTraversalTableBuildResult result;
    constexpr auto uint_maximum =
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
    if (input.geometry_materials.size() > uint_maximum ||
        input.override_materials.size() > uint_maximum ||
        input.instances.size() > uint_maximum) {
        result.diagnostic =
            "Scene traversal table exceeds the 32-bit device address space.";
        return result;
    }
    const auto material_flag_count =
        input.geometry_materials.size() + input.override_materials.size();
    if (material_flag_count > uint_maximum) {
        result.diagnostic =
            "Scene traversal table exceeds the 32-bit device address space.";
        return result;
    }

    result.material_flags.reserve(material_flag_count);
    for (const auto &binding : input.geometry_materials) {
        result.material_flags.emplace_back(binding.flags);
    }
    for (const auto &binding : input.override_materials) {
        result.material_flags.emplace_back(binding.flags);
    }

    const auto base_material_count =
        static_cast<std::uint32_t>(input.geometry_materials.size());
    result.instances.reserve(input.instances.size());
    for (auto instance_index = std::size_t{0u};
         instance_index < input.instances.size(); ++instance_index) {
        const auto &instance = input.instances[instance_index];
        if (instance.geometry_index >= input.geometries.size()) {
            result.diagnostic =
                "Scene traversal instance references an unavailable geometry.";
            return result;
        }
        const auto &geometry = input.geometries[instance.geometry_index];
        const auto geometry_material_count =
            std::max(geometry.material_count, 1u);
        if (geometry.material_offset > input.geometry_materials.size() ||
            geometry_material_count >
                input.geometry_materials.size() - geometry.material_offset) {
            result.diagnostic =
                "Scene traversal geometry material range is out of bounds.";
            return result;
        }
        if (instance.override_offset > input.override_materials.size() ||
            instance.override_count >
                input.override_materials.size() - instance.override_offset) {
            result.diagnostic =
                "Scene traversal instance override range is out of bounds.";
            return result;
        }
        if (instance.cycles_primitive_offset !=
            geometry.cycles_primitive_offset) {
            result.diagnostic =
                "Scene traversal instance and geometry primitive offsets "
                "disagree.";
            return result;
        }
        if (geometry.primitive_kind >
                scene_traversal_primitive_kind_mask ||
            geometry.curve_subdivision_level >
                scene_traversal_curve_subdivision_maximum) {
            result.diagnostic =
                "Scene traversal primitive metadata cannot be packed exactly.";
            return result;
        }

        const auto cycles_object_index =
            instance.cycles_object_index !=
                    cycles_shader_identity::invalid_index
                ? instance.cycles_object_index
                : static_cast<std::uint32_t>(instance_index);
        result.instances.emplace_back(SceneTraversalInstanceGpu{
            .bindless_base = geometry.bindless_base,
            .geometry_material_offset = geometry.material_offset,
            .geometry_material_count = geometry_material_count,
            .override_material_offset =
                base_material_count + instance.override_offset,
            .override_material_count = instance.override_count,
            .cycles_object_index = cycles_object_index,
            .cycles_primitive_offset = instance.cycles_primitive_offset,
            .primitive_kind_and_curve_subdivision =
                pack_scene_traversal_primitive(
                    geometry.primitive_kind,
                    geometry.curve_subdivision_level)});
    }

    if (!result.instances.empty()) {
        std::uint32_t max_object_index = 0u;
        bool within_object_table_limit = true;
        constexpr std::uint32_t max_dense_object_table_index = 16'777'215u;
        for (const auto &inst : result.instances) {
            if (inst.cycles_object_index > max_dense_object_table_index) {
                within_object_table_limit = false;
                break;
            }
            max_object_index =
                std::max(max_object_index, inst.cycles_object_index);
        }
        if (within_object_table_limit) {
            result.object_to_instance.assign(
                static_cast<std::size_t>(max_object_index) + 1u,
                luisa::make_uint2(~luisa::uint{0u}, 0u));
            bool injective = true;
            for (std::size_t i = 0u; i < result.instances.size(); ++i) {
                const auto obj = result.instances[i].cycles_object_index;
                if (result.object_to_instance[obj].x != ~luisa::uint{0u}) {
                    injective = false;
                    break;
                }
                result.object_to_instance[obj] = luisa::make_uint2(
                    static_cast<luisa::uint>(i),
                    result.instances[i].cycles_primitive_offset);
            }
            if (!injective) {
                result.object_to_instance.clear();
            }
        }
    }

    const auto eval_transparent = [&](const SceneTraversalInstanceGpu &inst_rec,
                                      std::uint32_t slot) noexcept {
        std::uint32_t flags = result.material_flags[
            inst_rec.geometry_material_offset +
            std::min(slot, inst_rec.geometry_material_count - 1u)];
        if (slot < inst_rec.override_material_count) {
            flags = result.material_flags[
                inst_rec.override_material_offset + slot];
        }
        return (flags & material_flag_has_transparent_shadow) != 0u;
    };

    bool has_any_transparent = false;
    bool can_build_triangle_opacity = !result.instances.empty();
    result.shadow_opacity_words.assign(result.instances.size(), 0u);
    std::map<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>,
             luisa::uint>
        mixed_cache;
    for (std::size_t i = 0u; i < result.instances.size(); ++i) {
        const auto &src_inst = input.instances[i];
        const auto &geometry = input.geometries[src_inst.geometry_index];
        const auto &inst_rec = result.instances[i];
        const auto max_slot_probe = std::max(
            inst_rec.geometry_material_count, inst_rec.override_material_count);
        bool seen_transparent = false;
        bool seen_opaque = false;
        for (std::uint32_t s = 0u; s <= max_slot_probe; ++s) {
            if (eval_transparent(inst_rec, s)) {
                seen_transparent = true;
            } else {
                seen_opaque = true;
            }
            if (seen_transparent && seen_opaque) {
                break;
            }
        }
        if (!seen_transparent) {
            result.shadow_opacity_words[i] = 0u;
            continue;
        }
        if (!seen_opaque) {
            result.shadow_opacity_words[i] = ~luisa::uint{0u};
            has_any_transparent = true;
            continue;
        }
        if (geometry.primitive_kind == geometry_kind_triangle &&
            src_inst.geometry_index < input.geometry_uploads.size()) {
            const auto key = std::make_tuple(
                src_inst.geometry_index,
                src_inst.override_offset,
                src_inst.override_count);
            auto cached = mixed_cache.find(key);
            if (cached == mixed_cache.end()) {
                const auto &upload =
                    input.geometry_uploads[src_inst.geometry_index];
                const auto tri_count = upload.triangles.size();
                bool tri_transparent = false;
                bool tri_opaque = false;
                for (std::size_t prim = 0u; prim < tri_count; ++prim) {
                    const auto slot =
                        prim < upload.triangle_material_slots.size()
                            ? upload.triangle_material_slots[prim]
                            : 0u;
                    if (eval_transparent(inst_rec, slot)) {
                        tri_transparent = true;
                    } else {
                        tri_opaque = true;
                    }
                    if (tri_transparent && tri_opaque) {
                        break;
                    }
                }
                luisa::uint code = 0u;
                if (!tri_transparent) {
                    code = 0u;
                } else if (!tri_opaque) {
                    code = ~luisa::uint{0u};
                } else {
                    const auto word_count = (tri_count + 31u) / 32u;
                    if (result.shadow_opacity_words.size() + word_count >=
                        static_cast<std::size_t>(~luisa::uint{0u})) {
                        can_build_triangle_opacity = false;
                        has_any_transparent = true;
                        continue;
                    }
                    code = static_cast<luisa::uint>(
                        result.shadow_opacity_words.size());
                    result.shadow_opacity_words.resize(
                        result.shadow_opacity_words.size() + word_count, 0u);
                    for (std::size_t prim = 0u; prim < tri_count; ++prim) {
                        const auto slot =
                            prim < upload.triangle_material_slots.size()
                                ? upload.triangle_material_slots[prim]
                                : 0u;
                        if (eval_transparent(inst_rec, slot)) {
                            result.shadow_opacity_words[code + (prim >> 5u)] |=
                                (1u << (prim & 31u));
                        }
                    }
                }
                cached = mixed_cache.emplace(key, code).first;
            }
            const auto code = cached->second;
            result.shadow_opacity_words[i] = code;
            has_any_transparent |= (code != 0u);
        } else {
            // Non-triangle instances (curves) are visited only through
            // ProceduralCandidate, which resolves curve material flags directly.
            // Keep triangle shadow-opacity words valid for all surface instances.
            result.shadow_opacity_words[i] = ~luisa::uint{0u};
            has_any_transparent = true;
        }
    }
    if (!can_build_triangle_opacity) {
        result.shadow_opacity_words.clear();
    }
    result.has_transparent_shadow_materials = has_any_transparent;
    return result;
}

std::uint32_t encode_attribute_domain(
    contract::MeshAttributeDomain domain) noexcept {
    switch (domain) {
        case contract::MeshAttributeDomain::point:
            return attribute_domain_point;
        case contract::MeshAttributeDomain::corner:
            return attribute_domain_corner;
        case contract::MeshAttributeDomain::face:
            return attribute_domain_face;
    }
    return attribute_domain_point;
}

Vec3f from_luisa(luisa::float3 value) noexcept {
    return {value.x, value.y, value.z};
}

namespace {

template<typename T>
void ensure_non_empty_light_vector(luisa::vector<T> &values) {
    if (values.empty()) {
        values.emplace_back();
    }
}

template<typename T>
bool prepare_light_buffer(luisa::compute::Device &device,
                          Buffer<T> &buffer,
                          std::size_t required_size,
                          bool force_recreate) {
    const bool reused = !force_recreate && buffer && buffer.size() == required_size;
    if (!reused) {
        buffer = device.create_buffer<T>(required_size);
    }
    return reused;
}

template<typename T>
bool prepare_optional_light_buffer(luisa::compute::Device &device,
                                   std::optional<Buffer<T>> &buffer,
                                   std::size_t required_size,
                                   bool force_recreate) {
    const bool reused = !force_recreate && buffer.has_value() &&
                        buffer->size() == required_size;
    if (!reused) {
        buffer.emplace(device.create_buffer<T>(required_size));
    }
    return reused;
}

template<typename InputLike>
bool prepare_all_light_buffers(const std::shared_ptr<LuisaSceneData> &scene,
                               const InputLike &input,
                               const IntersectableLightsAndGuide &guide,
                               bool force_recreate) {
    bool all_reused = true;
    all_reused &= prepare_light_buffer(
        scene->device, scene->light_buffer, input.lights.size(),
        force_recreate);
    all_reused &= prepare_light_buffer(
        scene->device, scene->intersectable_light_bounds,
        guide.intersectable_light_bounds.size(), force_recreate);
    all_reused &= prepare_light_buffer(
        scene->device, scene->intersectable_light_indices,
        guide.intersectable_light_indices.size(), force_recreate);
    all_reused &= prepare_light_buffer(
        scene->device, scene->intersectable_light_bvh_nodes,
        guide.intersectable_light_bvh_nodes.size(), force_recreate);
    all_reused &= prepare_light_buffer(
        scene->device, scene->emissive_triangle_buffer,
        input.emissive_triangles.size(), force_recreate);
    all_reused &= prepare_optional_light_buffer(
        scene->device, scene->emissive_triangle_geometry_buffer,
        input.emissive_triangle_geometries.size(), force_recreate);
    all_reused &= prepare_light_buffer(
        scene->device, scene->light_distribution_buffer,
        input.light_distribution.size(), force_recreate);
    all_reused &= prepare_optional_light_buffer(
        scene->device, scene->light_distribution_payload_buffer,
        guide.light_distribution_payload.size(), force_recreate);
    all_reused &= prepare_light_buffer(
        scene->device, scene->light_distribution_cdf_buffer,
        guide.light_distribution_cdf.size(), force_recreate);
    all_reused &= prepare_light_buffer(
        scene->device, scene->light_distribution_cdf_guide_buffer,
        guide.light_distribution_cdf_guide.size(), force_recreate);
    all_reused &= prepare_light_buffer(
        scene->device, scene->light_tree_node_buffer,
        input.light_tree_nodes.size(), force_recreate);
    all_reused &= prepare_light_buffer(
        scene->device, scene->light_tree_emitter_buffer,
        input.light_tree_emitters.size(), force_recreate);
    all_reused &= prepare_light_buffer(
        scene->device, scene->light_tree_emitter_mapping_buffer,
        input.light_tree_emitter_mappings.size(), force_recreate);
    all_reused &= prepare_light_buffer(
        scene->device, scene->light_tree_triangle_emitter_mapping_buffer,
        input.light_tree_triangle_emitter_mappings.size(), force_recreate);
    all_reused &= prepare_light_buffer(
        scene->device, scene->light_tree_mesh_triangle_buffer,
        input.light_tree_mesh_triangles.size(), force_recreate);
    all_reused &= prepare_light_buffer(
        scene->device, scene->light_tree_triangle_lookup_buffer,
        input.light_tree_triangle_lookup.size(), force_recreate);
    return all_reused;
}

template<typename InputLike>
void enqueue_light_buffer_copies(const std::shared_ptr<LuisaSceneData> &scene,
                               Stream &stream,
                               const InputLike &input,
                               const IntersectableLightsAndGuide &guide) {
    auto *dstorage = scene->dstorage_runtime.get();
    const auto ds_mode = scene->tuning.scene_upload_dstorage;
    const auto ds_min = scene->tuning.scene_upload_dstorage_min_bytes;
    auto upload = [&](auto &dst, const auto &src) noexcept {
        upload_buffer_span_maybe_dstorage(
            dstorage, stream, dst, luisa::span{src}, ds_mode, ds_min);
    };
    upload(scene->light_buffer, input.lights);
    upload(scene->intersectable_light_bounds, guide.intersectable_light_bounds);
    upload(scene->intersectable_light_indices, guide.intersectable_light_indices);
    upload(scene->intersectable_light_bvh_nodes,
           guide.intersectable_light_bvh_nodes);
    upload(scene->emissive_triangle_buffer, input.emissive_triangles);
    upload(*scene->emissive_triangle_geometry_buffer,
           input.emissive_triangle_geometries);
    upload(scene->light_distribution_buffer, input.light_distribution);
    upload(*scene->light_distribution_payload_buffer,
           guide.light_distribution_payload);
    upload(scene->light_distribution_cdf_buffer, guide.light_distribution_cdf);
    upload(scene->light_distribution_cdf_guide_buffer,
           guide.light_distribution_cdf_guide);
    upload(scene->light_tree_node_buffer, input.light_tree_nodes);
    upload(scene->light_tree_emitter_buffer, input.light_tree_emitters);
    upload(scene->light_tree_emitter_mapping_buffer,
           input.light_tree_emitter_mappings);
    upload(scene->light_tree_triangle_emitter_mapping_buffer,
           input.light_tree_triangle_emitter_mappings);
    upload(scene->light_tree_mesh_triangle_buffer,
           input.light_tree_mesh_triangles);
    upload(scene->light_tree_triangle_lookup_buffer,
           input.light_tree_triangle_lookup);
}

struct IntersectableLightAabb {
    luisa::float3 min;
    luisa::float3 max;
};

[[nodiscard]] bool make_intersectable_light_aabb(
    luisa::float3 center, double half_x, double half_y, double half_z,
    IntersectableLightAabb &out) noexcept {
    const auto axis = [&](double half, float c, float &lo, float &hi) noexcept {
        const double half_d = std::max(half, 0.0);
        if (!std::isfinite(half_d) || half_d > 1.0e15) { return false; }
        const double pad = half_d * 0.01 + 1.0e-2 +
                           1.0e-5 * (std::fabs(static_cast<double>(c)) +
                                     half_d);
        const double lo_d = static_cast<double>(c) - half_d - pad;
        const double hi_d = static_cast<double>(c) + half_d + pad;
        if (!std::isfinite(lo_d) || !std::isfinite(hi_d) ||
            std::fabs(lo_d) > 1.0e15 || std::fabs(hi_d) > 1.0e15) {
            return false;
        }
        // Round the stored bounds outward so float truncation can never
        // shrink the conservative AABB.
        lo = std::nextafter(static_cast<float>(lo_d),
                            -std::numeric_limits<float>::infinity());
        hi = std::nextafter(static_cast<float>(hi_d),
                            std::numeric_limits<float>::infinity());
        return std::isfinite(lo) && std::isfinite(hi) && lo < hi;
    };
    return axis(half_x, center.x, out.min.x, out.max.x) &&
           axis(half_y, center.y, out.min.y, out.max.y) &&
           axis(half_z, center.z, out.min.z, out.max.z);
}

struct IntersectableLightBuildItem {
    luisa::float4 bound;
    luisa::uint light_index;
    luisa::float3 aabb_min;
    luisa::float3 aabb_max;
};

struct IntersectableLightBvhChild {
    luisa::float3 min;
    luisa::float3 max;
    std::uint32_t ref{0u};
    std::uint32_t count{0u};
};

// OPT-12 host-side BVH for analytic lights. Internal nodes store BOTH child
// AABBs in 4 x uint4 (one 64 B cache line) so integer descriptors never pass
// through float registers (immune to GPU FTZ subnormal flushing):
//   [0] = (as_uint(left.min.xyz),  left.ref)
//   [1] = (as_uint(left.max.xyz),  left.count)
//   [2] = (as_uint(right.min.xyz), right.ref)
//   [3] = (as_uint(right.max.xyz), right.count)
// count == 0 marks an internal child (ref = internal node index); count > 0
// marks a leaf child (ref = first compact light index, count = leaf size).
// Splitting at the element-count median keeps the tree balanced by count, so
// the GPU traversal stack depth is bounded by the maximum leaf depth.
class IntersectableLightBvhBuilder {
  public:
    static constexpr std::uint32_t max_leaf_size = 4u;
    static constexpr std::uint32_t max_stack_depth = 24u;

    explicit IntersectableLightBvhBuilder(
        std::vector<IntersectableLightBuildItem> &items) noexcept
        : _items{items} {}

    [[nodiscard]] bool build(std::size_t count) noexcept {
        if (count < 2u) { return false; }
        _nodes.reserve(count * 4u);
        const auto root = build_range(0u, count, 0u);
        return !_failed && root.count == 0u && !_nodes.empty();
    }

    [[nodiscard]] luisa::vector<luisa::uint4> &nodes() noexcept {
        return _nodes;
    }
    [[nodiscard]] std::uint32_t max_depth() const noexcept {
        return std::max(1u, _max_depth);
    }

  private:
    [[nodiscard]] static float centroid_component(
        const IntersectableLightBuildItem &item,
        std::uint32_t axis) noexcept {
        if (axis == 0u) { return 0.5f * (item.aabb_min.x + item.aabb_max.x); }
        if (axis == 1u) { return 0.5f * (item.aabb_min.y + item.aabb_max.y); }
        return 0.5f * (item.aabb_min.z + item.aabb_max.z);
    }

    [[nodiscard]] IntersectableLightBvhChild build_range(
        std::size_t begin, std::size_t end,
        std::uint32_t level) noexcept {
        IntersectableLightBvhChild child{};
        if (_failed || begin >= end) {
            _failed = true;
            return child;
        }
        const auto count = end - begin;
        auto mn = _items[begin].aabb_min;
        auto mx = _items[begin].aabb_max;
        float cmin[3] = {
            centroid_component(_items[begin], 0u),
            centroid_component(_items[begin], 1u),
            centroid_component(_items[begin], 2u)};
        float cmax[3] = {cmin[0], cmin[1], cmin[2]};
        for (std::size_t i = begin + 1u; i < end; ++i) {
            const auto &item = _items[i];
            mn.x = std::min(mn.x, item.aabb_min.x);
            mn.y = std::min(mn.y, item.aabb_min.y);
            mn.z = std::min(mn.z, item.aabb_min.z);
            mx.x = std::max(mx.x, item.aabb_max.x);
            mx.y = std::max(mx.y, item.aabb_max.y);
            mx.z = std::max(mx.z, item.aabb_max.z);
            for (std::uint32_t a = 0u; a < 3u; ++a) {
                const float c = centroid_component(item, a);
                cmin[a] = std::min(cmin[a], c);
                cmax[a] = std::max(cmax[a], c);
            }
        }
        child.min = mn;
        child.max = mx;
        if (count <= max_leaf_size) {
            if (level > max_stack_depth || begin > 0x0FFFFFFFu) {
                _failed = true;
                return child;
            }
            child.ref = static_cast<std::uint32_t>(begin);
            child.count = static_cast<std::uint32_t>(count);
            _max_depth = std::max(_max_depth, level);
            return child;
        }
        if (level >= max_stack_depth) {
            _failed = true;
            return child;
        }
        const auto node_index =
            static_cast<std::uint32_t>(_nodes.size() / 4u);
        if (node_index >= 0x7FFFFFFFu) {
            _failed = true;
            return child;
        }
        const float extent[3] = {cmax[0] - cmin[0],
                                 cmax[1] - cmin[1],
                                 cmax[2] - cmin[2]};
        const std::uint32_t axis =
            extent[0] >= extent[1]
                ? (extent[0] >= extent[2] ? 0u : 2u)
                : (extent[1] >= extent[2] ? 1u : 2u);
        const auto mid = begin + count / 2u;
        std::nth_element(
            _items.begin() + static_cast<std::ptrdiff_t>(begin),
            _items.begin() + static_cast<std::ptrdiff_t>(mid),
            _items.begin() + static_cast<std::ptrdiff_t>(end),
            [axis](const IntersectableLightBuildItem &a,
                   const IntersectableLightBuildItem &b) noexcept {
                const auto ca =
                    IntersectableLightBvhBuilder::centroid_component(a, axis);
                const auto cb =
                    IntersectableLightBvhBuilder::centroid_component(b, axis);
                if (ca != cb) { return ca < cb; }
                return a.light_index < b.light_index;
            });
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            _nodes.emplace_back(luisa::make_uint4(0u));
        }
        const auto left = build_range(begin, mid, level + 1u);
        const auto right = build_range(mid, end, level + 1u);
        if (_failed) { return child; }
        const auto base = static_cast<std::size_t>(node_index) * 4u;
        _nodes[base + 0u] = luisa::make_uint4(
            std::bit_cast<luisa::uint>(left.min.x),
            std::bit_cast<luisa::uint>(left.min.y),
            std::bit_cast<luisa::uint>(left.min.z),
            left.ref);
        _nodes[base + 1u] = luisa::make_uint4(
            std::bit_cast<luisa::uint>(left.max.x),
            std::bit_cast<luisa::uint>(left.max.y),
            std::bit_cast<luisa::uint>(left.max.z),
            left.count);
        _nodes[base + 2u] = luisa::make_uint4(
            std::bit_cast<luisa::uint>(right.min.x),
            std::bit_cast<luisa::uint>(right.min.y),
            std::bit_cast<luisa::uint>(right.min.z),
            right.ref);
        _nodes[base + 3u] = luisa::make_uint4(
            std::bit_cast<luisa::uint>(right.max.x),
            std::bit_cast<luisa::uint>(right.max.y),
            std::bit_cast<luisa::uint>(right.max.z),
            right.count);
        child.ref = node_index;
        child.count = 0u;
        return child;
    }

    std::vector<IntersectableLightBuildItem> &_items;
    luisa::vector<luisa::uint4> _nodes;
    std::uint32_t _max_depth{0u};
    bool _failed{false};
};

}// namespace

std::uint32_t intersectable_light_bvh_threshold() noexcept {
    static const std::uint32_t threshold = []() noexcept -> std::uint32_t {
        const auto *text =
            std::getenv("PSYCLES_INTERSECTABLE_LIGHT_BVH_THRESHOLD");
        if (text == nullptr || *text == '\0') { return 16u; }
        const auto *end = text + std::strlen(text);
        std::uint64_t value{};
        const auto result = std::from_chars(text, end, value);
        if (result.ec != std::errc{} || result.ptr != end ||
            value > std::numeric_limits<std::uint32_t>::max()) {
            LUISA_WARNING(
                "Invalid PSYCLES_INTERSECTABLE_LIGHT_BVH_THRESHOLD='{}', using 16.",
                text);
            return 16u;
        }
        return static_cast<std::uint32_t>(value);
    }();
    return threshold;
}

IntersectableLightsAndGuide
build_intersectable_lights_and_guide(
    std::uint32_t light_count,
    std::uint32_t light_distribution_count,
    std::span<const LightGpu> lights,
    std::span<const LightDistributionGpu> light_distribution) {
    IntersectableLightsAndGuide out;
    const std::size_t regular_light_count = std::min<std::size_t>(
        light_count, lights.size());
    out.intersectable_light_bounds.reserve(regular_light_count);
    out.intersectable_light_indices.reserve(regular_light_count);
    std::vector<IntersectableLightAabb> light_aabbs;
    light_aabbs.reserve(regular_light_count);
    bool has_unbounded_light = false;
    constexpr auto area_type = static_cast<std::uint32_t>(LightType::area);
    constexpr auto point_type = static_cast<std::uint32_t>(LightType::point);
    constexpr auto spot_type = static_cast<std::uint32_t>(LightType::spot);
    for (std::size_t light_index = 0u;
         light_index < regular_light_count; ++light_index) {
        const auto &light = lights[light_index];
        const bool use_mis = (light.flags & light_flag_use_mis) != 0u;
        if (!use_mis && light.visibility_mask == 0u) {
            continue;
        }
        float bound_w = 0.0f;
        double aabb_half_x = 0.0;
        double aabb_half_y = 0.0;
        double aabb_half_z = 0.0;
        bool aabb_supported = false;
        if (light.type == area_type) {
            if (!(light_gpu_size_u(light) > 0.0f && light_gpu_size_v(light) > 0.0f)) {
                continue;
            }
            const auto az = light_gpu_axis_z(light);
            const auto dot3 = [](luisa::float3 a, luisa::float3 b) noexcept {
                return a.x * b.x + a.y * b.y + a.z * b.z;
            };
            const auto ax_z = dot3(light_gpu_axis_x(light), az);
            const auto ay_z = dot3(light_gpu_axis_y(light), az);
            const auto u_proj = luisa::make_float3(
                light_gpu_axis_x(light).x - ax_z * az.x,
                light_gpu_axis_x(light).y - ax_z * az.y,
                light_gpu_axis_x(light).z - ax_z * az.z);
            const auto v_proj = luisa::make_float3(
                light_gpu_axis_y(light).x - ay_z * az.x,
                light_gpu_axis_y(light).y - ay_z * az.y,
                light_gpu_axis_y(light).z - ay_z * az.z);
            const double a = static_cast<double>(dot3(u_proj, u_proj));
            const double b = static_cast<double>(dot3(u_proj, v_proj));
            const double d = static_cast<double>(dot3(v_proj, v_proj));
            const double det = a * d - b * b;
            if (det > 1.0e-12) {
                const double inv_det = 1.0 / det;
                const double su = 0.5 * static_cast<double>(light_gpu_size_u(light));
                const double sv = 0.5 * static_cast<double>(light_gpu_size_v(light));
                const double ex = (d * static_cast<double>(u_proj.x) -
                                   b * static_cast<double>(v_proj.x)) *
                                  inv_det;
                const double ey = (d * static_cast<double>(u_proj.y) -
                                   b * static_cast<double>(v_proj.y)) *
                                  inv_det;
                const double ez = (d * static_cast<double>(u_proj.z) -
                                   b * static_cast<double>(v_proj.z)) *
                                  inv_det;
                const double fx = (a * static_cast<double>(v_proj.x) -
                                   b * static_cast<double>(u_proj.x)) *
                                  inv_det;
                const double fy = (a * static_cast<double>(v_proj.y) -
                                   b * static_cast<double>(u_proj.y)) *
                                  inv_det;
                const double fz = (a * static_cast<double>(v_proj.z) -
                                   b * static_cast<double>(u_proj.z)) *
                                  inv_det;
                const double hux = su * ex;
                const double huy = su * ey;
                const double huz = su * ez;
                const double hvx = sv * fx;
                const double hvy = sv * fy;
                const double hvz = sv * fz;
                const double px = hux + hvx;
                const double py = huy + hvy;
                const double pz = huz + hvz;
                const double mx = hux - hvx;
                const double my = huy - hvy;
                const double mz = huz - hvz;
                const double r_sq = std::max(
                    px * px + py * py + pz * pz,
                    mx * mx + my * my + mz * mz);
                const double r = std::sqrt(std::max(r_sq, 0.0));
                const double r_pad = r * 1.01 + 1.0e-2;
                const double bound_w_d = std::min(r_pad * r_pad, 1.0e36);
                bound_w = std::isfinite(bound_w_d)
                              ? static_cast<float>(bound_w_d)
                              : 1.0e38f;
                // Exact area-light corners are center +/- su*e +/- sv*f, so
                // the tight world-space half-extent per axis is |hu| + |hv|.
                aabb_half_x = std::abs(hux) + std::abs(hvx);
                aabb_half_y = std::abs(huy) + std::abs(hvy);
                aabb_half_z = std::abs(huz) + std::abs(hvz);
                aabb_supported = true;
            } else {
                bound_w = 1.0e38f;
                has_unbounded_light = true;
            }
        } else if (light.type == static_cast<std::uint32_t>(LightType::cylinder)) {
            const double r = cylinder_light::bound_radius(light) * 1.01 + 1.0e-2;
            bound_w = static_cast<float>(std::min(r * r, 1.0e38));
            const auto axis_extent = [](double half_u, double half_v,
                                        double half_w, luisa::float3 ax,
                                        luisa::float3 ay, luisa::float3 az,
                                        std::uint32_t component) noexcept {
                const auto comp = [component](luisa::float3 v) noexcept {
                    return component == 0u ? v.x
                                           : (component == 1u ? v.y : v.z);
                };
                return half_u * std::abs(comp(ax)) +
                       half_v * std::abs(comp(ay)) +
                       half_w * std::abs(comp(az));
            };
            const double half_u = 0.5 * static_cast<double>(light_gpu_size_u(light));
            const double half_v = static_cast<double>(light_gpu_size_v(light));
            const double half_w = static_cast<double>(light_gpu_radius(light));
            aabb_half_x = axis_extent(half_u, half_v, half_w, light_gpu_axis_x(light),
                                      light_gpu_axis_y(light), light_gpu_axis_z(light), 0u);
            aabb_half_y = axis_extent(half_u, half_v, half_w, light_gpu_axis_x(light),
                                      light_gpu_axis_y(light), light_gpu_axis_z(light), 1u);
            aabb_half_z = axis_extent(half_u, half_v, half_w, light_gpu_axis_x(light),
                                      light_gpu_axis_y(light), light_gpu_axis_z(light), 2u);
            aabb_supported = true;
        } else if (light.type == point_type || light.type == spot_type) {
            if (!(light_gpu_radius(light) > 0.0f)) {
                continue;
            }
            const double r_pad =
                static_cast<double>(light_gpu_radius(light)) * 1.01 + 1.0e-2;
            const double bound_w_d = std::min(r_pad * r_pad, 1.0e36);
            bound_w = std::isfinite(bound_w_d)
                          ? static_cast<float>(bound_w_d)
                          : 1.0e38f;
            aabb_half_x = static_cast<double>(light_gpu_radius(light));
            aabb_half_y = aabb_half_x;
            aabb_half_z = aabb_half_x;
            aabb_supported = true;
        } else {
            continue;
        }
        out.intersectable_light_bounds.emplace_back(
            luisa::make_float4(light_gpu_position(light).x, light_gpu_position(light).y,
                               light_gpu_position(light).z, bound_w));
        out.intersectable_light_indices.emplace_back(
            static_cast<luisa::uint>(light_index));
        IntersectableLightAabb aabb{
            luisa::make_float3(0.0f), luisa::make_float3(0.0f)};
        if (!aabb_supported ||
            !make_intersectable_light_aabb(light_gpu_position(light), aabb_half_x,
                                           aabb_half_y, aabb_half_z,
                                           aabb)) {
            has_unbounded_light = true;
        }
        light_aabbs.emplace_back(aabb);
        out.intersectable_light_type_mask |= (1u << light.type);
        out.any_intersectable_light_camera_visible |=
            ((light.visibility_mask & camera_visibility) != 0u);
        out.any_intersectable_light_indirect_mis |= use_mis;
    }
    out.intersectable_light_count =
        static_cast<std::uint32_t>(out.intersectable_light_indices.size());
    if (out.intersectable_light_count >
            intersectable_light_bvh_threshold() &&
        out.intersectable_light_count >
            IntersectableLightBvhBuilder::max_leaf_size &&
        out.intersectable_light_count <= 0x0FFFFFFFu &&
        !has_unbounded_light &&
        light_aabbs.size() == out.intersectable_light_indices.size()) {
        std::vector<IntersectableLightBuildItem> items;
        items.reserve(out.intersectable_light_indices.size());
        for (std::size_t i = 0u;
             i < out.intersectable_light_indices.size(); ++i) {
            items.push_back(IntersectableLightBuildItem{
                .bound = out.intersectable_light_bounds[i],
                .light_index = out.intersectable_light_indices[i],
                .aabb_min = light_aabbs[i].min,
                .aabb_max = light_aabbs[i].max});
        }
        auto builder = IntersectableLightBvhBuilder{items};
        if (builder.build(items.size())) {
            // Reorder bounds and indices into BVH leaf order so every leaf
            // range [first, first + count) is contiguous on the device.
            for (std::size_t i = 0u; i < items.size(); ++i) {
                out.intersectable_light_bounds[i] = items[i].bound;
                out.intersectable_light_indices[i] = items[i].light_index;
            }
            out.intersectable_light_bvh_nodes =
                std::move(builder.nodes());
            out.intersectable_light_bvh_node_count =
                static_cast<std::uint32_t>(
                    out.intersectable_light_bvh_nodes.size() / 4u);
            out.intersectable_light_bvh_max_depth = builder.max_depth();
        }
    }
    if (out.intersectable_light_bvh_nodes.empty()) {
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            out.intersectable_light_bvh_nodes.emplace_back(
                luisa::make_uint4(0u));
        }
        out.intersectable_light_bvh_node_count = 0u;
        out.intersectable_light_bvh_max_depth = 0u;
    }
    if (out.intersectable_light_bounds.empty()) {
        out.intersectable_light_bounds.emplace_back(luisa::make_float4(0.0f));
        out.intersectable_light_indices.emplace_back(0u);
    }

    out.light_distribution_payload.reserve(light_distribution.size());
    for (const auto &entry : light_distribution) {
        out.light_distribution_payload.emplace_back(LightDistributionPayloadGpu{
            .selection_pdf = entry.selection_pdf,
            .kind = entry.kind,
            .index = entry.index,
            .emitter_id = entry.emitter_id});
    }
    out.light_distribution_cdf.reserve(light_distribution.size());
    for (const auto &entry : light_distribution) {
        out.light_distribution_cdf.emplace_back(entry.cumulative);
    }
    const std::uint32_t k_light_dist_guide_bins =
        light_distribution_count > 65536u
            ? 65536u
            : (light_distribution_count > 16384u ? 32768u : 8192u);
    std::uint32_t guide_bins = 0u;
    if (light_distribution_count > 64u &&
        out.light_distribution_cdf.size() >
            static_cast<std::size_t>(light_distribution_count)) {
        const auto cdf_len =
            static_cast<std::size_t>(light_distribution_count) + 1u;
        bool monotonic = std::isfinite(out.light_distribution_cdf[0u]);
        for (std::size_t i = 1u; monotonic && i < cdf_len; ++i) {
            if (!(out.light_distribution_cdf[i] >=
                  out.light_distribution_cdf[i - 1u])) {
                monotonic = false;
            }
        }
        if (monotonic) {
            guide_bins = k_light_dist_guide_bins;
            out.light_distribution_cdf_guide.resize(
                static_cast<std::size_t>(guide_bins) + 1u);
            out.light_distribution_cdf_guide[0u] = 0u;
            out.light_distribution_cdf_guide[guide_bins] =
                light_distribution_count + 1u;
            std::size_t cursor = 0u;
            for (std::uint32_t b = 1u; b < guide_bins; ++b) {
                const float t = static_cast<float>(b) /
                                static_cast<float>(guide_bins);
                while (cursor < cdf_len &&
                       !(t < out.light_distribution_cdf[cursor])) {
                    ++cursor;
                }
                out.light_distribution_cdf_guide[b] =
                    static_cast<luisa::uint>(cursor);
            }
        }
    }
    if (out.light_distribution_cdf_guide.empty()) {
        out.light_distribution_cdf_guide.emplace_back(0u);
    }
    out.light_distribution_cdf_guide_bins = guide_bins;
    return out;
}

bool update_scene_lights_in_place(const std::shared_ptr<LuisaSceneData> &scene,
                                  Stream &stream,
                                  SceneLightTableUpdateInput input) {
    ensure_non_empty_light_vector(input.lights);
    ensure_non_empty_light_vector(input.emissive_triangles);
    ensure_non_empty_light_vector(input.emissive_triangle_geometries);
    ensure_non_empty_light_vector(input.light_distribution);
    ensure_non_empty_light_vector(input.light_tree_nodes);
    ensure_non_empty_light_vector(input.light_tree_emitters);
    ensure_non_empty_light_vector(input.light_tree_emitter_mappings);
    ensure_non_empty_light_vector(input.light_tree_triangle_emitter_mappings);
    ensure_non_empty_light_vector(input.light_tree_mesh_triangles);
    ensure_non_empty_light_vector(input.light_tree_triangle_lookup);

    const auto guide = build_intersectable_lights_and_guide(
        input.light_count,
        input.light_distribution_count,
        std::span<const LightGpu>{input.lights.data(), input.lights.size()},
        std::span<const LightDistributionGpu>{
            input.light_distribution.data(), input.light_distribution.size()});

    scene->intersectable_light_count = guide.intersectable_light_count;
    scene->intersectable_light_type_mask = guide.intersectable_light_type_mask;
    scene->intersectable_light_bvh_node_count =
        guide.intersectable_light_bvh_node_count;
    scene->intersectable_light_bvh_max_depth =
        guide.intersectable_light_bvh_max_depth;
    scene->any_intersectable_light_camera_visible =
        guide.any_intersectable_light_camera_visible;
    scene->any_intersectable_light_indirect_mis =
        guide.any_intersectable_light_indirect_mis;
    scene->light_distribution_cdf_guide_bins =
        guide.light_distribution_cdf_guide_bins;

    const bool reused_all =
        prepare_all_light_buffers(scene, input, guide, false);
    enqueue_light_buffer_copies(scene, stream, input, guide);
    stream << synchronize();
    return reused_all;
}

void write_shading_instances(LuisaSceneData &scene, Stream &stream,
                             std::span<const InstanceGpu> records, bool mapped) {
    auto &buffer = scene.instance_buffer;
    LUISA_ASSERT(records.size() == buffer.size(), "Inconsistent shading instance table");
    if (!mapped) {
        stream << buffer.copy_from(records.data());
        return;
    }
    auto *pinned = scene.device.extension<luisa::compute::PinnedMemoryExt>();
    LUISA_ASSERT(pinned && pinned->device() == scene.device.impl() && buffer.native_handle(),
                 "Mapped shading instance buffer lost its device extension");
    std::memcpy(buffer.native_handle(), records.data(), records.size_bytes());
    std::atomic_thread_fence(std::memory_order_seq_cst);
    pinned->flush_range(buffer.handle(), 0u, records.size_bytes());
}

SceneTableUploadResult
SceneTableUploadComponent::upload(const std::shared_ptr<LuisaSceneData> &scene,
                                  Stream &stream,
                                  SceneTableUploadInput input) const {
    const auto mapped = input.instances_mapped;
    if (mapped && (!scene->instance_buffer ||
                   scene->instance_buffer.size() != input.instances.size())) {
        return {.diagnostic = "Mapped instance count changed during scene upload."};
    }
    provide_inert_storage(input);
    auto traversal_tables = build_scene_traversal_tables(
        {.geometries = std::span<const GeometryGpu>{
             input.geometries.data(), input.geometries.size()},
         .instances = std::span<const InstanceGpu>{
             input.instances.data(), input.instances.size()},
         .geometry_materials = std::span<const MaterialBindingGpu>{
             input.geometry_materials.data(), input.geometry_materials.size()},
         .override_materials = std::span<const MaterialBindingGpu>{
             input.override_materials.data(), input.override_materials.size()},
         .geometry_uploads = input.geometry_uploads});
    if (!traversal_tables.ok()) {
        return {.diagnostic = std::move(traversal_tables.diagnostic)};
    }
    scene->has_transparent_shadow_materials =
        traversal_tables.has_transparent_shadow_materials;
    scene->has_mixed_shadow_opacity_instances =
        traversal_tables.shadow_opacity_words.size() >
        traversal_tables.instances.size();
    if (!traversal_tables.object_to_instance.empty()) {
        scene->traversal_object_instance_count =
            static_cast<std::uint32_t>(
                traversal_tables.object_to_instance.size());
        scene->traversal_object_instance_buffer.emplace(
            scene->device.create_buffer<luisa::uint2>(
                traversal_tables.object_to_instance.size()));
    } else {
        scene->traversal_object_instance_count = 0u;
        scene->traversal_object_instance_buffer.reset();
    }
    if (!traversal_tables.shadow_opacity_words.empty()) {
        scene->traversal_shadow_opacity_buffer.emplace(
            scene->device.create_buffer<luisa::uint>(
                traversal_tables.shadow_opacity_words.size()));
    } else {
        scene->traversal_shadow_opacity_buffer.reset();
    }
    if (scene->subsurface_accel &&
        !scene->primary_to_subsurface_local_host.empty()) {
        if (scene->primary_to_subsurface_local_host.size() <
            input.instances.size()) {
            scene->primary_to_subsurface_local_host.resize(
                input.instances.size(), ~luisa::uint{0u});
        }
        scene->primary_to_subsurface_local_buffer.emplace(
            scene->device.create_buffer<luisa::uint>(
                scene->primary_to_subsurface_local_host.size()));
    } else {
        scene->primary_to_subsurface_local_buffer.reset();
    }
    if (scene->volume_boundary_accel &&
        scene->volume_boundary_accel->size() > 0u &&
        !scene->primary_to_volume_local_host.empty()) {
        if (scene->primary_to_volume_local_host.size() <
            input.instances.size()) {
            scene->primary_to_volume_local_host.resize(
                input.instances.size(), ~luisa::uint{0u});
        }
        bool all_vol = true;
        for (std::size_t i = 0u; i < traversal_tables.instances.size(); ++i) {
            if (i >= scene->primary_to_volume_local_host.size() ||
                scene->primary_to_volume_local_host[i] == ~luisa::uint{0u}) {
                continue;
            }
            const auto &inst_rec = traversal_tables.instances[i];
            const auto slot_count = std::max(
                inst_rec.geometry_material_count,
                inst_rec.override_material_count);
            for (std::uint32_t s = 0u; s < slot_count; ++s) {
                std::uint32_t eff_flags = traversal_tables.material_flags[
                    inst_rec.geometry_material_offset +
                    std::min(s, inst_rec.geometry_material_count - 1u)];
                if (s < inst_rec.override_material_count) {
                    eff_flags = traversal_tables.material_flags[
                        inst_rec.override_material_offset + s];
                }
                if ((eff_flags & material_flag_has_volume) == 0u) {
                    all_vol = false;
                    break;
                }
            }
            if (!all_vol) { break; }
        }
        scene->all_volume_boundary_primitives_have_volume = all_vol;
        scene->primary_to_volume_local_buffer.emplace(
            scene->device.create_buffer<luisa::uint>(
                scene->primary_to_volume_local_host.size()));
    } else {
        scene->volume_boundary_accel.reset();
        scene->primary_to_volume_local_buffer.reset();
        scene->all_volume_boundary_primitives_have_volume = false;
    }
    scene->geometry_buffer =
        scene->device.create_buffer<GeometryGpu>(input.geometries.size());
    if (!mapped) {
        scene->instance_buffer =
            scene->device.create_buffer<InstanceGpu>(input.instances.size());
    }
    scene->ambient_occlusion_object_distance_buffer =
        scene->device.create_buffer<float>(
            input.ambient_occlusion_object_distances.size());
    scene->geometry_material_buffer =
        scene->device.create_buffer<MaterialBindingGpu>(
            input.geometry_materials.size());
    scene->override_material_buffer =
        scene->device.create_buffer<MaterialBindingGpu>(
            input.override_materials.size());
    scene->traversal_instance_buffer =
        scene->device.create_buffer<SceneTraversalInstanceGpu>(
            traversal_tables.instances.size());
    scene->traversal_material_flags_buffer =
        scene->device.create_buffer<luisa::uint>(
            traversal_tables.material_flags.size());
    const auto light_guide = build_intersectable_lights_and_guide(
        scene->light_count,
        scene->light_distribution_count,
        std::span<const LightGpu>{input.lights.data(), input.lights.size()},
        std::span<const LightDistributionGpu>{
            input.light_distribution.data(), input.light_distribution.size()});
    scene->intersectable_light_count = light_guide.intersectable_light_count;
    scene->intersectable_light_type_mask =
        light_guide.intersectable_light_type_mask;
    scene->intersectable_light_bvh_node_count =
        light_guide.intersectable_light_bvh_node_count;
    scene->intersectable_light_bvh_max_depth =
        light_guide.intersectable_light_bvh_max_depth;
    scene->any_intersectable_light_camera_visible =
        light_guide.any_intersectable_light_camera_visible;
    scene->any_intersectable_light_indirect_mis =
    scene->any_intersectable_light_indirect_mis =
        light_guide.any_intersectable_light_indirect_mis;
    scene->light_distribution_cdf_guide_bins =
        light_guide.light_distribution_cdf_guide_bins;
    scene->emissive_triangle_geometry_has_packed_meta =
        input.emissive_triangle_geometry_has_packed_meta;
    (void)prepare_all_light_buffers(scene, input, light_guide, true);

    write_shading_instances(*scene, stream, {input.instances.data(), input.instances.size()}, mapped);
    stream << scene->geometry_buffer.copy_from(luisa::span{input.geometries})
           << scene->ambient_occlusion_object_distance_buffer.copy_from(
                  luisa::span{input.ambient_occlusion_object_distances})
           << scene->geometry_material_buffer.copy_from(
                  luisa::span{input.geometry_materials})
           << scene->override_material_buffer.copy_from(
                  luisa::span{input.override_materials})
           << scene->traversal_instance_buffer.copy_from(
                  luisa::span{traversal_tables.instances})
           << scene->traversal_material_flags_buffer.copy_from(
                  luisa::span{traversal_tables.material_flags});
    enqueue_light_buffer_copies(scene, stream, input, light_guide);
    if (scene->traversal_object_instance_buffer) {
        stream << scene->traversal_object_instance_buffer->copy_from(
            luisa::span{traversal_tables.object_to_instance});
    }
    if (scene->traversal_shadow_opacity_buffer) {
        stream << scene->traversal_shadow_opacity_buffer->copy_from(
            luisa::span{traversal_tables.shadow_opacity_words});
    }
    if (scene->primary_to_subsurface_local_buffer) {
        stream << scene->primary_to_subsurface_local_buffer->copy_from(
            luisa::span{scene->primary_to_subsurface_local_host});
    }
    if (scene->primary_to_volume_local_buffer) {
        stream << scene->primary_to_volume_local_buffer->copy_from(
            luisa::span{scene->primary_to_volume_local_host});
    }
    if (scene->ooc_accel_cache) {
        scene->ooc_accel_cache->upload_device_tables(stream);
    }
    if (scene->ooc_instance_partition_cache) {
        scene->ooc_instance_partition_cache->upload_device_tables(stream);
    }
    stream << scene->texture_heap.update() << scene->heap.update();
    trace_vram(scene->device, "tables_uploaded_pre_tlas", &stream);
    scene->accel.build_all(stream, Accel::BuildRequest::PREFER_UPDATE);
    if (scene->subsurface_accel) {
        stream << scene->subsurface_accel->build();
    }
    if (scene->ambient_occlusion_local_accel) {
        stream << scene->ambient_occlusion_local_accel->build();
    }
    if (scene->volume_boundary_accel) {
        stream << scene->volume_boundary_accel->build();
    }
    stream << synchronize();
    trace_vram(scene->device, "tlas_build_done", nullptr);
    return {};
}

}// namespace psycles::luisa_backend::detail
