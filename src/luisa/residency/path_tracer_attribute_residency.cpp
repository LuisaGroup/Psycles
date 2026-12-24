#include "path_tracer_attribute_residency.h"

#include <algorithm>
#include <array>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace psycles::luisa_backend::detail {
namespace {

[[nodiscard]] std::uint64_t float4_bytes(std::size_t count) noexcept {
    constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
    return count > maximum / 16u
               ? maximum
               : static_cast<std::uint64_t>(count) * 16u;
}

[[nodiscard]] std::uint64_t float2_bytes(std::size_t count) noexcept {
    const auto maximum = std::numeric_limits<std::uint64_t>::max();
    return count > maximum / 8u
               ? maximum
               : static_cast<std::uint64_t>(count) * 8u;
}

[[nodiscard]] std::uint64_t float3_bytes(std::size_t count) noexcept {
    const auto maximum = std::numeric_limits<std::uint64_t>::max();
    return count > maximum / 12u
               ? maximum
               : static_cast<std::uint64_t>(count) * 12u;
}

[[nodiscard]] std::uint64_t float_bytes(std::size_t count) noexcept {
    const auto maximum = std::numeric_limits<std::uint64_t>::max();
    return count > maximum / 4u
               ? maximum
               : static_cast<std::uint64_t>(count) * 4u;
}

void add_bytes(std::uint64_t &total, std::uint64_t bytes) noexcept {
    const auto maximum = std::numeric_limits<std::uint64_t>::max();
    total = bytes > maximum - total ? maximum : total + bytes;
}

void close_tangent_dependencies(
    SurfaceAttributeDemand &demand,
    const contract::TriangleMeshDesc &geometry) {
    if (demand.all) {
        return;
    }
    for (const auto &[name, uv] : geometry.uv_layers) {
        static_cast<void>(uv);
        if (demand.contains(contract::uv_tangent_attribute_id(name)) ||
            demand.contains(
                contract::uv_undisplaced_tangent_attribute_id(name))) {
            // MikkTSpace construction consumes the corresponding UV layer at
            // scene-build time.
            demand.ids.emplace(contract::uv_attribute_id(name));
        }
    }
}

void measure_geometry(
    SceneAttributeResidencyPlan &plan,
    const contract::TriangleMeshDesc &geometry,
    const GeometryAttributeResidency &residency) {
    const auto measure = [&](std::uint64_t id, std::size_t count) {
        const auto bytes = float4_bytes(count);
        ++plan.source_binding_count;
        add_bytes(plan.source_device_bytes, bytes);
        if (residency.contains(id)) {
            ++plan.resident_binding_count;
            add_bytes(plan.resident_device_bytes, bytes);
        }
    };
    for (const auto &[name, attribute] : geometry.color_attributes) {
        measure(contract::attribute_id(name), attribute.values.size());
    }
    const auto measure_typed = [&](const auto &attributes, auto bytes_fn) {
        for (const auto &[name, attribute] : attributes) {
            const auto id = contract::attribute_id(name);
            const auto bytes = bytes_fn(attribute.values.size());
            ++plan.source_binding_count;
            add_bytes(plan.source_device_bytes, bytes);
            if (residency.contains(id)) {
                ++plan.resident_binding_count;
                add_bytes(plan.resident_device_bytes, bytes);
            }
        }
    };
    measure_typed(geometry.float_attributes, float_bytes);
    measure_typed(geometry.float2_attributes, float2_bytes);
    measure_typed(geometry.float3_attributes, float3_bytes);
    const auto tangent_count = geometry.triangles.size() * 3u;
    for (const auto &[name, attribute] : geometry.uv_layers) {
        measure(contract::uv_attribute_id(name), attribute.values.size());
        // Serialized frames are part of the source inventory. For UV-only
        // inputs count just the frames requested and generated at upload.
        const bool serialized = geometry.uv_tangent_layers.contains(name);
        for (const auto id : {contract::uv_tangent_attribute_id(name),
                              contract::uv_undisplaced_tangent_attribute_id(name)}) {
            if (serialized || residency.contains(id)) {
                measure(id, tangent_count);
            }
        }
    }
    if (geometry.pointiness_source) {
        measure(
            contract::cycles_pointiness_attribute_id,
            geometry.positions.size());
    }
}

void measure_geometry(
    SceneAttributeResidencyPlan &plan,
    const contract::CurveGeometryDesc &geometry,
    const GeometryAttributeResidency &residency) {
    for (const auto &[name, values] : geometry.color_attributes) {
        const auto id = contract::attribute_id(name);
        const auto bytes = float4_bytes(values.size());
        ++plan.source_binding_count;
        add_bytes(plan.source_device_bytes, bytes);
        if (residency.contains(id)) {
            ++plan.resident_binding_count;
            add_bytes(plan.resident_device_bytes, bytes);
        }
    }
    const auto measure_uv = [&](const auto &name, const auto &values) {
        const auto id = contract::uv_attribute_id(name);
        const auto bytes = float2_bytes(values.size());
        ++plan.source_binding_count;
        add_bytes(plan.source_device_bytes, bytes);
        if (residency.contains(id)) {
            ++plan.resident_binding_count;
            add_bytes(plan.resident_device_bytes, bytes);
        }
    };
    for (const auto &[name, values] : geometry.uv_layers) {
        measure_uv(name, values);
    }
    for (const auto &[name, layer] : geometry.key_uv_layers) {
        measure_uv(name, layer.values);
    }
}

}// namespace

bool SurfaceAttributeDemand::contains(std::uint64_t id) const noexcept {
    return all || ids.contains(id);
}

const GeometryAttributeResidency &SceneAttributeResidencyPlan::geometry(
    contract::GeometryId id) const noexcept {
    static const GeometryAttributeResidency conservative{
        .demand = SurfaceAttributeDemand{.all = true, .ids = {}},
        .generated_needed = true};
    const auto iter = geometries.find(id);
    return iter == geometries.end() ? conservative : iter->second;
}

namespace {

[[nodiscard]] bool shader_may_read_generated(
    const compiler::cycles_svm::CompiledShaderTable &compilation,
    std::uint32_t shader_idx) noexcept {
    namespace abi = compiler::cycles_svm;
    if (shader_idx >= compilation.shader_node_types_used.size()) {
        return true;
    }
    const auto &used = compilation.shader_node_types_used[shader_idx];
    return used[abi::NODE_GEOMETRY] ||
           used[abi::NODE_GEOMETRY_DERIVATIVE] ||
           used[abi::NODE_TEX_COORD] ||
           used[abi::NODE_TEX_COORD_DERIVATIVE] ||
           used[abi::NODE_TANGENT] ||
           used[abi::NODE_TANGENT_DERIVATIVE] ||
           used[abi::NODE_ATTR] ||
           used[abi::NODE_ATTR_DERIVATIVE] ||
           used[abi::NODE_OSL_SCRIPT];
}

}// namespace

SceneAttributeResidencyPlan build_scene_attribute_residency_plan(
    const contract::SceneSnapshot &snapshot,
    const compiler::cycles_svm::CompiledShaderTable &compilation,
    const std::map<contract::MaterialId, std::uint32_t> &material_shader_indices) {
    namespace abi = compiler::cycles_svm;
    std::unordered_map<std::uint64_t, std::vector<contract::MaterialId>>
        override_materials_by_geometry;
    for (const auto &[instance_id, instance] : snapshot.instances) {
        static_cast<void>(instance_id);
        if (!instance.material_overrides.empty()) {
            auto &dst = override_materials_by_geometry[instance.geometry.value];
            dst.insert(dst.end(), instance.material_overrides.begin(),
                       instance.material_overrides.end());
        }
    }
    // The native map packer consumes first-insertion order. Only elide a
    // standard stream after seeing complete, matching request metadata.
    // Unknown attribute IDs and dynamic/plugin consumers keep both streams.
    std::set<std::uint64_t> named_ids;
    for (const auto &[name, id] : compilation.named_attributes) {
        static_cast<void>(name);
        named_ids.insert(id);
    }
    const auto known_reads = [&](std::uint32_t index) {
        if (index >= compilation.shader_node_types_used.size() ||
            index >= compilation.shader_attribute_ids_in_request_order.size()) {
            return false;
        }
        const auto &nodes = compilation.shader_node_types_used[index];
        const auto &ids = compilation.shader_attribute_ids_used.at(index);
        const auto &ordered = compilation.shader_attribute_ids_in_request_order[index];
        if (nodes[abi::NODE_OSL_SCRIPT] ||
            (ids.empty() && (nodes[abi::NODE_ATTR] || nodes[abi::NODE_ATTR_DERIVATIVE] ||
                             nodes[abi::NODE_TANGENT] || nodes[abi::NODE_TANGENT_DERIVATIVE] ||
                             nodes[abi::NODE_NORMAL_MAP]))) {
            return false;
        }
        for (const auto id : ordered) {
            if (id == abi::ATTR_STD_NONE ||
                (id >= abi::ATTR_STD_NUM && !named_ids.contains(id)) ||
                !std::ranges::binary_search(ids, id)) {
                return false;
            }
        }
        return ids.empty() || !ordered.empty();
    };
    const auto geometry_requests =
        [&](contract::GeometryId id, const auto &geometry, bool *out_reads_generated,
            bool *out_known = nullptr) {
            std::set<std::uint64_t> requests;
            bool reads_generated = false;
            bool known = true;
            bool any_material = false;
            const auto append = [&](contract::MaterialId material) {
                const auto index = material_shader_indices.at(material);
                const auto &ids = compilation.shader_attribute_ids_used.at(index);
                requests.insert(ids.begin(), ids.end());
                any_material = true;
                if (out_known) { known &= known_reads(index); }
                if (out_reads_generated != nullptr && !reads_generated &&
                    shader_may_read_generated(compilation, index)) {
                    reads_generated = true;
                }
            };
            for (const auto material : geometry.material_slots) { append(material); }
            if (const auto iter = override_materials_by_geometry.find(id.value);
                iter != override_materials_by_geometry.end()) {
                for (const auto material : iter->second) { append(material); }
            }
            if (out_reads_generated != nullptr) {
                *out_reads_generated = reads_generated;
            }
            if (out_known) { *out_known = any_material && known; }
            return requests;
        };
    const auto project_named = [&](SurfaceAttributeDemand &demand,
                                   const auto &geometry, const auto &requests) {
        bool primary_frame = false;
        for (const auto &[name, id] : compilation.named_attributes) {
            if (!requests.contains(id)) { continue; }
            if (geometry.uv_layers.contains(name)) {
                demand.ids.emplace(contract::uv_attribute_id(name));
                continue;
            }
            if constexpr (requires {
                              contract::cycles_byte_color_attributes_of(
                                  geometry);
                          }) {
                if (const auto *bytes =
                        contract::cycles_byte_color_attributes_of(geometry);
                    bytes != nullptr && bytes->contains(name)) {
                    continue;
                }
            }
            if (geometry.color_attributes.contains(name)) {
                demand.ids.emplace(contract::attribute_id(name));
            } else if constexpr (requires { geometry.float_attributes; }) {
                if (geometry.float_attributes.contains(name) ||
                    geometry.float2_attributes.contains(name) ||
                    geometry.float3_attributes.contains(name)) {
                    demand.ids.emplace(contract::attribute_id(name));
                } else {
                    constexpr std::array<std::pair<std::string_view, bool>, 4u> suffixes{{
                        {".undisplaced_tangent_sign", true}, {".undisplaced_tangent", true},
                        {".tangent_sign", false}, {".tangent", false}}};
                    for (const auto &[suffix, undisplaced] : suffixes) {
                        if (!name.ends_with(suffix)) { continue; }
                        const auto base = name.substr(0u, name.size() - suffix.size());
                        if (geometry.uv_layers.contains(base)) {
                            demand.ids.emplace(undisplaced
                                ? contract::uv_undisplaced_tangent_attribute_id(base)
                                : contract::uv_tangent_attribute_id(base));
                        } else if (base == "st" || base == "st0") {
                            // append_mesh_named_sources resolves an absent
                            // st or st0 layer to the primary Mikk frame.
                            primary_frame = true;
                        }
                        break;
                    }
                }
            }
        }
        return primary_frame;
    };
    SceneAttributeResidencyPlan result;
    for (const auto &[id, geometry] : snapshot.geometries) {
        auto &residency = result.geometries[id];
        bool reads_generated = false;
        bool known = false;
        const auto requests = geometry_requests(id, geometry, &reads_generated, &known);
        residency.default_tangents_needed =
            !known || requests.contains(abi::ATTR_STD_UV_TANGENT) ||
            requests.contains(abi::ATTR_STD_UV_TANGENT_SIGN) ||
            requests.contains(abi::ATTR_STD_UV_TANGENT_UNDISPLACED) ||
            requests.contains(abi::ATTR_STD_UV_TANGENT_SIGN_UNDISPLACED);
        residency.random_per_island_needed =
            !known || requests.contains(abi::ATTR_STD_RANDOM_PER_ISLAND);
        residency.generated_needed =
            reads_generated && requests.contains(abi::ATTR_STD_GENERATED);
        if (requests.contains(abi::ATTR_STD_POINTINESS)) {
            residency.demand.ids.emplace(contract::cycles_pointiness_attribute_id);
        }
        residency.default_tangents_needed |=
            project_named(residency.demand, geometry, requests);
        close_tangent_dependencies(residency.demand, geometry);
        result.triangles += geometry.triangles.size();
        if (residency.default_tangents_needed) {
            result.default_tangent_triangles += geometry.triangles.size();
        }
        if (residency.random_per_island_needed) {
            result.random_per_island_triangles += geometry.triangles.size();
        }
        measure_geometry(result, geometry, residency);
    }
    for (const auto &[id, geometry] : snapshot.curve_geometries) {
        auto &residency = result.geometries[id];
        const auto requests = geometry_requests(id, geometry, nullptr);
        project_named(residency.demand, geometry, requests);
        measure_geometry(result, geometry, residency);
    }
    return result;
}

}// namespace psycles::luisa_backend::detail
