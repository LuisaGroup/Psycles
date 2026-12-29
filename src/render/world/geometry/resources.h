#pragma once

#include "../types.h"
#include "../../../core/device/bindings.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace psycles::render::detail {

using namespace core::device::bindings;

[[nodiscard]] inline constexpr luisa::compute::AccelOption
static_scene_accel_option() noexcept {
    return {
        .hint = luisa::compute::AccelOption::UsageHint::FAST_TRACE,
        .allow_compaction = true,
        .allow_update = false};
}

[[nodiscard]] inline constexpr luisa::compute::AccelOption
dynamic_tlas_accel_option() noexcept {
    return {
        .hint = luisa::compute::AccelOption::UsageHint::FAST_TRACE,
        .allow_compaction = false,
        .allow_update = true};
}

[[nodiscard]] inline constexpr luisa::compute::AccelOption
ooc_dynamic_tlas_accel_option() noexcept {
    return {
        .hint = luisa::compute::AccelOption::UsageHint::FAST_BUILD,
        .allow_compaction = false,
        .allow_update = true};
}

struct GeometryResource {
    Buffer<luisa::float3> positions;
    Buffer<Triangle> triangles;
    Buffer<luisa::uint> triangle_material_slots;
    Buffer<luisa::uint> triangle_smooth;
    std::optional<Buffer<luisa::float3>>
        intersection_positions;
    Mesh mesh;
};

struct CurveGeometryResource {
    Buffer<luisa::compute::AABB> bounds;
    Buffer<CurveSegmentGpu> segments;
    Buffer<luisa::float4> orientation;
    Buffer<luisa::float4> keys;
    Buffer<luisa::uint> material_slots;
    ProceduralPrimitive primitive;
};

struct PhaseTreeGeometryResource {
    Buffer<luisa::compute::AABB> bounds;
    ProceduralPrimitive primitive;
};

struct AttributeUpload {
    std::uint64_t id{};
    std::uint32_t domain{};
    luisa::vector<luisa::float4> values;
};

struct UvTangentLayerUpload {
    std::size_t uv_attribute_index{};
    std::optional<std::size_t> tangent_attribute_index;
    std::optional<std::size_t> undisplaced_tangent_attribute_index;
};

struct GeometryUpload {
    std::uint32_t attribute_domains{};
    bool default_uv_available{};
    luisa::float4x4 generated_transform{};
    luisa::vector<luisa::float3> positions;
    luisa::vector<luisa::float3> intersection_positions;
    luisa::vector<luisa::float3> normals;
    luisa::vector<luisa::float2> uv;
    luisa::vector<luisa::float4> uv_tangents;
    luisa::vector<luisa::float3> undisplaced_positions;
    luisa::vector<luisa::float3> undisplaced_normals;
    luisa::vector<luisa::float4> undisplaced_uv_tangents;
    luisa::vector<luisa::float3> generated;
    luisa::vector<Triangle> triangles;
    luisa::vector<luisa::uint> triangle_material_slots;
    luisa::vector<float> triangle_random_per_island;
    luisa::vector<luisa::uint> triangle_smooth;
    luisa::vector<float> triangle_ptex_face_id;
    luisa::vector<luisa::float2> ptex_uv_corner;
    std::vector<AttributeUpload> attributes;
    std::vector<UvTangentLayerUpload> uv_tangent_layers;
};

}// namespace psycles::render::detail
