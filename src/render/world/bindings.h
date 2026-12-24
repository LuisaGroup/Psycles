#pragma once

#include "types.h"
#include "../../platform/dsl.h"

#include <psycles/scene/render.h>
#include <psycles/render/integrators/transport/state.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace psycles::luisa_backend::detail {

using contract::CameraDesc;
using contract::CameraProjection;
using contract::CameraSensorFit;
using contract::ImageExtent;
using contract::LightType;
using contract::PassKind;
using contract::PassRequest;
using contract::PassTile;
using contract::PixelWindow;
using contract::RayVisibility;
using contract::RenderDiagnostic;
using contract::RenderSettings;
using contract::SampleRange;
using contract::SceneSnapshot;

// Cycles uses FLT_MAX both as the unbounded ray interval and as the observable
// distant/background shader distance. A smaller finite sentinel changes the
// SHADE_LIGHT_NEE sun setup branch and Light Path's Ray Length.
constexpr auto ray_maximum = std::numeric_limits<float>::max();
// Slot 9 stores the Cycles intersection representation of positions. It
// aliases slot 1 for object-space geometry and points at host-transformed
// vertices for single-user static meshes.
// Slots 10-12 retain the position, normal, and tangent state from before
// true displacement. Non-displaced geometry aliases these slots to the
// ordinary buffers, so shader code has one invariant representation.
constexpr std::uint32_t geometry_bindless_stride = 13u;
constexpr std::uint32_t geometry_normal_corner = 1u << 0u;
constexpr std::uint32_t geometry_uv_corner = 1u << 1u;
constexpr std::uint32_t geometry_uv_tangent_corner = 1u << 2u;
constexpr std::uint32_t geometry_generated_corner = 1u << 3u;
constexpr std::uint32_t geometry_curve_default_uv = 1u << 4u;
constexpr std::uint32_t attribute_domain_point = 0u;
constexpr std::uint32_t attribute_domain_corner = 1u;
constexpr std::uint32_t attribute_domain_face = 2u;
constexpr std::uint32_t attribute_domain_curve = 3u;
constexpr std::uint32_t attribute_domain_mask = 0xffu;
constexpr std::uint32_t attribute_format_shift = 8u;
constexpr std::uint32_t attribute_format_float4 = 0u;
constexpr std::uint32_t attribute_format_float2 = 1u;

[[nodiscard]] constexpr std::uint32_t pack_attribute_layout(
    std::uint32_t domain,
    std::uint32_t format = attribute_format_float4) noexcept {
    return (domain & attribute_domain_mask) |
           (format << attribute_format_shift);
}
constexpr auto camera_visibility =
    contract::visibility_bit(RayVisibility::camera);
constexpr auto diffuse_visibility =
    contract::visibility_bit(RayVisibility::diffuse);
constexpr auto glossy_visibility =
    contract::visibility_bit(RayVisibility::glossy);
constexpr auto transmission_visibility =
    contract::visibility_bit(RayVisibility::transmission);
constexpr auto shadow_visibility =
    contract::visibility_bit(RayVisibility::shadow);
constexpr auto volume_scatter_visibility =
    contract::visibility_bit(RayVisibility::volume_scatter);
// Cycles considers a mesh usable as a sampled light only when at least one
// non-camera transport class can reach it. Keep this mask shared by scene
// construction and JIT-stage primitive resolution so forward-hit MIS and the
// emitter distribution cannot disagree about membership.
constexpr auto mesh_light_sampling_visibility =
    diffuse_visibility | glossy_visibility | transmission_visibility |
    volume_scatter_visibility;
static_assert(
    static_cast<std::uint32_t>(
        contract::EmissionSampling::front_back) <=
    (material_emission_sampling_mask >>
     material_emission_sampling_shift));
constexpr std::uint32_t light_flag_normalize = 1u << 0u;
constexpr std::uint32_t light_flag_ellipse = 1u << 1u;
constexpr std::uint32_t light_flag_sphere = 1u << 2u;
constexpr std::uint32_t light_flag_use_mis = 1u << 3u;
constexpr std::uint32_t light_flag_forward_intersectable =
    1u << 5u;
constexpr std::uint32_t light_flag_constant_emission =
    1u << 6u;
constexpr std::uint32_t light_flag_caustics = 1u << 7u;
constexpr std::uint32_t light_flag_opaque_to_camera = 1u << 8u;
constexpr std::uint32_t light_flag_caustics_shadow = 1u << 9u;
constexpr std::uint32_t light_flag_two_sided = 1u << 10u;


struct MaterialBinding {
    std::uint32_t surface_tag{};
    std::uint32_t parameter_block{};
    std::uint32_t cycles_shader_index{
        ~std::uint32_t{0u}};
    // Stable path-stack fallback for renderer-neutral scenes which do not
    // carry Blender's exact Cycles shader index.
    std::uint32_t material_identity{
        ~std::uint32_t{0u}};
    std::uint32_t flags{};
    // Authored Cycles sampling policy. This is intentionally independent of
    // material_flag_may_emit: an emissive closure remains visible when light
    // sampling is disabled, but it must not compete in forward-hit MIS.
    contract::EmissionSampling emission_sampling{
        contract::EmissionSampling::automatic};
    contract::VolumeSampling volume_sampling{
        contract::VolumeSampling::
            multiple_importance};
};

[[nodiscard]] MaterialBindingGpu to_luisa(
    MaterialBinding binding) noexcept;
[[nodiscard]] Var<ShaderEvaluationStateCall>
pack_shader_evaluation_state(
    const cycles_path_state::ShaderEvaluationState &state) noexcept;
[[nodiscard]] luisa::float3 to_luisa(Vec3f value) noexcept;
[[nodiscard]] luisa::float2 to_luisa(Vec2f value) noexcept;
[[nodiscard]] luisa::float4x4 to_luisa(Mat4f value) noexcept;
[[nodiscard]] Vec3f matrix_axis(
    const Mat4f &matrix,
    std::size_t column) noexcept;
[[nodiscard]] Vec3f matrix_translation(
    const Mat4f &matrix) noexcept;
[[nodiscard]] float scalar_parameter_value(
    const contract::SocketValue &value) noexcept;
[[nodiscard]] luisa::float3 vector_parameter_value(
    const contract::SocketValue &value) noexcept;
[[nodiscard]] luisa::float3 unsigned_parameter_value(
    const contract::SocketValue &value) noexcept;
void diagnose(
    std::vector<RenderDiagnostic> &diagnostics,
    std::string message);

}// namespace psycles::luisa_backend::detail
