#include "bindings.h"

#include <bit>
#include <cstdlib>
#include <utility>
#include <variant>

namespace psycles::render::detail {

[[nodiscard]] MaterialBindingGpu pack_material_binding(
    MaterialBinding binding) noexcept {
    return {
        .surface_tag = binding.surface_tag,
        .parameter_block = binding.parameter_block,
        .source_shader_index =
            binding.source_shader_index,
        .material_identity =
            binding.material_identity,
        .flags =
            (binding.flags &
             ~material_emission_sampling_mask) |
            material_emission_sampling_bits(
                static_cast<std::uint32_t>(
                    binding.emission_sampling)),
        .volume_sampling =
            static_cast<std::uint32_t>(
                binding.volume_sampling)};
}

[[nodiscard]] Var<ShaderEvaluationStateCall>
pack_shader_evaluation_state(
    const integrators::transport::state::ShaderEvaluationState
        &state) noexcept {
    Var<ShaderEvaluationStateCall> result;
    result.ray_visibility = state.ray_visibility;
    result.ray_events = state.ray_events;
    result.ray_depth = state.ray_depth;
    result.diffuse_depth = state.diffuse_depth;
    result.glossy_depth = state.glossy_depth;
    result.transparent_depth = state.transparent_depth;
    result.transmission_depth = state.transmission_depth;
    result.portal_depth = state.portal_depth;
    return result;
}

[[nodiscard]] float scalar_parameter_value(
    const scene::SocketValue &value) noexcept {
    using scene::SocketType;
    switch (value.type) {
        case SocketType::boolean:
            return std::get<bool>(value.value) ? 1.0f : 0.0f;
        case SocketType::integer:
            return static_cast<float>(
                std::get<std::int64_t>(value.value));
        case SocketType::unsigned_integer:
            return static_cast<float>(
                std::get<std::uint64_t>(value.value));
        case SocketType::floating:
            return std::get<float>(value.value);
        default:
            std::abort();
    }
}

[[nodiscard]] luisa::float3 vector_parameter_value(
    const scene::SocketValue &value) noexcept {
    using scene::SocketType;
    switch (value.type) {
        case SocketType::float2: {
            const auto v = std::get<Vec2f>(value.value);
            return luisa::make_float3(v.x, v.y, 0.0f);
        }
        case SocketType::float3:
        case SocketType::color:
        case SocketType::spectrum:
        case SocketType::point:
        case SocketType::vector:
        case SocketType::normal: {
            const auto v = std::get<Vec3f>(value.value);
            return luisa::make_float3(v.x, v.y, v.z);
        }
        default:
            std::abort();
    }
}

[[nodiscard]] luisa::float3 unsigned_parameter_value(
    const scene::SocketValue &value) noexcept {
    if (value.type != scene::SocketType::unsigned_integer) {
        std::abort();
    }
    const auto word = std::get<std::uint64_t>(value.value);
    return luisa::make_float3(
        std::bit_cast<float>(static_cast<std::uint32_t>(word)),
        std::bit_cast<float>(static_cast<std::uint32_t>(word >> 32u)),
        0.0f);
}

void diagnose(
    std::vector<RenderDiagnostic> &diagnostics,
    std::string message) {
    diagnostics.emplace_back(RenderDiagnostic{
        .message = std::move(message)});
}


}// namespace psycles::render::detail
