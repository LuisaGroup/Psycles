/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/render/shaders/context/shader.h>

#include <utility>

namespace psycles::luisa_backend::cycles_svm {

using namespace luisa::compute;
using namespace compiler::cycles_svm;

TransformState::TransformState(
    Expr<luisa::float4x4> camera_to_world_transform,
    Expr<luisa::float4x4> world_to_camera_transform,
    Expr<luisa::float4x4> object_to_world_transform,
    Expr<luisa::float4x4> world_to_object_transform) noexcept
    : camera_to_world{camera_to_world_transform},
      world_to_camera{world_to_camera_transform},
      object_to_world{object_to_world_transform},
      world_to_object{world_to_object_transform} {}

TransformState::TransformState(
    Expr<luisa::float4x4> camera_to_world_transform,
    Expr<luisa::float4x4> world_to_camera_transform,
    std::function<Float4x4()> fetch_o2w,
    std::function<Float4x4()> fetch_w2o) noexcept
    : camera_to_world{camera_to_world_transform},
      world_to_camera{world_to_camera_transform},
      object_to_world{make_float4x4(1.0f)},
      world_to_object{make_float4x4(1.0f)},
      lazy_object_to_world{std::move(fetch_o2w)},
      lazy_world_to_object{std::move(fetch_w2o)} {}

ShaderData::ShaderData(
    Expr<luisa::float3> position, Expr<luisa::float3> normal,
    Expr<luisa::float3> geometric_normal, Expr<luisa::float3> incoming,
    Expr<std::uint32_t> primitive_type, Expr<std::uint32_t> shader_id,
    Expr<std::uint32_t> shader_flags, Expr<std::uint32_t> object_flags,
    Expr<std::uint32_t> primitive_id, Expr<float> parametric_u,
    Expr<float> parametric_v, Expr<std::uint32_t> object_id,
    Expr<float> motion_time, Expr<float> length,
    Expr<float> position_differential, Expr<float> incoming_differential,
    Expr<float> parametric_u_dx, Expr<float> parametric_u_dy,
    Expr<float> parametric_v_dx, Expr<float> parametric_v_dy,
    Expr<luisa::float3> position_u_derivative,
    Expr<luisa::float3> position_v_derivative,
    Expr<luisa::float4x4> motion_object_to_world,
    Expr<luisa::float4x4> motion_world_to_object,
    Expr<std::uint32_t> random_state, ClosurePool *closure_pool) noexcept
    : P{position}, ray_P{position}, N{normal}, Ng{geometric_normal},
      wi{incoming}, type{primitive_type}, shader{shader_id}, flag{shader_flags},
      object_flag{object_flags}, prim{primitive_id}, u{parametric_u},
      v{parametric_v}, object{object_id}, time{motion_time}, ray_length{length},
      dP{position_differential}, dI{incoming_differential},
      du{parametric_u_dx, parametric_u_dy},
      dv{parametric_v_dx, parametric_v_dy}, dPdu{position_u_derivative},
      dPdv{position_v_derivative}, ob_tfm_motion{motion_object_to_world},
      ob_itfm_motion{motion_world_to_object}, lcg_state{random_state},
      closure_emission_background{make_float3(0.0f)},
      closure_transparent_extinction{make_float3(0.0f)},
      closure{closure_pool} {}

PathState::PathState(Expr<std::uint32_t> path_visibility,
                     Expr<std::uint32_t> path_flag,
                     Expr<std::uint32_t> ray_bounce,
                     Expr<std::uint32_t> ray_transparent,
                     Expr<std::uint32_t> ray_diffuse,
                     Expr<std::uint32_t> ray_glossy,
                     Expr<std::uint32_t> ray_transmission,
                     Expr<std::uint32_t> ray_portal) noexcept
    : visibility{path_visibility}, flag{path_flag}, bounce{ray_bounce},
      transparent_bounce{ray_transparent}, diffuse_bounce{ray_diffuse},
      glossy_bounce{ray_glossy}, transmission_bounce{ray_transmission},
      portal_bounce{ray_portal} {}

EvaluationResult::EvaluationResult() noexcept
    : final_offset{0u},
      status{static_cast<std::uint32_t>(EvaluationStatus::running)},
      closure_weight{make_float3(0.0f)} {}

} // namespace psycles::luisa_backend::cycles_svm
