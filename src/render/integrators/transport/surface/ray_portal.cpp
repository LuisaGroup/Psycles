/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "ray_portal.h"

#include <psycles/render/shaders/closures/closure.h>
#include <psycles/core/device/transform.h>
#include <psycles/render/integrators/transport/surface/ray.h>

#include <limits>

namespace psycles::render::integrators::transport::surface {
using namespace luisa::compute;
namespace abi = compiler::svm;

namespace {

Float3 portal_origin(const shaders::KernelGlobals &kg, const shaders::ShaderData &sd,
                     Expr<luisa::float4x4> object_inverse_transform,
                     Expr<luisa::float3> P, Expr<luisa::float3> D) noexcept {
  Float3 result = P;
  $if((sd.type & unsigned(abi::PRIMITIVE_TRIANGLE)) != 0u) {
    shaders::TriangleVertices vertices{};
    $if(sd.type == unsigned(abi::PRIMITIVE_TRIANGLE)) {
      vertices = kg.triangle_vertices(sd.object, sd.prim);
    }
    $else { vertices = kg.motion_triangle_vertices(sd.object, sd.prim, sd.time); };
    Float3 local_P = P;
    Float3 local_D = D;
    $if((sd.object_flag & unsigned(abi::SD_OBJECT_TRANSFORM_APPLIED)) == 0u) {
      local_P = core::transform::point(object_inverse_transform, local_P);
      local_D = core::transform::direction(object_inverse_transform, local_D);
    };
    result = surface_ray::origin_with_explicit_self_exclusion(
        P, sd.Ng, local_P, local_D, vertices.v0, vertices.v1, vertices.v2);
  };
  return result;
}

} // namespace

RayPortalSample sample_ray_portal(
    const shaders::KernelGlobals &kg, const shaders::ShaderData &sd,
    Expr<std::uint32_t> closure_index,
    Expr<luisa::float4x4> object_inverse_transform,
    Expr<std::uint32_t> source_object) noexcept {
  RayPortalSample selected{
      .origin = make_float3(0.0f), .direction = make_float3(0.0f),
      .weight = make_float3(0.0f), .object = source_object, .valid = false};
  const auto &pool = *sd.closure;
  const auto pc = pool.ray_portal(closure_index);
  Float sum_sample_weight = 0.0f;
  UInt i = 0u;
  $while(i < pool.count()) {
    const auto sc = pool.common(i);
    $if(shaders::closure::is_bsdf_or_bssrdf(sc.type)) {
      sum_sample_weight += sc.sample_weight;
    };
    i += 1u;
  };
  // Keep the native comparison direction; this is not a positive-finite
  // weight guard or an epsilon test on the selected portal's signed weight.
  $if(!(sum_sample_weight <= 0.0f)) {
    $if(dot(sd.P - pc.param.P, sd.P - pc.param.P) > 1e-9f) {
      selected.object = ~0u;
      selected.origin = pc.param.P;
    }
    $else {
      selected.origin = portal_origin(
          kg, sd, object_inverse_transform, pc.param.P, pc.param.D);
    };
    selected.direction = pc.param.D;
    const auto pick_pdf = pc.common.sample_weight / sum_sample_weight;
    selected.weight = pc.common.weight / pick_pdf;
    selected.valid = true;
  };
  return selected;
}

UInt continue_ray_portal(
    const shaders::KernelGlobals &kg, const shaders::ShaderData &sd,
    Expr<std::uint32_t> closure_index,
    Expr<luisa::float4x4> object_inverse_transform,
    RayPortalState &portal, const state::Limits &limits) noexcept {
  UInt label = shaders::closure::label_none;
  const auto selected = sample_ray_portal(
      kg, sd, closure_index, object_inverse_transform, portal.isect_object);
  $if(selected.valid) {
    portal.isect_object = selected.object;
    portal.P = selected.origin;
    portal.D = selected.direction;
    portal.tmin = 0.0f;
    portal.tmax = std::numeric_limits<float>::max();
    portal.dP = sd.dP;
    portal.throughput *= selected.weight;
    label = shaders::closure::label_transmit | shaders::closure::label_ray_portal;
    portal.path = state::next_surface(
        portal.path, label,
        (sd.flag & unsigned(abi::SD_BSDF_HAS_TRANSMISSION)) != 0u,
        (sd.flag & unsigned(abi::SD_RAY_PORTAL)) != 0u, limits);
  };
  return label;
}

} // namespace psycles::render::integrators::transport::surface
