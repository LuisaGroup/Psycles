// SPDX-License-Identifier: Apache-2.0
#include "shadow.h"
#include "traversal.h"
#include "../surface/geometry.h"
#include "../../../world/bindings.h"

namespace psycles::render::detail::bidir {
namespace {

[[nodiscard]] UInt2 shader_identity(
    const SceneData &scene, const UInt &instance, const UInt &primitive) noexcept {
  UInt2 id = make_uint2(kInvalidId);
  $if((instance != kInvalidId) & (primitive != kInvalidId)) {
    const auto entry = scene.instance_buffer->read(instance);
    id = make_uint2(entry.cycles_object_index, entry.cycles_primitive_offset + primitive);
  };
  return id;
}

} // namespace

Float3 connection_transmittance(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    const Var<luisa::compute::Ray> &ray, UInt source_instance, UInt source_primitive,
    UInt target_instance, UInt target_primitive, const SurfaceHistory &history) noexcept {
  if (!scene->has_transparent_shadow_materials) {
    const Bool visible = segment_visible(scene, ray, source_instance, source_primitive,
                                         target_instance, target_primitive, shadow_visibility);
    return select(make_float3(0.0f), make_float3(1.0f), visible);
  }
  namespace transport = integrators::transport;
  const auto source = shader_identity(*scene, source_instance, source_primitive);
  const auto target = shader_identity(*scene, target_instance, target_primitive);
  const auto incident = history.shader_state();
  const auto state = transport::state::shadow_shader_state(
      incident.bounce, incident.diffuse_bounce, incident.glossy_bounce,
      incident.transparent_bounce, incident.transmission_bounce, incident.portal_bounce);
  const auto offset = (incident.bounce + incident.transparent_bounce) * transport::bounce_dimension_count;
  const auto context = make_shadow_shader_context(
      pack_shader_evaluation_state(state), 0.0f, 0u, params.seed, offset);
  // Local bounded hits, including ordered continuation through more than one
  // batch. The normal path's external queue storage belongs to its executor.
  const auto shadow = make_shadow_trace_callables(scene);
  const auto result = shadow.trace(
      ray, 0.0f, 0.0f, source.x, source.y, target.x, target.y, params.transparent_max_bounces,
      0u, 0u, make_float3(1.0f), context, params);
  return result.transmittance;
}

Float3 connection_transmittance(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    const Float3 &start, const Float3 &normal, UInt source_instance, UInt source_primitive,
    const Float3 &end, UInt target_instance, UInt target_primitive, Bool infinite,
    const SurfaceHistory &history) noexcept {
  const Float3 d = end - start;
  const Float d2 = dot(d, d);
  Float3 weight = make_float3(0.0f);
  $if(d2 > 1.0e-12f) {
    const Float distance = sqrt(d2);
    const Float3 direction = d / distance;
    const auto ray = make_ray(offset_ray_origin_dir(start, normal, direction), direction,
                              0.0f, select(max(distance - 2.0f * kRayEps, 0.0f), kInfDist, infinite));
    weight = connection_transmittance(scene, params, ray, source_instance, source_primitive,
                                      target_instance, target_primitive, history);
  };
  return weight;
}

} // namespace psycles::render::detail::bidir
