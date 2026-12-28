#pragma once

#include "light.h"
#include "residency.h"
#include "traversal.h"

#include "../../../schedule/coro/residency.h"
#include "../../../shaders/context/emission.h"
#include "../../../shaders/context/kernel_globals.h"
#include "../direct/emission.h"
#include "../lighting/area.h"
#include "../lighting/cylinder.h"
#include "../lighting/links.h"
#include "../lighting/visibility.h"

#include <psycles/compiler/svm/types.h>
#include <psycles/render/integrators/transport/lighting/analytic_sampling.h>
#include <psycles/render/shaders/context/shader.h>
#include <psycles/render/world/lights/distribution.h>

#include <algorithm>
#include <limits>

namespace psycles::render::detail::bidir {

struct DistantConeParams {
  Float3 axis_z;
  Float angle;
  Float chord;
  Float cond_pdf;
  Float eval_factor;
  Bool finite_cone;
  Bool use_mis;
};

[[nodiscard]] inline DistantConeParams distant_cone_params(const Var<LightGpu> &light) noexcept {
  const Float3 axis_z = safe_normalize(light_gpu_axis_z(light), make_float3(0.0f, 0.0f, 1.0f));
  const Float angle = max(light_gpu_angle(light), 0.0f);
  const Float half_angle = 0.5f * angle;
  const Bool finite_cone = half_angle > 1.0e-5f;
  const Float sin_quarter = sin(0.5f * half_angle);
  const Float chord = 2.0f * sin_quarter;
  const Float one_minus_cosine = 2.0f * sin_quarter * sin_quarter;
  const Float cond_pdf =
      select(1.0f, (0.5f * kInvPi) / max(one_minus_cosine, 1.0e-20f), finite_cone);
  const Float sin_half = sin(half_angle);
  const Float disk_area = kPi * sin_half * sin_half;
  const Bool normalize_power = (light.flags & light_flag_normalize) != 0u;
  const Float eval_factor =
      select(1.0f, 1.0f / max(disk_area, 1.0e-20f), normalize_power & finite_cone);
  const Bool use_mis = finite_cone & ((light.flags & light_flag_use_mis) != 0u);
  return {axis_z, angle, chord, cond_pdf, eval_factor, finite_cone, use_mis};
}

[[nodiscard]] inline Bool distant_ray_in_cone(
    const DistantConeParams &cone, Float3 ray_d_toward_light) noexcept {
  const Float3 diff = ray_d_toward_light - cone.axis_z;
  return !cone.finite_cone | (dot(diff, diff) <= cone.chord * cone.chord);
}

[[nodiscard]] inline Float analytic_area_shape_area(const Var<LightGpu> &light) noexcept {
  const Bool ellipse = (light.flags & light_flag_ellipse) != 0u;
  const Float area = light_gpu_size_u(light) * light_gpu_size_v(light) *
                     select(1.0f, 0.25f * kPi, ellipse);
  return max(area, 1.0e-12f);
}

[[nodiscard]] inline Float analytic_area_eval_factor(
    const Var<LightGpu> &light, Float3 dir_to_light, Float3 normal) noexcept {
  namespace sampling = lighting::analytic::sampling;
  const Float area = analytic_area_shape_area(light);
  const Float inv_area =
      select(1.0f, 1.0f / area, (light.flags & light_flag_normalize) != 0u);
  Float val = kInvPi * inv_area;
  const Bool limited_spread =
      (light.area.tan_half_spread < std::numeric_limits<float>::max()) &
      (light.area.normalize_spread > 0.0f);
  $if(limited_spread) {
    val *= sampling::area_spread_attenuation(dir_to_light, normal, light.area);
  };
  $if(light.area.cone_half_angle >= 0.0f) {
    val *= sampling::angular_cone_attenuation(
        dot(-dir_to_light, normal), light.area.cone_half_angle,
        light.area.cone_inv_width);
  };
  return val;
}

[[nodiscard]] inline UInt analytic_light_material_shader_id(const Var<LightGpu> &light) noexcept {
  return select(kInvalidId, light.packed_shader_id, light.surface_tag != kInvalidId);
}

[[nodiscard]] inline Float analytic_spot_eval_factor(
    const Var<LightGpu> &light,
    Float3 dir_out,
    const Float3 *ref_origin) noexcept {
  namespace sampling = lighting::analytic::sampling;
  const Float radius = light_gpu_radius(light);
  const Bool sphere = (light.flags & light_flag_sphere) != 0u;
  const Bool normalize_power = (light.flags & light_flag_normalize) != 0u;
  const auto transform = sampling::light_linear_transform(
      light_gpu_axis_x(light), light_gpu_axis_y(light),
      light_gpu_axis_z(light), light_gpu_axis_scale(light));
  const Float3 local_ray = sampling::spot_light_to_local(dir_out, transform);
  const Float atten = sampling::spot_light_attenuation(local_ray, light.spot);
  Bool use_atten = true;
  if (ref_origin != nullptr) {
    const Float3 center_offset = *ref_origin - light_gpu_position(light);
    use_atten = !sphere | (radius <= 0.0f) |
                (dot(center_offset, center_offset) > radius * radius);
  }
  return sampling::point_eval_factor(radius, normalize_power) *
         select(1.0f, atten, use_atten);
}

[[nodiscard]] inline Float cylinder_surface_jacobian(
    const Var<LightGpu> &light, Float2 circle) noexcept {
  const Float3 tangent =
      light_gpu_axis_z(light) * (light_gpu_radius(light) * circle.x) -
      light_gpu_axis_y(light) * (light_gpu_size_v(light) * circle.y);
  return max(cylinder_light::tau * light_gpu_size_u(light) *
                 length(cross(light_gpu_axis_x(light), tangent)),
             1.0e-12f);
}

template<typename EvalFn>
[[nodiscard]] inline Float3 evaluate_domain_with_vt_retry(
    const std::shared_ptr<SceneData> &scene,
    PathShaderDomain domain,
    EvalFn &&eval_fn) noexcept {
  if (auto *res = current_coro_residency(); res != nullptr && res->stages.textures) {
    const auto usage = domain_entry_usage(*scene, domain);
    const bool may_use_vt =
        usage.node_types_used[compiler::svm::NODE_TEX_IMAGE] ||
        usage.node_types_used[compiler::svm::NODE_TEX_ENVIRONMENT];
    if (may_use_vt) {
      Float3 val = make_float3(0.0f);
      $loop {
        UInt vt_miss = vt_invalid_page;
        val = max(eval_fn(&vt_miss), make_float3(0.0f));
        $if(vt_miss == vt_invalid_page) { $break; };
        scheduler::wait_texture(vt_miss);
      };
      return val;
    }
  }
  return max(eval_fn(static_cast<UInt *>(nullptr)), make_float3(0.0f));
}

// Project an actual emitter sample into the same shader setup used by path
// tracing. The shader supplies radiance, while the sampling strategy below
// owns shape, normalization, PDF and MIS. Never bake a graph at a dummy point.
struct SampleEmission {
  const std::shared_ptr<SceneData> &scene;
  const BidirLightMeta &meta;
  const Var<RenderKernelParameters> &params;
  Bool deferred = false;

  [[nodiscard]] Float3 factor(const UInt &shader, const Float3 &color,
                              const Float &power) noexcept {
    Float3 radiance = make_float3(1.0f);
    $if(shader != kInvalidId) {
      const Bool constant = lookup_constant_emission(*scene, shader, radiance);
      if (meta.needs_light_graph) { deferred = !constant; }
    };
    return max(color * radiance * power, make_float3(0.0f));
  }

  [[nodiscard]] Float3 evaluate(
      const UInt &object, const UInt &primitive,
      const Float3 &origin, const Float3 &direction,
      const Float &distance,
      const BidirLightReceiverContext *receiver = nullptr,
      const SurfaceHistory *history = nullptr) const noexcept {
    Var<DirectLightTaskCall> task{};
    task.light_object = object;
    task.light_primitive = primitive & ~kAnalyticLightTag;
    task.ray_origin = origin;
    task.ray_direction = direction;
    task.ray_maximum = distance;
    task.ray_dP = bidir_projected_footprint_dP(scene->camera.projection, params, origin);
    task.ray_time = kBidirDefaultRayTime;
    task.rng_hash = params.seed;
    if (history != nullptr) {
      const auto hs = history->shader_state();
      task.path_depth = hs.bounce;
      task.transparent_depth = min(hs.transparent_bounce, UInt{0xffffu}).cast<std::uint16_t>();
      task.diffuse_depth = min(hs.diffuse_bounce, UInt{0xffffu}).cast<std::uint16_t>();
      task.glossy_depth = min(hs.glossy_bounce, UInt{0xffffu}).cast<std::uint16_t>();
      task.transmission_depth = hs.transmission_bounce;
      task.portal_depth = min(hs.portal_bounce, UInt{0xffffu}).cast<std::uint16_t>();
    } else if (receiver != nullptr) {
      task.path_depth = receiver->bounce;
      task.transparent_depth = min(receiver->transparent_bounce, UInt{0xffffu}).cast<std::uint16_t>();
      task.diffuse_depth = min(receiver->diffuse_bounce, UInt{0xffffu}).cast<std::uint16_t>();
      task.glossy_depth = min(receiver->glossy_bounce, UInt{0xffffu}).cast<std::uint16_t>();
      task.transmission_depth = receiver->transmission_bounce;
      task.portal_depth = min(receiver->portal_bounce, UInt{0xffffu}).cast<std::uint16_t>();
    }
    const auto component = make_light_emission_component(scene, scene->camera.projection, true, true);
    return evaluate_domain_with_vt_retry(
        scene, PathShaderDomain::light_emission, [&](UInt *vt_miss) {
          return component->evaluate(task, params, vt_miss);
        });
  }

  template<typename Sample, typename Ray>
  void resolve(Sample &sample, Ray &&ray) const noexcept {
    if (!meta.needs_light_graph) { return; }
    $if(sample.valid & deferred) {
      sample.Le *= ray();
      sample.valid = !is_black(sample.Le);
    };
  }
};

[[nodiscard]] inline Float eval_light_tree_surface_pdf(
    const BidirLightMeta &meta, UInt emitter_id, const BidirLightReceiverContext *receiver) noexcept {
  Float pdf = 0.0f;
  if (meta.use_light_tree && meta.light_tree.has_value() && receiver != nullptr) {
    $if(receiver->valid_origin) {
      pdf = meta.light_tree->surface_pdf(emitter_id, receiver->origin, receiver->shading_normal,
                                         0.0f, receiver->has_transmission);
    };
  }
  return pdf;
}

} // namespace psycles::render::detail::bidir
