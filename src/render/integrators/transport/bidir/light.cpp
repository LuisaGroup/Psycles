#include "light.h"
#include "residency.h"
#include "traversal.h"
#include "../shift/measure.h"

#include "../../../shaders/context/evaluation.h"
#include "../lighting/area.h"
#include "../lighting/cylinder.h"
#include "../lighting/links.h"
#include "../lighting/visibility.h"
#include "../../../shaders/context/emission.h"
#include "../../../shaders/context/kernel_globals.h"
#include "../../../schedule/coro/residency.h"
#include "../../../world/lights/environment.h"
#include "../direct/emission.h"
#include "../events/environment_light.h"
#include "../lighting/distribution.h"

#include <psycles/compiler/svm/types.h>
#include <psycles/render/integrators/transport/lighting/analytic_intersection.h>
#include <psycles/render/integrators/transport/lighting/analytic_sampling.h>
#include <psycles/render/integrators/transport/lighting/background_sampling.h>
#include <psycles/render/integrators/transport/lighting/limits.h>
#include <psycles/render/shaders/context/shader.h>
#include <psycles/render/world/lights/distribution.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace psycles::render::detail::bidir {

namespace {

struct EmissiveTriGeom {
  Float3 p0;
  Float3 p1;
  Float3 p2;
  Float3 ng;
  Float area;
  UInt obj_id;
  UInt prim_id;
  UInt instance;
  UInt local_primitive;
  UInt shader_id;
  UInt shader_flags;
  UInt emission_sampling;
  Bool two_sided;
};

[[nodiscard]] EmissiveTriGeom read_emissive_tri_geom(
    const std::shared_ptr<SceneData> &scene,
    UInt tri_idx) noexcept {
  EmissiveTriGeom g{};
  const auto emitter = scene->emissive_triangle_buffer->read(tri_idx);
  g.obj_id = emitter.source_object_index;
  g.prim_id = emitter.source_primitive_index;
  g.instance = emitter.instance_index;
  g.local_primitive = emitter.primitive_index;
  g.shader_id = emitter.packed_shader_id;
  g.shader_flags = emitter.source_shader_flags;
  g.emission_sampling = emitter.emission_sampling;
  g.two_sided =
      (emitter.emission_sampling ==
       static_cast<std::uint32_t>(scene::EmissionSampling::automatic)) |
      (emitter.emission_sampling ==
       static_cast<std::uint32_t>(scene::EmissionSampling::front_back));
  if (scene->emissive_triangle_geometry_buffer.has_value()) {
    const auto geom = (*scene->emissive_triangle_geometry_buffer)->read(tri_idx);
    g.p0 = make_float3(as<float>(geom.p0_area.x), as<float>(geom.p0_area.y), as<float>(geom.p0_area.z));
    g.area = as<float>(geom.p0_area.w);
    g.p1 = make_float3(as<float>(geom.p1_packed_meta.x), as<float>(geom.p1_packed_meta.y), as<float>(geom.p1_packed_meta.z));
    g.p2 = make_float3(as<float>(geom.p2_object.x), as<float>(geom.p2_object.y), as<float>(geom.p2_object.z));
    g.ng = make_float3(as<float>(geom.normal_primitive.x), as<float>(geom.normal_primitive.y), as<float>(geom.normal_primitive.z));
  } else {
    const auto inst = scene->instance_buffer->read(emitter.instance_index);
    const auto geom_gpu = scene->geometry_buffer->read(inst.geometry_index);
    const auto tris = scene->heap->buffer<Triangle>(geom_gpu.bindless_base + 0u);
    const auto pos = scene->heap->buffer<luisa::float3>(geom_gpu.bindless_base + 1u);
    const auto tri = tris.read(emitter.primitive_index);
    Float3 lp0 = pos.read(tri.i0);
    Float3 lp1 = pos.read(tri.i1);
    Float3 lp2 = pos.read(tri.i2);
    $if(inst.static_transform_applied == 0u) {
      const auto o2w = scene->accel->instance_transform(emitter.instance_index);
      lp0 = (o2w * make_float4(lp0, 1.0f)).xyz();
      lp1 = (o2w * make_float4(lp1, 1.0f)).xyz();
      lp2 = (o2w * make_float4(lp2, 1.0f)).xyz();
    };
    g.p0 = lp0;
    g.p1 = lp1;
    g.p2 = lp2;
    const Float3 n_un = cross(lp1 - lp0, lp2 - lp0);
    const Float n_len = length(n_un);
    g.area = 0.5f * n_len;
    g.ng = select(make_float3(0.0f, 0.0f, 1.0f), n_un / max(n_len, 1.0e-20f), n_len > 1.0e-20f);
  }
  return g;
}

struct DistantConeParams {
  Float3 axis_z;
  Float angle;
  Float chord;
  Float cond_pdf;
  Float eval_factor;
  Bool finite_cone;
  Bool use_mis;
};

[[nodiscard]] DistantConeParams distant_cone_params(const Var<LightGpu> &light) noexcept {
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

[[nodiscard]] Bool distant_ray_in_cone(
    const DistantConeParams &cone, Float3 ray_d_toward_light) noexcept {
  const Float3 diff = ray_d_toward_light - cone.axis_z;
  return !cone.finite_cone | (dot(diff, diff) <= cone.chord * cone.chord);
}

[[nodiscard]] Float analytic_area_shape_area(const Var<LightGpu> &light) noexcept {
  const Bool ellipse = (light.flags & light_flag_ellipse) != 0u;
  const Float area = light_gpu_size_u(light) * light_gpu_size_v(light) *
                     select(1.0f, 0.25f * kPi, ellipse);
  return max(area, 1.0e-12f);
}

[[nodiscard]] Float analytic_area_eval_factor(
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

[[nodiscard]] UInt analytic_light_material_shader_id(const Var<LightGpu> &light) noexcept {
  return select(kInvalidId, light.packed_shader_id, light.surface_tag != kInvalidId);
}

[[nodiscard]] Float analytic_spot_eval_factor(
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

[[nodiscard]] Float cylinder_surface_jacobian(
    const Var<LightGpu> &light, Float2 circle) noexcept {
  const Float3 tangent =
      light_gpu_axis_z(light) * (light_gpu_radius(light) * circle.x) -
      light_gpu_axis_y(light) * (light_gpu_size_v(light) * circle.y);
  return max(cylinder_light::tau * light_gpu_size_u(light) *
                 length(cross(light_gpu_axis_x(light), tangent)),
             1.0e-12f);
}

struct AnalyticIntersectionCandidate {
  Bool valid{false};
  Float t{0.0f};
  Float3 position{};
  Float3 normal{};
  Float conditional_pdf{0.0f};
  Float evaluation_factor{0.0f};
  Bool geom_eligible{false};
  Bool shader_visible{false};
  Bool opaque_camera{false};
  Bool use_mis{false};
};

[[nodiscard]] AnalyticIntersectionCandidate eval_analytic_intersection(
    const std::shared_ptr<SceneData> &scene,
    const Var<LightGpu> &light,
    Float3 ray_o,
    Float3 ray_d,
    Float t_min,
    Float t_max,
    const SurfaceHistory &history,
    Bool prev_had_transmission,
    const BidirLightReceiverContext *receiver = nullptr) noexcept {
  AnalyticIntersectionCandidate c{};
  const UInt ray_vis = history.traversal_visibility();
  const auto hs = history.shader_state();
  const UInt camera_bit = UInt{scene::visibility_bit(scene::RayVisibility::camera)};
  const Bool camera_path = (ray_vis & camera_bit) != 0u;
  const Bool use_mis = (light.flags & light_flag_use_mis) != 0u;
  const Bool bvh_vis = (light.visibility_mask & ray_vis) != 0u;
  c.geom_eligible = select(use_mis & bvh_vis, (light.visibility_mask & camera_bit) != 0u, camera_path);
  c.shader_visible = light_shader_visible(light.source_shader_flags, hs.visibility, hs.flag) &
                     bidir_receiver_allows_light(*scene, light.source_object_index, receiver);
  if (scene->has_shadow_links) {
    $if(use_mis) {
      c.shader_visible &= !bidir_competing_non_delta_suppressed(
          *scene, light.source_object_index, hs.visibility, hs.flag);
    };
  }
  c.opaque_camera = camera_path & ((light.flags & light_flag_opaque_to_camera) != 0u);
  c.use_mis = use_mis;
  $if(c.geom_eligible) {
    const std::uint32_t tmask = scene->intersectable_light_type_mask;
    const auto dispatch_non_cylinder = [&]() {
      if ((tmask & (1u << static_cast<std::uint32_t>(LightType::area))) != 0u) {
        $if(light.type == static_cast<std::uint32_t>(LightType::area)) {
          const Bool opaque_back =
              camera_path &
              ((light.flags & (light_flag_opaque_to_camera | light_flag_two_sided)) ==
               light_flag_opaque_to_camera);
          const auto h = lighting::analytic::intersection::intersect_area(
              ray_o, ray_d, t_min, t_max,
              light_gpu_position(light),
              light_gpu_axis_x(light), light_gpu_size_u(light),
              light_gpu_axis_y(light), light_gpu_size_v(light),
              light_gpu_axis_z(light),
              (light.flags & light_flag_ellipse) != 0u,
              light.area,
              (light.flags & light_flag_normalize) != 0u,
              opaque_back);
          c.valid = h.valid;
          c.t = h.distance;
          c.position = h.position;
          c.normal = h.normal;
          c.conditional_pdf = h.conditional_pdf;
          c.evaluation_factor = h.evaluation_factor;
        };
      }
      if ((tmask & ((1u << static_cast<std::uint32_t>(LightType::point)) |
                    (1u << static_cast<std::uint32_t>(LightType::spot)))) != 0u) {
        $if((light.type == static_cast<std::uint32_t>(LightType::point)) |
            (light.type == static_cast<std::uint32_t>(LightType::spot))) {
          const Bool sphere = (light.flags & light_flag_sphere) != 0u;
          const Bool norm_pow = (light.flags & light_flag_normalize) != 0u;
          lighting::analytic::intersection::PointIntersection h{};
          h.valid = false;
          if ((tmask & (1u << static_cast<std::uint32_t>(LightType::spot))) != 0u) {
            $if(light.type == static_cast<std::uint32_t>(LightType::spot)) {
              h = lighting::analytic::intersection::intersect_spot(
                  ray_o, ray_d, t_min, t_max,
                  light_gpu_position(light), light_gpu_radius(light), sphere,
                  light_gpu_axis_x(light), light_gpu_axis_y(light),
                  light_gpu_axis_z(light), light_gpu_axis_scale(light),
                  light.spot, norm_pow, -ray_d, prev_had_transmission);
            }
            $else {
              if ((tmask & (1u << static_cast<std::uint32_t>(LightType::point))) != 0u) {
                h = lighting::analytic::intersection::intersect_point(
                    ray_o, ray_d, t_min, t_max,
                    light_gpu_position(light), light_gpu_radius(light), sphere,
                    light_gpu_axis_x(light), light_gpu_axis_y(light),
                    light_gpu_axis_z(light), light_gpu_axis_scale(light),
                    norm_pow, -ray_d, prev_had_transmission);
              }
            };
          } else {
            h = lighting::analytic::intersection::intersect_point(
                ray_o, ray_d, t_min, t_max,
                light_gpu_position(light), light_gpu_radius(light), sphere,
                light_gpu_axis_x(light), light_gpu_axis_y(light),
                light_gpu_axis_z(light), light_gpu_axis_scale(light),
                norm_pow, -ray_d, prev_had_transmission);
          }
          c.valid = h.valid;
          c.t = h.distance;
          c.position = h.position;
          c.normal = h.normal;
          c.conditional_pdf = h.conditional_pdf;
          c.evaluation_factor = h.evaluation_factor;
        };
      }
    };
    if ((tmask & cylinder_light::bit) != 0u) {
      $if(light.type == cylinder_light::type) {
        const auto h = cylinder_light::intersect(light, ray_o, ray_d, t_min, t_max);
        c.valid = h.valid;
        c.t = h.distance;
        c.position = h.position;
        c.normal = h.normal;
        c.conditional_pdf = h.conditional_pdf;
        c.evaluation_factor = h.evaluation_factor;
      }
      $else { dispatch_non_cylinder(); };
    } else {
      dispatch_non_cylinder();
    }
  };
  return c;
}

[[nodiscard]] Var<LightDistributionGpu> sample_light_dist(
    const std::shared_ptr<SceneData> &scene,
    Float u) noexcept {
  Var<LightDistributionGpu> res{};
  if (scene->light_distribution_count == 0u) {
    res.kind = static_cast<std::uint32_t>(lights::LightDistributionEmitterKind::sentinel);
    return res;
  }
  const auto sampler = make_light_distribution_sample_callable(scene);
  res = sampler(u);
  return res;
}


template<typename EvalFn>
[[nodiscard]] Float3 evaluate_domain_with_vt_retry(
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

  [[nodiscard]] Float3 evaluate(const UInt &object, const UInt &primitive,
                                const Float3 &origin, const Float3 &direction,
                                const Float &distance) const noexcept {
    Var<DirectLightTaskCall> task{};
    task.light_object = object;
    task.light_primitive = primitive & ~kAnalyticLightTag;
    task.ray_origin = origin;
    task.ray_direction = direction;
    task.ray_maximum = distance;
    task.ray_dP = bidir_projected_footprint_dP(scene->camera.projection, params, origin);
    task.ray_time = kBidirDefaultRayTime;
    task.rng_hash = params.seed;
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

} // namespace

BidirLightMeta build_bidir_light_meta(
    const SceneData &scene,
    std::shared_ptr<const BackgroundSamplingDistribution> background_sampling) noexcept {
  BidirLightMeta meta{};
  meta.background_sampling = std::move(background_sampling);
  if (scene.shader_runtime && (scene.emissive_triangle_count || scene.light_count)) {
    const auto mask = domain_shader_mask(scene, PathShaderDomain::light_emission);
    // With incomplete metadata the domain mask is empty. Keep the evaluator
    // available for any shader that fails the constant-emission lookup.
    meta.needs_light_graph = mask.empty() ||
        std::any_of(mask.begin(), mask.end(), [](auto bit) { return bit != 0u; });
  }
  meta.emissive_tri_count = scene.emissive_triangle_count;
  meta.light_dist_count = scene.light_distribution_count;
  meta.has_env_in_dist = scene.environment_in_light_distribution ? 1u : 0u;
  meta.triangle_area_pdf = scene.triangle_area_pdf;
  meta.light_selection_pdf = scene.light_selection_pdf;
  meta.background = scene.background;
  if (scene.background_shader_id != ~0u && scene.shader_runtime) {
    const auto bg_idx = scene.background_shader_id & shaders::shader_mask;
    const auto &kernel_shaders = scene.shader_runtime->compilation.kernel_shaders;
    if (bg_idx < kernel_shaders.size()) {
      const auto &bg_shader = kernel_shaders[bg_idx];
      if ((bg_shader.flags &
           static_cast<int>(compiler::svm::SD_HAS_CONSTANT_EMISSION)) != 0) {
        const auto ce = bg_shader.constant_emission;
        meta.background = luisa::make_float3(ce.x, ce.y, ce.z);
      }
    }
  }
  const bool zero_constant =
      scene.environment_emission_is_constant && scene.environment_emission_is_zero;
  meta.has_background =
      !zero_constant &&
      (!scene.environment_emission_is_constant ||
       meta.background.x > 0.0f || meta.background.y > 0.0f ||
       meta.background.z > 0.0f || scene.environment_in_light_distribution);
  meta.has_analytic_lights = scene.light_count > 0u;
  meta.has_forward_analytic_lights = scene.intersectable_light_count > 0u;
  meta.has_camera_opaque_analytic_lights =
      scene.intersectable_light_count > 0u &&
      scene.any_intersectable_light_camera_visible;
  // Conservative scene bounding sphere for infinite/distant lights.
  float radius = 20.0f;
  luisa::float3 center{0.0f, 0.0f, 0.0f};
  if (scene.volume_metadata.scene_bounds.valid) {
    const auto &sb = scene.volume_metadata.scene_bounds;
    const luisa::float3 bmin{sb.minimum.x, sb.minimum.y, sb.minimum.z};
    const luisa::float3 bmax{sb.maximum.x, sb.maximum.y, sb.maximum.z};
    center = 0.5f * (bmin + bmax);
    radius = std::max(0.5f * luisa::length(bmax - bmin) * 1.15f, 1.0f);
  } else if (scene.volume_metadata.objects.size() > 0u) {
    luisa::float3 bmin{1.0e20f, 1.0e20f, 1.0e20f};
    luisa::float3 bmax{-1.0e20f, -1.0e20f, -1.0e20f};
    bool any = false;
    for (const auto &obj : scene.volume_metadata.objects) {
      if (!obj.bounds.valid) {
        continue;
      }
      bmin = luisa::min(bmin, luisa::make_float3(obj.bounds.minimum.x, obj.bounds.minimum.y, obj.bounds.minimum.z));
      bmax = luisa::max(bmax, luisa::make_float3(obj.bounds.maximum.x, obj.bounds.maximum.y, obj.bounds.maximum.z));
      any = true;
    }
    if (any) {
      center = 0.5f * (bmin + bmax);
      radius = std::max(0.5f * luisa::length(bmax - bmin) * 1.15f, 1.0f);
    }
  }
  meta.scene_center = center;
  meta.scene_radius = radius;
  meta.world_area = 3.14159265358979323846f * radius * radius;
  return meta;
}

BidirLightMeta build_bidir_light_meta(
    const std::shared_ptr<SceneData> &scene,
    std::shared_ptr<const BackgroundSamplingDistribution> background_sampling,
    bool use_light_tree) noexcept {
  if (!scene) {
    return {};
  }
  auto meta = build_bidir_light_meta(*scene, std::move(background_sampling));
  if (use_light_tree && scene->light_tree_node_count > 0u &&
      scene->light_tree_emitter_count > 0u &&
      scene->light_tree_root < scene->light_tree_node_count) {
    meta.use_light_tree = true;
    meta.light_tree = make_light_tree_callables(scene, false);
  }
  return meta;
}

Float3 bidir_eval_light_emission(
    const SceneData &scene,
    UInt shader_id,
    Float3 color,
    Float power) noexcept {
  Float3 emission = make_float3(1.0f);
  $if(shader_id != kInvalidId) {
    const auto is_const = lookup_constant_emission(scene, shader_id, emission);
    (void)is_const;
  };
  return max(color * emission * power, make_float3(0.0f));
}

Var<BidirLightLeSample> bidir_light_sample_le(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float u_light,
    Float2 u_pos,
    Float2 u_dir) noexcept {
  Var<BidirLightLeSample> out{};
  out.valid = false;
  out.use_mis = true;
  out.light_dist_idx = kInvalidId;
  out.shader_id = kInvalidId;
  out.light_obj = kInvalidId;
  out.light_prim = kInvalidId;
  out.shadow_inst = kInvalidId;
  out.shadow_prim = kInvalidId;
  out.shader_flags = UInt{shaders::shader_use_mis};
  if (scene->light_distribution_count == 0u) {
    return out;
  }

  SampleEmission emission{scene, meta, params};
  using Kind = lights::LightDistributionEmitterKind;
  const auto sel = sample_light_dist(scene, u_light);
  const Float sel_pdf = sel.selection_pdf;
  $if(sel_pdf > 0.0f) {
    // 1. Emissive mesh triangle
    $if(sel.kind == static_cast<std::uint32_t>(Kind::emissive_triangle)) {
      if (scene->emissive_triangle_count > 0u) {
        const auto g = read_emissive_tri_geom(scene, sel.index);
        $if(g.area > 1.0e-12f) {
          const Float3 b = sample_uniform_triangle(u_pos);
          const Float3 p = b.x * g.p0 + b.y * g.p1 + b.z * g.p2;
          Float2 ud = u_dir;
          Float3 n_emit = g.ng;
          Float side_prob = 1.0f;
          $if(g.two_sided) {
            side_prob = 0.5f;
            $if(ud.x < 0.5f) {
              ud.x = ud.x * 2.0f;
            }
            $else {
              ud.x = (ud.x - 0.5f) * 2.0f;
              n_emit = -g.ng;
            };
          }
          $elif(g.emission_sampling == static_cast<std::uint32_t>(scene::EmissionSampling::back)) {
            n_emit = -g.ng;
          };
          Float3 s_tan = make_float3(1.0f, 0.0f, 0.0f);
          Float3 t_tan = make_float3(0.0f, 1.0f, 0.0f);
          build_onb(n_emit, s_tan, t_tan);
          const Float3 d_local = sample_cosine_hemisphere(ud);
          $if(d_local.z > 1.0e-6f) {
            const Float3 Le = emission.factor(g.shader_id, make_float3(1.0f), 1.0f);
            out.origin = p;
            out.ng = n_emit;
            out.dir = normalize(s_tan * d_local.x + t_tan * d_local.y + n_emit * d_local.z);
            out.Le = Le;
            out.pdf_pos = sel_pdf / g.area;
            out.pdf_dir = side_prob * d_local.z * kInvPi;
            out.light_dist_idx = sel.emitter_id;
            out.shader_id = g.shader_id;
            out.light_obj = g.obj_id;
            out.light_prim = g.prim_id;
            out.shadow_inst = g.instance;
            out.shadow_prim = g.local_primitive;
            out.shader_flags = g.shader_flags;
            out.is_delta = false;
            out.is_infinite = false;
            out.two_sided = g.two_sided;
            out.use_mis = (g.shader_flags & shaders::shader_use_mis) != 0u;
            out.valid = !is_black(Le) & (out.pdf_pos > 0.0f) & (out.pdf_dir > 0.0f);
          };
        };
      }
    }
    // 2. Analytic light
    $elif(sel.kind == static_cast<std::uint32_t>(Kind::analytic_light)) {
      if (scene->light_count > 0u) {
        const auto light = scene->light_buffer->read(sel.index);
        const UInt mat_shader_id = analytic_light_material_shader_id(light);
        const Float3 base_em = emission.factor(
            mat_shader_id, light_gpu_color(light), light_gpu_power(light));
        out.light_dist_idx = sel.emitter_id;
        out.shader_id = mat_shader_id;
        out.light_obj = light.source_object_index;
        out.light_prim = kAnalyticLightTag | sel.index;
        out.shadow_prim = light.source_object_index;
        out.shader_flags = light.source_shader_flags;
        $if(light.type == static_cast<std::uint32_t>(LightType::area)) {
          const auto input = area_light_sample_input(light, make_float3(0.0f), u_pos);
          const Float area = analytic_area_shape_area(light);
          const Float3 n_emit = -safe_normalize(input.axis_z, make_float3(0.0f, 0.0f, 1.0f));
          const Float2 disk = core::sampling::sample_uniform_disk(u_pos);
          const Float2 off = select(
              u_pos - 0.5f, 0.5f * disk, (light.flags & light_flag_ellipse) != 0u);
          const Float3 p =
              input.center + input.axis_u * (input.length_u * off.x) +
              input.axis_v * (input.length_v * off.y);
          Float3 s_tan = make_float3(1.0f, 0.0f, 0.0f);
          Float3 t_tan = make_float3(0.0f, 1.0f, 0.0f);
          build_onb(n_emit, s_tan, t_tan);
          const Float3 d_local = sample_cosine_hemisphere(u_dir);
          const Bool zero_spread = light.area.tan_half_spread == 0.0f;
          const Float3 dir = select(
              normalize(s_tan * d_local.x + t_tan * d_local.y + n_emit * d_local.z),
              n_emit, zero_spread);
          const Float pdf_dir = select(d_local.z * kInvPi, 1.0f, zero_spread);
          $if(zero_spread | (d_local.z > 1.0e-6f)) {
            const Float eval_factor = analytic_area_eval_factor(light, -dir, n_emit);
            out.origin = p;
            out.ng = n_emit;
            out.dir = dir;
            out.Le = base_em * eval_factor;
            out.pdf_pos = sel_pdf / max(area, 1.0e-20f);
            out.pdf_dir = pdf_dir;
            out.is_delta = zero_spread;
            out.is_infinite = false;
            out.two_sided = false;
            out.use_mis = ((light.flags & light_flag_use_mis) != 0u) & !zero_spread;
            out.valid = !is_black(out.Le) & (out.pdf_pos > 0.0f) & (out.pdf_dir > 0.0f);
          };
        }
        $elif((light.type == static_cast<std::uint32_t>(LightType::point)) |
              (light.type == static_cast<std::uint32_t>(LightType::spot))) {
          const Float radius = light_gpu_radius(light);
          const Bool sphere = (light.flags & light_flag_sphere) != 0u;
          const Bool norm_pow = (light.flags & light_flag_normalize) != 0u;
          const Bool finite_sphere = sphere & (radius > 0.0f);
          const Bool oriented_disk = !sphere & (radius > 0.0f);
          const Bool is_spot = light.type == static_cast<std::uint32_t>(LightType::spot);
          const Bool use_mis = (light.flags & light_flag_use_mis) != 0u;
          $if(finite_sphere) {
            const Float3 n_emit = normalize(sample_uniform_sphere(u_pos));
            const Float3 p = light_gpu_position(light) + n_emit * radius;
            Float3 s_tan = make_float3(1.0f, 0.0f, 0.0f);
            Float3 t_tan = make_float3(0.0f, 1.0f, 0.0f);
            build_onb(n_emit, s_tan, t_tan);
            const Float3 d_local = sample_cosine_hemisphere(u_dir);
            $if(d_local.z > 1.0e-6f) {
              const Float3 dir = normalize(s_tan * d_local.x + t_tan * d_local.y + n_emit * d_local.z);
              const Float eval_fac = select(
                  lighting::analytic::sampling::point_eval_factor(radius, norm_pow),
                  analytic_spot_eval_factor(light, dir, nullptr),
                  is_spot);
              const Float area = max(4.0f * kPi * radius * radius, 1.0e-20f);
              out.origin = p;
              out.ng = n_emit;
              out.dir = dir;
              out.Le = base_em * eval_fac;
              out.pdf_pos = sel_pdf / area;
              out.pdf_dir = d_local.z * kInvPi;
              out.is_delta = false;
              out.is_infinite = false;
              out.two_sided = false;
              out.use_mis = use_mis;
              out.valid = !is_black(out.Le);
            };
          }
          $elif(!(oriented_disk & use_mis)) {
            const Float3 dir = normalize(sample_uniform_sphere(u_dir));
            const Float eval_fac = select(
                lighting::analytic::sampling::point_eval_factor(radius, norm_pow),
                analytic_spot_eval_factor(light, dir, nullptr),
                is_spot);
            out.origin = light_gpu_position(light);
            out.dir = dir;
            out.ng = dir;
            out.Le = base_em * eval_fac;
            out.pdf_pos = sel_pdf;
            out.pdf_dir = kInv4Pi;
            out.is_delta = true;
            out.is_infinite = false;
            out.use_mis = false;
            out.valid = !is_black(out.Le);
          };
        }
        $elif(light.type == cylinder_light::type) {
          const Float3 p = cylinder_light::position(light, u_pos);
          const Float angle = cylinder_light::tau * u_pos.y;
          const Float2 circle = make_float2(cos(angle), sin(angle));
          const Float3 n_emit = cylinder_light::frame(light).normal(circle);
          const Float jac = cylinder_surface_jacobian(light, circle);
          Float3 s_tan = make_float3(1.0f, 0.0f, 0.0f);
          Float3 t_tan = make_float3(0.0f, 1.0f, 0.0f);
          build_onb(n_emit, s_tan, t_tan);
          const Float3 d_local = sample_cosine_hemisphere(u_dir);
          $if(d_local.z > 1.0e-6f) {
            out.origin = p;
            out.ng = n_emit;
            out.dir = normalize(s_tan * d_local.x + t_tan * d_local.y + n_emit * d_local.z);
            out.Le = base_em * kInvPi;
            out.pdf_pos = sel_pdf / max(jac, 1.0e-20f);
            out.pdf_dir = d_local.z * kInvPi;
            out.is_delta = false;
            out.is_infinite = false;
            out.two_sided = false;
            out.use_mis = (light.flags & light_flag_use_mis) != 0u;
            out.valid = !is_black(out.Le);
          };
        }
        $elif(light.type == static_cast<std::uint32_t>(LightType::distant)) {
          const auto cone = distant_cone_params(light);
          const auto ds = lighting::analytic::sampling::sample_distant_light(
              cone.axis_z, cone.angle, u_dir, (light.flags & light_flag_normalize) != 0u);
          const Float3 dir = select(-cone.axis_z, -ds.direction, cone.finite_cone);
          const Float cond_pdf = select(1.0f, ds.conditional_pdf, cone.finite_cone);
          const Float eval_factor = select(1.0f, ds.evaluation_factor, cone.finite_cone);
          Float3 s_tan = make_float3(1.0f, 0.0f, 0.0f);
          Float3 t_tan = make_float3(0.0f, 1.0f, 0.0f);
          build_onb(-dir, s_tan, t_tan);
          const Float2 disk = sample_uniform_disk_concentric(u_pos) * meta.scene_radius;
          out.origin = meta.scene_center + s_tan * disk.x + t_tan * disk.y - dir * meta.scene_radius;
          out.dir = dir;
          out.ng = dir;
          out.Le = base_em * eval_factor;
          out.pdf_pos = 1.0f / meta.world_area;
          out.pdf_dir = sel_pdf * cond_pdf;
          out.is_delta = !cone.use_mis;
          out.is_infinite = true;
          out.use_mis = cone.use_mis;
          out.valid = !is_black(out.Le) & (out.pdf_dir > 0.0f);
        };
      }
    }
    // 3. Environment / background
    $elif(sel.kind == static_cast<std::uint32_t>(Kind::environment)) {
      if (meta.has_background) {
        Float3 wi = make_float3(0.0f, 0.0f, 1.0f);
        Float cond_pdf = 0.0f;
        if (meta.background_sampling != nullptr) {
          const auto &dist = *meta.background_sampling;
          const auto sampled =
              scene->background_equal_area_frame
                  ? lighting::background::sample_equal_area(
                        dist.conditional, dist.marginal, scene->background_map_width,
                        *scene->background_equal_area_frame, u_dir)
                  : lighting::background::sample(
                        dist.conditional, dist.marginal,
                        scene->background_map_width, scene->background_map_height,
                        scene->background_map_weight, scene->background_guided_sun_weight,
                        params.background_guided_sun_axis,
                        scene->background_guided_sun_radius, u_dir);
          wi = safe_normalize(sampled.direction, make_float3(0.0f, 0.0f, 1.0f));
          cond_pdf = sampled.pdf;
        } else {
          wi = sample_uniform_sphere(u_dir);
          cond_pdf = kInv4Pi;
        }
        $if(cond_pdf > 0.0f) {
          const Float3 dir = -wi;
          Float3 s_tan = make_float3(1.0f, 0.0f, 0.0f);
          Float3 t_tan = make_float3(0.0f, 1.0f, 0.0f);
          build_onb(wi, s_tan, t_tan);
          const Float2 disk = sample_uniform_disk_concentric(u_pos) * meta.scene_radius;
          out.origin = meta.scene_center + s_tan * disk.x + t_tan * disk.y + wi * meta.scene_radius;
          out.dir = dir;
          out.ng = dir;
          out.Le = bidir_eval_env_radiance(
              scene, meta, params, out.origin, wi,
              SurfaceHistory::emitter(), BackgroundEvaluation::light);
          out.pdf_pos = 1.0f / meta.world_area;
          out.pdf_dir = sel_pdf * cond_pdf;
          out.light_dist_idx = sel.emitter_id;
          out.light_obj = UInt{scene->source_background_object_index};
          out.shadow_prim = out.light_obj;
          out.shader_flags = UInt{scene->background_shader_flags};
          out.is_delta = false;
          out.is_infinite = true;
          out.use_mis = (scene->background_shader_flags & shaders::shader_use_mis) != 0u;
          out.valid = !is_black(out.Le) & (out.pdf_dir > 0.0f);
        };
      }
    };
  };
  // An emitted ray starts at its light sample. The lookup direction is
  // toward the emitter, opposite to the propagation direction.
  emission.resolve(out, [&] {
    return emission.evaluate(
        out.light_obj, out.light_prim,
        select(out.origin + out.dir, out.origin, out.is_infinite),
        -out.dir, select(1.0f, ray_maximum, out.is_infinite));
  });
  return out;
}

[[nodiscard]] Float eval_light_tree_surface_pdf(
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

Var<BidirLightLiSample> bidir_light_sample_li_selected(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ref_p,
    const Var<LightDistributionGpu> &sel,
    Float2 u_2d,
    Float &unif_pdf_solid,
    const BidirLightReceiverContext *receiver) noexcept {
  Var<BidirLightLiSample> out{};
  out.valid = false;
  out.use_mis = true;
  out.light_dist_idx = kInvalidId;
  out.shader_id = kInvalidId;
  out.light_obj = kInvalidId;
  out.light_prim = kInvalidId;
  out.shadow_inst = kInvalidId;
  out.shadow_prim = kInvalidId;
  out.shader_flags = UInt{shaders::shader_use_mis};
  unif_pdf_solid = 0.0f;
  if (scene->light_distribution_count == 0u) {
    return out;
  }

  SampleEmission emission{scene, meta, params};
  using Kind = lights::LightDistributionEmitterKind;
  const Float sel_pdf = sel.selection_pdf;
  $if(sel_pdf > 0.0f) {
    $if(sel.kind == static_cast<std::uint32_t>(Kind::emissive_triangle)) {
      if (scene->emissive_triangle_count > 0u) {
        const auto g = read_emissive_tri_geom(scene, sel.index);
        const Bool rcvr_ok = bidir_receiver_allows_light(*scene, g.obj_id, receiver);
        $if(rcvr_ok & (g.area > 1.0e-12f)) {
          const Float3 b = sample_uniform_triangle(u_2d);
          const Float3 lp = b.x * g.p0 + b.y * g.p1 + b.z * g.p2;
          const Float3 to_l = lp - ref_p;
          const Float d2 = dot(to_l, to_l);
          $if(d2 > 1.0e-12f) {
            const Float dist = sqrt(d2);
            const Float3 wi = to_l / dist;
            const Float raw_cos = dot(g.ng, -wi);
            const Bool front_ok =
                (g.emission_sampling == static_cast<std::uint32_t>(scene::EmissionSampling::automatic)) |
                (g.emission_sampling == static_cast<std::uint32_t>(scene::EmissionSampling::front)) |
                (g.emission_sampling == static_cast<std::uint32_t>(scene::EmissionSampling::front_back));
            const Bool back_ok =
                (g.emission_sampling == static_cast<std::uint32_t>(scene::EmissionSampling::automatic)) |
                (g.emission_sampling == static_cast<std::uint32_t>(scene::EmissionSampling::back)) |
                (g.emission_sampling == static_cast<std::uint32_t>(scene::EmissionSampling::front_back));
            const Bool side_ok = select(back_ok, front_ok, raw_cos > 0.0f);
            const Float cos_l = abs(raw_cos);
            $if(side_ok & (cos_l > 1.0e-6f)) {
              const Float3 Le = emission.factor(g.shader_id, make_float3(1.0f), 1.0f);
              const Float pdf_pos = sel_pdf / g.area;
              const Float pdf_solid = shift::solid_angle_pdf(pdf_pos, cos_l, d2);
              const Float side_prob = select(1.0f, 0.5f, g.two_sided);
              out.wi = wi;
              out.light_p = lp;
              out.light_ng = select(g.ng, -g.ng, raw_cos < 0.0f);
              out.Le = Le;
              out.dist = dist;
              out.pdf_solid = pdf_solid;
              out.pdf_pos = pdf_pos;
              out.pdf_dir = side_prob * cos_l * kInvPi;
              unif_pdf_solid = (meta.triangle_area_pdf > 0.0f)
                                   ? (shift::solid_angle_pdf(meta.triangle_area_pdf, cos_l, d2))
                                   : pdf_solid;
              out.light_dist_idx = sel.emitter_id;
              out.shader_id = g.shader_id;
              out.light_obj = g.obj_id;
              out.light_prim = g.prim_id;
              out.shadow_inst = g.instance;
              out.shadow_prim = g.local_primitive;
              out.shader_flags = g.shader_flags;
              out.is_delta = false;
              out.is_infinite = false;
              out.two_sided = g.two_sided;
              Bool use_mis = (g.shader_flags & shaders::shader_use_mis) != 0u;
              if (scene->has_shadow_links) {
                $if(uses_linked_shadows(*scene, g.obj_id)) {
                  use_mis = false;
                };
              }
              out.use_mis = use_mis;
              out.valid = !is_black(Le) & (pdf_solid > 0.0f);
            };
          };
        };
      }
    }
    $elif(sel.kind == static_cast<std::uint32_t>(Kind::analytic_light)) {
      if (scene->light_count > 0u) {
        const auto light = scene->light_buffer->read(sel.index);
        const Bool rcvr_ok =
            bidir_receiver_allows_light(*scene, light.source_object_index, receiver);
        const Bool bounce_ok =
            (receiver != nullptr)
                ? !lighting::select_reached_max_bounces(receiver->bounce, light.max_bounces)
                : Bool{true};
        $if(rcvr_ok & bounce_ok) {
        const UInt mat_shader_id = analytic_light_material_shader_id(light);
        const Float3 base_em = emission.factor(
            mat_shader_id, light_gpu_color(light), light_gpu_power(light));
        out.light_dist_idx = sel.emitter_id;
        out.shader_id = mat_shader_id;
        out.light_obj = light.source_object_index;
        out.light_prim = kAnalyticLightTag | sel.index;
        out.shadow_prim = light.source_object_index;
        out.shader_flags = light.source_shader_flags;
        const Bool linked_shadows =
            scene->has_shadow_links
                ? uses_linked_shadows(*scene, light.source_object_index)
                : Bool{false};
        const Float unif_sel = std::max(meta.light_selection_pdf, 0.0f);
        $if(light.type == static_cast<std::uint32_t>(LightType::area)) {
          const AreaLightSampling sampler;
          const auto fs = sampler.from_position(area_light_sample_input(light, ref_p, u_2d));
          $if(fs.valid & (fs.conditional_pdf > 0.0f)) {
            const Float cos_l = max(dot(fs.normal, -fs.direction), 1.0e-6f);
            const Float d2 = fs.distance * fs.distance;
            const Float shape_area = analytic_area_shape_area(light);
            const Bool zero_spread = light.area.tan_half_spread == 0.0f;
            const Bool use_mis =
                ((light.flags & light_flag_use_mis) != 0u) & !zero_spread & !linked_shadows;
            out.wi = fs.direction;
            out.light_p = fs.position;
            out.light_ng = fs.normal;
            out.Le = base_em * fs.evaluation_factor;
            out.dist = fs.distance;
            out.pdf_solid = sel_pdf * fs.conditional_pdf;
            out.pdf_pos = select(
                shift::area_pdf(out.pdf_solid, cos_l, d2),
                sel_pdf / shape_area,
                zero_spread);
            out.pdf_dir = select(cos_l * kInvPi, 1.0f, zero_spread);
            unif_pdf_solid = select(
                shift::solid_angle_pdf(unif_sel / shape_area, cos_l, d2),
                unif_sel * fs.conditional_pdf,
                zero_spread);
            out.is_delta = zero_spread;
            out.is_infinite = false;
            out.use_mis = use_mis;
            out.valid = !is_black(out.Le) & (out.pdf_solid > 0.0f);
          };
        }
        $elif((light.type == static_cast<std::uint32_t>(LightType::point)) |
              (light.type == static_cast<std::uint32_t>(LightType::spot))) {
          const Float radius = light_gpu_radius(light);
          const Bool sphere = (light.flags & light_flag_sphere) != 0u;
          const Bool norm_pow = (light.flags & light_flag_normalize) != 0u;
          const Bool is_spot = light.type == static_cast<std::uint32_t>(LightType::spot);
          $if(radius <= 0.0f) {
            const Float3 to_l = light_gpu_position(light) - ref_p;
            const Float d2 = dot(to_l, to_l);
            $if(d2 > 1.0e-12f) {
              const Float dist = sqrt(d2);
              const Float3 wi = to_l / dist;
              const Float eval_fac = select(
                  lighting::analytic::sampling::point_eval_factor(0.0f, norm_pow),
                  analytic_spot_eval_factor(light, -wi, &ref_p),
                  is_spot);
              out.wi = wi;
              out.light_p = light_gpu_position(light);
              out.light_ng = -wi;
              out.Le = base_em * (eval_fac / d2);
              out.dist = dist;
              out.pdf_solid = sel_pdf;
              out.pdf_pos = sel_pdf;
              out.pdf_dir = kInv4Pi;
              unif_pdf_solid = unif_sel;
              out.is_delta = true;
              out.is_infinite = false;
              out.use_mis = false;
              out.valid = !is_black(out.Le);
            };
          }
          $else {
            const Float3 fallback_n = safe_normalize(
                ref_p - light_gpu_position(light), make_float3(0.0f, 0.0f, 1.0f));
            lighting::analytic::sampling::FiniteLightSample fs{};
            fs.valid = false;
            $if(is_spot) {
              fs = lighting::analytic::sampling::sample_spot_light(
                  ref_p, fallback_n, Bool{true}, light_gpu_position(light),
                  radius, sphere, light_gpu_axis_x(light), light_gpu_axis_y(light),
                  light_gpu_axis_z(light), light_gpu_axis_scale(light),
                  light.spot, u_2d, norm_pow);
            }
            $else {
              fs = lighting::analytic::sampling::sample_point_light(
                  ref_p, fallback_n, Bool{true}, light_gpu_position(light),
                  radius, sphere, light_gpu_axis_x(light), light_gpu_axis_y(light),
                  light_gpu_axis_z(light), light_gpu_axis_scale(light),
                  u_2d, norm_pow);
            };
            $if(fs.valid & (fs.conditional_pdf > 0.0f)) {
              const Float cos_l = max(dot(fs.normal, -fs.direction), 1.0e-6f);
              const Float d2 = fs.distance * fs.distance;
              const Float shape_area = max(
                  select(kPi * radius * radius, 4.0f * kPi * radius * radius, sphere),
                  1.0e-20f);
              out.wi = fs.direction;
              out.light_p = fs.position;
              out.light_ng = fs.normal;
              out.Le = base_em * fs.evaluation_factor;
              out.dist = fs.distance;
              out.pdf_solid = sel_pdf * fs.conditional_pdf;
              out.pdf_pos = shift::area_pdf(out.pdf_solid, cos_l, d2);
              out.pdf_dir = cos_l * kInvPi;
              unif_pdf_solid = shift::solid_angle_pdf(unif_sel / shape_area, cos_l, d2);
              out.is_delta = false;
              out.is_infinite = false;
              out.use_mis = ((light.flags & light_flag_use_mis) != 0u) & !linked_shadows;
              out.valid = !is_black(out.Le);
            };
          };
        }
        $elif(light.type == cylinder_light::type) {
          const auto fs = cylinder_light::sample(light, ref_p, u_2d);
          $if(fs.valid & (fs.conditional_pdf > 0.0f)) {
            const Float cos_l = max(dot(fs.normal, -fs.direction), 1.0e-6f);
            const Float d2 = fs.distance * fs.distance;
            out.wi = fs.direction;
            out.light_p = fs.position;
            out.light_ng = fs.normal;
            out.Le = base_em * fs.evaluation_factor;
            out.dist = fs.distance;
            out.pdf_solid = sel_pdf * fs.conditional_pdf;
            out.pdf_pos = shift::area_pdf(out.pdf_solid, cos_l, d2);
            out.pdf_dir = cos_l * kInvPi;
            unif_pdf_solid = unif_sel * fs.conditional_pdf;
            out.is_delta = false;
            out.is_infinite = false;
            out.use_mis = ((light.flags & light_flag_use_mis) != 0u) & !linked_shadows;
            out.valid = !is_black(out.Le);
          };
        }
        $elif(light.type == static_cast<std::uint32_t>(LightType::distant)) {
          const auto cone = distant_cone_params(light);
          const auto ds = lighting::analytic::sampling::sample_distant_light(
              cone.axis_z, cone.angle, u_2d, (light.flags & light_flag_normalize) != 0u);
          const Float3 wi = select(cone.axis_z, ds.direction, cone.finite_cone);
          const Float cond_pdf = select(1.0f, ds.conditional_pdf, cone.finite_cone);
          const Float eval_factor = select(1.0f, ds.evaluation_factor, cone.finite_cone);
          out.wi = wi;
          out.light_p = ref_p + wi * (meta.scene_radius * 2.0f);
          out.light_ng = -wi;
          out.Le = base_em * eval_factor;
          out.dist = kInfDist;
          out.pdf_solid = sel_pdf * cond_pdf;
          out.pdf_pos = 1.0f / meta.world_area;
          out.pdf_dir = sel_pdf * cond_pdf;
          unif_pdf_solid = std::max(meta.light_selection_pdf, 0.0f) * cond_pdf;
          out.is_delta = !cone.use_mis;
          out.is_infinite = true;
          out.use_mis = cone.use_mis & !linked_shadows;
          out.valid = !is_black(out.Le) & (out.pdf_solid > 0.0f);
        };
        };
      }
    }
    $elif(sel.kind == static_cast<std::uint32_t>(Kind::environment)) {
      if (meta.has_background) {
        const UInt bg_obj = UInt{scene->source_background_object_index};
        const Bool rcvr_ok = bidir_receiver_allows_light(*scene, bg_obj, receiver);
        const Bool bounce_ok =
            (receiver != nullptr)
                ? !lighting::select_reached_max_bounces(
                      receiver->bounce, UInt{scene->world_max_bounces})
                : Bool{true};
        $if(rcvr_ok & bounce_ok) {
        Float3 wi = make_float3(0.0f, 0.0f, 1.0f);
        Float cond_pdf = 0.0f;
        if (meta.background_sampling != nullptr) {
          const auto env = make_environment_light_component();
          const auto prop = env->from_position(
              scene, *meta.background_sampling, ref_p, u_2d, 1.0f, params);
          wi = safe_normalize(prop.direction, make_float3(0.0f, 0.0f, 1.0f));
          cond_pdf = select(0.0f, prop.pdf, prop.valid);
        } else {
          wi = sample_uniform_sphere(u_2d);
          cond_pdf = kInv4Pi;
        }
        $if(cond_pdf > 0.0f) {
          const Float base_sel = std::max(meta.light_selection_pdf, 0.0f);
          out.wi = wi;
          out.light_p = ref_p + wi * (meta.scene_radius * 2.0f);
          out.light_ng = -wi;
          out.Le = bidir_eval_env_radiance(
              scene, meta, params, ref_p, wi,
              SurfaceHistory::emitter(), BackgroundEvaluation::light);
          out.dist = kInfDist;
          out.pdf_solid = sel_pdf * cond_pdf;
          out.pdf_pos = 1.0f / meta.world_area;
          out.pdf_dir = sel_pdf * cond_pdf;
          // Canonical position-independent MIS measure for ReSTIR spatial shifts
          // matches bidir_env_pdf_dir_infinite when portals make NEE position-dependent.
          unif_pdf_solid = (scene->background_portal_weight > 0.0f)
                               ? bidir_env_pdf_dir_infinite(scene, meta, params, wi, base_sel)
                               : (base_sel * cond_pdf);
          out.light_dist_idx = sel.emitter_id;
          out.light_obj = bg_obj;
          out.shadow_prim = bg_obj;
          out.shader_flags = UInt{scene->background_shader_flags};
          out.is_delta = false;
          out.is_infinite = true;
          const Bool linked_shadows =
              scene->has_shadow_links
                  ? uses_linked_shadows(*scene, bg_obj)
                  : Bool{false};
          out.use_mis = Bool{(scene->background_shader_flags & shaders::shader_use_mis) != 0u} &
                        !linked_shadows;
          out.valid = !is_black(out.Le) & (out.pdf_solid > 0.0f);
        };
        };
      }
    };
  };
  emission.resolve(out, [&] {
    return emission.evaluate(out.light_obj, out.light_prim, ref_p, out.wi,
                             select(out.dist, ray_maximum, out.is_infinite));
  });
  return out;
}

Var<BidirLightLiSample> bidir_light_sample_li(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ref_p,
    Float u_light,
    Float2 u_2d,
    Float *out_unif_pdf_solid,
    const BidirLightReceiverContext *receiver) noexcept {
  Float unif_pdf_solid = 0.0f;
  Var<LightDistributionGpu> sel{};
  sel.selection_pdf = 0.0f;
  sel.emitter_id = kInvalidId;
  if (meta.use_light_tree && meta.light_tree.has_value() &&
      receiver != nullptr) {
    $if(receiver->valid_origin) {
      sel = meta.light_tree->surface_sample(
          u_light, receiver->origin, receiver->shading_normal,
          0.0f, receiver->has_transmission);
    }
    $else {
      sel = sample_light_dist(scene, u_light);
    };
  } else {
    sel = sample_light_dist(scene, u_light);
  }
  auto res = bidir_light_sample_li_selected(
      scene, meta, params, ref_p, sel, u_2d, unif_pdf_solid, receiver);
  if (out_unif_pdf_solid != nullptr) {
    *out_unif_pdf_solid = unif_pdf_solid;
  }
  return res;
}

Float bidir_env_forward_pdf_dir(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ray_o,
    Float3 ray_dir,
    const BidirLightReceiverContext *receiver) noexcept {
  if (meta.has_env_in_dist == 0u) {
    return Float{0.0f};
  }
  Float sel_pdf = std::max(meta.light_selection_pdf, 0.0f);
  if (meta.use_light_tree && meta.light_tree.has_value() &&
      receiver != nullptr) {
    const UInt env_emitter_id =
        UInt{scene->emissive_triangle_count + scene->light_count};
    $if(receiver->valid_origin) {
      sel_pdf = eval_light_tree_surface_pdf(meta, env_emitter_id, receiver);
    };
  }
  const Float3 ref_p =
      (receiver != nullptr) ? select(ray_o, receiver->origin, receiver->valid_origin) : ray_o;
  return bidir_env_pdf_dir(scene, meta, params, ref_p, ray_dir, sel_pdf);
}

Float bidir_emissive_triangle_area_pdf(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    UInt inst_id,
    UInt local_prim_id,
    const BidirLightReceiverContext *receiver) noexcept {
  Float area_pdf = std::max(meta.triangle_area_pdf, 0.0f);
  if (meta.use_light_tree && meta.light_tree.has_value() &&
      receiver != nullptr && scene->emissive_triangle_count > 0u) {
    $if(receiver->valid_origin & (inst_id != kInvalidId) & (local_prim_id != kInvalidId)) {
      const UInt2 obj_prim = bidir_endpoint_object_prim(scene, inst_id, local_prim_id);
      const UInt emitter_id = meta.light_tree->triangle_emitter(obj_prim.x, obj_prim.y);
      $if(emitter_id < scene->emissive_triangle_count) {
        Float area = 0.0f;
        if (scene->emissive_triangle_geometry_buffer.has_value()) {
          const auto geom = (*scene->emissive_triangle_geometry_buffer)->read(emitter_id);
          area = as<float>(geom.p0_area.w);
        } else {
          area = read_emissive_tri_geom(scene, emitter_id).area;
        }
        $if(area > 1.0e-12f) {
          const Float sel_pdf = eval_light_tree_surface_pdf(meta, emitter_id, receiver);
          area_pdf = sel_pdf / area;
        }
        $else {
          area_pdf = 0.0f;
        };
      }
      $else {
        area_pdf = 0.0f;
      };
    };
  }
  return area_pdf;
}

Float bidir_env_pdf_dir(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ref_p,
    Float3 ray_dir,
    Float selection_pdf) noexcept {
  if (meta.has_env_in_dist == 0u) {
    return Float{0.0f};
  }
  const Float3 dir = safe_normalize(ray_dir, make_float3(0.0f, 0.0f, 1.0f));
  if (meta.background_sampling != nullptr) {
    const auto env = make_environment_light_component();
    return env->from_direction(
        scene, *meta.background_sampling, ref_p, dir, selection_pdf, params);
  }
  return selection_pdf * kInv4Pi;
}

Float bidir_env_pdf_dir_infinite(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ray_dir,
    Float selection_pdf) noexcept {
  if (meta.has_env_in_dist == 0u) {
    return Float{0.0f};
  }
  const Float3 dir = safe_normalize(ray_dir, make_float3(0.0f, 0.0f, 1.0f));
  if (meta.background_sampling != nullptr) {
    const auto &dist = *meta.background_sampling;
    if (scene->background_equal_area_frame) {
      return selection_pdf * lighting::background::equal_area_pdf(
                                 dist.conditional, dist.marginal,
                                 scene->background_map_width,
                                 *scene->background_equal_area_frame, dir);
    }
    return selection_pdf * lighting::background::pdf(
                               dist.conditional, dist.marginal,
                               scene->background_map_width,
                               scene->background_map_height,
                               scene->background_map_weight,
                               scene->background_guided_sun_weight,
                               params.background_guided_sun_axis,
                               scene->background_guided_sun_radius, dir);
  }
  return selection_pdf * kInv4Pi;
}

Var<BidirLightPdfPair> bidir_light_pdf_le(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirVertexGpu> &v_light,
    Float3 dir_out,
    const Float3 *ref_p,
    const BidirLightReceiverContext *receiver) noexcept {
  Var<BidirLightPdfPair> out{};
  out.pdf_pos = 0.0f;
  out.pdf_dir = 0.0f;
  if (scene->light_distribution_count == 0u) {
    return out;
  }
  const auto sel_pdf_for = [&](UInt emitter_id) -> Float {
    Float s = std::max(meta.light_selection_pdf, 0.0f);
    if (meta.use_light_tree && meta.light_tree.has_value() &&
        receiver != nullptr) {
      $if(receiver->valid_origin) {
        s = eval_light_tree_surface_pdf(meta, emitter_id, receiver);
      };
    }
    return s;
  };
  const Bool is_inf = has_flag(v_light, kFlagInfiniteLight);
  const Bool is_delta = has_flag(v_light, kFlagDelta);
  const Bool is_analytic = (v_light.prim_id != kInvalidId) & ((v_light.prim_id & kAnalyticLightTag) != 0u);
  $if(is_analytic) {
    if (scene->light_count > 0u) {
      const UInt lidx = min(v_light.prim_id & 0x7fffffffu, scene->light_count - 1u);
      const auto light = scene->light_buffer->read(lidx);
      const Float sel_pdf = sel_pdf_for(UInt{scene->emissive_triangle_count} + lidx);
      $if(light.type == static_cast<std::uint32_t>(LightType::area)) {
        const Float shape_area = analytic_area_shape_area(light);
        if (ref_p != nullptr) {
          const Float3 delta = v_light.p - *ref_p;
          const Float d2 = max(dot(delta, delta), 1.0e-12f);
          const Float dist = sqrt(d2);
          const Float3 wi = delta / dist;
          const AreaLightSampling sampler;
          const auto ev = sampler.from_intersection(
              area_light_sample_input(light, *ref_p, make_float2(0.0f)), wi, dist);
          const Float cos_l = max(dot(v_light.ng, dir_out), 1.0e-6f);
          out.pdf_pos = select(
              0.0f, shift::area_pdf(sel_pdf * ev.conditional_pdf, cos_l, d2),
              ev.valid & (ev.conditional_pdf > 0.0f));
          out.pdf_dir = select(
              max(0.0f, dot(v_light.ng, dir_out)) * kInvPi, 1.0f,
              light.area.tan_half_spread == 0.0f);
        } else {
          out.pdf_pos = sel_pdf / shape_area;
          out.pdf_dir = select(
              max(0.0f, dot(v_light.ng, dir_out)) * kInvPi, 1.0f,
              light.area.tan_half_spread == 0.0f);
        }
      }
      $elif((light.type == static_cast<std::uint32_t>(LightType::point)) |
            (light.type == static_cast<std::uint32_t>(LightType::spot))) {
        const Float radius = light_gpu_radius(light);
        const Bool sphere = (light.flags & light_flag_sphere) != 0u;
        const Bool is_spot = light.type == static_cast<std::uint32_t>(LightType::spot);
        $if(radius <= 0.0f) {
          out.pdf_pos = sel_pdf;
          out.pdf_dir = kInv4Pi;
        }
        $else {
          if (ref_p != nullptr) {
            namespace sampling = lighting::analytic::sampling;
            const Float3 delta = v_light.p - *ref_p;
            const Float d2 = max(dot(delta, delta), 1.0e-12f);
            const Float cos_l = max(dot(v_light.ng, dir_out), 1.0e-6f);
            Float cond_pdf = 0.0f;
            $if(sphere) {
              const Float3 center_offset = *ref_p - light_gpu_position(light);
              const Float center_d2 = dot(center_offset, center_offset);
              const Float r2 = radius * radius;
              const Float sphere_cap = core::sampling::sin_squared_to_one_minus_cosine(
                  r2 / max(center_d2, 1.0e-30f));
              const Float spot_cap = 1.0f - light.spot.cos_half_larger_spread;
              const Float out_cap = select(sphere_cap, min(sphere_cap, spot_cap), is_spot);
              cond_pdf = sampling::sphere_light_pdf(
                  center_d2, r2, dir_out, -dir_out, Bool{true}, out_cap);
            }
            $else {
              const Float3 light_n = sampling::safe_normalize(
                  *ref_p - light_gpu_position(light), dir_out);
              const Float lc = dot(light_n, dir_out);
              cond_pdf = sampling::point_disk_pdf(d2, lc, radius);
            };
            out.pdf_pos = shift::area_pdf(sel_pdf * cond_pdf, cos_l, d2);
            out.pdf_dir = cos_l * kInvPi;
          } else {
            out.pdf_pos = select(
                0.0f, sel_pdf / max(4.0f * kPi * radius * radius, 1.0e-20f), sphere);
            out.pdf_dir = select(
                0.0f, max(0.0f, dot(v_light.ng, dir_out)) * kInvPi, sphere);
          }
        };
      }
      $elif(light.type == cylinder_light::type) {
        const Float3 local = cylinder_light::frame(light).map(
            v_light.p - light_gpu_position(light));
        const Float2 yz = local.yz();
        const Float yz_len = length(yz);
        const Float2 circle = select(
            make_float2(1.0f, 0.0f), yz / max(yz_len, 1.0e-20f), yz_len > 1.0e-20f);
        const Float jac = cylinder_surface_jacobian(light, circle);
        out.pdf_pos = sel_pdf / jac;
        out.pdf_dir = max(0.0f, dot(v_light.ng, dir_out)) * kInvPi;
      }
      $elif(light.type == static_cast<std::uint32_t>(LightType::distant)) {
        const auto cone = distant_cone_params(light);
        const Float3 ray_d = -safe_normalize(dir_out, -cone.axis_z);
        const Bool ok = distant_ray_in_cone(cone, ray_d);
        out.pdf_pos = 1.0f / meta.world_area;
        out.pdf_dir = select(0.0f, sel_pdf * cone.cond_pdf, ok);
      };
    }
  }
  $elif(is_inf) {
    out.pdf_pos = 1.0f / meta.world_area;
    $if(is_delta) {
      out.pdf_dir = std::max(meta.light_selection_pdf, 0.0f);
    }
    $else {
      const Float3 sky_dir = -dir_out;
      const Float sel_pdf = sel_pdf_for(
          UInt{scene->emissive_triangle_count + scene->light_count});
      out.pdf_dir = (ref_p != nullptr)
                        ? bidir_env_pdf_dir(scene, meta, params, *ref_p, sky_dir, sel_pdf)
                        : bidir_env_pdf_dir_infinite(scene, meta, params, sky_dir, sel_pdf);
    };
  }
  $elif(is_delta) {
    out.pdf_pos = std::max(meta.light_selection_pdf, 0.0f);
    out.pdf_dir = kInv4Pi;
  }
  $else {
    // Emissive triangle: use flat area PDF stored on scene, or LightTree PDF when active.
    const Bool two_sided = has_flag(v_light, kFlagTwoSidedLight);
    const Float cos_l = select(max(0.0f, dot(v_light.ng, dir_out)),
                               abs(dot(v_light.ng, dir_out)),
                               two_sided);
    out.pdf_pos = select(
        std::max(meta.light_selection_pdf, 0.0f),
        bidir_emissive_triangle_area_pdf(scene, meta, v_light.inst_id, v_light.prim_id, receiver),
        v_light.prim_id != kInvalidId);
    out.pdf_dir = select(1.0f, 0.5f, two_sided) * cos_l * kInvPi;
  };
  return out;
}

Float3 bidir_eval_area_emission(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &,
    UInt packed_shader_id,
    Float3 ng,
    Float3 dir_out,
    Bool two_sided) noexcept {
  const Bool facing = two_sided | (dot(ng, dir_out) > 0.0f);
  Float3 res = make_float3(0.0f);
  $if(facing) {
    res = bidir_eval_light_emission(*scene, packed_shader_id, make_float3(1.0f), 1.0f);
  };
  return res;
}

Float3 bidir_eval_env_radiance(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 origin,
    Float3 ray_dir,
    SurfaceHistory history,
    BackgroundEvaluation evaluation,
    const BidirLightReceiverContext *receiver,
    Float ray_dD,
    std::optional<UInt> lcg_state) noexcept {
  if (!meta.has_background) {
    return make_float3(0.0f);
  }
  const bool forward = evaluation == BackgroundEvaluation::forward;
  if (forward && (scene->world_visibility_mask & scene::all_ray_visibility) == 0u) {
    return make_float3(0.0f);
  }
  auto state = history.shader_state();
  Bool world_visible = true;
  Float contrib = 1.0f;
  if (forward) {
    world_visible =
        ((UInt{scene->world_visibility_mask} & history.traversal_visibility()) != 0u) &
        bidir_forward_emission_visible(
            *scene, UInt{scene->background_shader_flags},
            UInt{scene->source_background_object_index},
            state.visibility, state.flag, receiver);
    contrib = bidir_apply_forward_light_contribution(
        *scene, UInt{scene->source_background_object_index},
        state.visibility, state.flag);
    state.flag |= path_flag::emission;
  } else {
    state.visibility = 0u;
    state.flag = UInt{path_flag::emission};
  }
  if (scene->environment_emission_is_constant) {
    Float3 constant_em =
        max(constant_environment_emission(*scene, params.background), make_float3(0.0f));
    if (forward) {
      constant_em *= contrib;
    }
    return select(make_float3(0.0f), constant_em, world_visible);
  }

  const Float3 dir = safe_normalize(ray_dir, make_float3(0.0f, 0.0f, 1.0f));
  const UInt eval_lcg = lcg_state.value_or(params.seed ^ 0xb4bc3953u);
  Float3 radiance = make_float3(0.0f);
  $if(world_visible) {
    radiance = evaluate_domain_with_vt_retry(
        scene, PathShaderDomain::background, [&](UInt *vt_miss) {
          return evaluate_environment_emission(
              scene, params, origin, dir, ray_dD, kBidirDefaultRayTime, state,
              eval_lcg, evaluation, vt_miss);
        });
    if (forward) {
      radiance *= contrib;
    }
  };
  return radiance;
}

Float3 bidir_eval_finite_vertex_emission(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    UInt prim_id,
    UInt shader_id,
    Float3 ng,
    Float3 dir_out,
    Bool two_sided,
    const Float3 *ref_origin) noexcept {
  Float3 Le = make_float3(0.0f);
  const Bool is_analytic = (prim_id != kInvalidId) & ((prim_id & kAnalyticLightTag) != 0u);
  $if(is_analytic) {
    if (scene->light_count > 0u) {
      const UInt lidx = min(prim_id & 0x7fffffffu, scene->light_count - 1u);
      const auto light = scene->light_buffer->read(lidx);
      const Float3 base_em = bidir_eval_light_emission(
          *scene, analytic_light_material_shader_id(light),
          light_gpu_color(light), light_gpu_power(light));
      $if(light.type == static_cast<std::uint32_t>(LightType::area)) {
        $if(dot(ng, dir_out) > 0.0f) {
          Le = base_em * analytic_area_eval_factor(light, -dir_out, ng);
        };
      }
      $elif((light.type == static_cast<std::uint32_t>(LightType::point)) |
            (light.type == static_cast<std::uint32_t>(LightType::spot))) {
        const Float radius = light_gpu_radius(light);
        const Bool norm_pow = (light.flags & light_flag_normalize) != 0u;
        const Bool is_spot = light.type == static_cast<std::uint32_t>(LightType::spot);
        $if((radius <= 0.0f) | (dot(ng, dir_out) > 0.0f)) {
          const Float eval_fac = select(
              lighting::analytic::sampling::point_eval_factor(radius, norm_pow),
              analytic_spot_eval_factor(light, dir_out, ref_origin),
              is_spot);
          Le = base_em * eval_fac;
        };
      }
      $elif(light.type == cylinder_light::type) {
        $if(dot(ng, dir_out) > 0.0f) {
          Le = base_em * kInvPi;
        };
      }
      $elif(light.type == static_cast<std::uint32_t>(LightType::distant)) {
        const auto cone = distant_cone_params(light);
        const Float3 ray_d = -safe_normalize(dir_out, -cone.axis_z);
        $if(distant_ray_in_cone(cone, ray_d)) {
          Le = base_em * cone.eval_factor;
        };
      };
    }
  }
  $elif(shader_id != kInvalidId) {
    Le = bidir_eval_area_emission(scene, meta, shader_id, ng, dir_out, two_sided);
  };
  return Le;
}

Float3 bidir_eval_vertex_emission(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    UInt prim_id,
    UInt shader_id,
    Float3 ref_origin,
    Float3 ng,
    Float3 dir_out,
    Bool is_infinite,
    Bool two_sided) noexcept {
  const Bool is_analytic = (prim_id != kInvalidId) & ((prim_id & kAnalyticLightTag) != 0u);
  Float3 Le = make_float3(0.0f);
  $if(is_infinite & !is_analytic) {
    Le = bidir_eval_env_radiance(
        scene, meta, params, ref_origin, -dir_out,
        SurfaceHistory::emitter(), BackgroundEvaluation::light);
  }
  $else {
    Le = bidir_eval_finite_vertex_emission(
        scene, meta, prim_id, shader_id, ng, dir_out, two_sided, &ref_origin);
    if (meta.needs_light_graph && scene->light_count > 0u) {
      $if(is_analytic & !is_black(Le)) {
        const UInt lidx = min(prim_id & 0x7fffffffu, scene->light_count - 1u);
        const auto light = scene->light_buffer->read(lidx);
        const UInt mat_shader_id = analytic_light_material_shader_id(light);
        Float3 dummy = make_float3(1.0f);
        $if((mat_shader_id != kInvalidId) &
            !lookup_constant_emission(*scene, mat_shader_id, dummy)) {
          const SampleEmission emission{scene, meta, params};
          const Float dist = select(
              max(length(ref_origin - light_gpu_position(light)), 1.0e-4f),
              ray_maximum, is_infinite);
          Le *= emission.evaluate(
              light.source_object_index, prim_id, ref_origin, -dir_out, dist);
        };
      };
    }
  };
  return Le;
}

Float bidir_analytic_light_canonical_area_pdf(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    UInt light_idx,
    Float3,
    Float3 hit_p,
    Float3) noexcept {
  Float pdf_area = 0.0f;
  if (scene->light_count == 0u || scene->light_distribution_count == 0u) {
    return pdf_area;
  }
  const UInt lidx = min(light_idx, scene->light_count - 1u);
  const auto light = scene->light_buffer->read(lidx);
  const Float unif_sel = std::max(meta.light_selection_pdf, 0.0f);
  $if(light.type == static_cast<std::uint32_t>(LightType::area)) {
    pdf_area = unif_sel / analytic_area_shape_area(light);
  }
  $elif((light.type == static_cast<std::uint32_t>(LightType::point)) |
        (light.type == static_cast<std::uint32_t>(LightType::spot))) {
    const Float r = light_gpu_radius(light);
    const Bool sphere = (light.flags & light_flag_sphere) != 0u;
    const Float area = select(
        1.0f, select(kPi * r * r, 4.0f * kPi * r * r, sphere), r > 0.0f);
    pdf_area = unif_sel / max(area, 1.0e-20f);
  }
  $elif(light.type == cylinder_light::type) {
    const Float3 local = cylinder_light::frame(light).map(
        hit_p - light_gpu_position(light));
    const Float2 yz = local.yz();
    const Float yz_len = length(yz);
    const Float2 circle = select(
        make_float2(1.0f, 0.0f), yz / max(yz_len, 1.0e-20f), yz_len > 1.0e-20f);
    pdf_area = unif_sel / cylinder_surface_jacobian(light, circle);
  };
  return pdf_area;
}

Bool bidir_analytic_light_is_constant_emission(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    UInt light_idx) noexcept {
  if (!meta.needs_light_graph || scene->light_count == 0u) {
    return Bool{true};
  }
  const UInt lidx = min(light_idx, scene->light_count - 1u);
  const auto light = scene->light_buffer->read(lidx);
  return (light.flags & light_flag_constant_emission) != 0u;
}

Var<BidirAnalyticAreaHit> bidir_intersect_analytic_area_light(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ray_o,
    Float3 ray_d,
    Float max_t,
    const SurfaceHistory &history,
    Bool prev_had_transmission,
    const BidirLightReceiverContext *receiver) noexcept {
  Var<BidirAnalyticAreaHit> out{};
  out.light_idx = kInvalidId;
  out.shader_id = kInvalidId;
  out.t = max_t;
  out.use_mis = true;
  out.valid = false;
  if (scene->intersectable_light_count == 0u ||
      !scene->intersectable_light_bounds ||
      !scene->intersectable_light_indices) {
    return out;
  }

  Float best_t = max_t;
  Float best_cond_pdf = 0.0f;
  Float best_eval_factor = 0.0f;
  Bool best_terminates = false;
  Bool best_use_mis = true;
  Bool best_eval_ok = false;
  Bool found = false;

  const Float inv_dir_len_sq = 1.0f / max(dot(ray_d, ray_d), 1.0e-30f);
  UInt ci = 0u;
  $while(ci < scene->intersectable_light_count) {
    const Float4 bound = scene->intersectable_light_bounds->read(ci);
    const Float3 oc = bound.xyz() - ray_o;
    const Float t_proj = dot(oc, ray_d) * inv_dir_len_sq;
    const Float t_clamped = min(max(t_proj, 1.0e-4f), best_t);
    const Float3 diff = oc - ray_d * t_clamped;
    $if(dot(diff, diff) <= bound.w) {
      const UInt light_idx = scene->intersectable_light_indices->read(ci);
      const auto light = scene->light_buffer->read(light_idx);
      const auto cand = eval_analytic_intersection(
          scene, light, ray_o, ray_d, 1.0e-4f, best_t,
          history, prev_had_transmission, receiver);
      const Bool take_emit = (cand.evaluation_factor > 0.0f) & cand.shader_visible;
      $if(cand.valid & (cand.opaque_camera | take_emit)) {
        best_t = cand.t;
        best_cond_pdf = cand.conditional_pdf;
        best_eval_factor = cand.evaluation_factor;
        best_terminates = cand.opaque_camera;
        best_use_mis = cand.use_mis;
        best_eval_ok = take_emit;
        out.hit_p = cand.position;
        out.ng = cand.normal;
        out.t = cand.t;
        out.light_idx = light_idx;
        out.shader_id = analytic_light_material_shader_id(light);
        found = true;
      };
    };
    ci += 1u;
  };

  $if(found) {
    Float3 Le = make_float3(0.0f);
    $if(best_eval_ok) {
      const auto light = scene->light_buffer->read(out.light_idx);
      const auto hs = history.shader_state();
      SampleEmission emission{scene, meta, params};
      Le = emission.factor(analytic_light_material_shader_id(light), light_gpu_color(light),
                           light_gpu_power(light)) * best_eval_factor;
      if (meta.needs_light_graph) {
        $if(emission.deferred) {
          Le *= emission.evaluate(
              light.source_object_index, kAnalyticLightTag | out.light_idx,
              ray_o, ray_d, best_t);
        };
      }
      Le *= bidir_apply_forward_light_contribution(
          *scene, light.source_object_index, hs.visibility, hs.flag);
    };
    const Bool non_black = !is_black(Le);
    $if(best_terminates | non_black) {
      Float sel_pdf = std::max(meta.light_selection_pdf, 0.0f);
      if (meta.use_light_tree && meta.light_tree.has_value() && receiver != nullptr) {
        $if(receiver->valid_origin & best_use_mis) {
          sel_pdf = meta.light_tree->surface_pdf(
              scene->emissive_triangle_count + out.light_idx,
              receiver->origin, receiver->shading_normal, 0.0f, receiver->has_transmission);
        };
      }
      const Float cos_l = max(abs(dot(out.ng, -ray_d)), 1.0e-6f);
      out.Le = Le;
      out.pdf_solid = sel_pdf * best_cond_pdf;
      out.pdf_pos = shift::area_pdf(out.pdf_solid, cos_l, out.t * out.t);
      out.terminates_ray = best_terminates;
      out.use_mis = best_use_mis;
      out.valid = true;
    };
  };
  return out;
}

Var<BidirForwardAnalyticAccum> bidir_accumulate_forward_analytic_lights(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ray_o,
    Float3 ray_d,
    Float max_t,
    const SurfaceHistory &history,
    Bool prev_had_transmission,
    const BidirLightReceiverContext *receiver) noexcept {
  Var<BidirForwardAnalyticAccum> out{};
  out.radiance = make_float3(0.0f);
  out.opaque_t = max_t;
  out.terminated = false;
  if (!meta.has_forward_analytic_lights ||
      scene->intersectable_light_count == 0u ||
      !scene->intersectable_light_bounds ||
      !scene->intersectable_light_indices) {
    return out;
  }

  const UInt ray_vis = history.traversal_visibility();
  const UInt camera_bit = UInt{scene::visibility_bit(scene::RayVisibility::camera)};
  const Bool camera_path = (ray_vis & camera_bit) != 0u;
  const Float inv_dir_len_sq = 1.0f / max(dot(ray_d, ray_d), 1.0e-30f);

  UInt opaque_ci = kInvalidId;
  UInt opaque_light_idx = kInvalidId;
  Float opaque_eval_factor = 0.0f;
  Bool opaque_shader_vis = false;
  if (meta.has_camera_opaque_analytic_lights) {
    $if(camera_path) {
      UInt ci = 0u;
      $while(ci < scene->intersectable_light_count) {
        const Float4 bound = scene->intersectable_light_bounds->read(ci);
        const Float3 oc = bound.xyz() - ray_o;
        const Float t_proj = dot(oc, ray_d) * inv_dir_len_sq;
        const Float t_clamped = min(max(t_proj, 1.0e-4f), out.opaque_t);
        const Float3 diff = oc - ray_d * t_clamped;
        $if(dot(diff, diff) <= bound.w) {
          const UInt light_idx = scene->intersectable_light_indices->read(ci);
          const auto light = scene->light_buffer->read(light_idx);
          $if((light.flags & light_flag_opaque_to_camera) != 0u) {
            const auto cand = eval_analytic_intersection(
                scene, light, ray_o, ray_d, 1.0e-4f, out.opaque_t,
                history, prev_had_transmission, receiver);
            $if(cand.valid & (cand.t < out.opaque_t)) {
              out.opaque_t = cand.t;
              out.terminated = true;
              opaque_ci = ci;
              opaque_light_idx = light_idx;
              opaque_eval_factor = cand.evaluation_factor;
              opaque_shader_vis = cand.shader_visible;
            };
          };
        };
        ci += 1u;
      };
    };
  }

  const auto accum_hit = [&](UInt light_idx, const Var<LightGpu> &light,
                             Float hit_t, Float eval_factor) {
    const auto hs = history.shader_state();
    SampleEmission emission{scene, meta, params};
    Float3 Le = emission.factor(analytic_light_material_shader_id(light),
                                light_gpu_color(light),
                                light_gpu_power(light)) * eval_factor;
    if (meta.needs_light_graph) {
      $if(emission.deferred) {
        Le *= emission.evaluate(
            light.source_object_index, kAnalyticLightTag | light_idx,
            ray_o, ray_d, hit_t);
      };
    }
    Le *= bidir_apply_forward_light_contribution(
        *scene, light.source_object_index, hs.visibility, hs.flag);
    $if(!is_black(Le)) {
      out.radiance += Le;
    };
  };

  UInt ci = 0u;
  $while(ci < scene->intersectable_light_count) {
    const Float4 bound = scene->intersectable_light_bounds->read(ci);
    const Float3 oc = bound.xyz() - ray_o;
    const Float t_proj = dot(oc, ray_d) * inv_dir_len_sq;
    const Float t_clamped = min(max(t_proj, 1.0e-4f), out.opaque_t);
    const Float3 diff = oc - ray_d * t_clamped;
    $if(dot(diff, diff) <= bound.w) {
      const UInt light_idx = scene->intersectable_light_indices->read(ci);
      const auto light = scene->light_buffer->read(light_idx);
      const Bool is_opaque = camera_path & ((light.flags & light_flag_opaque_to_camera) != 0u);
      $if(!is_opaque) {
        const auto cand = eval_analytic_intersection(
            scene, light, ray_o, ray_d, 1.0e-4f, out.opaque_t,
            history, prev_had_transmission, receiver);
        $if(cand.valid & (cand.evaluation_factor > 0.0f) & cand.shader_visible) {
          accum_hit(light_idx, light, cand.t, cand.evaluation_factor);
        };
      };
    };
    ci += 1u;
  };

  $if(out.terminated & (opaque_eval_factor > 0.0f) & opaque_shader_vis) {
    const auto light = scene->light_buffer->read(opaque_light_idx);
    accum_hit(opaque_light_idx, light, out.opaque_t, opaque_eval_factor);
  };
  return out;
}

Bool bidir_analytic_light_occludes_camera(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    Float3 ray_o,
    Float3 ray_d,
    Float max_t,
    const SurfaceHistory &history) noexcept {
  Bool blocked = false;
  if (!meta.has_camera_opaque_analytic_lights ||
      scene->intersectable_light_count == 0u ||
      !scene->intersectable_light_bounds ||
      !scene->intersectable_light_indices) {
    return blocked;
  }
  const UInt ray_vis = history.traversal_visibility();
  const UInt camera_bit = UInt{scene::visibility_bit(scene::RayVisibility::camera)};
  $if((ray_vis & camera_bit) != 0u) {
    const Float inv_dir_len_sq = 1.0f / max(dot(ray_d, ray_d), 1.0e-30f);
    UInt ci = 0u;
    $while(ci < scene->intersectable_light_count) {
      const Float4 bound = scene->intersectable_light_bounds->read(ci);
      const Float3 oc = bound.xyz() - ray_o;
      const Float t_proj = dot(oc, ray_d) * inv_dir_len_sq;
      const Float t_clamped = min(max(t_proj, 1.0e-4f), max_t);
      const Float3 diff = oc - ray_d * t_clamped;
      $if(dot(diff, diff) <= bound.w) {
        const UInt light_idx = scene->intersectable_light_indices->read(ci);
        const auto light = scene->light_buffer->read(light_idx);
        $if((light.flags & light_flag_opaque_to_camera) != 0u) {
          const auto cand = eval_analytic_intersection(
              scene, light, ray_o, ray_d, 1.0e-4f, max_t, history, Bool{false});
          $if(cand.valid) {
            blocked = true;
            $break;
          };
        };
      };
      ci += 1u;
    };
  };
  return blocked;
}

Var<BidirDistantLightHit> bidir_intersect_distant_light(
    const std::shared_ptr<SceneData> &scene, const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params, Float3 ray_o, Float3 ray_d,
    const SurfaceHistory &history, const BidirLightReceiverContext *receiver) noexcept {
  Var<BidirDistantLightHit> out{};
  out.light_idx = kInvalidId;
  out.shader_id = kInvalidId;
  if (scene->light_count == 0u ||
      (scene->light_type_mask & (1u << static_cast<std::uint32_t>(LightType::distant))) == 0u) {
    return out;
  }
  const UInt ray_vis = history.traversal_visibility();
  const auto hs = history.shader_state();
  $if((ray_vis & scene::visibility_bit(scene::RayVisibility::camera)) == 0u) {
    const Float3 n_dir = safe_normalize(ray_d, make_float3(0.0f, 0.0f, 1.0f));
    UInt i = 0u;
    $while(i < scene->light_count) {
      const auto light = scene->light_buffer->read(i);
      $if((light.type == static_cast<std::uint32_t>(LightType::distant)) &
          ((light.flags & light_flag_use_mis) != 0u) & ((light.visibility_mask & ray_vis) != 0u) &
          light_shader_visible(light.source_shader_flags, hs.visibility, hs.flag) &
          bidir_receiver_allows_light(*scene, light.source_object_index, receiver) &
          !bidir_competing_non_delta_suppressed(*scene, light.source_object_index, hs.visibility, hs.flag)) {
        const auto cone = distant_cone_params(light);
        $if(cone.use_mis & distant_ray_in_cone(cone, n_dir)) {
          const UInt mat_shader_id = analytic_light_material_shader_id(light);
          SampleEmission emission{scene, meta, params};
          Float3 Le = emission.factor(mat_shader_id, light_gpu_color(light), light_gpu_power(light)) * cone.eval_factor;
          if (meta.needs_light_graph) {
            $if(emission.deferred) {
              Le *= emission.evaluate(light.source_object_index, kAnalyticLightTag | i, ray_o, n_dir, ray_maximum);
            };
          }
          Le *= bidir_apply_forward_light_contribution(*scene, light.source_object_index, hs.visibility, hs.flag);
          $if(!is_black(Le)) {
            const Bool linked_shadows =
                scene->has_shadow_links ? uses_linked_shadows(*scene, light.source_object_index) : Bool{false};
            Float sel_pdf = eval_light_tree_surface_pdf(meta, scene->emissive_triangle_count + i, receiver);
            const Float flat_sel = std::max(meta.light_selection_pdf, 0.0f);
            $if(!Bool{meta.use_light_tree} | (receiver == nullptr) | (sel_pdf <= 0.0f)) {
              if (!meta.use_light_tree || !meta.light_tree.has_value()) { sel_pdf = flat_sel; }
            };
            if (meta.use_light_tree && meta.light_tree.has_value() && receiver != nullptr) {
              $if(!receiver->valid_origin) { sel_pdf = flat_sel; };
            }
            out.Le += Le;
            $if(!linked_shadows) {
              out.pdf_dir += sel_pdf * cone.cond_pdf;
              out.unif_pdf_dir += flat_sel * cone.cond_pdf;
              out.use_mis = true;
            };
            out.light_idx = i;
            out.shader_id = mat_shader_id;
            out.valid = true;
          };
        };
      };
      i += 1u;
    };
  };
  return out;
}

} // namespace psycles::render::detail::bidir
