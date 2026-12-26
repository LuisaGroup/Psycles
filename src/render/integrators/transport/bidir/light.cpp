#include "light.h"
#include "residency.h"
#include "../shift/measure.h"

#include "../../../shaders/context/evaluation.h"
#include "../lighting/area.h"
#include "../../../shaders/context/emission.h"
#include "../../../shaders/context/kernel_globals.h"
#include "../../../schedule/coro/residency.h"
#include "../../../world/lights/environment.h"
#include "../direct/emission.h"
#include "../events/environment_light.h"
#include "../lighting/distribution.h"

#include <psycles/compiler/svm/types.h>
#include <psycles/render/integrators/transport/lighting/analytic_sampling.h>
#include <psycles/render/integrators/transport/lighting/background_sampling.h>
#include <psycles/render/integrators/transport/lighting/limits.h>
#include <psycles/render/shaders/context/shader.h>
#include <psycles/render/world/lights/distribution.h>

#include <algorithm>
#include <cmath>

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
  // Conservative scene bounding sphere for infinite/distant lights.
  float radius = 20.0f;
  luisa::float3 center{0.0f, 0.0f, 0.0f};
  if (scene.volume_metadata.objects.size() > 0u) {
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
  out.light_dist_idx = kInvalidId;
  out.light_obj = kInvalidId;
  out.light_prim = kInvalidId;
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
            out.is_delta = false;
            out.is_infinite = false;
            out.two_sided = g.two_sided;
            out.valid = !is_black(Le) & (out.pdf_pos > 0.0f) & (out.pdf_dir > 0.0f);
          };
        };
      }
    }
    // 2. Analytic light
    $elif(sel.kind == static_cast<std::uint32_t>(Kind::analytic_light)) {
      if (scene->light_count > 0u) {
        const auto light = scene->light_buffer->read(sel.index);
        const Float3 base_em = emission.factor(
            light.packed_shader_id, light_gpu_color(light), light_gpu_power(light));
        out.light_dist_idx = sel.emitter_id;
        out.shader_id = light.packed_shader_id;
        out.light_obj = light.source_object_index;
        out.light_prim = kAnalyticLightTag | sel.index;
        $if(light.type == static_cast<std::uint32_t>(LightType::area)) {
          const Float3 ax = light_gpu_axis_x(light) * light_gpu_size_u(light);
          const Float3 ay = light_gpu_axis_y(light) * light_gpu_size_v(light);
          const Float area = max(length(cross(ax, ay)), 1.0e-12f);
          const Float3 n_emit = -safe_normalize(light_gpu_axis_z(light), make_float3(0.0f, 0.0f, 1.0f));
          const Float3 p = light_gpu_position(light) + (u_pos.x - 0.5f) * ax + (u_pos.y - 0.5f) * ay;
          Float3 s_tan = make_float3(1.0f, 0.0f, 0.0f);
          Float3 t_tan = make_float3(0.0f, 1.0f, 0.0f);
          build_onb(n_emit, s_tan, t_tan);
          const Float3 d_local = sample_cosine_hemisphere(u_dir);
          $if(d_local.z > 1.0e-6f) {
            const Float norm_factor = kInvPi * select(1.0f, 1.0f / area, (light.flags & light_flag_normalize) != 0u);
            out.origin = p;
            out.ng = n_emit;
            out.dir = normalize(s_tan * d_local.x + t_tan * d_local.y + n_emit * d_local.z);
            out.Le = base_em * norm_factor;
            out.pdf_pos = sel_pdf / area;
            out.pdf_dir = d_local.z * kInvPi;
            out.is_delta = false;
            out.is_infinite = false;
            out.two_sided = false;
            out.valid = !is_black(out.Le);
          };
        }
        $elif(light.type == static_cast<std::uint32_t>(LightType::point)) {
          const Float3 dir = normalize(sample_uniform_sphere(u_dir));
          out.origin = light_gpu_position(light);
          out.dir = dir;
          out.ng = dir;
          out.Le = base_em * kInv4Pi;
          out.pdf_pos = sel_pdf;
          out.pdf_dir = kInv4Pi;
          out.is_delta = true;
          out.is_infinite = false;
          out.valid = !is_black(out.Le);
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
          out.is_delta = false;
          out.is_infinite = true;
          out.valid = !is_black(out.Le) & (out.pdf_dir > 0.0f);
        };
      }
    };
  };
  // An emitted ray starts at its light sample. The lookup direction is
  // toward the emitter, opposite to the propagation direction.
  emission.resolve(out, [&] {
    return emission.evaluate(out.light_obj, out.light_prim, out.origin, -out.dir,
                             select(0.0f, ray_maximum, out.is_infinite));
  });
  return out;
}

Var<BidirLightLiSample> bidir_light_sample_li_selected(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ref_p,
    const Var<LightDistributionGpu> &sel,
    Float2 u_2d,
    Float &unif_pdf_solid) noexcept {
  Var<BidirLightLiSample> out{};
  out.valid = false;
  out.light_dist_idx = kInvalidId;
  out.light_obj = kInvalidId;
  out.light_prim = kInvalidId;
  out.shadow_inst = kInvalidId;
  out.shadow_prim = kInvalidId;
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
        $if(g.area > 1.0e-12f) {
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
              out.is_delta = false;
              out.is_infinite = false;
              out.two_sided = g.two_sided;
              out.valid = !is_black(Le) & (pdf_solid > 0.0f);
            };
          };
        };
      }
    }
    $elif(sel.kind == static_cast<std::uint32_t>(Kind::analytic_light)) {
      if (scene->light_count > 0u) {
        const auto light = scene->light_buffer->read(sel.index);
        const Float3 base_em = emission.factor(
            light.packed_shader_id, light_gpu_color(light), light_gpu_power(light));
        out.light_dist_idx = sel.emitter_id;
        out.shader_id = light.packed_shader_id;
        out.light_obj = light.source_object_index;
        out.light_prim = kAnalyticLightTag | sel.index;
        $if(light.type == static_cast<std::uint32_t>(LightType::area)) {
          const Float3 ax = light_gpu_axis_x(light) * light_gpu_size_u(light);
          const Float3 ay = light_gpu_axis_y(light) * light_gpu_size_v(light);
          const Float area = max(length(cross(ax, ay)), 1.0e-12f);
          const Float3 ng = -safe_normalize(light_gpu_axis_z(light), make_float3(0.0f, 0.0f, 1.0f));
          const Float3 lp = light_gpu_position(light) + (u_2d.x - 0.5f) * ax + (u_2d.y - 0.5f) * ay;
          const Float3 to_l = lp - ref_p;
          const Float d2 = dot(to_l, to_l);
          $if(d2 > 1.0e-12f) {
            const Float dist = sqrt(d2);
            const Float3 wi = to_l / dist;
            const Float cos_l = dot(ng, -wi);
            $if(cos_l > 1.0e-6f) {
              const Float norm_factor = kInvPi * select(1.0f, 1.0f / area, (light.flags & light_flag_normalize) != 0u);
              const Float pdf_pos = sel_pdf / area;
              out.wi = wi;
              out.light_p = lp;
              out.light_ng = ng;
              out.Le = base_em * norm_factor;
              out.dist = dist;
              out.pdf_solid = shift::solid_angle_pdf(pdf_pos, cos_l, d2);
              out.pdf_pos = pdf_pos;
              out.pdf_dir = cos_l * kInvPi;
              unif_pdf_solid = shift::solid_angle_pdf((meta.light_selection_pdf / area), cos_l, d2);
              out.is_delta = false;
              out.is_infinite = false;
              out.valid = !is_black(out.Le);
            };
          };
        }
        $elif(light.type == static_cast<std::uint32_t>(LightType::point)) {
          const Float3 to_l = light_gpu_position(light) - ref_p;
          const Float d2 = dot(to_l, to_l);
          $if(d2 > 1.0e-12f) {
            const Float dist = sqrt(d2);
            out.wi = to_l / dist;
            out.light_p = light_gpu_position(light);
            out.light_ng = -out.wi;
            out.Le = base_em * (kInv4Pi / d2);
            out.dist = dist;
            out.pdf_solid = sel_pdf;
            out.pdf_pos = sel_pdf;
            out.pdf_dir = kInv4Pi;
            unif_pdf_solid = sel_pdf;
            out.is_delta = true;
            out.is_infinite = false;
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
          out.valid = !is_black(out.Le) & (out.pdf_solid > 0.0f);
        };
      }
    }
    $elif(sel.kind == static_cast<std::uint32_t>(Kind::environment)) {
      if (meta.has_background) {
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
          out.is_delta = false;
          out.is_infinite = true;
          out.valid = !is_black(out.Le) & (out.pdf_solid > 0.0f);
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
    Float *out_unif_pdf_solid) noexcept {
  Float unif_pdf_solid = 0.0f;
  const auto sel = sample_light_dist(scene, u_light);
  auto res = bidir_light_sample_li_selected(
      scene, meta, params, ref_p, sel, u_2d, unif_pdf_solid);
  if (out_unif_pdf_solid != nullptr) {
    *out_unif_pdf_solid = unif_pdf_solid;
  }
  return res;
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
    const Float3 *ref_p) noexcept {
  Var<BidirLightPdfPair> out{};
  out.pdf_pos = 0.0f;
  out.pdf_dir = 0.0f;
  if (scene->light_distribution_count == 0u) {
    return out;
  }
  const Bool is_inf = has_flag(v_light, kFlagInfiniteLight);
  const Bool is_delta = has_flag(v_light, kFlagDelta);
  const Bool is_analytic = (v_light.prim_id != kInvalidId) & ((v_light.prim_id & kAnalyticLightTag) != 0u);
  $if(is_analytic) {
    if (scene->light_count > 0u) {
      const UInt lidx = min(v_light.prim_id & 0x7fffffffu, scene->light_count - 1u);
      const auto light = scene->light_buffer->read(lidx);
      $if(light.type == static_cast<std::uint32_t>(LightType::area)) {
        const Float3 ax = light_gpu_axis_x(light) * light_gpu_size_u(light);
        const Float3 ay = light_gpu_axis_y(light) * light_gpu_size_v(light);
        const Float area = max(length(cross(ax, ay)), 1.0e-12f);
        out.pdf_pos = std::max(meta.light_selection_pdf, 0.0f) / area;
        out.pdf_dir = max(0.0f, dot(v_light.ng, dir_out)) * kInvPi;
      }
      $elif(light.type == static_cast<std::uint32_t>(LightType::point)) {
        out.pdf_pos = std::max(meta.light_selection_pdf, 0.0f);
        out.pdf_dir = kInv4Pi;
      }
      $elif(light.type == static_cast<std::uint32_t>(LightType::distant)) {
        const auto cone = distant_cone_params(light);
        const Float3 ray_d = -safe_normalize(dir_out, -cone.axis_z);
        const Bool ok = distant_ray_in_cone(cone, ray_d);
        out.pdf_pos = 1.0f / meta.world_area;
        out.pdf_dir = select(0.0f, std::max(meta.light_selection_pdf, 0.0f) * cone.cond_pdf, ok);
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
      const Float sel_pdf = std::max(meta.light_selection_pdf, 0.0f);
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
    // Emissive triangle: use flat area PDF stored on scene.
    const Bool two_sided = has_flag(v_light, kFlagTwoSidedLight);
    const Float cos_l = select(max(0.0f, dot(v_light.ng, dir_out)),
                               abs(dot(v_light.ng, dir_out)),
                               two_sided);
    out.pdf_pos = select(std::max(meta.light_selection_pdf, 0.0f),
                         std::max(meta.triangle_area_pdf, 0.0f),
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
    BackgroundEvaluation evaluation) noexcept {
  if (!meta.has_background) {
    return make_float3(0.0f);
  }
  const bool forward = evaluation == BackgroundEvaluation::forward;
  if (forward && (scene->world_visibility_mask & scene::all_ray_visibility) == 0u) {
    return make_float3(0.0f);
  }
  Bool world_visible = true;
  if (forward &&
      (scene->world_visibility_mask & scene::all_ray_visibility) !=
          scene::all_ray_visibility) {
    world_visible =
        (UInt{scene->world_visibility_mask} & history.traversal_visibility()) != 0u;
  }
  if (scene->environment_emission_is_constant) {
    const Float3 constant_em =
        max(constant_environment_emission(*scene, params.background), make_float3(0.0f));
    return select(make_float3(0.0f), constant_em, world_visible);
  }

  auto state = history.shader_state();
  if (forward) {
    state.flag |= path_flag::emission;
  } else {
    state.visibility = 0u;
    state.flag = UInt{path_flag::emission};
  }
  const Float3 dir = safe_normalize(ray_dir, make_float3(0.0f, 0.0f, 1.0f));
  const UInt lcg_state = params.seed ^ 0xb4bc3953u;
  Float3 radiance = make_float3(0.0f);
  $if(world_visible) {
    radiance = evaluate_domain_with_vt_retry(
        scene, PathShaderDomain::background, [&](UInt *vt_miss) {
          return evaluate_environment_emission(
              scene, params, origin, dir, 0.0f, 0.5f, state,
              lcg_state, evaluation, vt_miss);
        });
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
    Bool two_sided) noexcept {
  Float3 Le = make_float3(0.0f);
  const Bool is_analytic = (prim_id != kInvalidId) & ((prim_id & kAnalyticLightTag) != 0u);
  $if(is_analytic) {
    if (scene->light_count > 0u) {
      const UInt lidx = min(prim_id & 0x7fffffffu, scene->light_count - 1u);
      const auto light = scene->light_buffer->read(lidx);
      const Float3 base_em = bidir_eval_light_emission(
          *scene, light.packed_shader_id, light_gpu_color(light), light_gpu_power(light));
      $if(light.type == static_cast<std::uint32_t>(LightType::area)) {
        $if(dot(ng, dir_out) > 0.0f) {
          const Float3 ax = light_gpu_axis_x(light) * light_gpu_size_u(light);
          const Float3 ay = light_gpu_axis_y(light) * light_gpu_size_v(light);
          const Float area = max(length(cross(ax, ay)), 1.0e-12f);
          const Float norm_factor = kInvPi * select(1.0f, 1.0f / area, (light.flags & light_flag_normalize) != 0u);
          Le = base_em * norm_factor;
        };
      }
      $elif(light.type == static_cast<std::uint32_t>(LightType::point)) {
        Le = base_em * kInv4Pi;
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
        scene, meta, prim_id, shader_id, ng, dir_out, two_sided);
  };
  return Le;
}

Var<BidirAnalyticAreaHit> bidir_intersect_analytic_area_light(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ray_o,
    Float3 ray_d,
    Float max_t) noexcept {
  Var<BidirAnalyticAreaHit> out{};
  out.light_idx = kInvalidId;
  out.shader_id = kInvalidId;
  out.t = max_t;
  out.valid = false;
  if (scene->light_count == 0u) {
    return out;
  }

  Float best_t = max_t;
  UInt i = 0u;
  $while(i < scene->light_count) {
    const auto light = scene->light_buffer->read(i);
    $if((light.type == static_cast<std::uint32_t>(LightType::area)) &
        ((light.flags & light_flag_forward_intersectable) != 0u)) {
      const Float3 ng = -safe_normalize(light_gpu_axis_z(light), make_float3(0.0f, 0.0f, 1.0f));
      const Float denom = dot(ng, ray_d);
      $if(denom < -1.0e-6f) {
        const Float3 light_pos = light_gpu_position(light);
        const Float t = dot(light_pos - ray_o, ng) / denom;
        $if((t > 1.0e-4f) & (t < best_t)) {
          const Float3 hp = ray_o + ray_d * t;
          const Float3 rel = hp - light_pos;
          const Float3 axis_x = light_gpu_axis_x(light);
          const Float3 axis_y = light_gpu_axis_y(light);
          const Float size_u = light_gpu_size_u(light);
          const Float size_v = light_gpu_size_v(light);
          const Float u = dot(rel, axis_x) / max(size_u, 1.0e-6f);
          const Float v = dot(rel, axis_y) / max(size_v, 1.0e-6f);
          $if((abs(u) <= 0.5f) & (abs(v) <= 0.5f)) {
            const Float3 ax = axis_x * size_u;
            const Float3 ay = axis_y * size_v;
            const Float area = max(length(cross(ax, ay)), 1.0e-12f);
            const Float norm_factor =
                kInvPi * select(1.0f, 1.0f / area, (light.flags & light_flag_normalize) != 0u);
            SampleEmission emission{scene, meta, params};
            Float3 Le = emission.factor(light.packed_shader_id, light_gpu_color(light),
                                        light_gpu_power(light)) * norm_factor;
            if (meta.needs_light_graph) {
              $if(emission.deferred) {
                Le *= emission.evaluate(light.source_object_index, i, ray_o, ray_d, t);
              };
            }
            $if(!is_black(Le)) {
              best_t = t;
              out.hit_p = hp;
              out.ng = ng;
              out.Le = Le;
              out.t = t;
              out.pdf_pos = std::max(meta.light_selection_pdf, 0.0f) / area;
              out.light_idx = i;
              out.shader_id = light.packed_shader_id;
              out.valid = true;
            };
          };
        };
      };
    };
    i += 1u;
  };
  return out;
}

Var<BidirDistantLightHit> bidir_intersect_distant_light(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &meta,
    const Var<RenderKernelParameters> &params,
    Float3 ray_o,
    Float3 ray_d,
    const SurfaceHistory &history) noexcept {
  Var<BidirDistantLightHit> out{};
  out.Le = make_float3(0.0f);
  out.pdf_dir = 0.0f;
  out.light_idx = kInvalidId;
  out.shader_id = kInvalidId;
  out.valid = false;
  if (scene->light_count == 0u ||
      (scene->light_type_mask &
       (1u << static_cast<std::uint32_t>(LightType::distant))) == 0u) {
    return out;
  }

  const UInt ray_vis = history.traversal_visibility();
  $if((ray_vis & scene::visibility_bit(scene::RayVisibility::camera)) == 0u) {
    const Float3 n_dir = safe_normalize(ray_d, make_float3(0.0f, 0.0f, 1.0f));
    UInt i = 0u;
    $while(i < scene->light_count) {
      const auto light = scene->light_buffer->read(i);
      $if((light.type == static_cast<std::uint32_t>(LightType::distant)) &
          ((light.flags & light_flag_use_mis) != 0u)) {
        const auto cone = distant_cone_params(light);
        $if(cone.use_mis & distant_ray_in_cone(cone, n_dir)) {
          SampleEmission emission{scene, meta, params};
          Float3 Le = emission.factor(
              light.packed_shader_id, light_gpu_color(light),
              light_gpu_power(light)) * cone.eval_factor;
          if (meta.needs_light_graph) {
            $if(emission.deferred) {
              Le *= emission.evaluate(
                  light.source_object_index, kAnalyticLightTag | i,
                  ray_o, n_dir, ray_maximum);
            };
          }
          $if(!is_black(Le)) {
            out.Le += Le;
            out.pdf_dir += std::max(meta.light_selection_pdf, 0.0f) * cone.cond_pdf;
            out.light_idx = i;
            out.shader_id = light.packed_shader_id;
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
