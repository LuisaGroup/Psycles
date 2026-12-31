#include "medium.h"
#include "light_detail.h"
#include "../shift/measure.h"

#include <psycles/render/integrators/transport/lighting/analytic_intersection.h>

namespace psycles::render::detail::bidir {

namespace {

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

} // namespace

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
              ray_o, ray_d, best_t, receiver, &history);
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
    const BidirLightReceiverContext *receiver,
    const IncidentMedium *incident) noexcept {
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
            ray_o, ray_d, hit_t, receiver, &history);
      };
    }
    Le *= bidir_apply_forward_light_contribution(
        *scene, light.source_object_index, hs.visibility, hs.flag);
    $if(!is_black(Le)) {
      if (incident) {
        Le *= incident->transmittance(make_ray(ray_o, ray_d, 0.0f, hit_t));
      }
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
              Le *= emission.evaluate(
                  light.source_object_index, kAnalyticLightTag | i,
                  ray_o, n_dir, ray_maximum, receiver, &history);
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
