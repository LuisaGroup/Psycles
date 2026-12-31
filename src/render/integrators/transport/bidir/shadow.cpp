// SPDX-License-Identifier: Apache-2.0
#include "shadow.h"
#include "medium.h"
#include "surface.h"
#include "visibility.h"
#include "../shift/visibility.h"
#include "traversal.h"
#include "../traversal/shadow_intersection.h"
#include "../../../schedule/coro/residency.h"
#include "../../../world/bindings.h"

namespace psycles::render::detail::bidir {

static Float3 surface_transmittance(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    const Var<luisa::compute::Ray> &ray, UInt source_instance, UInt source_primitive,
    UInt target_instance, UInt target_primitive, const SurfaceHistory &history,
    std::uint32_t visibility_mask,
    scheduler::ReplayStages residency) noexcept {
  if (!scene->has_transparent_shadow_materials) {
    const Bool visible = segment_visible(scene, ray, source_instance, source_primitive,
                                         target_instance, target_primitive, visibility_mask,
                                         residency);
    return select(make_float3(0.0f), make_float3(1.0f), visible);
  }
  const auto source = bidir_endpoint_object_prim(scene, source_instance, source_primitive);
  const auto target = bidir_endpoint_object_prim(scene, target_instance, target_primitive);
  const Bool target_is_light_obj =
      (target_instance == kInvalidId) & (target_primitive != kInvalidId) &
      ((target_primitive & kAnalyticLightTag) == 0u);
  const UInt target_obj = select(target.x, target_primitive, target_is_light_obj);
  const UInt target_prim = select(target.y, UInt{kInvalidId}, target_is_light_obj);
  const UInt shadow_link_obj = scene->has_shadow_links
                                   ? select(UInt{kInvalidId}, target_primitive, target_is_light_obj)
                                   : UInt{kInvalidId};
  Bool part_occluded = false;
  if (scene->ooc_instance_partition_cache != nullptr) {
    std::function<void(Expr<luisa::uint>)> part_wait;
    if (residency.partitions) {
      part_wait = [cache = scene->ooc_instance_partition_cache](Expr<luisa::uint> cell) noexcept {
        scheduler::wait_partition(*cache, cell);
      };
    }
    scene->ooc_instance_partition_cache->emit_trace_shadow_any_blocking(
        ray, visibility_mask, source.x, source.y, part_occluded, part_wait,
        shadow_link_obj, target_obj, target_prim);
  }

  Float3 out_transmittance = make_float3(0.0f);
  $if(!part_occluded) {
    namespace transport = integrators::transport;
    const auto incident = history.shader_state();
    const auto state = transport::state::shadow_shader_state(
        incident.bounce, incident.diffuse_bounce, incident.glossy_bounce,
        incident.transparent_bounce, incident.transmission_bounce, incident.portal_bounce);
    const auto offset = (incident.bounce + incident.transparent_bounce) * transport::bounce_dimension_count;
    const auto context = make_shadow_shader_context(
        pack_shader_evaluation_state(state), kBidirDefaultRayTime, 0u, params.seed, offset);
    const Float ray_dP =
        bidir_projected_footprint_dP(scene->camera.projection, params, ray->origin());
    const bool enable_vt = residency.textures;
    const bool enable_ooc = residency.geometry &&
                            scene->ooc_accel_cache &&
                            scene->ooc_accel_cache->has_ooc_geometries();
    if (enable_vt || enable_ooc) {
      const auto shadow = make_shadow_trace_callables(
          scene, enable_vt, enable_ooc, visibility_mask);
      std::function<void(Expr<luisa::uint>)> wait_geom;
      std::function<void(Expr<luisa::uint>)> wait_tex;
      if (enable_ooc) {
        wait_geom = scheduler::wait_geometry;
      }
      if (enable_vt) {
        wait_tex = scheduler::wait_texture;
      }
      const auto emitter = make_fused_shadow_trace_emitter(
          shadow.intersect, shadow.shade_surface, enable_vt, wait_geom, wait_tex);
      if (enable_vt && !enable_ooc) {
        Bool vt_loop = true;
        $while(vt_loop) {
          const auto result = emitter(
              ray, ray_dP, 0.0f, source.x, source.y, target_obj, target_prim, params.transparent_max_bounces,
              make_float3(1.0f), context, params);
          $if(result->vt_miss_page == vt_invalid_page) {
            out_transmittance = result.transmittance;
            vt_loop = false;
          }
          $else {
            wait_tex(result->vt_miss_page);
          };
        };
      } else {
        const auto result = emitter(
            ray, ray_dP, 0.0f, source.x, source.y, target_obj, target_prim, params.transparent_max_bounces,
            make_float3(1.0f), context, params);
        out_transmittance = result.transmittance;
      }
    } else {
      // Local bounded hits, including ordered continuation through more than one
      // batch. When no shadow-linking or curves are active, run a minimal
      // opaque-first traverse_any probe to avoid the 4-hit sorted batch and
      // shadow SVM for rays that miss or hit an opaque blocker first.
      const auto run_full_transparent = [&]() noexcept {
        const auto shadow = make_shadow_trace_callables(
            scene, false, false, visibility_mask);
        const auto result = shadow.trace(
            ray, ray_dP, 0.0f, source.x, source.y, target_obj, target_prim,
            params.transparent_max_bounces, make_float3(1.0f), context, params);
        out_transmittance = result.transmittance;
      };
      const bool has_ooc_geoms =
          scene->ooc_accel_cache && scene->ooc_accel_cache->has_ooc_geometries();
      if (scene->traversal_shadow_opacity_buffer.has_value() &&
          scene->curve_geometries.empty() &&
          !scene->indexed_quads &&
          !scene->has_shadow_links &&
          !has_ooc_geoms) {
        const auto opacity_words =
            Expr<Buffer<luisa::uint>>{*scene->traversal_shadow_opacity_buffer};
        Bool need_transparent = target_is_light_obj;
        $if(!need_transparent) {
          const auto any_hit =
              scene->accel->traverse_any(ray, {.visibility_mask = visibility_mask})
                  .on_surface_candidate([&](auto &candidate) noexcept {
                    const auto ch = candidate.hit();
                    const Bool s0 = (source_instance != kInvalidId) &
                                    (ch->inst == source_instance) &
                                    (ch->prim == source_primitive);
                    const Bool s1 = (target_instance != kInvalidId) &
                                    (ch->inst == target_instance) &
                                    (ch->prim == target_primitive);
                    $if(!s0 & !s1) {
                      const auto code = opacity_words.read(ch->inst);
                      Bool is_trans = code != 0u;
                      if (scene->has_mixed_shadow_opacity_instances) {
                        is_trans = code == ~0u;
                        $if((code != 0u) & (code != ~0u)) {
                          const auto word = opacity_words.read(code + (ch->prim >> 5u));
                          is_trans = ((word >> (ch->prim & 31u)) & 1u) != 0u;
                        };
                      }
                      $if(is_trans) {
                        need_transparent = true;
                        candidate.terminate();
                      }
                      $else {
                        candidate.commit();
                        candidate.terminate();
                      };
                    };
                  })
                  .trace();
          $if(any_hit->miss()) {
            $if(!need_transparent) {
              out_transmittance = make_float3(1.0f);
            };
          };
        };
        $if(need_transparent) {
          run_full_transparent();
        };
      } else {
        run_full_transparent();
      }
    }
  };
  return out_transmittance;
}

Float3 connection_transmittance_with_visibility(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    const Var<luisa::compute::Ray> &ray, UInt source_instance, UInt source_primitive,
    UInt target_instance, UInt target_primitive, const SurfaceHistory &history,
    std::uint32_t visibility_mask,
    const BidirSurfaceContextOptions &options, EdgeAddress address) noexcept {
  Float3 weight = surface_transmittance(
      scene, params, ray, source_instance, source_primitive, target_instance,
      target_primitive, history, visibility_mask, options.residency);
  if (options.media) {
    $if(!is_black(weight)) {
      weight *= segment_attenuation(*options.media, params, ray, source_instance,
                                    source_primitive, history, visibility_mask,
                                    visibility_mask == shadow_visibility, address);
    };
  }
  return weight;
}

Float3 connection_transmittance(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    const Var<luisa::compute::Ray> &ray, UInt source_instance, UInt source_primitive,
    UInt target_instance, UInt target_primitive, const SurfaceHistory &history,
    const BidirSurfaceContextOptions &options, EdgeAddress address) noexcept {
  return connection_transmittance_with_visibility(
      scene, params, ray, source_instance, source_primitive, target_instance,
      target_primitive, history, shadow_visibility, options, address);
}

Float3 connection_transmittance(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    const Float3 &start, const Float3 &normal, UInt source_instance, UInt source_primitive,
    const Float3 &end, UInt target_instance, UInt target_primitive, Bool infinite,
    const SurfaceHistory &history,
    const BidirSurfaceContextOptions &options, EdgeAddress address) noexcept {
  Float3 weight = make_float3(0.0f);
  shift::trace_connection(start, normal, end, infinite, [&](const auto &ray) {
    weight = connection_transmittance(scene, params, ray, source_instance, source_primitive,
                                      target_instance, target_primitive, history, options, address);
  });
  return weight;
}

VisibilityQuery make_visibility_query(
    const std::shared_ptr<SceneData> &scene, const Var<RenderKernelParameters> &params,
    const BidirSurfaceContextOptions &options, PathCoroutineCutPolicy cuts) noexcept {
  const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
  return record_visibility_query(params, allow_signed, cuts, [&](
      const Var<VisibilityRay> &item, Float3 &rgb, const UInt2 &key) {
    const EdgeAddress address{key.x, key.y};
    const auto ray = make_ray(item.origin, item.dir, 0.0f, item.t_max);
    $if(item.camera) {
      if (options.media || (bidir_scene_may_have_transparent_surface(*scene) &&
                            bidir_can_defer_camera_segment_transparency(*scene))) {
        // Camera segments always point from the lens to the surface.
        rgb *= connection_transmittance_with_visibility(
            scene, params, ray, item.skip_inst0, item.skip_prim0,
            item.skip_inst1, item.skip_prim1, SurfaceHistory::camera(params.max_bounces),
            scene::visibility_bit(scene::RayVisibility::camera), options, address);
      } else {
        const Bool visible = segment_visible(
            scene, ray, item.skip_inst0, item.skip_prim0, item.skip_inst1, item.skip_prim1,
            UInt{scene::visibility_bit(scene::RayVisibility::camera)}, options.residency);
        $if(!visible) {
          rgb = make_float3(0.0f);
        };
      }
    }
    $else {
      rgb *= connection_transmittance(
          scene, params, ray, item.skip_inst0, item.skip_prim0, item.skip_inst1,
          item.skip_prim1, SurfaceHistory{item.history}, options, address);
    };
  });
}

} // namespace psycles::render::detail::bidir
