#include "traversal.h"
#include "surface.h"
#include "../surface/geometry/binding.h"
#include <psycles/compiler/svm/types.h>
#include <psycles/render/shaders/context/shader.h>
#include "../lighting/links.h"
#include "../shift/visibility.h"
#include "../traversal/primitives.h"

#include "../../../schedule/coro/residency.h"
#include "../../../schedule/memory/ooc/accel_cache.h"
#include "../../../schedule/memory/ooc/instance_partition_cache.h"
#include "../../../world/geometry/curve_access.h"
#include "../../../world/geometry/curve_intersection.h"
#include "../../../world/geometry/curve_ribbon_component.h"
#include "../../../world/geometry/indexed_quad_access.h"
#include "../../../world/geometry/indexed_quad_traversal.h"

namespace psycles::render::detail::bidir {
namespace {

// A medium boundary is an intersection for the volume stack, not a
// scattering vertex. Keep the ray origin, interval and endpoint identities
// unchanged for the nearest real surface and for the segment integrator.
class SurfaceCandidates {
  const std::shared_ptr<SceneData> &_scene;
  bool _test_boundaries;
public:
  explicit SurfaceCandidates(const std::shared_ptr<SceneData> &scene) noexcept
      : _scene{scene}, _test_boundaries{scene->primary_to_volume_local_buffer.has_value() &&
          scene->shader_runtime && scene->shader_runtime->kernel_shader_buffer.has_value()} {}

  [[nodiscard]] bool filters_boundaries() const noexcept { return _test_boundaries; }

  [[nodiscard]] Bool accept(Bool geometric, Expr<luisa::uint> id, Expr<luisa::uint> prim,
                            bool refined = false) const noexcept {
    if (!_test_boundaries) { return geometric; }
    Bool allowed = geometric;
    $if(geometric & ((*_scene->primary_to_volume_local_buffer)->read(id) != kInvalidId)) {
      const auto inst = _scene->instance_buffer->read(id);
      UInt packed;
      if (refined) {
        packed = indexed::shader(*_scene, inst.source_primitive_offset + prim);
      } else {
        const auto geom = _scene->geometry_buffer->read(inst.geometry_index);
        const UInt slot = primitive_material_slot(_scene, geom, prim);
        const auto material = bind_primitive(_scene, id, inst, geom, slot, false);
        packed = material.packed_surface_shader;
      }
      const auto flags = (*_scene->shader_runtime->kernel_shader_buffer)
                             ->read(packed & shaders::shader_mask).flags.cast<unsigned>();
      allowed = (flags & static_cast<unsigned>(compiler::svm::SD_HAS_ONLY_VOLUME)) == 0u;
    };
    return allowed;
  }
};

template<typename Hit>
[[nodiscard]] Bool accept_segment_hit(const Hit &hit, UInt inst0, UInt prim0,
                                      UInt inst1, UInt prim1) noexcept {
  const Bool source = (hit->inst == inst0) & (hit->prim == prim0);
  const Bool target = (hit->inst == inst1) & (hit->prim == prim1);
  return !source & !target;
}

[[nodiscard]] Bool accept_triangle_hit(Expr<luisa::uint> inst, Expr<luisa::uint> prim,
                                       UInt inst0, UInt prim0,
                                       UInt inst1, UInt prim1) noexcept {
  const Bool source = (inst == inst0) & (prim == prim0);
  const Bool target = (inst == inst1) & (prim == prim1);
  return !source & !target;
}

void handle_curve_candidate(
    const std::shared_ptr<SceneData> &scene,
    const CurveRibbonComponent &ribbon,
    const SceneCandidate<luisa::compute::ProceduralCandidate> &candidate,
    const Var<InstanceGpu> &inst_gpu,
    const Var<GeometryGpu> &geom_gpu,
    UInt skip_inst0,
    UInt skip_prim0,
    UInt skip_inst1,
    UInt skip_prim1) noexcept {
  const auto h = candidate.hit();
  $if(accept_segment_hit(h, skip_inst0, skip_prim0, skip_inst1, skip_prim1)) {
    const auto seg =
        scene->heap->buffer<CurveSegmentGpu>(geom_gpu.bindless_base).read(h->prim);
    const auto keys = load_curve_control_points(
        scene, geom_gpu.bindless_base, inst_gpu.source_object_index,
        geom_gpu.curve_subdivision_level, seg);
    const auto hit_res = intersect_curve(
        ribbon, scene->curve_models, candidate.object_ray(), keys,
        geom_gpu.curve_subdivision_level);
    $if(hit_res.valid) {
      candidate.commit(hit_res.distance);
    };
  };
}

} // namespace

UInt2 bidir_endpoint_object_prim(
    const std::shared_ptr<SceneData> &scene,
    luisa::compute::Expr<luisa::uint> inst_id,
    luisa::compute::Expr<luisa::uint> prim_id) noexcept {
  UInt2 id = make_uint2(surface_ray::invalid_primitive);
  $if((inst_id != kInvalidId) & (prim_id != kInvalidId)) {
    const auto resolved = resolve_bidir_instance(scene, inst_id);
    $if(resolved.is_part) {
      id = make_uint2(
          ooc_part_source_object_bit | resolved.part.global_part_id,
          resolved.source_prim_offset + prim_id);
    }
    $else {
      const auto entry = scene->instance_buffer->read(inst_id);
      id = make_uint2(entry.source_object_index,
                      entry.source_primitive_offset + prim_id);
    };
  };
  return id;
}

Bool segment_visible(
    const std::shared_ptr<SceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt skip_inst0,
    UInt skip_prim0,
    UInt skip_inst1,
    UInt skip_prim1,
    UInt visibility,
    scheduler::ReplayStages residency) noexcept {
  const SurfaceCandidates candidates{scene};
  const bool check_shadow_links = scene->has_shadow_links;
  UInt light_obj = kInvalidId;
  if (check_shadow_links) {
    const Bool is_shadow_ray = (visibility & shadow_visibility) != 0u;
    const Bool valid_light_obj =
        is_shadow_ray & (skip_inst1 == kInvalidId) &
        (skip_prim1 != kInvalidId) & ((skip_prim1 & kAnalyticLightTag) == 0u);
    light_obj = select(UInt{kInvalidId}, skip_prim1, valid_light_obj);
  }
  Bool part_occluded = false;
  if (scene->ooc_instance_partition_cache != nullptr) {
    const auto src = bidir_endpoint_object_prim(scene, skip_inst0, skip_prim0);
    const auto dst = bidir_endpoint_object_prim(scene, skip_inst1, skip_prim1);
    const UInt dst_obj = check_shadow_links ? select(dst.x, light_obj, light_obj != kInvalidId) : dst.x;
    const UInt dst_prim = check_shadow_links ? select(dst.y, UInt{kInvalidId}, light_obj != kInvalidId) : dst.y;
    std::function<void(Expr<luisa::uint>)> part_wait;
    if (residency.partitions) {
      part_wait = [cache = scene->ooc_instance_partition_cache](Expr<luisa::uint> cell) noexcept {
        scheduler::wait_partition(*cache, cell);
      };
    }
    scene->ooc_instance_partition_cache->emit_trace_shadow_any_blocking(
        ray, visibility, src.x, src.y, part_occluded, part_wait, light_obj, dst_obj, dst_prim);
  }

  Bool visible = !part_occluded;
  $if(!part_occluded) {
    const bool has_curves = !scene->curve_geometries.empty();
    const bool has_indexed = scene->indexed_quads != nullptr;
    const auto ribbon = has_curves ? make_curve_ribbon_component() : nullptr;
    const bool page_ooc = residency.geometry &&
                          scene->ooc_accel_cache &&
                          scene->ooc_accel_cache->has_ooc_geometries();
    const auto surface_allowed = [&](const Expr<luisa::uint> &inst_id) noexcept {
      return !check_shadow_links
                 ? Bool{true}
                 : ((light_obj == kInvalidId) | !excluded_shadow_instance(*scene, light_obj, inst_id));
    };
    const auto procedural_allowed = [&](const Expr<luisa::uint> &source_obj) noexcept {
      return !check_shadow_links
                 ? Bool{true}
                 : ((light_obj == kInvalidId) | !excludes_light_path(*scene, light_obj, source_obj, true));
    };
    if (page_ooc) {
      Bool occluded = false;
      UInt pending = ooc_invalid_geometry;
      Bool ooc_loop = true;
      $while(ooc_loop) {
        $if((pending == ooc_invalid_geometry) |
            scene->ooc_accel_cache->is_resident(pending)) {
          const UInt first_geom = pending + 1u;
          UInt missing_geom = ooc_invalid_geometry;
          const auto on_surface = [&](auto &candidate) noexcept {
            const auto h = candidate.hit();
            const Bool allowed = accept_segment_hit(h, skip_inst0, skip_prim0, skip_inst1, skip_prim1) &
                                 surface_allowed(h->inst);
            $if(candidates.accept(allowed, h->inst, h->prim)) {
              scene->ooc_accel_cache->record_resident_hit(
                  scene->instance_buffer->read(h->inst).geometry_index);
              occluded = true;
              candidate.commit();
              candidate.terminate();
            };
          };
          const auto on_procedural = [&](auto &candidate) noexcept {
            const auto h = candidate.hit();
            const auto inst_gpu = scene->instance_buffer->read(h->inst);
            $if(procedural_allowed(inst_gpu.source_object_index)) {
            const auto geom_gpu = scene->geometry_buffer->read(inst_gpu.geometry_index);
            auto handle_curve_or_proxy = [&] {
              if (has_curves) {
                $if(geom_gpu.primitive_kind == geometry_kind_curve) {
                  handle_curve_candidate(
                      scene, *ribbon, candidate, inst_gpu, geom_gpu,
                      skip_inst0, skip_prim0, skip_inst1, skip_prim1);
                }
                $else {
                  $if(inst_gpu.geometry_index >= first_geom) {
                    const auto slab = traversal::emit_ooc_proxy_aabb_test(
                        scene, candidate.object_ray(), inst_gpu.geometry_index);
                    $if(slab.hit) {
                      missing_geom = min(missing_geom, inst_gpu.geometry_index);
                    };
                  };
                };
              } else {
                $if(inst_gpu.geometry_index >= first_geom) {
                  const auto slab = traversal::emit_ooc_proxy_aabb_test(
                      scene, candidate.object_ray(), inst_gpu.geometry_index);
                  $if(slab.hit) {
                    missing_geom = min(missing_geom, inst_gpu.geometry_index);
                  };
                };
              }
            };
            if (has_indexed) {
              $if((geom_gpu.primitive_kind != geometry_kind_curve) &
                  indexed::is_primitive(*scene, inst_gpu.source_primitive_offset)) {
                indexed::visit_block(
                    *scene, candidate.object_ray(), inst_gpu.source_primitive_offset, h->prim,
                    [&](Expr<luisa::uint> tri, Expr<float> t, Expr<luisa::float2>, Bool &stop) {
                      const Bool allowed = accept_triangle_hit(
                          h->inst, tri, skip_inst0, skip_prim0, skip_inst1, skip_prim1);
                      $if(candidates.accept(allowed & (t <= ray->t_max()), h->inst, tri, true)) {
                        stop = true;
                        occluded = true;
                        candidate.commit(t);
                        candidate.terminate();
                      };
                    });
              }
              $else {
                handle_curve_or_proxy();
              };
            } else {
              handle_curve_or_proxy();
            }
            };
          };
          static_cast<void>(
              scene->accel->traverse(ray, {.visibility_mask = visibility})
                  .on_surface_candidate(on_surface)
                  .on_procedural_candidate(on_procedural)
                  .trace());
          pending = missing_geom;
          ooc_loop = !occluded & (pending != ooc_invalid_geometry);
        };
        $if(ooc_loop) {
          scheduler::wait_geometry(pending);
        };
      };
      visible = !occluded;
    } else {
      const auto on_surface = [&](auto &candidate) noexcept {
        const auto h = candidate.hit();
        const Bool allowed = accept_segment_hit(h, skip_inst0, skip_prim0, skip_inst1, skip_prim1) &
                             surface_allowed(h->inst);
        $if(candidates.accept(allowed, h->inst, h->prim)) {
          candidate.commit();
        };
      };
      if (has_curves || has_indexed) {
        const auto on_procedural = [&](auto &candidate) noexcept {
          const auto h = candidate.hit();
          const auto inst_gpu = scene->instance_buffer->read(h->inst);
          $if(procedural_allowed(inst_gpu.source_object_index)) {
          const auto geom_gpu = scene->geometry_buffer->read(inst_gpu.geometry_index);
          if (has_indexed) {
            $if((geom_gpu.primitive_kind != geometry_kind_curve) &
                indexed::is_primitive(*scene, inst_gpu.source_primitive_offset)) {
              indexed::visit_block(
                  *scene, candidate.object_ray(), inst_gpu.source_primitive_offset, h->prim,
                  [&](Expr<luisa::uint> tri, Expr<float> t, Expr<luisa::float2>, Bool &stop) {
                    const Bool allowed = accept_triangle_hit(
                        h->inst, tri, skip_inst0, skip_prim0, skip_inst1, skip_prim1);
                    $if(candidates.accept(allowed & (t <= ray->t_max()), h->inst, tri, true)) {
                      stop = true;
                      candidate.commit(t);
                      candidate.terminate();
                    };
                  });
            }
            $else {
              if (has_curves) {
                $if(geom_gpu.primitive_kind == geometry_kind_curve) {
                  handle_curve_candidate(
                      scene, *ribbon, candidate, inst_gpu, geom_gpu,
                      skip_inst0, skip_prim0, skip_inst1, skip_prim1);
                };
              }
            };
          } else {
            $if(geom_gpu.primitive_kind == geometry_kind_curve) {
              handle_curve_candidate(
                  scene, *ribbon, candidate, inst_gpu, geom_gpu,
                  skip_inst0, skip_prim0, skip_inst1, skip_prim1);
            };
          }
          };
        };
        visible = scene->accel->traverse_any(ray, {.visibility_mask = visibility})
                      .on_surface_candidate(on_surface)
                      .on_procedural_candidate(on_procedural)
                      .trace()
                      ->miss();
      } else {
        visible = scene->accel->traverse_any(ray, {.visibility_mask = visibility})
                      .on_surface_candidate(on_surface)
                      .trace()
                      ->miss();
      }
    }
  };
  return visible;
}

Var<CommittedHit> bidir_trace_closest(
    const std::shared_ptr<SceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt skip_inst,
    UInt skip_prim,
    UInt visibility,
    scheduler::ReplayStages residency) noexcept {
  const bool has_curves = !scene->curve_geometries.empty();
  const bool has_indexed = scene->indexed_quads != nullptr;
  const auto ribbon = has_curves ? make_curve_ribbon_component() : nullptr;
  const bool page_ooc = residency.geometry &&
                        scene->ooc_accel_cache &&
                        scene->ooc_accel_cache->has_ooc_geometries();

  const SurfaceCandidates candidates{scene};
  const auto trace_pass = [&](const Var<luisa::compute::Ray> &trace_ray,
                              UInt first_geom,
                              UInt *missing_geom_out) noexcept {
    std::optional<indexed::Closest> refined;
    if (has_indexed) {
      refined.emplace();
      refined->distance = trace_ray->t_max();
    }
    const auto on_surface = [&](auto &candidate) noexcept {
      const auto h = candidate.hit();
      const auto skipped = (h->inst == skip_inst) & (h->prim == skip_prim);
      $if(candidates.accept(!skipped, h->inst, h->prim)) {
        candidate.commit();
      };
    };
    const auto on_procedural = [&](auto &candidate) noexcept {
      const auto h = candidate.hit();
      const auto inst_gpu = scene->instance_buffer->read(h->inst);
      const auto geom_gpu = scene->geometry_buffer->read(inst_gpu.geometry_index);
      const auto handle_curve_or_proxy = [&] {
        if (has_curves) {
          $if(geom_gpu.primitive_kind == geometry_kind_curve) {
            handle_curve_candidate(
                scene, *ribbon, candidate, inst_gpu, geom_gpu,
                skip_inst, skip_prim, UInt{kInvalidId}, UInt{kInvalidId});
          }
          $else {
            if (missing_geom_out != nullptr) {
              $if(inst_gpu.geometry_index >= first_geom) {
                const auto slab = traversal::emit_ooc_proxy_aabb_test(
                    scene, candidate.object_ray(), inst_gpu.geometry_index);
                $if(slab.hit) {
                  *missing_geom_out = min(*missing_geom_out, inst_gpu.geometry_index);
                };
              };
            }
          };
        } else if (missing_geom_out != nullptr) {
          $if(inst_gpu.geometry_index >= first_geom) {
            const auto slab = traversal::emit_ooc_proxy_aabb_test(
                scene, candidate.object_ray(), inst_gpu.geometry_index);
            $if(slab.hit) {
              *missing_geom_out = min(*missing_geom_out, inst_gpu.geometry_index);
            };
          };
        }
      };
      if (has_indexed) {
        $if((geom_gpu.primitive_kind != geometry_kind_curve) &
            indexed::is_primitive(*scene, inst_gpu.source_primitive_offset)) {
          Bool found = false;
          indexed::visit_block(
              *scene, candidate.object_ray(), inst_gpu.source_primitive_offset, h->prim,
              [&](Expr<luisa::uint> tri, Expr<float> t, Expr<luisa::float2> bary, Bool &) {
                const Bool skipped = (h->inst == skip_inst) & (tri == skip_prim);
                $if(candidates.accept(!skipped & (t < refined->distance), h->inst, tri, true)) {
                  refined->triangle = tri;
                  refined->bary = bary;
                  refined->distance = t;
                  found = true;
                };
              },
              &refined->distance);
          $if(found) {
            refined->instance = h->inst;
            refined->block = h->prim;
            candidate.commit(refined->distance);
          };
        }
        $else {
          handle_curve_or_proxy();
        };
      } else {
        handle_curve_or_proxy();
      }
    };

    Var<CommittedHit> hit{};
    if (has_curves || has_indexed || page_ooc || candidates.filters_boundaries()) {
      hit = scene->accel->traverse(trace_ray, {.visibility_mask = visibility})
                .on_surface_candidate(on_surface)
                .on_procedural_candidate(on_procedural)
                .trace();
      if (refined) {
        $if(hit->is_procedural() & (hit->inst == refined->instance) &
            (hit->prim == refined->block)) {
          hit->prim = refined->triangle;
          hit->bary = refined->bary;
          hit->hit_type = static_cast<std::uint32_t>(luisa::compute::HitType::Surface);
        };
      }
      hit->committed_ray_t = select(hit->committed_ray_t, trace_ray->t_max(), hit->miss());
    } else {
      $if(skip_inst == kInvalidId) {
        const auto surface_hit =
            scene->accel->intersect(trace_ray, {.visibility_mask = visibility});
        hit->inst = surface_hit.inst;
        hit->prim = surface_hit.prim;
        hit->bary = surface_hit.bary;
        hit->hit_type = select(
            static_cast<std::uint32_t>(luisa::compute::HitType::Surface),
            static_cast<std::uint32_t>(luisa::compute::HitType::Miss),
            surface_hit->miss());
        hit->committed_ray_t = select(
            surface_hit.committed_ray_t, trace_ray->t_max(), surface_hit->miss());
      }
      $else {
        hit = scene->accel->traverse(trace_ray, {.visibility_mask = visibility})
                  .on_surface_candidate(on_surface)
                  .trace();
        hit->committed_ray_t = select(hit->committed_ray_t, trace_ray->t_max(), hit->miss());
      };
    }
    return hit;
  };

  Var<CommittedHit> result{};
  if (page_ooc) {
    result->inst = kInvalidId;
    result->prim = kInvalidId;
    result->bary = make_float2(0.0f);
    result->hit_type = static_cast<std::uint32_t>(luisa::compute::HitType::Miss);
    result->committed_ray_t = ray->t_max();
    UInt pending = ooc_invalid_geometry;
    Bool ooc_loop = true;
    $while(ooc_loop) {
      $if((pending == ooc_invalid_geometry) |
          scene->ooc_accel_cache->is_resident(pending)) {
        const UInt first_geom = pending + 1u;
        UInt missing_geom = ooc_invalid_geometry;
        const auto bounded = make_ray(
            ray->origin(), ray->direction(), ray->t_min(), result->committed_ray_t);
        const auto hit = trace_pass(bounded, first_geom, &missing_geom);
        $if(!hit->miss() & (result->miss() | (hit->committed_ray_t < result->committed_ray_t))) {
          result = hit;
          $if(hit->is_triangle()) {
            scene->ooc_accel_cache->record_resident_hit(
                scene->instance_buffer->read(hit->inst).geometry_index);
          };
        };
        pending = missing_geom;
        ooc_loop = pending != ooc_invalid_geometry;
      };
      $if(ooc_loop) {
        scheduler::wait_geometry(pending);
      };
    };
  } else {
    result = trace_pass(ray, UInt{0u}, nullptr);
  }

  if (scene->ooc_instance_partition_cache != nullptr) {
    const auto src = bidir_endpoint_object_prim(scene, skip_inst, skip_prim);
    Float best_t = select(ray->t_max(), result->committed_ray_t, !result->miss());
    UInt4 tested_lo = make_uint4(0u);
    UInt4 tested_hi = make_uint4(0u);
    Bool hit_is_part = false;
    UInt part_tpl_inst = 0u;
    UInt part_prim = 0u;
    UInt part_gid = ooc_part_invalid_id;
    UInt part_placement = 0u;
    Float2 part_bary = make_float2(0.0f);
    Float4 r0 = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    Float4 r1 = make_float4(0.0f, 1.0f, 0.0f, 0.0f);
    Float4 r2 = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
    std::function<void(Expr<luisa::uint>)> part_wait;
    if (residency.partitions) {
      part_wait = [cache = scene->ooc_instance_partition_cache](Expr<luisa::uint> cell) noexcept {
        scheduler::wait_partition(*cache, cell);
      };
    }
    scene->ooc_instance_partition_cache->emit_trace_closest_step(
        ray, visibility, src.x, src.y, tested_lo, tested_hi, best_t,
        hit_is_part, part_tpl_inst, part_prim, part_gid, part_bary,
        r0, r1, r2, part_wait, &part_placement);
    $if(hit_is_part) {
      result->inst = ooc_part_source_object_bit | part_placement;
      result->prim = part_prim;
      result->bary = part_bary;
      result->hit_type = static_cast<std::uint32_t>(luisa::compute::HitType::Surface);
      result->committed_ray_t = best_t;
    };
  }
  return result;
}

Var<CommittedHit> bidir_trace_object(
    const std::shared_ptr<SceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt target_inst,
    UInt skip_inst,
    UInt skip_prim) noexcept {
  auto query = scene->accel->traverse(ray, {.visibility_mask = 0xffu})
                   .on_surface_candidate([&](auto &candidate) noexcept {
                     const auto h = candidate.hit();
                     const auto match = h->inst == target_inst;
                     const auto skipped =
                         (h->inst == skip_inst) & (h->prim == skip_prim);
                     $if(match & !skipped) {
                       candidate.commit();
                     };
                   })
                   .trace();
  return query;
}

Bool bidir_test_visibility(
    const std::shared_ptr<SceneData> &scene,
    Float3 p0, Float3 ng0, UInt inst0, UInt prim0,
    Float3 p1, Float3 ng1, UInt inst1, UInt prim1,
    Bool is_infinite_p1,
    UInt visibility,
    scheduler::ReplayStages residency) noexcept {
  (void)ng1;
  Bool vis = false;
  shift::trace_connection(p0, ng0, p1, is_infinite_p1, [&](const auto &ray) {
    vis = segment_visible(scene, ray, inst0, prim0, inst1, prim1, visibility, residency);
  });
  return vis;
}

Var<SubpathHit> intersect_closest_task(
    const std::shared_ptr<SceneData> &sc,
    const Var<SubpathRay> &r,
    scheduler::ReplayStages residency) noexcept {
  const auto ray = make_ray(r.origin, r.dir, 0.0f, r.t_max);
  const auto visibility = SurfaceHistory{r.history}.traversal_visibility();
  const auto q = bidir_trace_closest(sc, ray, r.skip_inst, r.skip_prim, visibility, residency);
  Var<SubpathHit> out{};
  $if(q->miss()) {
    out.hit = 0u;
    out.t = kInfDist;
    out.inst = kInvalidId;
    out.prim = kInvalidId;
  }
  $else {
    out.hit = 1u;
    out.t = q->committed_ray_t;
    out.bary = q.bary;
    out.inst = q.inst;
    out.prim = q.prim;
  };
  return out;
}

} // namespace psycles::render::detail::bidir
