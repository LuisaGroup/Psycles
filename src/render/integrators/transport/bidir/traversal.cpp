#include "traversal.h"
#include "../shift/visibility.h"

#include "../../../world/geometry/curve_access.h"
#include "../../../world/geometry/curve_intersection.h"
#include "../../../world/geometry/curve_ribbon_component.h"

namespace psycles::render::detail::bidir {
namespace {

template<typename Hit>
[[nodiscard]] Bool accept_segment_hit(const Hit &hit, UInt inst0, UInt prim0,
                                      UInt inst1, UInt prim1) noexcept {
  const Bool source = (hit->inst == inst0) & (hit->prim == prim0);
  const Bool target = (hit->inst == inst1) & (hit->prim == prim1);
  return !source & !target;
}

void handle_curve_candidate(
    const std::shared_ptr<SceneData> &scene,
    const CurveRibbonComponent &ribbon,
    const SceneCandidate<luisa::compute::ProceduralCandidate> &candidate,
    UInt skip_inst0,
    UInt skip_prim0,
    UInt skip_inst1,
    UInt skip_prim1) noexcept {
  const auto h = candidate.hit();
  const auto inst_gpu = scene->instance_buffer->read(h->inst);
  const auto geom_gpu = scene->geometry_buffer->read(inst_gpu.geometry_index);
  $if(geom_gpu.primitive_kind == geometry_kind_curve) {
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
  };
}

} // namespace

Bool segment_visible(
    const std::shared_ptr<SceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt skip_inst0,
    UInt skip_prim0,
    UInt skip_inst1,
    UInt skip_prim1,
    UInt visibility) noexcept {
  const auto on_surface = [&](auto &candidate) noexcept {
    const auto h = candidate.hit();
    $if(accept_segment_hit(h, skip_inst0, skip_prim0, skip_inst1, skip_prim1)) {
      candidate.commit();
    };
  };
  if (!scene->curve_geometries.empty()) {
    const auto ribbon = make_curve_ribbon_component();
    return scene->accel->traverse_any(ray, {.visibility_mask = visibility})
        .on_surface_candidate(on_surface)
        .on_procedural_candidate([&](auto &candidate) noexcept {
          handle_curve_candidate(
              scene, *ribbon, candidate,
              skip_inst0, skip_prim0, skip_inst1, skip_prim1);
        })
        .trace()
        ->miss();
  }
  return scene->accel->traverse_any(ray, {.visibility_mask = visibility})
      .on_surface_candidate(on_surface)
      .trace()
      ->miss();
}

Var<CommittedHit> bidir_trace_closest(
    const std::shared_ptr<SceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt skip_inst,
    UInt skip_prim,
    UInt visibility) noexcept {
  const auto on_surface = [&](auto &candidate) noexcept {
    const auto h = candidate.hit();
    const auto skipped =
        (h->inst == skip_inst) & (h->prim == skip_prim);
    $if(!skipped) {
      candidate.commit();
    };
  };
  if (!scene->curve_geometries.empty()) {
    const auto ribbon = make_curve_ribbon_component();
    return scene->accel->traverse(ray, {.visibility_mask = visibility})
        .on_surface_candidate(on_surface)
        .on_procedural_candidate([&](auto &candidate) noexcept {
          handle_curve_candidate(
              scene, *ribbon, candidate,
              skip_inst, skip_prim, UInt{kInvalidId}, UInt{kInvalidId});
        })
        .trace();
  }
  Var<CommittedHit> result{};
  $if(skip_inst == kInvalidId) {
    const auto surface_hit =
        scene->accel->intersect(ray, {.visibility_mask = visibility});
    result->inst = surface_hit.inst;
    result->prim = surface_hit.prim;
    result->bary = surface_hit.bary;
    result->hit_type = select(
        static_cast<std::uint32_t>(luisa::compute::HitType::Surface),
        static_cast<std::uint32_t>(luisa::compute::HitType::Miss),
        surface_hit->miss());
    result->committed_ray_t = select(
        surface_hit.committed_ray_t, ray->t_max(), surface_hit->miss());
  }
  $else {
    result = scene->accel->traverse(ray, {.visibility_mask = visibility})
                 .on_surface_candidate(on_surface)
                 .trace();
  };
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
    UInt visibility) noexcept {
  (void)ng1;
  Bool vis = false;
  shift::trace_connection(p0, ng0, p1, is_infinite_p1, [&](const auto &ray) {
    vis = segment_visible(scene, ray, inst0, prim0, inst1, prim1, visibility);
  });
  return vis;
}

} // namespace psycles::render::detail::bidir
