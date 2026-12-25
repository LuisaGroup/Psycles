#pragma once

#include <psycles/platform/device_execution.h>
#include "scene.h"
#include "../lighting/links.h"

#include "../../../world/geometry/curve_access.h"
#include "../../../world/geometry/curve_intersection.h"
#include "../../../world/geometry/indexed_quad_traversal.h"
#include "../../../world/geometry/triangle_self_map.h"
#include "../../../schedule/memory/ooc/accel_cache.h"
#include "../../../schedule/queues/shadow_storage.h"
#include "../../../schedule/transitions.h"

#include <psycles/render/integrators/transport/surface/ray.h>
#include <luisa/dsl/coro_func.h>

namespace psycles::render::detail::traversal {

template<typename Hit>
[[nodiscard]] std::optional<CurveRibbonProbe> curve_probe(
    const SceneData &scene, CurveRibbonProbe::Domain domain,
    const Var<luisa::compute::Ray> &ray, const Hit &hit,
    Expr<bool> rejected, CurveRibbonProbe::Field reason = CurveRibbonProbe::excluded) noexcept {
  if (!scene.curve_profile) { return std::nullopt; }
  // A deterministic sample of ray/segment pairs, independent of the sampler
  // and of queue order. A resumed pair is counted again if traversed again.
  const auto shift = scene.curve_profile_log2;
  UInt key = as<luisa::uint>(ray->direction().x) ^ as<luisa::uint>(ray->origin().y) ^
             (hit->prim * 0x9e3779b9u) ^ hit->inst;
  key = (key ^ (key >> 16u)) * 0x85ebca6bu;
  key = key ^ (key >> 13u);
  CurveRibbonProbe probe{
      *scene.curve_profile, domain, (key >> shift) & (CurveRibbonProbe::shards - 1u),
      (key & ((1u << shift) - 1u)) == 0u};
  if (scene.curve_audit && reason == CurveRibbonProbe::excluded) {
    probe.audit = &*scene.curve_audit;
    probe.audit_ids.emplace(make_uint2(hit->inst, hit->prim));
  }
  $if(probe.sampled & rejected) {
    probe.add(reason, 1u);
  };
  return probe;
}

struct TraversalPrimitiveMetadata {
  UInt instance_id;
  Var<SceneTraversalInstanceGpu> instance;
  UInt primitive_kind;
  UInt curve_subdivision_level;
};

struct TraversalCurveMetadata {
  TraversalPrimitiveMetadata primitive;
  Var<CurveSegmentGpu> segment;
};

struct ResolvedTriangleIdentity {
  UInt inst;
  UInt prim;
  const TriangleSelfMap *map;
  Expr<luisa::uint> global_prim;

  [[nodiscard]] Bool matches(Expr<luisa::uint> instance,
                             Expr<luisa::uint> primitive) const noexcept {
    if (!map) { return (instance == inst) & (primitive == prim); }
    return matches_triangle_endpoint(map, instance == inst, global_prim,
                                     global_prim - prim + primitive);
  }
};

[[nodiscard]] inline Bool matches_surface(const SceneData &scene,
                                   const ScenePrimitiveIdentity &identity,
                                   Expr<luisa::uint> object, Expr<luisa::uint> primitive) noexcept {
  return matches_triangle_endpoint(scene.triangle_self_map.get(), identity.object == object,
                                   identity.primitive, primitive);
}

[[nodiscard]] inline ResolvedTriangleIdentity resolve_excluded_triangle_identity(
    const std::shared_ptr<SceneData> &scene,
    const ScenePrimitiveIdentity &identity) noexcept {
  UInt inst = surface_ray::invalid_primitive;
  UInt prim = surface_ray::invalid_primitive;
  $if((identity.primitive != surface_ray::invalid_primitive) &
      (identity.object < scene->traversal_object_instance_count)) {
    const auto entry =
        (*scene->traversal_object_instance_buffer)->read(identity.object);
    const auto valid = (entry.x != surface_ray::invalid_primitive) &
                       (identity.primitive >= entry.y);
    inst = select(surface_ray::invalid_primitive, entry.x, valid);
    prim = select(surface_ray::invalid_primitive, identity.primitive - entry.y,
                  valid);
  };
  return {.inst = std::move(inst), .prim = std::move(prim),
          .map = scene->triangle_self_map.get(), .global_prim = identity.primitive};
}

[[nodiscard]] inline TraversalPrimitiveMetadata emit_primitive_metadata(
    const std::shared_ptr<SceneData> &scene,
    Expr<std::uint32_t> instance_id) noexcept {
  UInt resolved_instance_id = instance_id;
  auto instance =
      scene->traversal_instance_buffer->read(resolved_instance_id);
  const auto packed = instance.primitive_kind_and_curve_subdivision;
  return {
      .instance_id = std::move(resolved_instance_id),
      .instance = std::move(instance),
      .primitive_kind = packed & scene_traversal_primitive_kind_mask,
      .curve_subdivision_level = scene->uniform_curve_tag
          ? UInt{*scene->uniform_curve_tag}
          : UInt{packed >> scene_traversal_curve_subdivision_shift}};
}

[[nodiscard]] inline TraversalCurveMetadata emit_curve_metadata(
    const std::shared_ptr<SceneData> &scene,
    Expr<std::uint32_t> instance_id,
    Expr<std::uint32_t> segment_id) noexcept {
  auto primitive = emit_primitive_metadata(scene, instance_id);
  const auto segments = scene->heap->buffer<CurveSegmentGpu>(
      primitive.instance.bindless_base);
  return {.primitive = std::move(primitive),
          .segment = segments.read(segment_id)};
}

[[nodiscard]] inline CurveControlPoints emit_curve_control_points(
    const std::shared_ptr<SceneData> &scene,
    const TraversalCurveMetadata &curve) noexcept {
  return load_curve_control_points(
      scene, curve.primitive.instance.bindless_base,
      curve.primitive.instance.source_object_index,
      curve.primitive.curve_subdivision_level, curve.segment);
}

[[nodiscard]] inline UInt resolve_material_flags(
    const std::shared_ptr<SceneData> &scene,
    const TraversalPrimitiveMetadata &primitive,
    Expr<std::uint32_t> material_slot) noexcept {
  UInt resolved_material_slot = material_slot;
  const auto &instance = primitive.instance;
  UInt flags = scene->traversal_material_flags_buffer->read(
      instance.geometry_material_offset +
      min(resolved_material_slot, instance.geometry_material_count - 1u));
  $if(resolved_material_slot < instance.override_material_count) {
    flags = scene->traversal_material_flags_buffer->read(
        instance.override_material_offset + resolved_material_slot);
  };
  return flags;
}

struct OocProxySlabHit {
  Bool hit{false};
  Float t_enter{0.0f};
};

[[nodiscard]] inline OocProxySlabHit emit_ooc_proxy_aabb_test(
    const std::shared_ptr<SceneData> &scene,
    const Var<luisa::compute::Ray> &object_ray,
    Expr<std::uint32_t> geometry_index) noexcept {
  const auto bounds = scene->ooc_accel_cache->proxy_bounds(geometry_index);
  // Use the candidate's scalar components inside the ray-query callback.
  // Materializing two float3 locals here makes them live across the OOC
  // suspension even though every candidate overwrites all six components.
  const auto &o = object_ray.compressed_origin;
  const auto &d = object_ray.compressed_direction;
  Float t0 = object_ray->t_min();
  Float t1 = object_ray->t_max();
  Bool inside_parallel = true;
  const auto clip_axis = [&](Expr<float> ox, Expr<float> dx,
                             Expr<float> bmin, Expr<float> bmax) noexcept {
    $if(dx == 0.0f) {
      inside_parallel &= (ox >= bmin) & (ox <= bmax);
    }
    $else {
      const auto a = (bmin - ox) / dx;
      const auto b = (bmax - ox) / dx;
      t0 = max(t0, min(a, b));
      t1 = min(t1, max(a, b));
    };
  };
  clip_axis(o[0u], d[0u], bounds.first.x, bounds.second.x);
  clip_axis(o[1u], d[1u], bounds.first.y, bounds.second.y);
  clip_axis(o[2u], d[2u], bounds.first.z, bounds.second.z);
  const Bool hit = inside_parallel & (t0 <= t1) & (t1 >= object_ray->t_min());
  const Float t_enter = min(object_ray->t_max(), max(t0, object_ray->t_min()));
  return {.hit = hit, .t_enter = t_enter};
}

struct ClosestPagingCursor {
  UInt first_geometry{0u};
  UInt missing_geometry{ooc_invalid_geometry};
};

} // namespace psycles::render::detail::traversal
