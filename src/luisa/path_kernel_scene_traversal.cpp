#include <psycles/luisa/device_execution.h>
#include "path_kernel_scene_traversal.h"
#include "path_light_links.h"

#include "curve_intersection.h"
#include "detail/indexed_quad_traversal.h"
#include "detail/triangle_self_map.h"
#include "ooc_accel_cache.h"
#include "path_kernel_curve_primitive.h"
#include "path_kernel_shadow_storage.h"
#include "path_kernel_transitions.h"

#include <psycles/luisa/surface_ray.h>
#include <luisa/dsl/coro_func.h>

namespace psycles::luisa_backend::detail {

ScenePrimitiveIdentity ScenePrimitiveIdentity::invalid() noexcept {
  return {.object = surface_ray::invalid_primitive,
          .primitive = surface_ray::invalid_primitive};
}

Bool ScenePrimitiveIdentity::matches(
    Expr<std::uint32_t> candidate_object,
    Expr<std::uint32_t> candidate_primitive) const noexcept {
  return (object == candidate_object) & (primitive == candidate_primitive);
}

namespace {

template<typename Hit>
[[nodiscard]] std::optional<CurveRibbonProbe> curve_probe(
    const LuisaSceneData &scene, CurveRibbonProbe::Domain domain,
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

void initialize_shadow_intersection(Var<ShadowIntersectionCall> &hit,
                                    Expr<float> miss_distance) noexcept {
  hit->instance = surface_ray::invalid_primitive;
  hit->primitive = surface_ray::invalid_primitive;
  hit->hit_type = static_cast<std::uint32_t>(luisa::compute::HitType::Miss);
  hit->distance = miss_distance;
  hit->barycentric = make_float2(0.0f);
}

// Host-side virtual dispatch selects the storage policy while recording the
// shader AST. No virtual call or weakly typed payload survives on the device.
class ShadowHitStorage {

public:
  virtual ~ShadowHitStorage() noexcept = default;
  [[nodiscard]] virtual Var<ShadowIntersectionCall>
  read(Expr<std::uint32_t> index) const noexcept = 0;
  virtual void write(Expr<std::uint32_t> index,
                     const Var<ShadowIntersectionCall> &hit) noexcept = 0;
  virtual void materialize(Var<ShadowIntersectionBatchCall> &batch,
                           Expr<std::uint32_t> count,
                           Expr<float> miss_distance) const noexcept = 0;
};

class LocalShadowHitStorage final : public ShadowHitStorage {

private:
  Var<ShadowIntersectionBatchCall> _batch;

public:
  explicit LocalShadowHitStorage(Expr<float> miss_distance) noexcept {
    for (auto index = std::size_t{0u};
         index < shadow_intersection_batch_capacity; ++index) {
      initialize_shadow_intersection(
          _batch->hits[static_cast<luisa::uint>(index)], miss_distance);
    }
  }

  LocalShadowHitStorage(const Var<ShadowIntersectionBatchCall> &prior,
                        Expr<float> miss_distance) noexcept : LocalShadowHitStorage{miss_distance} {
    for (std::uint32_t i = 0; i < shadow_intersection_batch_capacity; ++i) {
      $if(i < prior->count) { _batch->hits[i] = prior->hits[i]; };
    }
  }

  [[nodiscard]] Var<ShadowIntersectionCall>
  read(Expr<std::uint32_t> index) const noexcept override {
    return _batch->hits[index];
  }

  void write(Expr<std::uint32_t> index,
             const Var<ShadowIntersectionCall> &hit) noexcept override {
    _batch->hits[index] = hit;
  }

  void materialize(Var<ShadowIntersectionBatchCall> &batch,
                   Expr<std::uint32_t>,
                   Expr<float>) const noexcept override {
    for (auto index = std::size_t{0u};
         index < shadow_intersection_batch_capacity; ++index) {
      batch->hits[static_cast<luisa::uint>(index)] =
          _batch->hits[static_cast<luisa::uint>(index)];
    }
  }
};

class SoAShadowHitStorage final : public ShadowHitStorage {

private:
  const ShadowIntersectionBatchStorage *_storage;
  UInt _invocation;
  UInt _runtime_capacity;

public:
  SoAShadowHitStorage(const ShadowIntersectionBatchStorage *storage,
                      Expr<std::uint32_t> invocation,
                      Expr<std::uint32_t> runtime_capacity) noexcept
      : _storage{storage},
        _invocation{invocation},
        _runtime_capacity{runtime_capacity} {}

  [[nodiscard]] Var<ShadowIntersectionCall>
  read(Expr<std::uint32_t> index) const noexcept override {
    return _storage->read(_invocation, index, _runtime_capacity);
  }

  void write(Expr<std::uint32_t> index,
             const Var<ShadowIntersectionCall> &hit) noexcept override {
    _storage->write(_invocation, index, hit, _runtime_capacity);
  }

  void materialize(Var<ShadowIntersectionBatchCall> &batch,
                   Expr<std::uint32_t> count,
                   Expr<float> miss_distance) const noexcept override {
    for (auto index = std::size_t{0u};
         index < shadow_intersection_batch_capacity; ++index) {
      auto &hit = batch->hits[static_cast<luisa::uint>(index)];
      initialize_shadow_intersection(hit, miss_distance);
      $if(static_cast<std::uint32_t>(index) < count) {
        hit = read(static_cast<std::uint32_t>(index));
      };
    }
  }
};

// A reduction over a candidate prefix is modeled by
// (R, n, m, i): R is the retained set, n the number of accepted candidates,
// m=max(t in R), and i=argmax(t in R). The inductive update either appends
// while |R|<k, rejects t>=m, or replaces R[i] and recomputes (m,i). Thus R is
// exactly the nearest min(n,k) candidates after every prefix, independently
// of candidate enumeration order (apart from unobservable equal-t ties).
class ShadowBatchReducer {

private:
  ShadowHitStorage &_hits;
  UInt _count{0u};
  UInt _total{0u};
  UInt _blocked{0u};
  UInt _replacement_index{0u};
  Float _max_record_distance;

private:
  void update_farthest() noexcept {
    _replacement_index = 0u;
    _max_record_distance = _hits.read(0u)->distance;
    for (auto index = std::size_t{1u};
         index < shadow_intersection_batch_capacity; ++index) {
      const auto distance =
          _hits.read(static_cast<std::uint32_t>(index))->distance;
      const auto farther = distance > _max_record_distance;
      _replacement_index = select(
          _replacement_index, static_cast<std::uint32_t>(index), farther);
      _max_record_distance =
          select(_max_record_distance, distance, farther);
    }
  }

  [[nodiscard]] Bool
  contains(const Var<ShadowIntersectionCall> &candidate) const noexcept {
    Bool duplicate = false;
    for (auto index = std::size_t{0u};
         index < shadow_intersection_batch_capacity; ++index) {
      $if(static_cast<std::uint32_t>(index) < _count) {
        const auto stored = _hits.read(static_cast<std::uint32_t>(index));
        duplicate |= (stored->instance == candidate->instance) &
                     (stored->primitive == candidate->primitive) &
                     (stored->hit_type == candidate->hit_type);
      };
    }
    return duplicate;
  }

  void insert(const Var<ShadowIntersectionCall> &candidate) noexcept {
    constexpr auto capacity =
        static_cast<std::uint32_t>(shadow_intersection_batch_capacity);
    $if(_count < capacity) {
      _hits.write(_count, candidate);
      _count += 1u;
      $if(_count == capacity) { update_farthest(); }
      $else { _replacement_index = _count; };
    }
    $else {
      // Strict comparison retains the first-seen representative for equal-t
      // ties, matching Cycles' bounded replacement rule.
      $if(candidate->distance < _max_record_distance) {
        _hits.write(_replacement_index, candidate);
        update_farthest();
      };
    };
  }

public:
  ShadowBatchReducer(ShadowHitStorage &hits,
                     Expr<float> miss_distance) noexcept
      : _hits{hits}, _max_record_distance{miss_distance} {}

  void restore(Expr<std::uint32_t> count, Expr<std::uint32_t> total) noexcept {
    _count = count;
    _total = total;
    $if(_count == static_cast<std::uint32_t>(shadow_intersection_batch_capacity)) {
      update_farthest();
    };
  }

  template <typename Candidate>
  void reduce(Candidate &query_candidate,
              const Var<ShadowIntersectionCall> &intersection,
              Expr<bool> has_transparent_shadow,
              Expr<std::uint32_t> transparent_maximum) noexcept {
    const auto terminate_blocker = [&]() noexcept {
      if constexpr (requires { query_candidate.commit(intersection->distance); }) {
        query_candidate.commit(intersection->distance);
      } else {
        query_candidate.commit();
      }
      query_candidate.terminate();
    };
    // Stored candidates in _hits[0.._count) are exclusively transparent-shadow
    // primitives, so an opaque candidate can never be a duplicate of any
    // retained hit. Terminate immediately without probing storage.
    $if(!has_transparent_shadow) {
      _blocked = 1u;
      terminate_blocker();
    }
    $else {
      const auto duplicate = contains(intersection);
      $if(!duplicate) {
        _total += 1u;
        $if(_total > transparent_maximum) {
          _blocked = 1u;
          terminate_blocker();
        }
        $else { insert(intersection); };
      };
    };
  }

  [[nodiscard]] Bool blocked() const noexcept { return _blocked != 0u; }

  [[nodiscard]] Var<ShadowIntersectionBatchCall>
  materialize(Expr<float> miss_distance) const noexcept {
    Var<ShadowIntersectionBatchCall> batch;
    _hits.materialize(batch, _count, miss_distance);
    batch->count = _count;
    batch->total = _total;
    batch->blocked = _blocked;
    return batch;
  }

  [[nodiscard]] Var<ShadowIntersectionSummaryCall> summary() const noexcept {
    Var<ShadowIntersectionSummaryCall> result;
    result->count = _count;
    result->total = _total;
    result->blocked = _blocked;
    return result;
  }
};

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

[[nodiscard]] Bool matches_surface(const LuisaSceneData &scene,
                                   const ScenePrimitiveIdentity &identity,
                                   Expr<luisa::uint> object, Expr<luisa::uint> primitive) noexcept {
  return matches_triangle_endpoint(scene.triangle_self_map.get(), identity.object == object,
                                   identity.primitive, primitive);
}

[[nodiscard]] ResolvedTriangleIdentity resolve_excluded_triangle_identity(
    const std::shared_ptr<LuisaSceneData> &scene,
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

class UnifiedSceneTraversalComponent final : public SceneTraversalComponent {

private:
  SceneTraversalStagePlan _plan;
  std::shared_ptr<const CurveRibbonComponent> _ribbons;

  [[nodiscard]] TraversalPrimitiveMetadata emit_primitive_metadata(
      const std::shared_ptr<LuisaSceneData> &scene,
      Expr<std::uint32_t> instance_id) const noexcept {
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

  [[nodiscard]] TraversalCurveMetadata emit_curve_metadata(
      const std::shared_ptr<LuisaSceneData> &scene,
      Expr<std::uint32_t> instance_id,
      Expr<std::uint32_t> segment_id) const noexcept {
    auto primitive = emit_primitive_metadata(scene, instance_id);
    const auto segments = scene->heap->buffer<CurveSegmentGpu>(
        primitive.instance.bindless_base);
    return {.primitive = std::move(primitive),
            .segment = segments.read(segment_id)};
  }

  [[nodiscard]] CurveControlPoints emit_curve_control_points(
      const std::shared_ptr<LuisaSceneData> &scene,
      const TraversalCurveMetadata &curve) const noexcept {
    return load_curve_control_points(
        scene, curve.primitive.instance.bindless_base,
        curve.primitive.instance.cycles_object_index,
        curve.primitive.curve_subdivision_level, curve.segment);
  }

  [[nodiscard]] UInt resolve_material_flags(
      const std::shared_ptr<LuisaSceneData> &scene,
      const TraversalPrimitiveMetadata &primitive,
      Expr<std::uint32_t> material_slot) const noexcept {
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

  [[nodiscard]] OocProxySlabHit emit_ooc_proxy_aabb_test(
      const std::shared_ptr<LuisaSceneData> &scene,
      const Var<luisa::compute::Ray> &object_ray,
      Expr<std::uint32_t> geometry_index) const noexcept {
    const auto bounds = scene->ooc_accel_cache->proxy_bounds(geometry_index);
    const auto o = object_ray->origin();
    const auto d = object_ray->direction();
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
    clip_axis(o.x, d.x, bounds.first.x, bounds.second.x);
    clip_axis(o.y, d.y, bounds.first.y, bounds.second.y);
    clip_axis(o.z, d.z, bounds.first.z, bounds.second.z);
    const Bool hit = inside_parallel & (t0 <= t1) & (t1 >= object_ray->t_min());
    const Float t_enter = min(object_ray->t_max(), max(t0, object_ray->t_min()));
    return {.hit = hit, .t_enter = t_enter};
  }

  struct ClosestPagingCursor {
    UInt first_geometry{0u};
    UInt missing_geometry{ooc_invalid_geometry};
  };

  [[nodiscard]] Var<luisa::compute::CommittedHit>
  trace(const std::shared_ptr<LuisaSceneData> &scene,
        const Var<luisa::compute::Ray> &ray,
        Expr<std::uint32_t> visibility_mask,
        const ScenePrimitiveIdentity &source,
        const ScenePrimitiveIdentity &light,
        bool has_light_exclusion = true,
        ClosestPagingCursor *paging = nullptr) const noexcept {
    if (_plan.primitives.empty()) {
      Var<luisa::compute::CommittedHit> miss;
      miss->inst = surface_ray::invalid_primitive;
      miss->prim = surface_ray::invalid_primitive;
      miss->bary = make_float2(0.0f);
      miss->hit_type =
          static_cast<std::uint32_t>(luisa::compute::HitType::Miss);
      miss->committed_ray_t = ray->t_max();
      return miss;
    }

    std::optional<indexed::Closest> refined;
    if (scene->indexed_quads) { refined.emplace(); }
    const auto finish = [&](auto &&query) {
      auto hit = query.trace();
      if (refined) {
        // Ray queries supply the hardware AABB id for procedural hits.
        // Recover the exact hit only when this block won the whole query.
        $if(hit->is_procedural() & (hit->inst == refined->instance) &
            (hit->prim == refined->block)) {
          hit->prim = refined->triangle;
          hit->bary = refined->bary;
          hit->hit_type = static_cast<std::uint32_t>(luisa::compute::HitType::Surface);
        };
      }
      // CommittedHit identifies a miss through hit_type; its other payload
      // fields are not a portable miss-distance contract (native SPIR-V
      // initializes them to zero). Cycles keeps the original traversal bound
      // when no primitive commits. Establish that scene-traversal invariant
      // here for both closest and closest-shadow consumers.
      hit->committed_ray_t =
          select(hit->committed_ray_t, ray->t_max(), hit->miss());
      return hit;
    };

    const bool has_ooc_proxies =
        _plan.ooc_accel_cache && scene->ooc_accel_cache != nullptr;
    const bool has_procedural = _plan.primitives.curves || has_ooc_proxies || scene->indexed_quads;
    const auto handle_proxy = [&](auto &candidate) {
      const auto geom = scene->instance_buffer->read(candidate.hit()->inst).geometry_index;
      if (paging) {
        $if(geom >= paging->first_geometry) {
          const auto slab = emit_ooc_proxy_aabb_test(scene, candidate.object_ray(), geom);
          $if(slab.hit) { paging->missing_geometry = min(paging->missing_geometry, geom); };
        };
      } else {
        const auto slab = emit_ooc_proxy_aabb_test(scene, candidate.object_ray(), geom);
        $if(slab.hit) { candidate.commit(slab.t_enter); };
      }
    };
    const auto handle_curve_or_proxy =
        [&](auto &candidate) noexcept {
          const auto hit = candidate.hit();
          if (_plan.primitives.curves) {
            auto metadata = emit_primitive_metadata(scene, hit->inst);
            $if(metadata.primitive_kind == geometry_kind_curve) {
              const auto segments = scene->heap->buffer<CurveSegmentGpu>(metadata.instance.bindless_base);
              const TraversalCurveMetadata curve{
                  .primitive = std::move(metadata), .segment = segments.read(hit->prim)};
              const auto object =
                  curve.primitive.instance.cycles_object_index;
              const auto primitive =
                  curve.primitive.instance.cycles_primitive_offset +
                  curve_segment_curve_index(curve.segment);
              const auto excluded =
                  has_light_exclusion
                      ? (source.matches(object, primitive) |
                         light.matches(object, primitive))
                      : source.matches(object, primitive);
              const auto probe = curve_probe(*scene,
                  has_light_exclusion ? CurveRibbonProbe::shadow : CurveRibbonProbe::main,
                  ray, hit, excluded);
              $if(!excluded) {
                // The backend already owns the candidate instance transform.
                // Consume its native object-space traversal ray directly; its
                // unnormalized direction preserves the world-ray parameter t.
                const auto object_ray = candidate.object_ray();
                const auto control_points = emit_curve_control_points(scene, curve);
                const auto intersection =
                    intersect_curve(*_ribbons, scene->curve_models, object_ray, control_points,
                                        curve.primitive.curve_subdivision_level,
                                        probe ? &*probe : nullptr);
                $if(intersection.valid) {
                  candidate.commit(intersection.distance);
                };
              };
            }
            $else {
              if (has_ooc_proxies) {
                handle_proxy(candidate);
              }
            };
          } else if (has_ooc_proxies) {
            handle_proxy(candidate);
          }
        };

    const auto handle_procedural_candidate = [&](auto &candidate) noexcept {
      if (!refined) {
        handle_curve_or_proxy(candidate);
        return;
      }
      const auto hit = candidate.hit();
      const auto instance = scene->traversal_instance_buffer->read(hit->inst);
      const auto base = instance.cycles_primitive_offset;
      const auto kind = instance.primitive_kind_and_curve_subdivision &
                        scene_traversal_primitive_kind_mask;
      $if((kind != geometry_kind_curve) & indexed::is_primitive(*scene, base)) {
        Bool found = false;
        const auto object = instance.cycles_object_index;
        indexed::visit_block(*scene, candidate.object_ray(), base, hit->prim,
            [&](Expr<luisa::uint> tri, Expr<float> t, Expr<luisa::float2> bary, Bool &) {
              const auto prim = base + tri;
              Bool excluded = source.matches(object, prim);
              if (has_light_exclusion) { excluded |= light.matches(object, prim); }
              $if((!excluded) & (t < refined->distance)) {
                refined->triangle = tri;
                refined->bary = bary;
                refined->distance = t;
                found = true;
              };
            },
            &refined->distance);
        $if(found) {
          refined->instance = hit->inst;
          refined->block = hit->prim;
          candidate.commit(refined->distance);
        };
      }
      $else { handle_curve_or_proxy(candidate); };
    };

    const auto handle_procedural = [&](auto &c) noexcept {
      if (has_light_exclusion && scene->has_shadow_links) {
        $if(!excluded_shadow_instance(*scene, light.object, c.hit()->inst)) {
          handle_procedural_candidate(c);
        };
      } else {
        handle_procedural_candidate(c);
      }
    };
    if (_plan.primitives.triangles &&
        scene->traversal_object_instance_buffer.has_value()) {
      if (!has_light_exclusion) {
        const auto src = resolve_excluded_triangle_identity(scene, source);
        const auto handle_excluded_src =
            [&](auto &candidate) noexcept {
              const auto hit = candidate.hit();
              $if(!src.matches(hit->inst, hit->prim)) {
                candidate.commit();
              };
            };
        if (has_procedural) {
          return finish(
              scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
                  .on_surface_candidate(handle_excluded_src)
                  .on_procedural_candidate(handle_procedural));
        }
        Var<luisa::compute::CommittedHit> result;
        $if(src.inst == surface_ray::invalid_primitive) {
          const auto surface_hit =
              scene->accel->intersect(ray, {.visibility_mask = visibility_mask});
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
          result = finish(
              scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
                  .on_surface_candidate(handle_excluded_src));
        };
        return result;
      }
      const auto src = resolve_excluded_triangle_identity(scene, source);
      const auto dst = resolve_excluded_triangle_identity(scene, light);
      const auto handle_excluded_both =
          [&](auto &candidate) noexcept {
            const auto hit = candidate.hit();
            Bool excluded = src.matches(hit->inst, hit->prim) |
                            dst.matches(hit->inst, hit->prim);
            if (scene->has_shadow_links) {
              excluded |= excluded_shadow_instance(*scene, light.object, hit->inst);
            }
            $if(!excluded) { candidate.commit(); };
          };
      if (has_procedural) {
        return finish(
            scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate(handle_excluded_both)
                .on_procedural_candidate(handle_procedural));
      }
      return finish(
          scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
              .on_surface_candidate(handle_excluded_both));
    }

    const Bool has_any_exclusion =
        has_light_exclusion
            ? ((source.primitive != surface_ray::invalid_primitive) |
               (light.primitive != surface_ray::invalid_primitive))
            : (source.primitive != surface_ray::invalid_primitive);
    const auto handle_surface =
        [&](auto &candidate) noexcept {
          $if(!has_any_exclusion & !Bool{has_light_exclusion && scene->has_shadow_links}) {
            candidate.commit();
          }
          $else {
            const auto hit = candidate.hit();
            const auto metadata = emit_primitive_metadata(scene, hit->inst);
            const auto object = metadata.instance.cycles_object_index;
            const auto primitive =
                metadata.instance.cycles_primitive_offset + hit->prim;
            const auto excluded =
                has_light_exclusion
                    ? (matches_surface(*scene, source, object, primitive) |
                       matches_surface(*scene, light, object, primitive))
                    : matches_surface(*scene, source, object, primitive);
            if (has_light_exclusion && scene->has_shadow_links) {
              $if(!excluded & !excludes_light_path(*scene, light.object, object, true)) {
                candidate.commit();
              };
            } else {
              $if(!excluded) { candidate.commit(); };
            }
          };
        };

    if (_plan.primitives.triangles && has_procedural) {
      return finish(
          scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
              .on_surface_candidate(handle_surface)
              .on_procedural_candidate(handle_procedural));
    }
    if (_plan.primitives.triangles) {
      return finish(
          scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
              .on_surface_candidate(handle_surface));
    }
    return finish(
        scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
            .on_procedural_candidate(handle_procedural));
  }

  static Bool matches_consumed_triangle(Expr<luisa::uint2> previous,
                                        Expr<luisa::uint> instance, Expr<luisa::uint> primitive) noexcept {
    return (previous.x == instance) & (previous.y == primitive);
  }

  struct ShadowGeometryInterval {
    UInt first;
    UInt end;
    UInt retained_count;
    UInt retained_total;
  };

  [[nodiscard]] Var<ShadowIntersectionSummaryCall> reduce_shadow_candidates(
      const std::shared_ptr<LuisaSceneData> &scene,
      const Var<luisa::compute::Ray> &ray, Expr<std::uint32_t> visibility_mask,
      const ScenePrimitiveIdentity &source, const ScenePrimitiveIdentity &light,
      Expr<luisa::uint2> previous_triangle, Expr<std::uint32_t> transparent_maximum,
      ShadowHitStorage &hit_storage,
      const ShadowGeometryInterval *interval = nullptr) const noexcept {
    ShadowBatchReducer reducer{hit_storage, ray->t_max()};
    if (interval) { reducer.restore(interval->retained_count, interval->retained_total); }
    if (_plan.primitives.empty()) {
      return reducer.summary();
    }

    if (!interval && can_use_fast_triangle_shadow(scene)) {
      const auto src = resolve_excluded_triangle_identity(scene, source);
      const auto dst = resolve_excluded_triangle_identity(scene, light);
      if (!scene->has_transparent_shadow_materials) {
        const auto handle_opaque_shadow =
            [&](auto &candidate) noexcept {
              const auto hit = candidate.hit();
              const auto excluded =
                  src.matches(hit->inst, hit->prim) |
                  dst.matches(hit->inst, hit->prim) |
                  matches_consumed_triangle(previous_triangle, hit->inst, hit->prim);
              $if(!excluded) {
                candidate.commit();
                candidate.terminate();
              };
            };
        const auto any_hit =
            scene->accel->traverse_any(ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate(handle_opaque_shadow)
                .trace();
        Var<ShadowIntersectionSummaryCall> result;
        result->count = 0u;
        result->total = 0u;
        result->blocked = select(0u, 1u, !any_hit->miss());
        return result;
      }

      const auto opacity_words =
          Expr<Buffer<luisa::uint>>{*scene->traversal_shadow_opacity_buffer};
      const auto handle_fast_surface =
          [&](auto &candidate) noexcept {
            const auto hit = candidate.hit();
            const auto excluded =
                src.matches(hit->inst, hit->prim) |
                dst.matches(hit->inst, hit->prim) |
                matches_consumed_triangle(previous_triangle, hit->inst, hit->prim);
            $if(!excluded) {
              const auto code = opacity_words.read(hit->inst);
              Bool has_transparent = code != 0u;
              if (scene->has_mixed_shadow_opacity_instances) {
                has_transparent = code == ~0u;
                $if((code != 0u) & (code != ~0u)) {
                  const auto word =
                      opacity_words.read(code + (hit->prim >> 5u));
                  has_transparent = ((word >> (hit->prim & 31u)) & 1u) != 0u;
                };
              }
              Var<ShadowIntersectionCall> intersection;
              intersection->instance = hit->inst;
              intersection->primitive = hit->prim;
              intersection->hit_type =
                  static_cast<std::uint32_t>(luisa::compute::HitType::Surface);
              intersection->distance = hit->committed_ray_t;
              intersection->barycentric = hit->bary;
              reducer.reduce(candidate, intersection, has_transparent,
                             transparent_maximum);
            };
          };
      const auto ignored =
          scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
              .on_surface_candidate(handle_fast_surface)
              .trace();
      static_cast<void>(ignored);
      return reducer.summary();
    }

    const bool fast_surface_identity =
        _plan.primitives.triangles &&
        scene->traversal_object_instance_buffer.has_value();
    std::optional<ResolvedTriangleIdentity> fast_src;
    std::optional<ResolvedTriangleIdentity> fast_dst;
    if (fast_surface_identity) {
      fast_src.emplace(resolve_excluded_triangle_identity(scene, source));
      fast_dst.emplace(resolve_excluded_triangle_identity(scene, light));
    }

    const auto handle_surface =
        [&](auto &candidate) noexcept {
          const auto hit = candidate.hit();
          Bool excluded = false;
          std::optional<TraversalPrimitiveMetadata> fallback_metadata;
          if (fast_surface_identity) {
            excluded =
                fast_src->matches(hit->inst, hit->prim) |
                fast_dst->matches(hit->inst, hit->prim);
          } else {
            fallback_metadata.emplace(emit_primitive_metadata(scene, hit->inst));
            const auto object = fallback_metadata->instance.cycles_object_index;
            const auto primitive =
                fallback_metadata->instance.cycles_primitive_offset + hit->prim;
            excluded = matches_surface(*scene, source, object, primitive) |
                       matches_surface(*scene, light, object, primitive);
          }
          excluded |= matches_consumed_triangle(previous_triangle, hit->inst, hit->prim);
          $if(!excluded) {
            if (_plan.ooc_accel_cache && scene->ooc_accel_cache != nullptr) {
              scene->ooc_accel_cache->record_resident_hit(
                  scene->instance_buffer->read(hit->inst).geometry_index);
            }
            Bool has_transparent = false;
            if (scene->traversal_shadow_opacity_buffer.has_value()) {
              if (scene->has_transparent_shadow_materials) {
                const auto opacity_words = Expr<Buffer<luisa::uint>>{
                    *scene->traversal_shadow_opacity_buffer};
                const auto code = opacity_words.read(hit->inst);
                has_transparent = code != 0u;
                if (scene->has_mixed_shadow_opacity_instances) {
                  has_transparent = code == ~0u;
                  $if((code != 0u) & (code != ~0u)) {
                    const auto word =
                        opacity_words.read(code + (hit->prim >> 5u));
                    has_transparent = ((word >> (hit->prim & 31u)) & 1u) != 0u;
                  };
                }
              }
            } else {
              const auto metadata = fallback_metadata.has_value()
                                        ? *fallback_metadata
                                        : emit_primitive_metadata(scene, hit->inst);
              const auto material_slot = scene->heap
                                             ->buffer<luisa::uint>(
                                                 metadata.instance.bindless_base +
                                                 4u)
                                             .read(hit->prim);
              const auto material_flags =
                  resolve_material_flags(scene, metadata, material_slot);
              has_transparent =
                  (material_flags & material_flag_has_transparent_shadow) != 0u;
            }
            Var<ShadowIntersectionCall> intersection;
            intersection->instance = hit->inst;
            intersection->primitive = hit->prim;
            intersection->hit_type =
                static_cast<std::uint32_t>(luisa::compute::HitType::Surface);
            intersection->distance = hit->committed_ray_t;
            intersection->barycentric = hit->bary;
            reducer.reduce(candidate, intersection, has_transparent,
                           transparent_maximum);
          };
        };
    const bool has_ooc_proxies =
        !interval && _plan.ooc_accel_cache && scene->ooc_accel_cache != nullptr;
    const bool has_procedural = _plan.primitives.curves || has_ooc_proxies || scene->indexed_quads;
    std::optional<UInt> ooc_miss_geom;
    if (has_ooc_proxies) {
      ooc_miss_geom.emplace(ooc_invalid_geometry);
    }
    const auto record_ooc_shadow_proxy =
        [&](auto &candidate,
            Expr<std::uint32_t> inst_idx) noexcept {
          if (!has_ooc_proxies) {
            return;
          }
          const auto geom_idx =
              scene->instance_buffer->read(inst_idx).geometry_index;
          const auto slab =
              emit_ooc_proxy_aabb_test(scene, candidate.object_ray(), geom_idx);
          $if(slab.hit) {
            *ooc_miss_geom = select(*ooc_miss_geom, geom_idx,
                                    *ooc_miss_geom == ooc_invalid_geometry);
          };
        };
    const auto handle_curve_or_proxy = [&](auto
                                           &candidate) noexcept {
      const auto hit = candidate.hit();
      if (_plan.primitives.curves) {
        auto metadata = emit_primitive_metadata(scene, hit->inst);
        $if(metadata.primitive_kind == geometry_kind_curve) {
          const auto segments = scene->heap->buffer<CurveSegmentGpu>(
              metadata.instance.bindless_base);
          const TraversalCurveMetadata curve{
              .primitive = std::move(metadata), .segment = segments.read(hit->prim)};
          const auto object = curve.primitive.instance.cycles_object_index;
          const auto primitive =
              curve.primitive.instance.cycles_primitive_offset +
              curve_segment_curve_index(curve.segment);
          const auto excluded = source.matches(object, primitive) |
                                light.matches(object, primitive);
          const auto probe = curve_probe(*scene, CurveRibbonProbe::shadow, ray, hit, excluded);
          $if(!excluded) {
            const auto object_ray = candidate.object_ray();
            const auto control_points = emit_curve_control_points(scene, curve);
            const auto exact =
                intersect_curve(*_ribbons, scene->curve_models, object_ray, control_points,
                                    curve.primitive.curve_subdivision_level,
                                    probe ? &*probe : nullptr);
            $if(exact.valid) {
              const auto material_slot =
                  scene->heap
                      ->buffer<luisa::uint>(
                          curve.primitive.instance.bindless_base + 4u)
                      .read(curve_segment_curve_index(curve.segment));
              const auto material_flags = resolve_material_flags(
                  scene, curve.primitive, material_slot);
              Var<ShadowIntersectionCall> intersection;
              intersection->instance = hit->inst;
              intersection->primitive = hit->prim;
              intersection->hit_type =
                  static_cast<std::uint32_t>(luisa::compute::HitType::Procedural);
              intersection->distance = exact.distance;
              intersection->barycentric = make_float2(exact.u, exact.v);
              reducer.reduce(
                  candidate, intersection,
                  (material_flags & material_flag_has_transparent_shadow) != 0u,
                  transparent_maximum);
            };
          };
        }
        $else {
          record_ooc_shadow_proxy(candidate, hit->inst);
        };
      } else {
        record_ooc_shadow_proxy(candidate, hit->inst);
      }
    };

    const auto handle_procedural = [&](auto &candidate) noexcept {
      if (!scene->indexed_quads) {
        handle_curve_or_proxy(candidate);
        return;
      }
      const auto hit = candidate.hit();
      const auto metadata = emit_primitive_metadata(scene, hit->inst);
      const auto base = metadata.instance.cycles_primitive_offset;
      $if((metadata.primitive_kind != geometry_kind_curve) &
          indexed::is_primitive(*scene, base)) {
        const auto object = metadata.instance.cycles_object_index;
        const auto flags = resolve_material_flags(scene, metadata, 0u);
        const auto transparent = (flags & material_flag_has_transparent_shadow) != 0u;
        indexed::visit_block(*scene, candidate.object_ray(), base, hit->prim,
            [&](Expr<luisa::uint> tri, Expr<float> t, Expr<luisa::float2> bary, Bool &stop) {
              const auto prim = base + tri;
              const auto excluded = source.matches(object, prim) | light.matches(object, prim) |
                                    matches_consumed_triangle(previous_triangle, hit->inst, tri);
              $if(!excluded) {
                Var<ShadowIntersectionCall> intersection;
                intersection->instance = hit->inst;
                intersection->primitive = tri;
                intersection->hit_type = static_cast<std::uint32_t>(luisa::compute::HitType::Surface);
                intersection->distance = t;
                intersection->barycentric = bary;
                reducer.reduce(candidate, intersection, transparent, transparent_maximum);
                stop = reducer.blocked();
              };
            });
      }
      $else { handle_curve_or_proxy(candidate); };
    };

    const auto within_interval = [&](auto &&handle, auto &candidate) {
      // Reject excluded blockers before testing opacity, inserting into the
      // transparent batch, or requesting an otherwise unnecessary OOC BLAS.
      const auto accept = [&] {
        if (scene->has_shadow_links) {
          $if(!excluded_shadow_instance(*scene, light.object, candidate.hit()->inst)) {
            handle(candidate);
          };
        } else {
          handle(candidate);
        }
      };
      if (interval) {
        const auto g = scene->instance_buffer->read(candidate.hit()->inst).geometry_index;
        $if((g >= interval->first) & (g < interval->end)) { accept(); };
      } else {
        accept();
      }
    };
    const auto surface_in_range = [&](auto &c) {
      within_interval(handle_surface, c);
    };
    const auto procedural_in_range = [&](auto &c) {
      if (interval && _plan.primitives.curves && scene->curve_profile) {
        const auto hit = c.hit();
        const auto g = scene->instance_buffer->read(hit->inst).geometry_index;
        $if((g < interval->first) | (g >= interval->end)) {
          const auto metadata = emit_primitive_metadata(scene, hit->inst);
          static_cast<void>(curve_probe(*scene, CurveRibbonProbe::shadow, ray, hit,
              metadata.primitive_kind == geometry_kind_curve, CurveRibbonProbe::outside_interval));
        };
      }
      within_interval(handle_procedural, c);
    };
    if (_plan.primitives.triangles && has_procedural) {
      const auto ignored =
          scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
              .on_surface_candidate(surface_in_range)
              .on_procedural_candidate(procedural_in_range)
              .trace();
      static_cast<void>(ignored);
    } else if (_plan.primitives.triangles) {
      const auto ignored =
          scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
              .on_surface_candidate(surface_in_range)
              .trace();
      static_cast<void>(ignored);
    } else {
      const auto ignored =
          scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
              .on_procedural_candidate(procedural_in_range)
              .trace();
      static_cast<void>(ignored);
    }
    auto out_summary = reducer.summary();
    if (has_ooc_proxies) {
      $if((out_summary->blocked == 0u) &
          (*ooc_miss_geom != ooc_invalid_geometry)) {
        out_summary->blocked = shadow_result_ooc_miss;
        out_summary->total = *ooc_miss_geom;
      };
    }
    return out_summary;
  }

  [[nodiscard]] static bool is_cpu_scene(
      const std::shared_ptr<LuisaSceneData> &scene) noexcept {
    if (!scene || !static_cast<bool>(scene->device)) {
      return false;
    }
    return execution_policy(scene->device).is_cpu();
  }

  [[nodiscard]] bool can_use_fast_triangle_shadow(
      const std::shared_ptr<LuisaSceneData> &scene) const noexcept {
    return !scene->indexed_quads && !scene->has_shadow_links && _plan.primitives.triangles && !_plan.primitives.curves &&
           scene->traversal_object_instance_buffer.has_value() &&
           scene->traversal_shadow_opacity_buffer.has_value();
  }

  [[nodiscard]] bool can_use_fast_shadow_collect(
      const std::shared_ptr<LuisaSceneData> &scene) const noexcept {
    return !scene->indexed_quads && !scene->has_shadow_links && _plan.primitives.triangles &&
           (!_plan.primitives.curves || is_cpu_scene(scene)) &&
           scene->traversal_object_instance_buffer.has_value() &&
           scene->traversal_shadow_opacity_buffer.has_value();
  }

  [[nodiscard]] Var<CompactTriangleShadowState> reduce_triangle_shadow_fast(
      const std::shared_ptr<LuisaSceneData> &scene,
      const Var<luisa::compute::Ray> &ray, Expr<std::uint32_t> visibility_mask,
      const ScenePrimitiveIdentity &source, const ScenePrimitiveIdentity &light,
      Expr<luisa::uint2> previous_triangle, Expr<std::uint32_t> transparent_maximum,
      UInt *ooc_miss_geometry = nullptr) const noexcept {
    const bool cpu_unordered_shadow = is_cpu_scene(scene);
    const bool cpu_occluded_shadow = is_cpu_scene(scene);
    const bool has_curves = _plan.primitives.curves;
    const bool has_ooc_proxies =
        _plan.ooc_accel_cache && scene->ooc_accel_cache != nullptr;
    std::optional<UInt> local_ooc_miss;
    if (has_ooc_proxies) {
      local_ooc_miss.emplace(ooc_invalid_geometry);
    }
    const auto record_resident_hit = [&](Expr<std::uint32_t> inst_idx) noexcept {
      if (has_ooc_proxies) {
        scene->ooc_accel_cache->record_resident_hit(
            scene->instance_buffer->read(inst_idx).geometry_index);
      }
    };
    const auto handle_ooc_proxy =
        [&](auto &candidate) noexcept {
          if (!has_ooc_proxies) {
            return;
          }
          const auto hit = candidate.hit();
          const auto geom_idx =
              scene->instance_buffer->read(hit->inst).geometry_index;
          const auto slab = emit_ooc_proxy_aabb_test(
              scene, candidate.object_ray(), geom_idx);
          $if(slab.hit) {
            *local_ooc_miss = select(*local_ooc_miss, geom_idx,
                                     *local_ooc_miss == ooc_invalid_geometry);
          };
        };
    Var<CompactTriangleShadowState> state;
    state->packed_state = 0u;
    state->max_dist = ray->t_max();
    const auto propagate_ooc_miss = [&]() noexcept {
      if (has_ooc_proxies && ooc_miss_geometry != nullptr) {
        const Bool blocked = ((state->packed_state >> 5u) & 1u) != 0u;
        $if((!blocked) & (*local_ooc_miss != ooc_invalid_geometry)) {
          *ooc_miss_geometry = *local_ooc_miss;
        };
      }
    };
    const auto terminate_opaque_candidate =
        [&](auto &candidate) noexcept {
          if (has_ooc_proxies) {
            state->packed_state |= (1u << 5u);
            if (cpu_occluded_shadow) {
              candidate.commit();
            }
            candidate.terminate();
          } else {
            candidate.commit();
            candidate.terminate();
          }
        };
    if (!scene->has_transparent_shadow_materials && !has_curves) {
      const auto src = resolve_excluded_triangle_identity(scene, source);
      const auto dst = resolve_excluded_triangle_identity(scene, light);
      const auto handle_opaque_shadow =
          [&](auto &candidate) noexcept {
            const auto hit = candidate.hit();
            const auto excluded =
                src.matches(hit->inst, hit->prim) |
                dst.matches(hit->inst, hit->prim) |
                matches_consumed_triangle(previous_triangle, hit->inst, hit->prim);
            $if(!excluded) {
              record_resident_hit(hit->inst);
              terminate_opaque_candidate(candidate);
            };
          };
      if (cpu_unordered_shadow) {
        if (has_ooc_proxies) {
          const auto ignored =
              scene->accel
                  ->traverse(ray, {.visibility_mask = visibility_mask})
                  .on_surface_candidate(handle_opaque_shadow)
                  .on_procedural_candidate(handle_ooc_proxy)
                  .trace();
          static_cast<void>(ignored);
        } else {
          const Bool bypass_excl =
              (src.inst == surface_ray::invalid_primitive) &
              (dst.inst == surface_ray::invalid_primitive) &
              (previous_triangle.x == surface_ray::invalid_primitive);
          Bool occluded = false;
          $if(bypass_excl & (ray->t_min() == 0.0f)) {
            occluded = scene->accel->intersect_any(
                ray, {.visibility_mask = visibility_mask});
          }
          $else {
            const auto any_hit =
                scene->accel
                    ->traverse_any(ray, {.visibility_mask = visibility_mask})
                    .on_surface_candidate(handle_opaque_shadow)
                    .trace();
            occluded = !any_hit->miss();
          };
          state->packed_state = select(0u, 1u << 5u, occluded);
        }
        propagate_ooc_miss();
        return state;
      }
      if (has_ooc_proxies) {
        const auto ignored =
            scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate(handle_opaque_shadow)
                .on_procedural_candidate(handle_ooc_proxy)
                .trace();
        static_cast<void>(ignored);
      } else {
        const auto any_hit =
            scene->accel->traverse_any(ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate(handle_opaque_shadow)
                .trace();
        state->packed_state = select(0u, 1u << 5u, !any_hit->miss());
      }
      propagate_ooc_miss();
      return state;
    }
    const auto src = resolve_excluded_triangle_identity(scene, source);
    const auto dst = resolve_excluded_triangle_identity(scene, light);

    const UInt max_trans = transparent_maximum;
    const auto opacity_words =
        Expr<Buffer<luisa::uint>>{*scene->traversal_shadow_opacity_buffer};
    constexpr auto capacity =
        static_cast<std::uint32_t>(shadow_intersection_batch_capacity);
    const auto recompute_farthest = [&]() noexcept {
      UInt rep = 0u;
      Float farthest = state->dist[0u];
      for (auto i = std::size_t{1u}; i < capacity; ++i) {
        const auto d = state->dist[static_cast<std::uint32_t>(i)];
        const auto f = d > farthest;
        rep = select(rep, static_cast<std::uint32_t>(i), f);
        farthest = select(farthest, d, f);
      }
      state->max_dist = farthest;
      state->packed_state =
          (state->packed_state & ~(3u << 3u)) | (rep << 3u);
    };
    const auto record_transparent_hit =
        [&](auto &candidate, Expr<std::uint32_t> hit_inst,
            Expr<std::uint32_t> hit_prim, Expr<float> hit_dist,
            Expr<luisa::float2> hit_bary, bool is_procedural_hit) noexcept {
          const auto cur_count = state->packed_state & 7u;
          Bool duplicate = false;
          for (auto index = std::size_t{0u};
               index < shadow_intersection_batch_capacity; ++index) {
            const auto idx = static_cast<std::uint32_t>(index);
            duplicate |= (idx < cur_count) &
                         (state->inst[idx] == hit_inst) &
                         (state->prim[idx] == hit_prim);
          }
          $if(!duplicate) {
            const auto next_total =
                ((state->packed_state >> 6u) & 0x3fffffu) + 1u;
            state->packed_state =
                (state->packed_state & 0xf000003fu) | (next_total << 6u);
            $if(next_total > max_trans) {
              state->packed_state |= (1u << 5u);
              if (cpu_occluded_shadow) {
                if constexpr (requires { candidate.commit(hit_dist); }) {
                  candidate.commit(hit_dist);
                } else {
                  candidate.commit();
                }
              }
              candidate.terminate();
            }
            $else {
              $if(cur_count < capacity) {
                state->inst[cur_count] = hit_inst;
                state->prim[cur_count] = hit_prim;
                state->dist[cur_count] = hit_dist;
                state->bx[cur_count] = hit_bary.x;
                state->by[cur_count] = hit_bary.y;
                if (has_curves) {
                  const UInt proc_bit = 1u << (28u + cur_count);
                  if (is_procedural_hit) {
                    state->packed_state |= proc_bit;
                  } else {
                    state->packed_state &= ~proc_bit;
                  }
                }
                const auto next_count = cur_count + 1u;
                state->packed_state =
                    (state->packed_state & ~7u) | next_count;
                $if(next_count == capacity) { recompute_farthest(); }
                $else {
                  state->packed_state =
                      (state->packed_state & ~(3u << 3u)) |
                      ((next_count & 3u) << 3u);
                };
              }
              $else {
                $if(hit_dist < state->max_dist) {
                  const auto rep = (state->packed_state >> 3u) & 3u;
                  state->inst[rep] = hit_inst;
                  state->prim[rep] = hit_prim;
                  state->dist[rep] = hit_dist;
                  state->bx[rep] = hit_bary.x;
                  state->by[rep] = hit_bary.y;
                  if (has_curves) {
                    const UInt proc_bit = 1u << (28u + rep);
                    if (is_procedural_hit) {
                      state->packed_state |= proc_bit;
                    } else {
                      state->packed_state &= ~proc_bit;
                    }
                  }
                  recompute_farthest();
                };
              };
            };
          };
        };

    const auto handle_transparent_shadow =
        [&](auto &candidate) noexcept {
          const auto hit = candidate.hit();
          const auto excluded =
              src.matches(hit->inst, hit->prim) |
              dst.matches(hit->inst, hit->prim) |
              matches_consumed_triangle(previous_triangle, hit->inst, hit->prim);
          $if(!excluded) {
            if (_plan.ooc_accel_cache && scene->ooc_accel_cache != nullptr) {
              scene->ooc_accel_cache->record_resident_hit(
                  scene->instance_buffer->read(hit->inst).geometry_index);
            }
            Bool has_transparent = false;
            if (scene->has_transparent_shadow_materials) {
              const auto code = opacity_words.read(hit->inst);
              has_transparent = code != 0u;
              if (scene->has_mixed_shadow_opacity_instances) {
                has_transparent = code == ~0u;
                $if((code != 0u) & (code != ~0u)) {
                  const auto word =
                      opacity_words.read(code + (hit->prim >> 5u));
                  has_transparent =
                      ((word >> (hit->prim & 31u)) & 1u) != 0u;
                };
              }
            }
            $if(!has_transparent) {
              state->packed_state |= (1u << 5u);
              if (cpu_occluded_shadow) {
                candidate.commit();
              }
              candidate.terminate();
            }
            $else {
              record_transparent_hit(candidate, hit->inst, hit->prim,
                                     hit->committed_ray_t, hit->bary, false);
            };
          };
        };

    if (has_curves) {
      const auto handle_procedural_shadow =
          [&](auto &candidate) noexcept {
            const auto hit = candidate.hit();
            const auto curve = emit_curve_metadata(scene, hit->inst, hit->prim);
            $if(curve.primitive.primitive_kind == geometry_kind_curve) {
              const auto object = curve.primitive.instance.cycles_object_index;
              const auto primitive =
                  curve.primitive.instance.cycles_primitive_offset +
                  curve_segment_curve_index(curve.segment);
              const auto excluded = source.matches(object, primitive) |
                                    light.matches(object, primitive);
              const auto probe = curve_probe(*scene, CurveRibbonProbe::shadow, ray, hit, excluded);
              $if(!excluded) {
                const auto object_ray = candidate.object_ray();
                const auto control_points =
                    emit_curve_control_points(scene, curve);
                const auto exact =
                    intersect_curve(*_ribbons, scene->curve_models, object_ray, control_points,
                                        curve.primitive.curve_subdivision_level,
                                        probe ? &*probe : nullptr);
                $if(exact.valid) {
                  Bool has_transparent = false;
                  if (scene->has_transparent_shadow_materials) {
                    const auto material_slot =
                        scene->heap
                            ->buffer<luisa::uint>(
                                curve.primitive.instance.bindless_base + 4u)
                            .read(curve_segment_curve_index(curve.segment));
                    const auto material_flags = resolve_material_flags(
                        scene, curve.primitive, material_slot);
                    has_transparent =
                        (material_flags & material_flag_has_transparent_shadow) !=
                        0u;
                  }
                  $if(!has_transparent) {
                    state->packed_state |= (1u << 5u);
                    if (cpu_occluded_shadow) {
                      candidate.commit(exact.distance);
                    }
                    candidate.terminate();
                  }
                  $else {
                    record_transparent_hit(
                        candidate, hit->inst, hit->prim, exact.distance,
                        make_float2(exact.u, exact.v), true);
                  };
                };
              };
            }
            $else {
              handle_ooc_proxy(candidate);
            };
          };
      if (cpu_occluded_shadow && !has_ooc_proxies) {
        const auto ignored =
            scene->accel
                ->traverse_any(ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate(handle_transparent_shadow)
                .on_procedural_candidate(handle_procedural_shadow)
                .trace();
        static_cast<void>(ignored);
      } else {
        const auto ignored =
            scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate(handle_transparent_shadow)
                .on_procedural_candidate(handle_procedural_shadow)
                .trace();
        static_cast<void>(ignored);
      }
      propagate_ooc_miss();
      return state;
    }

    $if(max_trans == 0u) {
      const auto handle_zero_trans_shadow =
          [&](auto &candidate) noexcept {
            const auto hit = candidate.hit();
            const auto excluded =
                src.matches(hit->inst, hit->prim) |
                dst.matches(hit->inst, hit->prim) |
                matches_consumed_triangle(previous_triangle, hit->inst, hit->prim);
            $if(!excluded) {
              record_resident_hit(hit->inst);
              terminate_opaque_candidate(candidate);
            };
          };
      if (has_ooc_proxies) {
        const auto ignored =
            scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate(handle_zero_trans_shadow)
                .on_procedural_candidate(handle_ooc_proxy)
                .trace();
        static_cast<void>(ignored);
      } else {
        const auto any_hit =
            scene->accel->traverse_any(ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate(handle_zero_trans_shadow)
                .trace();
        state->packed_state = select(0u, 1u << 5u, !any_hit->miss());
      }
    }
    $else {
      if (has_ooc_proxies) {
        const auto ignored =
            scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate(handle_transparent_shadow)
                .on_procedural_candidate(handle_ooc_proxy)
                .trace();
        static_cast<void>(ignored);
      } else if (cpu_occluded_shadow) {
        const auto ignored =
            scene->accel
                ->traverse_any(ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate(handle_transparent_shadow)
                .trace();
        static_cast<void>(ignored);
      } else {
        const auto ignored =
            scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate(handle_transparent_shadow)
                .trace();
        static_cast<void>(ignored);
      }
    };
    propagate_ooc_miss();
    return state;
  }

  [[nodiscard]] Bool trace_ambient_occlusion(
      const std::shared_ptr<LuisaSceneData> &scene,
      const Var<luisa::compute::Ray> &ray,
      const ScenePrimitiveIdentity &source,
      Expr<bool> only_local,
      UInt *ooc_miss_geometry) const noexcept {
    const bool check_ooc_global_ao =
        _plan.ooc_accel_cache && scene->ooc_accel_cache != nullptr &&
        ooc_miss_geometry != nullptr;
    if (!scene->indexed_quads && _plan.primitives.triangles && !_plan.primitives.curves &&
        scene->traversal_object_instance_buffer.has_value()) {
      Bool occluded = false;
      const auto src = resolve_excluded_triangle_identity(scene, source);
      $if(only_local) {
        if (scene->ambient_occlusion_local_accel) {
          const auto handle_local_ao =
              [&](auto &candidate) noexcept {
                const auto hit = candidate.hit();
                const auto primary_instance =
                    (*scene->ambient_occlusion_local_accel)
                        ->instance_user_id(hit->inst);
                const auto accepted =
                    (primary_instance == src.inst) & !src.matches(primary_instance, hit->prim);
                $if(accepted) {
                  candidate.commit();
                  candidate.terminate();
                };
              };
          const auto any_hit =
              (*scene->ambient_occlusion_local_accel)
                  ->traverse_any(ray, {.visibility_mask = 0xffu})
                  .on_surface_candidate(handle_local_ao)
                  .trace();
          occluded = !any_hit->miss();
        }
      }
      $else {
        const auto handle_global_ao =
            [&](auto &candidate) noexcept {
              const auto hit = candidate.hit();
              $if(!src.matches(hit->inst, hit->prim)) {
                candidate.commit();
                candidate.terminate();
              };
            };
        if (check_ooc_global_ao) {
          UInt local_ooc_miss = ooc_invalid_geometry;
          const auto handle_global_ao_ooc_surface =
              [&](auto &candidate) noexcept {
                const auto hit = candidate.hit();
                $if(!src.matches(hit->inst, hit->prim)) {
                  occluded = true;
                  if (is_cpu_scene(scene)) {
                    candidate.commit();
                  }
                  candidate.terminate();
                };
              };
          const auto handle_global_ao_ooc =
              [&](auto &candidate) noexcept {
                const auto hit = candidate.hit();
                const auto geom_idx =
                    scene->instance_buffer->read(hit->inst).geometry_index;
                const auto slab = emit_ooc_proxy_aabb_test(
                    scene, candidate.object_ray(), geom_idx);
                $if(slab.hit) {
                  local_ooc_miss = select(local_ooc_miss, geom_idx,
                                          local_ooc_miss == ooc_invalid_geometry);
                };
              };
          const auto ignored =
              scene->accel
                  ->traverse(ray, {.visibility_mask = shadow_visibility})
                  .on_surface_candidate(handle_global_ao_ooc_surface)
                  .on_procedural_candidate(handle_global_ao_ooc)
                  .trace();
          static_cast<void>(ignored);
          $if((!occluded) & (local_ooc_miss != ooc_invalid_geometry)) {
            *ooc_miss_geometry = select(
                *ooc_miss_geometry, local_ooc_miss,
                *ooc_miss_geometry == ooc_invalid_geometry);
          };
        } else {
          const auto any_hit =
              scene->accel
                  ->traverse_any(ray, {.visibility_mask = shadow_visibility})
                  .on_surface_candidate(handle_global_ao)
                  .trace();
          occluded = !any_hit->miss();
        }
      };
      return occluded;
    }

    Bool occluded = false;
    std::optional<UInt> local_ooc_miss;
    if (check_ooc_global_ao) {
      local_ooc_miss.emplace(ooc_invalid_geometry);
    }
    const bool fast_ao_surface_identity =
        _plan.primitives.triangles &&
        scene->traversal_object_instance_buffer.has_value();
    std::optional<ResolvedTriangleIdentity> fast_ao_src;
    if (fast_ao_surface_identity) {
      fast_ao_src.emplace(resolve_excluded_triangle_identity(scene, source));
    }

    const auto handle_surface = [&](
        auto &candidate,
        Expr<std::uint32_t> primary_instance,
        Expr<bool> restrict_to_source_object) noexcept {
          const auto hit = candidate.hit();
          Bool accepted = false;
          if (fast_ao_surface_identity) {
            const auto excluded = fast_ao_src->matches(primary_instance, hit->prim);
            accepted = (!excluded) & ((!restrict_to_source_object) |
                                      (primary_instance == fast_ao_src->inst));
          } else {
            const auto metadata =
                emit_primitive_metadata(scene, primary_instance);
            const auto object = metadata.instance.cycles_object_index;
            const auto primitive =
                metadata.instance.cycles_primitive_offset + hit->prim;
            accepted =
                (!matches_surface(*scene, source, object, primitive)) &
                ((!restrict_to_source_object) |
                 (object == source.object));
          }
          $if(accepted) {
            occluded = true;
            candidate.terminate();
          };
        };
    const auto handle_global_surface =
        [&](auto &candidate) noexcept {
          const auto hit = candidate.hit();
          handle_surface(candidate, hit->inst, false);
        };
    const auto handle_local_surface =
        [&](auto &candidate) noexcept {
          const auto hit = candidate.hit();
          const auto primary_instance =
              (*scene->ambient_occlusion_local_accel)
                  ->instance_user_id(hit->inst);
          handle_surface(candidate, primary_instance, true);
        };
    const auto handle_curve_or_proxy =
        [&](auto &candidate) noexcept {
          const auto hit = candidate.hit();
          if (_plan.primitives.curves) {
            const auto curve = emit_curve_metadata(scene, hit->inst, hit->prim);
            $if((!only_local) &
                (curve.primitive.primitive_kind == geometry_kind_curve)) {
              const auto object =
                  curve.primitive.instance.cycles_object_index;
              const auto primitive =
                  curve.primitive.instance.cycles_primitive_offset +
                  curve_segment_curve_index(curve.segment);
              const auto excluded = source.matches(object, primitive);
              const auto probe = curve_probe(*scene, CurveRibbonProbe::ao, ray, hit, excluded);
              $if(!excluded) {
                const auto exact = intersect_curve(*_ribbons, scene->curve_models,
                    candidate.object_ray(),
                    emit_curve_control_points(scene, curve),
                    curve.primitive.curve_subdivision_level,
                    probe ? &*probe : nullptr);
                $if(exact.valid) {
                  occluded = true;
                  candidate.terminate();
                };
              };
            }
            $else {
              if (check_ooc_global_ao) {
                $if(!only_local) {
                  const auto geom_idx =
                      scene->instance_buffer->read(hit->inst).geometry_index;
                  const auto slab = emit_ooc_proxy_aabb_test(
                      scene, candidate.object_ray(), geom_idx);
                  $if(slab.hit) {
                    *local_ooc_miss = select(
                        *local_ooc_miss, geom_idx,
                        *local_ooc_miss == ooc_invalid_geometry);
                  };
                };
              }
            };
          } else if (check_ooc_global_ao) {
            $if(!only_local) {
              const auto geom_idx =
                  scene->instance_buffer->read(hit->inst).geometry_index;
              const auto slab = emit_ooc_proxy_aabb_test(
                  scene, candidate.object_ray(), geom_idx);
              $if(slab.hit) {
                *local_ooc_miss = select(
                    *local_ooc_miss, geom_idx,
                    *local_ooc_miss == ooc_invalid_geometry);
              };
            };
          }
        };

    const auto handle_procedural = [&](auto &candidate) noexcept {
      if (!scene->indexed_quads) {
        handle_curve_or_proxy(candidate);
        return;
      }
      const auto hit = candidate.hit();
      const auto instance = scene->traversal_instance_buffer->read(hit->inst);
      const auto base = instance.cycles_primitive_offset;
      const auto kind = instance.primitive_kind_and_curve_subdivision &
                        scene_traversal_primitive_kind_mask;
      $if((kind != geometry_kind_curve) & indexed::is_primitive(*scene, base)) {
        indexed::visit_block(*scene, candidate.object_ray(), base, hit->prim,
            [&](Expr<luisa::uint> tri, Expr<float>, Expr<luisa::float2>, Bool &stop) {
              $if(!source.matches(instance.cycles_object_index, base + tri)) {
                occluded = true;
                stop = true;
                candidate.terminate();
              };
            });
      }
      $else { handle_curve_or_proxy(candidate); };
    };

    $if(only_local) {
      if (scene->ambient_occlusion_local_accel) {
        if (is_cpu_scene(scene)) {
          const auto ignored =
              (*scene->ambient_occlusion_local_accel)
                  ->traverse_any(ray, {.visibility_mask = 0xffu})
                  .on_surface_candidate(handle_local_surface)
                  .trace();
          static_cast<void>(ignored);
        } else {
          const auto ignored =
              (*scene->ambient_occlusion_local_accel)
                  ->traverse(ray, {.visibility_mask = 0xffu})
                  .on_surface_candidate(handle_local_surface)
                  .trace();
          static_cast<void>(ignored);
        }
      }
    }
    $else {
      const bool has_procedural_global =
          _plan.primitives.curves || check_ooc_global_ao || scene->indexed_quads;
      if (_plan.primitives.triangles && has_procedural_global) {
        if (is_cpu_scene(scene)) {
          const auto ignored =
              scene->accel
                  ->traverse_any(ray, {.visibility_mask = shadow_visibility})
                  .on_surface_candidate(handle_global_surface)
                  .on_procedural_candidate(handle_procedural)
                  .trace();
          static_cast<void>(ignored);
        } else {
          const auto ignored =
              scene->accel
                  ->traverse(ray, {.visibility_mask = shadow_visibility})
                  .on_surface_candidate(handle_global_surface)
                  .on_procedural_candidate(handle_procedural)
                  .trace();
          static_cast<void>(ignored);
        }
      } else if (_plan.primitives.triangles) {
        if (is_cpu_scene(scene)) {
          const auto ignored =
              scene->accel
                  ->traverse_any(ray, {.visibility_mask = shadow_visibility})
                  .on_surface_candidate(handle_global_surface)
                  .trace();
          static_cast<void>(ignored);
        } else {
          const auto ignored =
              scene->accel
                  ->traverse(ray, {.visibility_mask = shadow_visibility})
                  .on_surface_candidate(handle_global_surface)
                  .trace();
          static_cast<void>(ignored);
        }
      } else if (has_procedural_global) {
        if (is_cpu_scene(scene)) {
          const auto ignored =
              scene->accel
                  ->traverse_any(ray, {.visibility_mask = shadow_visibility})
                  .on_procedural_candidate(handle_procedural)
                  .trace();
          static_cast<void>(ignored);
        } else {
          const auto ignored =
              scene->accel
                  ->traverse(ray, {.visibility_mask = shadow_visibility})
                  .on_procedural_candidate(handle_procedural)
                  .trace();
          static_cast<void>(ignored);
        }
      }
      if (check_ooc_global_ao) {
        $if((!occluded) & (*local_ooc_miss != ooc_invalid_geometry)) {
          *ooc_miss_geometry = select(
              *ooc_miss_geometry, *local_ooc_miss,
              *ooc_miss_geometry == ooc_invalid_geometry);
        };
      }
    };
    return occluded;
  }

  [[nodiscard]] cycles_svm::BevelLocalHitReservoir trace_bevel_local_impl(
      const std::shared_ptr<LuisaSceneData> &scene,
      const Var<luisa::compute::Ray> &ray,
      Expr<std::uint32_t> source_object,
      UInt &lcg_state) const noexcept {
    cycles_svm::BevelLocalHitReservoir out{};
    if (!scene->ambient_occlusion_local_accel) {
      return out;
    }
    const auto lcg_step_uint = [](UInt &state) noexcept {
      state = 1103515245u * state + 12345u;
      return state;
    };
    std::array<Float, 4u> distances{0.0f, 0.0f, 0.0f, 0.0f};
    const bool has_object_table =
        scene->traversal_object_instance_buffer.has_value();
    UInt fast_inst = surface_ray::invalid_primitive;
    UInt fast_prim_offset = 0u;
    if (has_object_table) {
      $if(source_object < scene->traversal_object_instance_count) {
        const auto entry =
            (*scene->traversal_object_instance_buffer)->read(source_object);
        fast_inst = entry.x;
        fast_prim_offset = entry.y;
      };
    }

    const auto handle_bevel_surface =
        [&](auto &candidate) noexcept {
          const auto hit = candidate.hit();
          const auto primary_instance =
              (*scene->ambient_occlusion_local_accel)
                  ->instance_user_id(hit->inst);
          Bool matched = false;
          UInt cycles_prim = 0u;
          if (has_object_table) {
            $if(fast_inst != surface_ray::invalid_primitive) {
              matched = primary_instance == fast_inst;
              cycles_prim = fast_prim_offset + hit->prim;
            }
            $else {
              const auto metadata =
                  emit_primitive_metadata(scene, primary_instance);
              matched = metadata.instance.cycles_object_index == source_object;
              cycles_prim =
                  metadata.instance.cycles_primitive_offset + hit->prim;
            };
          } else {
            const auto metadata =
                emit_primitive_metadata(scene, primary_instance);
            matched = metadata.instance.cycles_object_index == source_object;
            cycles_prim =
                metadata.instance.cycles_primitive_offset + hit->prim;
          }
          $if(matched) {
            const auto hit_t = hit->committed_ray_t;
            Bool duplicate = false;
            for (std::size_t index = 0u; index < 4u; ++index) {
              const auto idx = static_cast<std::uint32_t>(index);
              duplicate |=
                  (idx < min(out.num_hits, 4u)) & (distances[index] == hit_t);
            }
            $if(!duplicate) {
              out.num_hits += 1u;
              UInt slot = out.num_hits - 1u;
              $if(out.num_hits > 4u) {
                slot = lcg_step_uint(lcg_state) % out.num_hits;
              };
              const auto record_slot = [&](std::uint32_t i) noexcept {
                $if(slot == i) {
                  out.prim[i] = cycles_prim;
                  out.u[i] = hit->bary.x;
                  out.v[i] = hit->bary.y;
                  distances[i] = hit_t;
                };
              };
              record_slot(0u);
              record_slot(1u);
              record_slot(2u);
              record_slot(3u);
            };
          };
        };

    const auto ignored =
        (*scene->ambient_occlusion_local_accel)
            ->traverse(ray, {.visibility_mask = 0xffu})
            .on_surface_candidate(handle_bevel_surface)
            .trace();
    static_cast<void>(ignored);
    return out;
  }

public:
  explicit UnifiedSceneTraversalComponent(SceneTraversalStagePlan plan)
      : _plan{plan},
        _ribbons{plan.primitives.curves ? make_curve_ribbon_component()
                                        : nullptr} {}

  Var<luisa::compute::CommittedHit>
  closest(const std::shared_ptr<LuisaSceneData> &scene,
          const Var<luisa::compute::Ray> &ray,
          Expr<std::uint32_t> visibility_mask,
          const ScenePrimitiveIdentity &source,
          bool page_geometries) const noexcept override {
    const auto light = ScenePrimitiveIdentity::invalid();
    if (!page_geometries) {
      return trace(scene, ray, visibility_mask, source, light, false);
    }

    Var<luisa::compute::CommittedHit> best;
    best->inst = surface_ray::invalid_primitive;
    best->prim = surface_ray::invalid_primitive;
    best->bary = make_float2(0.0f);
    best->hit_type = static_cast<std::uint32_t>(luisa::compute::HitType::Miss);
    best->committed_ray_t = ray->t_max();
    UInt pending = ooc_invalid_geometry;
    $loop {
      // A resumed pass advances beyond pending only if the exact BLAS is
      // resident for this traversal. A later eviction cannot invalidate a
      // hit already retained in best.
      $if((pending == ooc_invalid_geometry) | scene->ooc_accel_cache->is_resident(pending)) {
        ClosestPagingCursor paging;
        paging.first_geometry = pending + 1u; // ~0u wraps to the initial geometry 0
        const auto bounded = make_ray(ray->origin(), ray->direction(), ray->t_min(),
                                      best->committed_ray_t);
        const auto hit = trace(scene, bounded, visibility_mask, source, light, false, &paging);
        $if(!hit->miss() & (best->miss() | (hit->committed_ray_t < best->committed_ray_t))) {
          best = hit;
          $if(hit->is_triangle()) {
            scene->ooc_accel_cache->record_resident_hit(
                scene->instance_buffer->read(hit->inst).geometry_index);
          };
        };
        pending = paging.missing_geometry;
        $if(pending == ooc_invalid_geometry) { $break; };
      };
      $suspend(path_transition::accel_cache,
               luisa::compute::coro_stage(luisa::string{ooc_accel_extension_schema})
                   .read(luisa::string{ooc_accel_extension_binding}, pending));
    };
    return best;
  }

  Var<luisa::compute::CommittedHit>
  closest_shadow(const std::shared_ptr<LuisaSceneData> &scene,
                 const Var<luisa::compute::Ray> &ray,
                 Expr<std::uint32_t> visibility_mask,
                 const ScenePrimitiveIdentity &source,
                 const ScenePrimitiveIdentity &light) const noexcept override {
    return trace(scene, ray, visibility_mask, source, light, true);
  }

  Bool ambient_occluded(
      const std::shared_ptr<LuisaSceneData> &scene,
      const Var<luisa::compute::Ray> &ray,
      const ScenePrimitiveIdentity &source,
      Expr<bool> only_local,
      UInt *ooc_miss_geometry = nullptr) const noexcept override {
    return trace_ambient_occlusion(scene, ray, source, only_local,
                                   ooc_miss_geometry);
  }

  cycles_svm::BevelLocalHitReservoir trace_bevel_local(
      const std::shared_ptr<LuisaSceneData> &scene,
      const Var<luisa::compute::Ray> &ray,
      Expr<std::uint32_t> source_object,
      UInt &lcg_state) const noexcept override {
    return static_cast<const UnifiedSceneTraversalComponent *>(this)
        ->trace_bevel_local_impl(scene, ray, source_object, lcg_state);
  }

  Var<ShadowIntersectionBatchCall> collect_shadow(
      const std::shared_ptr<LuisaSceneData> &scene,
      const Var<luisa::compute::Ray> &ray, Expr<std::uint32_t> visibility_mask,
      const ScenePrimitiveIdentity &source, const ScenePrimitiveIdentity &light,
      Expr<luisa::uint2> previous_triangle, Expr<std::uint32_t> transparent_maximum) const noexcept override {
    if (can_use_fast_shadow_collect(scene)) {
      const bool has_ooc_proxies =
          _plan.ooc_accel_cache && scene->ooc_accel_cache != nullptr;
      std::optional<UInt> ooc_miss;
      if (has_ooc_proxies) {
        ooc_miss.emplace(ooc_invalid_geometry);
      }
      const auto state = reduce_triangle_shadow_fast(
          scene, ray, visibility_mask, source, light, previous_triangle, transparent_maximum,
          ooc_miss ? &*ooc_miss : nullptr);
      const auto count = state->packed_state & 7u;
      const auto blocked = (state->packed_state >> 5u) & 1u;
      const auto total = (state->packed_state >> 6u) & 0x3fffffu;
      Var<ShadowIntersectionBatchCall> batch;
      for (auto index = std::size_t{0u};
           index < shadow_intersection_batch_capacity; ++index) {
        const auto idx = static_cast<std::uint32_t>(index);
        auto &hit = batch->hits[idx];
        initialize_shadow_intersection(hit, ray->t_max());
        if (scene->has_transparent_shadow_materials) {
          $if(idx < count) {
            hit->instance = state->inst[idx];
            hit->primitive = state->prim[idx];
            if (_plan.primitives.curves) {
              const Bool is_proc =
                  ((state->packed_state >> (28u + idx)) & 1u) != 0u;
              hit->hit_type = select(
                  static_cast<std::uint32_t>(luisa::compute::HitType::Surface),
                  static_cast<std::uint32_t>(
                      luisa::compute::HitType::Procedural),
                  is_proc);
            } else {
              hit->hit_type =
                  static_cast<std::uint32_t>(luisa::compute::HitType::Surface);
            }
            hit->distance = state->dist[idx];
            hit->barycentric = make_float2(state->bx[idx], state->by[idx]);
          };
        }
      }
      batch->count = count;
      batch->total = total;
      batch->blocked = blocked;
      if (ooc_miss) {
        $if((blocked == 0u) & (*ooc_miss != ooc_invalid_geometry)) {
          batch->blocked = shadow_result_ooc_miss;
          batch->total = *ooc_miss;
        };
      }
      return batch;
    }
    LocalShadowHitStorage storage{ray->t_max()};
    const auto summary = reduce_shadow_candidates(
        scene, ray, visibility_mask, source, light, previous_triangle, transparent_maximum,
        storage);
    Var<ShadowIntersectionBatchCall> batch;
    storage.materialize(batch, summary->count, ray->t_max());
    batch->count = summary->count;
    batch->total = summary->total;
    batch->blocked = summary->blocked;
    return batch;
  }

  luisa::compute::UInt4 append_shadow_prefix(
      const std::shared_ptr<LuisaSceneData> &scene,
      const Var<luisa::compute::Ray> &ray, Expr<std::uint32_t> visibility_mask,
      const ScenePrimitiveIdentity &source, const ScenePrimitiveIdentity &light,
      Expr<luisa::uint2> previous_triangle, Expr<std::uint32_t> transparent_maximum,
      ShadowHitStorage &hits,
      Expr<std::uint32_t> first_geometry, Expr<std::uint32_t> count,
      Expr<std::uint32_t> total) const noexcept {
    luisa::compute::UInt4 result =
        luisa::compute::make_uint4(count, total, shadow_result_ooc_miss, first_geometry);
    // A nonzero cursor is an outstanding request. Other lanes in this queue
    // may have been serviced first, or its geometry evicted before resumption.
    $if((first_geometry == 0u) | scene->ooc_accel_cache->is_resident(first_geometry)) {
      UInt first_missing = ooc_invalid_geometry;
      const auto probe = [&](auto &candidate) {
        const auto inst = candidate.hit()->inst;
        const auto visit_proxy = [&] {
          const auto g = scene->instance_buffer->read(inst).geometry_index;
          $if((g >= first_geometry) & (g < first_missing)) {
            const auto slab = emit_ooc_proxy_aabb_test(scene, candidate.object_ray(), g);
            $if(slab.hit) { first_missing = g; };
          };
        };
        if (_plan.primitives.curves || scene->indexed_quads) {
          const auto metadata = emit_primitive_metadata(scene, inst);
          if (scene->curve_profile) {
            static_cast<void>(curve_probe(*scene, CurveRibbonProbe::shadow, ray, candidate.hit(),
                metadata.primitive_kind == geometry_kind_curve, CurveRibbonProbe::proxy_probe));
          }
          Bool proxy = metadata.primitive_kind != geometry_kind_curve;
          if (scene->indexed_quads) {
            proxy &= !indexed::is_primitive(*scene, metadata.instance.cycles_primitive_offset);
          }
          $if(proxy) { visit_proxy(); };
        } else {
          visit_proxy();
        }
      };
      // Mesh instances are nonopaque. No candidate is committed in the
      // probe, so traversal sees every proxy intersecting the full ray.
      static_cast<void>(
          scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
              .on_procedural_candidate(probe).trace());

      // Both queries run in the same dispatch with the same TLAS. Every
      // intersected geometry in this interval is resident, across all its
      // placements. Its hits can be merged exactly once and then evicted.
      $if(first_missing != first_geometry) {
        ShadowGeometryInterval interval{.first = first_geometry, .end = first_missing,
                                        .retained_count = count, .retained_total = total};
        const auto summary = reduce_shadow_candidates(
            scene, ray, visibility_mask, source, light, previous_triangle, transparent_maximum, hits, &interval);
        const auto pending = (summary->blocked == 0u) & (first_missing != ooc_invalid_geometry);
        result = luisa::compute::make_uint4(summary->count, summary->total,
                            select(summary->blocked, shadow_result_ooc_miss, pending), first_missing);
      };
    };
    return result;
  }

  luisa::compute::UInt4 collect_shadow_prefix(
      const std::shared_ptr<LuisaSceneData> &scene,
      const Var<luisa::compute::Ray> &ray, Expr<std::uint32_t> visibility_mask,
      const ScenePrimitiveIdentity &source, const ScenePrimitiveIdentity &light,
      Expr<luisa::uint2> previous_triangle, Expr<std::uint32_t> transparent_maximum, const ShadowIntersectionBatchStorage &storage,
      Expr<std::uint32_t> invocation, Expr<std::uint32_t> capacity,
      Expr<std::uint32_t> first_geometry, Expr<std::uint32_t> count,
      Expr<std::uint32_t> total) const noexcept override {
    SoAShadowHitStorage hits{&storage, invocation, capacity};
    return append_shadow_prefix(scene, ray, visibility_mask, source, light, previous_triangle, transparent_maximum,
                                hits, first_geometry, count, total);
  }

  UInt collect_local_shadow_prefix(
      const std::shared_ptr<LuisaSceneData> &scene,
      const Var<luisa::compute::Ray> &ray, Expr<std::uint32_t> visibility_mask,
      const ScenePrimitiveIdentity &source, const ScenePrimitiveIdentity &light,
      Expr<luisa::uint2> previous_triangle, Expr<std::uint32_t> transparent_maximum, Expr<std::uint32_t> first_geometry,
      Var<ShadowIntersectionBatchCall> &batch) const noexcept override {
    LocalShadowHitStorage hits{batch, ray->t_max()};
    const auto progress = append_shadow_prefix(scene, ray, visibility_mask, source, light,
                                               previous_triangle, transparent_maximum, hits, first_geometry,
                                               batch->count, batch->total);
    hits.materialize(batch, progress.x, ray->t_max());
    batch->count = progress.x;
    batch->total = progress.y;
    batch->blocked = progress.z;
    return progress.w;
  }

  Var<ShadowIntersectionSummaryCall> collect_shadow_summary(
      const std::shared_ptr<LuisaSceneData> &scene,
      const Var<luisa::compute::Ray> &ray, Expr<std::uint32_t> visibility_mask,
      const ScenePrimitiveIdentity &source, const ScenePrimitiveIdentity &light,
      Expr<luisa::uint2> previous_triangle, Expr<std::uint32_t> transparent_maximum,
      const ShadowIntersectionBatchStorage &storage,
      Expr<std::uint32_t> storage_invocation,
      Expr<std::uint32_t> storage_capacity,
      std::uint32_t max_transparent_bounces = ~0u) const noexcept override {
    if (can_use_fast_triangle_shadow(scene)) {
      const bool has_ooc_proxies =
          _plan.ooc_accel_cache && scene->ooc_accel_cache != nullptr;
      std::optional<UInt> ooc_miss;
      if (has_ooc_proxies) {
        ooc_miss.emplace(ooc_invalid_geometry);
      }
      const auto apply_ooc_miss =
          [&](Var<ShadowIntersectionSummaryCall> &result) noexcept {
            if (ooc_miss) {
              $if((result->blocked == 0u) &
                  (*ooc_miss != ooc_invalid_geometry)) {
                result->blocked = shadow_result_ooc_miss;
                result->total = *ooc_miss;
              };
            }
          };
      if (!scene->has_transparent_shadow_materials) {
        const auto state = reduce_triangle_shadow_fast(
            scene, ray, visibility_mask, source, light, previous_triangle, transparent_maximum,
            ooc_miss ? &*ooc_miss : nullptr);
        Var<ShadowIntersectionSummaryCall> result;
        result->count = 0u;
        result->total = 0u;
        result->blocked = (state->packed_state >> 5u) & 1u;
        apply_ooc_miss(result);
        return result;
      }
      const auto record_resident_hit =
          [&](Expr<std::uint32_t> inst_idx) noexcept {
            if (has_ooc_proxies) {
              scene->ooc_accel_cache->record_resident_hit(
                  scene->instance_buffer->read(inst_idx).geometry_index);
            }
          };
      const auto handle_ooc_proxy =
          [&](auto &candidate) noexcept {
            if (!has_ooc_proxies) {
              return;
            }
            const auto hit = candidate.hit();
            const auto geom_idx =
                scene->instance_buffer->read(hit->inst).geometry_index;
            const auto slab = emit_ooc_proxy_aabb_test(
                scene, candidate.object_ray(), geom_idx);
            $if(slab.hit) {
              *ooc_miss = select(*ooc_miss, geom_idx,
                                 *ooc_miss == ooc_invalid_geometry);
            };
          };
      constexpr auto capacity =
          static_cast<std::uint32_t>(shadow_intersection_batch_capacity);
      const bool bounded_by_capacity = max_transparent_bounces <= capacity;
      const auto src = resolve_excluded_triangle_identity(scene, source);
      const auto dst = resolve_excluded_triangle_identity(scene, light);
      const UInt max_trans = transparent_maximum;
      const UInt inv = storage_invocation;
      const UInt cap = storage_capacity;
      UInt packed_state = 0u;
      // Commit only confirmed blockers before terminating traversal. Retain
      // the decision separately: a terminated query need not expose its hit.
      const auto commit_and_terminate_summary =
          [&](auto &candidate) noexcept {
            packed_state |= (1u << 5u);
            candidate.commit();
            candidate.terminate();
          };
      const auto collect = [&](const auto &handle) noexcept {
        static_cast<void>(
            scene->accel->traverse(ray, {.visibility_mask = visibility_mask})
                .on_surface_candidate(handle)
                .on_procedural_candidate(handle_ooc_proxy)
                .trace());
        Var<ShadowIntersectionSummaryCall> result;
        result->count = packed_state & 7u;
        result->total = packed_state >> 6u;
        result->blocked = (packed_state >> 5u) & 1u;
        apply_ooc_miss(result);
        return result;
      };
      const auto opacity_words =
          Expr<Buffer<luisa::uint>>{*scene->traversal_shadow_opacity_buffer};
      if (bounded_by_capacity) {
        const auto handle_bounded_summary =
            [&](auto &candidate) noexcept {
              const auto hit = candidate.hit();
              const auto excluded =
                  src.matches(hit->inst, hit->prim) |
                  dst.matches(hit->inst, hit->prim) |
                  matches_consumed_triangle(previous_triangle, hit->inst, hit->prim);
              $if(!excluded) {
                record_resident_hit(hit->inst);
                $if(max_trans == 0u) {
                  commit_and_terminate_summary(candidate);
                }
                $else {
                  const auto code = opacity_words.read(hit->inst);
                  Bool has_transparent = code != 0u;
                  if (scene->has_mixed_shadow_opacity_instances) {
                    has_transparent = code == ~0u;
                    $if((code != 0u) & (code != ~0u)) {
                      const auto word =
                          opacity_words.read(code + (hit->prim >> 5u));
                      has_transparent =
                          ((word >> (hit->prim & 31u)) & 1u) != 0u;
                    };
                  }
                  $if(!has_transparent) {
                    commit_and_terminate_summary(candidate);
                  }
                  $else {
                    const auto cur_count = packed_state & 7u;
                    Bool duplicate = false;
                    $if(cur_count != 0u) {
                      const auto id0 = storage.read_identity(inv, 0u, cap);
                      duplicate = (id0.x == hit->inst) & (id0.y == hit->prim);
                      $if(cur_count > 1u) {
                        const auto id1 = storage.read_identity(inv, 1u, cap);
                        duplicate |=
                            (id1.x == hit->inst) & (id1.y == hit->prim);
                        $if(cur_count > 2u) {
                          const auto id2 = storage.read_identity(inv, 2u, cap);
                          duplicate |=
                              (id2.x == hit->inst) & (id2.y == hit->prim);
                          $if(cur_count > 3u) {
                            const auto id3 =
                                storage.read_identity(inv, 3u, cap);
                            duplicate |=
                                (id3.x == hit->inst) & (id3.y == hit->prim);
                          };
                        };
                      };
                    };
                    $if(!duplicate) {
                      const auto next_total = (packed_state >> 6u) + 1u;
                      $if(next_total > max_trans) {
                        commit_and_terminate_summary(candidate);
                      }
                      $else {
                        Var<ShadowIntersectionCall> candidate_rec;
                        candidate_rec->instance = hit->inst;
                        candidate_rec->primitive = hit->prim;
                        candidate_rec->hit_type = static_cast<std::uint32_t>(
                            luisa::compute::HitType::Surface);
                        candidate_rec->distance = hit->committed_ray_t;
                        candidate_rec->barycentric = hit->bary;
                        storage.write(inv, cur_count, candidate_rec, cap);
                        packed_state = (packed_state & 0x38u) |
                                       (cur_count + 1u) | (next_total << 6u);
                      };
                    };
                  };
                };
              };
            };
        return collect(handle_bounded_summary);
      }

      Float max_dist = ray->t_max();
      const auto handle_transparent_summary =
          [&](auto &candidate) noexcept {
            const auto hit = candidate.hit();
            const auto excluded =
                src.matches(hit->inst, hit->prim) |
                dst.matches(hit->inst, hit->prim) |
                matches_consumed_triangle(previous_triangle, hit->inst, hit->prim);
            $if(!excluded) {
              record_resident_hit(hit->inst);
              $if(max_trans == 0u) {
                commit_and_terminate_summary(candidate);
              }
              $else {
                const auto code = opacity_words.read(hit->inst);
                Bool has_transparent = code != 0u;
                if (scene->has_mixed_shadow_opacity_instances) {
                  has_transparent = code == ~0u;
                  $if((code != 0u) & (code != ~0u)) {
                    const auto word =
                        opacity_words.read(code + (hit->prim >> 5u));
                    has_transparent =
                        ((word >> (hit->prim & 31u)) & 1u) != 0u;
                  };
                }
                $if(!has_transparent) {
                  commit_and_terminate_summary(candidate);
                }
                $else {
                  const auto cur_count = packed_state & 7u;
                  Bool duplicate = false;
                  $if(cur_count != 0u) {
                    const auto id0 = storage.read_identity(inv, 0u, cap);
                    duplicate = (id0.x == hit->inst) & (id0.y == hit->prim);
                    $if(cur_count > 1u) {
                      const auto id1 = storage.read_identity(inv, 1u, cap);
                      duplicate |= (id1.x == hit->inst) & (id1.y == hit->prim);
                      $if(cur_count > 2u) {
                        const auto id2 = storage.read_identity(inv, 2u, cap);
                        duplicate |=
                            (id2.x == hit->inst) & (id2.y == hit->prim);
                        $if(cur_count > 3u) {
                          const auto id3 = storage.read_identity(inv, 3u, cap);
                          duplicate |=
                              (id3.x == hit->inst) & (id3.y == hit->prim);
                        };
                      };
                    };
                  };
                  $if(!duplicate) {
                    const auto next_total = (packed_state >> 6u) + 1u;
                    $if(next_total > max_trans) {
                      commit_and_terminate_summary(candidate);
                    }
                    $else {
                      packed_state =
                          (packed_state & 0x3fu) | (next_total << 6u);
                      Var<ShadowIntersectionCall> candidate_rec;
                      candidate_rec->instance = hit->inst;
                      candidate_rec->primitive = hit->prim;
                      candidate_rec->hit_type = static_cast<std::uint32_t>(
                          luisa::compute::HitType::Surface);
                      candidate_rec->distance = hit->committed_ray_t;
                      candidate_rec->barycentric = hit->bary;
                      Bool need_recompute = false;
                      $if(cur_count < capacity) {
                        storage.write(inv, cur_count, candidate_rec, cap);
                        const auto next_count = cur_count + 1u;
                        packed_state = (packed_state & ~7u) | next_count;
                        need_recompute =
                            (next_count == capacity) & (max_trans > capacity);
                        $if(!need_recompute) {
                          packed_state = (packed_state & ~(3u << 3u)) |
                                         ((next_count & 3u) << 3u);
                        };
                      }
                      $else {
                        $if(hit->committed_ray_t < max_dist) {
                          const auto rep = (packed_state >> 3u) & 3u;
                          storage.write(inv, rep, candidate_rec, cap);
                          need_recompute = true;
                        };
                      };
                      $if(need_recompute) {
                        UInt rep = 0u;
                        Float farthest = storage.read_distance(inv, 0u, cap);
                        for (auto i = std::size_t{1u}; i < capacity; ++i) {
                          const auto d = storage.read_distance(
                              inv, static_cast<std::uint32_t>(i), cap);
                          const auto f = d > farthest;
                          rep = select(rep, static_cast<std::uint32_t>(i), f);
                          farthest = select(farthest, d, f);
                        }
                        max_dist = farthest;
                        packed_state =
                            (packed_state & ~(3u << 3u)) | (rep << 3u);
                      };
                    };
                  };
                };
              };
            };
          };
      return collect(handle_transparent_summary);
    }
    SoAShadowHitStorage hits{&storage, storage_invocation, storage_capacity};
    return reduce_shadow_candidates(scene, ray, visibility_mask, source, light,
                                    previous_triangle, transparent_maximum, hits);
  }
};

} // namespace

std::shared_ptr<const SceneTraversalComponent>
make_scene_traversal_component(SceneTraversalStagePlan plan) {
  return std::make_shared<UnifiedSceneTraversalComponent>(plan);
}

} // namespace psycles::luisa_backend::detail
