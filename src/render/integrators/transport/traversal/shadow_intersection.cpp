#include "shadow_intersection.h"

#include "../../../schedule/memory/ooc/accel_cache.h"
#include "../lighting/links.h"
#include "scene.h"
#include "../../../schedule/queues/shadow_storage.h"
#include "../../../shaders/context/shadow.h"
#include "../../../schedule/memory/vt/cache.h"

#include <psycles/render/integrators/transport/surface/ray.h>

#include <utility>

namespace psycles::render::detail {
struct PagedShadowState {
  ShadowShaderContextCall context;
  ShadowTraceResultCall result;
  luisa::uint2 previous_triangle;
  float ray_minimum;
  luisa::uint cursor;
  luisa::uint shade_index;
};
} // namespace psycles::render::detail

LUISA_STRUCT(psycles::render::detail::PagedShadowState,
             context, result, previous_triangle, ray_minimum, cursor, shade_index) {};

namespace psycles::render::detail {

UInt shadow_skip_mask(const std::shared_ptr<const SceneData> &photons,
                      UInt skipped, UInt object, UInt light_object) noexcept {
  if (!photons) { return skipped; }
  UInt mask = skipped;
  $if(skipped != 0u) {
    const auto flags = photons->shader_runtime->objects->object_flag_buffer->read(object);
    Bool claimed = (flags & unsigned(compiler::svm::SD_OBJECT_CAUSTICS_CASTER)) != 0u;
    if (photons->has_receiver_links) {
      claimed &= !excludes_light_path(*photons, light_object, object, false);
    }
    $if(claimed) { mask |= shadow_skip_caustic; };
  };
  return mask;
}

UInt2 shadow_continuation_triangle(const Var<ShadowIntersectionCall> &hit) noexcept {
  // A planar hardware triangle can intersect this fixed ray only once. Some
  // Vulkan queries re-report it at the advanced t_min; a procedural curve
  // can have more than one physical intersection and must remain eligible.
  return ite(hit->hit_type == static_cast<uint>(luisa::compute::HitType::Surface),
             luisa::compute::make_uint2(hit->instance, hit->primitive),
             luisa::compute::make_uint2(~0u));
}

Var<ShadowShaderContextCall>
make_shadow_shader_context(const Var<ShaderEvaluationStateCall> &path,
                           Expr<float> time, Expr<luisa::uint> sample,
                           Expr<luisa::uint> rng_hash,
                           Expr<luisa::uint> rng_offset,
                           Expr<luisa::uint> volume_bounds_bounce) noexcept {
  Var<ShadowShaderContextCall> result;
  result.path = path;
  result.ray_time = time;
  result.sample_index = sample;
  result.rng_hash = rng_hash;
  result.rng_offset = rng_offset;
  result.volume_bounds_bounce = volume_bounds_bounce;
  return result;
}

Bool advance_shadow_surface_state(
    Var<ShadowShaderContextCall> &context, Float3 &throughput,
    const Var<ShadowSurfaceEvaluationCall> &surface) noexcept {
  // These three fields are uint16_t in Cycles' shadow_state_template.h.
  context.volume_bounds_bounce =
      (context.volume_bounds_bounce + surface.volume_boundary) & 0xffffu;
  const auto next = throughput * surface.transmittance;
  const auto nonzero = any(next != 0.0f);
  $if(nonzero) {
    throughput = next;
    context.path.transparent_depth =
        (context.path.transparent_depth + 1u) & 0xffffu;
    context.rng_offset =
        (context.rng_offset + integrators::transport::state::bounce_dimension_count) &
        0xffffu;
  };
  return nonzero & (context.volume_bounds_bounce <= shadow_volume_bounds_max);
}

void sort_shadow_intersection_batch(
    Var<ShadowIntersectionBatchCall> &batch) noexcept {
  const auto compare_exchange = [&batch](luisa::uint left,
                                         luisa::uint right) noexcept {
    auto &a = batch->hits[left];
    auto &b = batch->hits[right];
    $if(a->distance > b->distance) {
      const auto temporary = def(a);
      a = b;
      b = temporary;
    };
  };
  // Optimal sorting network for four values. Inactive lanes are initialized
  // to ray.t_max, so the same network places them after every active hit.
  compare_exchange(0u, 1u);
  compare_exchange(2u, 3u);
  compare_exchange(0u, 2u);
  compare_exchange(1u, 3u);
  compare_exchange(1u, 2u);
}

ShadowIntersectionComponent::ShadowIntersectionComponent(
    LocalShadowIntersectionCallable intersect,
    std::optional<LocalShadowPrefixCallable> prefix) noexcept
    : _intersect{std::move(intersect)}, _local_prefix{std::move(prefix)} {}

ShadowIntersectionComponent::ShadowIntersectionComponent(
    std::shared_ptr<const ShadowIntersectionBatchStorage> storage,
    IntersectShadowCallable intersect,
    std::optional<ResumeShadowSummaryCallable> resume_summary) noexcept
    : _storage{std::move(storage)}, _intersect{std::move(intersect)},
      _resume_summary{std::move(resume_summary)} {
  LUISA_ASSERT(_storage != nullptr,
               "Stored shadow intersection component requires storage.");
}

Var<ShadowIntersectionBatchCall> ShadowIntersectionComponent::collect(
    Var<luisa::compute::Ray> shadow_ray, Expr<std::uint32_t> source_object,
    Expr<std::uint32_t> source_primitive, Expr<std::uint32_t> light_object,
    Expr<std::uint32_t> light_primitive,
    Expr<luisa::uint2> previous_triangle,
    Expr<std::uint32_t> transparent_maximum,
    Expr<std::uint32_t> storage_capacity,
    Expr<std::uint32_t> storage_block_size) const noexcept {
  if (!_storage) {
    return std::get<LocalShadowIntersectionCallable>(_intersect)(
        shadow_ray, source_object, source_primitive, light_object,
        light_primitive, previous_triangle, transparent_maximum);
  }
  // The outer kernel owns launch geometry. Its explicit runtime stride makes
  // this map injective over physical lanes; the callable receives the
  // already-proved storage identity and cannot inspect launch metadata.
  const auto invocation = shadow_storage_invocation(storage_block_size);
  const auto summary = std::get<IntersectShadowCallable>(_intersect)(
      shadow_ray, source_object, source_primitive, light_object,
      light_primitive, previous_triangle, transparent_maximum, invocation, storage_capacity);
  return _storage->materialize(invocation, summary, shadow_ray->t_max(),
                               storage_capacity);
}

const IntersectShadowCallable &
ShadowIntersectionComponent::summary_callable() const noexcept {
  LUISA_ASSERT(_storage != nullptr,
               "Local shadow traversal does not have a summary callable.");
  return std::get<IntersectShadowCallable>(_intersect);
}

Var<ShadowIntersectionBatchCall> ShadowIntersectionComponent::collect_paged(
    const Var<luisa::compute::Ray> &ray, Expr<luisa::uint> source_object,
    Expr<luisa::uint> source_primitive, Expr<luisa::uint> light_object,
    Expr<luisa::uint> light_primitive, Expr<luisa::uint2> previous_triangle, Expr<luisa::uint> remaining,
    const ShadowCacheWait &wait_geometry) const noexcept {
  LUISA_ASSERT(_local_prefix.has_value(), "Inline OOC shadows require a local prefix collector.");
  auto batch = def<ShadowIntersectionBatchCall>();
  batch->count = 0u;
  batch->total = 0u;
  UInt cursor = 0u;
  $loop {
    cursor = (*_local_prefix)(ray, source_object, source_primitive, light_object,
                              light_primitive, previous_triangle, remaining, cursor, batch);
    $if(batch->blocked != shadow_result_ooc_miss) { $break; };
    wait_geometry(cursor);
  };
  return batch;
}

namespace {

[[nodiscard]] EvaluateShadowSurfaceCallable
make_evaluate_shadow_surface_callable(
    const std::shared_ptr<SceneData> &scene,
    bool enable_vt = false) noexcept {
  if (!scene->geometries.empty() || !scene->curve_geometries.empty()) {
    return make_shadow_surface_callable(scene, enable_vt);
  }
  return
      [](Var<luisa::compute::Ray>, Var<ShadowIntersectionCall>, Float, Float,
         Var<ShadowShaderContextCall>, Var<RenderKernelParameters>) noexcept {
        Var<ShadowSurfaceEvaluationCall> result;
        result.transmittance = make_float3(1.0f);
        result.object = result.primitive = result.kind =
            surface_ray::invalid_primitive;
        result.vt_miss_page = vt_invalid_page;
        return result;
      };
}

} // namespace

std::shared_ptr<const ShadowIntersectionComponent>
make_shadow_intersection_component(
    const std::shared_ptr<SceneData> &scene,
    std::shared_ptr<const ShadowIntersectionBatchStorage> storage,
    std::uint32_t max_transparent_bounces,
    bool enable_ooc_accel_cache,
    std::uint32_t visibility_mask) noexcept {
  const auto traversal =
      make_scene_traversal_component(make_scene_traversal_stage_plan(
          scene->geometries.size(), scene->curve_geometries.size(),
          enable_ooc_accel_cache));
  std::shared_ptr<const ShadowIntersectionComponent> intersection;
  if (storage) {
    auto captured_storage = storage;
    IntersectShadowCallable intersect_summary =
        [scene, traversal, captured_storage, max_transparent_bounces, visibility_mask](
            Var<luisa::compute::Ray> shadow_ray, UInt source_object,
            UInt source_primitive, UInt light_object, UInt light_primitive,
            UInt2 previous_triangle, UInt transparent_maximum, UInt storage_invocation,
            UInt storage_capacity) noexcept {
          return traversal->collect_shadow_summary(
              scene, shadow_ray, visibility_mask,
              {.object = source_object, .primitive = source_primitive},
              {.object = light_object, .primitive = light_primitive},
              previous_triangle, transparent_maximum, *captured_storage, storage_invocation,
              storage_capacity, max_transparent_bounces);
        };
    std::optional<ResumeShadowSummaryCallable> resume;
    if (enable_ooc_accel_cache && scene->ooc_accel_cache &&
        scene->ooc_accel_cache->has_ooc_geometries()) {
      resume.emplace([scene, traversal, captured_storage, visibility_mask](
          Var<luisa::compute::Ray> ray, UInt src_obj, UInt src_prim, UInt dst_obj,
          UInt dst_prim, UInt2 previous_triangle, UInt remaining, UInt slot, UInt capacity,
          UInt first_geometry, UInt count, UInt total) noexcept {
        return traversal->collect_shadow_prefix(
            scene, ray, visibility_mask, {.object = src_obj, .primitive = src_prim},
            {.object = dst_obj, .primitive = dst_prim}, previous_triangle, remaining, *captured_storage,
            slot, capacity, first_geometry, count, total);
      });
    }
    intersection = std::make_shared<ShadowIntersectionComponent>(
        std::move(storage), std::move(intersect_summary), std::move(resume));
  } else {
    std::optional<LocalShadowPrefixCallable> prefix;
    if (enable_ooc_accel_cache && scene->ooc_accel_cache &&
        scene->ooc_accel_cache->has_ooc_geometries()) {
      prefix.emplace([scene, traversal, visibility_mask](Var<luisa::compute::Ray> ray,
          UInt src_obj, UInt src_prim, UInt dst_obj, UInt dst_prim,
          UInt2 previous_triangle, UInt remaining, UInt cursor, Var<ShadowIntersectionBatchCall> &batch) noexcept {
        return traversal->collect_local_shadow_prefix(
            scene, ray, visibility_mask, {.object = src_obj, .primitive = src_prim},
            {.object = dst_obj, .primitive = dst_prim}, previous_triangle, remaining, cursor, batch);
      });
    }
    auto intersect_local = LocalShadowIntersectionCallable{
        [scene, traversal, visibility_mask](Var<luisa::compute::Ray> shadow_ray,
                           UInt source_object, UInt source_primitive,
                           UInt light_object, UInt light_primitive,
                           UInt2 previous_triangle, UInt transparent_maximum) noexcept {
          return traversal->collect_shadow(
              scene, shadow_ray, visibility_mask,
              {.object = source_object, .primitive = source_primitive},
              {.object = light_object, .primitive = light_primitive},
              previous_triangle, transparent_maximum);
        }};
    intersection = std::make_shared<ShadowIntersectionComponent>(
        std::move(intersect_local), std::move(prefix));
  }
  return intersection;
}

ShadowTraceCallables make_shadow_trace_callables(
    const std::shared_ptr<SceneData> &scene,
    std::shared_ptr<const ShadowIntersectionBatchStorage> storage,
    bool enable_vt,
    bool enable_ooc_accel_cache,
    std::uint32_t visibility_mask) noexcept {
  auto intersection = make_shadow_intersection_component(
      scene, std::move(storage), ~0u, enable_ooc_accel_cache, visibility_mask);
  auto evaluate_shadow_surface =
      make_evaluate_shadow_surface_callable(scene, enable_vt);
  auto trace_shadow = make_fused_shadow_trace_callable(
      intersection, evaluate_shadow_surface, enable_vt);
  return {.intersect = std::move(intersection),
          .shade_surface = std::move(evaluate_shadow_surface),
          .trace = std::move(trace_shadow)};
}

TraceShadowCallable make_fused_shadow_trace_callable(
    std::shared_ptr<const ShadowIntersectionComponent> intersection,
    EvaluateShadowSurfaceCallable evaluate_shadow_surface,
    bool enable_vt) noexcept {
  return make_fused_shadow_trace_emitter(std::move(intersection),
                                        std::move(evaluate_shadow_surface), enable_vt);
}

namespace {

ShadowTraceEmitter make_paged_shadow_trace_emitter(
    const LocalShadowPrefixCallable &collect_prefix, EvaluateShadowSurfaceCallable shade_surface,
    ShadowCacheWait wait_geometry, ShadowCacheWait wait_texture,
    std::shared_ptr<const SceneData> photons) noexcept {
  static constexpr luisa::uint collecting = ~0u, geometry_request = 1u, texture_request = 2u;
  // Only the small request loop crosses coroutine boundaries. A device call
  // owns the entire run from the last exact checkpoint to the next fault.
  using Advance = Callable<luisa::uint2(luisa::compute::Ray, float, float,
      luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint,
      RenderKernelParameters, PagedShadowState &, ShadowIntersectionBatchCall &)>;
  Advance advance = [collect_prefix, shade_surface, photons, has_texture = static_cast<bool>(wait_texture)](
      Var<luisa::compute::Ray> ray, Float ray_dP, Float ray_dD, UInt source_object,
      UInt source_primitive, UInt light_object, UInt light_primitive, UInt maximum,
      Var<RenderKernelParameters> parameters, Var<PagedShadowState> &state,
      Var<ShadowIntersectionBatchCall> &batch) noexcept {
    luisa::compute::UInt2 request = luisa::compute::make_uint2(0u);
    ray->set_t_min(state.ray_minimum);
    $loop {
      $if(state.shade_index == collecting) {
        const auto remaining = maximum - min(maximum, state.context.path.transparent_depth);
        state.cursor = collect_prefix(ray, source_object, source_primitive, light_object,
                                      light_primitive, state.previous_triangle, remaining, state.cursor, batch);
        $if(batch.blocked == shadow_result_ooc_miss) {
          request = luisa::compute::make_uint2(geometry_request, state.cursor);
          $break;
        };
        $if(batch.blocked != 0u) {
          state.result.transmittance = state.result.throughput = make_float3(0.0f);
          $break;
        };
        sort_shadow_intersection_batch(batch);
        state.shade_index = 0u;
      };

      $if(state.shade_index < batch.count) {
        const auto hit = batch.hits[state.shade_index];
        const auto surface = shade_surface(ray, hit, ray_dP, ray_dD, state.context, parameters);
        if (has_texture) {
          $if(surface->vt_miss_page != vt_invalid_page) {
            request = luisa::compute::make_uint2(texture_request, surface->vt_miss_page);
            $break;
          };
        }
        $if(state.result.first_hit == 0u) {
          state.result.first_hit = 1u;
          state.result.first_object = surface->object;
          state.result.first_primitive = surface->primitive;
          state.result.first_kind = surface->kind;
          state.result.first_distance = hit->distance;
          state.result.first_barycentric = hit->barycentric;
        };
        state.result.shadow_only_skip |= shadow_skip_mask(
            photons, surface->shadow_only_skip, surface->object, light_object);
        const auto carries_light = advance_shadow_surface_state(
            state.context, state.result.throughput, surface);
        $if(!carries_light) {
          state.result.transmittance = state.result.throughput = make_float3(0.0f);
          $break;
        };
        state.result.transmittance *= surface->transmittance;
        state.shade_index += 1u;
      };

      $if(state.shade_index == batch.count) {
        $if(state.context.volume_bounds_bounce > shadow_volume_bounds_max) {
          state.result.transmittance = state.result.throughput = make_float3(0.0f);
          $break;
        };
        constexpr auto capacity = static_cast<luisa::uint>(shadow_intersection_batch_capacity);
        $if(batch.count < capacity) { $break; };
        state.previous_triangle = shadow_continuation_triangle(batch.hits[capacity - 1u]);
        state.ray_minimum = surface_ray::intersection_t_offset(
            batch.hits[capacity - 1u].distance);
        ray->set_t_min(state.ray_minimum);
        state.cursor = 0u;
        batch.count = batch.total = 0u;
        state.shade_index = collecting;
      };
    };
    return request;
  };
  return [advance, wait_geometry, wait_texture](Var<luisa::compute::Ray> ray, Float ray_dP,
      Float ray_dD, UInt source_object, UInt source_primitive, UInt light_object,
      UInt light_primitive, UInt maximum, UInt, UInt, Float3 throughput,
      Var<ShadowShaderContextCall> context, Var<RenderKernelParameters> parameters) noexcept {
    // Traversal updates the same partial batch across geometry faults.
    // Forward its root reference through both calls, so a prefix may
    // return early without inlining into the texture sampling loop.
    Var<ShadowIntersectionBatchCall> batch;
    Var<PagedShadowState> state;
    state.context = context;
    state.result.transmittance = make_float3(1.0f);
    state.result.throughput = throughput;
    state.result.first_hit = 0u;
    state.result.shadow_only_skip = 0u;
    state.result.first_object = state.result.first_primitive = state.result.first_kind =
        surface_ray::invalid_primitive;
    state.result.first_distance = 0.0f;
    state.result.first_barycentric = make_float2(0.0f);
    state.result.ooc_miss_geometry = ooc_invalid_geometry;
    state.result.vt_miss_page = vt_invalid_page;
    state.ray_minimum = ray->t_min();
    state.previous_triangle = luisa::compute::make_uint2(~0u);
    state.cursor = batch.count = batch.total = 0u;
    state.shade_index = collecting;
    Bool shadow_loop = true;
    $while(shadow_loop) {
      const auto request = advance(ray, ray_dP, ray_dD, source_object, source_primitive,
                                   light_object, light_primitive, maximum, parameters, state, batch);
      $if(request.x == 0u) {
        shadow_loop = false;
      }
      $elif(request.x == geometry_request) {
        wait_geometry(request.y);
      }
      $else {
        if (wait_texture) {
          wait_texture(request.y);
        }
      };
    };
    return state.result;
  };
}

} // namespace

ShadowTraceEmitter make_fused_shadow_trace_emitter(
    std::shared_ptr<const ShadowIntersectionComponent> intersection,
    EvaluateShadowSurfaceCallable evaluate_shadow_surface,
    bool enable_vt, ShadowCacheWait wait_geometry, ShadowCacheWait wait_texture,
    std::shared_ptr<const SceneData> photons) noexcept {
  if (wait_geometry) {
    return make_paged_shadow_trace_emitter(intersection->local_prefix_callable(),
        std::move(evaluate_shadow_surface), std::move(wait_geometry), std::move(wait_texture), photons);
  }
  return [intersection, evaluate_shadow_surface, enable_vt, photons](
             Var<luisa::compute::Ray> shadow_ray, Float ray_dP, Float ray_dD,
             UInt source_object, UInt source_primitive, UInt light_object,
             UInt light_primitive, UInt transparent_maximum,
             UInt storage_capacity, UInt storage_block_size, Float3 throughput,
             Var<ShadowShaderContextCall> context,
             Var<RenderKernelParameters> parameters) noexcept {
    Float3 transmittance = make_float3(1.0f);
    Bool active = true;
    UInt vt_miss = vt_invalid_page;
    UInt ooc_miss = ooc_invalid_geometry;
    Bool first_hit = false;
    UInt shadow_only_skip = 0u;
    UInt first_object = surface_ray::invalid_primitive;
    UInt first_primitive = surface_ray::invalid_primitive;
    UInt first_kind = surface_ray::invalid_primitive;
    Float first_distance = 0.0f;
    Float2 first_barycentric = make_float2(0.0f);
    UInt2 previous_triangle = luisa::compute::make_uint2(~0u);

    // Candidate callbacks have no traversal-order contract. The
    // collector reduces one traversal to the nearest sorted batch;
    // repeat whenever the four slots are full, as in Cycles.
    $while(active) {
      const auto remaining =
          transparent_maximum -
          min(context.path.transparent_depth, transparent_maximum);
      auto batch = intersection->collect(
          shadow_ray, source_object, source_primitive, light_object,
          light_primitive, previous_triangle, remaining, storage_capacity, storage_block_size);
      sort_shadow_intersection_batch(batch);
      $if(batch->blocked != 0u) {
        ooc_miss = select(ooc_invalid_geometry, batch->total,
                          batch->blocked == shadow_result_ooc_miss);
        transmittance = make_float3(0.0f);
        throughput = make_float3(0.0f);
        active = false;
      }
      $else {
        Bool carries_light = true;
        Float last_distance = shadow_ray->t_min();
        $if(batch->count != 0u) {
          $for(index, batch->count) {
            $if(!carries_light) { $break; };
            const auto intersection = batch->hits[index];
            const auto surface = evaluate_shadow_surface(
                shadow_ray, intersection, ray_dP, ray_dD, context, parameters);
            if (enable_vt) {
              $if(surface->vt_miss_page != vt_invalid_page) {
                vt_miss = ite(vt_miss == vt_invalid_page,
                              surface->vt_miss_page, vt_miss);
                carries_light = false;
                transmittance = make_float3(0.0f);
                throughput = make_float3(0.0f);
                $break;
              };
            }
            $if(!first_hit) {
              first_hit = true;
              first_object = surface->object;
              first_primitive = surface->primitive;
              first_kind = surface->kind;
              first_distance = intersection->distance;
              first_barycentric = intersection->barycentric;
            };
            carries_light =
                advance_shadow_surface_state(context, throughput, surface);
            $if(carries_light) {
              shadow_only_skip |= shadow_skip_mask(
                  photons, surface->shadow_only_skip, surface->object, light_object);
              transmittance *= surface->transmittance;
              last_distance = max(last_distance, intersection->distance);
            }
            $else {
              transmittance = make_float3(0.0f);
              throughput = make_float3(0.0f);
            };
          };
        };
        $if(context.volume_bounds_bounce > shadow_volume_bounds_max) {
          carries_light = false;
          transmittance = make_float3(0.0f);
          throughput = make_float3(0.0f);
        };
        active = carries_light &
                 (batch->count ==
                  static_cast<luisa::uint>(shadow_intersection_batch_capacity));
        $if(active) {
          previous_triangle = shadow_continuation_triangle(
              batch->hits[static_cast<uint>(shadow_intersection_batch_capacity) - 1u]);
          shadow_ray->set_t_min(
              surface_ray::intersection_t_offset(last_distance));
        };
      };
    };
    Var<ShadowTraceResultCall> result;
    result->transmittance = transmittance;
    result->throughput = throughput;
    result->first_hit = cast<uint>(first_hit);
    result->shadow_only_skip = shadow_only_skip;
    result->first_object = first_object;
    result->first_primitive = first_primitive;
    result->first_kind = first_kind;
    result->first_distance = first_distance;
    result->first_barycentric = first_barycentric;
    result->vt_miss_page = vt_miss;
    result->ooc_miss_geometry = ooc_miss;
    return result;
  };
}

} // namespace psycles::render::detail
