#pragma once

#include <psycles/luisa/device_execution.h>
#include "path_kernel_scene_traversal.h"
#include "../render/lights/light_links.h"

#include "../render/world/geometry/curve_intersection.h"
#include "../render/world/geometry/indexed_quad_traversal.h"
#include "../render/world/geometry/triangle_self_map.h"
#include "../render/schedule/memory/ooc/accel_cache.h"
#include "path_kernel_curve_primitive.h"
#include "../render/schedule/queues/shadow_storage.h"
#include "../render/schedule/transitions.h"

#include <psycles/luisa/surface_ray.h>
#include <luisa/dsl/coro_func.h>

namespace psycles::luisa_backend::detail::traversal {

inline void initialize_shadow_intersection(Var<ShadowIntersectionCall> &hit,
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

} // namespace psycles::luisa_backend::detail::traversal
