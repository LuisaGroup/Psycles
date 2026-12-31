#pragma once

#include <luisa/dsl/builtin.h>
#include <luisa/dsl/sugar.h>
#include <luisa/dsl/var.h>

#include <cstdint>

namespace psycles::core::device {

// Bounded warp match-peeling. Active lanes in a warp often carry a
// handful of distinct keys rather than one uniform key, so
// `warp_active_all_equal` fails even though most lanes still share a key.
// Instead of degrading the whole warp to per-lane atomics, peel up to
// `warp_peel_max_rounds` distinct keys per warp: each round elects the key of
// the first still-remaining active lane, coalesces every matching active lane
// into a single leader atomic, and marks those lanes resolved. Only lanes
// still unresolved after the bounded rounds fall back to per-lane atomics, so
// every lane is accounted for exactly once.
inline constexpr std::uint32_t warp_peel_max_rounds = 4u;

// In shared memory, aggregate uniform keys and use per-lane atomics for
// divergent keys to avoid the extra ballot and shuffle rounds.
template<typename Target>
inline void warp_atomic_histogram_add_lds(
    const Target &target,
    luisa::compute::Expr<std::uint32_t> key,
    std::uint32_t warp_size) noexcept {
  if (warp_size <= 1u) {
    target.atomic(key).fetch_add(1u);
    return;
  }
  $if(luisa::compute::warp_active_all_equal(key)) {
    const auto total = luisa::compute::warp_active_count_bits(true);
    $if(luisa::compute::warp_is_first_active_lane()) {
      target.atomic(key).fetch_add(total);
    };
  }
  $else {
    target.atomic(key).fetch_add(1u);
  };
}

// Fast LDS-targeted slot allocation (same rationale as
// `warp_atomic_histogram_add_lds`).
template<typename Target>
[[nodiscard]] inline luisa::compute::UInt warp_atomic_alloc_slot_lds(
    const Target &target,
    luisa::compute::Expr<std::uint32_t> key,
    std::uint32_t warp_size) noexcept {
  luisa::compute::UInt slot = 0u;
  if (warp_size <= 1u) {
    slot = target.atomic(key).fetch_add(1u);
    return slot;
  }
  $if(luisa::compute::warp_active_all_equal(key)) {
    const auto rank = luisa::compute::warp_prefix_count_bits(true);
    const auto total = luisa::compute::warp_active_count_bits(true);
    luisa::compute::UInt base = 0u;
    $if(luisa::compute::warp_is_first_active_lane()) {
      base = target.atomic(key).fetch_add(total);
    };
    slot = luisa::compute::warp_read_first_active_lane(base) + rank;
  }
  $else {
    slot = target.atomic(key).fetch_add(1u);
  };
  return slot;
}

// Warp-aggregated histogram increment for global memory: adds 1 to target[key]
// for every active lane. Fast path when all active lanes share the same key;
// otherwise bounded warp match-peeling. `target` may be a BufferVar or Shared.
template<typename Target>
inline void warp_atomic_histogram_add(
    const Target &target,
    luisa::compute::Expr<std::uint32_t> key,
    std::uint32_t warp_size) noexcept {
  if (warp_size <= 1u) {
    target.atomic(key).fetch_add(1u);
    return;
  }
  $if(luisa::compute::warp_active_all_equal(key)) {
    const auto total = luisa::compute::warp_active_count_bits(true);
    $if(luisa::compute::warp_is_first_active_lane()) {
      target.atomic(key).fetch_add(total);
    };
  }
  $else {
    luisa::compute::Bool remaining = true;
    for (std::uint32_t round = 0u; round < warp_peel_max_rounds; ++round) {
      $if(remaining) {
        const auto peer_key =
            luisa::compute::warp_read_first_active_lane(key);
        $if(key == peer_key) {
          const auto group_size =
              luisa::compute::warp_active_count_bits(true);
          $if(luisa::compute::warp_is_first_active_lane()) {
            target.atomic(peer_key).fetch_add(group_size);
          };
          remaining = false;
        };
      };
    };
    $if(remaining) {
      target.atomic(key).fetch_add(1u);
    };
  };
}

// Warp-aggregated per-key slot allocation: returns a distinct slot in bucket
// `key` for every active lane. Same-key lanes receive a contiguous,
// lane-order-preserving range from one leader `fetch_add(group_size)`. Fast
// path when all active lanes share the same key; otherwise bounded warp
// match-peeling. `target` may be a BufferVar or a Shared array.
template<typename Target>
[[nodiscard]] inline luisa::compute::UInt warp_atomic_alloc_slot(
    const Target &target,
    luisa::compute::Expr<std::uint32_t> key,
    std::uint32_t warp_size) noexcept {
  luisa::compute::UInt slot = 0u;
  if (warp_size <= 1u) {
    slot = target.atomic(key).fetch_add(1u);
    return slot;
  }
  $if(luisa::compute::warp_active_all_equal(key)) {
    const auto rank = luisa::compute::warp_prefix_count_bits(true);
    const auto total = luisa::compute::warp_active_count_bits(true);
    luisa::compute::UInt base = 0u;
    $if(luisa::compute::warp_is_first_active_lane()) {
      base = target.atomic(key).fetch_add(total);
    };
    slot = luisa::compute::warp_read_first_active_lane(base) + rank;
  }
  $else {
    luisa::compute::Bool remaining = true;
    for (std::uint32_t round = 0u; round < warp_peel_max_rounds; ++round) {
      $if(remaining) {
        const auto peer_key =
            luisa::compute::warp_read_first_active_lane(key);
        $if(key == peer_key) {
          const auto rank = luisa::compute::warp_prefix_count_bits(true);
          const auto total = luisa::compute::warp_active_count_bits(true);
          luisa::compute::UInt base = 0u;
          $if(luisa::compute::warp_is_first_active_lane()) {
            base = target.atomic(peer_key).fetch_add(total);
          };
          slot = luisa::compute::warp_read_first_active_lane(base) + rank;
          remaining = false;
        };
      };
    };
    $if(remaining) {
      slot = target.atomic(key).fetch_add(1u);
    };
  };
  return slot;
}

} // namespace psycles::core::device
