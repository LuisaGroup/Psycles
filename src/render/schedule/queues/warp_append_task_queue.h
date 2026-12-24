#pragma once

#include <luisa/dsl/builtin.h>
#include <luisa/dsl/sugar.h>
#include <luisa/dsl/var.h>
#include <luisa/runtime/buffer.h>

#include <cstdint>

namespace psycles::luisa_backend::detail {

// Warp-aggregated dynamic append slot allocation into an atomic counter buffer.
// When warp_size > 1, active lanes coalesce into a single warp-leader atomic,
// so wave32, Wave64, and SIMD widths (e.g. W8) all benefit from warp aggregation.
[[nodiscard]] inline luisa::compute::UInt warp_append_slot(
    const luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>> &counters,
    luisa::compute::Expr<std::uint32_t> counter_index,
    std::uint32_t warp_size) noexcept {
  luisa::compute::UInt slot = 0u;
  if (warp_size > 1u) {
    const auto active_lanes = luisa::compute::warp_active_count_bits(true);
    const auto lane_prefix = luisa::compute::warp_prefix_count_bits(true);
    luisa::compute::UInt base_slot = 0u;
    $if(lane_prefix == 0u) {
      base_slot = counters.atomic(counter_index).fetch_add(active_lanes);
    };
    slot = luisa::compute::warp_read_first_active_lane(base_slot) + lane_prefix;
  } else {
    slot = counters.atomic(counter_index).fetch_add(1u);
  }
  return slot;
}

[[nodiscard]] inline luisa::compute::UInt warp_append_slot(
    const luisa::compute::Buffer<luisa::uint> &counters,
    luisa::compute::Expr<std::uint32_t> counter_index,
    std::uint32_t warp_size) noexcept {
  return warp_append_slot(
      luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>>{counters},
      counter_index, warp_size);
}

// OPT-06: Bounded warp match-peeling. Secondary-bounce warps commonly carry a
// handful of distinct keys rather than one uniform key, so
// `warp_active_all_equal` fails even though most lanes still share a key.
// Instead of degrading the whole warp to per-lane atomics, peel up to
// `warp_peel_max_rounds` distinct keys per warp: each round elects the key of
// the first still-remaining active lane, coalesces every matching active lane
// into a single leader atomic, and marks those lanes resolved. Only lanes
// still unresolved after the bounded rounds fall back to per-lane atomics, so
// every lane is accounted for exactly once.
inline constexpr std::uint32_t warp_peel_max_rounds = 4u;

// Fast LDS-targeted histogram increment: on shared memory (LDS), atomic
// latency is ~10x lower than global L2 atomics, so multi-round peeling costs
// more in ballot/shuffle/code-size than it saves on divergent warps. Keep the
// zero-overhead `warp_active_all_equal` fast path for coherent warps and fall
// directly to per-lane LDS atomics otherwise.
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

// Warp-coalesced token counter update where token t > 0 increments counters[t - 1].
inline void warp_atomic_add_token_count(
    const luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>> &counters,
    luisa::compute::Expr<std::uint32_t> token,
    std::uint32_t warp_size,
    bool guaranteed_nonzero = false) noexcept {
  const auto inc_one = [&]() noexcept {
    if (guaranteed_nonzero) {
      counters.atomic(token - 1u).fetch_add(1u);
    } else {
      $if(token != 0u) {
        counters.atomic(token - 1u).fetch_add(1u);
      };
    }
  };
  const auto add_group = [&](const auto &peer_token) noexcept {
    const auto total = luisa::compute::warp_active_count_bits(true);
    const auto is_leader = luisa::compute::warp_is_first_active_lane();
    if (guaranteed_nonzero) {
      $if(is_leader) {
        counters.atomic(peer_token - 1u).fetch_add(total);
      };
    } else {
      $if((peer_token != 0u) & is_leader) {
        counters.atomic(peer_token - 1u).fetch_add(total);
      };
    }
  };
  if (warp_size > 1u) {
    $if(luisa::compute::warp_active_all_equal(token)) {
      add_group(token);
    }
    $else {
      luisa::compute::Bool remaining = true;
      for (std::uint32_t round = 0u; round < warp_peel_max_rounds; ++round) {
        $if(remaining) {
          const auto peer_token =
              luisa::compute::warp_read_first_active_lane(token);
          $if(token == peer_token) {
            add_group(peer_token);
            remaining = false;
          };
        };
      };
      $if(remaining) {
        inc_one();
      };
    };
  } else {
    inc_one();
  }
}

inline void warp_atomic_add_token_count(
    const luisa::compute::Buffer<luisa::uint> &counters,
    luisa::compute::Expr<std::uint32_t> token,
    std::uint32_t warp_size,
    bool guaranteed_nonzero = false) noexcept {
  warp_atomic_add_token_count(
      luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>>{counters},
      token, warp_size, guaranteed_nonzero);
}

} // namespace psycles::luisa_backend::detail
