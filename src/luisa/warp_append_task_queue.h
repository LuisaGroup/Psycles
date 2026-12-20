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
  if (warp_size > 1u) {
    $if(luisa::compute::warp_active_all_equal(token)) {
      const auto total = luisa::compute::warp_active_count_bits(true);
      const auto is_leader = luisa::compute::warp_is_first_active_lane();
      if (guaranteed_nonzero) {
        $if(is_leader) {
          counters.atomic(token - 1u).fetch_add(total);
        };
      } else {
        $if((token != 0u) & is_leader) {
          counters.atomic(token - 1u).fetch_add(total);
        };
      }
    }
    $else {
      inc_one();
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
