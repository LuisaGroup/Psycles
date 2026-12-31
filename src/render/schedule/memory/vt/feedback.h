#pragma once

#include <cstdint>

#include <luisa/dsl/builtin.h>
#include <luisa/dsl/sugar.h>

namespace psycles::render::detail::vt_feedback {

using namespace luisa::compute;

// The host publishes one epoch for the entire sampling dispatch. Other
// workgroups can hit the same slot, even when they stamp the same value.
inline void stamp_slot(const BufferUInt &slots, const UInt &index,
                       const UInt &epoch) noexcept {
  $if(epoch != 0u) {
    static_cast<void>(slots.atomic(index).exchange(epoch));
  };
}

// Coalesce before the atomic OR. Even an ordinary read used only to
// suppress duplicate misses would race writers of other bits in this word.
inline void record_miss(
    const BufferUInt &buffer,
    const UInt &page_id,
    std::uint32_t warp_size) noexcept {
  const auto key = page_id >> 5u;
  const auto value = 1u << (page_id & 31u);
  if (warp_size <= 1u) {
    static_cast<void>(buffer.atomic(key).fetch_or(value));
    return;
  }
  $if (warp_active_all_equal(key)) {
    const auto merged = warp_active_bit_or(value);
    $if (warp_is_first_active_lane()) {
      static_cast<void>(buffer.atomic(key).fetch_or(merged));
    };
  } $else {
    Bool remaining = true;
    for (std::uint32_t round = 0u; round < 4u; ++round) {
      $if (remaining) {
        const auto peer_key = warp_read_first_active_lane(key);
        const auto match = key == peer_key;
        const auto merged =
            warp_active_bit_or(select(def(0u), value, match));
        $if (match & warp_is_first_active_lane()) {
          static_cast<void>(buffer.atomic(peer_key).fetch_or(merged));
        };
        remaining = remaining & (!match);
      };
    }
    $if (remaining) {
      static_cast<void>(buffer.atomic(key).fetch_or(value));
    };
  };
}

} // namespace psycles::render::detail::vt_feedback
