#pragma once

#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>

namespace psycles::luisa_backend::detail {

// This is evaluated before the normal 2D sampler converts V to image rows.
// Translating by the integer tile origin leaves both UV derivatives intact.
[[nodiscard]] inline luisa::compute::UInt resolve_udim_binding(
    luisa::compute::Expr<luisa::compute::Buffer<luisa::uint2>> lookup,
    luisa::uint logical_count, luisa::compute::Expr<int> image_id,
    luisa::compute::Float2 &uv, luisa::compute::UInt &fallback_end,
    luisa::compute::Bool &first_row_at_v_zero) noexcept {
  using namespace luisa::compute;
  UInt binding = ~0u;
  const auto id = image_id.cast<luisa::uint>();
  $if (id < logical_count) {
    const auto range = lookup.read(id);
    fallback_end = select(0u, range.x, (range.y & 0x80000000u) != 0u);
    first_row_at_v_zero = (range.y & 0x40000000u) != 0u;
    const auto count = range.y & 0x3fffffffu;
    $if (count == 0u) {
      binding = id;
    }
    // The next representable float below this upper bound is 429496608.
    // This also rejects NaNs and infinities before converting to integers.
    $elif ((uv.x >= 0.0f) & (uv.x < 10.0f) &
           (uv.y >= 0.0f) & (uv.y < 429496640.0f)) {
      const auto origin = floor(uv);
      const auto number = 1001u + origin.x.cast<luisa::uint>() +
                          10u * origin.y.cast<luisa::uint>();
      UInt lo = range.x;
      UInt hi = range.x + count;
      $while (lo < hi) {
        const UInt mid = lo + ((hi - lo) >> 1u);
        const auto tile = lookup.read(mid);
        $if (tile.x < number) { lo = mid + 1u; }
        $elif (tile.x > number) { hi = mid; }
        $else {
          binding = tile.y;
          uv -= origin;
          $break;
        };
      };
    };
  };
  return binding;
}

} // namespace psycles::luisa_backend::detail
