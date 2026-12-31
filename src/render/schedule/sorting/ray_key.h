#pragma once

#include <luisa/core/logging.h>
#include <luisa/dsl/sugar.h>

namespace psycles::render::detail {

struct RaySpatialGrid {
  luisa::float3 minimum{};
  luisa::float3 inverse_extent{};
};

// 16 cells per world-space axis and a 16x16 octahedral direction map.
// Quantization is used only for the order of the queued frame indices.
inline constexpr unsigned ray_spatial_key_count = 1u << 20u;

[[nodiscard]] inline luisa::compute::UInt spatial_ray_key(
    const RaySpatialGrid &grid, luisa::compute::Expr<luisa::float3> origin,
    luisa::compute::Expr<luisa::float3> direction) noexcept {
  using namespace luisa::compute;
  const Float3 position = clamp((origin - grid.minimum) * grid.inverse_extent, 0.0f, 1.0f);
  const auto bin = [](Expr<float> unit) {
    return min((unit * 16.0f).cast<luisa::uint>(), 15u);
  };
  const auto spread = [](UInt x) {
    x = (x | (x << 4u)) & 0xc3u;
    return (x | (x << 2u)) & 0x249u;
  };
  const UInt cell = spread(bin(position.x)) | (spread(bin(position.y)) << 1u) |
                    (spread(bin(position.z)) << 2u);
  const auto norm = max(abs(direction.x) + abs(direction.y) + abs(direction.z), 1.0e-20f);
  const Float2 xy = direction.xy() / norm;
  const Float2 folded = (1.0f - abs(xy.yx())) *
                        make_float2(ite(xy.x < 0.0f, -1.0f, 1.0f), ite(xy.y < 0.0f, -1.0f, 1.0f));
  const Float2 uv = clamp(0.5f * ite(direction.z < 0.0f, folded, xy) + 0.5f, 0.0f, 1.0f);
  return (cell << 8u) | (bin(uv.y) << 4u) | bin(uv.x);
}

} // namespace psycles::render::detail
