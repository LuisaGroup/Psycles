// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "types.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace psycles::render::detail::nrc {

// Instant-NGP geometric resolution per level: N_l = floor(N_min * b^l).
[[nodiscard]] inline std::array<std::uint32_t, kHashLevels>
compute_hash_level_resolutions() noexcept {
  std::array<std::uint32_t, kHashLevels> res{};
  const double b = std::exp((std::log(static_cast<double>(kHashMaxRes)) -
                             std::log(static_cast<double>(kHashMinRes))) /
                            static_cast<double>(kHashLevels - 1u));
  for (std::uint32_t l = 0u; l < kHashLevels; ++l) {
    res[l] = std::max<std::uint32_t>(
        2u, static_cast<std::uint32_t>(std::floor(
                static_cast<double>(kHashMinRes) * std::pow(b, static_cast<double>(l)))));
  }
  return res;
}

// Load a 2-channel feature vector from either Buffer<float2> (train) or Buffer<half2> (EMA infer).
template<typename HashElem>
[[nodiscard]] inline Float2 nrc_read_hash_entry(
    const BufferVar<HashElem> &hash_table, UInt entry_idx) noexcept {
  if constexpr (std::is_same_v<HashElem, luisa::half2>) {
    const auto h = hash_table.read(entry_idx);
    return make_float2(cast<float>(h.x), cast<float>(h.y));
  } else {
    return hash_table.read(entry_idx);
  }
}

// Factored 8-corner trilinear lookup into a single HashGrid level (zero loop/select overhead).
template<typename HashElem>
[[nodiscard]] inline Float2 nrc_sample_hash_level(
    const BufferVar<HashElem> &hash_table,
    Float3 p_norm,
    std::uint32_t level_idx,
    std::uint32_t res_u,
    UInt table_size,
    UInt table_mask) noexcept {
  const float res_f = static_cast<float>(res_u);
  const std::uint32_t res_p1_u = res_u + 1u;
  const UInt level_base = level_idx * table_size;

  const Float3 scaled = p_norm * res_f;
  const Float3 fl = floor(scaled);
  const UInt x0 = cast<std::uint32_t>(fl.x);
  const UInt y0 = cast<std::uint32_t>(fl.y);
  const UInt z0 = cast<std::uint32_t>(fl.z);
  const UInt x1 = x0 + 1u;
  const UInt y1 = y0 + 1u;
  const UInt z1 = z0 + 1u;
  const Float3 f = scaled - fl;

  // Coarse levels with (res + 1)^3 <= table_size use collision-free dense indexing.
  const Bool is_dense =
      (res_p1_u <= 64u) ? (UInt{res_p1_u * res_p1_u * res_p1_u} <= table_size) : Bool{false};

  Float2 v000, v100, v010, v110, v001, v101, v011, v111;
  $if(is_dense) {
    const UInt dy0 = y0 * res_p1_u;
    const UInt dy1 = y1 * res_p1_u;
    const UInt dz0 = z0 * (res_p1_u * res_p1_u);
    const UInt dz1 = z1 * (res_p1_u * res_p1_u);
    const UInt b00 = level_base + dy0 + dz0;
    const UInt b10 = level_base + dy1 + dz0;
    const UInt b01 = level_base + dy0 + dz1;
    const UInt b11 = level_base + dy1 + dz1;
    v000 = nrc_read_hash_entry(hash_table, b00 + x0);
    v100 = nrc_read_hash_entry(hash_table, b00 + x1);
    v010 = nrc_read_hash_entry(hash_table, b10 + x0);
    v110 = nrc_read_hash_entry(hash_table, b10 + x1);
    v001 = nrc_read_hash_entry(hash_table, b01 + x0);
    v101 = nrc_read_hash_entry(hash_table, b01 + x1);
    v011 = nrc_read_hash_entry(hash_table, b11 + x0);
    v111 = nrc_read_hash_entry(hash_table, b11 + x1);
  }
  $else {
    const UInt hy0 = y0 * 2654435761u;
    const UInt hy1 = y1 * 2654435761u;
    const UInt hz0 = z0 * 805459861u;
    const UInt hz1 = z1 * 805459861u;
    const UInt yz00 = hy0 ^ hz0;
    const UInt yz10 = hy1 ^ hz0;
    const UInt yz01 = hy0 ^ hz1;
    const UInt yz11 = hy1 ^ hz1;
    v000 = nrc_read_hash_entry(hash_table, level_base + ((x0 ^ yz00) & table_mask));
    v100 = nrc_read_hash_entry(hash_table, level_base + ((x1 ^ yz00) & table_mask));
    v010 = nrc_read_hash_entry(hash_table, level_base + ((x0 ^ yz10) & table_mask));
    v110 = nrc_read_hash_entry(hash_table, level_base + ((x1 ^ yz10) & table_mask));
    v001 = nrc_read_hash_entry(hash_table, level_base + ((x0 ^ yz01) & table_mask));
    v101 = nrc_read_hash_entry(hash_table, level_base + ((x1 ^ yz01) & table_mask));
    v011 = nrc_read_hash_entry(hash_table, level_base + ((x0 ^ yz11) & table_mask));
    v111 = nrc_read_hash_entry(hash_table, level_base + ((x1 ^ yz11) & table_mask));
  };

  const Float2 c00 = lerp(v000, v100, f.x);
  const Float2 c10 = lerp(v010, v110, f.x);
  const Float2 c01 = lerp(v001, v101, f.x);
  const Float2 c11 = lerp(v011, v111, f.x);
  const Float2 c0 = lerp(c00, c10, f.y);
  const Float2 c1 = lerp(c01, c11, f.y);
  return lerp(c0, c1, f.z);
}

// Factored 8-corner atomic scatter backward for 12 HashGrid levels (from 6 Float4 gradients).
inline void nrc_hash_grid_backward_reg4(
    const BufferVar<float> &hash_grad,
    const Var<NrcGridParamsGpu> &grid,
    Float3 pos,
    const std::array<Float4, kHashLevels / 2u> &d_hash4,
    const std::array<std::uint32_t, kHashLevels> &level_res) noexcept {
  const Float3 p_norm = clamp((pos - grid.bbox_min) * grid.inv_bbox_extent,
                              make_float3(0.0f), make_float3(0.999999f));

  auto scatter_level = [&](std::uint32_t l, Float2 g) noexcept {
    $if((g.x != 0.0f) | (g.y != 0.0f)) {
      const std::uint32_t res_u = level_res[l];
      const std::uint32_t res_p1_u = res_u + 1u;
      const UInt level_base = l * grid.hash_table_size;

      const Float3 scaled = p_norm * static_cast<float>(res_u);
      const Float3 fl = floor(scaled);
      const UInt x0 = cast<std::uint32_t>(fl.x);
      const UInt y0 = cast<std::uint32_t>(fl.y);
      const UInt z0 = cast<std::uint32_t>(fl.z);
      const UInt x1 = x0 + 1u;
      const UInt y1 = y0 + 1u;
      const UInt z1 = z0 + 1u;
      const Float3 f = scaled - fl;
      const Float3 omf = make_float3(1.0f) - f;

      const Float w00 = omf.y * omf.z;
      const Float w10 = f.y * omf.z;
      const Float w01 = omf.y * f.z;
      const Float w11 = f.y * f.z;

      auto add_pair = [&](UInt idx0, UInt idx1, Float wyz) noexcept {
        const Float wa = omf.x * wyz;
        const Float wb = f.x * wyz;
        const UInt a0 = idx0 * 2u;
        const UInt a1 = idx1 * 2u;
        hash_grad.atomic(a0).fetch_add(wa * g.x);
        hash_grad.atomic(a0 + 1u).fetch_add(wa * g.y);
        hash_grad.atomic(a1).fetch_add(wb * g.x);
        hash_grad.atomic(a1 + 1u).fetch_add(wb * g.y);
      };

      const Bool is_dense =
          (res_p1_u <= 64u) ? (UInt{res_p1_u * res_p1_u * res_p1_u} <= grid.hash_table_size) : Bool{false};
      $if(is_dense) {
        const UInt dy0 = y0 * res_p1_u;
        const UInt dy1 = y1 * res_p1_u;
        const UInt dz0 = z0 * (res_p1_u * res_p1_u);
        const UInt dz1 = z1 * (res_p1_u * res_p1_u);
        const UInt b00 = level_base + dy0 + dz0;
        const UInt b10 = level_base + dy1 + dz0;
        const UInt b01 = level_base + dy0 + dz1;
        const UInt b11 = level_base + dy1 + dz1;
        add_pair(b00 + x0, b00 + x1, w00);
        add_pair(b10 + x0, b10 + x1, w10);
        add_pair(b01 + x0, b01 + x1, w01);
        add_pair(b11 + x0, b11 + x1, w11);
      }
      $else {
        const UInt hy0 = y0 * 2654435761u;
        const UInt hy1 = y1 * 2654435761u;
        const UInt hz0 = z0 * 805459861u;
        const UInt hz1 = z1 * 805459861u;
        const UInt yz00 = hy0 ^ hz0;
        const UInt yz10 = hy1 ^ hz0;
        const UInt yz01 = hy0 ^ hz1;
        const UInt yz11 = hy1 ^ hz1;
        add_pair(level_base + ((x0 ^ yz00) & grid.hash_table_mask),
                 level_base + ((x1 ^ yz00) & grid.hash_table_mask), w00);
        add_pair(level_base + ((x0 ^ yz10) & grid.hash_table_mask),
                 level_base + ((x1 ^ yz10) & grid.hash_table_mask), w10);
        add_pair(level_base + ((x0 ^ yz01) & grid.hash_table_mask),
                 level_base + ((x1 ^ yz01) & grid.hash_table_mask), w01);
        add_pair(level_base + ((x0 ^ yz11) & grid.hash_table_mask),
                 level_base + ((x1 ^ yz11) & grid.hash_table_mask), w11);
      };
    };
  };

  for (std::uint32_t pair = 0u; pair < kHashLevels / 2u; ++pair) {
    scatter_level(pair * 2u + 0u, d_hash4[pair].xy());
    scatter_level(pair * 2u + 1u, d_hash4[pair].zw());
  }
}

} // namespace psycles::render::detail::nrc
