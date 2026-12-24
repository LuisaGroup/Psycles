#pragma once

#include "nrc_types.h"
#include "nrc_transport.h"

#include <array>
#include <cmath>
#include <memory>

namespace psycles::luisa_backend::detail::nrc {

// Apply only the cached suffix. Analytic emission, miss and NEE contributions
// belong to the prefix, and alpha is independent of the cache.
[[nodiscard]] inline Float4 nrc_add_prediction(Float4 rad, Float3 weight, Float3 output) noexcept {
  const Float3 raw_pred = max(output, make_float3(0.0f));
  const Float3 rgb = nrc_add_suffix(rad.xyz(), weight, raw_pred, [](Float3 cached) noexcept {
    return select(make_float3(0.0f), cached, is_finite3(cached));
  });
  return make_float4(rgb, rad.w);
}

// Padded per-slice stride (multiple of 128) for warp-aligned Split-K MLP gradient reduction.
inline constexpr std::uint32_t kMlpParamStride =
    ((kMlpParamCount + kNrcBlockSize - 1u) / kNrcBlockSize) * kNrcBlockSize;

// ---------------------------------------------------------------------------
// Multi-Resolution Hash Grid Encoding + Auxiliary Shading Features (48-D)
// ---------------------------------------------------------------------------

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

// Encode world-space shading query into the first 12 slots of a Float4 register array (48-D).
template<typename HashElem, std::size_t ArrayN>
inline void nrc_encode_features_reg4(
    const BufferVar<HashElem> &hash_table,
    const Var<NrcGridParamsGpu> &grid,
    Float3 pos,
    Float3 wo,
    Float3 normal,
    Float roughness,
    Float3 diffuse_albedo,
    Float3 specular_albedo,
    const std::array<std::uint32_t, kHashLevels> &level_res,
    std::array<Float4, ArrayN> &out_x) noexcept {
  static_assert(ArrayN >= kInputDim4);
  const Float3 p_norm = clamp((pos - grid.bbox_min) * grid.inv_bbox_extent,
                              make_float3(0.0f), make_float3(0.999999f));

  // 1) Multi-Resolution Hash Grid: 12 levels x 2 features = 6 Float4 registers (0..5).
  for (std::uint32_t pair = 0u; pair < kHashLevels / 2u; ++pair) {
    const std::uint32_t l0 = pair * 2u;
    const std::uint32_t l1 = l0 + 1u;
    const Float2 f0 = nrc_sample_hash_level(
        hash_table, p_norm, l0, level_res[l0], grid.hash_table_size, grid.hash_table_mask);
    const Float2 f1 = nrc_sample_hash_level(
        hash_table, p_norm, l1, level_res[l1], grid.hash_table_size, grid.hash_table_mask);
    out_x[pair] = make_float4(f0.x, f0.y, f1.x, f1.y);
  }

  // 2) Degree 1 + Degree 2 Spherical Harmonics of wo (8 dims -> Float4[6..7]).
  const Float3 d = wo;
  out_x[6u] = make_float4(d.x, d.y, d.z, d.x * d.y);
  out_x[7u] = make_float4(d.y * d.z, d.z * d.x, d.x * d.x - d.y * d.y, 0.5f * (3.0f * d.z * d.z - 1.0f));

  // 3) Shading normal (3) + first OneBlob bin (1) -> Float4[8].
  const Float r_mapped = clamp(1.0f - exp(-max(roughness, 0.0f)), 0.0f, 1.0f);
  constexpr float kInv2Sigma2 = 1.0f / (2.0f * 0.25f * 0.25f);
  const Float b0 = exp(-(r_mapped - 0.125f) * (r_mapped - 0.125f) * kInv2Sigma2);
  const Float b1 = exp(-(r_mapped - 0.375f) * (r_mapped - 0.375f) * kInv2Sigma2);
  const Float b2 = exp(-(r_mapped - 0.625f) * (r_mapped - 0.625f) * kInv2Sigma2);
  const Float b3 = exp(-(r_mapped - 0.875f) * (r_mapped - 0.875f) * kInv2Sigma2);
  out_x[8u] = make_float4(normal.x, normal.y, normal.z, b0);

  // 4) Remaining OneBlob bins (3) + diffuse_albedo.x (1) -> Float4[9].
  out_x[9u] = make_float4(b1, b2, b3, diffuse_albedo.x);

  // 5) diffuse_albedo.yz (2) + specular_albedo.xy (2) -> Float4[10].
  out_x[10u] = make_float4(diffuse_albedo.y, diffuse_albedo.z, specular_albedo.x, specular_albedo.y);

  // 6) specular_albedo.z (1) + normalized position 2*p - 1 (3) -> Float4[11].
  out_x[11u] = make_float4(specular_albedo.z,
                           2.0f * p_norm.x - 1.0f,
                           2.0f * p_norm.y - 1.0f,
                           2.0f * p_norm.z - 1.0f);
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

// ---------------------------------------------------------------------------
// Register-Resident, 4x4-Blocked Shared-Memory Float4 MLP Helpers
// ---------------------------------------------------------------------------
// Every weight row is staged in Shared<float4> (128-bit LDS broadcasts across the warp).
// All activation/delta arrays use compile-time indexed std::array<Float4, N> so the
// compiler keeps them 100% in SSA registers with zero local memory spill.

inline void nrc_load_layer_shared4(
    const BufferVar<float> &mlp_weights,
    Shared<luisa::float4> &sh_w,
    Shared<float> &sh_b,
    std::uint32_t w_offset,
    std::uint32_t w_count_floats,
    std::uint32_t b_offset,
    std::uint32_t b_count_floats) noexcept {
  const std::uint32_t w_count4 = w_count_floats / 4u;
  UInt idx = thread_x();
  $while(idx < w_count4) {
    const UInt base = w_offset + idx * 4u;
    sh_w[idx] = make_float4(mlp_weights.read(base + 0u),
                            mlp_weights.read(base + 1u),
                            mlp_weights.read(base + 2u),
                            mlp_weights.read(base + 3u));
    idx += kNrcBlockSize;
  };
  $if(b_count_floats > 0u) {
    UInt bi = thread_x();
    $if(bi < b_count_floats) {
      sh_b[bi] = mlp_weights.read(b_offset + bi);
    };
  };
  sync_block();
}

// Forward pass for a hidden layer: OutDim4 * 4 outputs from first InDim4 * 4 inputs.
// Processes 4 outputs per inner loop so each input Float4 is reused 4x in registers.
template<std::uint32_t InDim4, std::uint32_t OutDim4, bool ApplyRelu, std::size_t InArrN>
inline void nrc_linear_fwd_reg4(
    const Shared<luisa::float4> &sh_w,
    const Shared<float> &sh_b,
    const std::array<Float4, InArrN> &in_v,
    std::array<Float4, OutDim4> &out_v) noexcept {
  static_assert(InArrN >= InDim4);
  for (std::uint32_t o4 = 0u; o4 < OutDim4; ++o4) {
    const std::uint32_t o = o4 * 4u;
    Float a0 = sh_b[o + 0u];
    Float a1 = sh_b[o + 1u];
    Float a2 = sh_b[o + 2u];
    Float a3 = sh_b[o + 3u];
    for (std::uint32_t j4 = 0u; j4 < InDim4; ++j4) {
      const Float4 x = in_v[j4];
      a0 += dot(sh_w[(o + 0u) * InDim4 + j4], x);
      a1 += dot(sh_w[(o + 1u) * InDim4 + j4], x);
      a2 += dot(sh_w[(o + 2u) * InDim4 + j4], x);
      a3 += dot(sh_w[(o + 3u) * InDim4 + j4], x);
    }
    Float4 r = make_float4(a0, a1, a2, a3);
    if constexpr (ApplyRelu) {
      r = max(r, make_float4(0.0f));
    }
    out_v[o4] = r;
  }
}

// Forward pass for the 3-channel RGB output layer (64 -> 3, linear).
inline Float3 nrc_linear_out3_reg4(
    const Shared<luisa::float4> &sh_w,
    const Shared<float> &sh_b,
    const std::array<Float4, kHiddenDim4> &in_v) noexcept {
  Float a0 = sh_b[0u];
  Float a1 = sh_b[1u];
  Float a2 = sh_b[2u];
  for (std::uint32_t j4 = 0u; j4 < kHiddenDim4; ++j4) {
    const Float4 x = in_v[j4];
    a0 += dot(sh_w[0u * kHiddenDim4 + j4], x);
    a1 += dot(sh_w[1u * kHiddenDim4 + j4], x);
    a2 += dot(sh_w[2u * kHiddenDim4 + j4], x);
  }
  return make_float3(a0, a1, a2);
}

// Backward pass for the 3-channel output layer: d_in = W3^T * d3 (masked by h2 > 0).
inline void nrc_linear_bwd_out3_reg4(
    const Shared<luisa::float4> &sh_w,
    Float3 d3,
    const std::array<Float4, kHiddenDim4> &h2,
    std::array<Float4, kHiddenDim4> &d2) noexcept {
  for (std::uint32_t j4 = 0u; j4 < kHiddenDim4; ++j4) {
    const Float4 acc = sh_w[0u * kHiddenDim4 + j4] * d3.x +
                       sh_w[1u * kHiddenDim4 + j4] * d3.y +
                       sh_w[2u * kHiddenDim4 + j4] * d3.z;
    d2[j4] = select(make_float4(0.0f), acc, h2[j4] > make_float4(0.0f));
  }
}

// Transpose-free 4-wide vectorized backward pass: d_in[0..OutInDim4-1] = W^T * d_out.
template<std::uint32_t InDim4, std::uint32_t OutDim4, std::uint32_t KeepInDim4, bool MaskRelu>
inline void nrc_linear_bwd_reg4(
    const Shared<luisa::float4> &sh_w,
    const std::array<Float4, OutDim4> &d_out,
    const std::array<Float4, KeepInDim4> &prev_act,
    std::array<Float4, KeepInDim4> &d_in) noexcept {
  for (std::uint32_t j4 = 0u; j4 < KeepInDim4; ++j4) {
    Float4 acc = make_float4(0.0f);
    for (std::uint32_t o4 = 0u; o4 < OutDim4; ++o4) {
      const std::uint32_t o = o4 * 4u;
      const Float4 d4 = d_out[o4];
      acc += sh_w[(o + 0u) * InDim4 + j4] * d4.x;
      acc += sh_w[(o + 1u) * InDim4 + j4] * d4.y;
      acc += sh_w[(o + 2u) * InDim4 + j4] * d4.z;
      acc += sh_w[(o + 3u) * InDim4 + j4] * d4.w;
    }
    if constexpr (MaskRelu) {
      d_in[j4] = select(make_float4(0.0f), acc, prev_act[j4] > make_float4(0.0f));
    } else {
      d_in[j4] = acc;
    }
  }
}

// Write a compile-time register array of Float4s to flat Buffer<float> (sample s).
template<std::uint32_t N4>
inline void nrc_store_act_f4(
    const BufferVar<float> &buf, UInt s, const std::array<Float4, N4> &v) noexcept {
  const UInt base = s * (N4 * 4u);
  for (std::uint32_t i = 0u; i < N4; ++i) {
    const Float4 c = v[i];
    buf.write(base + i * 4u + 0u, c.x);
    buf.write(base + i * 4u + 1u, c.y);
    buf.write(base + i * 4u + 2u, c.z);
    buf.write(base + i * 4u + 3u, c.w);
  }
}

// ---------------------------------------------------------------------------
// Compiled NRC Network Kernels Bundle
// ---------------------------------------------------------------------------

struct NrcNetworkKernels {
  // 1) Finalize training chains: EMA half2 HashGrid + register-blocked MLP tail eval + backprop.
  using FinalizeTrainShader = Shader1D<
      Buffer<NrcTrainVertexGpu>,
      Buffer<NrcTrainChainMetaGpu>,
      Buffer<NrcQueryRecordGpu>,
      Buffer<NrcTrainSampleGpu>,
      Buffer<luisa::uint>,
      Buffer<luisa::half2>,         // hash_weights_ema (half2)
      Buffer<float>,                // mlp_weights_ema
      NrcGridParamsGpu,
      luisa::uint,
      luisa::uint,
      luisa::uint>;

  // 2) Training forward + backward pass for mini-batch of B samples.
  using TrainFwdBwdShader = Shader1D<
      Buffer<NrcTrainSampleGpu>,
      Buffer<luisa::uint>,
      Buffer<luisa::float2>,        // hash_weights (float2)
      Buffer<float>,                // mlp_weights
      Buffer<float>,                // hash_grad (atomic)
      Buffer<float>,                // act_x  (B * 48)
      Buffer<float>,                // act_h0 (B * 64)
      Buffer<float>,                // act_h1 (B * 64)
      Buffer<float>,                // act_h2 (B * 64)
      Buffer<float>,                // del_0  (B * 64)
      Buffer<float>,                // del_1  (B * 64)
      Buffer<float>,                // del_2  (B * 64)
      Buffer<float>,                // del_3  (B * 3)
      NrcGridParamsGpu,
      luisa::uint,
      luisa::uint>;

  // 3a) Split-K parallel MLP weight gradient reduction (16x SM occupancy + 4-way unroll).
  using TrainMlpGradSplitKShader = Shader1D<
      Buffer<float>,                // mlp_grad_partial (kMlpGradSplitK * kMlpParamCount)
      Buffer<float>,                // act_x
      Buffer<float>,                // act_h0
      Buffer<float>,                // act_h1
      Buffer<float>,                // act_h2
      Buffer<float>,                // del_0
      Buffer<float>,                // del_1
      Buffer<float>,                // del_2
      Buffer<float>,                // del_3
      Buffer<luisa::uint>,          // sample_counter
      luisa::uint>;                 // batch_size

  // 3b) Finalize Split-K sum + Adam + EMA update for MLP parameters.
  using TrainMlpAdamReduceShader = Shader1D<
      Buffer<float>,                // mlp_weights
      Buffer<float>,                // mlp_weights_ema
      Buffer<float>,                // mlp_m
      Buffer<float>,                // mlp_v
      Buffer<float>,                // mlp_grad_partial
      Buffer<luisa::uint>,          // sample_counter
      NrcAdamParamsGpu,
      luisa::uint>;                 // batch_size

  // 4) Vectorized float2 HashGrid Adam + half2 EMA update + sparse-skip clear.
  using TrainHashAdamShader = Shader1D<
      Buffer<luisa::float2>,        // hash_weights (float2)
      Buffer<luisa::half2>,         // hash_weights_ema (half2)
      Buffer<luisa::float2>,        // hash_m (float2)
      Buffer<luisa::float2>,        // hash_v (float2)
      Buffer<float>,                // hash_grad (2*entries)
      Buffer<luisa::uint>,          // sample_counter
      NrcAdamParamsGpu,
      luisa::uint,                  // hash_entry_count (L * T)
      luisa::uint>;                 // batch_size

  // 5) Render-path cache query inference (half2 HashGrid + register-blocked MLP) + film accum.
  using EvalQueriesShader = Shader1D<
      Buffer<NrcQueryRecordGpu>,
      Buffer<luisa::float4>,
      Buffer<luisa::float4>,
      Buffer<luisa::float4>,
      Buffer<luisa::half2>,         // hash_weights_ema (half2)
      Buffer<float>,                // mlp_weights_ema
      Buffer<luisa::float4>,
      Buffer<luisa::float4>,
      Buffer<luisa::float4>,
      Buffer<luisa::uint>,
      NrcGridParamsGpu,
      luisa::uint,
      luisa::uint>;

  std::unique_ptr<FinalizeTrainShader> finalize_train_k;
  std::unique_ptr<TrainFwdBwdShader> train_fwd_bwd_k;
  std::unique_ptr<TrainMlpGradSplitKShader> train_mlp_grad_splitk_k;
  std::unique_ptr<TrainMlpAdamReduceShader> train_mlp_adam_reduce_k;
  std::unique_ptr<TrainHashAdamShader> train_hash_adam_k;
  std::unique_ptr<EvalQueriesShader> eval_queries_k;
};

inline void compile_nrc_hash_adam_kernel(
    Device &device,
    bool enable_cache,
    std::unique_ptr<NrcNetworkKernels::TrainHashAdamShader> &out_k) {
  ShaderOption opt{};
  opt.enable_fast_math = true;
  opt.enable_cache = enable_cache;
  opt.name = "nrc_train_hash_adam";

  Kernel1D k = [](
      BufferVar<luisa::float2> hash_weights,
      BufferVar<luisa::half2> hash_ema,
      BufferVar<luisa::float2> hash_m,
      BufferVar<luisa::float2> hash_v,
      BufferVar<float> hash_grad,
      BufferVar<luisa::uint> sample_counter,
      Var<NrcAdamParamsGpu> adam,
      UInt hash_entry_count,
      UInt batch_size) noexcept {
    set_block_size(kNrcBlockSize);
    const UInt p = dispatch_id().x;
    $if(p >= hash_entry_count) { $return(); };

    const UInt g_addr = p * 2u;
    const Float gx_acc = hash_grad.read(g_addr);
    const Float gy_acc = hash_grad.read(g_addr + 1u);
    $if(gx_acc != 0.0f) { hash_grad.write(g_addr, 0.0f); };
    $if(gy_acc != 0.0f) { hash_grad.write(g_addr + 1u, 0.0f); };

    $if((sample_counter.read(0u) == 0u) | (batch_size == 0u)) { $return(); };

    const Float2 m_prev = hash_m.read(p);
    const Float2 v_prev = hash_v.read(p);
    // Skip untouched zero buckets completely (saves 4 global writes per bucket).
    $if((gx_acc == 0.0f) & (gy_acc == 0.0f) &
        (m_prev.x == 0.0f) & (m_prev.y == 0.0f) &
        (v_prev.x == 0.0f) & (v_prev.y == 0.0f)) {
      $return();
    };

    const Float inv_b = 1.0f / cast<float>(batch_size);
    const Float2 g_raw = make_float2(gx_acc * inv_b, gy_acc * inv_b);
    const Float2 g = make_float2(
        select(0.0f, clamp(g_raw.x, -100.0f, 100.0f), !isnan(g_raw.x) & !isinf(g_raw.x)),
        select(0.0f, clamp(g_raw.y, -100.0f, 100.0f), !isnan(g_raw.y) & !isinf(g_raw.y)));

    Float2 w = hash_weights.read(p);
    const Float2 m = adam.beta1 * m_prev + (1.0f - adam.beta1) * g;
    const Float2 v = adam.beta2 * v_prev + (1.0f - adam.beta2) * g * g;
    const Float2 m_hat = m * adam.inv_one_minus_beta1_t;
    const Float2 v_hat = max(v * adam.inv_one_minus_beta2_t, make_float2(0.0f));
    const Float2 step_d = adam.lr * (m_hat / (sqrt(v_hat) + make_float2(adam.eps)));
    w = make_float2(
        select(w.x, w.x - step_d.x, !isnan(step_d.x) & !isinf(step_d.x)),
        select(w.y, w.y - step_d.y, !isnan(step_d.y) & !isinf(step_d.y)));

    hash_m.write(p, m);
    hash_v.write(p, v);
    hash_weights.write(p, w);

    const auto old_h = hash_ema.read(p);
    const Float2 old_e = make_float2(cast<float>(old_h.x), cast<float>(old_h.y));
    const Float2 new_e = adam.ema_alpha * old_e + (1.0f - adam.ema_alpha) * w;
    hash_ema.write(p, make_half2(cast<luisa::half>(new_e.x), cast<luisa::half>(new_e.y)));
  };
  k.function()->set_name("nrc_train_hash_adam");
  out_k = std::make_unique<NrcNetworkKernels::TrainHashAdamShader>(device.compile(k, opt));
}

inline void compile_nrc_network_kernels(
    Device &device,
    bool enable_cache,
    NrcNetworkKernels &out) {
  compile_nrc_hash_adam_kernel(device, enable_cache, out.train_hash_adam_k);
  const auto level_res = compute_hash_level_resolutions();
  const auto make_opt = [&](const char *name) {
    ShaderOption opt{};
    opt.enable_fast_math = true;
    opt.enable_cache = enable_cache;
    opt.name = name;
    return opt;
  };

  // -------------------------------------------------------------------------
  // Kernel 1: nrc_finalize_train_samples
  // -------------------------------------------------------------------------
  {
    Kernel1D k = [level_res](
        BufferVar<NrcTrainVertexGpu> chains,
        BufferVar<NrcTrainChainMetaGpu> metas,
        BufferVar<NrcQueryRecordGpu> tail_queries,
        BufferVar<NrcTrainSampleGpu> samples,
        BufferVar<luisa::uint> sample_counter,
        BufferVar<luisa::half2> hash_ema,
        BufferVar<float> mlp_ema,
        Var<NrcGridParamsGpu> grid,
        UInt num_rays,
        UInt max_samples,
        UInt enable_self_training) noexcept {
      set_block_size(kNrcBlockSize);
      Shared<luisa::float4> sh_w{kW1Size / 4u};
      Shared<float> sh_b{kHiddenDim};

      const UInt tid = dispatch_id().x;
      const Bool active = tid < num_rays;
      Var<NrcTrainChainMetaGpu> meta{};
      Bool need_tail = false;
      Float3 tail_fac = make_float3(0.0f);
      // Ping-pong only TWO 16xFloat4 arrays (reuse h_b[0..11] for encoded input -> saves 48 regs!).
      std::array<Float4, kHiddenDim4> h_a;
      std::array<Float4, kHiddenDim4> h_b;
      Float3 y_out = make_float3(0.0f);

      $if(active) {
        meta = metas.read(tid);
        $if((enable_self_training != 0u) & (meta.has_tail_query != 0u)) {
          const auto tq = tail_queries.read(tid);
          need_tail = nrc_query_is_valid(tq);
          $if(need_tail) {
            Float3 pos, wo, norm, diff_a, spec_a, thp;
            Float rough = 1.0f;
            nrc_unpack_query(tq, pos, wo, norm, rough, diff_a, spec_a, thp);
            tail_fac = max(diff_a + spec_a, make_float3(0.0f));
            nrc_encode_features_reg4(hash_ema, grid, pos, wo, norm,
                                     rough, diff_a, spec_a, level_res, h_b);
          };
        };
      };

      nrc_load_layer_shared4(mlp_ema, sh_w, sh_b, kOffW0, kW0Size, kOffB0, kB0Size);
      $if(need_tail) { nrc_linear_fwd_reg4<kInputDim4, kHiddenDim4, true>(sh_w, sh_b, h_b, h_a); };
      sync_block();

      nrc_load_layer_shared4(mlp_ema, sh_w, sh_b, kOffW1, kW1Size, kOffB1, kB1Size);
      $if(need_tail) { nrc_linear_fwd_reg4<kHiddenDim4, kHiddenDim4, true>(sh_w, sh_b, h_a, h_b); };
      sync_block();

      nrc_load_layer_shared4(mlp_ema, sh_w, sh_b, kOffW2, kW2Size, kOffB2, kB2Size);
      $if(need_tail) { nrc_linear_fwd_reg4<kHiddenDim4, kHiddenDim4, true>(sh_w, sh_b, h_b, h_a); };
      sync_block();

      nrc_load_layer_shared4(mlp_ema, sh_w, sh_b, kOffW3, kW3Size, kOffB3, kB3Size);
      $if(need_tail) { y_out = nrc_linear_out3_reg4(sh_w, sh_b, h_a); };
      sync_block();

      $if(active & (meta.vert_count > 0u)) {
        Float3 L_next = make_float3(0.0f);
        $if(need_tail) {
          const Float3 raw_pred = max(y_out, make_float3(0.0f));
          const Float3 cached = tail_fac * raw_pred;
          L_next = select(make_float3(0.0f), min(cached, make_float3(1.0e4f)), is_finite3(cached));
        };

        const UInt base = tid * kMaxChainVerts;
        UInt rem = min(meta.vert_count, kMaxChainVerts);
        $while(rem > 0u) {
          rem -= 1u;
          const auto v = chains.read(base + rem);
          const Float3 L_scattered = v.direct_rad + v.edge_emit + v.edge_beta * L_next;
          const Float3 L_clean = select(
              make_float3(0.0f),
              clamp(L_scattered, make_float3(0.0f), make_float3(1.0e4f)),
              is_finite3(L_scattered));
          L_next = L_clean;

          $if(v.valid != 0u) {
            const UInt slot = sample_counter.atomic(0u).fetch_add(1u);
            $if(slot < max_samples) {
              Var<NrcTrainSampleGpu> ts{};
              ts.pos = v.pos;
              ts.roughness = v.roughness;
              ts.wo = v.wo;
              ts.normal = v.normal;
              ts.diffuse_albedo = v.diffuse_albedo;
              ts.specular_albedo = v.specular_albedo;
              ts.target_rad = L_clean;
              samples.write(slot, ts);
            };
          };
        };
      };
    };
    k.function()->set_name("nrc_finalize_train_samples");
    out.finalize_train_k = std::make_unique<NrcNetworkKernels::FinalizeTrainShader>(
        device.compile(k, make_opt("nrc_finalize_train_samples")));
  }

  // -------------------------------------------------------------------------
  // Kernel 2: nrc_train_fwd_bwd (Register-resident Float4 MLP + Factored HashGrid)
  // -------------------------------------------------------------------------
  {
    Kernel1D k = [level_res](
        BufferVar<NrcTrainSampleGpu> samples,
        BufferVar<luisa::uint> sample_counter,
        BufferVar<luisa::float2> hash_weights,
        BufferVar<float> mlp_weights,
        BufferVar<float> hash_grad,
        BufferVar<float> act_x,
        BufferVar<float> act_h0,
        BufferVar<float> act_h1,
        BufferVar<float> act_h2,
        BufferVar<float> del_0,
        BufferVar<float> del_1,
        BufferVar<float> del_2,
        BufferVar<float> del_3,
        Var<NrcGridParamsGpu> grid,
        UInt batch_size,
        UInt batch_seed) noexcept {
      set_block_size(kNrcBlockSize);
      Shared<luisa::float4> sh_w{kW1Size / 4u};
      Shared<float> sh_b{kHiddenDim};

      const UInt s = dispatch_id().x;
      const UInt avail = min(sample_counter.read(0u), kMaxTrainSamples);
      const Bool active = (s < batch_size) & (avail > 0u);

      Var<NrcTrainSampleGpu> sample{};
      std::array<Float4, kInputDim4> x;
      std::array<Float4, kHiddenDim4> h0;
      std::array<Float4, kHiddenDim4> h1;
      std::array<Float4, kHiddenDim4> h2;

      $if(active) {
        const UInt idx = pcg_hash32(s ^ (batch_seed * 2654435761u)) % avail;
        sample = samples.read(idx);
        nrc_encode_features_reg4(hash_weights, grid, sample.pos, sample.wo, sample.normal,
                                 sample.roughness, sample.diffuse_albedo, sample.specular_albedo,
                                 level_res, x);
        nrc_store_act_f4<kInputDim4>(act_x, s, x);
      };

      // Forward Layers 0, 1, 2
      nrc_load_layer_shared4(mlp_weights, sh_w, sh_b, kOffW0, kW0Size, kOffB0, kB0Size);
      $if(active) {
        nrc_linear_fwd_reg4<kInputDim4, kHiddenDim4, true>(sh_w, sh_b, x, h0);
        nrc_store_act_f4<kHiddenDim4>(act_h0, s, h0);
      };
      sync_block();

      nrc_load_layer_shared4(mlp_weights, sh_w, sh_b, kOffW1, kW1Size, kOffB1, kB1Size);
      $if(active) {
        nrc_linear_fwd_reg4<kHiddenDim4, kHiddenDim4, true>(sh_w, sh_b, h0, h1);
        nrc_store_act_f4<kHiddenDim4>(act_h1, s, h1);
      };
      sync_block();

      nrc_load_layer_shared4(mlp_weights, sh_w, sh_b, kOffW2, kW2Size, kOffB2, kB2Size);
      $if(active) {
        nrc_linear_fwd_reg4<kHiddenDim4, kHiddenDim4, true>(sh_w, sh_b, h1, h2);
        nrc_store_act_f4<kHiddenDim4>(act_h2, s, h2);
      };
      sync_block();

      // Layer 3 forward + Relative L2 loss + Layer 3 backward (reuse sh_w!)
      nrc_load_layer_shared4(mlp_weights, sh_w, sh_b, kOffW3, kW3Size, kOffB3, kB3Size);
      std::array<Float4, kHiddenDim4> d_cur;
      std::array<Float4, kHiddenDim4> d_nxt;

      $if(active) {
        const Float3 y3 = nrc_linear_out3_reg4(sh_w, sh_b, h2);
        const Float3 fac = max(sample.diffuse_albedo + sample.specular_albedo, make_float3(0.0f));
        const Float3 L_hat = fac * y3;
        const Float3 L_pos = max(L_hat, make_float3(0.0f));
        const Float3 denom = L_pos * L_pos + make_float3(0.01f);
        const Float3 g_raw = (2.0f / 3.0f) * (L_hat - sample.target_rad) / denom * fac;
        const Float3 d3 = select(
            make_float3(0.0f),
            clamp(g_raw, make_float3(-100.0f), make_float3(100.0f)),
            is_finite3(g_raw));

        const UInt b3 = s * kOutputDim;
        del_3.write(b3 + 0u, d3.x);
        del_3.write(b3 + 1u, d3.y);
        del_3.write(b3 + 2u, d3.z);

        nrc_linear_bwd_out3_reg4(sh_w, d3, h2, d_cur);
        nrc_store_act_f4<kHiddenDim4>(del_2, s, d_cur);
      };
      sync_block();

      // Layer 2 backward
      nrc_load_layer_shared4(mlp_weights, sh_w, sh_b, kOffW2, kW2Size, 0u, 0u);
      $if(active) {
        nrc_linear_bwd_reg4<kHiddenDim4, kHiddenDim4, kHiddenDim4, true>(sh_w, d_cur, h1, d_nxt);
        nrc_store_act_f4<kHiddenDim4>(del_1, s, d_nxt);
      };
      sync_block();

      // Layer 1 backward
      nrc_load_layer_shared4(mlp_weights, sh_w, sh_b, kOffW1, kW1Size, 0u, 0u);
      $if(active) {
        nrc_linear_bwd_reg4<kHiddenDim4, kHiddenDim4, kHiddenDim4, true>(sh_w, d_nxt, h0, d_cur);
        nrc_store_act_f4<kHiddenDim4>(del_0, s, d_cur);
      };
      sync_block();

      // Layer 0 backward -> only first 6 Float4s (24 HashGrid features) needed!
      nrc_load_layer_shared4(mlp_weights, sh_w, sh_b, kOffW0, kW0Size, 0u, 0u);
      $if(active) {
        std::array<Float4, kHashLevels / 2u> dummy_act;
        std::array<Float4, kHashLevels / 2u> d_hash4;
        nrc_linear_bwd_reg4<kInputDim4, kHiddenDim4, kHashLevels / 2u, false>(
            sh_w, d_cur, dummy_act, d_hash4);
        for (std::uint32_t i = 0u; i < kHashLevels / 2u; ++i) {
          const Float4 v = d_hash4[i];
          d_hash4[i] = select(make_float4(0.0f), v,
                              make_bool4(!isnan(v.x) & !isinf(v.x),
                                         !isnan(v.y) & !isinf(v.y),
                                         !isnan(v.z) & !isinf(v.z),
                                         !isnan(v.w) & !isinf(v.w)));
        }
        nrc_hash_grid_backward_reg4(hash_grad, grid, sample.pos, d_hash4, level_res);
      };
      sync_block();
    };
    k.function()->set_name("nrc_train_fwd_bwd");
    out.train_fwd_bwd_k = std::make_unique<NrcNetworkKernels::TrainFwdBwdShader>(
        device.compile(k, make_opt("nrc_train_fwd_bwd")));
  }

  // -------------------------------------------------------------------------
  // Kernel 3a: nrc_train_mlp_grad_splitk (16x Split-K SM saturation + 4-way unroll)
  // -------------------------------------------------------------------------
  {
    Kernel1D k = [](
        BufferVar<float> mlp_grad_partial,
        BufferVar<float> act_x,
        BufferVar<float> act_h0,
        BufferVar<float> act_h1,
        BufferVar<float> act_h2,
        BufferVar<float> del_0,
        BufferVar<float> del_1,
        BufferVar<float> del_2,
        BufferVar<float> del_3,
        BufferVar<luisa::uint> sample_counter,
        UInt batch_size) noexcept {
      set_block_size(kNrcBlockSize);
      const UInt tid = dispatch_id().x;
      const UInt k_slice = tid / kMlpParamStride;
      const UInt p = tid - k_slice * kMlpParamStride;
      $if((k_slice >= kMlpGradSplitK) | (p >= kMlpParamCount)) { $return(); };
      $if((sample_counter.read(0u) == 0u) | (batch_size == 0u)) {
        mlp_grad_partial.write(k_slice * kMlpParamCount + p, 0.0f);
        $return();
      };

      const UInt s_begin = (k_slice * batch_size) / kMlpGradSplitK;
      const UInt s_end = ((k_slice + 1u) * batch_size) / kMlpGradSplitK;

      auto reduce_weight = [&](const BufferVar<float> &del, UInt d_stride, UInt o,
                               const BufferVar<float> &act, UInt a_stride, UInt j) noexcept -> Float {
        Float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        UInt s = s_begin;
        $while(s + 3u < s_end) {
          a0 += del.read((s + 0u) * d_stride + o) * act.read((s + 0u) * a_stride + j);
          a1 += del.read((s + 1u) * d_stride + o) * act.read((s + 1u) * a_stride + j);
          a2 += del.read((s + 2u) * d_stride + o) * act.read((s + 2u) * a_stride + j);
          a3 += del.read((s + 3u) * d_stride + o) * act.read((s + 3u) * a_stride + j);
          s += 4u;
        };
        Float sum = (a0 + a1) + (a2 + a3);
        $while(s < s_end) {
          sum += del.read(s * d_stride + o) * act.read(s * a_stride + j);
          s += 1u;
        };
        return sum;
      };

      auto reduce_bias = [&](const BufferVar<float> &del, UInt d_stride, UInt o) noexcept -> Float {
        Float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        UInt s = s_begin;
        $while(s + 3u < s_end) {
          a0 += del.read((s + 0u) * d_stride + o);
          a1 += del.read((s + 1u) * d_stride + o);
          a2 += del.read((s + 2u) * d_stride + o);
          a3 += del.read((s + 3u) * d_stride + o);
          s += 4u;
        };
        Float sum = (a0 + a1) + (a2 + a3);
        $while(s < s_end) {
          sum += del.read(s * d_stride + o);
          s += 1u;
        };
        return sum;
      };

      Float partial = 0.0f;
      $if(p < kOffB0) {
        const UInt o = p / kInputDim;
        const UInt j = p - o * kInputDim;
        partial = reduce_weight(del_0, kHiddenDim, o, act_x, kInputDim, j);
      }
      $elif(p < kOffW1) {
        partial = reduce_bias(del_0, kHiddenDim, p - kOffB0);
      }
      $elif(p < kOffB1) {
        const UInt loc = p - kOffW1;
        const UInt o = loc / kHiddenDim;
        const UInt j = loc - o * kHiddenDim;
        partial = reduce_weight(del_1, kHiddenDim, o, act_h0, kHiddenDim, j);
      }
      $elif(p < kOffW2) {
        partial = reduce_bias(del_1, kHiddenDim, p - kOffB1);
      }
      $elif(p < kOffB2) {
        const UInt loc = p - kOffW2;
        const UInt o = loc / kHiddenDim;
        const UInt j = loc - o * kHiddenDim;
        partial = reduce_weight(del_2, kHiddenDim, o, act_h1, kHiddenDim, j);
      }
      $elif(p < kOffW3) {
        partial = reduce_bias(del_2, kHiddenDim, p - kOffB2);
      }
      $elif(p < kOffB3) {
        const UInt loc = p - kOffW3;
        const UInt o = loc / kHiddenDim;
        const UInt j = loc - o * kHiddenDim;
        partial = reduce_weight(del_3, kOutputDim, o, act_h2, kHiddenDim, j);
      }
      $else {
        partial = reduce_bias(del_3, kOutputDim, p - kOffB3);
      };

      mlp_grad_partial.write(k_slice * kMlpParamCount + p, partial);
    };
    k.function()->set_name("nrc_train_mlp_grad_splitk");
    out.train_mlp_grad_splitk_k = std::make_unique<NrcNetworkKernels::TrainMlpGradSplitKShader>(
        device.compile(k, make_opt("nrc_train_mlp_grad_splitk")));
  }

  // -------------------------------------------------------------------------
  // Kernel 3b: nrc_train_mlp_adam_reduce (Reduce 16 Split-K partials + Adam + EMA)
  // -------------------------------------------------------------------------
  {
    Kernel1D k = [](
        BufferVar<float> mlp_weights,
        BufferVar<float> mlp_ema,
        BufferVar<float> mlp_m,
        BufferVar<float> mlp_v,
        BufferVar<float> mlp_grad_partial,
        BufferVar<luisa::uint> sample_counter,
        Var<NrcAdamParamsGpu> adam,
        UInt batch_size) noexcept {
      set_block_size(kNrcBlockSize);
      const UInt p = dispatch_id().x;
      $if((p >= kMlpParamCount) | (sample_counter.read(0u) == 0u) | (batch_size == 0u)) {
        $return();
      };

      Float grad_sum = 0.0f;
      for (std::uint32_t s = 0u; s < kMlpGradSplitK; ++s) {
        grad_sum += mlp_grad_partial.read(s * kMlpParamCount + p);
      }

      const Bool is_weight =
          (p < kOffB0) |
          ((p >= kOffW1) & (p < kOffB1)) |
          ((p >= kOffW2) & (p < kOffB2)) |
          ((p >= kOffW3) & (p < kOffB3));

      const Float g_raw = grad_sum / cast<float>(batch_size);
      const Float g = select(0.0f, clamp(g_raw, -100.0f, 100.0f), !isnan(g_raw) & !isinf(g_raw));

      Float w = mlp_weights.read(p);
      Float m = adam.beta1 * mlp_m.read(p) + (1.0f - adam.beta1) * g;
      Float v = adam.beta2 * mlp_v.read(p) + (1.0f - adam.beta2) * g * g;
      const Float m_hat = m * adam.inv_one_minus_beta1_t;
      const Float v_hat = max(v * adam.inv_one_minus_beta2_t, 0.0f);
      const Float wd = select(0.0f, adam.weight_decay * w, is_weight);
      const Float step_delta = adam.lr * (m_hat / (sqrt(v_hat) + adam.eps) + wd);
      w = select(w, w - step_delta, !isnan(step_delta) & !isinf(step_delta));

      mlp_m.write(p, m);
      mlp_v.write(p, v);
      mlp_weights.write(p, w);

      const Float w_ema = adam.ema_alpha * mlp_ema.read(p) + (1.0f - adam.ema_alpha) * w;
      mlp_ema.write(p, w_ema);
    };
    k.function()->set_name("nrc_train_mlp_adam_reduce");
    out.train_mlp_adam_reduce_k = std::make_unique<NrcNetworkKernels::TrainMlpAdamReduceShader>(
        device.compile(k, make_opt("nrc_train_mlp_adam_reduce")));
  }

  // Kernel 4 (nrc_train_hash_adam) already compiled above via compile_nrc_hash_adam_kernel.

  // -------------------------------------------------------------------------
  // Kernel 5: nrc_eval_queries_and_accum (half2 HashGrid + Register-Blocked Float4 MLP)
  // -------------------------------------------------------------------------
  {
    Kernel1D k = [level_res](
        BufferVar<NrcQueryRecordGpu> queries,
        BufferVar<luisa::float4> pass_rad,
        BufferVar<luisa::float4> pass_normal,
        BufferVar<luisa::float4> pass_albedo,
        BufferVar<luisa::half2> hash_ema,
        BufferVar<float> mlp_ema,
        BufferVar<luisa::float4> film_combined,
        BufferVar<luisa::float4> film_normal,
        BufferVar<luisa::float4> film_albedo,
        BufferVar<luisa::uint> film_sample_count,
        Var<NrcGridParamsGpu> grid,
        UInt pixel_count,
        UInt write_aux) noexcept {
      set_block_size(kNrcBlockSize);
      Shared<luisa::float4> sh_w{kW1Size / 4u};
      Shared<float> sh_b{kHiddenDim};

      const UInt pid = dispatch_id().x;
      const Bool in_bounds = pid < pixel_count;
      Bool need_eval = false;
      Float3 thp_fac = make_float3(0.0f);
      // Reuse h_b[0..11] for encoded input & precompute thp*(rho_d+rho_s) -> cuts ~70 regs/thread!
      std::array<Float4, kHiddenDim4> h_a;
      std::array<Float4, kHiddenDim4> h_b;
      Float3 y_out = make_float3(0.0f);

      $if(in_bounds) {
        const auto q = queries.read(pid);
        need_eval = nrc_query_is_valid(q);
        $if(need_eval) {
          Float3 pos, wo, norm, diff_a, spec_a, thp;
          Float rough = 1.0f;
          nrc_unpack_query(q, pos, wo, norm, rough, diff_a, spec_a, thp);
          thp_fac = nrc_suffix_weight(thp, max(diff_a + spec_a, make_float3(0.0f)));
          nrc_encode_features_reg4(hash_ema, grid, pos, wo, norm,
                                   rough, diff_a, spec_a, level_res, h_b);
        };
      };

      nrc_load_layer_shared4(mlp_ema, sh_w, sh_b, kOffW0, kW0Size, kOffB0, kB0Size);
      $if(need_eval) { nrc_linear_fwd_reg4<kInputDim4, kHiddenDim4, true>(sh_w, sh_b, h_b, h_a); };
      sync_block();

      nrc_load_layer_shared4(mlp_ema, sh_w, sh_b, kOffW1, kW1Size, kOffB1, kB1Size);
      $if(need_eval) { nrc_linear_fwd_reg4<kHiddenDim4, kHiddenDim4, true>(sh_w, sh_b, h_a, h_b); };
      sync_block();

      nrc_load_layer_shared4(mlp_ema, sh_w, sh_b, kOffW2, kW2Size, kOffB2, kB2Size);
      $if(need_eval) { nrc_linear_fwd_reg4<kHiddenDim4, kHiddenDim4, true>(sh_w, sh_b, h_b, h_a); };
      sync_block();

      nrc_load_layer_shared4(mlp_ema, sh_w, sh_b, kOffW3, kW3Size, kOffB3, kB3Size);
      $if(need_eval) { y_out = nrc_linear_out3_reg4(sh_w, sh_b, h_a); };
      sync_block();

      $if(in_bounds) {
        Float4 rad = pass_rad.read(pid);
        $if(need_eval) {
          rad = nrc_add_prediction(rad, thp_fac, y_out);
        };
        const Float3 safe_rgb =
            select(make_float3(0.0f), max(rad.xyz(), make_float3(0.0f)), is_finite3(rad.xyz()));
        nrc_commit_sample(film_combined, film_sample_count, pid, make_float4(safe_rgb, rad.w));

        $if(write_aux != 0u) {
          film_normal.write(pid, film_normal.read(pid) + pass_normal.read(pid));
          film_albedo.write(pid, film_albedo.read(pid) + pass_albedo.read(pid));
        };
      };
    };
    k.function()->set_name("nrc_eval_queries_and_accum");
    out.eval_queries_k = std::make_unique<NrcNetworkKernels::EvalQueriesShader>(
        device.compile(k, make_opt("nrc_eval_queries_and_accum")));
  }
}

} // namespace psycles::luisa_backend::detail::nrc
