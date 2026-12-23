#pragma once

#include "nrc_types.h"

#include <array>
#include <cmath>
#include <memory>

namespace psycles::luisa_backend::detail::nrc {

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
        2u, static_cast<std::uint32_t>(std::floor(static_cast<double>(kHashMinRes) * std::pow(b, static_cast<double>(l)))));
  }
  return res;
}

// Instant-NGP spatial hash function (Muller et al. 2022, Eq. 1).
// Uses collision-free dense indexing when (res + 1)^3 <= hash_table_size.
[[nodiscard]] inline UInt nrc_hash_grid_index(
    UInt gx, UInt gy, UInt gz,
    UInt res_p1,
    UInt table_size,
    UInt table_mask) noexcept {
  // Check (res + 1)^3 <= table_size safely in 32-bit unsigned arithmetic.
  const Bool is_dense = (res_p1 <= 64u) & (res_p1 * res_p1 * res_p1 <= table_size);
  const UInt dense_idx = gx + res_p1 * (gy + res_p1 * gz);
  const UInt hashed_idx = (gx ^ (gy * 2654435761u) ^ (gz * 805459861u)) & table_mask;
  return select(hashed_idx, dense_idx, is_dense);
}

// Encode world-space shading query into a 48-D feature vector in registers.
inline void nrc_encode_features(
    const BufferVar<float> &hash_weights,
    const Var<NrcGridParamsGpu> &grid,
    Float3 pos,
    Float3 wo,
    Float3 normal,
    Float roughness,
    Float3 diffuse_albedo,
    Float3 specular_albedo,
    const std::array<std::uint32_t, kHashLevels> &level_res,
    ArrayFloat<kInputDim> &out_x) noexcept {
  // Normalize world position to [0, 1)^3.
  const Float3 p_norm = clamp((pos - grid.bbox_min) * grid.inv_bbox_extent,
                              make_float3(0.0f), make_float3(0.999999f));

  // 1) Multi-Resolution Hash Grid (24 dims: 12 levels x 2 features, trilinear interp).
  for (std::uint32_t l = 0u; l < kHashLevels; ++l) {
    const float res_f = static_cast<float>(level_res[l]);
    const UInt res_p1 = level_res[l] + 1u;
    const UInt level_base = l * grid.hash_table_size * kHashFeatures;

    const Float3 scaled = p_norm * res_f;
    const UInt3 c0 = make_uint3(cast<std::uint32_t>(floor(scaled.x)),
                                cast<std::uint32_t>(floor(scaled.y)),
                                cast<std::uint32_t>(floor(scaled.z)));
    const UInt3 c1 = c0 + make_uint3(1u);
    const Float3 f = scaled - make_float3(cast<float>(c0.x),
                                          cast<float>(c0.y),
                                          cast<float>(c0.z));
    const Float3 omf = make_float3(1.0f) - f;

    Float feat0 = 0.0f;
    Float feat1 = 0.0f;

    // Loop over 8 cube corners (tiny runtime loop keeps AST compact).
    UInt corner = 0u;
    $while(corner < 8u) {
      const UInt bx = corner & 1u;
      const UInt by = (corner >> 1u) & 1u;
      const UInt bz = (corner >> 2u) & 1u;
      const UInt gx = select(c0.x, c1.x, bx != 0u);
      const UInt gy = select(c0.y, c1.y, by != 0u);
      const UInt gz = select(c0.z, c1.z, bz != 0u);
      const Float w = select(omf.x, f.x, bx != 0u) *
                      select(omf.y, f.y, by != 0u) *
                      select(omf.z, f.z, bz != 0u);
      const UInt bucket = nrc_hash_grid_index(gx, gy, gz, res_p1,
                                              grid.hash_table_size, grid.hash_table_mask);
      const UInt addr = level_base + bucket * kHashFeatures;
      feat0 += w * hash_weights.read(addr);
      feat1 += w * hash_weights.read(addr + 1u);
      corner += 1u;
    };

    out_x[l * kHashFeatures + 0u] = feat0;
    out_x[l * kHashFeatures + 1u] = feat1;
  }

  // 2) Degree 1 + Degree 2 Spherical Harmonics of outgoing direction wo (8 dims).
  const Float3 d = wo;
  out_x[24u] = d.x;
  out_x[25u] = d.y;
  out_x[26u] = d.z;
  out_x[27u] = d.x * d.y;
  out_x[28u] = d.y * d.z;
  out_x[29u] = d.z * d.x;
  out_x[30u] = d.x * d.x - d.y * d.y;
  out_x[31u] = 0.5f * (3.0f * d.z * d.z - 1.0f);

  // 3) Shading normal (3 dims).
  out_x[32u] = normal.x;
  out_x[33u] = normal.y;
  out_x[34u] = normal.z;

  // 4) 4-bin Gaussian OneBlob of 1 - exp(-roughness) (4 dims).
  const Float r_mapped = clamp(1.0f - exp(-max(roughness, 0.0f)), 0.0f, 1.0f);
  constexpr float kSigma = 0.25f;
  constexpr float kInv2Sigma2 = 1.0f / (2.0f * kSigma * kSigma);
  for (std::uint32_t b = 0u; b < 4u; ++b) {
    const float center = (static_cast<float>(b) + 0.5f) * 0.25f;
    const Float diff = r_mapped - center;
    out_x[35u + b] = exp(-diff * diff * kInv2Sigma2);
  }

  // 5) Diffuse & specular reflectance (6 dims).
  out_x[39u] = diffuse_albedo.x;
  out_x[40u] = diffuse_albedo.y;
  out_x[41u] = diffuse_albedo.z;
  out_x[42u] = specular_albedo.x;
  out_x[43u] = specular_albedo.y;
  out_x[44u] = specular_albedo.z;

  // 6) Raw normalized position in [-1, 1]^3 (3 dims).
  out_x[45u] = 2.0f * p_norm.x - 1.0f;
  out_x[46u] = 2.0f * p_norm.y - 1.0f;
  out_x[47u] = 2.0f * p_norm.z - 1.0f;
}

// Scatter backward gradients from the 24-D HashGrid output into hash_grad via atomic float add.
inline void nrc_hash_grid_backward(
    const BufferVar<float> &hash_grad,
    const Var<NrcGridParamsGpu> &grid,
    Float3 pos,
    const ArrayFloat<kHashOutDim> &d_hash,
    const std::array<std::uint32_t, kHashLevels> &level_res) noexcept {
  const Float3 p_norm = clamp((pos - grid.bbox_min) * grid.inv_bbox_extent,
                              make_float3(0.0f), make_float3(0.999999f));

  for (std::uint32_t l = 0u; l < kHashLevels; ++l) {
    const Float g0 = d_hash[l * kHashFeatures + 0u];
    const Float g1 = d_hash[l * kHashFeatures + 1u];
    $if((g0 != 0.0f) | (g1 != 0.0f)) {
      const float res_f = static_cast<float>(level_res[l]);
      const UInt res_p1 = level_res[l] + 1u;
      const UInt level_base = l * grid.hash_table_size * kHashFeatures;

      const Float3 scaled = p_norm * res_f;
      const UInt3 c0 = make_uint3(cast<std::uint32_t>(floor(scaled.x)),
                                  cast<std::uint32_t>(floor(scaled.y)),
                                  cast<std::uint32_t>(floor(scaled.z)));
      const UInt3 c1 = c0 + make_uint3(1u);
      const Float3 f = scaled - make_float3(cast<float>(c0.x),
                                            cast<float>(c0.y),
                                            cast<float>(c0.z));
      const Float3 omf = make_float3(1.0f) - f;

      UInt corner = 0u;
      $while(corner < 8u) {
        const UInt bx = corner & 1u;
        const UInt by = (corner >> 1u) & 1u;
        const UInt bz = (corner >> 2u) & 1u;
        const UInt gx = select(c0.x, c1.x, bx != 0u);
        const UInt gy = select(c0.y, c1.y, by != 0u);
        const UInt gz = select(c0.z, c1.z, bz != 0u);
        const Float w = select(omf.x, f.x, bx != 0u) *
                        select(omf.y, f.y, by != 0u) *
                        select(omf.z, f.z, bz != 0u);
        const UInt bucket = nrc_hash_grid_index(gx, gy, gz, res_p1,
                                                grid.hash_table_size, grid.hash_table_mask);
        const UInt addr = level_base + bucket * kHashFeatures;
        hash_grad.atomic(addr).fetch_add(w * g0);
        hash_grad.atomic(addr + 1u).fetch_add(w * g1);
        corner += 1u;
      };
    };
  }
}

// ---------------------------------------------------------------------------
// Workgroup-Cooperative Shared-Memory MLP Layer Helpers
// ---------------------------------------------------------------------------
// All threads in a kNrcBlockSize workgroup cooperatively load one layer's weights
// and biases into Shared<float> sh_layer, synchronize, and then active threads evaluate
// the matrix-vector multiply with zero global memory traffic.

inline void nrc_load_layer_shared(
    const BufferVar<float> &mlp_weights,
    Shared<float> &sh_layer,
    std::uint32_t base_offset,
    std::uint32_t count) noexcept {
  UInt idx = thread_x();
  $while(idx < count) {
    sh_layer[idx] = mlp_weights.read(base_offset + idx);
    idx += kNrcBlockSize;
  };
  sync_block();
}

template<std::uint32_t InDim, std::uint32_t OutDim, bool ApplyRelu>
inline void nrc_linear_fwd_shared(
    const Shared<float> &sh_layer,
    const ArrayFloat<InDim> &in_vec,
    ArrayFloat<OutDim> &out_vec) noexcept {
  constexpr std::uint32_t kWeightCount = InDim * OutDim;
  UInt o = 0u;
  $while(o < OutDim) {
    Float acc = sh_layer[kWeightCount + o];
    const UInt row = o * InDim;
    UInt j = 0u;
    $while(j < InDim) {
      acc += sh_layer[row + j] * in_vec[j];
      acc += sh_layer[row + j + 1u] * in_vec[j + 1u];
      acc += sh_layer[row + j + 2u] * in_vec[j + 2u];
      acc += sh_layer[row + j + 3u] * in_vec[j + 3u];
      j += 4u;
    };
    if constexpr (ApplyRelu) {
      out_vec[o] = max(acc, 0.0f);
    } else {
      out_vec[o] = acc;
    }
    o += 1u;
  };
}

// Backward pass through one linear layer: d_in = W^T * d_out (optionally masked by prev_act > 0).
template<std::uint32_t InDim, std::uint32_t OutDim, bool MaskRelu>
inline void nrc_linear_bwd_shared(
    const Shared<float> &sh_layer,
    const ArrayFloat<OutDim> &d_out,
    const ArrayFloat<InDim> &prev_act,
    ArrayFloat<InDim> &d_in) noexcept {
  UInt j = 0u;
  $while(j < InDim) {
    Float acc = 0.0f;
    UInt o = 0u;
    $while(o < OutDim) {
      acc += sh_layer[o * InDim + j] * d_out[o];
      o += 1u;
    };
    if constexpr (MaskRelu) {
      d_in[j] = select(0.0f, acc, prev_act[j] > 0.0f);
    } else {
      d_in[j] = acc;
    }
    j += 1u;
  };
}

// ---------------------------------------------------------------------------
// Compiled NRC Network Kernels Bundle
// ---------------------------------------------------------------------------

struct NrcNetworkKernels {
  // 1) Finalize training chains: evaluate EMA cache on tail queries (self-training),
  //    backpropagate radiance along chain, append to train_samples.
  using FinalizeTrainShader = Shader1D<
      Buffer<NrcTrainVertexGpu>,    // train_chains (num_rays * kMaxChainVerts)
      Buffer<NrcTrainChainMetaGpu>, // chain_meta (num_rays)
      Buffer<NrcQueryRecordGpu>,    // tail_queries (num_rays)
      Buffer<NrcTrainSampleGpu>,    // train_samples (kMaxTrainSamples)
      Buffer<luisa::uint>,          // sample_counter (1)
      Buffer<float>,                // hash_weights_ema
      Buffer<float>,                // mlp_weights_ema
      NrcGridParamsGpu,
      luisa::uint,                  // num_rays
      luisa::uint,                  // max_samples
      luisa::uint>;                 // enable_self_training

  // 2) Training forward + backward pass for a mini-batch of B samples.
  using TrainFwdBwdShader = Shader1D<
      Buffer<NrcTrainSampleGpu>, // train_samples
      Buffer<luisa::uint>,       // sample_counter
      Buffer<float>,             // hash_weights
      Buffer<float>,             // mlp_weights
      Buffer<float>,             // hash_grad (atomic)
      Buffer<float>,             // act_x  (B * 48)
      Buffer<float>,             // act_h0 (B * 64)
      Buffer<float>,             // act_h1 (B * 64)
      Buffer<float>,             // act_h2 (B * 64)
      Buffer<float>,             // del_0  (B * 64)
      Buffer<float>,             // del_1  (B * 64)
      Buffer<float>,             // del_2  (B * 64)
      Buffer<float>,             // del_3  (B * 3)
      NrcGridParamsGpu,
      luisa::uint,               // batch_size
      luisa::uint>;              // batch_seed

  // 3) Zero-atomic MLP weight gradient reduction + Adam + EMA update (1 thread per weight).
  using TrainMlpAdamShader = Shader1D<
      Buffer<float>, // mlp_weights
      Buffer<float>, // mlp_weights_ema
      Buffer<float>, // mlp_m
      Buffer<float>, // mlp_v
      Buffer<float>, // act_x
      Buffer<float>, // act_h0
      Buffer<float>, // act_h1
      Buffer<float>, // act_h2
      Buffer<float>, // del_0
      Buffer<float>, // del_1
      Buffer<float>, // del_2
      Buffer<float>, // del_3
      Buffer<luisa::uint>, // sample_counter
      NrcAdamParamsGpu,
      luisa::uint>;  // batch_size

  // 4) HashGrid Adam + EMA update + gradient buffer clear (1 thread per hash weight).
  using TrainHashAdamShader = Shader1D<
      Buffer<float>, // hash_weights
      Buffer<float>, // hash_weights_ema
      Buffer<float>, // hash_m
      Buffer<float>, // hash_v
      Buffer<float>, // hash_grad (read & reset to 0)
      Buffer<luisa::uint>, // sample_counter
      NrcAdamParamsGpu,
      luisa::uint,   // hash_param_count
      luisa::uint>;  // batch_size

  // 5) Render-path cache query inference (EMA weights) + film accumulation.
  using EvalQueriesShader = Shader1D<
      Buffer<NrcQueryRecordGpu>, // queries (pixel_count)
      Buffer<luisa::float4>,     // pass_rad (pixel_count, prefix radiance + alpha)
      Buffer<luisa::float4>,     // pass_normal (pixel_count)
      Buffer<luisa::float4>,     // pass_albedo (pixel_count)
      Buffer<float>,             // hash_weights_ema
      Buffer<float>,             // mlp_weights_ema
      Buffer<luisa::float4>,     // film_combined
      Buffer<luisa::float4>,     // film_normal
      Buffer<luisa::float4>,     // film_albedo
      Buffer<luisa::uint>,       // film_sample_count
      NrcGridParamsGpu,
      luisa::uint,               // pixel_count
      luisa::uint>;              // write_aux

  std::unique_ptr<FinalizeTrainShader> finalize_train_k;
  std::unique_ptr<TrainFwdBwdShader> train_fwd_bwd_k;
  std::unique_ptr<TrainMlpAdamShader> train_mlp_adam_k;
  std::unique_ptr<TrainHashAdamShader> train_hash_adam_k;
  std::unique_ptr<EvalQueriesShader> eval_queries_k;
};

inline void compile_nrc_network_kernels(
    Device &device,
    bool enable_cache,
    NrcNetworkKernels &out) {
  const auto level_res = compute_hash_level_resolutions();
  const auto make_opt = [&](const char *name) {
    ShaderOption opt{};
    opt.enable_fast_math = true;
    opt.enable_cache = enable_cache;
    opt.name = name;
    return opt;
  };

  // -------------------------------------------------------------------------
  // Kernel 1: nrc_finalize_train_samples (Self-training tail eval + suffix backprop)
  // -------------------------------------------------------------------------
  {
    Kernel1D k = [level_res](
        BufferVar<NrcTrainVertexGpu> chains,
        BufferVar<NrcTrainChainMetaGpu> metas,
        BufferVar<NrcQueryRecordGpu> tail_queries,
        BufferVar<NrcTrainSampleGpu> samples,
        BufferVar<luisa::uint> sample_counter,
        BufferVar<float> hash_ema,
        BufferVar<float> mlp_ema,
        Var<NrcGridParamsGpu> grid,
        UInt num_rays,
        UInt max_samples,
        UInt enable_self_training) noexcept {
      set_block_size(kNrcBlockSize);
      Shared<float> sh_layer{kSharedLayerFloats};

      const UInt tid = dispatch_id().x;
      const Bool active = tid < num_rays;
      Var<NrcTrainChainMetaGpu> meta{};
      Var<NrcQueryRecordGpu> tq{};
      Bool need_tail = false;
      $if(active) {
        meta = metas.read(tid);
        $if((enable_self_training != 0u) & (meta.has_tail_query != 0u)) {
          tq = tail_queries.read(tid);
          need_tail = (tq.valid != 0u);
        };
      };

      ArrayFloat<kInputDim> x;
      ArrayFloat<kHiddenDim> h0;
      ArrayFloat<kHiddenDim> h1;
      ArrayFloat<kHiddenDim> h2;
      ArrayFloat<kOutputDim> y_out;

      $if(need_tail) {
        nrc_encode_features(hash_ema, grid, tq.pos, tq.wo, tq.normal,
                            tq.roughness, tq.diffuse_albedo, tq.specular_albedo,
                            level_res, x);
      };

      // Cooperative layer-by-layer MLP evaluation (all lanes reach sync_block).
      nrc_load_layer_shared(mlp_ema, sh_layer, kOffW0, kW0Size + kB0Size);
      $if(need_tail) { nrc_linear_fwd_shared<kInputDim, kHiddenDim, true>(sh_layer, x, h0); };
      sync_block();

      nrc_load_layer_shared(mlp_ema, sh_layer, kOffW1, kW1Size + kB1Size);
      $if(need_tail) { nrc_linear_fwd_shared<kHiddenDim, kHiddenDim, true>(sh_layer, h0, h1); };
      sync_block();

      nrc_load_layer_shared(mlp_ema, sh_layer, kOffW2, kW2Size + kB2Size);
      $if(need_tail) { nrc_linear_fwd_shared<kHiddenDim, kHiddenDim, true>(sh_layer, h1, h2); };
      sync_block();

      nrc_load_layer_shared(mlp_ema, sh_layer, kOffW3, kW3Size + kB3Size);
      $if(need_tail) { nrc_linear_fwd_shared<kHiddenDim, kOutputDim, false>(sh_layer, h2, y_out); };
      sync_block();

      $if(active & (meta.vert_count > 0u)) {
        Float3 L_next = make_float3(0.0f);
        $if(need_tail) {
          const Float3 raw_pred = max(make_float3(y_out[0u], y_out[1u], y_out[2u]), make_float3(0.0f));
          const Float3 fac = tq.diffuse_albedo + tq.specular_albedo;
          const Float3 cached = fac * raw_pred;
          L_next = select(make_float3(0.0f), min(cached, make_float3(1.0e4f)), is_finite3(cached));
        };

        // Walk backward along training suffix chain from leaf to root.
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

          // Emit training sample for this vertex.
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
  // Kernel 2: nrc_train_fwd_bwd (Mini-batch forward + Relative L2 backward + HashGrid scatter)
  // -------------------------------------------------------------------------
  {
    Kernel1D k = [level_res](
        BufferVar<NrcTrainSampleGpu> samples,
        BufferVar<luisa::uint> sample_counter,
        BufferVar<float> hash_weights,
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
      Shared<float> sh_layer{kSharedLayerFloats};

      const UInt s = dispatch_id().x;
      const UInt avail = min(sample_counter.read(0u), kMaxTrainSamples);
      const Bool active = (s < batch_size) & (avail > 0u);

      Var<NrcTrainSampleGpu> sample{};
      ArrayFloat<kInputDim> x;
      ArrayFloat<kHiddenDim> h0;
      ArrayFloat<kHiddenDim> h1;
      ArrayFloat<kHiddenDim> h2;
      ArrayFloat<kOutputDim> y_out;

      $if(active) {
        // Pseudo-random stratified sampling from the available training pool.
        const UInt idx = pcg_hash32(s ^ (batch_seed * 2654435761u)) % avail;
        sample = samples.read(idx);
        nrc_encode_features(hash_weights, grid, sample.pos, sample.wo, sample.normal,
                            sample.roughness, sample.diffuse_albedo, sample.specular_albedo,
                            level_res, x);
        // Save encoded input x for W0 weight gradient accumulation.
        const UInt bx = s * kInputDim;
        UInt j = 0u;
        $while(j < kInputDim) {
          act_x.write(bx + j, x[j]);
          j += 1u;
        };
      };

      // --- Forward pass (shared-memory weight reuse) ---
      nrc_load_layer_shared(mlp_weights, sh_layer, kOffW0, kW0Size + kB0Size);
      $if(active) {
        nrc_linear_fwd_shared<kInputDim, kHiddenDim, true>(sh_layer, x, h0);
        const UInt b0 = s * kHiddenDim;
        UInt j = 0u;
        $while(j < kHiddenDim) { act_h0.write(b0 + j, h0[j]); j += 1u; };
      };
      sync_block();

      nrc_load_layer_shared(mlp_weights, sh_layer, kOffW1, kW1Size + kB1Size);
      $if(active) {
        nrc_linear_fwd_shared<kHiddenDim, kHiddenDim, true>(sh_layer, h0, h1);
        const UInt b1 = s * kHiddenDim;
        UInt j = 0u;
        $while(j < kHiddenDim) { act_h1.write(b1 + j, h1[j]); j += 1u; };
      };
      sync_block();

      nrc_load_layer_shared(mlp_weights, sh_layer, kOffW2, kW2Size + kB2Size);
      $if(active) {
        nrc_linear_fwd_shared<kHiddenDim, kHiddenDim, true>(sh_layer, h1, h2);
        const UInt b2 = s * kHiddenDim;
        UInt j = 0u;
        $while(j < kHiddenDim) { act_h2.write(b2 + j, h2[j]); j += 1u; };
      };
      sync_block();

      // Layer 3 forward (also kept in sh_layer for Layer 3 backward immediately!).
      nrc_load_layer_shared(mlp_weights, sh_layer, kOffW3, kW3Size + kB3Size);
      ArrayFloat<kOutputDim> d3;
      ArrayFloat<kHiddenDim> d2;
      ArrayFloat<kHiddenDim> d1;
      ArrayFloat<kHiddenDim> d0;
      ArrayFloat<kInputDim> dx;

      $if(active) {
        nrc_linear_fwd_shared<kHiddenDim, kOutputDim, false>(sh_layer, h2, y_out);

        // Relative L2 loss with reflectance factorization (Muller et al. 2021, Eq. 2):
        //   L_hat = fac * y_out,  denom = (sg(max(L_hat, 0)))^2 + eps
        //   dL / dy = (2/3) * (L_hat - L_target) / denom * fac
        const Float3 y3 = make_float3(y_out[0u], y_out[1u], y_out[2u]);
        const Float3 fac = max(sample.diffuse_albedo + sample.specular_albedo, make_float3(0.0f));
        const Float3 L_hat = fac * y3;
        const Float3 L_pos = max(L_hat, make_float3(0.0f));
        const Float3 denom = L_pos * L_pos + make_float3(0.01f);
        const Float3 g_raw = (2.0f / 3.0f) * (L_hat - sample.target_rad) / denom * fac;
        const Float3 g_out = select(
            make_float3(0.0f),
            clamp(g_raw, make_float3(-100.0f), make_float3(100.0f)),
            is_finite3(g_raw));

        d3[0u] = g_out.x;
        d3[1u] = g_out.y;
        d3[2u] = g_out.z;
        const UInt b3 = s * kOutputDim;
        del_3.write(b3 + 0u, d3[0u]);
        del_3.write(b3 + 1u, d3[1u]);
        del_3.write(b3 + 2u, d3[2u]);

        // Layer 3 backward (sh_layer already holds W3!).
        nrc_linear_bwd_shared<kHiddenDim, kOutputDim, true>(sh_layer, d3, h2, d2);
        const UInt b2 = s * kHiddenDim;
        UInt j = 0u;
        $while(j < kHiddenDim) { del_2.write(b2 + j, d2[j]); j += 1u; };
      };
      sync_block();

      // Layer 2 backward.
      nrc_load_layer_shared(mlp_weights, sh_layer, kOffW2, kW2Size);
      $if(active) {
        nrc_linear_bwd_shared<kHiddenDim, kHiddenDim, true>(sh_layer, d2, h1, d1);
        const UInt b1 = s * kHiddenDim;
        UInt j = 0u;
        $while(j < kHiddenDim) { del_1.write(b1 + j, d1[j]); j += 1u; };
      };
      sync_block();

      // Layer 1 backward.
      nrc_load_layer_shared(mlp_weights, sh_layer, kOffW1, kW1Size);
      $if(active) {
        nrc_linear_bwd_shared<kHiddenDim, kHiddenDim, true>(sh_layer, d1, h0, d0);
        const UInt b0 = s * kHiddenDim;
        UInt j = 0u;
        $while(j < kHiddenDim) { del_0.write(b0 + j, d0[j]); j += 1u; };
      };
      sync_block();

      // Layer 0 backward -> only need the first kHashOutDim (24) input gradients!
      nrc_load_layer_shared(mlp_weights, sh_layer, kOffW0, kW0Size);
      $if(active) {
        ArrayFloat<kHashOutDim> d_hash;
        UInt j = 0u;
        $while(j < kHashOutDim) {
          Float acc = 0.0f;
          UInt o = 0u;
          $while(o < kHiddenDim) {
            acc += sh_layer[o * kInputDim + j] * d0[o];
            o += 1u;
          };
          d_hash[j] = select(0.0f, acc, !isnan(acc) & !isinf(acc));
          j += 1u;
        };
        nrc_hash_grid_backward(hash_grad, grid, sample.pos, d_hash, level_res);
      };
      sync_block();
    };
    k.function()->set_name("nrc_train_fwd_bwd");
    out.train_fwd_bwd_k = std::make_unique<NrcNetworkKernels::TrainFwdBwdShader>(
        device.compile(k, make_opt("nrc_train_fwd_bwd")));
  }

  // -------------------------------------------------------------------------
  // Kernel 3: nrc_train_mlp_grad_adam (Zero-atomic MLP gradient sum + Adam + EMA)
  // -------------------------------------------------------------------------
  {
    Kernel1D k = [](
        BufferVar<float> mlp_weights,
        BufferVar<float> mlp_ema,
        BufferVar<float> mlp_m,
        BufferVar<float> mlp_v,
        BufferVar<float> act_x,
        BufferVar<float> act_h0,
        BufferVar<float> act_h1,
        BufferVar<float> act_h2,
        BufferVar<float> del_0,
        BufferVar<float> del_1,
        BufferVar<float> del_2,
        BufferVar<float> del_3,
        BufferVar<luisa::uint> sample_counter,
        Var<NrcAdamParamsGpu> adam,
        UInt batch_size) noexcept {
      set_block_size(kNrcBlockSize);
      const UInt p = dispatch_id().x;
      $if((p >= kMlpParamCount) | (sample_counter.read(0u) == 0u) | (batch_size == 0u)) {
        $return();
      };

      Float grad_sum = 0.0f;
      Bool is_weight = true;

      $if(p < kOffB0) {
        // W0[o, j]
        const UInt o = p / kInputDim;
        const UInt j = p - o * kInputDim;
        UInt s = 0u;
        $while(s < batch_size) {
          grad_sum += del_0.read(s * kHiddenDim + o) * act_x.read(s * kInputDim + j);
          s += 1u;
        };
      }
      $elif(p < kOffW1) {
        // b0[o]
        is_weight = false;
        const UInt o = p - kOffB0;
        UInt s = 0u;
        $while(s < batch_size) {
          grad_sum += del_0.read(s * kHiddenDim + o);
          s += 1u;
        };
      }
      $elif(p < kOffB1) {
        // W1[o, j]
        const UInt loc = p - kOffW1;
        const UInt o = loc / kHiddenDim;
        const UInt j = loc - o * kHiddenDim;
        UInt s = 0u;
        $while(s < batch_size) {
          grad_sum += del_1.read(s * kHiddenDim + o) * act_h0.read(s * kHiddenDim + j);
          s += 1u;
        };
      }
      $elif(p < kOffW2) {
        // b1[o]
        is_weight = false;
        const UInt o = p - kOffB1;
        UInt s = 0u;
        $while(s < batch_size) {
          grad_sum += del_1.read(s * kHiddenDim + o);
          s += 1u;
        };
      }
      $elif(p < kOffB2) {
        // W2[o, j]
        const UInt loc = p - kOffW2;
        const UInt o = loc / kHiddenDim;
        const UInt j = loc - o * kHiddenDim;
        UInt s = 0u;
        $while(s < batch_size) {
          grad_sum += del_2.read(s * kHiddenDim + o) * act_h1.read(s * kHiddenDim + j);
          s += 1u;
        };
      }
      $elif(p < kOffW3) {
        // b2[o]
        is_weight = false;
        const UInt o = p - kOffB2;
        UInt s = 0u;
        $while(s < batch_size) {
          grad_sum += del_2.read(s * kHiddenDim + o);
          s += 1u;
        };
      }
      $elif(p < kOffB3) {
        // W3[o, j]
        const UInt loc = p - kOffW3;
        const UInt o = loc / kHiddenDim;
        const UInt j = loc - o * kHiddenDim;
        UInt s = 0u;
        $while(s < batch_size) {
          grad_sum += del_3.read(s * kOutputDim + o) * act_h2.read(s * kHiddenDim + j);
          s += 1u;
        };
      }
      $else {
        // b3[o]
        is_weight = false;
        const UInt o = p - kOffB3;
        UInt s = 0u;
        $while(s < batch_size) {
          grad_sum += del_3.read(s * kOutputDim + o);
          s += 1u;
        };
      };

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
    k.function()->set_name("nrc_train_mlp_grad_adam");
    out.train_mlp_adam_k = std::make_unique<NrcNetworkKernels::TrainMlpAdamShader>(
        device.compile(k, make_opt("nrc_train_mlp_grad_adam")));
  }

  // -------------------------------------------------------------------------
  // Kernel 4: nrc_train_hash_adam (HashGrid Adam + EMA + clear hash_grad)
  // -------------------------------------------------------------------------
  {
    Kernel1D k = [](
        BufferVar<float> hash_weights,
        BufferVar<float> hash_ema,
        BufferVar<float> hash_m,
        BufferVar<float> hash_v,
        BufferVar<float> hash_grad,
        BufferVar<luisa::uint> sample_counter,
        Var<NrcAdamParamsGpu> adam,
        UInt hash_param_count,
        UInt batch_size) noexcept {
      set_block_size(kNrcBlockSize);
      const UInt p = dispatch_id().x;
      $if(p >= hash_param_count) { $return(); };

      const Float g_accum = hash_grad.read(p);
      hash_grad.write(p, 0.0f); // Clear gradient for next step

      $if((sample_counter.read(0u) == 0u) | (batch_size == 0u)) { $return(); };

      const Float g_raw = g_accum / cast<float>(batch_size);
      const Float g = select(0.0f, clamp(g_raw, -100.0f, 100.0f), !isnan(g_raw) & !isinf(g_raw));

      Float w = hash_weights.read(p);
      Float m = adam.beta1 * hash_m.read(p) + (1.0f - adam.beta1) * g;
      Float v = adam.beta2 * hash_v.read(p) + (1.0f - adam.beta2) * g * g;
      const Float m_hat = m * adam.inv_one_minus_beta1_t;
      const Float v_hat = max(v * adam.inv_one_minus_beta2_t, 0.0f);
      const Float step_delta = adam.lr * (m_hat / (sqrt(v_hat) + adam.eps));
      w = select(w, w - step_delta, !isnan(step_delta) & !isinf(step_delta));

      hash_m.write(p, m);
      hash_v.write(p, v);
      hash_weights.write(p, w);

      const Float w_ema = adam.ema_alpha * hash_ema.read(p) + (1.0f - adam.ema_alpha) * w;
      hash_ema.write(p, w_ema);
    };
    k.function()->set_name("nrc_train_hash_adam");
    out.train_hash_adam_k = std::make_unique<NrcNetworkKernels::TrainHashAdamShader>(
        device.compile(k, make_opt("nrc_train_hash_adam")));
  }

  // -------------------------------------------------------------------------
  // Kernel 5: nrc_eval_queries_and_accum (EMA inference + film accumulation)
  // -------------------------------------------------------------------------
  {
    Kernel1D k = [level_res](
        BufferVar<NrcQueryRecordGpu> queries,
        BufferVar<luisa::float4> pass_rad,
        BufferVar<luisa::float4> pass_normal,
        BufferVar<luisa::float4> pass_albedo,
        BufferVar<float> hash_ema,
        BufferVar<float> mlp_ema,
        BufferVar<luisa::float4> film_combined,
        BufferVar<luisa::float4> film_normal,
        BufferVar<luisa::float4> film_albedo,
        BufferVar<luisa::uint> film_sample_count,
        Var<NrcGridParamsGpu> grid,
        UInt pixel_count,
        UInt write_aux) noexcept {
      set_block_size(kNrcBlockSize);
      Shared<float> sh_layer{kSharedLayerFloats};

      const UInt pid = dispatch_id().x;
      const Bool in_bounds = pid < pixel_count;
      Var<NrcQueryRecordGpu> q{};
      Bool need_eval = false;
      $if(in_bounds) {
        q = queries.read(pid);
        need_eval = (q.valid != 0u);
      };

      ArrayFloat<kInputDim> x;
      ArrayFloat<kHiddenDim> h0;
      ArrayFloat<kHiddenDim> h1;
      ArrayFloat<kHiddenDim> h2;
      ArrayFloat<kOutputDim> y_out;

      $if(need_eval) {
        nrc_encode_features(hash_ema, grid, q.pos, q.wo, q.normal,
                            q.roughness, q.diffuse_albedo, q.specular_albedo,
                            level_res, x);
      };

      nrc_load_layer_shared(mlp_ema, sh_layer, kOffW0, kW0Size + kB0Size);
      $if(need_eval) { nrc_linear_fwd_shared<kInputDim, kHiddenDim, true>(sh_layer, x, h0); };
      sync_block();

      nrc_load_layer_shared(mlp_ema, sh_layer, kOffW1, kW1Size + kB1Size);
      $if(need_eval) { nrc_linear_fwd_shared<kHiddenDim, kHiddenDim, true>(sh_layer, h0, h1); };
      sync_block();

      nrc_load_layer_shared(mlp_ema, sh_layer, kOffW2, kW2Size + kB2Size);
      $if(need_eval) { nrc_linear_fwd_shared<kHiddenDim, kHiddenDim, true>(sh_layer, h1, h2); };
      sync_block();

      nrc_load_layer_shared(mlp_ema, sh_layer, kOffW3, kW3Size + kB3Size);
      $if(need_eval) { nrc_linear_fwd_shared<kHiddenDim, kOutputDim, false>(sh_layer, h2, y_out); };
      sync_block();

      $if(in_bounds) {
        Float4 rad = pass_rad.read(pid);
        $if(need_eval) {
          const Float3 raw_pred = max(make_float3(y_out[0u], y_out[1u], y_out[2u]), make_float3(0.0f));
          const Float3 fac = max(q.diffuse_albedo + q.specular_albedo, make_float3(0.0f));
          const Float3 cached = q.throughput * fac * raw_pred;
          const Float3 safe_cached = select(make_float3(0.0f), cached, is_finite3(cached));
          rad = make_float4(rad.xyz() + safe_cached, rad.w);
        };
        const Float3 safe_rgb = select(make_float3(0.0f), max(rad.xyz(), make_float3(0.0f)), is_finite3(rad.xyz()));
        const Float4 prev_c = film_combined.read(pid);
        film_combined.write(pid, prev_c + make_float4(safe_rgb, rad.w));
        film_sample_count.write(pid, film_sample_count.read(pid) + 1u);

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
