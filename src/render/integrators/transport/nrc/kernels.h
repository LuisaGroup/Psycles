// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "types.h"

#include <memory>
#include <vector>

namespace psycles::render::detail::nrc {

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

struct NrcCoopNetworkKernels {
  // 1) Finalize training suffix chains with Tensor Core EMA tail evaluation.
  using FinalizeTrainCoopShader = Shader1D<
      Buffer<NrcTrainVertexGpu>,
      Buffer<NrcTrainChainMetaGpu>,
      Buffer<NrcQueryRecordGpu>,
      Buffer<NrcTrainSampleGpu>,
      Buffer<luisa::uint>,
      Buffer<luisa::half2>,   // hash_weights_ema
      ByteBuffer,             // mlp_ema_f16
      NrcGridParamsGpu,
      luisa::uint,
      luisa::uint,
      luisa::uint>;

  // 2) Single fused Tensor Core forward + backward + outer-product weight/bias grad kernel.
  //    Eliminates act_x/h0/h1/h2, del_0/1/2/3 scratch buffers and the Split-K kernel completely.
  using TrainFwdBwdCoopShader = Shader1D<
      Buffer<NrcTrainSampleGpu>,
      Buffer<luisa::uint>,
      Buffer<luisa::float2>,  // hash_weights
      ByteBuffer,             // mlp_train_f16
      ByteBuffer,             // mlp_train_t_f16
      ByteBuffer,             // mlp_grad_bb (FP32 dW + db accumulators)
      Buffer<float>,          // hash_grad (FP32 atomic)
      NrcGridParamsGpu,
      luisa::uint,
      luisa::uint>;

  // 3) Single-pass FP32 Adam + EMA update + FP16 forward/transposed/EMA sync + grad clear.
  using TrainMlpAdamCoopShader = Shader1D<
      Buffer<float>,          // mlp_weights (FP32 master)
      Buffer<float>,          // mlp_weights_ema (FP32 master EMA)
      Buffer<float>,          // mlp_m
      Buffer<float>,          // mlp_v
      ByteBuffer,             // mlp_grad_bb (read + zero)
      ByteBuffer,             // mlp_train_f16 (write)
      ByteBuffer,             // mlp_train_t_f16 (write transposed)
      ByteBuffer,             // mlp_ema_f16 (write)
      Buffer<luisa::uint>,    // sample_counter
      NrcAdamParamsGpu,
      luisa::uint>;           // batch_size

  // 4) Render-path Tensor Core EMA inference + film accumulation (zero Shared, zero sync_block).
  using EvalQueriesCoopShader = Shader1D<
      Buffer<NrcQueryRecordGpu>,
      Buffer<luisa::float4>,
      Buffer<luisa::float4>,
      Buffer<luisa::float4>,
      Buffer<luisa::half2>,   // hash_weights_ema
      ByteBuffer,             // mlp_ema_f16
      Buffer<luisa::float4>,
      Buffer<luisa::float4>,
      Buffer<luisa::float4>,
      Buffer<luisa::uint>,
      NrcGridParamsGpu,
      luisa::uint,
      luisa::uint>;

  std::unique_ptr<FinalizeTrainCoopShader> finalize_train_k;
  std::unique_ptr<TrainFwdBwdCoopShader> train_fwd_bwd_k;
  std::unique_ptr<TrainMlpAdamCoopShader> train_mlp_adam_k;
  std::unique_ptr<EvalQueriesCoopShader> eval_queries_k;
};

void compile_nrc_hash_adam_kernel(
    Device &device,
    bool enable_cache,
    std::unique_ptr<NrcNetworkKernels::TrainHashAdamShader> &out_k);

void compile_nrc_network_kernels(
    Device &device,
    bool enable_cache,
    NrcNetworkKernels &out);

void pack_mlp_weights_coop_host(
    const std::vector<float> &mlp_f32,
    std::vector<std::uint8_t> &out_fwd_bytes,
    std::vector<std::uint8_t> &out_trans_bytes);

void compile_nrc_coop_network_kernels(
    Device &device,
    bool enable_cache,
    NrcCoopNetworkKernels &out);

} // namespace psycles::render::detail::nrc
