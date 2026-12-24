#pragma once

#include "nrc_network.h"

#include <luisa/backends/ext/vk_extension_ext.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace psycles::luisa_backend::detail::nrc {

// Detect whether the active LuisaCompute device supports VK_NV_cooperative_vector
// FP16 Tensor Core ops (config[0] FLOAT16xFLOAT16->FLOAT16 + FP32 outer-product accum).
[[nodiscard]] inline bool nrc_device_supports_coop_vec_f16(Device &device) noexcept {
  auto *vk_ext = device.extension<VulkanExtensionStatusExt>();
  if (vk_ext == nullptr) {
    return false;
  }
  const auto st = vk_ext->cooperative_status();
  return st.vector_enabled && (st.vector_config_count > 0u);
}

// Host-side packer: converts flat FP32 MLP weights (kMlpParamCount) into
// packed FP16 forward ByteBuffer (kCoopF16TotalBytes) and transposed FP16
// backward ByteBuffer (kCoopF16TTotalBytes). Padded rows 3..15 of W3/b3 are 0.
inline void pack_mlp_weights_coop_host(
    const std::vector<float> &mlp_f32,
    std::vector<std::uint8_t> &out_fwd_bytes,
    std::vector<std::uint8_t> &out_trans_bytes) {
  out_fwd_bytes.assign(kCoopF16TotalBytes, 0u);
  out_trans_bytes.assign(kCoopF16TTotalBytes, 0u);

  auto store_h = [](std::vector<std::uint8_t> &buf, std::uint32_t byte_off, float v) noexcept {
    const luisa::half h = static_cast<luisa::half>(v);
    std::memcpy(buf.data() + byte_off, &h, sizeof(luisa::half));
  };

  auto pack_layer = [&](std::uint32_t src_w, std::uint32_t src_b,
                        std::uint32_t dst_w, std::uint32_t dst_b, std::uint32_t dst_wt,
                        std::uint32_t rows_active, std::uint32_t rows_pad,
                        std::uint32_t cols) {
    for (std::uint32_t r = 0u; r < rows_active; ++r) {
      store_h(out_fwd_bytes, dst_b + r * 2u, mlp_f32[src_b + r]);
      for (std::uint32_t c = 0u; c < cols; ++c) {
        const float w = mlp_f32[src_w + r * cols + c];
        store_h(out_fwd_bytes, dst_w + (r * cols + c) * 2u, w);
        store_h(out_trans_bytes, dst_wt + (c * rows_pad + r) * 2u, w);
      }
    }
  };

  pack_layer(kOffW0, kOffB0, kCoopF16OffW0, kCoopF16OffB0, kCoopF16TOffW0,
             kHiddenDim, kHiddenDim, kInputDim);
  pack_layer(kOffW1, kOffB1, kCoopF16OffW1, kCoopF16OffB1, kCoopF16TOffW1,
             kHiddenDim, kHiddenDim, kHiddenDim);
  pack_layer(kOffW2, kOffB2, kCoopF16OffW2, kCoopF16OffB2, kCoopF16TOffW2,
             kHiddenDim, kHiddenDim, kHiddenDim);
  pack_layer(kOffW3, kOffB3, kCoopF16OffW3, kCoopF16OffB3, kCoopF16TOffW3,
             kOutputDim, kOutputDimPad, kHiddenDim);
}

// ---------------------------------------------------------------------------
// Cooperative Vector (FP16 Tensor Core) DSL Helpers
// ---------------------------------------------------------------------------

// Encode 48-D HashGrid + auxiliary shading features directly into CoopVector<half>{48}.
template<typename HashElem>
inline void nrc_encode_features_coop(
    const BufferVar<HashElem> &hash_table,
    const Var<NrcGridParamsGpu> &grid,
    Float3 pos,
    Float3 wo,
    Float3 normal,
    Float roughness,
    Float3 diffuse_albedo,
    Float3 specular_albedo,
    const std::array<std::uint32_t, kHashLevels> &level_res,
    CoopVector<luisa::half> &out_x) noexcept {
  const Float3 p_norm = clamp((pos - grid.bbox_min) * grid.inv_bbox_extent,
                              make_float3(0.0f), make_float3(0.999999f));

  // 1) Multi-Resolution Hash Grid: 12 levels x 2 features = dims [0..23].
  for (std::uint32_t l = 0u; l < kHashLevels; ++l) {
    const Float2 fl = nrc_sample_hash_level(
        hash_table, p_norm, l, level_res[l], grid.hash_table_size, grid.hash_table_mask);
    out_x[l * 2u + 0u] = cast<luisa::half>(fl.x);
    out_x[l * 2u + 1u] = cast<luisa::half>(fl.y);
  }

  // 2) Degree 1 + Degree 2 Spherical Harmonics of wo (dims [24..31]).
  const Float3 d = wo;
  out_x[24u] = cast<luisa::half>(d.x);
  out_x[25u] = cast<luisa::half>(d.y);
  out_x[26u] = cast<luisa::half>(d.z);
  out_x[27u] = cast<luisa::half>(d.x * d.y);
  out_x[28u] = cast<luisa::half>(d.y * d.z);
  out_x[29u] = cast<luisa::half>(d.z * d.x);
  out_x[30u] = cast<luisa::half>(d.x * d.x - d.y * d.y);
  out_x[31u] = cast<luisa::half>(0.5f * (3.0f * d.z * d.z - 1.0f));

  // 3) Shading normal (dims [32..34]).
  out_x[32u] = cast<luisa::half>(normal.x);
  out_x[33u] = cast<luisa::half>(normal.y);
  out_x[34u] = cast<luisa::half>(normal.z);

  // 4) 4-bin OneBlob of mapped roughness (dims [35..38]).
  const Float r_mapped = clamp(1.0f - exp(-max(roughness, 0.0f)), 0.0f, 1.0f);
  constexpr float kInv2Sigma2 = 1.0f / (2.0f * 0.25f * 0.25f);
  out_x[35u] = cast<luisa::half>(exp(-(r_mapped - 0.125f) * (r_mapped - 0.125f) * kInv2Sigma2));
  out_x[36u] = cast<luisa::half>(exp(-(r_mapped - 0.375f) * (r_mapped - 0.375f) * kInv2Sigma2));
  out_x[37u] = cast<luisa::half>(exp(-(r_mapped - 0.625f) * (r_mapped - 0.625f) * kInv2Sigma2));
  out_x[38u] = cast<luisa::half>(exp(-(r_mapped - 0.875f) * (r_mapped - 0.875f) * kInv2Sigma2));

  // 5) Diffuse & specular reflectance (dims [39..44]).
  out_x[39u] = cast<luisa::half>(diffuse_albedo.x);
  out_x[40u] = cast<luisa::half>(diffuse_albedo.y);
  out_x[41u] = cast<luisa::half>(diffuse_albedo.z);
  out_x[42u] = cast<luisa::half>(specular_albedo.x);
  out_x[43u] = cast<luisa::half>(specular_albedo.y);
  out_x[44u] = cast<luisa::half>(specular_albedo.z);

  // 6) Normalized position 2*p - 1 (dims [45..47]).
  out_x[45u] = cast<luisa::half>(2.0f * p_norm.x - 1.0f);
  out_x[46u] = cast<luisa::half>(2.0f * p_norm.y - 1.0f);
  out_x[47u] = cast<luisa::half>(2.0f * p_norm.z - 1.0f);
}

// Element-wise ReLU in place on a CoopVector<half>.
template<std::uint32_t N>
inline void nrc_coop_relu_inplace(CoopVector<luisa::half> &v) noexcept {
  const auto zero_h = cast<luisa::half>(0.0f);
  for (std::uint32_t i = 0u; i < N; ++i) {
    v[i] = max(v[i], zero_h);
  }
}

// Element-wise ReLU backward mask in place: d[i] = (act[i] > 0) ? d[i] : 0.
template<std::uint32_t N>
inline void nrc_coop_relu_mask_inplace(
    CoopVector<luisa::half> &d,
    const CoopVector<luisa::half> &act) noexcept {
  const auto zero_h = cast<luisa::half>(0.0f);
  for (std::uint32_t i = 0u; i < N; ++i) {
    d[i] = select(zero_h, d[i], act[i] > zero_h);
  }
}

// 4-layer Tensor Core MLP forward inference: 48 -> 64 -> 64 -> 64 -> 16 (uses first 3 RGB).
[[nodiscard]] inline Float3 nrc_mlp_forward_coop(
    const ByteBufferVar &mlp_f16,
    const CoopVector<luisa::half> &x) noexcept {
  CoopMatrixRef m0{CoopRefVecType::FLOAT16, kInputDim, kHiddenDim};
  m0.set_byte_offset(kCoopF16OffW0);
  CoopVectorRef b0{CoopRefVecType::FLOAT16, kHiddenDim};
  b0.set_byte_offset(kCoopF16OffB0);
  auto h0 = cooperative_mat_mul_add<luisa::half, luisa::half>(
      mlp_f16, m0, mlp_f16, b0, Expr<CoopVector<luisa::half>>{x});
  nrc_coop_relu_inplace<kHiddenDim>(h0);

  CoopMatrixRef m1{CoopRefVecType::FLOAT16, kHiddenDim, kHiddenDim};
  m1.set_byte_offset(kCoopF16OffW1);
  CoopVectorRef b1{CoopRefVecType::FLOAT16, kHiddenDim};
  b1.set_byte_offset(kCoopF16OffB1);
  auto h1 = cooperative_mat_mul_add<luisa::half, luisa::half>(
      mlp_f16, m1, mlp_f16, b1, Expr<CoopVector<luisa::half>>{h0});
  nrc_coop_relu_inplace<kHiddenDim>(h1);

  CoopMatrixRef m2{CoopRefVecType::FLOAT16, kHiddenDim, kHiddenDim};
  m2.set_byte_offset(kCoopF16OffW2);
  CoopVectorRef b2{CoopRefVecType::FLOAT16, kHiddenDim};
  b2.set_byte_offset(kCoopF16OffB2);
  auto h2 = cooperative_mat_mul_add<luisa::half, luisa::half>(
      mlp_f16, m2, mlp_f16, b2, Expr<CoopVector<luisa::half>>{h1});
  nrc_coop_relu_inplace<kHiddenDim>(h2);

  CoopMatrixRef m3{CoopRefVecType::FLOAT16, kHiddenDim, kOutputDimPad};
  m3.set_byte_offset(kCoopF16OffW3);
  CoopVectorRef b3{CoopRefVecType::FLOAT16, kOutputDimPad};
  b3.set_byte_offset(kCoopF16OffB3);
  auto y3 = cooperative_mat_mul_add<luisa::half, luisa::half>(
      mlp_f16, m3, mlp_f16, b3, Expr<CoopVector<luisa::half>>{h2});

  return make_float3(cast<float>(y3[0u]), cast<float>(y3[1u]), cast<float>(y3[2u]));
}

// ---------------------------------------------------------------------------
// Compiled Cooperative Vector Tensor Core Kernels Bundle
// ---------------------------------------------------------------------------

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

inline void compile_nrc_coop_network_kernels(
    Device &device,
    bool enable_cache,
    NrcCoopNetworkKernels &out) {
  const auto level_res = compute_hash_level_resolutions();
  const auto make_opt = [&](const char *name) {
    ShaderOption opt{};
    opt.enable_fast_math = true;
    opt.enable_cache = enable_cache;
    opt.name = name;
    return opt;
  };

  // -------------------------------------------------------------------------
  // Coop Kernel 1: nrc_finalize_train_samples_coop
  // -------------------------------------------------------------------------
  {
    Kernel1D k = [level_res](
        BufferVar<NrcTrainVertexGpu> chains,
        BufferVar<NrcTrainChainMetaGpu> metas,
        BufferVar<NrcQueryRecordGpu> tail_queries,
        BufferVar<NrcTrainSampleGpu> samples,
        BufferVar<luisa::uint> sample_counter,
        BufferVar<luisa::half2> hash_ema,
        ByteBufferVar mlp_ema_f16,
        Var<NrcGridParamsGpu> grid,
        UInt num_rays,
        UInt max_samples,
        UInt enable_self_training) noexcept {
      set_block_size(kNrcBlockSize);
      const UInt tid = dispatch_id().x;
      $if(tid >= num_rays) { $return(); };

      const auto meta = metas.read(tid);
      $if(meta.vert_count == 0u) { $return(); };

      Float3 L_next = make_float3(0.0f);
      $if((enable_self_training != 0u) & (meta.has_tail_query != 0u)) {
        const auto tq = tail_queries.read(tid);
        $if(nrc_query_is_valid(tq)) {
          Float3 pos, wo, norm, diff_a, spec_a, thp;
          Float rough = 1.0f;
          nrc_unpack_query(tq, pos, wo, norm, rough, diff_a, spec_a, thp);
          const Float3 tail_fac = max(diff_a + spec_a, make_float3(0.0f));
          CoopVector<luisa::half> x{kInputDim};
          nrc_encode_features_coop(hash_ema, grid, pos, wo, norm,
                                   rough, diff_a, spec_a, level_res, x);
          const Float3 y_out = nrc_mlp_forward_coop(mlp_ema_f16, x);
          const Float3 raw_pred = max(y_out, make_float3(0.0f));
          const Float3 cached = tail_fac * raw_pred;
          L_next = select(make_float3(0.0f), min(cached, make_float3(1.0e4f)), is_finite3(cached));
        };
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
    k.function()->set_name("nrc_finalize_train_samples_coop");
    out.finalize_train_k = std::make_unique<NrcCoopNetworkKernels::FinalizeTrainCoopShader>(
        device.compile(k, make_opt("nrc_finalize_train_samples_coop")));
  }

  // -------------------------------------------------------------------------
  // Coop Kernel 2: nrc_train_fwd_bwd_coop (Fused Tensor Core Fwd+Bwd+OuterProd)
  // -------------------------------------------------------------------------
  {
    Kernel1D k = [level_res](
        BufferVar<NrcTrainSampleGpu> samples,
        BufferVar<luisa::uint> sample_counter,
        BufferVar<luisa::float2> hash_weights,
        ByteBufferVar mlp_f16,
        ByteBufferVar mlp_t_f16,
        ByteBufferVar mlp_grad_bb,
        BufferVar<float> hash_grad,
        Var<NrcGridParamsGpu> grid,
        UInt batch_size,
        UInt batch_seed) noexcept {
      set_block_size(kNrcBlockSize);
      const UInt avail = min(sample_counter.read(0u), kMaxTrainSamples);
      // Uniform across entire grid -> safe early return before subgroup-collective ops.
      $if((avail == 0u) | (batch_size == 0u)) { $return(); };

      const UInt s = dispatch_id().x;
      const Bool active = s < batch_size;
      const auto zero_h = cast<luisa::half>(0.0f);

      Var<NrcTrainSampleGpu> sample{};
      CoopVector<luisa::half> x{kInputDim};
      for (std::uint32_t i = 0u; i < kInputDim; ++i) {
        x[i] = zero_h;
      }

      $if(active) {
        const UInt idx = pcg_hash32(s ^ (batch_seed * 2654435761u)) % avail;
        sample = samples.read(idx);
        nrc_encode_features_coop(hash_weights, grid, sample.pos, sample.wo, sample.normal,
                                 sample.roughness, sample.diffuse_albedo, sample.specular_albedo,
                                 level_res, x);
      };

      // Forward pass (4 Tensor Core matmul+bias + ReLU)
      CoopMatrixRef m0{CoopRefVecType::FLOAT16, kInputDim, kHiddenDim};
      m0.set_byte_offset(kCoopF16OffW0);
      CoopVectorRef b0{CoopRefVecType::FLOAT16, kHiddenDim};
      b0.set_byte_offset(kCoopF16OffB0);
      auto h0 = cooperative_mat_mul_add<luisa::half, luisa::half>(
          mlp_f16, m0, mlp_f16, b0, Expr<CoopVector<luisa::half>>{x});
      nrc_coop_relu_inplace<kHiddenDim>(h0);

      CoopMatrixRef m1{CoopRefVecType::FLOAT16, kHiddenDim, kHiddenDim};
      m1.set_byte_offset(kCoopF16OffW1);
      CoopVectorRef b1{CoopRefVecType::FLOAT16, kHiddenDim};
      b1.set_byte_offset(kCoopF16OffB1);
      auto h1 = cooperative_mat_mul_add<luisa::half, luisa::half>(
          mlp_f16, m1, mlp_f16, b1, Expr<CoopVector<luisa::half>>{h0});
      nrc_coop_relu_inplace<kHiddenDim>(h1);

      CoopMatrixRef m2{CoopRefVecType::FLOAT16, kHiddenDim, kHiddenDim};
      m2.set_byte_offset(kCoopF16OffW2);
      CoopVectorRef b2{CoopRefVecType::FLOAT16, kHiddenDim};
      b2.set_byte_offset(kCoopF16OffB2);
      auto h2 = cooperative_mat_mul_add<luisa::half, luisa::half>(
          mlp_f16, m2, mlp_f16, b2, Expr<CoopVector<luisa::half>>{h1});
      nrc_coop_relu_inplace<kHiddenDim>(h2);

      CoopMatrixRef m3{CoopRefVecType::FLOAT16, kHiddenDim, kOutputDimPad};
      m3.set_byte_offset(kCoopF16OffW3);
      CoopVectorRef b3{CoopRefVecType::FLOAT16, kOutputDimPad};
      b3.set_byte_offset(kCoopF16OffB3);
      auto y3 = cooperative_mat_mul_add<luisa::half, luisa::half>(
          mlp_f16, m3, mlp_f16, b3, Expr<CoopVector<luisa::half>>{h2});

      // FP32 Relative L2 loss with loss scaling to preserve full FP16 backward precision.
      Float3 d3_f = make_float3(0.0f);
      $if(active) {
        const Float3 y_rgb = make_float3(cast<float>(y3[0u]), cast<float>(y3[1u]), cast<float>(y3[2u]));
        const Float3 fac = max(sample.diffuse_albedo + sample.specular_albedo, make_float3(0.0f));
        const Float3 L_hat = fac * y_rgb;
        const Float3 L_pos = max(L_hat, make_float3(0.0f));
        const Float3 denom = L_pos * L_pos + make_float3(0.01f);
        const Float3 g_raw = (2.0f / 3.0f) * (L_hat - sample.target_rad) / denom * fac;
        const Float3 g_clamped = select(
            make_float3(0.0f),
            clamp(g_raw, make_float3(-64.0f), make_float3(64.0f)),
            is_finite3(g_raw));
        d3_f = g_clamped * kCoopLossScale;
      };

      CoopVector<luisa::half> d3{kOutputDimPad};
      d3[0u] = cast<luisa::half>(d3_f.x);
      d3[1u] = cast<luisa::half>(d3_f.y);
      d3[2u] = cast<luisa::half>(d3_f.z);
      for (std::uint32_t i = kOutputDim; i < kOutputDimPad; ++i) {
        d3[i] = zero_h;
      }

      // Backward pass via pre-transposed FP16 weights (d_in = W^T * d_out)
      CoopMatrixRef mt3{CoopRefVecType::FLOAT16, kOutputDimPad, kHiddenDim};
      mt3.set_byte_offset(kCoopF16TOffW3);
      auto d2 = cooperative_mat_mul<luisa::half, luisa::half>(
          mlp_t_f16, mt3, Expr<CoopVector<luisa::half>>{d3});
      nrc_coop_relu_mask_inplace<kHiddenDim>(d2, h2);

      CoopMatrixRef mt2{CoopRefVecType::FLOAT16, kHiddenDim, kHiddenDim};
      mt2.set_byte_offset(kCoopF16TOffW2);
      auto d1 = cooperative_mat_mul<luisa::half, luisa::half>(
          mlp_t_f16, mt2, Expr<CoopVector<luisa::half>>{d2});
      nrc_coop_relu_mask_inplace<kHiddenDim>(d1, h1);

      CoopMatrixRef mt1{CoopRefVecType::FLOAT16, kHiddenDim, kHiddenDim};
      mt1.set_byte_offset(kCoopF16TOffW1);
      auto d0 = cooperative_mat_mul<luisa::half, luisa::half>(
          mlp_t_f16, mt1, Expr<CoopVector<luisa::half>>{d1});
      nrc_coop_relu_mask_inplace<kHiddenDim>(d0, h0);

      CoopMatrixRef mt0{CoopRefVecType::FLOAT16, kHiddenDim, kInputDim};
      mt0.set_byte_offset(kCoopF16TOffW0);
      auto dx = cooperative_mat_mul<luisa::half, luisa::half>(
          mlp_t_f16, mt0, Expr<CoopVector<luisa::half>>{d0});

      // Hardware subgroup-cooperative weight & bias gradient accumulation (uniform across warp!).
      // Inactive tail lanes have d3 = 0 => d2 = d1 = d0 = 0, contributing identically zero.
      CoopMatrixRef gw3{CoopRefVecType::FLOAT32, kHiddenDim, kOutputDimPad};
      gw3.set_byte_offset(kCoopGradOffW3);
      cooperative_outer_product_accumulate(
          mlp_grad_bb, gw3, Expr<CoopVector<luisa::half>>{d3}, Expr<CoopVector<luisa::half>>{h2});

      CoopMatrixRef gw2{CoopRefVecType::FLOAT32, kHiddenDim, kHiddenDim};
      gw2.set_byte_offset(kCoopGradOffW2);
      cooperative_outer_product_accumulate(
          mlp_grad_bb, gw2, Expr<CoopVector<luisa::half>>{d2}, Expr<CoopVector<luisa::half>>{h1});

      CoopMatrixRef gw1{CoopRefVecType::FLOAT32, kHiddenDim, kHiddenDim};
      gw1.set_byte_offset(kCoopGradOffW1);
      cooperative_outer_product_accumulate(
          mlp_grad_bb, gw1, Expr<CoopVector<luisa::half>>{d1}, Expr<CoopVector<luisa::half>>{h0});

      CoopMatrixRef gw0{CoopRefVecType::FLOAT32, kInputDim, kHiddenDim};
      gw0.set_byte_offset(kCoopGradOffW0);
      cooperative_outer_product_accumulate(
          mlp_grad_bb, gw0, Expr<CoopVector<luisa::half>>{d0}, Expr<CoopVector<luisa::half>>{x});

      // Bias gradients via hardware CoopVector<float> subgroup reduce-sum accumulate.
      auto accum_bias = [&](std::uint32_t byte_off, std::uint32_t dim,
                            const CoopVector<luisa::half> &dv) noexcept {
        CoopVector<float> dv_f{dim};
        for (std::uint32_t i = 0u; i < dim; ++i) {
          dv_f[i] = cast<float>(dv[i]);
        }
        CoopVectorRef vref{CoopRefVecType::FLOAT32, dim};
        vref.set_byte_offset(byte_off);
        cooperative_vector_accumulate(mlp_grad_bb, vref, Expr<CoopVector<float>>{dv_f});
      };
      accum_bias(kCoopGradOffB3, kOutputDimPad, d3);
      accum_bias(kCoopGradOffB2, kHiddenDim, d2);
      accum_bias(kCoopGradOffB1, kHiddenDim, d1);
      accum_bias(kCoopGradOffB0, kHiddenDim, d0);

      // Scatter unscaled HashGrid input gradients dx[0..23] back into FP32 hash_grad.
      $if(active) {
        std::array<Float4, kHashLevels / 2u> d_hash4;
        for (std::uint32_t pair = 0u; pair < kHashLevels / 2u; ++pair) {
          const std::uint32_t base = pair * 4u;
          const Float4 v = make_float4(
                               cast<float>(dx[base + 0u]),
                               cast<float>(dx[base + 1u]),
                               cast<float>(dx[base + 2u]),
                               cast<float>(dx[base + 3u])) *
                           kCoopInvLossScale;
          d_hash4[pair] = select(make_float4(0.0f), v,
                                 make_bool4(!isnan(v.x) & !isinf(v.x),
                                            !isnan(v.y) & !isinf(v.y),
                                            !isnan(v.z) & !isinf(v.z),
                                            !isnan(v.w) & !isinf(v.w)));
        }
        nrc_hash_grid_backward_reg4(hash_grad, grid, sample.pos, d_hash4, level_res);
      };
    };
    k.function()->set_name("nrc_train_fwd_bwd_coop");
    out.train_fwd_bwd_k = std::make_unique<NrcCoopNetworkKernels::TrainFwdBwdCoopShader>(
        device.compile(k, make_opt("nrc_train_fwd_bwd_coop")));
  }

  // -------------------------------------------------------------------------
  // Coop Kernel 3: nrc_train_mlp_adam_coop (Read+Zero grad_bb, Adam+EMA, Sync FP16+T)
  // -------------------------------------------------------------------------
  {
    Kernel1D k = [](
        BufferVar<float> mlp_weights,
        BufferVar<float> mlp_ema,
        BufferVar<float> mlp_m,
        BufferVar<float> mlp_v,
        ByteBufferVar mlp_grad_bb,
        ByteBufferVar mlp_train_f16,
        ByteBufferVar mlp_train_t_f16,
        ByteBufferVar mlp_ema_f16,
        BufferVar<luisa::uint> sample_counter,
        Var<NrcAdamParamsGpu> adam,
        UInt batch_size) noexcept {
      set_block_size(kNrcBlockSize);
      const UInt p = dispatch_id().x;
      $if((p >= kMlpParamCount) | (sample_counter.read(0u) == 0u) | (batch_size == 0u)) {
        $return();
      };

      // Map flat parameter index p -> byte offsets in grad_bb, fwd_f16, and transposed_f16.
      UInt grad_off = 0u;
      UInt f16_off = 0u;
      UInt t_off = 0u;
      Bool is_weight = false;

      $if(p < kOffB0) {
        const UInt idx = p;
        const UInt o = idx / kInputDim;
        const UInt j = idx - o * kInputDim;
        grad_off = kCoopGradOffW0 + idx * 4u;
        f16_off = kCoopF16OffW0 + idx * 2u;
        t_off = kCoopF16TOffW0 + (j * kHiddenDim + o) * 2u;
        is_weight = true;
      }
      $elif(p < kOffW1) {
        const UInt idx = p - kOffB0;
        grad_off = kCoopGradOffB0 + idx * 4u;
        f16_off = kCoopF16OffB0 + idx * 2u;
      }
      $elif(p < kOffB1) {
        const UInt idx = p - kOffW1;
        const UInt o = idx / kHiddenDim;
        const UInt j = idx - o * kHiddenDim;
        grad_off = kCoopGradOffW1 + idx * 4u;
        f16_off = kCoopF16OffW1 + idx * 2u;
        t_off = kCoopF16TOffW1 + (j * kHiddenDim + o) * 2u;
        is_weight = true;
      }
      $elif(p < kOffW2) {
        const UInt idx = p - kOffB1;
        grad_off = kCoopGradOffB1 + idx * 4u;
        f16_off = kCoopF16OffB1 + idx * 2u;
      }
      $elif(p < kOffB2) {
        const UInt idx = p - kOffW2;
        const UInt o = idx / kHiddenDim;
        const UInt j = idx - o * kHiddenDim;
        grad_off = kCoopGradOffW2 + idx * 4u;
        f16_off = kCoopF16OffW2 + idx * 2u;
        t_off = kCoopF16TOffW2 + (j * kHiddenDim + o) * 2u;
        is_weight = true;
      }
      $elif(p < kOffW3) {
        const UInt idx = p - kOffB2;
        grad_off = kCoopGradOffB2 + idx * 4u;
        f16_off = kCoopF16OffB2 + idx * 2u;
      }
      $elif(p < kOffB3) {
        const UInt idx = p - kOffW3;
        const UInt o = idx / kHiddenDim;
        const UInt j = idx - o * kHiddenDim;
        grad_off = kCoopGradOffW3 + idx * 4u;
        f16_off = kCoopF16OffW3 + idx * 2u;
        t_off = kCoopF16TOffW3 + (j * kOutputDimPad + o) * 2u;
        is_weight = true;
      }
      $else {
        const UInt idx = p - kOffB3;
        grad_off = kCoopGradOffB3 + idx * 4u;
        f16_off = kCoopF16OffB3 + idx * 2u;
      };

      const Float grad_sum = mlp_grad_bb.read<float>(grad_off);
      mlp_grad_bb.write(grad_off, 0.0f);

      const Float g_raw = grad_sum / (cast<float>(batch_size) * kCoopLossScale);
      const Float g = select(0.0f, clamp(g_raw, -100.0f, 100.0f), !isnan(g_raw) & !isinf(g_raw));

      Float w = mlp_weights.read(p);
      const Float m = adam.beta1 * mlp_m.read(p) + (1.0f - adam.beta1) * g;
      const Float v = adam.beta2 * mlp_v.read(p) + (1.0f - adam.beta2) * g * g;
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

      const auto w_h = cast<luisa::half>(w);
      mlp_train_f16.write(f16_off, w_h);
      mlp_ema_f16.write(f16_off, cast<luisa::half>(w_ema));
      $if(is_weight) {
        mlp_train_t_f16.write(t_off, w_h);
      };
    };
    k.function()->set_name("nrc_train_mlp_adam_coop");
    out.train_mlp_adam_k = std::make_unique<NrcCoopNetworkKernels::TrainMlpAdamCoopShader>(
        device.compile(k, make_opt("nrc_train_mlp_adam_coop")));
  }

  // -------------------------------------------------------------------------
  // Coop Kernel 4: nrc_eval_queries_and_accum_coop (Tensor Core EMA Inference)
  // -------------------------------------------------------------------------
  {
    Kernel1D k = [level_res](
        BufferVar<NrcQueryRecordGpu> queries,
        BufferVar<luisa::float4> pass_rad,
        BufferVar<luisa::float4> pass_normal,
        BufferVar<luisa::float4> pass_albedo,
        BufferVar<luisa::half2> hash_ema,
        ByteBufferVar mlp_ema_f16,
        BufferVar<luisa::float4> film_combined,
        BufferVar<luisa::float4> film_normal,
        BufferVar<luisa::float4> film_albedo,
        BufferVar<luisa::uint> film_sample_count,
        Var<NrcGridParamsGpu> grid,
        UInt pixel_count,
        UInt write_aux) noexcept {
      set_block_size(kNrcBlockSize);
      const UInt pid = dispatch_id().x;
      $if(pid >= pixel_count) { $return(); };

      Float4 rad = pass_rad.read(pid);
      const auto q = queries.read(pid);
      $if(nrc_query_is_valid(q)) {
        Float3 pos, wo, norm, diff_a, spec_a, thp;
        Float rough = 1.0f;
        nrc_unpack_query(q, pos, wo, norm, rough, diff_a, spec_a, thp);
        const Float3 thp_fac = thp * max(diff_a + spec_a, make_float3(0.0f));
        CoopVector<luisa::half> x{kInputDim};
        nrc_encode_features_coop(hash_ema, grid, pos, wo, norm,
                                 rough, diff_a, spec_a, level_res, x);
        const Float3 y_out = nrc_mlp_forward_coop(mlp_ema_f16, x);
        const Float3 raw_pred = max(y_out, make_float3(0.0f));
        const Float3 cached = thp_fac * raw_pred;
        const Float3 safe_cached = select(make_float3(0.0f), cached, is_finite3(cached));
        rad = make_float4(rad.xyz() + safe_cached, rad.w);
      };

      const Float3 safe_rgb =
          select(make_float3(0.0f), max(rad.xyz(), make_float3(0.0f)), is_finite3(rad.xyz()));
      const Float4 prev_c = film_combined.read(pid);
      film_combined.write(pid, prev_c + make_float4(safe_rgb, rad.w));
      film_sample_count.write(pid, film_sample_count.read(pid) + 1u);

      $if(write_aux != 0u) {
        film_normal.write(pid, film_normal.read(pid) + pass_normal.read(pid));
        film_albedo.write(pid, film_albedo.read(pid) + pass_albedo.read(pid));
      };
    };
    k.function()->set_name("nrc_eval_queries_and_accum_coop");
    out.eval_queries_k = std::make_unique<NrcCoopNetworkKernels::EvalQueriesCoopShader>(
        device.compile(k, make_opt("nrc_eval_queries_and_accum_coop")));
  }
}

} // namespace psycles::luisa_backend::detail::nrc
