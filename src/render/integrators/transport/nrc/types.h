#pragma once

#include "../../../samplers/pcg.h"
#include "../bidir/common.h"
#include "../bidir/light.h"
#include "../bidir/surface.h"

#include <psycles/render/shaders/closures/closure.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace psycles::render::detail::nrc {

using namespace luisa::compute;
using namespace psycles::render::detail::bidir;
using luisa::compute::isinf;
using luisa::compute::isnan;

// ---------------------------------------------------------------------------
// Network & Multi-Resolution Hash Grid Architecture Constants
// ---------------------------------------------------------------------------
// Multi-Resolution Hash Grid (Instant-NGP, Muller et al. SIGGRAPH 2022):
//   L = 12 levels, F = 2 features/level -> 24 spatial hash features
//   Auxiliary shading features:
//     8  : degree 1+2 SH of outgoing view direction wo
//     3  : shading normal ns
//     4  : 4-bin OneBlob encoding of 1 - exp(-roughness)
//     3  : diffuse reflectance rho_d
//     3  : specular reflectance rho_s
//     3  : normalized position 2*p - 1 in [-1, 1]^3
//   Total input dim = 24 + 24 = 48.
// MLP: 48 -> 64 (ReLU) -> 64 (ReLU) -> 64 (ReLU) -> 3 (Linear + reflectance fac)
inline constexpr std::uint32_t kHashLevels = 12u;
inline constexpr std::uint32_t kHashFeatures = 2u;
inline constexpr std::uint32_t kHashOutDim = kHashLevels * kHashFeatures; // 24
inline constexpr std::uint32_t kAuxDim = 24u;
inline constexpr std::uint32_t kInputDim = kHashOutDim + kAuxDim;       // 48
inline constexpr std::uint32_t kHiddenDim = 64u;
inline constexpr std::uint32_t kOutputDim = 3u;
inline constexpr std::uint32_t kInputDim4 = kInputDim / 4u;           // 12
inline constexpr std::uint32_t kHiddenDim4 = kHiddenDim / 4u;         // 16

inline constexpr float kHashMinRes = 16.0f;
inline constexpr float kHashMaxRes = 2048.0f;

// Split-K factor for parallel MLP weight gradient reduction (saturates all GPU SMs).
inline constexpr std::uint32_t kMlpGradSplitK = 16u;

// Cooperative Vector (VK_NV_cooperative_vector FP16 Tensor Core) padded output & layout.
// Output layer is padded from 3 to 16 (multiple of 16 required by hardware Tensor Core ops);
// channels 3..15 remain identically zero.
inline constexpr std::uint32_t kOutputDimPad = 16u;
inline constexpr float kCoopLossScale = 64.0f;
inline constexpr float kCoopInvLossScale = 1.0f / kCoopLossScale;

// Byte offsets inside packed FP16 forward weight+bias ByteBuffers (all 32-byte aligned).
inline constexpr std::uint32_t kCoopF16OffW0 = 0u;
inline constexpr std::uint32_t kCoopF16OffB0 = kCoopF16OffW0 + kHiddenDim * kInputDim * 2u;    // 6144
inline constexpr std::uint32_t kCoopF16OffW1 = kCoopF16OffB0 + kHiddenDim * 2u;                // 6272
inline constexpr std::uint32_t kCoopF16OffB1 = kCoopF16OffW1 + kHiddenDim * kHiddenDim * 2u;   // 14464
inline constexpr std::uint32_t kCoopF16OffW2 = kCoopF16OffB1 + kHiddenDim * 2u;                // 14592
inline constexpr std::uint32_t kCoopF16OffB2 = kCoopF16OffW2 + kHiddenDim * kHiddenDim * 2u;   // 22784
inline constexpr std::uint32_t kCoopF16OffW3 = kCoopF16OffB2 + kHiddenDim * 2u;                // 22912
inline constexpr std::uint32_t kCoopF16OffB3 = kCoopF16OffW3 + kOutputDimPad * kHiddenDim * 2u;// 24960
inline constexpr std::uint32_t kCoopF16TotalBytes = kCoopF16OffB3 + kOutputDimPad * 2u;        // 24992

// Byte offsets inside pre-transposed FP16 backward weight ByteBuffer (all 256-byte aligned).
inline constexpr std::uint32_t kCoopF16TOffW0 = 0u;
inline constexpr std::uint32_t kCoopF16TOffW1 = kCoopF16TOffW0 + kInputDim * kHiddenDim * 2u;     // 6144
inline constexpr std::uint32_t kCoopF16TOffW2 = kCoopF16TOffW1 + kHiddenDim * kHiddenDim * 2u;    // 14336
inline constexpr std::uint32_t kCoopF16TOffW3 = kCoopF16TOffW2 + kHiddenDim * kHiddenDim * 2u;    // 22528
inline constexpr std::uint32_t kCoopF16TTotalBytes = kCoopF16TOffW3 + kHiddenDim * kOutputDimPad * 2u; // 24576

// Byte offsets inside FP32 gradient accumulator ByteBuffer (all 64-byte aligned).
inline constexpr std::uint32_t kCoopGradOffW0 = 0u;
inline constexpr std::uint32_t kCoopGradOffB0 = kCoopGradOffW0 + kHiddenDim * kInputDim * 4u;     // 12288
inline constexpr std::uint32_t kCoopGradOffW1 = kCoopGradOffB0 + kHiddenDim * 4u;                 // 12544
inline constexpr std::uint32_t kCoopGradOffB1 = kCoopGradOffW1 + kHiddenDim * kHiddenDim * 4u;    // 28928
inline constexpr std::uint32_t kCoopGradOffW2 = kCoopGradOffB1 + kHiddenDim * 4u;                 // 29184
inline constexpr std::uint32_t kCoopGradOffB2 = kCoopGradOffW2 + kHiddenDim * kHiddenDim * 4u;    // 45568
inline constexpr std::uint32_t kCoopGradOffW3 = kCoopGradOffB2 + kHiddenDim * 4u;                 // 45824
inline constexpr std::uint32_t kCoopGradOffB3 = kCoopGradOffW3 + kOutputDimPad * kHiddenDim * 4u; // 49920
inline constexpr std::uint32_t kCoopGradTotalBytes = kCoopGradOffB3 + kOutputDimPad * 4u;         // 49984

// Exact flat offsets inside the MLP parameter buffer (row-major W[out * in_dim + in]).
inline constexpr std::uint32_t kW0Size = kHiddenDim * kInputDim;  // 3072
inline constexpr std::uint32_t kB0Size = kHiddenDim;              // 64
inline constexpr std::uint32_t kW1Size = kHiddenDim * kHiddenDim; // 4096
inline constexpr std::uint32_t kB1Size = kHiddenDim;              // 64
inline constexpr std::uint32_t kW2Size = kHiddenDim * kHiddenDim; // 4096
inline constexpr std::uint32_t kB2Size = kHiddenDim;              // 64
inline constexpr std::uint32_t kW3Size = kOutputDim * kHiddenDim; // 192
inline constexpr std::uint32_t kB3Size = kOutputDim;              // 3

inline constexpr std::uint32_t kOffW0 = 0u;
inline constexpr std::uint32_t kOffB0 = kOffW0 + kW0Size; // 3072
inline constexpr std::uint32_t kOffW1 = kOffB0 + kB0Size; // 3136
inline constexpr std::uint32_t kOffB1 = kOffW1 + kW1Size; // 7232
inline constexpr std::uint32_t kOffW2 = kOffB1 + kB1Size; // 7296
inline constexpr std::uint32_t kOffB2 = kOffW2 + kW2Size; // 11392
inline constexpr std::uint32_t kOffW3 = kOffB2 + kB2Size; // 11456
inline constexpr std::uint32_t kOffB3 = kOffW3 + kW3Size; // 11648
inline constexpr std::uint32_t kMlpParamCount = kOffB3 + kB3Size; // 11651

// Maximum vertices recorded along a single training path suffix chain.
inline constexpr std::uint32_t kMaxChainVerts = 5u;
// Maximum number of training samples stored per pass.
inline constexpr std::uint32_t kMaxTrainSamples = 32768u;
// Maximum number of training rays traced per pass.
inline constexpr std::uint32_t kMaxTrainRays = 8192u;
// Workgroup size for shared-memory MLP inference/training kernels.
inline constexpr std::uint32_t kNrcBlockSize = 128u;

// Padded per-slice stride (multiple of 128) for warp-aligned Split-K MLP gradient reduction.
inline constexpr std::uint32_t kMlpParamStride =
    ((kMlpParamCount + kNrcBlockSize - 1u) / kNrcBlockSize) * kNrcBlockSize;
// Shared memory capacity needed for the largest single layer (W1/W2 + b1/b2 = 4160 floats).
inline constexpr std::uint32_t kSharedLayerFloats = kW1Size + kB1Size;

// ---------------------------------------------------------------------------
// GPU Data Structures
// ---------------------------------------------------------------------------

struct NrcGridParamsGpu {
  luisa::float3 bbox_min{};
  luisa::uint hash_table_size{32768u};
  luisa::float3 inv_bbox_extent{1.0f, 1.0f, 1.0f};
  luisa::uint hash_table_mask{32767u};
};

// Compact 48-byte render-path cache query record (halves DRAM/L2 traffic vs 96B unpacked).
// Layout:
//   p_r   : (pos.x, pos.y, pos.z, roughness)
//   wo_n  : packed half2 octahedral (wo) + packed half2 octahedral (normal) + packed half2 (rho_d.xy) + packed half2 (rho_d.z, rho_s.x)
//   thp_s : (throughput.x, throughput.y, throughput.z, packed half2(rho_s.y, rho_s.z) | valid in sign/separate bit)
// Actually keep exact valid flag cleanly in 48 bytes using uint4 + two float4s:
//   p_r   (16B): float4(pos.xyz, roughness)
//   pack  (16B): uint4(pack_h2(oct_wo), pack_h2(oct_n), pack_h2(rho_d.xy), pack_h2(rho_d.z, valid ? 1 : -1))
//   thp_s (16B): float4(throughput.xyz, 0) -- wait: we also need rho_s.xyz (3 halfs = 6 bytes).
// Pack into 64 bytes? Even better: pack rho_d + rho_s + oct_wo + oct_n + roughness + valid into 2x uint4 (32B) + float4(pos, thp_scale)...
// Keep full FP32 pos (12B) + full FP32 throughput (12B) + 24B packed halfs = EXACTLY 48 BYTES:
//   p_wo  (16B): float4(pos.x, pos.y, pos.z, as<float>(pack_h2(oct_wo)))
//   thp_n (16B): float4(thp.x, thp.y, thp.z, as<float>(pack_h2(oct_n)))
//   mat   (16B): uint4(pack_h2(rho_d.xy), pack_h2(rho_d.z, roughness), pack_h2(rho_s.xy), pack_h2(rho_s.z, valid_f))
struct NrcQueryRecordGpu {
  luisa::float4 p_wo{};
  luisa::float4 thp_n{};
  luisa::uint4 mat{};
};

// Per-vertex record stored along a training path for backward suffix accumulation.
struct NrcTrainVertexGpu {
  luisa::float3 pos{};
  float roughness{1.0f};
  luisa::float3 wo{};
  luisa::uint valid{0u};
  luisa::float3 normal{};
  float pad0{0.0f};
  luisa::float3 diffuse_albedo{};
  float pad1{0.0f};
  luisa::float3 specular_albedo{};
  float pad2{0.0f};
  luisa::float3 direct_rad{}; // Local NEE scattered radiance at this vertex
  float pad3{0.0f};
  luisa::float3 edge_emit{};  // Throughput-weighted emission before next rough vertex
  float pad4{0.0f};
  luisa::float3 edge_beta{};  // BSDF throughput from this vertex to next rough vertex
  float pad5{0.0f};
};

// Finalized training sample (input features + accumulated scattered radiance target).
struct NrcTrainSampleGpu {
  luisa::float3 pos{};
  float roughness{1.0f};
  luisa::float3 wo{};
  float pad0{0.0f};
  luisa::float3 normal{};
  float pad1{0.0f};
  luisa::float3 diffuse_albedo{};
  float pad2{0.0f};
  luisa::float3 specular_albedo{};
  float pad3{0.0f};
  luisa::float3 target_rad{};
  float pad4{0.0f};
};

// Per-ray metadata for training suffix chains (vertex count + optional self-training tail).
struct NrcTrainChainMetaGpu {
  luisa::uint vert_count{0u};
  luisa::uint has_tail_query{0u};
  luisa::uint pad0{0u};
  luisa::uint pad1{0u};
};

struct NrcAdamParamsGpu {
  float lr{1.0e-2f};
  float beta1{0.9f};
  float beta2{0.99f};
  float eps{1.0e-8f};
  float inv_one_minus_beta1_t{1.0f};
  float inv_one_minus_beta2_t{1.0f};
  float ema_alpha{0.0f};
  float weight_decay{1.0e-6f};
};

struct NrcSurfaceFeatures {
  luisa::float3 diffuse_albedo{};
  luisa::float3 specular_albedo{};
  luisa::float3 bssrdf_albedo{};
  float roughness{1.0f};
  bool is_delta_only{false};
  bool has_bsdf{false};
  bool has_bssrdf{false};
};

} // namespace psycles::render::detail::nrc

LUISA_STRUCT(psycles::render::detail::nrc::NrcGridParamsGpu,
             bbox_min, hash_table_size, inv_bbox_extent, hash_table_mask){};

LUISA_STRUCT(psycles::render::detail::nrc::NrcQueryRecordGpu,
             p_wo, thp_n, mat){};

LUISA_STRUCT(psycles::render::detail::nrc::NrcTrainVertexGpu,
             pos, roughness, wo, valid, normal, pad0,
             diffuse_albedo, pad1, specular_albedo, pad2,
             direct_rad, pad3, edge_emit, pad4, edge_beta, pad5){};

LUISA_STRUCT(psycles::render::detail::nrc::NrcTrainSampleGpu,
             pos, roughness, wo, pad0, normal, pad1,
             diffuse_albedo, pad2, specular_albedo, pad3,
             target_rad, pad4){};

LUISA_STRUCT(psycles::render::detail::nrc::NrcTrainChainMetaGpu,
             vert_count, has_tail_query, pad0, pad1){};

LUISA_STRUCT(psycles::render::detail::nrc::NrcAdamParamsGpu,
             lr, beta1, beta2, eps,
             inv_one_minus_beta1_t, inv_one_minus_beta2_t,
             ema_alpha, weight_decay){};

LUISA_STRUCT(psycles::render::detail::nrc::NrcSurfaceFeatures,
             diffuse_albedo, specular_albedo, bssrdf_albedo, roughness,
             is_delta_only, has_bsdf, has_bssrdf){};

namespace psycles::render::detail::nrc {

// Build normalized scene bounding box for Multi-Res HashGrid encoding.
[[nodiscard]] inline NrcGridParamsGpu make_grid_params(
    const BidirLightMeta &meta,
    std::uint32_t hash_table_log2) noexcept {
  const std::uint32_t log2_clamped = std::clamp(hash_table_log2, 10u, 18u);
  const std::uint32_t table_size = 1u << log2_clamped;
  // Pad scene radius by 1.25x so animated objects stay within [0, 1]^3.
  const float half_ext = std::max(meta.scene_radius * 1.25f, 1.0f);
  const float inv_ext = 1.0f / (2.0f * half_ext);
  return NrcGridParamsGpu{
      .bbox_min = luisa::make_float3(meta.scene_center.x - half_ext,
                                     meta.scene_center.y - half_ext,
                                     meta.scene_center.z - half_ext),
      .hash_table_size = table_size,
      .inv_bbox_extent = luisa::make_float3(inv_ext, inv_ext, inv_ext),
      .hash_table_mask = table_size - 1u};
}

// Host-side deterministic initialization of HashGrid and MLP weights.
// HashGrid: U(-1e-4, 1e-4) (Instant-NGP standard).
// MLP hidden layers: Xavier/He uniform U(-sqrt(6 / fan_in), +sqrt(6 / fan_in)); output small.
inline void init_nrc_weights_host(std::vector<float> &hash_w,
                                  std::vector<float> &mlp_w,
                                  std::uint32_t hash_table_size,
                                  std::uint32_t seed) {
  const std::size_t hash_count =
      static_cast<std::size_t>(kHashLevels) * hash_table_size * kHashFeatures;
  hash_w.resize(hash_count);
  mlp_w.assign(kMlpParamCount, 0.0f);

  std::uint32_t state = seed ^ 0x51a7b3c9u;
  auto next_unif = [&]() noexcept -> float {
    state = samplers::pcg::hash(state + 0x9e3779b9u);
    return (static_cast<float>(state & 0x00ffffffu) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
  };

  for (std::size_t i = 0u; i < hash_count; ++i) {
    hash_w[i] = next_unif() * 1.0e-4f;
  }

  auto init_layer = [&](std::uint32_t offset, std::uint32_t fan_in,
                        std::uint32_t fan_out, float gain) {
    const float limit = gain * std::sqrt(6.0f / static_cast<float>(fan_in + fan_out));
    const std::uint32_t count = fan_in * fan_out;
    for (std::uint32_t i = 0u; i < count; ++i) {
      mlp_w[offset + i] = next_unif() * limit;
    }
  };

  init_layer(kOffW0, kInputDim, kHiddenDim, 1.41421356f);
  init_layer(kOffW1, kHiddenDim, kHiddenDim, 1.41421356f);
  init_layer(kOffW2, kHiddenDim, kHiddenDim, 1.41421356f);
  init_layer(kOffW3, kHiddenDim, kOutputDim, 0.25f);
  // Small positive output bias so initial Relative L2 denominator is well-conditioned.
  mlp_w[kOffB3 + 0u] = 0.05f;
  mlp_w[kOffB3 + 1u] = 0.05f;
  mlp_w[kOffB3 + 2u] = 0.05f;
}

// Compute Adam + EMA schedule parameters for 1-based step index.
[[nodiscard]] inline NrcAdamParamsGpu make_adam_params(
    std::uint64_t step,
    float lr,
    float ema_decay,
    float eps,
    float weight_decay) noexcept {
  constexpr double kB1 = 0.9;
  constexpr double kB2 = 0.99;
  const double t = static_cast<double>(std::max<std::uint64_t>(step, 1u));
  const double b1t = std::pow(kB1, t);
  const double b2t = std::pow(kB2, t);
  // Warmup EMA schedule so inference weights track rapidly on early steps (1-20).
  const double warmup_ema = (t - 1.0) / (t + 9.0);
  const float eff_ema = static_cast<float>(std::min<double>(ema_decay, warmup_ema));
  return NrcAdamParamsGpu{
      .lr = lr,
      .beta1 = static_cast<float>(kB1),
      .beta2 = static_cast<float>(kB2),
      .eps = eps,
      .inv_one_minus_beta1_t = static_cast<float>(1.0 / std::max(1.0 - b1t, 1.0e-12)),
      .inv_one_minus_beta2_t = static_cast<float>(1.0 / std::max(1.0 - b2t, 1.0e-12)),
      .ema_alpha = eff_ema,
      .weight_decay = weight_decay};
}

// Extract diffuse/specular reflectance and effective roughness from a Cycles SVM ClosurePool.
template<bool NeedRoughness = true>
[[nodiscard]] inline Var<NrcSurfaceFeatures> nrc_extract_surface_features(
    const shaders::ClosurePool &pool) noexcept {
  namespace cc = shaders::closure;
  Var<NrcSurfaceFeatures> out{};
  out.diffuse_albedo = make_float3(0.0f);
  out.specular_albedo = make_float3(0.0f);
  out.bssrdf_albedo = make_float3(0.0f);
  out.roughness = 1.0f;
  out.is_delta_only = true;
  out.has_bsdf = false;
  out.has_bssrdf = false;

  Float rough_num = 0.0f;
  Float rough_den = 0.0f;
  Bool has_rough_lobe = false;

  UInt i = 0u;
  $while(i < pool.count()) {
    const auto c = pool.common(i);
    $if(cc::is_bsdf(c.type) & (c.sample_weight > 0.0f)) {
      out.has_bsdf = true;
      const Float3 w = max(c.weight, make_float3(0.0f));
      const Float sw = max(c.sample_weight, 1.0e-6f);
      const Bool is_diff_like =
          cc::is_bsdf_diffuse(c.type) |
          (c.type == cc::type_sheen) |
          (c.type == cc::type_ashikhmin_velvet) |
          (c.type == cc::type_diffuse_toon) |
          (c.type == cc::type_glossy_toon);
      $if(is_diff_like) {
        out.diffuse_albedo += w;
        if constexpr (NeedRoughness) {
          rough_num += sw * 1.0f;
          rough_den += sw;
        }
        has_rough_lobe = true;
      }
      $elif((c.type == cc::type_transparent) |
            (c.type == cc::type_thin_glass_transmission) |
            (c.type == cc::type_ray_portal)) {
        out.specular_albedo += w;
      }
      $elif(cc::is_reflection_microfacet(c.type) |
            cc::is_refraction_microfacet(c.type) |
            cc::is_glass_microfacet(c.type) |
            (c.type == cc::type_ashikhmin_shirley)) {
        out.specular_albedo += w;
        const auto m = pool.microfacet_param(i);
        const Float a_prod = max(m.alpha_x * m.alpha_y, 0.0f);
        if constexpr (NeedRoughness) {
          const Float r = clamp(sqrt(sqrt(a_prod)), 0.0f, 1.0f);
          rough_num += sw * r;
          rough_den += sw;
        }
        $if((a_prod > cc::microfacet_singular_alpha_product) & (min(m.alpha_x, m.alpha_y) >= 0.01f)) {
          has_rough_lobe = true;
        };
      }
      $elif(c.type == cc::type_scattering_subsurface) {
        out.has_bssrdf = true;
        out.bssrdf_albedo += w;
        out.specular_albedo += w;
      }
      $else {
        out.specular_albedo += w;
        if constexpr (NeedRoughness) {
          rough_num += sw * 0.5f;
          rough_den += sw;
        }
        has_rough_lobe = true;
      };
    }
    $elif(cc::is_bssrdf(c.type) & (c.sample_weight > 0.0f)) {
      out.has_bssrdf = true;
      out.bssrdf_albedo += max(c.weight, make_float3(0.0f));
    };
    i += 1u;
  };

  out.diffuse_albedo = clamp(out.diffuse_albedo, make_float3(0.0f), make_float3(2.0f));
  out.specular_albedo = clamp(out.specular_albedo, make_float3(0.0f), make_float3(2.0f));
  out.bssrdf_albedo = clamp(out.bssrdf_albedo, make_float3(0.0f), make_float3(2.0f));
  if constexpr (NeedRoughness) {
    out.roughness = select(0.0f, clamp(rough_num / max(rough_den, 1.0e-6f), 0.0f, 1.0f),
                           rough_den > 0.0f);
  }
  out.is_delta_only = !has_rough_lobe;
  return out;
}

// ---------------------------------------------------------------------------
// Compact 48-Byte Query Packing Helpers (Octahedral Unit Vectors + Half2)
// ---------------------------------------------------------------------------

[[nodiscard]] inline Float2 nrc_oct_encode(Float3 n) noexcept {
  const Float inv_l1 = 1.0f / max(abs(n.x) + abs(n.y) + abs(n.z), 1.0e-8f);
  Float2 p = n.xy() * inv_l1;
  $if(n.z < 0.0f) {
    const Float2 s = make_float2(select(-1.0f, 1.0f, p.x >= 0.0f),
                                 select(-1.0f, 1.0f, p.y >= 0.0f));
    p = (make_float2(1.0f) - abs(p.yx())) * s;
  };
  return p;
}

[[nodiscard]] inline Float3 nrc_oct_decode(Float2 e) noexcept {
  Float3 v = make_float3(e.x, e.y, 1.0f - abs(e.x) - abs(e.y));
  $if(v.z < 0.0f) {
    const Float2 s = make_float2(select(-1.0f, 1.0f, v.x >= 0.0f),
                                 select(-1.0f, 1.0f, v.y >= 0.0f));
    const Float2 f = (make_float2(1.0f) - abs(v.yx())) * s;
    v = make_float3(f.x, f.y, v.z);
  };
  return normalize(v);
}

[[nodiscard]] inline UInt nrc_pack_h2(Float a, Float b) noexcept {
  return as<luisa::uint>(make_half2(cast<luisa::half>(a), cast<luisa::half>(b)));
}

[[nodiscard]] inline Float2 nrc_unpack_h2(UInt packed) noexcept {
  const auto h = as<luisa::half2>(packed);
  return make_float2(cast<float>(h.x), cast<float>(h.y));
}

[[nodiscard]] inline Var<NrcQueryRecordGpu> nrc_make_empty_query() noexcept {
  Var<NrcQueryRecordGpu> q{};
  q.p_wo = make_float4(0.0f);
  q.thp_n = make_float4(0.0f);
  q.mat = make_uint4(0u);
  return q;
}

[[nodiscard]] inline Var<NrcQueryRecordGpu> nrc_pack_query(
    Float3 pos, Float3 wo, Float3 normal, Float roughness,
    Float3 diff_alb, Float3 spec_alb, Float3 throughput) noexcept {
  Var<NrcQueryRecordGpu> q{};
  const Float2 o_wo = nrc_oct_encode(wo);
  const Float2 o_n = nrc_oct_encode(normal);
  q.p_wo = make_float4(pos, as<float>(nrc_pack_h2(o_wo.x, o_wo.y)));
  q.thp_n = make_float4(throughput, as<float>(nrc_pack_h2(o_n.x, o_n.y)));
  q.mat = make_uint4(
      nrc_pack_h2(diff_alb.x, diff_alb.y),
      nrc_pack_h2(diff_alb.z, roughness),
      nrc_pack_h2(spec_alb.x, spec_alb.y),
      nrc_pack_h2(spec_alb.z, 1.0f)); // 1.0f = valid query
  return q;
}

[[nodiscard]] inline Bool nrc_query_is_valid(const Var<NrcQueryRecordGpu> &q) noexcept {
  return q.mat.w != 0u;
}

inline void nrc_unpack_query(
    const Var<NrcQueryRecordGpu> &q,
    Float3 &pos, Float3 &wo, Float3 &normal, Float &roughness,
    Float3 &diff_alb, Float3 &spec_alb, Float3 &throughput) noexcept {
  pos = q.p_wo.xyz();
  wo = nrc_oct_decode(nrc_unpack_h2(as<luisa::uint>(q.p_wo.w)));
  throughput = q.thp_n.xyz();
  normal = nrc_oct_decode(nrc_unpack_h2(as<luisa::uint>(q.thp_n.w)));
  const Float2 d_xy = nrc_unpack_h2(q.mat.x);
  const Float2 d_zr = nrc_unpack_h2(q.mat.y);
  const Float2 s_xy = nrc_unpack_h2(q.mat.z);
  const Float2 s_zv = nrc_unpack_h2(q.mat.w);
  diff_alb = make_float3(d_xy.x, d_xy.y, d_zr.x);
  roughness = d_zr.y;
  spec_alb = make_float3(s_xy.x, s_xy.y, s_zv.x);
}

} // namespace psycles::render::detail::nrc
