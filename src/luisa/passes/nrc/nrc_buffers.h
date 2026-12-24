#pragma once

#include "nrc_network_coop.h"
#include <psycles/core/render_memory.h>

namespace psycles::luisa_backend::detail::nrc {

// Shape is shared by scene admission and the online pass. Only the
// scalar CPU has the small training budget used by standalone NRC.
struct NrcTrainingShape {
  std::uint32_t rays;
  std::uint32_t batch_size;
};

[[nodiscard]] inline NrcTrainingShape nrc_training_shape(
    std::uint32_t pixels, std::uint32_t requested_batch, bool scalar_cpu) noexcept {
  return {.rays = std::min(scalar_cpu ? 1024u : kMaxTrainRays, std::max(pixels, 256u)),
          .batch_size = std::clamp(requested_batch, 64u, scalar_cpu ? 1024u : 8192u)};
}

// Transport fills these records on the same stream. A query carries the
// throughput of the terminated prefix. Evaluate it exactly once.
struct NrcRecords {
  // Per-pass training buffers.
  Buffer<NrcTrainVertexGpu> train_chains;
  Buffer<NrcTrainChainMetaGpu> chain_metas;
  Buffer<NrcQueryRecordGpu> tail_queries;
  Buffer<NrcTrainSampleGpu> train_samples;
  Buffer<luisa::uint> sample_counter;

  // Per-pass rendering query & film scratch buffers.
  Buffer<NrcQueryRecordGpu> render_queries;
  Buffer<luisa::float4> pass_rad;
  Buffer<luisa::float4> pass_normal;
  Buffer<luisa::float4> pass_albedo;
};

struct NrcMeasure {
  core::RenderMemoryPlan &result;

  template<typename T>
  void operator()(const Buffer<T> &buffer, std::uint32_t count) const noexcept {
    result.request(buffer ? buffer.size_bytes() : 0u, std::uint64_t{count} * sizeof(T));
  }

  void operator()(const ByteBuffer &buffer, std::uint32_t bytes) const noexcept {
    result.request(buffer ? buffer.size_bytes() : 0u, bytes);
  }
};

struct NrcAllocate {
  Device &device;

  template<typename T>
  void operator()(Buffer<T> &buffer, std::uint32_t count) const {
    if (!buffer || buffer.size() < count) {
      buffer = device.create_buffer<T>(count);
    }
  }

  void operator()(ByteBuffer &buffer, std::uint32_t bytes) const {
    if (!buffer || buffer.size_bytes() < bytes) {
      buffer = device.create_byte_buffer(bytes);
    }
  }
};

// Empty buffer handles are enough to plan a cold start. The owner of a
// live allocation uses the same typed visits to measure growth and reserve.
class NrcBuffers {
public:
  NrcRecords records;

  NrcBuffers(std::uint32_t hash_log2, bool use_coop_vec) noexcept
      : _hash_table_size{1u << std::clamp(hash_log2, 10u, 18u)},
        _hash_entry_count{kHashLevels * _hash_table_size},
        _hash_param_count{_hash_entry_count * kHashFeatures},
        _use_coop_vec{use_coop_vec} {}

  [[nodiscard]] core::RenderMemoryPlan plan(std::uint32_t pixels, std::uint32_t rays,
                                    std::uint32_t batch) {
    core::RenderMemoryPlan result{};
    visit_storage(pixels, rays, batch, NrcMeasure{result});
    return result;
  }

protected:
  // Planning and allocation traverse the same buffer list. All counts are
  // element counts except the explicitly typed byte buffers.
  template<typename Request>
  void visit_storage(std::uint32_t pixel_count, std::uint32_t num_train_rays,
                     std::uint32_t batch_size, Request request) {
    request(records.sample_counter, 1u);
    request(_hash_weights, _hash_entry_count);
    request(_hash_weights_ema, _hash_entry_count);
    request(_hash_m, _hash_entry_count);
    request(_hash_v, _hash_entry_count);
    request(_hash_grad, _hash_param_count);
    request(_mlp_weights, kMlpParamCount);
    request(_mlp_weights_ema, kMlpParamCount);
    request(_mlp_m, kMlpParamCount);
    request(_mlp_v, kMlpParamCount);
    if (_use_coop_vec) {
      request(_mlp_train_f16, kCoopF16TotalBytes);
      request(_mlp_train_t_f16, kCoopF16TTotalBytes);
      request(_mlp_ema_f16, kCoopF16TotalBytes);
      request(_mlp_grad_bb, kCoopGradTotalBytes);
    } else {
      request(_mlp_grad_partial, kMlpGradSplitK * kMlpParamCount);
    }
    request(records.train_samples, kMaxTrainSamples);
    request(records.render_queries, pixel_count);
    request(records.pass_rad, pixel_count);
    request(records.pass_normal, pixel_count);
    request(records.pass_albedo, pixel_count);
    request(records.train_chains, num_train_rays * kMaxChainVerts);
    request(records.chain_metas, num_train_rays);
    request(records.tail_queries, num_train_rays);
    if (!_use_coop_vec) {
      request(_act_x, batch_size * kInputDim);
      request(_act_h0, batch_size * kHiddenDim);
      request(_act_h1, batch_size * kHiddenDim);
      request(_act_h2, batch_size * kHiddenDim);
      request(_del_0, batch_size * kHiddenDim);
      request(_del_1, batch_size * kHiddenDim);
      request(_del_2, batch_size * kHiddenDim);
      request(_del_3, batch_size * kOutputDim);
    }
  }

  const std::uint32_t _hash_table_size;
  const std::uint32_t _hash_entry_count;
  const std::uint32_t _hash_param_count;
  const bool _use_coop_vec;

  // Persistent neural network & optimizer buffers (preserved across animation frames).
  Buffer<luisa::float2> _hash_weights;
  Buffer<luisa::half2> _hash_weights_ema;
  Buffer<luisa::float2> _hash_m;
  Buffer<luisa::float2> _hash_v;
  Buffer<float> _hash_grad;

  Buffer<float> _mlp_weights;
  Buffer<float> _mlp_weights_ema;
  Buffer<float> _mlp_m;
  Buffer<float> _mlp_v;
  Buffer<float> _mlp_grad_partial;
  // Hardware Tensor Core FP16/FP32 ByteBuffers (used when _use_coop_vec == true).
  ByteBuffer _mlp_train_f16;
  ByteBuffer _mlp_train_t_f16;
  ByteBuffer _mlp_ema_f16;
  ByteBuffer _mlp_grad_bb;

  // Mini-batch activation & delta scratch buffers.
  Buffer<float> _act_x;
  Buffer<float> _act_h0;
  Buffer<float> _act_h1;
  Buffer<float> _act_h2;
  Buffer<float> _del_0;
  Buffer<float> _del_1;
  Buffer<float> _del_2;
  Buffer<float> _del_3;
};

} // namespace psycles::luisa_backend::detail::nrc
