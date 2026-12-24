#pragma once

#include "nrc_network_coop.h"

namespace psycles::luisa_backend::detail::nrc {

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

// One instance per recording session. No scene, camera or traversal ownership.
class NrcPass {
public:
  NrcRecords records;

  void initialize(Device &dev, const BidirLightMeta &light_meta, std::uint32_t hash_log2,
                  std::uint32_t mode, bool enable_cache) {
    _hash_log2 = std::clamp(hash_log2, 10u, 18u);
    _hash_table_size = 1u << _hash_log2;
    _hash_entry_count = kHashLevels * _hash_table_size;
    _hash_param_count = _hash_entry_count * kHashFeatures;
    _grid_params = make_grid_params(light_meta, _hash_log2);
    // Use hardware FP16 Tensor Core MLP via VK_NV_cooperative_vector when supported
    // (bit 0x200u in nrc_mode explicitly forces portable FP32 fallback for A/B profiling).
    _use_coop_vec = nrc_use_cooperative(mode, [&] {
      return nrc_device_supports_coop_vec_f16(dev);
    });
    if (_use_coop_vec) {
      compile_nrc_hash_adam_kernel(dev, enable_cache, _net_kernels.train_hash_adam_k);
      compile_nrc_coop_network_kernels(dev, enable_cache, _coop_kernels);
    } else {
      compile_nrc_network_kernels(dev, enable_cache, _net_kernels);
    }
  }

  [[nodiscard]] bool ready() const noexcept { return _train_step > 0u; }
  [[nodiscard]] bool uses_cooperative_vectors() const noexcept { return _use_coop_vec; }

  void prepare(Device &dev, Stream &stream, std::uint32_t pixel_count,
               std::uint32_t num_train_rays, std::uint32_t batch_size,
               bool reset, std::uint32_t seed) {
    reserve(dev, pixel_count, num_train_rays, batch_size);
    if (!_weights_initialized || reset) {
      reset_weights(stream, seed);
    }
  }

  void finalize_targets(Stream &stream, std::uint32_t num_train_rays, bool self_training) {
    const std::uint32_t enable_st = (self_training && _train_step > 0u) ? 1u : 0u;
    if (_use_coop_vec) {
      stream << (*_coop_kernels.finalize_train_k)(
                    records.train_chains, records.chain_metas, records.tail_queries,
                    records.train_samples, records.sample_counter,
                    _hash_weights_ema, _mlp_ema_f16,
                    _grid_params, num_train_rays, kMaxTrainSamples, enable_st)
                    .dispatch(round_block(num_train_rays));
    } else {
      stream << (*_net_kernels.finalize_train_k)(
                    records.train_chains, records.chain_metas, records.tail_queries,
                    records.train_samples, records.sample_counter,
                    _hash_weights_ema, _mlp_weights_ema,
                    _grid_params, num_train_rays, kMaxTrainSamples, enable_st)
                    .dispatch(round_block(num_train_rays));
    }
  }

  template<typename Stamp>
  void train_step(Stream &stream, std::uint32_t round_seed, std::uint32_t batch_size,
                  float lr, float ema_decay, bool enable_profile, Stamp &stamp,
                  double &prof_train_fwdbwd_ms, double &prof_train_mlp_adam_ms,
                  double &prof_train_hash_adam_ms) {
    const auto next_step = _train_step + 1u;
    const std::uint32_t batch_seed =
        host_pcg_hash32(round_seed ^ static_cast<std::uint32_t>(next_step * 0x27d4eb2du));

    const double ts0 = enable_profile ? stamp() : 0.0;
    if (_use_coop_vec) {
      stream << (*_coop_kernels.train_fwd_bwd_k)(
                    records.train_samples, records.sample_counter,
                    _hash_weights, _mlp_train_f16, _mlp_train_t_f16,
                    _mlp_grad_bb, _hash_grad,
                    _grid_params, batch_size, batch_seed)
                    .dispatch(round_block(batch_size));
    } else {
      stream << (*_net_kernels.train_fwd_bwd_k)(
                    records.train_samples, records.sample_counter,
                    _hash_weights, _mlp_weights, _hash_grad,
                    _act_x, _act_h0, _act_h1, _act_h2,
                    _del_0, _del_1, _del_2, _del_3,
                    _grid_params, batch_size, batch_seed)
                    .dispatch(round_block(batch_size));
    }
    const double ts1 = enable_profile ? stamp() : 0.0;
    if (enable_profile) prof_train_fwdbwd_ms += ts1 - ts0;

    const auto mlp_adam =
        make_adam_params(next_step, lr, ema_decay, 1.0e-8f, 1.0e-6f);
    if (_use_coop_vec) {
      stream << (*_coop_kernels.train_mlp_adam_k)(
                    _mlp_weights, _mlp_weights_ema, _mlp_m, _mlp_v,
                    _mlp_grad_bb, _mlp_train_f16, _mlp_train_t_f16, _mlp_ema_f16,
                    records.sample_counter, mlp_adam, batch_size)
                    .dispatch(round_block(kMlpParamCount));
    } else {
      stream << (*_net_kernels.train_mlp_grad_splitk_k)(
                    _mlp_grad_partial,
                    _act_x, _act_h0, _act_h1, _act_h2,
                    _del_0, _del_1, _del_2, _del_3,
                    records.sample_counter, batch_size)
                    .dispatch(kMlpGradSplitK * kMlpParamStride);
      stream << (*_net_kernels.train_mlp_adam_reduce_k)(
                    _mlp_weights, _mlp_weights_ema, _mlp_m, _mlp_v,
                    _mlp_grad_partial, records.sample_counter, mlp_adam, batch_size)
                    .dispatch(round_block(kMlpParamCount));
    }
    const double ts2 = enable_profile ? stamp() : 0.0;
    if (enable_profile) prof_train_mlp_adam_ms += ts2 - ts1;

    const auto hash_adam =
        make_adam_params(next_step, lr, ema_decay, 1.0e-10f, 0.0f);
    stream << (*_net_kernels.train_hash_adam_k)(
                  _hash_weights, _hash_weights_ema, _hash_m, _hash_v, _hash_grad,
                  records.sample_counter, hash_adam, _hash_entry_count, batch_size)
                  .dispatch(round_block(_hash_entry_count));
    // Publish this version only after both MLP and hash EMA updates have
    // been enqueued. Readers run on the same ordered stream.
    _train_step = next_step;
    const double ts3 = enable_profile ? stamp() : 0.0;
    if (enable_profile) prof_train_hash_adam_ms += ts3 - ts2;
  }

  void evaluate(Stream &stream, BufferView<luisa::float4> combined,
                BufferView<luisa::float4> normal_view, BufferView<luisa::float4> albedo_view,
                BufferView<luisa::uint> sample_count, std::uint32_t pixel_count,
                std::uint32_t write_aux) {
    if (_use_coop_vec) {
      stream << (*_coop_kernels.eval_queries_k)(
                    records.render_queries, records.pass_rad, records.pass_normal, records.pass_albedo,
                    _hash_weights_ema, _mlp_ema_f16,
                    combined, normal_view, albedo_view, sample_count,
                    _grid_params, pixel_count, write_aux)
                    .dispatch(round_block(pixel_count));
    } else {
      stream << (*_net_kernels.eval_queries_k)(
                    records.render_queries, records.pass_rad, records.pass_normal, records.pass_albedo,
                    _hash_weights_ema, _mlp_weights_ema,
                    combined, normal_view, albedo_view, sample_count,
                    _grid_params, pixel_count, write_aux)
                    .dispatch(round_block(pixel_count));
    }
  }

private:
  static std::uint32_t round_block(std::uint32_t n) noexcept {
    return ((std::max(n, 1u) + kNrcBlockSize - 1u) / kNrcBlockSize) * kNrcBlockSize;
  }

  void reserve(Device &dev, std::uint32_t pixel_count,
               std::uint32_t num_train_rays, std::uint32_t batch_size) {
    if (!records.sample_counter) {
      records.sample_counter = dev.create_buffer<luisa::uint>(1u);
    }

    // Network parameter buffers (allocated once per runner).
    if (!_hash_weights || _hash_weights.size() != _hash_entry_count) {
      _hash_weights = dev.create_buffer<luisa::float2>(_hash_entry_count);
      _hash_weights_ema = dev.create_buffer<luisa::half2>(_hash_entry_count);
      _hash_m = dev.create_buffer<luisa::float2>(_hash_entry_count);
      _hash_v = dev.create_buffer<luisa::float2>(_hash_entry_count);
      _hash_grad = dev.create_buffer<float>(_hash_param_count);
      _weights_initialized = false;
    }
    if (!_mlp_weights) {
      _mlp_weights = dev.create_buffer<float>(kMlpParamCount);
      _mlp_weights_ema = dev.create_buffer<float>(kMlpParamCount);
      _mlp_m = dev.create_buffer<float>(kMlpParamCount);
      _mlp_v = dev.create_buffer<float>(kMlpParamCount);
      if (_use_coop_vec) {
        _mlp_train_f16 = dev.create_byte_buffer(kCoopF16TotalBytes);
        _mlp_train_t_f16 = dev.create_byte_buffer(kCoopF16TTotalBytes);
        _mlp_ema_f16 = dev.create_byte_buffer(kCoopF16TotalBytes);
        _mlp_grad_bb = dev.create_byte_buffer(kCoopGradTotalBytes);
      } else {
        _mlp_grad_partial = dev.create_buffer<float>(kMlpGradSplitK * kMlpParamCount);
      }
      _weights_initialized = false;
    }
    if (!records.train_samples) {
      records.train_samples = dev.create_buffer<NrcTrainSampleGpu>(kMaxTrainSamples);
    }

    // Per-pass render pixel buffers.
    if (_alloc_pixels < pixel_count) {
      _alloc_pixels = pixel_count;
      records.render_queries = dev.create_buffer<NrcQueryRecordGpu>(pixel_count);
      records.pass_rad = dev.create_buffer<luisa::float4>(pixel_count);
      records.pass_normal = dev.create_buffer<luisa::float4>(pixel_count);
      records.pass_albedo = dev.create_buffer<luisa::float4>(pixel_count);
    }

    // Per-pass training ray chain buffers.
    if (_alloc_train_rays < num_train_rays) {
      _alloc_train_rays = num_train_rays;
      records.train_chains = dev.create_buffer<NrcTrainVertexGpu>(num_train_rays * kMaxChainVerts);
      records.chain_metas = dev.create_buffer<NrcTrainChainMetaGpu>(num_train_rays);
      records.tail_queries = dev.create_buffer<NrcQueryRecordGpu>(num_train_rays);
    }

    // Mini-batch activation & delta scratch buffers (not needed on CoopVector path!).
    if (!_use_coop_vec && _alloc_batch_size < batch_size) {
      _alloc_batch_size = batch_size;
      _act_x = dev.create_buffer<float>(batch_size * kInputDim);
      _act_h0 = dev.create_buffer<float>(batch_size * kHiddenDim);
      _act_h1 = dev.create_buffer<float>(batch_size * kHiddenDim);
      _act_h2 = dev.create_buffer<float>(batch_size * kHiddenDim);
      _del_0 = dev.create_buffer<float>(batch_size * kHiddenDim);
      _del_1 = dev.create_buffer<float>(batch_size * kHiddenDim);
      _del_2 = dev.create_buffer<float>(batch_size * kHiddenDim);
      _del_3 = dev.create_buffer<float>(batch_size * kOutputDim);
    }
  }

  void reset_weights(Stream &stream, std::uint32_t seed) {
    std::vector<float> hash_init_f;
    std::vector<float> mlp_init;
    init_nrc_weights_host(hash_init_f, mlp_init, _hash_table_size, seed);

    std::vector<luisa::float2> hash_init_f2(_hash_entry_count);
    std::vector<luisa::half2> hash_init_h2(_hash_entry_count);
    for (std::uint32_t i = 0u; i < _hash_entry_count; ++i) {
      const float a = hash_init_f[i * 2u + 0u];
      const float b = hash_init_f[i * 2u + 1u];
      hash_init_f2[i] = luisa::make_float2(a, b);
      hash_init_h2[i] = luisa::make_half2(static_cast<luisa::half>(a),
                                          static_cast<luisa::half>(b));
    }

    std::vector<luisa::float2> hash_zeros_f2(_hash_entry_count, luisa::make_float2(0.0f));
    std::vector<float> hash_grad_zeros(_hash_param_count, 0.0f);
    std::vector<float> mlp_zeros(kMlpParamCount, 0.0f);

    stream << _hash_weights.copy_from(hash_init_f2.data())
           << _hash_weights_ema.copy_from(hash_init_h2.data())
           << _hash_m.copy_from(hash_zeros_f2.data())
           << _hash_v.copy_from(hash_zeros_f2.data())
           << _hash_grad.copy_from(hash_grad_zeros.data())
           << _mlp_weights.copy_from(mlp_init.data())
           << _mlp_weights_ema.copy_from(mlp_init.data())
           << _mlp_m.copy_from(mlp_zeros.data())
           << _mlp_v.copy_from(mlp_zeros.data());

    if (_use_coop_vec) {
      std::vector<std::uint8_t> f16_fwd;
      std::vector<std::uint8_t> f16_trans;
      pack_mlp_weights_coop_host(mlp_init, f16_fwd, f16_trans);
      std::vector<std::uint8_t> grad_zeros(kCoopGradTotalBytes, 0u);
      stream << _mlp_train_f16.copy_from(f16_fwd.data())
             << _mlp_ema_f16.copy_from(f16_fwd.data())
             << _mlp_train_t_f16.copy_from(f16_trans.data())
             << _mlp_grad_bb.copy_from(grad_zeros.data())
             << synchronize();
    } else {
      stream << synchronize();
    }

    _train_step = 0u;
    _weights_initialized = true;
  }

  std::uint32_t _hash_log2{15u};
  std::uint32_t _hash_table_size{32768u};
  std::uint32_t _hash_entry_count{0u};
  std::uint32_t _hash_param_count{0u};
  NrcGridParamsGpu _grid_params{};

  bool _use_coop_vec{false};
  bool _weights_initialized{false};
  std::uint64_t _train_step{0u};

  std::uint32_t _alloc_pixels{0u};
  std::uint32_t _alloc_train_rays{0u};
  std::uint32_t _alloc_batch_size{0u};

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

  NrcNetworkKernels _net_kernels;
  NrcCoopNetworkKernels _coop_kernels;
};

} // namespace psycles::luisa_backend::detail::nrc
