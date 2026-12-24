#pragma once

#include "buffers.h"

namespace psycles::luisa_backend::detail::nrc {

[[nodiscard]] inline std::uint32_t nrc_round_block(std::uint32_t n) noexcept {
  return ((std::max(n, 1u) + kNrcBlockSize - 1u) / kNrcBlockSize) * kNrcBlockSize;
}

// Non-owning dispatch bindings. Both precisions consume identical records and
// film views. Only the model representation and compiled shader differ.
struct NrcInference {
  BufferView<NrcQueryRecordGpu> queries;
  BufferView<luisa::float4> prefix;
  BufferView<luisa::float4> normals;
  BufferView<luisa::float4> albedo;
  BufferView<luisa::half2> hash_ema;
  BufferView<luisa::float4> combined;
  BufferView<luisa::float4> film_normals;
  BufferView<luisa::float4> film_albedo;
  BufferView<luisa::uint> sample_count;
  NrcGridParamsGpu grid;
  std::uint32_t pixel_count;
  std::uint32_t write_aux;

  void enqueue(Stream &stream, const NrcNetworkKernels::EvalQueriesShader &shader,
               BufferView<float> model) const {
    dispatch(stream, shader, model);
  }

  void enqueue(Stream &stream, const NrcCoopNetworkKernels::EvalQueriesCoopShader &shader,
               ByteBufferView model) const {
    dispatch(stream, shader, model);
  }

private:
  template<typename Shader, typename Model>
  void dispatch(Stream &stream, const Shader &shader, Model model) const {
    stream << shader(queries, prefix, normals, albedo, hash_ema, model,
                     combined, film_normals, film_albedo, sample_count,
                     grid, pixel_count, write_aux)
                  .dispatch(nrc_round_block(pixel_count));
  }
};

// The device, model layout and precision are fixed for a recording session.
// Create a fresh pass to change them. Only per-dispatch scratch may grow.
class NrcPass : private NrcBuffers {
public:
  using NrcBuffers::plan;
  using NrcBuffers::records;

  NrcPass(Device &dev, const BidirLightMeta &light_meta, std::uint32_t hash_log2,
          std::uint32_t mode, bool enable_cache)
      : NrcBuffers{hash_log2, nrc_use_cooperative(mode, [&] {
          return nrc_device_supports_coop_vec_f16(dev);
        })},
        _device{dev},
        _grid_params{make_grid_params(light_meta, hash_log2)} {
    if (_use_coop_vec) {
      compile_nrc_hash_adam_kernel(dev, enable_cache, _net_kernels.train_hash_adam_k);
      compile_nrc_coop_network_kernels(dev, enable_cache, _coop_kernels);
    } else {
      compile_nrc_network_kernels(dev, enable_cache, _net_kernels);
    }
  }

  [[nodiscard]] std::uint64_t version() const noexcept { return _train_step; }
  [[nodiscard]] bool ready() const noexcept { return _train_step > 0u; }
  [[nodiscard]] bool uses_cooperative_vectors() const noexcept { return _use_coop_vec; }

  void prepare(Stream &stream, std::uint32_t pixel_count,
               std::uint32_t num_train_rays, std::uint32_t batch_size,
               bool reset, std::uint32_t seed) {
    reserve(pixel_count, num_train_rays, batch_size);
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
                    .dispatch(nrc_round_block(num_train_rays));
    } else {
      stream << (*_net_kernels.finalize_train_k)(
                    records.train_chains, records.chain_metas, records.tail_queries,
                    records.train_samples, records.sample_counter,
                    _hash_weights_ema, _mlp_weights_ema,
                    _grid_params, num_train_rays, kMaxTrainSamples, enable_st)
                    .dispatch(nrc_round_block(num_train_rays));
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
                    .dispatch(nrc_round_block(batch_size));
    } else {
      stream << (*_net_kernels.train_fwd_bwd_k)(
                    records.train_samples, records.sample_counter,
                    _hash_weights, _mlp_weights, _hash_grad,
                    _act_x, _act_h0, _act_h1, _act_h2,
                    _del_0, _del_1, _del_2, _del_3,
                    _grid_params, batch_size, batch_seed)
                    .dispatch(nrc_round_block(batch_size));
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
                    .dispatch(nrc_round_block(kMlpParamCount));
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
                    .dispatch(nrc_round_block(kMlpParamCount));
    }
    const double ts2 = enable_profile ? stamp() : 0.0;
    if (enable_profile) prof_train_mlp_adam_ms += ts2 - ts1;

    const auto hash_adam =
        make_adam_params(next_step, lr, ema_decay, 1.0e-10f, 0.0f);
    stream << (*_net_kernels.train_hash_adam_k)(
                  _hash_weights, _hash_weights_ema, _hash_m, _hash_v, _hash_grad,
                  records.sample_counter, hash_adam, _hash_entry_count, batch_size)
                  .dispatch(nrc_round_block(_hash_entry_count));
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
    const NrcInference inference{
        .queries = records.render_queries.view(),
        .prefix = records.pass_rad.view(),
        .normals = records.pass_normal.view(),
        .albedo = records.pass_albedo.view(),
        .hash_ema = _hash_weights_ema.view(),
        .combined = combined,
        .film_normals = normal_view,
        .film_albedo = albedo_view,
        .sample_count = sample_count,
        .grid = _grid_params,
        .pixel_count = pixel_count,
        .write_aux = write_aux};
    if (_use_coop_vec) {
      inference.enqueue(stream, *_coop_kernels.eval_queries_k, _mlp_ema_f16.view());
    } else {
      inference.enqueue(stream, *_net_kernels.eval_queries_k, _mlp_weights_ema.view());
    }
  }

private:
  void reserve(std::uint32_t pixel_count,
               std::uint32_t num_train_rays, std::uint32_t batch_size) {
    if (!_hash_weights || _hash_weights.size() != _hash_entry_count || !_mlp_weights) {
      _weights_initialized = false;
    }
    visit_storage(pixel_count, num_train_rays, batch_size, scheduler::ReserveBuffers{_device});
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

  Device &_device;
  const NrcGridParamsGpu _grid_params;
  bool _weights_initialized{false};
  std::uint64_t _train_step{0u};

  NrcNetworkKernels _net_kernels;
  NrcCoopNetworkKernels _coop_kernels;
};

} // namespace psycles::luisa_backend::detail::nrc
