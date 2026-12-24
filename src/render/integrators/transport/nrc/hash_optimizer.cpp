// SPDX-License-Identifier: Apache-2.0
#include "kernels.h"

namespace psycles::render::detail::nrc {

void compile_nrc_hash_adam_kernel(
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

} // namespace psycles::render::detail::nrc
