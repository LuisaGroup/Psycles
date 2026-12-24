// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "types.h"

namespace psycles::render::detail::nrc {

// Both layouts optimize the FP32 parameters. The cooperative path also
// publishes packed and transposed half-precision views of this same update.
template<typename Publish>
inline void update_mlp_parameter(
    const BufferFloat &mlp_weights, const BufferFloat &mlp_m, const BufferFloat &mlp_v,
    const BufferFloat &mlp_ema, const Var<NrcAdamParamsGpu> &adam,
    const UInt &p, const Bool &is_weight, const Float &g_raw, Publish &&publish) noexcept {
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
  publish(w, w_ema);
}

} // namespace psycles::render::detail::nrc
