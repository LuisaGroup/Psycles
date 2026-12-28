// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../../samplers/pcg.h"
#include "sampler.h"

namespace psycles::render::detail::bidir {

// Proposals are complete before this kernel runs. Strategy weighting belongs
// to the estimator. The balance splats, accept draw and rollback are identical.
template<typename Chain, typename Weight>
[[nodiscard]] auto record_metropolis_step(float sigma, std::uint32_t block_sz, Weight weight,
                                          bool allow_signed = false) {
  return [=](BufferFloat splat_rgb, BufferVar<PrimarySampleGpu> pss,
             BufferVar<Chain> chains, BufferFloat proposal,
             Var<BidirCameraParams> cam, UInt cnt, Float normalization) noexcept {
    set_block_size(block_sz);
    const UInt c = dispatch_x();
    $if(c < cnt) {
      auto ch = chains.read(c);
      const UInt b = c * 3u;
      const Float3 raw = make_float3(proposal.read(b), proposal.read(b + 1u), proposal.read(b + 2u));
      const Float3 prop_L = sanitize_radiance(weight(ch, raw), allow_signed);
      const Float prop_I = max(0.0f, luminance(allow_signed ? abs(prop_L) : prop_L));
      const Float acc = select(
          select(0.0f, 1.0f, prop_I > 0.0f),
          min(1.0f, prop_I / max(ch.cur_I, 1.0e-30f)),
          ch.cur_I > 0.0f);

      $if(prop_I > 0.0f) {
        const Float wp = acc * normalization / prop_I;
        atomic_splat_rgb(splat_rgb, ch.prop_px, ch.prop_py, cam.window_w, cam.window_h, prop_L * wp,
                         allow_signed);
      };
      $if(ch.cur_I > 0.0f) {
        const Float wc = (1.0f - acc) * normalization / ch.cur_I;
        atomic_splat_rgb(splat_rgb, ch.cur_px, ch.cur_py, cam.window_w, cam.window_h, ch.cur_L * wc,
                         allow_signed);
      };

      samplers::pcg::Stream rng{};
      rng.state = ch.rng_state;
      rng.inc = ((c + 1u) << 1u) | 1u;
      PssSamplerDsl sampler{pss, c, cnt, ch.current_iter, ch.last_large_iter,
                            ch.max_used_dim, ch.large_step != 0u, false, ch.replay_seed, &rng, sigma};
      $if(rng.next_float() < acc) {
        sampler.accept();
        ch.cur_L = prop_L;
        ch.cur_I = prop_I;
        ch.cur_px = ch.prop_px;
        ch.cur_py = ch.prop_py;
      }
      $else {
        sampler.reject();
      };
      ch.rng_state = rng.state;
      ch.current_iter = sampler.current_iter;
      ch.last_large_iter = sampler.last_large_step_iter;
      ch.max_used_dim = sampler.max_used_dim;
      chains.write(c, ch);
    };
  };
}

} // namespace psycles::render::detail::bidir
