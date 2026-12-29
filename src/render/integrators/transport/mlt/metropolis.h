// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../../samplers/pcg.h"
#include "batch.h"
#include "sampler.h"

namespace psycles::render::detail::bidir {

// Called after the last visibility result. A rejected proposal restores the
// primary samples before this lane can draw its next mutation.
template<typename Chain, typename Weight>
inline void finish_proposal(
    const BufferFloat &splat_rgb, const BufferVar<PrimarySampleGpu> &pss,
    const BufferVar<Chain> &chains, const Var<BidirCameraParams> &cam,
    UInt c, UInt cnt, UInt phase, Float normalization, Float3 raw, float sigma,
    bool allow_signed, Weight weight) noexcept {
  auto ch = chains.read(c);
  $if(phase == mlt::Range::replay) {
    ch.cur_L = weight(ch, sanitize_radiance(raw, allow_signed));
    ch.cur_I = max(0.0f, luminance(allow_signed ? abs(ch.cur_L) : ch.cur_L));
    ch.cur_px = ch.prop_px;
    ch.cur_py = ch.prop_py;
    chains.write(c, ch);
  }
  $else {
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
}

} // namespace psycles::render::detail::bidir
