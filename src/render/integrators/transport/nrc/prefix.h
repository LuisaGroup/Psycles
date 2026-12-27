#pragma once

#include "../../../schedule/coro/residency.h"
#include "film.h"

namespace psycles::render::detail::nrc {

// Two host-selected ways to finish a prefix. A path without a cache writes
// directly to film and has no model, optimizer, query or scratch allocation.
struct DirectFilm {
  using Slot = luisa::uint;

  template<typename Nee, typename Scatter>
  void surface(const Var<NrcSurfaceFeatures> &feat, Nee nee, Scatter scatter) {
    $if(!feat.is_delta_only) { nee(); };
    scatter();
  }

  void finish(BufferVar<Slot> &counts, BufferFloat4 &film, BufferFloat4 &normal,
              BufferFloat4 &albedo, UInt pid, Float4 rad, Float4 n, Float4 a,
              UInt write_aux) {
    nrc_finish_sample(film, counts, normal, albedo, pid, rad, write_aux,
                      [&] { return n; }, [&] { return a; });
  }
};

// One instance per traced sample, constructed during DSL recording. It
// stores the prefix only. Inference owns the single eventual film commit.
struct CachedPrefix {
  using Slot = NrcQueryRecordGpu;
  Var<Slot> query = nrc_make_empty_query();
  Float primary_area = 0.0f;
  Float spread_lin = 0.0f;
  Bool seen_rough = false;

  template<typename Nee, typename Scatter>
  void surface(const Var<NrcSurfaceFeatures> &feat, Nee nee, Scatter scatter,
               UInt mode, UInt ready, Float threshold, UInt bounce,
               Float hit_t, Bool prev_delta, Float prev_pdf,
               Float3 p, Float3 wi, Float3 ns, Float3 beta) {
    observe_unqueried(bounce, hit_t, prev_delta, prev_pdf, wi, ns, Bool{false});
    const Bool spread = seen_rough & ((spread_lin * spread_lin) > (threshold * primary_area));
    const auto branch = [](Bool condition, auto yes, auto no) noexcept {
      $if(condition) { yes(); }
      $else { no(); };
    };
    visit_nrc_surface(mode, scheduler::pin_coro_predicate(ready != 0u), feat.is_delta_only, spread, branch,
        [&] {
          query = nrc_pack_query(p, wi, ns, feat.roughness, feat.diffuse_albedo,
                                 feat.specular_albedo, sanitize_radiance(beta));
        },
        [&] { nee(); seen_rough = true; }, scatter);
  }

  void observe_unqueried(UInt bounce, Float hit_t, Bool prev_delta, Float prev_pdf,
                         Float3 wi, Float3 ns, Bool mark_rough) {
    // Muller et al. 2021, Eq. 3. Never treat a delta event as a cache hit.
    const Float cos_i = max(abs(dot(ns, wi)), 0.05f);
    $if(bounce == 0u) {
      primary_area = (hit_t * hit_t) / (4.0f * kPi * cos_i);
    }
    $elif(!prev_delta) {
      spread_lin += sqrt((hit_t * hit_t) / (max(prev_pdf, 1.0e-4f) * cos_i));
    };
    seen_rough |= mark_rough;
  }

  void finish(BufferVar<Slot> &queries, BufferFloat4 &prefix, BufferFloat4 &normal,
              BufferFloat4 &albedo, UInt pid, Float4 rad, Float4 n, Float4 a,
              UInt write_aux) {
    queries.write(pid, query);
    prefix.write(pid, rad);
    $if(scheduler::pin_coro_predicate(write_aux != 0u)) {
      normal.write(pid, n);
      albedo.write(pid, a);
    };
  }
};

} // namespace psycles::render::detail::nrc
