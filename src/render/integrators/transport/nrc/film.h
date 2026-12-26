#pragma once

#include "../../../schedule/coro/residency.h"
#include "types.h"
#include "transport.h"

namespace psycles::render::detail::nrc {

// Apply only the cached suffix. Analytic emission, miss and NEE contributions
// belong to the prefix, and alpha is independent of the cache.
[[nodiscard]] inline Float4 nrc_add_prediction(Float4 rad, Float3 weight, Float3 output) noexcept {
  const Float3 raw_pred = max(output, make_float3(0.0f));
  const Float3 rgb = nrc_add_suffix(rad.xyz(), weight, raw_pred, [](Float3 cached) noexcept {
    return select(make_float3(0.0f), cached, is_finite3(cached));
  });
  return make_float4(rgb, rad.w);
}

// Apply the same radiance guard and single sample credit to direct and
// delayed commits. Keep auxiliary reads inside the optional branch.
template<typename ReadNormal, typename ReadAlbedo>
inline void nrc_finish_sample(const BufferFloat4 &film, const BufferUInt &counts,
                              const BufferFloat4 &normal, const BufferFloat4 &albedo,
                              UInt pid, Float4 rad, UInt write_aux,
                              ReadNormal read_normal, ReadAlbedo read_albedo) {
  const Float3 safe_rgb =
      select(make_float3(0.0f), max(rad.xyz(), make_float3(0.0f)), is_finite3(rad.xyz()));
  nrc_commit_sample(film, counts, pid, make_float4(safe_rgb, rad.w));
  $if(scheduler::pin_coro_predicate(write_aux != 0u)) {
    normal.write(pid, normal.read(pid) + read_normal());
    albedo.write(pid, albedo.read(pid) + read_albedo());
  };
}

} // namespace psycles::render::detail::nrc
