#pragma once

#include "nrc_transport.h"
#include "nrc_types.h"

namespace psycles::luisa_backend::detail::nrc {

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
  $if(write_aux != 0u) {
    normal.write(pid, normal.read(pid) + read_normal());
    albedo.write(pid, albedo.read(pid) + read_albedo());
  };
}

} // namespace psycles::luisa_backend::detail::nrc
