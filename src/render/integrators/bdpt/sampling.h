#pragma once

#include "../transport/bidir/common.h"

namespace psycles::render::detail::bdpt {

using luisa::compute::UInt;

// The scalar walk supplies the reference sequence. Its stream belongs to
// the full-raster pixel. Queue packing can place any sample in any lane.
[[nodiscard]] inline bidir::PcgRngDsl camera_rng(
    UInt seed, UInt pixel, UInt sample) noexcept {
  return bidir::PcgRngDsl{
      bidir::dsl_mix_seed(seed ^ (pixel * 0x9e3779b9u + 1u), sample + 1u),
      pixel + 1u};
}

[[nodiscard]] inline bidir::PcgRngDsl light_rng(
    UInt seed, UInt pixel, UInt sample) noexcept {
  return bidir::PcgRngDsl{
      bidir::dsl_mix_seed(seed ^ (pixel * 0x85ebca6bu + 71u), sample + 101u),
      pixel + 17u};
}

} // namespace psycles::render::detail::bdpt
