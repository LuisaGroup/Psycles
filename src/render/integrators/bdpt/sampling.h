#pragma once

#include "../../samplers/pcg.h"

namespace psycles::render::detail::bdpt {

using luisa::compute::UInt;

// The scalar walk supplies the reference sequence. Its stream belongs to
// the full-raster pixel. Queue packing can place any sample in any lane.
[[nodiscard]] inline samplers::pcg::Stream camera_rng(
    UInt seed, UInt pixel, UInt sample) noexcept {
  return samplers::pcg::Stream{
      samplers::pcg::mix(seed ^ (pixel * 0x9e3779b9u + 1u), sample + 1u),
      pixel + 1u};
}

[[nodiscard]] inline samplers::pcg::Stream light_rng(
    UInt seed, UInt pixel, UInt sample) noexcept {
  return samplers::pcg::Stream{
      samplers::pcg::mix(seed ^ (pixel * 0x85ebca6bu + 71u), sample + 101u),
      pixel + 17u};
}

[[nodiscard]] inline samplers::pcg::Stream camera_connect_rng(
    UInt seed, UInt pixel, UInt sample, UInt s) noexcept {
  return samplers::pcg::Stream{
      samplers::pcg::mix(seed ^ (pixel * 0x517cc1b7u + 0x27d4eb2du),
                         sample * 131u + s + 1u),
      ((pixel ^ (s * 0x9e3779b9u)) << 1u) | 1u};
}

} // namespace psycles::render::detail::bdpt
