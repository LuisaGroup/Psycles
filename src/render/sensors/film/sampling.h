/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "../../integrators/transport/ris/nee_tiles.h"
#include <psycles/scene/render.h>
#include <psycles/render/spectra/spectrum.h>
#include <psycles/render/integrators/transport/volume/guiding.h>
#include <bit>
#include <cstdint>

namespace psycles::render::detail {

struct FilmSamplingSupport {
  bool spectral{};
  std::uint32_t halo{};
};

// Query the selected plugin before allocating the film or its halo.
[[nodiscard]] inline FilmSamplingSupport film_sampling_support(
    const scene::PathIntegratorSettings &it, std::uint32_t samples,
    bool has_volumes, bool next_event_estimation) {
  const auto support = SpectrumRegistry::instance().support(it.spectrum);
  FilmSamplingSupport result{support.spectral};
  if (!samples) return result;
  // Only the RGB volume segment reads the filtered history. The built-in
  // spectral segments use independent proposals. Keep the conservative
  // radius for plugins whose actual fixed-channel behavior is not known.
  if (has_volumes && support.volume_history) {
    result.halo = volume::guiding::filter_radius * std::bit_width(samples - 1u);
  }
  // Probe statistics cover one absolute screen cell. A probe can itself
  // read filtered history, so the two support radii add.
  if (next_event_estimation && it.nee_ris_adaptive && it.nee_ris_candidates != 1u &&
      nee_ris_probe_samples(samples)) {
    result.halo += kNeeRisTileSize - 1u;
  }
  return result;
}

} // namespace psycles::render::detail
