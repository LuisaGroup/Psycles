/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "../../render/lights/nee_ris_tile_table.h"
#include <psycles/contract/render.h>
#include <psycles/luisa/volume_guiding.h>
#include <bit>
#include <cstdint>

namespace psycles::luisa_backend::detail {

struct FilmSamplingSupport {
  bool spectral{};
  std::uint32_t halo{};
};

// Use the same effective configuration as the kernel signature. The legacy
// spectral_mode field alone misses frontends that supply SpectrumConfig.
[[nodiscard]] inline FilmSamplingSupport film_sampling_support(
    const contract::PathIntegratorSettings &it, std::uint32_t samples,
    bool has_volumes, bool next_event_estimation) {
  const auto spectrum = contract::effective_spectrum_config(it);
  const bool custom = !spectrum.plugin_name.empty() ||
                      spectrum.kind == contract::SpectrumKind::custom;
  const bool spectral = spectrum.kind != contract::SpectrumKind::srgb || custom;
  FilmSamplingSupport result{spectral};
  if (!samples) return result;
  // Only the RGB volume segment reads the filtered history. The built-in
  // spectral segments use independent proposals. Keep the conservative
  // radius for plugins whose actual fixed-channel behavior is not known.
  if (has_volumes && (!spectral || custom)) {
    result.halo = volume_guiding::filter_radius * std::bit_width(samples - 1u);
  }
  // Probe statistics cover one absolute screen cell. A probe can itself
  // read filtered history, so the two support radii add.
  if (next_event_estimation && it.nee_ris_adaptive && it.nee_ris_candidates != 1u &&
      nee_ris_probe_samples(samples)) {
    result.halo += kNeeRisTileSize - 1u;
  }
  return result;
}

} // namespace psycles::luisa_backend::detail
