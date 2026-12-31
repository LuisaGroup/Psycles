/* SPDX-FileCopyrightText: 2011-2024 Blender Foundation
 * SPDX-License-Identifier: Apache-2.0 */

#include "projection.h"

#include <psycles/render/shaders/phases/mixture.h>
#include <psycles/render/shaders/phases/parameters.h>
#include <psycles/render/shaders/closures/pool.h>

namespace psycles::render::shaders::phase {

void project(VolumePhaseSet &phases, const shaders::ClosurePool &closures) noexcept {
  phases.assign(closures.count(), [&](const UInt &i, auto append) {
    const auto from = closures.volume_common(i);
    $if(is_scatter(from.type)) {
      append(from.type, closures.volume_phase_parameters(i), from.weight, from.sample_weight);
    };
  });
}

} // namespace psycles::render::shaders::phase
