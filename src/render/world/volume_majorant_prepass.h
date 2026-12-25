#pragma once

#include "scene_data.h"

#include <psycles/render/integrators/transport/volume/stack.h>
#include <psycles/render/world/volume_majorant_prepass.h>

namespace psycles::render::detail {

[[nodiscard]] VolumeMajorantCellExtrema evaluate_volume_density_cell(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    const VolumeStackEntry &entry, const VolumeMajorantGrid &grid,
    UInt cell_index, bool grid_in_object_space = false) noexcept;

} // namespace psycles::render::detail
