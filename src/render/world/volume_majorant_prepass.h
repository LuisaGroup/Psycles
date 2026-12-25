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

[[nodiscard]] std::uint32_t volume_majorant_eval_block_size() noexcept;
[[nodiscard]] VolumeMajorantCellExtrema evaluate_volume_majorant_cell_fast(
    const std::shared_ptr<SceneData> &scene,
    const luisa::compute::Var<RenderKernelParameters> &parameters,
    const VolumeStackEntry &entry,
    const VolumeMajorantGrid &grid,
    luisa::compute::UInt3 coordinate,
    bool grid_in_object_space) noexcept;

} // namespace psycles::render::detail
