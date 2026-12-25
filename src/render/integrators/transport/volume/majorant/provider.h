#pragma once

#include "../path_shader.h"

#include <psycles/render/integrators/transport/volume/majorant/overlap.h>

#include <memory>

namespace psycles::render::detail {

// Builds the production object/world transform and runtime-extrema policy for
// one overlap traversal. The returned object exists only while the host
// records the enclosing kernel AST; device execution remains fully fused.
[[nodiscard]] std::unique_ptr<VolumeMajorantEntryProvider>
make_scene_volume_majorant_entry_provider(
    const PathVolumeShader &shader);

}// namespace psycles::render::detail
