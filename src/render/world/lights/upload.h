#pragma once

#include "../upload_internal.h"

namespace psycles::render::detail {

[[nodiscard]] bool upload_scene_lights(
    SceneUploadBuildState &state,
    const scene::SceneSnapshot &snapshot);

}// namespace psycles::render::detail
