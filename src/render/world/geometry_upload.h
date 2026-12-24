#pragma once

#include "upload_internal.h"

namespace psycles::render::detail {

[[nodiscard]] bool upload_scene_geometry(
    SceneUploadBuildState &state,
    const contract::SceneSnapshot &snapshot);

}// namespace psycles::render::detail
