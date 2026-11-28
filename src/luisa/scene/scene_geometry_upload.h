#pragma once

#include "scene_upload_internal.h"

namespace psycles::luisa_backend::detail {

[[nodiscard]] bool upload_scene_geometry(
    SceneUploadBuildState &state,
    const contract::SceneSnapshot &snapshot);

}// namespace psycles::luisa_backend::detail
