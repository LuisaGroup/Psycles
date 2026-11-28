#pragma once

#include "scene_upload_internal.h"

namespace psycles::luisa_backend::detail {

void initialize_caustics_shader_masks(LuisaSceneData &data);

void accumulate_caustics_caster_instance(
    SceneUploadBuildState &state,
    const contract::InstanceDesc &instance,
    const contract::TriangleMeshDesc &geometry,
    std::uint32_t instance_index,
    std::uint32_t geometry_index,
    std::uint32_t cycles_object_index);

void upload_caustics_caster_buffers(SceneUploadBuildState &state);

}// namespace psycles::luisa_backend::detail
