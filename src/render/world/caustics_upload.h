#pragma once

#include "upload_internal.h"

namespace psycles::render::detail {

void initialize_caustics_shader_masks(LuisaSceneData &data);

void accumulate_caustics_caster_instance(
    SceneUploadBuildState &state,
    const scene::InstanceDesc &instance,
    const scene::TriangleMeshDesc &geometry,
    std::uint32_t instance_index,
    std::uint32_t geometry_index,
    std::uint32_t cycles_object_index);

void upload_caustics_caster_buffers(SceneUploadBuildState &state);

}// namespace psycles::render::detail
