#pragma once

#include "scene_data.h"
#include "types.h"

#include <psycles/scene/scene.h>

#include <map>
#include <string>
#include <vector>

namespace psycles::render::detail {

struct PhaseTreeSceneUploadResult {
    std::map<scene::GeometryId, std::uint32_t> resource_indices;
    std::map<scene::GeometryId, std::uint32_t> header_indices;
    std::string diagnostic;

    [[nodiscard]] bool ok() const noexcept { return diagnostic.empty(); }
};

class PhaseTreeSceneUploadComponent {
public:
    [[nodiscard]] PhaseTreeSceneUploadResult upload(
        const std::shared_ptr<SceneData> &data,
        const scene::SceneSnapshot &snapshot,
        Stream &stream,
        std::map<scene::GeometryId, std::uint32_t> &geometry_indices,
        luisa::vector<GeometryGpu> &geometry_gpu,
        luisa::vector<MaterialBindingGpu> &geometry_materials) const;
};

} // namespace psycles::render::detail
