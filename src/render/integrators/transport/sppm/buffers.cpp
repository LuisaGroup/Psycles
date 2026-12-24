#include "buffers.h"
#include "../../../world/scene_data.h"

namespace psycles::render::detail::sppm {

BufferRequest BufferRequest::for_scene(
    const SceneData &data, const scene::SppmConfig &config, std::uint64_t pixels,
    bool surface_pass, bool volume_pass) noexcept {
    return {config, pixels, surface_pass, volume_pass,
            std::uint64_t{data.light_count} + data.photon_only_light_count,
            data.caustics_caster_triangle_count, data.has_caustics_receivers};
}

core::RenderMemoryPlan plan(const BufferRequest &request) noexcept {
    if (!request.config.enabled) { return {}; }
    if (!request.valid()) { return {0u, UINT64_MAX, UINT64_MAX}; }
    return Buffers{request}.plan();
}

} // namespace psycles::render::detail::sppm
