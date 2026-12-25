#include "buffers.h"
#include "../../../world/scene_data.h"

namespace psycles::render::detail::photon {

BufferRequest BufferRequest::for_scene(
    const SceneData &data, const scene::SppmConfig &config, std::uint64_t pixels,
    bool surface_pass, bool volume_pass, std::uint32_t staged_frames) noexcept {
    return {config, pixels, surface_pass, volume_pass,
            std::uint64_t{data.light_count} + data.photon_only_light_count,
            data.caustics_caster_triangle_count, data.has_caustics_receivers, staged_frames};
}

core::RenderMemoryPlan plan(const BufferRequest &request) noexcept {
    if (!request.config.enabled) { return {}; }
    if (!request.valid()) { return {0u, UINT64_MAX, UINT64_MAX}; }
    const Buffers storage{request};
    auto result = storage.plan();
    result.request(0u, storage.frames.budget);
    return result;
}

} // namespace psycles::render::detail::photon
