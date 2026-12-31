#pragma once

#include <psycles/core/render_memory.h>
#include <psycles/scene/render.h>

#include <cstdint>

namespace psycles::render::detail {

struct SceneData;

namespace photon {

// Logical inputs only. The initial scene estimate can supply upper bounds,
// then the uploaded scene supplies the actual emitter and caster counts.
struct BufferRequest {
    scene::SppmConfig config;
    std::uint64_t pixels;
    bool surface_pass;
    bool volume_pass;
    std::uint64_t lights;
    std::uint64_t caster_triangles;
    bool surface_receivers;
    std::uint32_t scheduler_capacity{};

    [[nodiscard]] bool valid() const noexcept {
        constexpr auto max_paths = 1u << 30u;
        return pixels != 0u && pixels <= max_paths &&
               config.photons_per_iteration <= max_paths &&
               lights <= UINT32_MAX && caster_triangles <= UINT32_MAX;
    }

    [[nodiscard]] static BufferRequest for_scene(
        const SceneData &data, const scene::SppmConfig &config,
        std::uint64_t pixels, bool surface_pass, bool volume_pass,
        std::uint32_t scheduler_capacity) noexcept;
};

[[nodiscard]] core::RenderMemoryPlan plan(const BufferRequest &request) noexcept;

// initialize_executor drains the old map before allocating its replacement.
// Existing payload is already in telemetry. Reserve only positive growth.
[[nodiscard]] inline std::uint64_t replacement_growth(
    const BufferRequest &request, std::uint64_t current) noexcept {
    const auto required = plan(request).retained;
    return required > current ? required - current : 0u;
}

} // namespace photon
} // namespace psycles::render::detail
