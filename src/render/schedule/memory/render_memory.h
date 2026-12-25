#pragma once

#include <psycles/render/schedule/memory/render_memory.h>

namespace psycles::render {
class CustomIntegratorRunner;

namespace detail {

[[nodiscard]] std::uint32_t planned_wavefront_frames(
    const RenderMemoryRequest &request, std::uint32_t requested);

[[nodiscard]] inline bool uses_wavefront_frames(const RenderMemoryRequest &request) {
  return planned_wavefront_frames(request, UINT32_MAX) != 0u;
}

[[nodiscard]] core::RenderMemoryPlan plan_integrator_memory(
    const RenderMemoryRequest &request, const CustomIntegratorRunner *live = nullptr);

} // namespace detail
} // namespace psycles::render
