#pragma once

#include <psycles/render/schedule/memory/render_memory.h>

namespace psycles::luisa_backend {
class CustomIntegratorRunner;

namespace detail {

[[nodiscard]] bool uses_wavefront_frames(
    const RenderMemoryRequest &request);

[[nodiscard]] core::RenderMemoryPlan plan_integrator_memory(
    const RenderMemoryRequest &request, const CustomIntegratorRunner *live = nullptr);

} // namespace detail
} // namespace psycles::luisa_backend
