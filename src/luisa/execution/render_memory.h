#pragma once

#include <psycles/luisa/render_memory.h>

namespace psycles::luisa_backend {
class CustomIntegratorRunner;

namespace detail {

[[nodiscard]] core::RenderMemoryPlan plan_integrator_memory(
    const RenderMemoryRequest &request, const CustomIntegratorRunner *live = nullptr);

} // namespace detail
} // namespace psycles::luisa_backend
