#pragma once

#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/memory/render_memory.h>

namespace psycles::luisa_backend::detail {

[[nodiscard]] std::shared_ptr<CustomIntegratorRunner> make_cached_path_runner(
    const PathKernelConfig &path, const PathKernelExecutorConfig &execution,
    const contract::IntegratorConfig &config);

[[nodiscard]] core::RenderMemoryPlan plan_cached_path(
    const RenderMemoryRequest &request) noexcept;

} // namespace psycles::luisa_backend::detail
