#pragma once

#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/memory/render_memory.h>

#include <cstdint>

namespace psycles::render::detail {

[[nodiscard]] std::shared_ptr<CustomIntegratorRunner> make_cached_path_runner(
    const PathKernelConfig &path, const PathKernelExecutorConfig &execution,
    const scene::IntegratorConfig &config);

[[nodiscard]] core::RenderMemoryPlan plan_cached_path(
    const RenderMemoryRequest &request) noexcept;

[[nodiscard]] std::uint64_t auxiliary_cached_path_frames(
    const AuxiliaryWavefrontRequest &request) noexcept;

} // namespace psycles::render::detail
