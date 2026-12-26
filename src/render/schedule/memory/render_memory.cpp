#include "render_memory.h"

#include "../coro/subpath_mode.h"

#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/path_scheduler.h>

#include <algorithm>
#include <cstdint>

namespace psycles::render::detail {

std::uint32_t planned_wavefront_frames(
    const RenderMemoryRequest &request, std::uint32_t requested) {
  const auto scheduler = request.scheduler;
  if (scheduler != PathScheduler::wavefront &&
      scheduler != PathScheduler::wavefront_graph &&
      scheduler != PathScheduler::wavefront_staged) {
    return 0u;
  }
  const auto plugin = IntegratorRegistry::instance().find(request.integrator);
  const auto *provider = dynamic_cast<const RenderMemoryProvider *>(plugin.get());
  if (provider && !provider->uses_wavefront_frames(request)) { return 0u; }
  if (const auto *bounded = dynamic_cast<const BoundedWavefrontProvider *>(provider)) {
    const auto lanes = bounded->wavefront_lane_limit(request.integrator);
    return std::min(requested, std::max(1u, lanes));
  }
  return requested;
}

std::uint64_t planned_auxiliary_coro_frame_bytes(
    const AuxiliaryCoroFrameRequest &req) noexcept {
  if (scheduler::select_subpath_mode(req.memory.device, req.memory.scheduler) !=
          scheduler::SubpathMode::staged ||
      req.primary_frame_capacity == 0u || req.frame_bytes == 0ull) {
    return 0ull;
  }
  const auto plugin = IntegratorRegistry::instance().find(req.memory.integrator);
  const auto *provider =
      dynamic_cast<const AuxiliaryWavefrontProvider *>(plugin.get());
  if (!provider) {
    return 0ull;
  }
  const std::uint64_t frames = provider->auxiliary_wavefront_frames(
      AuxiliaryWavefrontRequest{
          .memory = req.memory,
          .primary_frames = req.primary_frame_capacity,
          .residency = {.textures = req.replay.textures,
                        .geometry = req.replay.geometry,
                        .partitions = req.replay.partitions},
          .transparent_or_holdout = req.transparent_or_holdout,
          .has_non_lambertian = req.has_non_lambertian,
          .has_transparent_surfaces = req.has_transparent_surfaces});
  return frames > UINT64_MAX / req.frame_bytes ? UINT64_MAX
                                               : frames * req.frame_bytes;
}

core::RenderMemoryPlan plan_integrator_memory(const RenderMemoryRequest &request,
                                              const CustomIntegratorRunner *live) {
  if (request.pixels == 0u) { return {}; }
  // Preserve the existing plugin and runner vtables. This query never
  // records a shader or creates an integrator instance.
  if (live) {
    if (const auto *provider = dynamic_cast<const RenderMemoryProvider *>(live)) {
      return provider->plan_render_memory(request);
    }
    return {};
  }
  const auto plugin = IntegratorRegistry::instance().find(request.integrator);
  if (const auto *provider = dynamic_cast<const RenderMemoryProvider *>(plugin.get())) {
    return provider->plan_render_memory(request);
  }
  return {};
}

} // namespace psycles::render::detail
