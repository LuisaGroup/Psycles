#pragma once

#include "../coro/residency.h"

#include <psycles/render/schedule/memory/render_memory.h>

#include <cstdint>

namespace psycles::render {
class CustomIntegratorRunner;

namespace detail {

struct AuxiliaryCoroFrameRequest {
  const RenderMemoryRequest &memory;
  std::uint32_t primary_frame_capacity{};
  std::uint64_t frame_bytes{};
  scheduler::ReplayStages replay{};
  bool transparent_or_holdout{false};
  bool has_non_lambertian{true};
  bool has_transparent_surfaces{true};
};

[[nodiscard]] std::uint32_t planned_wavefront_frames(
    const RenderMemoryRequest &request, std::uint32_t requested);

[[nodiscard]] std::uint64_t planned_auxiliary_coro_frame_bytes(
    const AuxiliaryCoroFrameRequest &req) noexcept;

[[nodiscard]] inline bool uses_wavefront_frames(const RenderMemoryRequest &request) {
  return planned_wavefront_frames(request, UINT32_MAX) != 0u;
}

[[nodiscard]] core::RenderMemoryPlan plan_integrator_memory(
    const RenderMemoryRequest &request, const CustomIntegratorRunner *live = nullptr);

} // namespace detail
} // namespace psycles::render
