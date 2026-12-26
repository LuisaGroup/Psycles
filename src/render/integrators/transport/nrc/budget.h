#pragma once

#include <psycles/render/schedule/memory/render_memory.h>

#include <cstdint>

namespace psycles::render::detail::nrc {

[[nodiscard]] core::RenderMemoryPlan cold_plan(const RenderMemoryRequest &request) noexcept;

[[nodiscard]] std::uint64_t auxiliary_wavefront_frames(
    const AuxiliaryWavefrontRequest &request) noexcept;

} // namespace psycles::render::detail::nrc
