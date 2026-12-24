#pragma once

#include <psycles/render/schedule/memory/render_memory.h>

namespace psycles::luisa_backend::detail::nrc {

[[nodiscard]] core::RenderMemoryPlan cold_plan(const RenderMemoryRequest &request) noexcept;

} // namespace psycles::luisa_backend::detail::nrc
