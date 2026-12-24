#pragma once

#include <psycles/luisa/render_memory.h>

namespace psycles::luisa_backend::detail::nrc {

[[nodiscard]] core::RenderMemoryPlan cold_plan(const RenderMemoryRequest &request) noexcept;

} // namespace psycles::luisa_backend::detail::nrc
