#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/shaders/nodes/magic.h> through the Psycles::luisa target."
#endif

#include <cstdint>

#include <psycles/core/device/types.h>

namespace psycles::render::shaders::magic {

using namespace core::device::types;

inline constexpr std::uint32_t maximum_depth = 10u;

// Depth is material data. One callable retains a structured runtime loop so
// authored depth never creates a new shader AST or cache identity.
[[nodiscard]] Float3 evaluate(
    UInt depth,
    Float3 vector,
    Float scale,
    Float distortion) noexcept;

}// namespace psycles::render::shaders::magic
