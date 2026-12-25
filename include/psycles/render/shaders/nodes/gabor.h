#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/shaders/nodes/gabor.h> through the Psycles::luisa target."
#endif

#include <cstdint>
#include <psycles/platform/device_types.h>

namespace psycles::render::shaders::gabor {

using namespace platform::device_types;

// Direct Luisa DSL projection of Cycles 5.2.1's SVM Gabor evaluator. The
// components are Value, Phase, and Intensity in Cycles output order.
[[nodiscard]] Float3 evaluate(
    luisa::compute::Expr<std::uint32_t> gabor_type,
    Float3 coordinates,
    Float3 orientation_3d,
    Float scale,
    Float frequency,
    Float anisotropy,
    Float orientation_2d) noexcept;

} // namespace psycles::render::shaders::gabor
