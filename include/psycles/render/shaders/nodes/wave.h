#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/shaders/nodes/wave.h> through the Psycles::luisa target."
#endif

#include <psycles/platform/device_types.h>

namespace psycles::render::shaders::wave {

using namespace platform::device_types;

// Wave Texture uses the normalized three-dimensional Cycles fBm directly,
// without the Noise Texture node's input clamps or coordinate distortion.
// Keep that expensive AST in one shared Callable so every material and both
// Wave outputs reuse the same device function.
[[nodiscard]] Float distortion_noise(
    Float3 point,
    Float detail,
    Float roughness) noexcept;

}// namespace psycles::render::shaders::wave
