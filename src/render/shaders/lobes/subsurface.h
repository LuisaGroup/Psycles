// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <psycles/core/device/types.h>

#include <optional>

namespace psycles::render::shaders::bsdf {

struct SubsurfaceEntry {
    luisa::compute::Float3 direction;
    luisa::compute::Bool valid;
};

// A missing skin selector specializes away the diffuse branch. Callers own
// the random address and the incident medium's relative index of refraction.
[[nodiscard]] SubsurfaceEntry sample_subsurface_entry(
    const luisa::compute::Float3 &normal,
    const luisa::compute::Float3 &geometric_normal,
    const luisa::compute::Float3 &incoming,
    const luisa::compute::Float &roughness,
    const luisa::compute::Float &inverse_ior,
    const luisa::compute::Float2 &random,
    const std::optional<luisa::compute::Bool> &skin) noexcept;

} // namespace psycles::render::shaders::bsdf
