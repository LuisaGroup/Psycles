// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../../shaders/phases/subsurface.h"
#include <psycles/core/device/types.h>

namespace psycles::render::detail {

struct GuidedSubsurfaceDirection {
    luisa::compute::Float3 direction;
    luisa::compute::Float guide_cosine;
    luisa::compute::Float phase_pdf;
};

// Dwivedi sampling is a transport proposal. Both choices consume the same
// two dimensions and evaluate the phase at the direction actually taken.
[[nodiscard]] inline GuidedSubsurfaceDirection sample_guided_subsurface_direction(
    const luisa::compute::Float3 &incoming, const luisa::compute::Float &anisotropy,
    const luisa::compute::Float3 &guide_normal, const luisa::compute::Float &guide_length,
    const luisa::compute::Float &phase_log, const luisa::compute::Bool &guided,
    const luisa::compute::Bool &backward, const luisa::compute::Float2 &random) noexcept {
    using namespace luisa::compute;
    const shaders::phase::SubsurfacePhase phase{incoming, anisotropy};
    const auto physical = phase.sample(random);
    Float cosine = guide_length - (guide_length + 1.0f) * exp(-random.x * phase_log);
    cosine = select(cosine, -cosine, backward);
    const auto proposal = shaders::phase::sample_direction(guide_normal, cosine, random.y);
    const auto direction = select(physical, proposal, guided);
    const auto guide_cosine = select(dot(direction, guide_normal), cosine, guided);
    return {direction, guide_cosine, phase.pdf(direction)};
}

} // namespace psycles::render::detail
