// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <psycles/render/shaders/phases/distribution.h>

namespace psycles::render::shaders::phase {

// Match the physical scattering law on both legs of a guided random walk.
// The transport proposal can change the direction before asking for its PDF.
struct SubsurfacePhase {
    const luisa::compute::Float3 &axis;
    const luisa::compute::Float &anisotropy;

    [[nodiscard]] luisa::compute::Float3 sample(const luisa::compute::Float2 &random) const noexcept {
        const auto cosine = sample_henyey_greenstein_cosine(anisotropy, random.x);
        return sample_direction(axis, cosine, random.y);
    }

    [[nodiscard]] luisa::compute::Float pdf(const luisa::compute::Float3 &direction) const noexcept {
        return henyey_greenstein_pdf(dot(axis, direction), anisotropy);
    }
};

} // namespace psycles::render::shaders::phase
