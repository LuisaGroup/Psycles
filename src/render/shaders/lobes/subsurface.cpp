// SPDX-License-Identifier: Apache-2.0
#include "subsurface.h"

#include <psycles/core/device/directions.h>
#include <psycles/render/shaders/lobes/visible_normal.h>

namespace psycles::render::shaders::bsdf {

using namespace luisa::compute;

SubsurfaceEntry sample_subsurface_entry(
    const Float3 &normal, const Float3 &geometric_normal, const Float3 &incoming,
    const Float &roughness, const Float &inverse_ior, const Float2 &random,
    const std::optional<Bool> &skin) noexcept {
    const auto cosine = dot(normal, incoming);
    const auto refract = [&](const Float2 &u) {
        const auto half = sample_ggx_visible_normal(normal, incoming, roughness, u);
        const auto cos_i = dot(half, incoming);
        const auto argument = 1.0f - inverse_ior * inverse_ior * (1.0f - cos_i * cos_i);
        const auto cos_t = max(sqrt(max(argument, 0.0f)), 1.0e-7f);
        return -inverse_ior * incoming + (inverse_ior * cos_i - cos_t) * half;
    };
    if (!skin) {
        const auto direction = refract(random);
        return {.direction = direction,
                .valid = (cosine > 0.0f) & (dot(geometric_normal, direction) < 0.0f)};
    }
    const auto diffuse = *skin & (random.x < 0.5f);
    const auto diffuse_random = make_float2(random.x * 2.0f, random.y);
    const auto refractive_random = make_float2(
        select(random.x, 2.0f * (random.x - 0.5f), *skin), random.y);
    const auto diffuse_direction =
        core::sampling::sample_cosine_hemisphere(-normal, diffuse_random).direction;
    const auto direction = select(refract(refractive_random), diffuse_direction, diffuse);
    return {.direction = direction,
            .valid = (diffuse | (cosine > 0.0f)) & (dot(geometric_normal, direction) < 0.0f)};
}

} // namespace psycles::render::shaders::bsdf
