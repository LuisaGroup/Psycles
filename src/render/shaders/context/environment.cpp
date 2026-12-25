#include "environment.h"

#include "emission.h"
#include "../../world/lights/direction.h"

#include <psycles/core/constants.h>
#include <psycles/core/device/pack.h>
#include <psycles/render/shaders/nodes/nishita.h>

#include <algorithm>
#include <cmath>

namespace psycles::render::detail {

Float3 constant_environment_emission(
    const SceneData &scene, Float3 background) noexcept {
    Float3 emission = make_float3(0.0f);
    if (scene.background_shader_id != ~0u) {
        const auto constant = lookup_constant_emission(
            scene, scene.background_shader_id, emission);
        assume(constant);
    }
    return background + emission;
}

SampledSpectrum constant_environment_emission_spectral(
    const SceneData &scene, Float3 background,
    const SpectrumInstance &spectrum,
    const SampledWavelengths &swl) noexcept {
    return spectrum.decode_illuminant_eval(
        constant_environment_emission(scene, background), swl);
}

Float3 evaluate_environment_emission(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    Float3 origin, Float3 direction, Float differential, Float time,
    const shaders::PathState &state, UInt lcg_state,
    BackgroundEvaluation evaluation,
    UInt *vt_miss_page,
    bool force_direct_textures) noexcept {
    if (scene->background_shader_id != ~0u) {
        // The authored world graph is authoritative, including environment
        // textures and Nishita solar discs. Sampling metadata must never
        // replace it or add a second copy of its sun.
        return parameters.background + evaluate_background_emission(
            scene, parameters, origin, direction, differential, time, state,
            lcg_state, evaluation, vt_miss_page, force_direct_textures);
    }

    // Standalone contract panoramas have no world shader graph. Retain this
    // explicitly authored image input without a SurfaceProgram interpreter.
    Float3 emission = parameters.background;
    const auto xyz_to_rgb = [&](Float3 xyz) {
        const auto &c = scene->shader_color_space;
        return make_float3(dot(xyz, core::device::pack(c.xyz_to_r)),
                           dot(xyz, core::device::pack(c.xyz_to_g)),
                           dot(xyz, core::device::pack(c.xyz_to_b)));
    };
    if (scene->environment_texture_slot) {
        if (scene->nishita_environment) {
            const auto &sky = scene->nishita_environment->parameters;
            emission = max(xyz_to_rgb(shaders::nishita::sky_radiance_xyz(
                scene->texture_heap->tex2d(*scene->environment_texture_slot),
                direction, sky.sun_rotation)), make_float3(0.0f)) * sky.background_strength;
        } else {
            const auto u = fract((core::pi - atan2(direction.y, direction.x)) / (2.0f * core::pi));
            const auto half_texel_y = 0.5f / std::max(scene->environment_height, 1u);
            const auto v = clamp(acos(clamp(direction.z, -1.0f, 1.0f)) / core::pi,
                                 half_texel_y, 1.0f - half_texel_y);
            emission = scene->texture_heap->tex2d(*scene->environment_texture_slot)
                           .sample(make_float2(u, v)).xyz();
        }
    }
    const auto include_suns = evaluation != BackgroundEvaluation::importance_bake ||
                              scene->background_guided_sun_weight <= 0.0f;
    if (include_suns) {
        for (const auto &sun : scene->environment_suns) {
            const auto axis = normalized_sun_direction(sun.direction);
            const auto cosine = clamp(dot(direction, core::device::pack(axis)), -1.0f, 1.0f);
            const auto radial_distance = acos(cosine) / std::max(sun.angular_radius, 1.0e-7f);
            const auto limb = 0.4f + 0.6f * sqrt(max(1.0f - radial_distance * radial_distance, 0.0f));
            emission += select(make_float3(0.0f), core::device::pack(sun.radiance) * (limb / 0.8f),
                               cosine >= std::cos(sun.angular_radius));
        }
        if (scene->nishita_environment && scene->nishita_environment->angular_radius > 0.0f) {
            const auto &sun = *scene->nishita_environment;
            const auto &sky = sun.parameters;
            emission += max(xyz_to_rgb(shaders::nishita::sun_disc_radiance_xyz(
                direction, make_float3(sun.sun_direction),
                make_float3(sun.pixel_bottom_xyz), make_float3(sun.pixel_top_xyz),
                sky.sun_elevation, sky.angular_diameter, sky.sun_intensity)),
                make_float3(0.0f)) * sky.background_strength;
        }
    }
    return emission;
}

SampledSpectrum evaluate_environment_emission_spectral(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    Float3 origin, Float3 direction, Float differential, Float time,
    const shaders::PathState &state, UInt lcg_state,
    BackgroundEvaluation evaluation,
    const SpectrumInstance &spectrum,
    const SampledWavelengths &swl,
    UInt *vt_miss_page,
    bool force_direct_textures) noexcept {
    if (scene->background_shader_id != ~0u) {
        return spectrum.decode_illuminant_eval(parameters.background, swl) +
               evaluate_background_emission_spectral(
                   scene, parameters, origin, direction, differential, time,
                   state, lcg_state, evaluation, spectrum, swl, vt_miss_page,
                   force_direct_textures);
    }
    const auto rgb = evaluate_environment_emission(
        scene, parameters, origin, direction, differential, time, state,
        lcg_state, evaluation, vt_miss_page, force_direct_textures);
    return spectrum.decode_illuminant_eval(rgb, swl);
}

} // namespace psycles::render::detail
