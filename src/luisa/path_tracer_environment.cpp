#include "path_tracer_environment.h"

#include "path_tracer_cycles_svm_emission.h"
#include "virtual_texture_cache.h"

#include <set>

#include <psycles/luisa/background_sampling.h>
#include <psycles/luisa/cost_model.h>
#include <psycles/luisa/cycles_fast_math.h>
#include <psycles/luisa/cycles_nishita.h>
#include <psycles/luisa/device_features.h>
#include <psycles/sampling/background_distribution.h>

namespace psycles::luisa_backend::detail {

namespace {

[[nodiscard]] Vec3f normalized_or_z(
    Vec3f direction) noexcept {
    const auto length_squared =
        direction.x * direction.x +
        direction.y * direction.y +
        direction.z * direction.z;
    if (!(length_squared > 1.0e-20f) ||
        !std::isfinite(length_squared)) {
        return {0.0f, 0.0f, 1.0f};
    }
    const auto inverse_length =
        1.0f / std::sqrt(length_squared);
    return {
        direction.x * inverse_length,
        direction.y * inverse_length,
        direction.z * inverse_length};
}

}// namespace

Float3 constant_environment_emission(
    const LuisaSceneData &scene, Float3 background) noexcept {
    Float3 emission = make_float3(0.0f);
    if (scene.cycles_background_shader_id != ~0u) {
        const auto constant = cycles_svm_constant_emission(
            scene, scene.cycles_background_shader_id, emission);
        assume(constant);
    }
    return background + emission;
}

SampledSpectrum constant_environment_emission_spectral(
    const LuisaSceneData &scene, Float3 background,
    const SpectrumInstance &spectrum,
    const SampledWavelengths &swl) noexcept {
    return spectrum.decode_illuminant_eval(
        constant_environment_emission(scene, background), swl);
}

Float3 evaluate_environment_emission(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    Float3 origin, Float3 direction, Float differential, Float time,
    const cycles_svm::PathState &state, UInt lcg_state,
    CyclesSvmBackgroundEvaluation evaluation,
    UInt *vt_miss_page,
    bool force_direct_textures) noexcept {
    if (scene->cycles_background_shader_id != ~0u) {
        // The authored world graph is authoritative, including environment
        // textures and Nishita solar discs. Sampling metadata must never
        // replace it or add a second copy of its sun.
        return parameters.background + evaluate_cycles_svm_background_emission(
            scene, parameters, origin, direction, differential, time, state,
            lcg_state, evaluation, vt_miss_page, force_direct_textures);
    }

    // Standalone contract panoramas have no world shader graph. Retain this
    // explicitly authored image input without a SurfaceProgram interpreter.
    Float3 emission = parameters.background;
    const auto xyz_to_rgb = [&](Float3 xyz) {
        const auto &c = scene->shader_color_space;
        return make_float3(dot(xyz, to_luisa(c.xyz_to_r)),
                           dot(xyz, to_luisa(c.xyz_to_g)),
                           dot(xyz, to_luisa(c.xyz_to_b)));
    };
    if (scene->environment_texture_slot) {
        if (scene->nishita_environment) {
            const auto &sky = scene->nishita_environment->parameters;
            emission = max(xyz_to_rgb(cycles_nishita::sky_radiance_xyz(
                scene->texture_heap->tex2d(*scene->environment_texture_slot),
                direction, sky.sun_rotation)), make_float3(0.0f)) * sky.background_strength;
        } else {
            const auto u = fract((pi - atan2(direction.y, direction.x)) / (2.0f * pi));
            const auto half_texel_y = 0.5f / std::max(scene->environment_height, 1u);
            const auto v = clamp(acos(clamp(direction.z, -1.0f, 1.0f)) / pi,
                                 half_texel_y, 1.0f - half_texel_y);
            emission = scene->texture_heap->tex2d(*scene->environment_texture_slot)
                           .sample(make_float2(u, v)).xyz();
        }
    }
    const auto include_suns = evaluation != CyclesSvmBackgroundEvaluation::importance_bake ||
                              scene->background_guided_sun_weight <= 0.0f;
    if (include_suns) {
        for (const auto &sun : scene->environment_suns) {
            const auto axis = normalized_or_z(sun.direction);
            const auto cosine = clamp(dot(direction, to_luisa(axis)), -1.0f, 1.0f);
            const auto radial_distance = acos(cosine) / std::max(sun.angular_radius, 1.0e-7f);
            const auto limb = 0.4f + 0.6f * sqrt(max(1.0f - radial_distance * radial_distance, 0.0f));
            emission += select(make_float3(0.0f), to_luisa(sun.radiance) * (limb / 0.8f),
                               cosine >= std::cos(sun.angular_radius));
        }
        if (scene->nishita_environment && scene->nishita_environment->angular_radius > 0.0f) {
            const auto &sun = *scene->nishita_environment;
            const auto &sky = sun.parameters;
            emission += max(xyz_to_rgb(cycles_nishita::sun_disc_radiance_xyz(
                direction, make_float3(sun.sun_direction),
                make_float3(sun.pixel_bottom_xyz), make_float3(sun.pixel_top_xyz),
                sky.sun_elevation, sky.angular_diameter, sky.sun_intensity)),
                make_float3(0.0f)) * sky.background_strength;
        }
    }
    return emission;
}

SampledSpectrum evaluate_environment_emission_spectral(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    Float3 origin, Float3 direction, Float differential, Float time,
    const cycles_svm::PathState &state, UInt lcg_state,
    CyclesSvmBackgroundEvaluation evaluation,
    const SpectrumInstance &spectrum,
    const SampledWavelengths &swl,
    UInt *vt_miss_page,
    bool force_direct_textures) noexcept {
    if (scene->cycles_background_shader_id != ~0u) {
        return spectrum.decode_illuminant_eval(parameters.background, swl) +
               evaluate_cycles_svm_background_emission_spectral(
                   scene, parameters, origin, direction, differential, time,
                   state, lcg_state, evaluation, spectrum, swl, vt_miss_page,
                   force_direct_textures);
    }
    const auto rgb = evaluate_environment_emission(
        scene, parameters, origin, direction, differential, time, state,
        lcg_state, evaluation, vt_miss_page, force_direct_textures);
    return spectrum.decode_illuminant_eval(rgb, swl);
}

Float3 evaluate_background_importance(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<RenderKernelParameters> &parameters, Float u, Float v) noexcept {
    const auto ray = cycles_svm_background_bake_ray(
        u, v, scene->background_map_width, scene->background_map_height);
    const cycles_svm::PathState state{
        0u, cycles_svm::path_ray_emission | cycles_svm::path_ray_importance_bake};
    const auto value = evaluate_environment_emission(
        scene, parameters, make_float3(0.0f), ray.direction, ray.differential,
        0.5f, state, 0u, CyclesSvmBackgroundEvaluation::importance_bake,
        nullptr, true);
    const auto not_nan = select(value, make_float3(0.0f), luisa::compute::dsl::isnan(value));
    return select(not_nan, make_float3(0.0f), luisa::compute::dsl::isinf(value));
}

void configure_background_sampling(
    LuisaSceneData &data,
    const SceneSnapshot &snapshot,
    bool include_environment) noexcept {
    data.background_map_width = 1u;
    data.background_map_height = 1u;
    data.background_portal_weight =
        data.portal_count > 0u ? 1.0f : 0.0f;
    data.background_map_weight =
        include_environment &&
                snapshot.world_sampling != contract::WorldSampling::none
            ? 1.0f
            : 0.0f;
    data.background_guided_sun_weight = 0.0f;
    data.background_guided_sun_axis =
        luisa::make_float3(0.0f, 0.0f, 1.0f);
    data.background_guided_sun_radius = 0.0f;

    if (!include_environment) {
        return;
    }

    // Match Cycles' single-Sun guidance contract. Multiple solar discs stay
    // in the importance map because one analytic cone cannot represent their
    // support without changing the estimator.
    if (data.nishita_environment &&
        data.nishita_environment->angular_radius > 0.0f) {
        data.background_guided_sun_weight = 4.0f;
        data.background_guided_sun_axis =
            data.nishita_environment->sun_direction;
        data.background_guided_sun_radius =
            data.nishita_environment->angular_radius;
    } else if (data.environment_suns.size() == 1u &&
               data.environment_suns.front()
                       .angular_radius >
                   0.0f) {
        const auto &sun = data.environment_suns.front();
        const auto axis = normalized_or_z(sun.direction);
        data.background_guided_sun_weight = 4.0f;
        data.background_guided_sun_axis =
            luisa::make_float3(axis.x, axis.y, axis.z);
        data.background_guided_sun_radius =
            sun.angular_radius;
    }

    if (snapshot.world_sampling ==
        contract::WorldSampling::manual) {
        data.background_map_width =
            std::max(
                snapshot.world_sample_map_resolution,
                2u);
        data.background_map_height =
            std::max(
                data.background_map_width / 2u,
                1u);
        return;
    }

    if (data.nishita_environment &&
        data.background_guided_sun_weight > 0.0f) {
        // Cycles raises an automatically sized guided Nishita map to this
        // resolution even though the atmosphere LUT itself is smaller.
        data.background_map_width = 512u;
        data.background_map_height = 256u;
    } else if (
        snapshot.environment &&
        snapshot.environment->width > 0u &&
        snapshot.environment->height > 0u) {
        data.background_map_width =
            snapshot.environment->width;
        data.background_map_height =
            snapshot.environment->height;
    } else {
        data.background_map_width = 1024u;
        data.background_map_height = 512u;
    }
}

std::shared_ptr<const BackgroundSamplingDistribution>
build_background_sampling_distribution(
    const std::shared_ptr<LuisaSceneData> &data,
    Stream &stream, const RenderKernelParameters &parameters) {
    const auto env_image_ids = data->virtual_texture_cache
        ? world_surface_image_ids(*data) : std::set<contract::ImageId>{};
    TemporaryDirectTextureScope vt_temp_direct_textures{data, stream, env_image_ids};
    sampling::CyclesBackgroundMapDistribution distribution;
    if (data->background_map_weight > 0.0f) {
        const auto width = data->background_map_width;
        const auto height = data->background_map_height;
        const auto pixel_count =
            static_cast<std::size_t>(width) *
            static_cast<std::size_t>(height);
        auto importance_buffer =
            data->device.create_buffer<float>(
                pixel_count);
        luisa::vector<float> readback(pixel_count);

        const cycles_fast_math::ScopedNativeSfuFastMathGuard fast_math_guard{
            data->tuning.native_sfu_fast_math};
        const ScopedDeviceFeaturesGuard device_features_guard{
            data->device_features};
        Kernel2D evaluate_importance = [data, width, height](
            BufferFloat output, Var<RenderKernelParameters> parameters) noexcept {
            set_block_size(16u, 16u, 1u);
            const auto coordinate = dispatch_id().xy();
            const auto u = (cast<float>(coordinate.x) + 0.5f) / float(width);
            const auto v = (cast<float>(coordinate.y) + 0.5f) / float(height);
            const auto value = evaluate_background_importance(data, parameters, u, v);
            const auto fx = select(0.0f, value.x,
                                   !luisa::compute::dsl::isnan(value.x) &
                                       !luisa::compute::dsl::isinf(value.x));
            const auto fy = select(0.0f, value.y,
                                   !luisa::compute::dsl::isnan(value.y) &
                                       !luisa::compute::dsl::isinf(value.y));
            const auto fz = select(0.0f, value.z,
                                   !luisa::compute::dsl::isnan(value.z) &
                                       !luisa::compute::dsl::isinf(value.z));
            const auto avg_abs =
                (abs(fx) + abs(fy) + abs(fz)) * (1.0f / 3.0f);
            const auto importance =
                avg_abs * sin(3.14159265358979323846f * v);
            output.write(coordinate.y * width + coordinate.x, importance);
        };
#ifdef PSYCLES_COST_MODEL_ENABLE
        evaluate_importance.function()->set_name("environment_importance_eval");
#endif
        auto importance_shader =
            data->device.compile(
                evaluate_importance,
                make_cost_model_option(
                    data->device, "environment_importance_eval"));
        stream
            << importance_shader(
                   importance_buffer, parameters)
                   .dispatch(width, height)
            << importance_buffer.copy_to(
                   luisa::span{readback})
            << synchronize();

        distribution = sampling::
            build_cycles_background_map_distribution_from_importance(
                std::span<const float>{readback.data(), readback.size()},
                width, height);
    } else {
        const Vec3f single_radiance{1.0f, 1.0f, 1.0f};
        distribution =
            sampling::build_cycles_background_map_distribution(
                std::span{&single_radiance, 1u}, 1u, 1u);
    }
    luisa::vector<luisa::float2> conditional;
    conditional.reserve(
        distribution.conditional.size());
    for (const auto entry :
         distribution.conditional) {
        conditional.emplace_back(
            entry.function,
            entry.cumulative);
    }
    luisa::vector<luisa::float2> marginal;
    marginal.reserve(
        distribution.marginal.size());
    for (const auto entry :
         distribution.marginal) {
        marginal.emplace_back(
            entry.function,
            entry.cumulative);
    }
    auto result = std::make_shared<BackgroundSamplingDistribution>();
    result->conditional =
        data->device.create_buffer<luisa::float2>(
            conditional.size());
    result->marginal =
        data->device.create_buffer<luisa::float2>(
            marginal.size());
    stream
        << result->conditional
               .copy_from(luisa::span{conditional})
        << result->marginal
               .copy_from(luisa::span{marginal})
        << synchronize();
    return result;
}

}// namespace psycles::luisa_backend::detail
