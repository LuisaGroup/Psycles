#include <psycles/core/constants.h>
#include "environment.h"
#include "../schedule/memory/ooc/accel_cache.h"

#include "../shaders/context/emission.h"
#include "../schedule/memory/vt/cache.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <set>
#include <string_view>

#include <psycles/render/lights/background_sampling.h>
#include <psycles/platform/cost_model.h>
#include <psycles/platform/fast_math.h>
#include <psycles/render/shaders/nodes/nishita.h>
#include <psycles/platform/device_features.h>
#include <psycles/render/lights/background_distribution.h>

namespace psycles::render::detail {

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

// D3D12 caps one dimension of a 1D compute dispatch at 65,535 thread groups.
constexpr std::uint32_t background_cdf_block_size = 256u;
constexpr std::uint32_t background_cdf_max_blocks = 65535u;

// Kill switch for A/B verification of the device-built environment CDF.
// Enabled by default; PSYCLES_GPU_ENV_CDF=0 restores the scalar importance
// readback and host-side CDF construction.
[[nodiscard]] bool gpu_environment_cdf_enabled() noexcept {
    const auto *value = std::getenv("PSYCLES_GPU_ENV_CDF");
    return value == nullptr || std::string_view{value} != "0";
}

// One 256-thread block builds the 1D exclusive CDF for `count` non-negative
// weights (one conditional row, or the marginal distribution). `fetch(i)`
// returns element i's unscaled weight; `store(i, weight, cdf)` writes the
// element with its normalized exclusive cumulative; `store_sentinel(total)`
// writes the trailing (total, 1) entry. All 256 threads must call this with
// block-uniform control flow: every sync_block() below is unconditional.
template<typename Fetch, typename Store, typename StoreSentinel>
void build_background_cdf_block_256(
    const UInt &count, const Float &inv_count,
    std::uint32_t ws, std::uint32_t warp_shift, std::uint32_t warp_mask,
    std::uint32_t num_warps,
    const luisa::compute::Shared<float> &warp_sums,
    const luisa::compute::Shared<float> &block_scalar,
    Fetch &&fetch, Store &&store, StoreSentinel &&store_sentinel) noexcept {

    const auto tid = luisa::compute::thread_x();
    const auto warp_id = tid >> warp_shift;
    const auto lane_id = tid & warp_mask;

    // Pass 1: total = sum_{i} weight(i) * inv_count, matching the host
    // builder's accumulation of previous.function / float(width|height).
    Float local_sum = 0.0f;
    $for (x, tid, count, background_cdf_block_size) {
        local_sum += fetch(x) * inv_count;
    };
    const auto warp_total =
        luisa::compute::warp_active_sum(local_sum);
    $if (lane_id == ws - 1u) {
        warp_sums.write(warp_id, warp_total);
    };
    luisa::compute::sync_block();
    // Thread 0 folds the warp totals in warp order. At most 128 warps
    // (SIMD W2) and 16 or fewer for GPU wave sizes, so a serial fold costs
    // nothing here and keeps one code path for every supported warp size.
    $if (tid == 0u) {
        Float total = 0.0f;
        $for (w, num_warps) {
            total += warp_sums.read(w);
        };
        block_scalar.write(0u, total);
    };
    luisa::compute::sync_block();
    const auto total = block_scalar.read(0u);
    const auto inv_total =
        select(0.0f, 1.0f / total, total > 0.0f);
    $if (tid == 0u) {
        store_sentinel(total);
    };

    // Pass 2: block-uniform chunked exclusive prefix scan. `warp_sums` is
    // double buffered so consecutive chunks alternate halves; the two
    // barriers per chunk order each half's warp totals, offsets, and reads.
    const auto chunk_count =
        (count + (background_cdf_block_size - 1u)) / background_cdf_block_size;
    Float running_prefix = 0.0f;
    $for (chunk, chunk_count) {
        const auto x = chunk * background_cdf_block_size + tid;
        const auto in_bounds = x < count;
        Float weight = 0.0f;
        $if (in_bounds) {
            weight = fetch(x);
        };
        const auto value = weight * inv_count;
        const auto lane_prefix =
            luisa::compute::warp_prefix_sum(value);
        const auto buffer_offset = (chunk & 1u) * num_warps;
        $if (lane_id == ws - 1u) {
            warp_sums.write(buffer_offset + warp_id, lane_prefix + value);
        };
        luisa::compute::sync_block();
        // Sequential exclusive warp offsets keep the scan monotone across
        // warp and chunk boundaries regardless of the device warp-scan
        // rounding order.
        $if (tid == 0u) {
            Float chunk_total = 0.0f;
            $for (w, num_warps) {
                const auto warp_value =
                    warp_sums.read(buffer_offset + w);
                warp_sums.write(buffer_offset + w, chunk_total);
                chunk_total += warp_value;
            };
            block_scalar.write(0u, chunk_total);
        };
        luisa::compute::sync_block();
        // Add lane_prefix before running_prefix so a warp's first element is
        // never rounded below the previous warp's last element.
        const auto exclusive =
            running_prefix +
            (warp_sums.read(buffer_offset + warp_id) + lane_prefix);
        $if (in_bounds) {
            // Clamp against fast-math reciprocal rounding so the cumulative
            // remains a valid [0, 1] monotone lookup table.
            const auto normalized =
                clamp(exclusive * inv_total, 0.0f, 1.0f);
            const auto cdf =
                select(0.0f, normalized, (x != 0u) & (total > 0.0f));
            store(x, weight, cdf);
        };
        running_prefix += block_scalar.read(0u);
    };
    // Quiesce shared state before the caller reuses these arrays for another
    // row of the same block.
    luisa::compute::sync_block();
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
            const auto u = fract((core::pi - atan2(direction.y, direction.x)) / (2.0f * core::pi));
            const auto half_texel_y = 0.5f / std::max(scene->environment_height, 1u);
            const auto v = clamp(acos(clamp(direction.z, -1.0f, 1.0f)) / core::pi,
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
    // One bake ray per original point-sampled texel. In particular, a
    // sub-degree solar disc must not disappear between lat-long samples.
    const auto ray = scene->background_equal_area_frame
        ? CyclesSvmBackgroundBakeRay{
              equal_area::world_direction(*scene->background_equal_area_frame,
                                          make_float2(u, v)), 0.0f}
        : cycles_svm_background_bake_ray(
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

namespace {

[[nodiscard]] auto make_background_importance_kernel(
    const std::shared_ptr<LuisaSceneData> &data,
    std::uint32_t width, std::uint32_t height) noexcept {
    Kernel2D kernel =
        [data, width, height](
            BufferFloat output,
            Var<RenderKernelParameters> parameters) noexcept {
            set_block_size(16u, 16u, 1u);
            const auto coordinate = dispatch_id().xy();
            if (data->background_equal_area_frame && width < data->background_equal_area_source_width) {
                const auto weight = background_sampling::integrated_importance(
                    coordinate, data->background_equal_area_source_width, width,
                    [&](UInt x, UInt y) noexcept {
                        const auto uv = (make_float2(cast<float>(x), cast<float>(y)) + 0.5f) /
                                        float(data->background_equal_area_source_width);
                        const auto value = abs(evaluate_background_importance(data, parameters, uv.x, uv.y));
                        return (value.x + value.y + value.z) * (1.0f / 3.0f);
                    });
                output.write(coordinate.y * width + coordinate.x, weight);
                return;
            }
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
            const Float importance = data->background_equal_area_frame
                ? Float{avg_abs}
                : Float{avg_abs * sin(3.14159265358979323846f * v)};
            // Match lights::sanitize_importance: keep finite, strictly
            // positive weights so device and host CDF builders agree.
            const auto finite =
                !luisa::compute::dsl::isnan(importance) &
                !luisa::compute::dsl::isinf(importance);
            const auto sanitized =
                select(0.0f, importance, finite & (importance > 0.0f));
            output.write(coordinate.y * width + coordinate.x, sanitized);
        };
    return kernel;
}

// Translation is irrelevant for an infinite source. Non-rigid frames
// would require a direction-dependent solid-angle conversion.
[[nodiscard]] bool preserves_solid_angle(const Mat4f &frame) noexcept {
    const auto &m = frame.elements;
    for (unsigned i = 0u; i < 3u; ++i) {
        for (unsigned j = 0u; j <= i; ++j) {
            float dot_product = 0.0f;
            for (unsigned k = 0u; k < 3u; ++k) {
                dot_product += m[i * 4u + k] * m[j * 4u + k];
            }
            const float expected = i == j ? 1.0f : 0.0f;
            if (!std::isfinite(dot_product) || std::abs(dot_product - expected) > 1.e-5f) {
                return false;
            }
        }
    }
    return true;
}

}// namespace

void configure_background_sampling(
    LuisaSceneData &data,
    const SceneSnapshot &snapshot,
    bool include_environment) noexcept {
    data.background_equal_area_frame.reset();
    data.background_equal_area_source_width = 0u;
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

    const auto n = snapshot.world_sample_map_resolution;
    if (snapshot.world_equal_area_frame && data.background_map_weight > 0.0f &&
        data.background_portal_weight == 0.0f && data.background_guided_sun_weight == 0.0f &&
        n > 0u && std::uint64_t(n) * (std::uint64_t(n) + 1u) <= UINT32_MAX &&
        preserves_solid_angle(*snapshot.world_equal_area_frame)) {
        data.background_equal_area_frame = snapshot.world_equal_area_frame;
        data.background_equal_area_source_width = n;
        auto plan = data.vram_plan.stage_d_inputs;
        plan.environment_cdf = {};
        const auto other = build_stage_lifetime_ledger(0u, 0u, 0u, {}, plan).stage_d_steady_bytes();
        const auto telemetry = query_planner_budget_telemetry(data.device);
        const auto budget = compute_steady_local_ceiling(telemetry);
        // Only shrink a proposal when we actually have usable telemetry.
        // Retain at least the budget used by the standard fallback distribution.
        const auto room = telemetry.local_usage_bytes && telemetry.local_budget_bytes
            ? saturating_sub_u64(budget.live_headroom_bytes, other)
            : UINT64_MAX;
        constexpr auto fallback_bytes = 12ull * 1024u * 512u;
        const auto side = fit_equal_area_cdf(n, std::max<std::uint64_t>(room, fallback_bytes));
        data.background_map_width = data.background_map_height = side;
        LUISA_INFO("Equal-area environment importance: source={} grid={} bytes={} scratch={}",
                   n, side, equal_area_cdf_memory(side).resident, equal_area_cdf_memory(side).temporary);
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
    auto result = std::make_shared<BackgroundSamplingDistribution>();
    const auto ws =
        static_cast<std::uint32_t>(data->device.compute_warp_size());
    // Scalar CPU devices (ws == 1) and warp sizes that do not tile the
    // 256-thread block keep the host-side builder; GPU wave/simd widths
    // (16/32/64, SIMD W8/W4/W2) build the full 2D CDF on device with zero
    // importance or CDF readback.
    const bool use_gpu_cdf =
        data->background_map_weight > 0.0f &&
        gpu_environment_cdf_enabled() &&
        ws >= 2u && ws <= 64u &&
        (ws & (ws - 1u)) == 0u &&
        (background_cdf_block_size % ws) == 0u;
    if (use_gpu_cdf) {
        const auto width = data->background_map_width;
        const auto height = data->background_map_height;
        const auto pixel_count =
            static_cast<std::size_t>(width) *
            static_cast<std::size_t>(height);
        auto importance_buffer =
            data->device.create_buffer<float>(pixel_count);
        result->conditional =
            data->device.create_buffer<luisa::float2>(
                (static_cast<std::size_t>(width) + 1u) *
                static_cast<std::size_t>(height));
        result->marginal =
            data->device.create_buffer<luisa::float2>(
                static_cast<std::size_t>(height) + 1u);

        const platform::fast_math::ScopedNativeSfuFastMathGuard fast_math_guard{
            data->tuning.native_sfu_fast_math};
        const platform::ScopedDeviceFeaturesGuard device_features_guard{
            data->device_features};
        auto evaluate_importance =
            make_background_importance_kernel(data, width, height);
        const std::uint32_t warp_shift =
            static_cast<std::uint32_t>(std::countr_zero(ws));
        const std::uint32_t warp_mask = ws - 1u;
        const std::uint32_t num_warps =
            background_cdf_block_size / ws;

        Kernel1D build_conditional_cdf =
            [ws, warp_shift, warp_mask, num_warps](
                BufferFloat importance,
                luisa::compute::BufferFloat2 conditional,
                UInt width, UInt height) noexcept {
                set_block_size(background_cdf_block_size);
                luisa::compute::Shared<float> warp_sums{2u * num_warps};
                luisa::compute::Shared<float> block_scalar{1u};
                const auto inv_width = 1.0f / cast<float>(width);
                const UInt grid_stride =
                    luisa::compute::dispatch_size_x() /
                    background_cdf_block_size;
                UInt y = luisa::compute::block_x();
                $while (y < height) {
                    const auto row_pixel_offset = y * width;
                    const auto row_offset = y * (width + 1u);
                    build_background_cdf_block_256(
                        width, inv_width, ws, warp_shift, warp_mask, num_warps,
                        warp_sums, block_scalar,
                        [&](const UInt &x) noexcept -> Float {
                            return importance.read(row_pixel_offset + x);
                        },
                        [&](const UInt &x, const Float &weight,
                            const Float &cdf) noexcept {
                            conditional.write(
                                row_offset + x, make_float2(weight, cdf));
                        },
                        [&](const Float &total) noexcept {
                            conditional.write(
                                row_offset + width, make_float2(total, 1.0f));
                        });
                    $if (height - y <= grid_stride) { $break; };
                    y += grid_stride;
                };
            };

        Kernel1D build_marginal_cdf =
            [ws, warp_shift, warp_mask, num_warps](
                luisa::compute::BufferFloat2 conditional,
                luisa::compute::BufferFloat2 marginal,
                UInt width, UInt height) noexcept {
                set_block_size(background_cdf_block_size);
                luisa::compute::Shared<float> warp_sums{2u * num_warps};
                luisa::compute::Shared<float> block_scalar{1u};
                const auto inv_height = 1.0f / cast<float>(height);
                const UInt row_stride = width + 1u;
                build_background_cdf_block_256(
                    height, inv_height, ws, warp_shift, warp_mask, num_warps,
                    warp_sums, block_scalar,
                    [&](const UInt &y) noexcept -> Float {
                        const auto row =
                            conditional.read(y * row_stride + width);
                        return row.x;
                    },
                    [&](const UInt &y, const Float &weight,
                        const Float &cdf) noexcept {
                        marginal.write(y, make_float2(weight, cdf));
                    },
                    [&](const Float &total) noexcept {
                        marginal.write(height, make_float2(total, 1.0f));
                    });
            };

#ifdef PSYCLES_COST_MODEL_ENABLE
        evaluate_importance.function()->set_name("environment_importance_eval");
        build_conditional_cdf.function()->set_name("environment_conditional_cdf");
        build_marginal_cdf.function()->set_name("environment_marginal_cdf");
#endif
        auto importance_shader = data->device.compile(
            evaluate_importance,
            platform::make_cost_model_option(
                data->device, "environment_importance_eval"));
        auto conditional_shader = data->device.compile(
            build_conditional_cdf,
            platform::make_cost_model_option(
                data->device, "environment_conditional_cdf"));
        auto marginal_shader = data->device.compile(
            build_marginal_cdf,
            platform::make_cost_model_option(
                data->device, "environment_marginal_cdf"));
        const auto conditional_blocks =
            std::min(height, background_cdf_max_blocks);
        luisa::compute::CommandList commands;
        commands
            << importance_shader(importance_buffer, parameters)
                   .dispatch(width, height)
            << conditional_shader(
                   importance_buffer, result->conditional, width, height)
                   .dispatch(conditional_blocks * background_cdf_block_size)
            << marginal_shader(
                   result->conditional, result->marginal, width, height)
                   .dispatch(background_cdf_block_size);
        stream << commands.commit() << synchronize();
        return result;
    }
    lights::BackgroundDistribution distribution;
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

        const platform::fast_math::ScopedNativeSfuFastMathGuard fast_math_guard{
            data->tuning.native_sfu_fast_math};
        const platform::ScopedDeviceFeaturesGuard device_features_guard{
            data->device_features};
        auto evaluate_importance =
            make_background_importance_kernel(data, width, height);
#ifdef PSYCLES_COST_MODEL_ENABLE
        evaluate_importance.function()->set_name("environment_importance_eval");
#endif
        auto importance_shader =
            data->device.compile(
                evaluate_importance,
                platform::make_cost_model_option(
                    data->device, "environment_importance_eval"));
        stream
            << importance_shader(
                   importance_buffer, parameters)
                   .dispatch(width, height)
            << importance_buffer.copy_to(
                   luisa::span{readback})
            << synchronize();

        distribution = lights::
            build_background_distribution_from_importance(
                std::span<const float>{readback.data(), readback.size()},
                width, height);
    } else {
        const Vec3f single_radiance{1.0f, 1.0f, 1.0f};
        distribution =
            lights::build_background_distribution(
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

}// namespace psycles::render::detail
