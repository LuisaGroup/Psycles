#include "../../../sensors/film/light_pass.h"
#include "../../../shaders/closures/prepare.h"
#include <psycles/render/integrators/transport/trace_schema.h>
#include <psycles/render/integrators/transport/dimensions.h>
#include "../../../schedule/builder.h"
#include "../events/emissive_triangle.h"
#include "surface_emission.h"
#include "../../../surfaces/mixture.h"
#include "../../../schedule/memory/ooc/accel_cache.h"
#include "../../../schedule/memory/vt/cache.h"

#include <psycles/render/samplers/address.h>
#include <psycles/platform/transform.h>
#include <psycles/render/shaders/context/shader.h>

#include <utility>

namespace psycles::render::detail {
namespace trace_schema = integrators::transport::trace;
namespace {

class SurfaceShadingStageImpl final : public SurfaceShadingStage {

  private:
    SurfaceShadingStageOptions _options;
    std::shared_ptr<
        const EmissiveTriangleComponent>
        _emissive_triangle{
            make_emissive_triangle_component()};

  public:
    explicit SurfaceShadingStageImpl(SurfaceShadingStageOptions options) noexcept
        : _options{std::move(options)} {}

    SurfaceShadingState
    emit(SurfaceGeometryContext &surface,
         Bool *sample_terminated_out = nullptr) const noexcept override {
        auto &bounce = surface.bounce;
        auto &sample = bounce.sample;
        auto &invocation = sample.invocation;
        const auto &config = invocation.config;
        const auto &scene = config.scene;
        const auto &kernel_parameters = invocation.parameters;
        auto &surface_tag = surface.surface_tag;
        auto &point = surface.point;
        auto &hit = bounce.hit;
        auto &ray = sample.ray;
        auto &cycles_surface_shader = surface.cycles_surface_shader;
        auto &cycles_object_index = surface.cycles_object_index;
        auto &cycles_primitive_index =
            surface.cycles_primitive_index;
        auto &path_step = bounce.path_step;
        auto &throughput = sample.throughput;
        auto &path_depth = sample.path_depth;
        const auto terminate_on_next_surface =
            sample.terminate_on_next_surface_requested();
        auto &ray_events = sample.ray_events;
        auto &transparent_depth = sample.transparent_depth;
        auto &continuation_probability = sample.continuation_probability;
        auto &cycles_rng_offset = sample.cycles_rng_offset;
        auto &cycles_path_visibility = sample.cycles_path_visibility;
        auto &path_flags = sample.path_flags;
        auto &diffuse_depth = sample.diffuse_depth;
        auto &glossy_depth = sample.glossy_depth;
        auto &transmission_depth = sample.transmission_depth;
        const auto next_event_estimation = config.next_event_estimation;
        const auto path_trace_enabled = config.path_trace_enabled;
        std::shared_ptr<PopulatedSurfaceShader> populated_surface;
        auto trace_write_event = [&](UInt event,
                                     trace_schema::EventSlot slot,
                                     Float3 value) noexcept {
            sample.trace_write_event(event, slot, value);
        };
        auto trace_write_closure = [&](UInt event,
                                       std::uint32_t closure,
                                       std::uint32_t field,
                                       Float3 value) noexcept {
            sample.trace_write_closure(event, closure, field, value);
        };
        auto trace_uint32 = [&](UInt value) noexcept {
            return sample.trace_uint32(value);
        };
        // Emission eligibility consumes SD_EMISSION even in forward-only
        // rendering without diagnostics. Unused flag projections are dead
        // expressions and remain available for ordinary compiler pruning.
        const auto include_runtime_flags = Bool{true};
        const auto include_aov =
            (!bounce.subsurface_exit) & (path_depth == 0u);
        const auto &population_component =
            _options.population ? _options.population
                                : config.surfaces.population;
        LUISA_ASSERT(population_component != nullptr,
                     "Native surface shading requires a population component.");
        {
            const auto emission_reflective_caustics =
                Bool{config.reflective_caustics} |
                ((point.ray_visibility &
                  scene::visibility_bit(
                      scene::RayVisibility::diffuse)) == 0u);
            const SurfacePopulationQuery population_query{
                .emission_reflective_caustics =
                    emission_reflective_caustics,
                .reflective_caustics =
                    surface.path_surface_query.reflective_caustics,
                .refractive_caustics =
                    surface.path_surface_query.refractive_caustics,
                .glossy_filter_roughness =
                    surface.path_surface_query.glossy_filter_roughness,
                .include_runtime_flags = include_runtime_flags,
                .include_aov = include_aov};
            const PathSurfaceAmbientOcclusionContext ao_ctx{
                .traversal = _options.traversal,
                .source = {.object = surface.traversal_source_object(),
                           .primitive = cycles_primitive_index},
                .sampler = config.sampler.get(),
                .sample_index = sample.sample_index,
                .rng_hash = sample.rng_hash,
                .rng_offset = sample.cycles_rng_offset,
                .minimum_bsdf_pdf = sample.minimum_bsdf_pdf,
                .ooc_miss_geometry = sample.ooc_miss_geometry};
            populated_surface = population_component->populate(
                {.surface_tag = surface_tag,
                 .point = point,
                 .query = population_query,
                 .cycles_surface_shader = cycles_surface_shader,
                 .cycles_object_index = cycles_object_index,
                 .cycles_primitive_index = cycles_primitive_index,
                 .primitive_type = surface.cycles_primitive_type,
                 .ray_origin = sample.ray->origin(),
                 .ray_position_differential = surface.differential_radius,
                 .ray_direction_differential = sample.ray_dD,
                 .path_flags = sample.path_flags,
                 .portal_depth = sample.portal_depth,
                 .diffusion_table = sample.pending_subsurface_hit.diffusion_table,
                 .sample_index = sample.sample_index,
                 .rng_hash = sample.rng_hash,
                 .rng_offset = sample.cycles_rng_offset,
                 .parameters = kernel_parameters,
                 .camera_projection = config.camera.projection,
                 .ambient_occlusion =
                     _options.traversal ? &ao_ctx : nullptr,
                 .cycles_shader_flags =
                     surface.cycles_shader_flags
                         ? std::optional<Expr<std::uint32_t>>{
                               *surface.cycles_shader_flags}
                         : std::nullopt,
                 .cycles_object_flags =
                     surface.cycles_object_flags
                         ? std::optional<Expr<std::uint32_t>>{
                               *surface.cycles_object_flags}
                         : std::nullopt,
                 .may_filter_glossy = config.has_filter_glossy,
                 .record_sms_eligibility = config.tracks_caustic_receivers(),
                 .vt_miss_page = sample.vt_miss_page,
                 .spectrum = config.spectrum.get(),
                 .wavelengths = sample.sampled_wavelengths(),
                 .partition_hit =
                     surface.bounce.partition_hit
                         ? &*surface.bounce.partition_hit
                         : nullptr});
        }
        LUISA_ASSERT(populated_surface != nullptr,
                     "Native surface population returned null.");
        UInt cycles_surface_runtime_flags = 0u;
        Float3 bsdf_sample = make_float3(0.0f);
        Float3 final_shading_normal = point.shading_normal;
        const auto commit_surface_post_populate = [&]() noexcept {
        if (config.texture_lod_pixel_buffer != nullptr &&
            config.texture_lod_stat_buffer != nullptr) {
            const auto native_lod = populated_surface->native_surface_state();
            if (native_lod.has_value()) {
                const auto &sd_lod = native_lod->shader_data;
                $if(sd_lod.lod_sample_count > 0u) {
                    const Bool is_primary =
                        (!bounce.subsurface_exit) & (path_depth == 0u);
                    const Float cnt_f = cast<float>(sd_lod.lod_sample_count);
                    const UInt full_px =
                        invocation.full_y * kernel_parameters.full_width +
                        invocation.full_x;
                    const UInt slot_base =
                        full_px * 4u + select(2u, 0u, is_primary);
                    {
                        auto dst0 = (*config.texture_lod_pixel_buffer)
                                        ->atomic(slot_base + 0u);
                        dst0.x.fetch_add(sd_lod.lod_continuous_sum);
                        dst0.y.fetch_add(sd_lod.lod_requested_sum);
                        dst0.z.fetch_add(sd_lod.lod_sampled_sum);
                        dst0.w.fetch_add(cnt_f);
                    }
                    {
                        auto dst1 = (*config.texture_lod_pixel_buffer)
                                        ->atomic(slot_base + 1u);
                        dst1.x.fetch_add(sd_lod.lod_aniso_sum);
                        dst1.y.fetch_add(sd_lod.lod_tap_sum);
                        $if(sd_lod.lod_abs_diff_max > 0.0f) {
                            dst1.z.fetch_add(sd_lod.lod_abs_diff_max);
                        };
                        $if(sd_lod.lod_mismatch_count > 0u) {
                            dst1.w.fetch_add(
                                cast<float>(sd_lod.lod_mismatch_count));
                        };
                    }
                    const Float mean_req = sd_lod.lod_requested_sum / cnt_f;
                    const Float mean_samp = sd_lod.lod_sampled_sum / cnt_f;
                    const UInt shard_base = (full_px & 63u) * 66u;
                    const UInt req_bin = cast<luisa::uint>(
                        clamp(floor(mean_req + 0.5f), 0.0f, 15.0f));
                    const UInt samp_bin = cast<luisa::uint>(
                        clamp(floor(mean_samp + 0.5f), 0.0f, 15.0f));
                    const UInt pri_off = select(32u, 0u, is_primary);
                    (*config.texture_lod_stat_buffer)
                        ->atomic(shard_base + pri_off + req_bin)
                        .fetch_add(sd_lod.lod_sample_count);
                    (*config.texture_lod_stat_buffer)
                        ->atomic(shard_base + pri_off + 16u + samp_bin)
                        .fetch_add(sd_lod.lod_sample_count);
                    $if(sd_lod.lod_abs_diff_max > 0.0f) {
                        const UInt diff_idx =
                            shard_base + select(65u, 64u, is_primary);
                        (*config.texture_lod_stat_buffer)
                            ->atomic(diff_idx)
                            .fetch_max(
                                sd_lod.lod_abs_diff_max.as<luisa::uint>());
                    };
                };
            }
        }
        {
            namespace abi = compiler::svm;
            bool scene_may_have_holdout = true;
            if (scene->shader_runtime != nullptr &&
                scene->shader_runtime->objects != nullptr &&
                scene->shader_runtime->objects->image.valid) {
                const bool any_shader_holdout =
                    _options.may_have_holdout &&
                    (!scene->shader_runtime->compilation.table.valid ||
                     scene->shader_runtime->compilation.table
                         .usage_for(abi::SHADER_TYPE_SURFACE)
                         .node_types_used[abi::NODE_CLOSURE_HOLDOUT]);
                const bool any_object_holdout = std::any_of(
                    scene->shader_runtime->objects->image.object_flags.begin(),
                    scene->shader_runtime->objects->image.object_flags.end(),
                    [](std::uint32_t f) noexcept {
                        return (f & unsigned(abi::SD_OBJECT_HOLDOUT_MASK)) != 0u;
                    });
                scene_may_have_holdout = any_shader_holdout || any_object_holdout;
            }
            if (scene_may_have_holdout) {
                const auto native = populated_surface->native_surface_state();
                LUISA_ASSERT(native.has_value(), "Holdout requires retained ShaderData.");
                auto &sd = native->shader_data;
                // integrate_surface skips holdout at a BSSRDF exit. For ordinary
                // events this precedes emission and the termination/roulette edge.
                $if(!bounce.subsurface_exit &
                    (((sd.flag & unsigned(abi::SD_HOLDOUT)) != 0u) |
                     ((sd.object_flag & unsigned(abi::SD_OBJECT_HOLDOUT_MASK)) != 0u)) &
                    ((path_flags & integrators::transport::state::flag_transparent_background) != 0u)) {
                    const auto weight = shaders::closure::apply_holdout(sd);
                    if (sample.is_spectral()) {
                        const auto weight_spec =
                            sample.spectrum().decode_reflectance(
                                weight, sample.effective_wavelengths());
                        const auto weighted = weight_spec * throughput;
                        sample.accumulate_transparency(
                            average(weighted,
                                    sample.spectral_secondary_terminated()));
                    } else {
                        const auto weighted = weight * throughput.vec3();
                        sample.accumulate_transparency((weighted.x + weighted.y + weighted.z) * (1.0f / 3.0f));
                    }
                    if (sample_terminated_out == nullptr) {
                        $if(all(weight == make_float3(1.0f))) { $break; };
                    } else {
                        $if(all(weight == make_float3(1.0f))) {
                            *sample_terminated_out = true;
                        };
                    }
                };
            }
        }
        const auto emit_post_holdout = [&]() noexcept {
        const auto preparation = populated_surface->preparation();
        final_shading_normal = preparation.shading_normal;
        $if(bounce.subsurface_exit) {
          path_flags &= ~integrators::transport::state::flag_subsurface;
        };
        if (config.surface_closure_count_histogram_enabled) {
            sample.record_surface_closure_count(
                UInt{populated_surface->closure_count()});
        }
        surface.set_evaluated_shadow_shading_normal(
            preparation.shading_normal);
        if (_options.may_have_emission || path_trace_enabled) {
            emit_surface_emission(surface, preparation, *_emissive_triangle);
        }

        // PATH_RAY_TERMINATE_ON_NEXT_SURFACE still records
        // surface emission, then stops before data passes, direct
        // lighting, or another closure sample.
        if (sample_terminated_out == nullptr) {
            $if(terminate_on_next_surface & !bounce.subsurface_exit) {
                $break;
            };
        } else {
            $if(terminate_on_next_surface & !bounce.subsurface_exit) {
                *sample_terminated_out = true;
            };
        }

        const auto emit_post_roulette = [&]() noexcept {
        // INTERSECT_CLOSEST already made Cycles' continuation decision after
        // the endpoint became known. Surface emission above remains visible;
        // surviving paths are renormalized only now, before further shading.
        $if(!bounce.subsurface_exit) {
            $if(continuation_probability != 1.0f) {
                throughput /= continuation_probability;
            };

            // Cycles writes camera data passes only at the entry surface.
            // A BSSRDF exit skips them along with duplicate roulette.
            $if(path_depth == 0u) {
                const auto &aov = preparation.aov;
                const Float3 throughput_aov =
                    sample.is_spectral() ? sample.reflectance_to_rgb(throughput)
                                         : throughput.vec3();
                sample.accumulate_albedo_pass(
                    throughput_aov * aov.albedo);
                sample.accumulate_light_pass(
                    LightPassBuffer::glossy_color,
                    throughput_aov * aov.glossy_albedo);
                sample.accumulate_light_pass(
                    LightPassBuffer::transmission_color,
                    throughput_aov * aov.transmission_albedo);
                auto surface_alpha = clamp(
                    make_float3(1.0f) - aov.transparency,
                    make_float3(0.0f),
                    make_float3(1.0f));
                auto average_alpha =
                    (surface_alpha.x + surface_alpha.y + surface_alpha.z) *
                    (1.0f / 3.0f);
                auto writes_normal =
                    (!sample.single_pass_recorded()) &
                    ((kernel_parameters.pass_alpha_threshold == 0.0f) |
                     (average_alpha >=
                      kernel_parameters.pass_alpha_threshold));
                // Keep the native data-pass predicate around the reduction
                // and film write. Passing a selected zero to the accumulator
                // still records three atomic fetch_add operations in atomic
                // film mode for rejected alpha/single-pass lanes.
                $if(writes_normal) {
                    // The non-antialiased data pass is written once. Later
                    // samples (including subsequent batches) do not dilute Z.
                    // A transparent hit below the pass threshold has not
                    // claimed the pixel, so the next surface is still eligible.
                    if (config.camera_depth_pass) {
                        $if(sample.sample_index == 0u) {
                            // Psycles cameras look down local -Z. Using the
                            // actual world-space hit also handles near clipping
                            // and the offset aperture of a thin lens.
                            const Float depth = config.camera.projection == CameraProjection::panorama
                                ? length(point.position - kernel_parameters.camera_transform[3u].xyz())
                                : -platform::transform::point(kernel_parameters.camera_inverse_transform,
                                                           point.position).z;
                            if (invocation.film_accumulation == PathFilmAccumulation::atomic) {
                                if (config.diagnostic_aovs_enabled) {
                                    invocation.diagnostic_aovs.atomic(invocation.pixel * config.diagnostic_stride()).w.fetch_add(depth);
                                } else {
                                    invocation.diagnostic_aovs.atomic(invocation.pixel >> 2u)
                                        [invocation.pixel & 3u].fetch_add(depth);
                                }
                            } else {
                                invocation.diagnostic_geom_normal_sum.w += depth;
                            }
                        };
                    }
                    sample.accumulate_normal_pass(aov.normal);
                    if (config.camera_position_pass) {
                        sample.accumulate_position_pass(point.position);
                    }
                    if (config.diagnostic_aovs_enabled) {
                        sample.accumulate_diagnostic_aovs(
                            point.geometric_normal,
                            make_float4(
                                cast<float>(point.instance_id + 1u),
                                cast<float>(point.geometry_index + 1u),
                                1.0f,
                                1.0f));
                    }
                    path_flags |=
                        integrators::transport::state::flag_single_pass_done;
                };
            };
        };

        // Photon-only scenes also evaluate the receiver BSDF without NEE.
        if (next_event_estimation || path_trace_enabled || config.photon_map) {
            cycles_surface_runtime_flags = preparation.runtime_flags;
        }
        if (path_trace_enabled) {
            bsdf_sample = sample.surface_bsdf_sample();
        }
        if (path_trace_enabled) {
            // Cycles' diagnostic trace observes PRNG_LIGHT even when NEE
            // will be rejected. Record only the pure tuple here, never an
            // emitter-distribution lookup or a light-tree walk for tracing.
            const auto light_sample = config.sampler->sample_3d(
                sample.sample_index, sample.rng_hash,
                samplers::path_state_dimension(
                    cycles_rng_offset, psycles::render::integrators::transport::light_dimension));
            const auto light_terminate_sample = config.sampler->sample_1d(
                sample.sample_index, sample.rng_hash,
                samplers::path_state_dimension(
                    cycles_rng_offset, psycles::render::integrators::transport::light_terminate_dimension));
            const auto terminate_sample =
                sample.continuation_terminate_sample();
            const auto closure_summary = populated_surface->closure_trace(
                0u, surface.path_surface_query);
            trace_write_event(path_step,
                              trace_schema::EventSlot::state_depth,
                              make_float3(cast<float>(path_step),
                                          cast<float>(cycles_rng_offset),
                                          cast<float>(path_depth)));
            trace_write_event(path_step,
                              trace_schema::EventSlot::state_lobes,
                              make_float3(cast<float>(transparent_depth),
                                          cast<float>(diffuse_depth),
                                          cast<float>(glossy_depth)));
            trace_write_event(
                path_step,
                trace_schema::EventSlot::state_visibility,
                make_float3(cast<float>(transmission_depth),
                            trace_uint32(cycles_path_visibility).xy()));
            trace_write_event(path_step,
                              trace_schema::EventSlot::state_flags,
                              make_float3(trace_uint32(path_flags).xy(),
                                          continuation_probability));
            trace_write_event(path_step,
                              trace_schema::EventSlot::throughput,
                              sample.is_spectral()
                                  ? sample.reflectance_to_rgb(throughput)
                                  : throughput.vec3());
            trace_write_event(
                path_step, trace_schema::EventSlot::ray_p, ray->origin());
            trace_write_event(path_step,
                              trace_schema::EventSlot::ray_d,
                              ray->direction());
            trace_write_event(path_step,
                              trace_schema::EventSlot::ray_range,
                              make_float3(ray->t_min(), ray->t_max(), 0.5f));
            trace_write_event(path_step,
                              trace_schema::EventSlot::isect_coord,
                              make_float3(hit->committed_ray_t,
                                          point.barycentric));
            trace_write_event(path_step,
                              trace_schema::EventSlot::isect_id,
                              make_float3(cast<float>(cycles_object_index),
                                          cast<float>(cycles_primitive_index),
                                          1.0f));
            trace_write_event(
                path_step,
                trace_schema::EventSlot::surface_meta,
                make_float3(trace_uint32(cycles_surface_shader).xy(),
                            cast<float>(closure_summary.count)));
            trace_write_event(
                path_step,
                trace_schema::EventSlot::surface_flags,
                make_float3(trace_uint32(
                                populated_surface->native_shader_data_flags()).xy(),
                            0.0f));
            trace_write_event(path_step,
                              trace_schema::EventSlot::surface_p,
                              point.position);
            trace_write_event(path_step,
                              trace_schema::EventSlot::surface_ng,
                              point.geometric_normal);
            trace_write_event(path_step,
                              trace_schema::EventSlot::surface_n,
                              preparation.shading_normal);
            trace_write_event(
                path_step,
                trace_schema::EventSlot::random_scalars,
                make_float3(
                    terminate_sample,
                    select(0.0f,
                           light_terminate_sample,
                           kernel_parameters.light_inv_rr_threshold > 0.0f),
                    0.0f));
            trace_write_event(path_step,
                              trace_schema::EventSlot::random_light,
                              light_sample);
            trace_write_event(path_step,
                              trace_schema::EventSlot::random_bsdf,
                              bsdf_sample);
            for (auto closure_index = 0u;
                 closure_index < trace_schema::max_closures;
                 ++closure_index) {
                const auto closure = populated_surface->closure_trace(
                    closure_index, surface.path_surface_query);
                $if(closure.valid) {
                    trace_write_closure(path_step,
                                        closure_index,
                                        0u,
                                        make_float3(cast<float>(closure.index),
                                                    cast<float>(closure.type),
                                                    closure.sample_weight));
                    trace_write_closure(
                        path_step, closure_index, 1u, closure.weight);
                    trace_write_closure(
                        path_step, closure_index, 2u, closure.normal);
                };
            }
        }
        };
        if (sample_terminated_out == nullptr) {
            $if(!bounce.subsurface_exit & (continuation_probability == 0.0f)) {
                $break;
            };
            emit_post_roulette();
        } else {
            $if(!bounce.subsurface_exit & (continuation_probability == 0.0f)) {
                *sample_terminated_out = true;
            };
            $if(!*sample_terminated_out) {
                emit_post_roulette();
            };
        }
        };
        if (sample_terminated_out == nullptr) {
            emit_post_holdout();
        } else {
            $if(!*sample_terminated_out) {
                emit_post_holdout();
            };
        }
        };
        if (sample.vt_miss_page != nullptr &&
            sample.ooc_miss_geometry != nullptr) {
            $if((*sample.vt_miss_page == vt_invalid_page) &
                (*sample.ooc_miss_geometry == ooc_invalid_geometry)) {
                commit_surface_post_populate();
            };
        } else if (sample.vt_miss_page != nullptr) {
            $if(*sample.vt_miss_page == vt_invalid_page) {
                commit_surface_post_populate();
            };
        } else if (sample.ooc_miss_geometry != nullptr) {
            $if(*sample.ooc_miss_geometry == ooc_invalid_geometry) {
                commit_surface_post_populate();
            };
        } else {
            commit_surface_post_populate();
        }

        return {std::move(cycles_surface_runtime_flags),
                std::move(bsdf_sample),
                std::move(final_shading_normal),
                std::move(populated_surface)};
    }
};

} // namespace

std::unique_ptr<SurfaceShadingStage>
make_surface_shading_stage(SurfaceShadingStageOptions options) {
    return std::make_unique<SurfaceShadingStageImpl>(std::move(options));
}

} // namespace psycles::render::detail
