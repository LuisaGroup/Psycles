#include "../film/light_pass.h"
#include <psycles/render/transport/dimensions.h>
#include "builder.h"
#include "../shaders/context/emission.h"
#include "../volumes/volume_guiding_filter.h"

#include <psycles/render/lights/analytic_light_sampling.h>
#include <psycles/render/transport/path_state.h>
#include <psycles/render/samplers/sample_dimensions.h>

#include <utility>

namespace psycles::luisa_backend::detail {

PathKernelInvocation
begin_path_kernel(const PathKernelConfig &config,
                  PathFilmAccumulation film_accumulation,
                  UInt local_x,
                  UInt local_y,
                  UInt pixel,
                  const BufferFloat4 &combined,
                  const BufferFloat4 &normal,
                  const BufferFloat4 &albedo,
                  const BufferFloat4 &light_passes,
                  const BufferUInt &sample_count,
                  const BufferFloat4 &volume_guiding_raw,
                  const BufferUInt &volume_guiding_denoised,
                  const BufferFloat4 &path_trace,
                  const BufferFloat4 &diagnostic_aovs,
                  const UInt &sample_first,
                  const BufferFloat &filter_table,
                  const Var<RenderKernelParameters> &parameters) noexcept {
    const auto zero_init_film =
        film_accumulation == PathFilmAccumulation::atomic ||
        film_accumulation == PathFilmAccumulation::warp_reduce;
    const auto film_value = [zero_init_film](
                                const BufferFloat4 &buffer,
                                const UInt &index) noexcept {
        return zero_init_film
                   ? make_float4(0.0f)
                   : buffer.read(index);
    };
    UInt full_x = local_x + parameters.window_x;
    UInt full_y = local_y + parameters.window_y;
    Float4 combined_sum = film_value(combined, pixel);
    Float4 normal_sum = film_value(normal, pixel);
    Float4 albedo_sum = film_value(albedo, pixel);
    Float4 diagnostic_geom_normal_sum =
        config.diagnostic_aovs_enabled
            ? film_value(diagnostic_aovs, pixel * config.diagnostic_stride() + 0u)
            : make_float4(0.0f);
    Float4 diagnostic_object_id_sum =
        config.diagnostic_aovs_enabled
            ? film_value(diagnostic_aovs, pixel * config.diagnostic_stride() + 1u)
            : make_float4(0.0f);
    std::optional<Float4> diagnostic_position_sum;
    if (config.camera_position_pass) {
        diagnostic_position_sum.emplace(
            film_value(diagnostic_aovs, pixel * config.diagnostic_stride() + 2u));
    }
    UInt light_pass_base = pixel * light_pass_buffer_count;
    Float4 diffuse_direct_sum = film_value(light_passes,
        light_pass_base + light_pass_index(LightPassBuffer::diffuse_direct));
    Float4 diffuse_indirect_sum = film_value(light_passes,
        light_pass_base + light_pass_index(LightPassBuffer::diffuse_indirect));
    Float4 glossy_direct_sum = film_value(light_passes,
        light_pass_base + light_pass_index(LightPassBuffer::glossy_direct));
    Float4 glossy_indirect_sum = film_value(light_passes,
        light_pass_base + light_pass_index(LightPassBuffer::glossy_indirect));
    Float4 transmission_direct_sum = film_value(light_passes,
        light_pass_base +
        light_pass_index(LightPassBuffer::transmission_direct));
    Float4 transmission_indirect_sum = film_value(light_passes,
        light_pass_base +
        light_pass_index(LightPassBuffer::transmission_indirect));
    Float4 volume_direct_sum = film_value(light_passes,
        light_pass_base +
        light_pass_index(
            LightPassBuffer::volume_direct));
    Float4 volume_indirect_sum = film_value(light_passes,
        light_pass_base +
        light_pass_index(
            LightPassBuffer::volume_indirect));
    Float4 emission_sum = film_value(light_passes,
        light_pass_base + light_pass_index(LightPassBuffer::emission));
    Float4 environment_sum = film_value(light_passes,
        light_pass_base + light_pass_index(LightPassBuffer::environment));
    Float4 glossy_color_sum = film_value(light_passes,
        light_pass_base + light_pass_index(LightPassBuffer::glossy_color));
    Float4 transmission_color_sum = film_value(light_passes,
        light_pass_base +
        light_pass_index(LightPassBuffer::transmission_color));
    UInt completed = zero_init_film
                         ? 0u
                         : sample_count.read(pixel);
    UInt volume_guiding_raw_base = 0u;
    Float4 volume_guiding_scatter_sum =
        make_float4(0.0f);
    Float4 volume_guiding_transmit_sum =
        make_float4(0.0f);
    Float4 volume_guiding_optical_depth_sum =
        make_float4(0.0f);
    Float3 volume_guiding_scattered_radiance =
        make_float3(0.0f);
    Float3 volume_guiding_transmitted_radiance =
        make_float3(0.0f);
    if (config.volume_state) {
        volume_guiding_raw_base =
            pixel *
            volume_guiding::raw_pixel_stride;
        volume_guiding_scatter_sum =
            film_value(volume_guiding_raw,
                volume_guiding_raw_base +
                volume_guiding::
                    raw_scatter_slot);
        volume_guiding_transmit_sum =
            film_value(volume_guiding_raw,
                volume_guiding_raw_base +
                volume_guiding::
                    raw_transmit_slot);
        volume_guiding_optical_depth_sum =
            film_value(volume_guiding_raw,
                volume_guiding_raw_base +
                volume_guiding::
                    optical_depth_slot);
        const auto denoised_base =
            pixel *
            volume_guiding::
                denoised_pixel_stride;
        volume_guiding_scattered_radiance =
            volume_guiding::decode_rgbe(
                volume_guiding_denoised.read(
                    denoised_base +
                    volume_guiding::
                        denoised_scatter_slot));
        volume_guiding_transmitted_radiance =
            volume_guiding::decode_rgbe(
                volume_guiding_denoised.read(
                    denoised_base +
                    volume_guiding::
                        denoised_transmit_slot));
    }
    SurfaceQuery surface_query{
        .lobe_mask = static_cast<std::uint32_t>(
            contract::event_diffuse | contract::event_glossy |
            contract::event_singular | contract::event_reflection |
            contract::event_transmission | contract::event_transparent),
        .transport_mode =
            static_cast<std::uint32_t>(contract::TransportMode::radiance),
        .glossy_filter_roughness = 0.0f,
        .reflective_caustics = true,
        .refractive_caustics = true};
    return {config,
            film_accumulation,
            combined,
            normal,
            albedo,
            light_passes,
            sample_count,
            volume_guiding_raw,
            volume_guiding_denoised,
            path_trace,
            diagnostic_aovs,
            sample_first,
            filter_table,
            parameters,
            std::move(pixel),
            std::move(local_x),
            std::move(local_y),
            std::move(full_x),
            std::move(full_y),
            std::move(combined_sum),
            std::move(normal_sum),
            std::move(albedo_sum),
            std::move(diagnostic_geom_normal_sum),
            std::move(diagnostic_object_id_sum),
            std::move(diagnostic_position_sum),
            std::move(light_pass_base),
            std::move(diffuse_direct_sum),
            std::move(diffuse_indirect_sum),
            std::move(glossy_direct_sum),
            std::move(glossy_indirect_sum),
            std::move(transmission_direct_sum),
            std::move(transmission_indirect_sum),
            std::move(volume_direct_sum),
            std::move(volume_indirect_sum),
            std::move(emission_sum),
            std::move(environment_sum),
            std::move(glossy_color_sum),
            std::move(transmission_color_sum),
            std::move(completed),
            std::move(volume_guiding_raw_base),
            std::move(volume_guiding_scatter_sum),
            std::move(volume_guiding_transmit_sum),
            std::move(
                volume_guiding_optical_depth_sum),
            std::move(
                volume_guiding_scattered_radiance),
            std::move(
                volume_guiding_transmitted_radiance),
            std::move(surface_query)};
}

Float3 PathKernelInvocation::clamp_contribution(Float3 contribution,
                                                UInt depth) const noexcept {
    return config.light_transport.clamp_light_contribution(
        contribution,
        depth,
        parameters.sample_clamp_direct,
        parameters.sample_clamp_indirect);
}

Float3 PathKernelInvocation::
clamp_emission_contribution(
    Float3 contribution,
    UInt path_depth) const noexcept {
    // Cycles passes `path.bounce - 1` to film_clamp_light for forward
    // emitters (surface, lamp, background, and volume). Only its `> 0`
    // classification matters; avoid unsigned underflow at the camera.
    const auto clamp_depth =
        select(0u, 1u, path_depth > 1u);
    return clamp_contribution(
        contribution, clamp_depth);
}

Float PathKernelInvocation::sample_light_roulette(
    Float3 unshadowed_contribution, Float random) const noexcept {
    return config.light_transport.light_sample_roulette_weight(
        unshadowed_contribution, random, parameters.light_inv_rr_threshold);
}

Float PathKernelInvocation::
volume_guiding_majorant_optical_depth()
    const noexcept {
    // Cycles GPU reads this raw running statistic from the shared render
    // buffer. A per-sample invocation must do the same: its local field holds
    // only the contribution that will later be atomically added, not the
    // history. The serial pixel owner instead carries the history locally so
    // later iterations of its sample loop observe earlier samples exactly.
    auto history = volume_guiding_optical_depth_sum;
    if (film_accumulation == PathFilmAccumulation::atomic) {
        history = volume_guiding_raw.read(
            volume_guiding_raw_base +
            volume_guiding::optical_depth_slot);
        if (use_epoch_optical_depth_diagnostic()) {
            history = make_float4(history.z, history.w, 0.0f, 0.0f);
        }
    }
    return select(
        std::numeric_limits<float>::max(),
        history.x /
            max(
                history.y,
                1.0f),
        history.y >
            0.0f);
}

SurfaceEvaluation SurfaceShadingState::evaluate_light(
    PathKernelInvocation &,
    UInt,
    const SurfacePoint &,
    Float3 outgoing,
    const SurfaceQuery &query,
    UInt shader_flags) const noexcept {
    LUISA_ASSERT(populated_surface != nullptr,
                 "Native surface evaluation requires populated surface state.");
    return populated_surface->evaluate_light(
        Expr<luisa::float3>{outgoing.expression()},
        {.surface = query, .shader_flags = shader_flags});
}

SurfaceSample SurfaceShadingState::sample(
    PathKernelInvocation &,
    UInt,
    const SurfacePoint &,
    Float u_lobe,
    Float2 u_direction,
    const SurfaceQuery &query) const noexcept {
    LUISA_ASSERT(populated_surface != nullptr,
                 "Native surface sampling requires populated surface state.");
    return populated_surface->sample(
        Expr<float>{u_lobe.expression()},
        Expr<luisa::float2>{u_direction.expression()},
        query);
}

SurfaceSampleTrace SurfaceShadingState::sample_trace(
    PathKernelInvocation &,
    UInt,
    const SurfacePoint &,
    Float u_lobe,
    Float2 u_direction,
    const SurfaceQuery &query) const noexcept {
    LUISA_ASSERT(populated_surface != nullptr,
                 "Native surface sample trace requires populated surface state.");
    return populated_surface->sample_trace(
        Expr<float>{u_lobe.expression()},
        Expr<luisa::float2>{u_direction.expression()},
        query);
}

Float3 PathKernelInvocation::constant_environment() const noexcept {
    return constant_environment_emission(*config.scene, parameters.background);
}

SampledSpectrum PathKernelInvocation::constant_environment_spectral(
    const SampledWavelengths &swl) const noexcept {
    LUISA_ASSERT(config.spectrum != nullptr,
                 "constant_environment_spectral requires SpectrumInstance.");
    return constant_environment_emission_spectral(
        *config.scene, parameters.background, *config.spectrum, swl);
}

UInt PathSampleContext::traversal_ray_visibility() const noexcept {
    return cycles_path_state::to_contract_traversal_visibility(
        cycles_path_visibility);
}

UInt PathSampleContext::shader_ray_visibility() const noexcept {
    return cycles_path_state::to_contract_shader_visibility(
        cycles_path_visibility);
}

Bool PathSampleContext::single_pass_recorded() const noexcept {
    return (path_flags & cycles_path_state::flag_single_pass_done) != 0u;
}

Bool PathSampleContext::mis_competition_skipped() const noexcept {
    return (path_flags & cycles_path_state::flag_mis_skip) != 0u;
}

Bool PathSampleContext::terminate_after_transparent_requested() const noexcept {
    return (path_flags &
            cycles_path_state::flag_terminate_after_transparent) != 0u;
}

Bool PathSampleContext::terminate_on_next_surface_requested() const noexcept {
    return (path_flags & cycles_path_state::flag_terminate_on_next_surface) !=
           0u;
}

Float PathSampleContext::continuation_terminate_sample() const noexcept {
    const auto &sampler = invocation.config.sampler;
    LUISA_ASSERT(sampler != nullptr,
                 "PathSampleContext requires a SamplerInstance.");
    const auto value = sampler->sample_1d(
        sample_index,
        rng_hash,
        cycles_sampler::path_state_dimension(
            cycles_rng_offset,
            psycles::transport::terminate_dimension));
    value.set_name("path_continuation_terminate_sample");
    return value;
}

Float3 PathSampleContext::surface_bsdf_sample() const noexcept {
    const auto &sampler = invocation.config.sampler;
    LUISA_ASSERT(sampler != nullptr,
                 "PathSampleContext requires a SamplerInstance.");
    return sampler->sample_3d(
        sample_index, rng_hash,
        cycles_sampler::path_state_dimension(
            cycles_rng_offset, psycles::transport::surface_bsdf_dimension));
}

Float3 PathSampleContext::trace_uint32(UInt value) const noexcept {
    return make_float3(
        cast<float>(value & 0xffffu), cast<float>(value >> 16u), 0.0f);
}

void PathSampleContext::trace_write(UInt slot, Float3 value) const noexcept {
    if (invocation.config.path_trace_enabled) {
        $if(path_trace_active) {
            invocation.path_trace.write(slot, make_float4(value, 1.0f));
        };
    }
}

void PathSampleContext::trace_write_global(path_trace_schema::GlobalSlot slot,
                                           Float3 value) const noexcept {
    trace_write(UInt{path_trace_schema::index(slot)}, value);
}

void PathSampleContext::trace_write_event(UInt event,
                                          path_trace_schema::EventSlot slot,
                                          Float3 value) const noexcept {
    $if(event < path_trace_schema::max_events) {
        trace_write(path_trace_schema::global_slot_count +
                        event * path_trace_schema::event_slot_count +
                        static_cast<std::uint32_t>(slot),
                    value);
    };
}

void PathSampleContext::trace_write_shadow_event(
    UInt event,
    path_trace_schema::ShadowEventSlot slot,
    Float3 value) const noexcept {
    $if(event < path_trace_schema::max_events) {
        trace_write(path_trace_schema::shadow_event_base +
                        event * path_trace_schema::shadow_event_slot_count +
                        static_cast<std::uint32_t>(slot),
                    value);
    };
}

void PathSampleContext::trace_write_forward_event(
    UInt event,
    path_trace_schema::ForwardEventSlot slot,
    Float3 value) const noexcept {
    $if(event < path_trace_schema::max_events) {
        trace_write(path_trace_schema::forward_event_base +
                        event * path_trace_schema::forward_event_slot_count +
                        static_cast<std::uint32_t>(slot),
                    value);
    };
}

void PathSampleContext::trace_write_closure(UInt event,
                                            std::uint32_t closure,
                                            std::uint32_t field,
                                            Float3 value) const noexcept {
    $if(event < path_trace_schema::max_events) {
        trace_write(path_trace_schema::global_slot_count +
                        event * path_trace_schema::event_slot_count +
                        static_cast<std::uint32_t>(
                            path_trace_schema::EventSlot::closure_base) +
                        closure * 3u + field,
                    value);
    };
}

void PathSampleContext::record_surface_closure_count(
    UInt count) const noexcept {
    static_assert(
        luisa_surface_closure_count_histogram_max ==
        maximum_surface_closure_capacity);
    const auto &config = invocation.config;
    if (!config.surface_closure_count_histogram_enabled) {
        return;
    }

    // Four independent float lanes preserve exact unit increments up to four
    // times the IEEE-754 consecutive-integer range per bin. The lane map is a
    // deterministic projection of the logical (pixel, sample) identity; host
    // chunking and scheduler order can only permute atomic arrival order and
    // therefore cannot change the lane sums.
    const auto bin = min(
        count, luisa_surface_closure_count_histogram_max);
    const auto lane = (invocation.pixel + sample_index) & 3u;
    auto destination = invocation.path_trace.atomic(
        config.surface_closure_count_histogram_base + bin);
    $if (lane == 0u) {
        destination.x.fetch_add(1.0f);
    }
    $elif (lane == 1u) {
        destination.y.fetch_add(1.0f);
    }
    $elif (lane == 2u) {
        destination.z.fetch_add(1.0f);
    }
    $else {
        destination.w.fetch_add(1.0f);
    };
}


// Zero scattering events still permit visible emitters, background
// radiance and traversal across null interfaces. Use the same terminal
// state as a ray that consumed its last non-transparent bounce. Initial
// dispatch and paths recycled inside a wave must start identically.
[[nodiscard]] static cycles_path_state::State initial_camera_path_state(
    UInt maximum) noexcept {
    auto state = cycles_path_state::initial_state();
    state.flag |= select(0u, cycles_path_state::flag_terminate_after_transparent,
                         maximum == 0u);
    return state;
}

// A dispersive film sample traces one physical wavelength from the sensor.
// Keep the existing semantic wavelength dimension, including the shared
// photon-map sequence. Collapsing here lets the spectrum plugin apply its
// own film normalization exactly once, even on later dispersive bounces.
[[nodiscard]] static std::optional<Float> initialize_camera_spectrum(
    const PathKernelInvocation &invocation, const UInt &sample_index, const UInt &rng_hash,
    SampledSpectrum &throughput, WavefrontSpectrumState &spectrum_state, UInt &path_flags) noexcept {
    const auto &config = invocation.config;
    const auto &kernel_parameters = invocation.parameters;
    if (config.spectrum) {
        Float u_lambda = 0.0f;
        if (config.spectrum->has_wavelength_state()) {
            LUISA_ASSERT(config.sampler != nullptr,
                         "Spectral path requires a SamplerInstance.");
            u_lambda = config.sampler->sample_1d(
                sample_index, (config.photon_map ? kernel_parameters.seed
                                                  : rng_hash) ^ 0x51a7b9d3u, 0u);
        }
        config.spectrum->init_wavefront_state(
            config.scene && config.scene->has_dispersive_materials,
            config.xyz3_force_collapse, u_lambda, throughput, spectrum_state,
            path_flags);
        if (config.camera_dispersion) {
            const auto swl = config.spectrum->reconstruct_wavelengths(spectrum_state, path_flags);
            config.spectrum->collapse_to_hero(throughput, spectrum_state, swl, path_flags, 1.0f);
            return swl.lambdas.hero();
        }
    } else {
        throughput = SampledSpectrum::one(3u);
        spectrum_state = {};
    }
    return std::nullopt;
}

PathSampleContext begin_path_sample(PathKernelInvocation &invocation,
                                    const UInt &sample_offset) noexcept {
    const auto &sample_first = invocation.sample_first;
    const auto &filter_table = invocation.filter_table;
    const auto &kernel_parameters = invocation.parameters;
    const auto &full_x = invocation.full_x;
    const auto &full_y = invocation.full_y;
    const auto &path_trace = invocation.path_trace;
    const auto &config = invocation.config;
    const auto camera_projection = config.camera_projection;
    const auto camera_depth_of_field = config.camera_depth_of_field;
    const auto camera_aperture_blades = config.camera_aperture_blades;
    const auto camera_aperture_rotation = config.camera_aperture_rotation;
    const auto path_trace_enabled = config.path_trace_enabled;
    const auto &safe_normalize = config.light_transport.safe_normalize;
    UInt sample_index = sample_first + sample_offset;
    const auto camera_dimensions = sample_camera_dimensions(
        config.sampler.get(), kernel_parameters, full_x, full_y, sample_index);
    UInt cycles_y = camera_dimensions.cycles_y;
    UInt rng_hash = camera_dimensions.rng_hash;
    Float2 filter_sample = camera_dimensions.filter_sample;
    Float3 lens_time_sample = camera_dimensions.lens_time_sample;
    Bool path_trace_active = false;
    if (path_trace_enabled) {
        path_trace_active =
            (kernel_parameters.path_trace_enabled != 0u) &
            (full_x == kernel_parameters.path_trace_pixel_x) &
            (cycles_y == kernel_parameters.path_trace_pixel_y) &
            (sample_index == kernel_parameters.path_trace_sample);
    }
    auto trace_write = [&](UInt slot, Float3 value) noexcept {
        if (path_trace_enabled) {
            $if(path_trace_active) {
                path_trace.write(slot, make_float4(value, 1.0f));
            };
        }
    };
    auto trace_write_global = [&](path_trace_schema::GlobalSlot slot,
                                  Float3 value) noexcept {
        trace_write(UInt{path_trace_schema::index(slot)}, value);
    };
    auto throughput = SampledSpectrum::one(config.spectral_dimension());
    WavefrontSpectrumState spectrum_state{};
    const auto initial_cycles_path_state = initial_camera_path_state(
        kernel_parameters.max_bounces);
    UInt path_flags = initial_cycles_path_state.flag;
    const auto optical_wavelength = initialize_camera_spectrum(
        invocation, sample_index, rng_hash, throughput, spectrum_state, path_flags);
    auto camera_ray = construct_camera_ray(filter_table,
                                           kernel_parameters,
                                           full_x,
                                           full_y,
                                           camera_dimensions,
                                           camera_projection,
                                           camera_depth_of_field,
                                           camera_aperture_blades,
                                           camera_aperture_rotation,
                                           safe_normalize, config.camera_model,
                                           config.piecewise_filter, optical_wavelength);
    Var<luisa::compute::Ray> ray = std::move(camera_ray.ray);
    Float ray_dP = camera_ray.differential_position;
    Float ray_dD = camera_ray.differential_direction;
    if (path_trace_enabled) {
        trace_write_global(
            path_trace_schema::GlobalSlot::header,
            make_float3(static_cast<float>(path_trace_schema::version),
                        cast<float>(full_x),
                        cast<float>(cycles_y)));
        trace_write_global(path_trace_schema::GlobalSlot::rng,
                           make_float3(cast<float>(sample_index),
                                       cast<float>(rng_hash & 0xffffu),
                                       cast<float>(rng_hash >> 16u)));
        trace_write_global(path_trace_schema::GlobalSlot::filter,
                           make_float3(filter_sample, 0.0f));
        trace_write_global(path_trace_schema::GlobalSlot::lens_time,
                           camera_depth_of_field ? lens_time_sample
                                                 : make_float3(0.0f));
        trace_write_global(path_trace_schema::GlobalSlot::ray_p, ray->origin());
        trace_write_global(path_trace_schema::GlobalSlot::ray_d,
                           ray->direction());
        trace_write_global(path_trace_schema::GlobalSlot::ray_range,
                           make_float3(ray->t_min(), ray->t_max(), 0.5f));
    }
    UInt ray_source_object = surface_ray::invalid_primitive;
    UInt ray_source_primitive = surface_ray::invalid_primitive;

    Float3 radiance = make_float3(0.0f);
    Float3 sample_normal = make_float3(0.0f);
    Float3 sample_albedo = make_float3(0.0f);
    Float3 sample_geometric_normal = make_float3(0.0f);
    Float4 sample_object_id = make_float4(0.0f);
    Float3 sample_glossy_color = make_float3(0.0f);
    Float3 sample_transmission_color = make_float3(0.0f);
    Float3 sample_diffuse_direct = make_float3(0.0f);
    Float3 sample_diffuse_indirect = make_float3(0.0f);
    Float3 sample_glossy_direct = make_float3(0.0f);
    Float3 sample_glossy_indirect = make_float3(0.0f);
    Float3 sample_transmission_direct = make_float3(0.0f);
    Float3 sample_transmission_indirect = make_float3(0.0f);
    Float3 sample_volume_direct = make_float3(0.0f);
    Float3 sample_volume_indirect = make_float3(0.0f);
    Float3 sample_emission = make_float3(0.0f);
    Float3 sample_environment = make_float3(0.0f);
    Float3 volume_guiding_scatter =
        make_float3(0.0f);
    Float3 volume_guiding_transmit =
        make_float3(0.0f);
    Float sample_transparency = 0.0f;
    Float previous_bsdf_pdf = 0.0f;
    Float3 previous_mis_origin_normal = make_float3(0.0f);
    Float previous_light_tree_dt = 0.0f;
    Float minimum_bsdf_pdf = std::numeric_limits<float>::max();
    Float continuation_probability = 1.0f;
    Float3 path_diffuse_weight = make_float3(0.0f);
    Float3 path_glossy_weight = make_float3(0.0f);
    UInt ray_events = 0u;
    UInt diffuse_depth = 0u;
    UInt glossy_depth = 0u;
    UInt transparent_depth = 0u;
    UInt transmission_depth = 0u;
    UInt portal_depth = 0u;
    UInt path_depth = 0u;
    // PATH_RAY_SINGLE_PASS_DONE is not an initial camera-path property.
    // Cycles sets it only when a surface actually passes the film alpha
    // threshold and writes the first single-value data passes.
    if (camera_ray.weight) { throughput *= *camera_ray.weight; }
    UInt cycles_path_visibility = initial_cycles_path_state.visibility;
    UInt cycles_rng_offset = initial_cycles_path_state.rng_offset;
    auto volume =
        make_disabled_path_volume_state();
    if (config.volume_state) {
        volume =
            config.volume_state->initialize(
                config.scene,
                ray->origin(),
                camera_visibility,
                config.volume_stack_size,
                config
                    .camera_may_be_inside_volume);
    }
    UInt volume_bounce = 0u;
    UInt volume_bounds_bounce = 0u;
    Float optical_depth = 0.0f;
    Bool pending_subsurface_exit = false;
    PendingSubsurfaceHit pending_subsurface_hit{
        .instance = surface_ray::invalid_primitive,
        .primitive = surface_ray::invalid_primitive,
        .barycentric = make_float2(0.0f),
        .committed_ray_t = 0.0f};
    return {invocation,
            std::move(sample_index),
            std::move(cycles_y),
            std::move(rng_hash),
            std::move(filter_sample),
            std::move(lens_time_sample),
            std::move(path_trace_active),
            std::move(ray),
            std::move(ray_dP),
            std::move(ray_dD),
            std::move(ray_source_object),
            std::move(ray_source_primitive),
            UInt{surface_ray::invalid_primitive},
            std::move(radiance),
            std::move(throughput),
            std::move(spectrum_state),
            std::move(sample_normal),
            std::move(sample_albedo),
            std::move(sample_geometric_normal),
            std::move(sample_object_id),
            std::move(sample_glossy_color),
            std::move(sample_transmission_color),
            std::move(sample_diffuse_direct),
            std::move(sample_diffuse_indirect),
            std::move(sample_glossy_direct),
            std::move(sample_glossy_indirect),
            std::move(sample_transmission_direct),
            std::move(sample_transmission_indirect),
            std::move(sample_volume_direct),
            std::move(sample_volume_indirect),
            std::move(sample_emission),
            std::move(sample_environment),
            std::move(volume_guiding_scatter),
            std::move(volume_guiding_transmit),
            std::move(sample_transparency),
            std::move(previous_bsdf_pdf),
            std::move(previous_mis_origin_normal),
            std::move(previous_light_tree_dt),
            std::move(minimum_bsdf_pdf),
            std::move(continuation_probability),
            std::move(path_diffuse_weight),
            std::move(path_glossy_weight),
            std::move(ray_events),
            std::move(diffuse_depth),
            std::move(glossy_depth),
            std::move(transparent_depth),
            std::move(transmission_depth),
            std::move(portal_depth),
            std::move(path_depth),
            std::move(path_flags),
            std::move(cycles_path_visibility),
            std::move(cycles_rng_offset),
            std::move(volume),
            std::move(volume_bounce),
            std::move(volume_bounds_bounce),
            std::move(optical_depth),
            std::move(pending_subsurface_exit),
            std::move(pending_subsurface_hit)};
}

void reset_path_sample(PathSampleContext &sample,
                       const UInt &sample_offset) noexcept {
    auto &invocation = sample.invocation;
    const auto &sample_first = invocation.sample_first;
    const auto &filter_table = invocation.filter_table;
    const auto &kernel_parameters = invocation.parameters;
    const auto &full_x = invocation.full_x;
    const auto &full_y = invocation.full_y;
    const auto &path_trace = invocation.path_trace;
    const auto &config = invocation.config;
    const auto camera_projection = config.camera_projection;
    const auto camera_depth_of_field = config.camera_depth_of_field;
    const auto camera_aperture_blades = config.camera_aperture_blades;
    const auto camera_aperture_rotation = config.camera_aperture_rotation;
    const auto path_trace_enabled = config.path_trace_enabled;
    const auto &safe_normalize = config.light_transport.safe_normalize;

    sample.sample_index = sample_first + sample_offset;
    const auto camera_dimensions = sample_camera_dimensions(
        config.sampler.get(), kernel_parameters, full_x, full_y, sample.sample_index);
    sample.cycles_y = camera_dimensions.cycles_y;
    sample.rng_hash = camera_dimensions.rng_hash;
    sample.filter_sample = camera_dimensions.filter_sample;
    sample.lens_time_sample = camera_dimensions.lens_time_sample;
    sample.path_trace_active = false;
    if (path_trace_enabled) {
        sample.path_trace_active =
            (kernel_parameters.path_trace_enabled != 0u) &
            (full_x == kernel_parameters.path_trace_pixel_x) &
            (sample.cycles_y == kernel_parameters.path_trace_pixel_y) &
            (sample.sample_index == kernel_parameters.path_trace_sample);
    }
    const auto initial_cycles_path_state = initial_camera_path_state(
        kernel_parameters.max_bounces);
    sample.path_flags = initial_cycles_path_state.flag;
    const auto optical_wavelength = initialize_camera_spectrum(
        invocation, sample.sample_index, sample.rng_hash, sample.throughput, sample.spectrum_state, sample.path_flags);
    auto camera_ray = construct_camera_ray(filter_table,
                                           kernel_parameters,
                                           full_x,
                                           full_y,
                                           camera_dimensions,
                                           camera_projection,
                                           camera_depth_of_field,
                                           camera_aperture_blades,
                                           camera_aperture_rotation,
                                           safe_normalize, config.camera_model,
                                           config.piecewise_filter, optical_wavelength);
    sample.ray = std::move(camera_ray.ray);
    sample.ray_dP = camera_ray.differential_position;
    sample.ray_dD = camera_ray.differential_direction;
    if (path_trace_enabled) {
        auto trace_write = [&](UInt slot, Float3 value) noexcept {
            $if(sample.path_trace_active) {
                path_trace.write(slot, make_float4(value, 1.0f));
            };
        };
        auto trace_write_global = [&](path_trace_schema::GlobalSlot slot,
                                      Float3 value) noexcept {
            trace_write(UInt{path_trace_schema::index(slot)}, value);
        };
        trace_write_global(
            path_trace_schema::GlobalSlot::header,
            make_float3(static_cast<float>(path_trace_schema::version),
                        cast<float>(full_x),
                        cast<float>(sample.cycles_y)));
        trace_write_global(path_trace_schema::GlobalSlot::rng,
                           make_float3(cast<float>(sample.sample_index),
                                       cast<float>(sample.rng_hash & 0xffffu),
                                       cast<float>(sample.rng_hash >> 16u)));
        trace_write_global(path_trace_schema::GlobalSlot::filter,
                           make_float3(sample.filter_sample, 0.0f));
        trace_write_global(path_trace_schema::GlobalSlot::lens_time,
                           camera_depth_of_field ? sample.lens_time_sample
                                                 : make_float3(0.0f));
        trace_write_global(path_trace_schema::GlobalSlot::ray_p,
                           sample.ray->origin());
        trace_write_global(path_trace_schema::GlobalSlot::ray_d,
                           sample.ray->direction());
        trace_write_global(path_trace_schema::GlobalSlot::ray_range,
                           make_float3(sample.ray->t_min(),
                                       sample.ray->t_max(), 0.5f));
    }
    sample.ray_source_object = surface_ray::invalid_primitive;
    sample.ray_source_primitive = surface_ray::invalid_primitive;
    sample.light_receiver_object = surface_ray::invalid_primitive;
    sample.radiance = make_float3(0.0f);
    sample.sample_normal = make_float3(0.0f);
    sample.sample_albedo = make_float3(0.0f);
    sample.sample_geometric_normal = make_float3(0.0f);
    sample.sample_object_id = make_float4(0.0f);
    sample.sample_glossy_color = make_float3(0.0f);
    sample.sample_transmission_color = make_float3(0.0f);
    sample.sample_diffuse_direct = make_float3(0.0f);
    sample.sample_diffuse_indirect = make_float3(0.0f);
    sample.sample_glossy_direct = make_float3(0.0f);
    sample.sample_glossy_indirect = make_float3(0.0f);
    sample.sample_transmission_direct = make_float3(0.0f);
    sample.sample_transmission_indirect = make_float3(0.0f);
    sample.sample_volume_direct = make_float3(0.0f);
    sample.sample_volume_indirect = make_float3(0.0f);
    sample.sample_emission = make_float3(0.0f);
    sample.sample_environment = make_float3(0.0f);
    sample.volume_guiding_scatter = make_float3(0.0f);
    sample.volume_guiding_transmit = make_float3(0.0f);
    sample.sample_transparency = 0.0f;
    sample.previous_bsdf_pdf = 0.0f;
    sample.previous_mis_origin_normal = make_float3(0.0f);
    sample.previous_light_tree_dt = 0.0f;
    sample.minimum_bsdf_pdf = std::numeric_limits<float>::max();
    sample.continuation_probability = 1.0f;
    sample.path_diffuse_weight = make_float3(0.0f);
    sample.path_glossy_weight = make_float3(0.0f);
    sample.ray_events = 0u;
    sample.diffuse_depth = 0u;
    sample.glossy_depth = 0u;
    sample.transparent_depth = 0u;
    sample.transmission_depth = 0u;
    sample.portal_depth = 0u;
    sample.path_depth = 0u;
    if (camera_ray.weight) { sample.throughput *= *camera_ray.weight; }
    sample.cycles_path_visibility = initial_cycles_path_state.visibility;
    sample.cycles_rng_offset = initial_cycles_path_state.rng_offset;
    if (config.volume_state) {
        config.volume_state->reset(
            sample.volume,
            config.scene,
            sample.ray->origin(),
            camera_visibility,
            config.camera_may_be_inside_volume);
    }
    sample.volume_bounce = 0u;
    sample.volume_bounds_bounce = 0u;
    sample.optical_depth = 0.0f;
    sample.pending_subsurface_exit = false;
    sample.pending_subsurface_hit.instance = surface_ray::invalid_primitive;
    sample.pending_subsurface_hit.primitive = surface_ray::invalid_primitive;
    sample.pending_subsurface_hit.barycentric = make_float2(0.0f);
    sample.pending_subsurface_hit.committed_ray_t = 0.0f;
}

const SpectrumInstance &PathSampleContext::spectrum() const noexcept {
    LUISA_ASSERT(invocation.config.spectrum != nullptr,
                 "PathSampleContext requires SpectrumInstance.");
    return *invocation.config.spectrum;
}

bool PathSampleContext::is_spectral() const noexcept {
    return invocation.config.is_spectral();
}

bool PathSampleContext::is_xyz3() const noexcept {
    return invocation.config.is_xyz3();
}

bool PathSampleContext::allows_negative_rgb() const noexcept {
    return invocation.config.spectrum != nullptr &&
           invocation.config.spectrum->allows_negative_rgb();
}

Bool PathSampleContext::spectral_secondary_terminated() const noexcept {
    if (!is_spectral()) {
        return false;
    }
    return (path_flags &
            cycles_path_state::flag_spectral_secondary_terminated) != 0u;
}

SampledWavelengths PathSampleContext::effective_wavelengths() const noexcept {
    if (!invocation.config.spectrum ||
        !invocation.config.spectrum->has_wavelength_state()) {
        return {};
    }
    return invocation.config.spectrum->reconstruct_wavelengths(spectrum_state,
                                                               path_flags);
}

std::optional<SampledWavelengths>
PathSampleContext::sampled_wavelengths() const noexcept {
    if (!is_spectral()) {
        return std::nullopt;
    }
    return effective_wavelengths();
}

Float3 PathSampleContext::spectrum_to_rgb(
    const SampledSpectrum &value) const noexcept {
    if (!is_spectral()) {
        return value.vec3();
    }
    return spectrum().to_rgb(value, effective_wavelengths());
}

Float3 PathSampleContext::reflectance_to_rgb(
    const SampledSpectrum &reflectance) const noexcept {
    if (!is_spectral()) {
        return reflectance.vec3();
    }
    return spectrum().reflectance_to_rgb(reflectance, effective_wavelengths());
}

Float PathSampleContext::throughput_average() const noexcept {
    if (!is_spectral()) {
        return average(throughput, false);
    }
    return average(throughput, spectral_secondary_terminated());
}

SampledSpectrum PathSampleContext::spectrum_from_eval(
    const SampledSpectrum &eval) const noexcept {
    if (!is_spectral()) {
        return eval;
    }
    return spectrum().from_eval_order(eval, effective_wavelengths());
}

SampledSpectrum PathSampleContext::spectrum_to_eval(
    const SampledSpectrum &canonical) const noexcept {
    if (!is_spectral()) {
        return canonical;
    }
    return spectrum().to_eval_order(canonical, effective_wavelengths());
}

SampledSpectrum PathSampleContext::spectrum_canon_from_chunk0(
    Expr<luisa::float4> chunk0) const noexcept {
    if (!is_spectral()) {
        return SampledSpectrum::from_vec3(chunk0.xyz());
    }
    const auto &spec = spectrum();
    const auto dim = spec.dimension();
    const auto swl = effective_wavelengths();
    if (dim == 1u) {
        return spec.from_eval_order(SampledSpectrum::from_scalar(chunk0.x), swl);
    }
    if (dim == 3u) {
        return spec.from_eval_order(SampledSpectrum::from_vec3(chunk0.xyz()),
                                    swl);
    }
    if (dim == 4u) {
        return spec.from_eval_order(SampledSpectrum::from_vec4(chunk0), swl);
    }
    if (dim == 8u) {
        return spec.from_eval_order(
            SampledSpectrum::from_vec8(chunk0, make_float4(0.0f)), swl);
    }
    luisa::vector<Float4> chunks((dim + 3u) / 4u, make_float4(0.0f));
    chunks[0u] = chunk0;
    return spec.from_eval_order(
        SampledSpectrum::from_chunks(dim, std::move(chunks)), swl);
}

Float PathSampleContext::mis_pdf(
    Expr<float> scalar_pdf,
    const std::optional<SampledSpectrum> &lane_pdf) const noexcept {
    if (!is_spectral()) {
        return scalar_pdf;
    }
    return spectrum().mis_pdf(spectrum_state, effective_wavelengths(),
                              scalar_pdf, lane_pdf);
}

Float PathSampleContext::update_rough_dispersion_mis(
    const SampledSpectrum &f_eval, Expr<float> scalar_pdf,
    const std::optional<SampledSpectrum> &lane_pdf) noexcept {
    if (!is_spectral()) {
        throughput *= f_eval / max(scalar_pdf, 1.0e-30f);
        return scalar_pdf;
    }
    return spectrum().update_rough_dispersion_mis(
        throughput, spectrum_state, effective_wavelengths(), f_eval, scalar_pdf,
        lane_pdf, path_flags);
}

void PathSampleContext::collapse_to_hero(
    Expr<float> hero_bsdf_weight) noexcept {
    if (!is_spectral()) {
        return;
    }
    spectrum().collapse_to_hero(throughput, spectrum_state,
                                effective_wavelengths(), path_flags,
                                hero_bsdf_weight);
}

Float PathSampleContext::hero_caustic_factor() const noexcept {
    if (!is_spectral()) {
        return 1.0f;
    }
    return spectrum().hero_caustic_factor(spectrum_state,
                                          effective_wavelengths());
}

Float3
PathSampleContext::analytic_light_constant_shader(
    Var<LightGpu> light) const noexcept {
    Float3 result = make_float3(1.0f);
    $if(light.surface_tag != ~std::uint32_t{0u}) {
        const auto constant = cycles_svm_constant_emission(
            *invocation.config.scene, light.cycles_shader_id, result);
        assume(constant);
    };
    return result;
}

Float3
PathSampleContext::analytic_light_shader(Var<LightGpu> light,
                                         UInt light_index,
                                         Float3 light_position,
                                         Float3 light_normal,
                                         Float2 light_uv,
                                         Float3 incoming,
                                         Float light_distance) const noexcept {
    Float3 result = make_float3(1.0f);
    $if(light.surface_tag != ~std::uint32_t{0u}) {
        const cycles_svm::PathState state{
            0u, cycles_svm::path_ray_emission, path_depth, transparent_depth,
            diffuse_depth, glossy_depth, transmission_depth, portal_depth};
        result = evaluate_cycles_svm_lamp_emission(
            invocation.config.scene, invocation.parameters,
            light.cycles_shader_id, light.cycles_object_index, light_index,
            light_position, light_normal, incoming, light_uv, light_distance,
            0.0f, state, vt_miss_page);
    };
    return result;
}

SampledSpectrum
PathSampleContext::analytic_light_constant_shader_spectrum(
    Var<LightGpu> light) const noexcept {
    if (!is_spectral()) {
        return SampledSpectrum::from_vec3(
            analytic_light_constant_shader(light));
    }
    const auto swl = effective_wavelengths();
    Float3 result = make_float3(1.0f);
    $if(light.surface_tag != ~std::uint32_t{0u}) {
        const auto constant = cycles_svm_constant_emission(
            *invocation.config.scene, light.cycles_shader_id, result);
        assume(constant);
    };
    return spectrum().from_eval_order(
        spectrum().decode_illuminant_eval(result, swl), swl);
}

SampledSpectrum
PathSampleContext::analytic_light_shader_spectrum(
    Var<LightGpu> light, UInt light_index, Float3 light_position,
    Float3 light_normal, Float2 light_uv, Float3 incoming,
    Float light_distance) const noexcept {
    if (!is_spectral()) {
        return SampledSpectrum::from_vec3(
            analytic_light_shader(light, light_index, light_position,
                                  light_normal, light_uv, incoming,
                                  light_distance));
    }
    const auto &spec = spectrum();
    const auto swl = effective_wavelengths();
    auto result = spec.decode_illuminant_eval(make_float3(1.0f), swl);
    $if(light.surface_tag != ~std::uint32_t{0u}) {
        const cycles_svm::PathState state{
            0u, cycles_svm::path_ray_emission, path_depth, transparent_depth,
            diffuse_depth, glossy_depth, transmission_depth, portal_depth};
        result = evaluate_cycles_svm_lamp_emission_spectral(
            invocation.config.scene, invocation.parameters,
            light.cycles_shader_id, light.cycles_object_index, light_index,
            light_position, light_normal, incoming, light_uv, light_distance,
            0.0f, state, spec, swl, vt_miss_page);
    };
    return spec.from_eval_order(result, swl);
}

} // namespace psycles::luisa_backend::detail
