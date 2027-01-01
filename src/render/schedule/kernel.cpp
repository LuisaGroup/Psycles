#include <psycles/platform/host_profiler.h>
#include <psycles/render/shaders/closures/closure.h>
#include <psycles/compiler/svm/closure_usage.h>
#include <psycles/render/spectra/cache.h>
#include <psycles/core/device/pack.h>
#include <psycles/core/device/recording.h>
#include <psycles/platform/device_execution.h>
#include "../integrators/transport/photon/memory.h"
#include "../integrators/transport/photon/map.h"
#include <psycles/platform/cost_model.h>
#include "../shaders/closures/filter_glossy.h"
#include "../world/geometry/curve_ribbon_component.h"
#include "../integrators/transport/integrator_limits.h"
#include "memory/render_memory.h"
#include "builder.h"
#include "subpath_policy.h"
#include "memory/ooc/instance_partition_cache.h"
#include "executor.h"
#include "coro/subpath_mode.h"
#include "scheduler_tiling.h"
#include <psycles/core/fast_div.h>
#include "session.h"
#include "../sensors/film/light_pass.h"
#include "../sensors/film/layout.h"
#include "../sensors/film/oidn3/filter.h"
#include "memory/oidn3_readback.h"
#include "../sensors/film/optional_light_passes.h"
#include "memory/vt/clear_dispatch.h"
#include "../world/volume_majorant.h"
#include "memory/ooc/accel_cache.h"
#include "memory/geometry_replay.h"
#include "memory/vt/cache.h"
#include "memory/vt/preflight.h"
#include <luisa/runtime/rhi/device_memory_info.h>

#include <psycles/core/transform.h>
#include <psycles/render/sensors/projection.h>
#include <psycles/platform/fast_math.h>
#include <psycles/platform/device_features.h>
#include <psycles/render/sensors/filter_sampling.h>
#include <psycles/render/world/lights/distribution.h>
#include <psycles/render/lenses/table.h>
#include <stdexcept>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>

namespace psycles::render::detail {
namespace {

// Both initial compilation and reuse after a settings update must prepare
// the same kernels. A sample dispatch only binds resources and launches them.
void prepare_runner_depth(CustomIntegratorRunner *runner, std::uint32_t max_bounces) {
    if (auto *kernels = dynamic_cast<DepthSpecializedKernels *>(runner)) {
        kernels->prepare_depth(max_bounces);
    }
}

[[nodiscard]] bool render_shader_cache_enabled(
    const RenderTuningConfig &tuning) noexcept {
  return !tuning.disable_shader_cache;
}

[[nodiscard]] bool render_shader_driver_optimization_enabled(
    const luisa::compute::Device &device,
    PathScheduler scheduler,
    const RenderTuningConfig &tuning) noexcept {
    if (!platform::execution_policy(device).properties.driver_pipeline_optimization) {
        return true;
    }
    if (tuning.enable_driver_optimization.has_value()) {
        return *tuning.enable_driver_optimization;
    }
    // The monolithic megakernel retains a runtime-indexed Cycles closure array
    // whose full driver optimization can consume unbounded host memory on a cold
    // compile. Wavefront schedulers decompose shading into bounded per-stage
    // kernels and benefit directly from full driver optimization.
    return scheduler == PathScheduler::wavefront ||
           scheduler == PathScheduler::wavefront_staged ||
           scheduler == PathScheduler::wavefront_graph;
}

}// namespace

void DeviceSession::clear_film_buffers(std::size_t count) {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.film.clear");
    const auto diagnostic_layout = path_diagnostic_buffer_layout(_options);
    if (_off_camera_partition_witness) {
        static constexpr luisa::uint zero = 0u;
        _stream << _off_camera_partition_witness.view(0u, 1u).copy_from(&zero);
    }
    // Even a single slot can hold up to four real Z samples.
    const auto diag_aov_slots = _allocated_diagnostic_aov_slots;
    const auto clear_count = std::max(
        {count, diagnostic_layout.allocation_slot_count, diag_aov_slots});
    _stream << _film_pass_accessor
                   ->clear_film(
                       _combined,
                       _normal,
                       _albedo,
                       _light_passes,
                       _sample_count,
                       _volume_guiding_raw,
                       _volume_guiding_denoised,
                       _volume_guiding_intermediate,
                       _path_trace,
                       _diagnostic_aovs,
                       static_cast<std::uint32_t>(count),
                        static_cast<std::uint32_t>(
                            diagnostic_layout.allocation_slot_count),
                        static_cast<std::uint32_t>(diag_aov_slots))
                   .dispatch(clear_count);
    if (_options.texture_lod_telemetry.has_value() && _lod_telemetry_pixels &&
        _lod_telemetry_stats) {
        if (!_clear_lod_pixels_shader) {
            _clear_lod_pixels_shader.emplace(vt_clear::compile<luisa::float4>(
                _scene->device, "lod_telemetry_clear_pixels"));
        }
        if (!_clear_lod_stats_shader) {
            _clear_lod_stats_shader.emplace(vt_clear::compile(
                _scene->device, "lod_telemetry_clear_stats"));
        }
        const auto px_slots = static_cast<std::uint32_t>(
            std::max<std::size_t>(_lod_telemetry_pixels.size(), 1u));
        const auto st_slots = static_cast<std::uint32_t>(
            std::max<std::size_t>(_lod_telemetry_stats.size(), 1u));
        _stream << vt_clear::dispatch(*_clear_lod_pixels_shader, _lod_telemetry_pixels, px_slots)
                << vt_clear::dispatch(*_clear_lod_stats_shader, _lod_telemetry_stats, st_slots);
    }
    _nee_ris_initialized_for_film = false;
    _nee_ris_table_frozen = false;
    _nee_ris_probe_spp = 0u;
    _kernel_parameters.nee_ris_probe_active = 0u;
    _stream << synchronize();
}

void DeviceSession::validate_camera_support(const SessionKernelSignature &signature) const {
    if (_integrator && _integrator->capabilities().requires_projective_sensor) {
        if (!signature.camera.optics.ideal_projection) {
            throw std::invalid_argument(
                "Integrator '" + std::string{_integrator->name()} + "' uses a projective sensor. Lens '" +
                std::string{signature.camera.lens->name()} + "' requires a matching camera path and PDF.");
        }
        if (signature.camera.projection == scene::CameraProjection::panorama) {
            throw std::invalid_argument(
                "Integrator '" + std::string{_integrator->name()} +
                "' uses a rectilinear projective sensor and does not support panorama projection.");
        }
    }
    if (signature.camera.optics.spectral_transmission && !_spectrum->has_wavelength_state()) {
        throw std::invalid_argument("Spectral lens transmission requires a wavelength-sampling spectrum.");
    }
    if (signature.camera.optics.geometric_dispersion &&
        (!_spectrum->has_wavelength_state() || !_spectrum->supports_dispersion())) {
        throw std::invalid_argument("A dispersive lens requires a wavelength-sampling spectrum.");
    }
}

void DeviceSession::prepare_camera_sample_table(const RenderSettings &settings) {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.session.prepare_camera");
    const auto kind = _camera.model.effective_kind();
    const auto lens = kind == scene::CameraModelKind::compound_lens
                          ? _camera.model.compound_lens : nullptr;
    const bool model_changed =
        kind != _allocated_model_kind ||
        (kind == scene::CameraModelKind::compound_lens && _allocated_lens != lens) ||
        (kind == scene::CameraModelKind::opencv_pinhole &&
         !(_allocated_opencv_pinhole == _camera.model.opencv_pinhole)) ||
        (kind == scene::CameraModelKind::equidistant &&
         !(_allocated_equidistant == _camera.model.equidistant));
    const bool rebuild_filter =
        !_pixel_filter_table || model_changed ||
        settings.pixel_filter != _allocated_filter ||
        settings.filter_width != _allocated_filter_width ||
        (settings.pixel_filter == scene::PixelFilter::edge_subtracted_gaussian &&
         settings.filter_sigma != _allocated_filter_sigma);
    if (rebuild_filter) {
        const auto generated_filter_table = sensors::make_pixel_filter_table(
            settings.pixel_filter, settings.filter_width, settings.filter_sigma);
        const auto cal_words = lenses::calibration_words(_camera.model);
        luisa::vector<float> filter_table;
        filter_table.reserve(generated_filter_table.size() + cal_words);
        for (const auto value : generated_filter_table) {
            filter_table.emplace_back(value);
        }
        lenses::append_calibration(_camera.model, filter_table);
        const bool had_calibration =
            _allocated_lens != nullptr ||
            _allocated_model_kind == scene::CameraModelKind::opencv_pinhole ||
            _allocated_model_kind == scene::CameraModelKind::equidistant;
        const bool calibration_change = (cal_words > 0u) || had_calibration;
        if (!calibration_change || !_pixel_filter_table || _pixel_filter_table.size() != filter_table.size()) {
            // A large calibration need not coexist with its replacement.
            if (calibration_change && _pixel_filter_table) {
                _stream << synchronize();
                _pixel_filter_table = Buffer<float>{};
            }
            _pixel_filter_table = _scene->device.create_buffer<float>(filter_table.size());
        }
        _stream << _pixel_filter_table.copy_from(luisa::span{filter_table});
        // VT preflight can read this table from a different stream. Publish
        // the binding only when its new contents are visible there as well.
        if (calibration_change) { _stream << synchronize(); }
        _allocated_model_kind = kind;
        _allocated_lens = lens;
        _allocated_opencv_pinhole = _camera.model.opencv_pinhole;
        _allocated_equidistant = _camera.model.equidistant;
        _allocated_filter = settings.pixel_filter;
        _allocated_filter_width = settings.filter_width;
        _allocated_filter_sigma = settings.filter_sigma;
    }
}

void DeviceSession::prepare_film_buffers(
    std::size_t count,
    const RenderSettings &settings,
    bool clear_now) {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.film.allocate");
    if (oidn3::requested(settings)) {
        if (!_spatial_denoiser) {
            _spatial_denoiser = std::make_unique<oidn3::Filter>(
                _scene->device, _stream, _options.oidn3_weights, !_options.tuning.disable_shader_cache);
        }
        _spatial_denoiser->resize(_window.width, _window.height, _options.oidn3_stripe_rows);
        if (!_spatial_readback || _spatial_readback->pixels() != count) {
            _spatial_readback.reset();
            _spatial_readback = std::make_unique<scheduler::OidnReadback>(_scene->device, count);
        }
    } else {
        _spatial_readback.reset();
        _spatial_denoiser.reset();
    }
    const auto diagnostic_layout = path_diagnostic_buffer_layout(_options);
    const bool optional_staged = _options.tuning.recording.optional_light_passes &&
        _options.scheduler == PathScheduler::wavefront_staged;
    const auto &volumes = _scene->volume_metadata;
    const auto film = plan_film_storage(
        count, settings.passes, optional_staged,
        volumes.has_volumes() || volumes.stack_size != 0u, light_pass_buffer_count);
    const auto light_slots = film.lights;
    const auto attribute_slots = film.attributes;
    const auto raw_slots = film.raw_guiding;
    const auto filtered_slots = film.filtered_guiding;
    if (count != _allocated_pixel_count ||
        !_combined || !_normal || _normal.size() != attribute_slots ||
        !_albedo || _albedo.size() != attribute_slots ||
        !_light_passes || _light_passes.size() != light_slots ||
        !_sample_count || !_volume_guiding_raw || _volume_guiding_raw.size() != raw_slots ||
        !_volume_guiding_denoised || _volume_guiding_denoised.size() != filtered_slots ||
        !_volume_guiding_intermediate || _volume_guiding_intermediate.size() != filtered_slots) {
        _combined = _scene->device.create_buffer<luisa::float4>(count);
        _normal = _scene->device.create_buffer<luisa::float4>(attribute_slots);
        _albedo = _scene->device.create_buffer<luisa::float4>(attribute_slots);
        if (attribute_slots < count) {
            LUISA_INFO("Omitting unrequested normal and albedo storage: pixels={} saved_bytes={}",
                       count, 2u * (count - attribute_slots) * sizeof(luisa::float4));
        }
        _light_passes = _scene->device.create_buffer<luisa::float4>(light_slots);
        if (light_slots == 1u) {
            LUISA_INFO("Omitting unrequested light pass storage: pixels={} saved_bytes={}",
                       count, (count * light_pass_buffer_count - 1u) * sizeof(luisa::float4));
        }
        _sample_count = _scene->device.create_buffer<luisa::uint>(count);
        _volume_guiding_raw = _scene->device.create_buffer<luisa::float4>(raw_slots);
        _volume_guiding_denoised = _scene->device.create_buffer<luisa::uint>(filtered_slots);
        _volume_guiding_intermediate = _scene->device.create_buffer<luisa::uint>(filtered_slots);
        if (raw_slots == 1u) {
            const auto saved = (count * volume::guiding::raw_pixel_stride - raw_slots) * sizeof(luisa::float4) +
                               (count * volume::guiding::denoised_pixel_stride - filtered_slots) *
                                   2u * sizeof(luisa::uint);
            LUISA_INFO("Omitting inactive volume guiding storage: pixels={} saved_bytes={}", count, saved);
        }
        _allocated_pixel_count = count;
    }
    if (diagnostic_layout.allocation_slot_count != _allocated_path_trace_slots ||
        !_path_trace) {
        _path_trace = _scene->device.create_buffer<luisa::float4>(
            diagnostic_layout.allocation_slot_count);
        _allocated_path_trace_slots = diagnostic_layout.allocation_slot_count;
    }
    const bool complementary_walk = _integrator &&
        _integrator->capabilities().create_scattered_path && _scene->may_scatter_volume();
    const auto planes = response_planes(settings, complementary_walk);
    if (planes != 0u) {
        const auto slots = count * planes;
        if (!_sample_combined || _sample_combined.size() != slots) {
            _sample_combined = _scene->device.create_buffer<luisa::float4>(slots);
        }
    } else {
        _sample_combined = {};
        _sample_response.reset();
    }
    const auto diagnostics = film.diagnostics;
    const auto target_diag_aov_slots = diagnostics.slots(count);
    if (target_diag_aov_slots != _allocated_diagnostic_aov_slots ||
        !_diagnostic_aovs) {
        _diagnostic_aovs = _scene->device.create_buffer<luisa::float4>(
            target_diag_aov_slots);
        _allocated_diagnostic_aov_slots = target_diag_aov_slots;
        if (diagnostics.depth && !diagnostics.vectors) {
            LUISA_INFO("Scalar camera depth storage: pixels={} saved_bytes={}",
                       count, (2u * count - target_diag_aov_slots) * sizeof(luisa::float4));
        }
    }
    const bool need_lod_telemetry = _options.texture_lod_telemetry.has_value();
    const std::size_t full_pixels =
        static_cast<std::size_t>(std::max(settings.full_extent.width, 1u)) *
        static_cast<std::size_t>(std::max(settings.full_extent.height, 1u));
    const std::size_t target_lod_pixel_slots =
        need_lod_telemetry ? full_pixels * 4u : 1u;
    if (target_lod_pixel_slots != _allocated_lod_pixel_slots ||
        !_lod_telemetry_pixels) {
        _lod_telemetry_pixels = _scene->device.create_buffer<luisa::float4>(
            target_lod_pixel_slots);
        _allocated_lod_pixel_slots = target_lod_pixel_slots;
    }
    if (!_lod_telemetry_stats ||
        (need_lod_telemetry && _lod_telemetry_stats.size() != 64u * 66u)) {
        _lod_telemetry_stats = _scene->device.create_buffer<luisa::uint>(
            need_lod_telemetry ? (64u * 66u) : 1u);
    }
    const auto nee_ris_bands = nee_ris_band_allowance(
        settings.integrator.nee_ris_candidates,
        settings.integrator.nee_ris_adaptive,
        settings.integrator.sample_clamp_direct,
        settings.integrator.sample_clamp_indirect);
    const bool need_nee_ris =
        _options.next_event_estimation &&
        settings.integrator.direct_light_sampling !=
            scene::DirectLightSampling::forward_path_tracing &&
        !_options.path_trace.has_value() &&
        nee_ris_bands.any();
    const std::size_t target_nee_ris_slots =
        need_nee_ris
            ? nee_ris_slot_count(settings.full_extent.width, settings.full_extent.height)
            : 1u;
    const std::size_t target_nee_ris_stat_words =
        need_nee_ris ? (target_nee_ris_slots * kNeeRisStatStride) : 1u;
    if (target_nee_ris_slots != _allocated_nee_ris_slots ||
        !_nee_ris_tile_m || !_nee_ris_tile_stats ||
        _nee_ris_tile_stats.size() != target_nee_ris_stat_words) {
        _nee_ris_tile_m = _scene->device.create_buffer<luisa::uint>(target_nee_ris_slots);
        _nee_ris_tile_stats =
            _scene->device.create_buffer<luisa::uint>(target_nee_ris_stat_words);
        _allocated_nee_ris_slots = target_nee_ris_slots;
    }

    prepare_camera_sample_table(settings);

    prepare_pass_staging();
    if (clear_now) {
        clear_film_buffers(count);
    }
    if (_scene->volume_metadata.has_volumes() &&
        (!_integrator || complementary_walk ||
         _integrator->capabilities().supports_volume_guiding)) {
        if (!_volume_guiding_filter) {
            _volume_guiding_filter =
                std::make_unique<VolumeGuidingFilter>(_scene->device);
        }
    } else {
        _volume_guiding_filter.reset();
    }
}

SessionKernelSignature
DeviceSession::update_kernel_parameters(const RenderSettings &settings) {
    auto scene = _scene;
    const auto render_window = _window;
    const auto count = std::max<std::size_t>(pixel_count(), 1u);
    const auto &integrator = settings.integrator;
    const auto selection = IntegratorRegistry::instance().select(integrator);
    const auto bounce_limits = kernel_bounce_limits(
        {.maximum = integrator.max_bounces,
         .minimum = integrator.min_bounces,
         .maximum_diffuse = integrator.diffuse_bounces,
         .maximum_glossy = integrator.glossy_bounces,
         .maximum_transmission = integrator.transmission_bounces,
         .maximum_volume = integrator.volume_bounces,
         .transparent_minimum = integrator.transparent_min_bounces,
         .transparent_maximum = integrator.transparent_max_bounces},
        integrator.maximum_bounces_include_direct);
    const auto max_bounces = bounce_limits.maximum;
    const auto min_bounces = bounce_limits.minimum;
    const auto max_diffuse_bounces = bounce_limits.maximum_diffuse;
    const auto max_glossy_bounces = bounce_limits.maximum_glossy;
    const auto max_transmission_bounces = bounce_limits.maximum_transmission;
    const auto max_volume_bounces = bounce_limits.maximum_volume;
    const auto transparent_min_bounces = bounce_limits.transparent_minimum;
    const auto transparent_max_bounces = bounce_limits.transparent_maximum;
    // Blender exposes clamp per RGB channel. Cycles' device kernel
    // compares the sum of absolute RGB components, so scene sync
    // multiplies non-zero UI values by three.
    const auto sample_clamp_direct = integrator.sample_clamp_direct > 0.0f
                                         ? integrator.sample_clamp_direct * 3.0f
                                         : 0.0f;
    const auto sample_clamp_indirect =
        integrator.sample_clamp_indirect > 0.0f
            ? integrator.sample_clamp_indirect * 3.0f
            : 0.0f;
    const auto filter_glossy =
        filter_glossy_device_scale(integrator.filter_glossy);
    const auto light_inv_rr_threshold =
        !integrator.use_light_tree && integrator.light_sampling_threshold > 0.0f
            ? integrator.film_exposure / integrator.light_sampling_threshold
            : 0.0f;
    const auto reflective_caustics = integrator.reflective_caustics;
    const auto refractive_caustics = integrator.refractive_caustics;
    // Cycles' flat-distribution LightManager sets use_direct_light only
    // when the distribution has positive total weight. This is a host-stage
    // capability gate: no distribution means NEE was never attempted,
    // whereas a selected emitter whose position sample fails is an attempted
    // proposal and has a distinct diagnostic trace state.
    const auto use_light_tree = integrator.use_light_tree &&
                                scene->light_tree_node_count > 0u &&
                                scene->light_tree_emitter_count > 0u;
    const auto direct_light_available =
        use_light_tree ? scene->light_tree_emitter_count > 0u
                       : scene->light_distribution_count > 0u;
    const auto next_event_estimation =
        _options.next_event_estimation &&
        integrator.direct_light_sampling !=
            scene::DirectLightSampling::forward_path_tracing &&
        direct_light_available;
    const auto direct_light_sampling =
        next_event_estimation
            ? integrator.direct_light_sampling
            : scene::DirectLightSampling::forward_path_tracing;
    const std::uint32_t nee_ris_max_m =
        integrator.nee_ris_candidates == 0u
            ? (integrator.nee_ris_adaptive ? 8u : 1u)
            : std::clamp(integrator.nee_ris_candidates, 1u, 64u);
    const std::uint32_t nee_emitter_count =
        use_light_tree ? scene->light_tree_emitter_count
                       : scene->light_distribution_count;
    const bool nee_has_textured_env =
        scene->environment_in_light_distribution &&
        !scene->environment_emission_is_constant;
    const auto caustics = CausticsSolverRegistry::instance().resolve(
        selection.manifold, *scene);
    const auto nee_ris_bands = nee_ris_band_allowance(
        integrator.nee_ris_candidates,
        integrator.nee_ris_adaptive,
        integrator.sample_clamp_direct,
        integrator.sample_clamp_indirect);
    const bool nee_ris_enabled =
        next_event_estimation &&
        !_options.path_trace.has_value() &&
        !caustics &&
        nee_ris_max_m > 1u &&
        nee_ris_bands.any() &&
        (!integrator.nee_ris_adaptive || nee_emitter_count > 1u ||
         nee_has_textured_env);
    const auto camera_transform = core::device::pack(_camera.transform);
    const auto camera_projection = _camera.projection;
    const auto camera = bind_camera(_camera,
        settings.pixel_filter == scene::PixelFilter::edge_subtracted_gaussian,
        settings.full_extent.width, settings.full_extent.height);
    const auto &calibration = _camera.model.classic_3de;
    const auto camera_setup = sensors::make_projection(
        _camera, settings.full_extent.width, settings.full_extent.height);
    const auto camera_aspect = camera_setup.aspect;
    const auto camera_vertical_tangent = camera_setup.vertical_tangent;
    const auto camera_horizontal_tangent = camera_setup.horizontal_tangent;
    const auto camera_ortho_vertical_span =
        camera_setup.orthographic_vertical_span;
    const auto camera_shift_x = camera_setup.shift_x;
    const auto camera_shift_y = camera_setup.shift_y;
    const auto camera_near = _camera.near_clip;
    const auto camera_far = _camera.far_clip;
    const auto camera_aperture_radius = _camera.aperture_radius;
    const auto camera_focal_distance = _camera.focal_distance;
    const auto camera_aperture_ratio =
        _camera.aperture_ratio > 0.0f ? _camera.aperture_ratio : 1.0f;
    const auto camera_aperture_blades =
        _camera.aperture_blades < 3u ? 0u : _camera.aperture_blades;
    const auto camera_aperture_rotation = _camera.aperture_rotation;
    const auto background = scene->background;
    const auto camera_may_be_inside_volume =
        (!camera.optics.ideal_projection && scene->volume_metadata.has_volumes()) ||
        VolumeSceneMetadataComponent{}.camera_may_be_inside_volume(
            scene->volume_metadata,
            CameraVolumeBoundsQuery{
                .projection = camera_projection,
                .transform = _camera.transform,
                .aspect = camera_aspect,
                .horizontal_tangent = camera_horizontal_tangent,
                .vertical_tangent = camera_vertical_tangent,
                .orthographic_vertical_span = camera_ortho_vertical_span,
                .shift_x = camera_shift_x,
                .shift_y = camera_shift_y,
                .near_clip = camera_near,
                .aperture_radius = camera_aperture_radius,
                .focal_distance = camera_focal_distance,
                .aperture_ratio = camera_aperture_ratio});
    const auto pass_alpha_threshold =
        std::clamp(settings.pass_alpha_threshold, 0.0f, 1.0f);
    const auto requested_frames = scene->ooc_wavefront_capacity
        ? std::min(scene->ooc_wavefront_capacity, _options.wavefront_frame_capacity)
        : _options.wavefront_frame_capacity;
    const auto frames = planned_wavefront_frames(
        {scene->device, integrator.integrator_config, static_cast<std::uint32_t>(count),
         _options.scheduler, _options.batch_film.samples, max_bounces,
         scene->subsurface_accel.has_value(), scene->kernel_shader_count()},
        requested_frames);
    const auto wavefront_capacity_plan =
        WavefrontFrameCapacityPlan::make(count, frames ? frames : requested_frames);
    // A zero frame request is permitted for schedulers that do not allocate
    // coroutine frames. Keep the signature valid without
    // weakening the nonzero validation of every wavefront scheduler.
    const auto wavefront_frame_capacity =
        wavefront_capacity_plan
            ? wavefront_capacity_plan->effective_capacity
            : 1u;
    const auto window_width = std::max(render_window.width, 1u);
    const auto window_width_div = core::make_fast_div_u32(window_width);
    _kernel_parameters = RenderKernelParameters{
        .window_x = render_window.x,
        .window_y = render_window.y,
        .window_width = window_width,
        .full_width = std::max(settings.full_extent.width, 1u),
        .full_height = std::max(settings.full_extent.height, 1u),
        .seed = settings.seed,
        .max_bounces = max_bounces,
        .min_bounces = min_bounces,
        .max_diffuse_bounces = max_diffuse_bounces,
        .max_glossy_bounces = max_glossy_bounces,
        .max_transmission_bounces = max_transmission_bounces,
        .max_volume_bounces = max_volume_bounces,
        .transparent_min_bounces = transparent_min_bounces,
        .transparent_max_bounces = transparent_max_bounces,
        .transparent_background = settings.transparent_background ? 1u : 0u,
        .path_trace_enabled = _options.path_trace ? 1u : 0u,
        .path_trace_pixel_x =
            _options.path_trace ? _options.path_trace->pixel_x : 0u,
        .path_trace_pixel_y =
            _options.path_trace ? _options.path_trace->pixel_y : 0u,
        .path_trace_sample =
            _options.path_trace ? _options.path_trace->sample : 0u,
        .analytic_light_count = scene->light_count,
        .portal_count = scene->portal_count,
        .ambient_occlusion_object_distance_count =
            scene->ambient_occlusion_object_distance_count,
        .ambient_occlusion_bounces = integrator.ambient_occlusion_bounces,
        .ambient_occlusion_factor = integrator.ambient_occlusion_factor,
        .ambient_occlusion_distance = integrator.ambient_occlusion_distance,
        .sample_clamp_direct = sample_clamp_direct,
        .sample_clamp_indirect = sample_clamp_indirect,
        .filter_glossy = filter_glossy,
        .light_inv_rr_threshold = light_inv_rr_threshold,
        .camera_horizontal_tangent = camera_horizontal_tangent,
        .camera_vertical_tangent = camera_vertical_tangent,
        .camera_ortho_vertical_span = camera_ortho_vertical_span,
        .camera_shift_x = camera_shift_x,
        .camera_shift_y = camera_shift_y,
        .camera_near = camera_near,
        .camera_far = camera_far,
        .camera_aperture_radius = camera_aperture_radius,
        .camera_focal_distance = camera_focal_distance,
        .camera_aperture_ratio = camera_aperture_ratio,
        .camera_aperture_blades = camera_aperture_blades,
        .camera_aperture_rotation = camera_aperture_rotation,
        .pass_alpha_threshold = pass_alpha_threshold,
        .background = background,
        .background_guided_sun_axis = scene->background_guided_sun_axis,
        .camera_transform = camera_transform,
        .camera_inverse_transform = core::device::pack(
            core::transform::inverse_affine(_camera.transform)),
        .camera_raster_to_camera = core::device::pack(camera_setup.raster_to_camera),
        .camera_world_to_ndc = core::device::pack(camera_setup.world_to_ndc),
        .camera_dx = core::device::pack(camera_setup.dx),
        .camera_dy = core::device::pack(camera_setup.dy),
        .camera_inv_aperture_ratio = 1.0f / camera_aperture_ratio,
        .camera_distortion = {calibration.distortion, calibration.quartic,
                              calibration.curvature_x, calibration.curvature_y},
        .camera_film = _camera.model.effective_kind() == scene::CameraModelKind::classic_3de
                           ? luisa::make_float2(calibration.focal_over_radius,
                                               1.0f / calibration.anamorphic_squeeze)
                           : luisa::make_float2(0.0f),
        .nee_ris_max_candidates = nee_ris_enabled ? nee_ris_max_m : 1u,
        .nee_ris_probe_active = 0u};
    _kernel_parameters.window_width_div_mul = window_width_div.mul;
    _kernel_parameters.window_width_div_shift = window_width_div.shift;
    _configured_nee_ris_max_candidates =
        _kernel_parameters.nee_ris_max_candidates;

    const auto diagnostics = diagnostic_pass_storage(
        _options.tuning.recording.optional_light_passes && _options.scheduler == PathScheduler::wavefront_staged,
        settings.passes);
    const auto &spectrum_cfg = integrator.spectrum;
    const bool xyz3_force_collapse =
        SpectrumRegistry::instance().support(spectrum_cfg).xyz3_collapse &&
        _options.tuning.xyz3_force_collapse;
    return SessionKernelSignature{
        .camera = camera,
        .project_secondary_footprint =
            settings.secondary_footprint == scene::SecondaryFootprint::projected,
        .medium_emission_requires_bounce =
            integrator.maximum_bounces_include_direct && scene->volume_metadata.has_volumes(),
        .camera_may_be_inside_volume = camera_may_be_inside_volume,
        .next_event_estimation = next_event_estimation,
        .use_light_tree = use_light_tree,
        .direct_light_sampling = direct_light_sampling,
        .nee_ris_enabled = nee_ris_enabled,
        .nee_ris_adaptive = nee_ris_enabled && integrator.nee_ris_adaptive,
        .reflective_caustics = reflective_caustics,
        .refractive_caustics = refractive_caustics,
        .has_filter_glossy = integrator.filter_glossy > 0.0f,
        .surface_reflection_limit = integrator.surface_reflection_limit,
        .ambient_occlusion_bounce_approximation =
            integrator.ambient_occlusion_bounces != 0u,
        .transparent_background = settings.transparent_background,
        .transparent_max_bounces = transparent_max_bounces,
        .wavefront_frame_capacity = wavefront_frame_capacity,
        .spectrum = spectrum_cfg,
        .xyz3_force_collapse = xyz3_force_collapse,
        .sampler = integrator.sampler,
        .integrator_config = integrator.integrator_config,
        .caustics = caustics,
        .sms_unbiased = integrator.sms_unbiased,
        .sms_max_trials = integrator.sms_max_trials,
        .photon_provider = selection.photons,
        .sppm = selection.photons ? integrator.sppm : scene::SppmConfig{},
        .captured_query_pixels = integrator.integrator_config.caches_path()
                                     ? static_cast<std::uint32_t>(count) : 0u,
        // Progressive counts and photon radii are indexed in window space.
        .sppm_pixels = selection.photons
                           ? static_cast<std::uint32_t>(count) : 0u,
        .sppm_pass = std::any_of(settings.passes.begin(), settings.passes.end(),
                                [](const auto &p) { return p.kind == PassKind::sppm_caustic; }),
        .sppm_volume_pass = std::any_of(settings.passes.begin(), settings.passes.end(),
                                       [](const auto &p) { return p.kind == PassKind::sppm_volume_caustic; }),
        .diagnostics = diagnostics,
        .texture_lod_telemetry_enabled =
            _options.texture_lod_telemetry.has_value(),
        .valid = true};
}

void DeviceSession::initialize_executor(
    const SessionKernelSignature &signature,
    std::size_t count,
    bool clear_film_on_build,
    bool skip_vt_preflight) {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.session.initialize_executor");
    if (const char *enabled = std::getenv("PSYCLES_CURVE_PROFILE");
        enabled && std::string_view{enabled} == "1" && _scene &&
        !_scene->curve_geometries.empty() && !_scene->curve_profile) {
        if (const char *value = std::getenv("PSYCLES_CURVE_PROFILE_LOG2")) {
            const auto end = value + std::string_view{value}.size();
            std::uint32_t shift{};
            const auto result = std::from_chars(value, end, shift);
            if (result.ec == std::errc{} && result.ptr == end && shift <= 16u) {
                _scene->curve_profile_log2 = shift;
            }
        }
        using C = CurveRibbonProbe;
        if (const auto *audit = std::getenv("PSYCLES_CURVE_AUDIT");
            audit && (std::string_view{audit} == "1" || std::string_view{audit} == "guard")) {
            if (const auto *mode = std::getenv("PSYCLES_CURVE_BOUNDS");
                mode && (std::string_view{mode} == "bezier" || std::string_view{mode} == "guarded")) {
                LUISA_WARNING("PSYCLES_CURVE_AUDIT_JSON={{\"complete\":false,"
                              "\"passed\":false,\"reason\":\"requires_control_bounds\"}}");
            } else {
                _scene->curve_audit.emplace(_scene->device.create_buffer<luisa::uint4>(
                    static_cast<std::size_t>(C::audit_capacity) * C::audit_vectors));
            }
        }
        _scene->curve_profile.emplace(_scene->device.create_buffer<luisa::uint>(
            _scene->curve_audit ? C::audit_word_count : C::word_count));
        static constexpr std::array<luisa::uint, C::audit_word_count> zero{};
        _stream << _scene->curve_profile->copy_from(zero.data()) << synchronize();
    }
    const bool tl_active =
        _scene && _scene->device &&
        platform::execution_policy(_scene->device).properties.timeline_active;
    const auto session_device_features =
        _scene ? _scene->device_features : core::device::FeatureSet{};
    const core::device::RecordingScope recording{
        session_device_features, _options.tuning.native_sfu_fast_math,
        _options.tuning.recording};
    auto light_transport = make_light_transport_callables(
        signature.direct_light_sampling);
    auto light_distribution_sample_callable =
        make_light_distribution_sample_callable(_scene);
    auto light_tree_callables = make_light_tree_callables(
        _scene, _scene->volume_metadata.stack_size != 0u);
    auto surface_callables = make_surface_callables(_scene);
    const bool needs_initial_shadow_trace =
        _options.scheduler == PathScheduler::megakernel ||
        _options.scheduler == PathScheduler::megakernel_per_sample;
    using NullFnBuilder =
        luisa::shared_ptr<const luisa::compute::detail::FunctionBuilder>;
    auto shadow_trace_callables =
        needs_initial_shadow_trace
            ? make_shadow_trace_callables(_scene)
            : ShadowTraceCallables{
                  .intersect = nullptr,
                  .shade_surface = EvaluateShadowSurfaceCallable{NullFnBuilder{}},
                  .trace = TraceShadowCallable{NullFnBuilder{}}};
    std::shared_ptr<const PathVolumeStateComponent> volume_state;
    if (_scene->volume_metadata.stack_size != 0u) {
        volume_state = make_path_volume_state_component();
    }
    const auto diagnostic_layout = path_diagnostic_buffer_layout(_options);
    if (_scene->ooc_instance_partition_cache && !_off_camera_partition_witness &&
        signature.camera.projection == CameraProjection::perspective) {
        const char *setting = std::getenv("PSYCLES_OOC_PART_OFFCAMERA_WITNESS");
        if (setting && std::string_view{setting} == "1") {
            _off_camera_partition_witness = _scene->device.create_buffer<luisa::uint>(
                OffCameraPartitionWitness::word_count);
            static constexpr luisa::uint zero = 0u;
            _stream << _off_camera_partition_witness.view(0u, 1u).copy_from(&zero);
        }
    }
    PathKernelConfig kernel_config{
        .scene = _scene,
        .camera = signature.camera,
        .project_secondary_footprint = signature.project_secondary_footprint,
        .medium_emission_requires_bounce = signature.medium_emission_requires_bounce,
        .next_event_estimation = signature.next_event_estimation,
        .use_light_tree = signature.use_light_tree,
        .reflective_caustics = signature.reflective_caustics,
        .refractive_caustics = signature.refractive_caustics,
        .has_filter_glossy = signature.has_filter_glossy,
        .surface_reflection_limit = signature.surface_reflection_limit,
        .has_subsurface = _scene->has_subsurface,
        .ambient_occlusion_bounce_approximation =
            signature.ambient_occlusion_bounce_approximation,
        .path_trace_enabled = _options.path_trace.has_value(),
        .diagnostics = signature.diagnostics,
        .surface_closure_count_histogram_enabled =
            static_cast<bool>(_options.surface_closure_count_histogram),
        .surface_closure_count_histogram_base = static_cast<std::uint32_t>(
            diagnostic_layout.surface_closure_count_histogram_base),
        .staged_surface_sorting = _options.staged_surface_sorting,
        .volume_stack_size = _scene->volume_metadata.stack_size,
        .transparent_max_bounces = signature.transparent_max_bounces,
        .camera_may_be_inside_volume = signature.camera_may_be_inside_volume,
        .sampler = _sampler,
        .volume_state = std::move(volume_state),
        .light_transport = std::move(light_transport),
        .light_distribution_sample =
            std::move(light_distribution_sample_callable),
        .light_tree = std::move(light_tree_callables),
        .surfaces = std::move(surface_callables),
        .background_sampling = _background_sampling,
        .volume_majorants = _volume_majorants,
        .intersect_shadow = std::move(shadow_trace_callables.intersect),
        .shade_shadow_surface =
            std::move(shadow_trace_callables.shade_surface),
        .trace_shadow = std::move(shadow_trace_callables.trace),
        .texture_lod_pixel_buffer =
            signature.texture_lod_telemetry_enabled ? &_lod_telemetry_pixels
                                                    : nullptr,
        .texture_lod_stat_buffer =
            signature.texture_lod_telemetry_enabled ? &_lod_telemetry_stats
                                                    : nullptr,
        .enable_virtual_texture_cache =
            _options.virtual_texture_cache.enabled,
        .enable_ooc_accel_cache = _options.ooc_accel_cache.enabled,
        .enable_ooc_instance_partition =
            _options.ooc_instance_partition.enabled && _scene &&
            _scene->ooc_instance_partition_cache != nullptr,
        .off_camera_partition_witness =
            _off_camera_partition_witness && signature.camera.projection == CameraProjection::perspective
                ? &_off_camera_partition_witness : nullptr,
        .spectrum = _spectrum,
        .integrator = _integrator,
        .xyz3_force_collapse = signature.xyz3_force_collapse,
        .tuning = _options.tuning,
        .caustics = signature.caustics,
        .sms_unbiased = signature.sms_unbiased,
        .sms_max_trials = signature.sms_max_trials,
        .sppm = signature.sppm,
        .nee_ris_table = signature.nee_ris_enabled
                             ? NeeRisTileTableBinding{
                                   .tile_m = &_nee_ris_tile_m,
                                   .tile_stats = &_nee_ris_tile_stats,
                                   .warp_size = _scene->device.compute_warp_size()}
                             : NeeRisTileTableBinding{},
        .transparent_background = signature.transparent_background,
        .device_features = session_device_features};

    PathKernelExecutorConfig executor_config{
        .scheduler = _options.scheduler,
        .render_pixel_count = static_cast<std::uint32_t>(count),
        .wavefront_frame_capacity = signature.wavefront_frame_capacity,
        .wavefront_execution_block_size = _options.wavefront_execution_block_size,
        .wavefront_graph_worker_count = _options.wavefront_graph_worker_count,
        .wavefront_graph_selective_scheduling =
            _options.wavefront_graph_selective_scheduling,
        .wavefront_graph_refill_threshold =
            _options.wavefront_graph_refill_threshold,
        .wavefront_counter_readback_batch_size =
            _options.wavefront_counter_readback_batch_size,
        .wavefront_counter_readback_pipeline_depth =
            _options.wavefront_counter_readback_pipeline_depth,
        .wavefront_tail_megakernel_threshold =
            _options.wavefront_tail_megakernel_threshold,
        .parallel_surface_tasks = _options.parallel_surface_tasks,
        .persistent_worker_count = _options.persistent_worker_count,
        .persistent_block_size = _options.persistent_block_size,
        .persistent_fetch_size = _options.persistent_fetch_size,
        .persistent_shared_memory_soa = _options.persistent_shared_memory_soa,
        .persistent_global_memory_extension =
            _options.persistent_global_memory_extension,
        .shader_option = {
            .enable_cache = render_shader_cache_enabled(_options.tuning),
            .enable_fast_math = _options.enable_fast_math,
            .assume_no_packed_textures = !_scene->may_have_packed_textures,
            .enable_driver_optimization =
                render_shader_driver_optimization_enabled(
                    _scene->device, _options.scheduler, _options.tuning)},
        .tuning = _options.tuning};

    PreflightOverlapHandle preflight_handle;
    const bool vt_sched =
        (_options.scheduler == PathScheduler::wavefront ||
         _options.scheduler == PathScheduler::wavefront_staged);
    const bool run_preflight =
        !skip_vt_preflight &&
        vt_sched && _options.virtual_texture_cache.enable_preflight &&
        _scene && _scene->virtual_texture_cache &&
        _scene->virtual_texture_cache->has_virtual_images() &&
        !_scene->virtual_texture_cache->eager_fallback_active();
    if (run_preflight) {
        if (tl_active) {
            static_cast<void>(
                _scene->device.impl()->query("timeline_mark:preflight_begin"));
        }
        preflight_handle = start_vt_preflight(
            _scene, signature, _pixel_filter_table, _kernel_parameters,
            VtPreflightConfig{
                .overlap_pso = _options.virtual_texture_cache.preflight_overlap_pso,
                .stride = _options.virtual_texture_cache.preflight_stride,
                .bounces = _options.virtual_texture_cache.preflight_bounces,
                .width = _window.width,
                .height = _window.height,
                .shader_option = executor_config.shader_option});
        executor_config.on_before_register_extensions = [&preflight_handle]() {
            preflight_handle.join();
        };
    }

    bool film_cleared = false;
    if (clear_film_on_build) {
        executor_config.on_after_coroutine_build = [this, count, &film_cleared]() {
            clear_film_buffers(count);
            film_cleared = true;
        };
    }

    const auto pso_t0 = std::chrono::steady_clock::now();
    _kernel_signature.valid = false;
    _photon_map.reset();
    _custom_integrator_runner.reset();
    _render_executor = PathKernelExecutor{};
    _stream << synchronize();
    if (_integrator) {
        const auto depth_phase = _executor_build_count == 0u
                                     ? RunnerMemoryAuditPhase::first_build
                                     : RunnerMemoryAuditPhase::rebuild;
        _custom_integrator_runner = _integrator->create_custom_runner(
            kernel_config, executor_config);
        if (dynamic_cast<RenderMemoryProvider *>(
                _custom_integrator_runner.get()) != nullptr) {
            std::uint64_t full_res_target = 0ull;
            if (audit_runner_depth_memory(signature, count, depth_phase, &full_res_target)) {
                // First build crossed the steady ceiling only after exact pre-allocation
                // connection/indirect quotes were evaluated while OOC was still full-resident.
                // Release the unprepared runner before disabling full residency so eager
                // shaders recompile with geometry replay bound.
                _custom_integrator_runner.reset();
                _stream << synchronize();
                if (_scene && _scene->ooc_accel_cache) {
                    const auto trimmed = _scene->ooc_accel_cache->trim_to_target_bytes(
                        full_res_target, _stream, /*allow_disable_full_residency=*/true);
                    if (trimmed > 0ull) {
                        const auto &after_stats = _scene->ooc_accel_cache->stats();
                        if (after_stats.gpu_budget_bytes == 0ull ||
                            after_stats.gpu_budget_bytes >=
                                planner_synthetic_budget_threshold_bytes) {
                            _scene->ooc_accel_cache->set_effective_gpu_budget_bytes(
                                std::max<std::uint64_t>(
                                    after_stats.resident_blas_bytes, 256ull << 20u));
                        }
                        _scene->vram_plan.batch_trim_hysteresis_active = true;
                        ++_scene->vram_plan.trim_events;
                        _scene->vram_plan.total_trimmed_bytes += trimmed;
                    }
                }
                _custom_integrator_runner = _integrator->create_custom_runner(
                    kernel_config, executor_config);
                static_cast<void>(audit_runner_depth_memory(signature, count, depth_phase));
            }
        }
        prepare_runner_depth(_custom_integrator_runner.get(), _kernel_parameters.max_bounces);
    }
    // The estimator and the shared camera walk cover disjoint path
    // classes. Emitter and boundary transmission stay in the estimator.
    // The shared walk includes direct phase lighting at depth zero.
    const auto create_scattered_path = _custom_integrator_runner && _scene->may_scatter_volume()
                                           ? _integrator->capabilities().create_scattered_path
                                           : nullptr;
    if (create_scattered_path) {
        kernel_config.scattered_radiance_only = true;
        kernel_config.integrator = create_scattered_path(_integrator->config());
        executor_config.on_before_register_extensions = {};
    }
    if (!_custom_integrator_runner || create_scattered_path) {
        if (signature.photon_provider) {
            _photon_map = signature.photon_provider->create_map(
                kernel_config, executor_config, signature.sppm_pass, signature.sppm_volume_pass);
            kernel_config.photon_map = _photon_map;
        }
        if (_options.adaptive_wavefront_capacity &&
            !platform::execution_policy(_scene->device).is_cpu() &&
            (_options.scheduler == PathScheduler::wavefront ||
             _options.scheduler == PathScheduler::wavefront_staged)) {
            const auto &cache = _scene->ooc_accel_cache;
            const auto telemetry = cache
                ? query_planner_budget_telemetry(
                      _scene->device, cache->peak_os_budget_bytes(),
                      cache->stats().gpu_budget_bytes > 0u
                          ? std::optional{cache->stats().gpu_budget_bytes}
                          : std::nullopt)
                : query_planner_budget_telemetry(_scene->device);
            const auto steady = compute_steady_local_ceiling(telemetry);
            executor_config.scheduler_budget = steady.live_headroom_bytes;
        }
        _render_executor = build_path_kernel_executor(
            _scene->device, kernel_config, executor_config);
    }
    ++_executor_build_count;
    _built_structural_generation =
        _scene ? _scene->structural_generation : 0u;
    _built_lod_pixel_buffer_handle =
        signature.texture_lod_telemetry_enabled
            ? _lod_telemetry_pixels.handle()
            : luisa::compute::invalid_resource_handle;
    _built_lod_stat_buffer_handle =
        signature.texture_lod_telemetry_enabled
            ? _lod_telemetry_stats.handle()
            : luisa::compute::invalid_resource_handle;
    _built_nee_ris_tile_m_handle =
        signature.nee_ris_enabled
            ? _nee_ris_tile_m.handle()
            : luisa::compute::invalid_resource_handle;
    _built_nee_ris_tile_stats_handle =
        signature.nee_ris_enabled
            ? _nee_ris_tile_stats.handle()
            : luisa::compute::invalid_resource_handle;
    const auto pso_t1 = std::chrono::steady_clock::now();
    preflight_handle.join();
    if (clear_film_on_build && !film_cleared) {
        clear_film_buffers(count);
    }
    if (tl_active) {
        static_cast<void>(
            _scene->device.impl()->query("timeline_mark:pso_compile_end"));
    }
    if (_scene && _scene->virtual_texture_cache) {
        const double pso_ms =
            std::chrono::duration<double, std::milli>(pso_t1 - pso_t0).count();
        _scene->virtual_texture_cache->set_pso_compile_ms(pso_ms);
    }
}

bool DeviceSession::audit_runner_depth_memory(
    const SessionKernelSignature &signature,
    std::size_t count,
    RunnerMemoryAuditPhase phase,
    std::uint64_t *out_full_residency_target) {
    if (!_scene || !_scene->ooc_accel_cache || !_custom_integrator_runner ||
        platform::execution_policy(_scene->device).is_cpu()) {
        return false;
    }
    const RenderMemoryRequest memory_request{
        _scene->device, signature.integrator_config, static_cast<std::uint32_t>(count),
        _options.scheduler, _options.batch_film.samples, _kernel_parameters.max_bounces,
        _scene->subsurface_accel.has_value(), _scene->kernel_shader_count()};
    // Include eager schedulers as well as runners waiting for depth-specific
    // compilation. Planned growth must exclude all already-live buffers.
    // Already-live eager schedulers stay in `current` (already reflected in live_usage);
    // only unallocated buffers, cold/replaced depth-specialized scheduler quotes, and
    // dispatch transient headroom enter `additional`.
    const auto runner_plan = plan_integrator_memory(
        memory_request, _custom_integrator_runner.get());
    const auto &ooc_stats = _scene->ooc_accel_cache->stats();
    const auto telemetry = query_planner_budget_telemetry(
        _scene->device, _scene->ooc_accel_cache->peak_os_budget_bytes(),
        ooc_stats.gpu_budget_bytes > 0ull
            ? std::optional{ooc_stats.gpu_budget_bytes}
            : std::nullopt);
    const auto steady = compute_steady_local_ceiling(telemetry);
    const std::uint64_t live_usage = telemetry.local_usage_bytes.value_or(0ull);
    const bool can_replay_geometry =
        _options.ooc_accel_cache.enabled &&
        (phase == RunnerMemoryAuditPhase::reuse
             ? live_execution_replays_geometry(
                   _custom_integrator_runner.get(), _render_executor)
             : supports_upcoming_geometry_replay(
                   _scene->device, _options.scheduler, _integrator.get()));
    const auto trim = trim_hysteresis_decision(
        live_usage, runner_plan.additional, steady,
        _scene->vram_plan.batch_trim_hysteresis_active);
    std::uint64_t trimmed_blas_bytes = 0ull;
    if (trim.should_trim && can_replay_geometry && trim.target_reclaim_bytes > 0ull &&
        ooc_stats.resident_blas_bytes > 0ull && ooc_stats.ooc_eligible_geometries > 0ull) {
        const std::uint64_t target_resident =
            saturating_sub_u64(ooc_stats.resident_blas_bytes, trim.target_reclaim_bytes);
        if (ooc_stats.full_residency) {
            if (phase == RunnerMemoryAuditPhase::first_build && !_photon_map &&
                out_full_residency_target != nullptr) {
                *out_full_residency_target = target_resident;
                return true;
            }
        } else {
            trimmed_blas_bytes = _scene->ooc_accel_cache->trim_to_target_bytes(
                target_resident, _stream, /*allow_disable_full_residency=*/false);
            if (trimmed_blas_bytes > 0ull) {
                if (ooc_stats.gpu_budget_bytes == 0ull ||
                    ooc_stats.gpu_budget_bytes >=
                        planner_synthetic_budget_threshold_bytes) {
                    _scene->ooc_accel_cache->set_effective_gpu_budget_bytes(
                        std::max<std::uint64_t>(
                            _scene->ooc_accel_cache->stats().resident_blas_bytes,
                            256ull << 20u));
                }
                _scene->vram_plan.batch_trim_hysteresis_active = true;
                ++_scene->vram_plan.trim_events;
                _scene->vram_plan.total_trimmed_bytes += trimmed_blas_bytes;
            }
        }
    } else if (!trim.should_trim && can_replay_geometry && !ooc_stats.full_residency &&
               ooc_stats.total_charged_blas_bytes > 0ull &&
               !_options.ooc_accel_cache.initial_resident_limit.has_value() &&
               (ooc_stats.gpu_budget_bytes == 0ull ||
                ooc_stats.gpu_budget_bytes >=
                    planner_synthetic_budget_threshold_bytes) &&
               steady.steady_local_ceiling_bytes !=
                   (std::numeric_limits<std::uint64_t>::max)()) {
        const std::uint64_t headroom = saturating_sub_u64(
            steady.steady_local_ceiling_bytes,
            saturating_add_u64(live_usage, runner_plan.additional));
        const std::uint64_t refined_budget = std::clamp<std::uint64_t>(
            saturating_add_u64(ooc_stats.resident_blas_bytes, headroom),
            std::min<std::uint64_t>(256ull << 20u,
                                    ooc_stats.total_charged_blas_bytes),
            ooc_stats.total_charged_blas_bytes);
        if (refined_budget != ooc_stats.gpu_budget_bytes) {
            _scene->ooc_accel_cache->set_effective_gpu_budget_bytes(refined_budget);
        }
    }
    auto &audit = _scene->vram_plan.last_runner_depth_audit;
    ++audit.count;
    audit.phase = phase;
    audit.runner_current_bytes = runner_plan.current;
    audit.runner_retained_bytes = runner_plan.retained;
    audit.upcoming_additional_bytes = runner_plan.additional;
    audit.trimmed_blas_bytes = trimmed_blas_bytes;
    LUISA_INFO(
        "[ResidencyPlanner] Stage-D pre-depth audit: phase={} live_usage={} "
        "steady_ceiling={} health={} runner_current={} runner_retained={} "
        "upcoming_additional={} should_trim={} target_reclaim={} trimmed_blas={} "
        "ooc_budget={} full_residency={} geometry_replay={}",
        runner_memory_audit_phase_name(phase), live_usage,
        steady.steady_local_ceiling_bytes, budget_health_name(steady.health),
        runner_plan.current, runner_plan.retained, runner_plan.additional,
        trim.should_trim, trim.target_reclaim_bytes, trimmed_blas_bytes,
        _scene->ooc_accel_cache->stats().gpu_budget_bytes,
        _scene->ooc_accel_cache->stats().full_residency, can_replay_geometry);
    return false;
}

void DeviceSession::refresh_environment_and_volume_runtime() {
    _background_sampling = build_background_sampling_distribution(
        _scene, _stream, _kernel_parameters);
    if (_scene && _scene->volume_majorant_plan) {
        auto majorants = VolumeMajorantSceneComponent{}.build(
            _scene, _stream, *_scene->volume_majorant_plan, _kernel_parameters);
        LUISA_ASSERT(majorants.ok(), "Native Cycles volume density bake failed: {}",
                     majorants.diagnostic);
        _volume_majorants = std::move(majorants.runtime);
    } else {
        _volume_majorants.reset();
    }
}

void DeviceSession::initialize(const RenderSettings &settings,
                                    const CameraDesc *camera_override) {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.session.initialize");
    [[maybe_unused]] const platform::CostModelScope cost_output{_options.tuning.cost_model_dir};
    const bool tl_active =
        _scene && _scene->device &&
        platform::execution_policy(_scene->device).properties.timeline_active;
    if (tl_active) {
        static_cast<void>(
            _scene->device.impl()->query("timeline_mark:session_init_begin"));
    }
    if (_scene) {
        _camera = camera_override ? *camera_override : _scene->camera;
        _synced_scene_revision = _scene->revision;
    }
    _settings = settings;
    _total_aa_samples = 0u;
    _rendered_samples = 0u;
    _path_trace_delivered = false;
    _last_render_timings.reset();
    _window = effective_window(settings);
    const auto count = std::max<std::size_t>(pixel_count(), 1u);
    auto signature = update_kernel_parameters(settings);
    if (!_integrator || _integrator->config() != signature.integrator_config) {
        _integrator = IntegratorRegistry::instance().create(
            signature.integrator_config);
    }
    prepare_film_buffers(count, settings, /*clear_now=*/false);
    LUISA_ASSERT(_scene && _scene->spectrum_cache,
                 "SceneData requires SpectrumCache.");
    if (!_spectrum || _spectrum->config() != signature.spectrum) {
        _spectrum = _scene->spectrum_cache->get_or_create(
            signature.spectrum, &_stream);
    }
    validate_camera_support(signature);
    if (_spectrum->is_spectral() && _scene->shader_runtime &&
        !_scene->shader_runtime->compilation.illuminants.empty()) {
        _scene->spectrum_cache->ensure_illuminants(
            _scene->shader_runtime->compilation.illuminants, _stream);
    }
    // Inspect the resolved plugin after cache selection, independently of
    // which frontend (if any) supplied a spectrum option.
    if (std::getenv("PSYCLES_SPECTRUM_AUDIT")) {
        LUISA_INFO("PSYCLES_KERNEL_SPECTRUM={} lanes={} spectral={} wavelengths={} "
                   "dispersion_supported={} volume_stack={} volumes={}",
                   _spectrum->name(), _spectrum->dimension(), _spectrum->is_spectral(),
                   _spectrum->has_wavelength_state(), _spectrum->supports_dispersion(),
                   _scene->volume_metadata.stack_size, _scene->volume_metadata.has_volumes());
    }
    if (!_sampler || _sampler->config() != signature.sampler) {
        _sampler = SamplerRegistry::instance().create(
            _scene->device, _stream, signature.sampler);
    }
    const auto target_generation =
        _scene ? _scene->structural_generation : 0u;
    const auto compute_needs_rebuild = [&](const auto &sig) noexcept {
        const bool lod_handles_changed =
            sig.texture_lod_telemetry_enabled &&
            (_built_lod_pixel_buffer_handle != _lod_telemetry_pixels.handle() ||
             _built_lod_stat_buffer_handle != _lod_telemetry_stats.handle());
        const bool nee_ris_handles_changed =
            sig.nee_ris_enabled &&
            (_built_nee_ris_tile_m_handle != _nee_ris_tile_m.handle() ||
             _built_nee_ris_tile_stats_handle != _nee_ris_tile_stats.handle());
        return (_executor_build_count == 0u) ||
               !_kernel_signature.valid ||
               !(sig == _kernel_signature) ||
               (_built_structural_generation != target_generation) ||
               lod_handles_changed ||
               nee_ris_handles_changed;
    };

    if (_scene && _scene->ooc_accel_cache &&
        !platform::execution_policy(_scene->device).is_cpu()) {
        const bool will_rebuild = compute_needs_rebuild(signature);
        const auto &ooc_stats = _scene->ooc_accel_cache->stats();
        const auto telemetry = query_planner_budget_telemetry(
            _scene->device, _scene->ooc_accel_cache->peak_os_budget_bytes(),
            ooc_stats.gpu_budget_bytes > 0ull
                ? std::optional{ooc_stats.gpu_budget_bytes}
                : std::nullopt);
        const auto steady = compute_steady_local_ceiling(telemetry);
        const std::uint64_t live_usage = telemetry.local_usage_bytes.value_or(0ull);
        std::uint64_t upcoming_sppm_bytes = 0ull;
        if (will_rebuild && signature.photon_provider) {
            // A reset can change film extent, photons, guides or output passes
            // independently of the settings used when compiling the scene.
            const auto request = photon::BufferRequest::for_scene(
                *_scene, signature.sppm, signature.sppm_pixels,
                signature.sppm_pass, signature.sppm_volume_pass,
                scheduler::subpath_capacity(
                    _scene->device, _options.scheduler, signature.wavefront_frame_capacity,
                    _options.virtual_texture_cache.enabled || _options.ooc_accel_cache.enabled ||
                        _options.ooc_instance_partition.enabled));
            upcoming_sppm_bytes = photon::replacement_growth(
                request, _photon_map ? _photon_map->storage_bytes() : 0u);
        }
        const RenderMemoryRequest memory_request{
            _scene->device, signature.integrator_config, static_cast<std::uint32_t>(count),
            _options.scheduler, _options.batch_film.samples, _kernel_parameters.max_bounces,
            _scene->subsurface_accel.has_value(), _scene->kernel_shader_count()};
        const bool is_wf = uses_wavefront_frames(memory_request);
        const std::uint64_t wf_frame_bytes = _scene->ooc_wavefront_frame_bytes;
        const std::uint64_t upcoming_wf_bytes =
            (will_rebuild && is_wf)
                ? static_cast<std::uint64_t>(signature.wavefront_frame_capacity) *
                      wf_frame_bytes
                : 0ull;
        const scheduler::ReplayStages upcoming_replay =
            (will_rebuild &&
             !platform::execution_policy(_scene->device).is_scalar_cpu() &&
             scheduler::uses_staged_subpath(_options.scheduler))
                ? scheduler::ReplayStages{
                      .textures = _options.virtual_texture_cache.enabled &&
                                  _scene->virtual_texture_cache &&
                                  _scene->virtual_texture_cache->has_virtual_images() &&
                                  !_scene->virtual_texture_cache->eager_fallback_active(),
                      .geometry = _options.ooc_accel_cache.enabled &&
                                  _scene->ooc_accel_cache &&
                                  _scene->ooc_accel_cache->has_ooc_geometries(),
                      .partitions = _options.ooc_instance_partition.enabled &&
                                    _scene->ooc_instance_partition_cache != nullptr}
                : scheduler::ReplayStages{};
        const auto upcoming_aux_wf_bytes =
            [&](std::uint32_t wf_cap) noexcept -> std::uint64_t {
          if (!will_rebuild || wf_cap == 0u) {
            return 0ull;
          }
          return planned_auxiliary_coro_frame_bytes(
              AuxiliaryCoroFrameRequest{
                  .memory = memory_request,
                  .primary_frame_capacity = wf_cap,
                  .frame_bytes = wf_frame_bytes,
                  .replay = upcoming_replay,
                  .transparent_or_holdout =
                      signature.transparent_background || _scene->may_have_holdout(),
                  .has_non_lambertian = !_scene->has_pure_diffuse_surfaces_only(),
                  .has_transparent_surfaces = _scene->may_have_transparent_surfaces()});
        };
        const auto upcoming_environment = will_rebuild && _scene->background_equal_area_frame
            ? equal_area_cdf_memory(_scene->background_map_width)
            : EnvironmentCdfMemory{};
        // A rebuilding runner has no reusable storage. On reuse, existing
        // buffers are already charged in telemetry. Reserve only growth.
        const auto pass_memory = plan_integrator_memory(
            memory_request, will_rebuild ? nullptr : _custom_integrator_runner.get());
        auto upcoming = pass_memory;
        if (!will_rebuild && _render_executor) {
            CoroSchedulerMemoryAccounting acc{upcoming};
            acc.add_live(_render_executor.device_memory_usage());
        }
        upcoming.request(0u, upcoming_wf_bytes);
        upcoming.request(0u, upcoming_aux_wf_bytes(signature.wavefront_frame_capacity));
        upcoming.request(0u, upcoming_sppm_bytes);
        const bool can_replay_geometry = _options.ooc_accel_cache.enabled &&
            (will_rebuild
                 ? supports_upcoming_geometry_replay(
                       _scene->device, _options.scheduler, _integrator.get())
                 : live_execution_replays_geometry(
                       _custom_integrator_runner.get(), _render_executor));
        const std::uint64_t upcoming_delta = saturating_add_u64(
            upcoming_environment.resident,
            std::max(upcoming_environment.temporary, upcoming.additional));
        const auto trim = trim_hysteresis_decision(
            live_usage, upcoming_delta, steady,
            _scene->vram_plan.batch_trim_hysteresis_active);
        std::uint64_t trimmed_blas_bytes = 0ull;
        if (trim.should_trim) {
            std::uint64_t remaining = trim.target_reclaim_bytes;
            if (is_wf && _options.adaptive_wavefront_capacity &&
                signature.wavefront_frame_capacity > (1u << 15u)) {
                // Credit only frames in the current program, even if the
                // scene budget permits a wider program on the next render.
                const auto orig_frames = signature.wavefront_frame_capacity;
                const auto orig_aux = upcoming_aux_wf_bytes(orig_frames);
                std::uint32_t next_frames = orig_frames;
                while (next_frames > (1u << 15u)) {
                    const std::uint32_t candidate =
                        std::max<std::uint32_t>(next_frames / 2u, 1u << 15u);
                    const std::uint64_t reclaimed =
                        static_cast<std::uint64_t>(orig_frames - candidate) *
                            wf_frame_bytes +
                        saturating_sub_u64(orig_aux, upcoming_aux_wf_bytes(candidate));
                    next_frames = candidate;
                    if (reclaimed >= remaining) {
                        break;
                    }
                }
                if (next_frames < orig_frames) {
                    const std::uint64_t wf_reclaimed =
                        static_cast<std::uint64_t>(orig_frames - next_frames) *
                            wf_frame_bytes +
                        saturating_sub_u64(orig_aux, upcoming_aux_wf_bytes(next_frames));
                    _scene->ooc_wavefront_capacity = next_frames;
                    signature = update_kernel_parameters(settings);
                    remaining = saturating_sub_u64(remaining, wf_reclaimed);
                }
            }
            if (can_replay_geometry && remaining > 0ull && ooc_stats.resident_blas_bytes > 0ull &&
                ooc_stats.ooc_eligible_geometries > 0ull) {
                const std::uint64_t target_resident =
                    saturating_sub_u64(ooc_stats.resident_blas_bytes, remaining);
                trimmed_blas_bytes = _scene->ooc_accel_cache->trim_to_target_bytes(
                    target_resident, _stream,
                    /*allow_disable_full_residency=*/
                    (_executor_build_count == 0u && !_photon_map));
                if (trimmed_blas_bytes > 0ull) {
                    if (ooc_stats.gpu_budget_bytes == 0ull ||
                        ooc_stats.gpu_budget_bytes >=
                            planner_synthetic_budget_threshold_bytes) {
                        _scene->ooc_accel_cache->set_effective_gpu_budget_bytes(
                            std::max<std::uint64_t>(
                                _scene->ooc_accel_cache->stats().resident_blas_bytes,
                                256ull << 20u));
                    }
                    _scene->vram_plan.batch_trim_hysteresis_active = true;
                    ++_scene->vram_plan.trim_events;
                    _scene->vram_plan.total_trimmed_bytes += trimmed_blas_bytes;
                }
            }
        } else if (can_replay_geometry && !ooc_stats.full_residency &&
                   ooc_stats.total_charged_blas_bytes > 0ull &&
                   !_options.ooc_accel_cache.initial_resident_limit.has_value() &&
                   (ooc_stats.gpu_budget_bytes == 0ull ||
                    ooc_stats.gpu_budget_bytes >=
                        planner_synthetic_budget_threshold_bytes) &&
                   steady.steady_local_ceiling_bytes !=
                       (std::numeric_limits<std::uint64_t>::max)()) {
            const std::uint64_t stage_d_headroom = saturating_sub_u64(
                steady.steady_local_ceiling_bytes,
                saturating_add_u64(live_usage, upcoming_delta));
            const std::uint64_t refined_budget = std::clamp<std::uint64_t>(
                saturating_add_u64(ooc_stats.resident_blas_bytes, stage_d_headroom),
                std::min<std::uint64_t>(256ull << 20u,
                                        ooc_stats.total_charged_blas_bytes),
                ooc_stats.total_charged_blas_bytes);
            if (refined_budget != ooc_stats.gpu_budget_bytes) {
                _scene->ooc_accel_cache->set_effective_gpu_budget_bytes(
                    refined_budget);
            }
        }
        if (!will_rebuild && _custom_integrator_runner) {
            auto &audit = _scene->vram_plan.last_runner_depth_audit;
            ++audit.count;
            audit.phase = RunnerMemoryAuditPhase::reuse;
            audit.runner_current_bytes = pass_memory.current;
            audit.runner_retained_bytes = pass_memory.retained;
            audit.upcoming_additional_bytes = pass_memory.additional;
            audit.trimmed_blas_bytes = trimmed_blas_bytes;
        }
        LUISA_INFO(
            "[ResidencyPlanner] Stage-D pre-compile audit: live_usage={} live_budget={} "
            "steady_ceiling={} health={} upcoming_sppm={} wf_frames={} wf_frame_bytes={} "
            "upcoming_wf={} upcoming_cdf={} cdf_scratch={} should_trim={} target_reclaim={} trimmed_blas={} "
            "ooc_budget={} full_residency={} upcoming_pass={} geometry_replay={}",
            live_usage, telemetry.local_budget_bytes.value_or(0ull),
            steady.steady_local_ceiling_bytes, budget_health_name(steady.health),
            upcoming_sppm_bytes, signature.wavefront_frame_capacity, wf_frame_bytes,
            upcoming_wf_bytes, upcoming_environment.resident, upcoming_environment.temporary,
            trim.should_trim, trim.target_reclaim_bytes,
            trimmed_blas_bytes, _scene->ooc_accel_cache->stats().gpu_budget_bytes,
            _scene->ooc_accel_cache->stats().full_residency, pass_memory.additional, can_replay_geometry);
    }

    const bool needs_executor_rebuild = compute_needs_rebuild(signature);
    if (needs_executor_rebuild) {
        // Refresh only when the executor is rebuilt: rebuilding these runtime
        // buffers while reusing an existing executor would leave its captured
        // buffer bindings pointing at freed resources.
        refresh_environment_and_volume_runtime();
        initialize_executor(signature, count, /*clear_film_on_build=*/true);
        _kernel_signature = signature;
        if (_options.ooc_accel_cache.enabled && _scene && _scene->ooc_accel_cache &&
            _scene->ooc_accel_cache->has_ooc_geometries() &&
            !platform::execution_policy(_scene->device).is_cpu()) {
            LUISA_ASSERT(
                supports_upcoming_geometry_replay(
                    _scene->device, _options.scheduler, _integrator.get()) ==
                    live_execution_replays_geometry(
                        _custom_integrator_runner.get(), _render_executor),
                "Pre-compile geometry replay prediction diverged from bound runner/executor residency.");
        }
    } else {
        prepare_runner_depth(_custom_integrator_runner.get(), _kernel_parameters.max_bounces);
        clear_film_buffers(count);
    }
}

bool DeviceSession::update_camera(
    const CameraDesc &camera,
    const RenderSettings &settings) {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.session.update_camera");
    [[maybe_unused]] const platform::CostModelScope cost_output{_options.tuning.cost_model_dir};
    if (!valid_transport_settings(*_scene, settings)) { return false; }
    _camera = camera;
    _cancelled.store(false);
    const auto saved_settings = _settings;
    const auto saved_window = _window;
    const auto saved_parameters = _kernel_parameters;
    _settings = settings;
    _window = effective_window(settings);
    const auto count = std::max<std::size_t>(pixel_count(), 1u);
    const auto signature = update_kernel_parameters(settings);
    const auto target_generation =
        _scene ? _scene->structural_generation : 0u;
    const bool same_lod_extent =
        !signature.texture_lod_telemetry_enabled ||
        (static_cast<std::size_t>(std::max(settings.full_extent.width, 1u)) *
             static_cast<std::size_t>(
                 std::max(settings.full_extent.height, 1u)) *
             4u ==
         _allocated_lod_pixel_slots);
    const bool same_nee_ris_extent =
        !signature.nee_ris_enabled ||
        (nee_ris_slot_count(settings.full_extent.width,
                            settings.full_extent.height) ==
         _allocated_nee_ris_slots);
    // A resized window can change film and pass storage without changing
    // the kernel signature. Re-enter the allocation audit on that path.
    const bool same_extent = saved_window.width == _window.width &&
                             saved_window.height == _window.height;
    if (_executor_build_count > 0u &&
        same_extent && !_photon_map &&
        _kernel_signature.valid &&
        signature == _kernel_signature &&
        _built_structural_generation == target_generation &&
        same_lod_extent &&
        same_nee_ris_extent) {
        if (_scene) {
            _synced_scene_revision = _scene->revision;
        }
        _total_aa_samples = 0u;
        _rendered_samples = 0u;
        _path_trace_delivered = false;
        _last_render_timings.reset();
        if (_kernel_parameters.max_bounces != saved_parameters.max_bounces) {
            if (dynamic_cast<RenderMemoryProvider *>(
                    _custom_integrator_runner.get()) != nullptr) {
                static_cast<void>(audit_runner_depth_memory(
                    signature, count, RunnerMemoryAuditPhase::reuse));
            }
            prepare_runner_depth(_custom_integrator_runner.get(), _kernel_parameters.max_bounces);
        }
        prepare_film_buffers(count, settings);
        return true;
    }
    _settings = saved_settings;
    _window = saved_window;
    _kernel_parameters = saved_parameters;
    // A signature change (e.g. leaving a volume) still targets this camera.
    initialize(settings, &camera);
    return true;
}

}// namespace psycles::render::detail
