#include <psycles/platform/host_profiler.h>
#include <psycles/platform/cost_model.h>
#include <psycles/render/schedule/renderer.h>
#include "session.h"
#include "../integrators/transport/nrc/support.h"
#include "../integrators/transport/manifold/plugin.h"

#include <luisa/core/logging.h>
#include "../world/compiled_scene.h"
#include "../sensors/film/layout.h"
#include "tiled_frame_session.h"

namespace psycles::render {

using namespace detail;

namespace {

[[nodiscard]] bool valid_scheduler_options(
    const EngineConfig &options) noexcept {
    if (options.virtual_texture_cache.enabled &&
        (!valid_virtual_texture_tile_size(
             options.virtual_texture_cache.physical_tile_size) ||
         (options.virtual_texture_cache.gpu_cache_budget_bytes != 0u &&
          options.virtual_texture_cache.gpu_cache_budget_bytes < 64ull * 1024ull))) {
        return false;
    }
    switch (options.scheduler) {
        case PathScheduler::megakernel:
        case PathScheduler::megakernel_per_sample:
            return true;
        case PathScheduler::wavefront:
        case PathScheduler::wavefront_staged:
            return options.wavefront_frame_capacity != 0u &&
                   valid_execution_block_size(
                       options.wavefront_execution_block_size);
        case PathScheduler::wavefront_graph:
            return options.wavefront_frame_capacity != 0u &&
                   options.wavefront_counter_readback_batch_size != 0u &&
                   options.wavefront_counter_readback_pipeline_depth != 0u &&
                   valid_execution_block_size(
                       options.wavefront_execution_block_size);
        case PathScheduler::persistent:
            return valid_persistent_scheduler_shape(
                options.persistent_worker_count,
                options.persistent_block_size,
                options.persistent_fetch_size);
    }
    return false;
}

}// namespace

bool detail::valid_transport_settings(
    const SceneData &scene, const RenderSettings &settings) noexcept {
    const auto &config = settings.integrator.integrator_config;
    const auto selection = IntegratorRegistry::instance().select(settings.integrator);
    const auto &plugin = selection.plugin;
    if (!plugin) {
        LUISA_WARNING("Unknown integrator plugin '{}'.", config.plugin_name);
        return false;
    }
    if (scene.film_grid.tiled() && (!plugin->support().tiled_film || selection.photons)) {
        LUISA_WARNING("Integrator '{}' cannot render film tiles.", plugin->name());
        return false;
    }
    for (const auto &pass : settings.passes) {
        if (pass.kind == scene::PassKind::denoised && !plugin->support().denoising_guides) {
            LUISA_WARNING("Integrator '{}' does not produce spatial denoising guides.", plugin->name());
            return false;
        }
        if (pass.kind == scene::PassKind::denoised &&
            (pass.channels != 4u || !pass.light_group.empty() || scene.film_grid.tiled())) {
            LUISA_WARNING("Spatial denoising requires a complete RGBA window without film tiling or light groups.");
            return false;
        }
        if ((pass.kind == scene::PassKind::sppm_caustic ||
             pass.kind == scene::PassKind::sppm_volume_caustic) && !selection.photons) {
            LUISA_WARNING("Photon passes require a photon integrator.");
            return false;
        }
    }
    if (!SamplerRegistry::instance().find(settings.integrator.sampler)) {
        LUISA_WARNING("Unknown sampler plugin '{}'.", settings.integrator.sampler.plugin_name);
        return false;
    }
    const auto spectrum = SpectrumRegistry::instance().find(settings.integrator.spectrum);
    if (!spectrum) {
        LUISA_WARNING("Unknown spectrum plugin '{}'.", settings.integrator.spectrum.plugin_name);
        return false;
    }
    if (!plugin->support().spectral &&
        (spectrum->support().spectral ||
         settings.integrator.spectrum.detector != nullptr)) {
        LUISA_WARNING(
            "Integrator '{}' supports RGB transport only and cannot render with spectral configuration '{}'.",
            plugin->name(),
            settings.integrator.spectrum.plugin_name.empty()
                ? std::string_view{"detector"}
                : std::string_view{settings.integrator.spectrum.plugin_name});
        return false;
    }
    if (settings.integrator.ambient_occlusion_additive_factor > 0.0f) {
        LUISA_WARNING(
            "Fast GI additive ambient occlusion (ambient_occlusion_additive_factor = {}) is not supported.",
            settings.integrator.ambient_occlusion_additive_factor);
        return false;
    }
    const auto &solver = selection.manifold;
    if (!solver.empty() && (selection.photons ||
                            !CausticsSolverRegistry::instance().find(solver))) {
        LUISA_WARNING("Unknown manifold solver '{}' or conflicting photon pass.", solver);
        return false;
    }
    if (!config.use_nrc) { return true; }
    if (!plugin->support().surface_cache) {
        LUISA_WARNING("Integrator '{}' has no surface cache hook.", plugin->name());
        return false;
    }
    const auto reason = nrc::attachment_error(
        settings, spectrum->support().rgb_cache,
        scene.volume_metadata.has_volumes() || scene.volume_metadata.stack_size != 0u,
        selection.photons || (scene.scene_has_mnee_caustics() && !solver.empty()));
    if (!reason.empty()) {
        LUISA_WARNING("Cannot attach the neural radiance cache. {}", reason);
        return false;
    }
    return true;
}

Engine::Engine(
    luisa::compute::Device device,
    EngineConfig options) noexcept
    : _device{std::move(device)},
      _options{std::move(options)},
      _film_pass_cache{std::make_shared<FilmPassCache>(
          _device, !_options.tuning.disable_shader_cache, _options.tuning.recording)} {}

std::unique_ptr<scene::RenderSession>
Engine::create_session(
    const scene::CompiledScene &scene,
    const RenderSettings &settings) {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.session.create");
    [[maybe_unused]] const platform::CostModelScope cost_output{_options.tuning.cost_model_dir};
    const auto &compiled =
        static_cast<const DeviceScene &>(scene);
    if (settings.full_extent.width == 0u ||
        settings.full_extent.height == 0u ||
        !valid_scheduler_options(_options) ||
        !valid_transport_settings(*compiled.data(), settings)) {
        return nullptr;
    }
    if (const auto &trace = _options.path_trace) {
        if (!trace->sink ||
            trace->pixel_x >= settings.full_extent.width ||
            trace->pixel_y >= settings.full_extent.height) {
            return nullptr;
        }
        const auto window = effective_window(settings);
        const auto raster_y =
            settings.full_extent.height - 1u -
            trace->pixel_y;
        if (
            trace->pixel_x < window.x ||
            trace->pixel_x >= window.x + window.width ||
            raster_y < window.y ||
            raster_y >= window.y + window.height) {
            return nullptr;
        }
    }
    if (
        !_options.next_event_estimation &&
        settings.integrator.direct_light_sampling !=
            scene::DirectLightSampling::
                forward_path_tracing) {
        return nullptr;
    }
    if (
        settings.integrator.direct_light_sampling ==
            scene::DirectLightSampling::
                forward_path_tracing &&
        compiled.data()->light_count > 0u) {
        // Analytic lights are not acceleration-structure primitives yet, so
        // a forward-only path cannot reach them.
        return nullptr;
    }
    for (const auto &pass : settings.passes) {
        if (!supported_pass(pass.kind)) {
            return nullptr;
        }
    }
    const auto &grid = compiled.data()->film_grid;
    if (grid.tiled()) {
        if (!settings.integrator.caustics_solver.empty() &&
            compiled.data()->scene_has_mnee_caustics()) return nullptr;
        auto first = settings;
        first.window = grid.tile(0u).work;
        return std::make_unique<TiledFrameSession>(
            grid, _options.batch_film.samples, settings,
            std::make_unique<DeviceSession>(
                compiled.data(), _options, first, _film_pass_cache->get()));
    }
    return std::make_unique<DeviceSession>(
        compiled.data(), _options, settings, _film_pass_cache->get());
}

}// namespace psycles::render
