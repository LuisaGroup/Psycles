#include "options.h"
#include "diagnostics.h"
#include <psycles/bridge/blender/import/scene.h>
#include <psycles/scene/render.h>
#include <psycles/io/image.h>
#include <psycles/io/progressive_pixel_probe.h>
#include <psycles/render/schedule/renderer.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <luisa/luisa-compute.h>

#include "../common/device.h"
#include <psycles/platform/host_profiler.h>
#include "../common/memory_telemetry.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace {

// Preserve the film extent and raster origin through sampling. Only the
// output sink uses crop-local coordinates and allocates crop-sized images.
class FrameOutput final : public psycles::scene::OutputSink {
    psycles::scene::PixelWindow window{};

public:
    psycles::io::MemoryOutputSink images;

    void begin(const psycles::scene::RenderSettings &settings) override {
        window = settings.window;
        if (!window.width) { return images.begin(settings); }
        auto local = settings;
        local.full_extent = {window.width, window.height};
        local.window = {};
        images.begin(local);
    }

    void write(const psycles::scene::PassTile &tile) override {
        if (!window.width) { return images.write(tile); }
        auto local = tile;
        local.full_extent = {window.width, window.height};
        local.window.x -= window.x;
        local.window.y -= window.y;
        images.write(local);
    }

    void end(bool cancelled) override { images.end(cancelled); }
};

class MemoryPathTraceSink final
    : public psycles::render::PathTraceSink {

private:
    std::optional<psycles::render::PathTrace> _trace;

public:
  void write(const psycles::render::PathTrace &trace) override {
        _trace = trace;
    }

  [[nodiscard]] const std::optional<psycles::render::PathTrace> &
    trace() const noexcept {
        return _trace;
    }
};

class MemorySurfaceClosureCountHistogramSink final
    : public psycles::render::
          SurfaceClosureCountHistogramSink {

private:
    std::optional<psycles::render::
                      SurfaceClosureCountHistogram>
        _histogram;

public:
    void write(
        const psycles::render::
            SurfaceClosureCountHistogram &histogram) override {
        _histogram = histogram;
    }

    [[nodiscard]] const std::optional<
        psycles::render::SurfaceClosureCountHistogram> &
    histogram() const noexcept {
        return _histogram;
    }
};


}// namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    psycles::apps::blender::Command command;
    const int status = command.parse(argc, argv);
    if (status != EXIT_SUCCESS) { return status; }
    try {
        return command.run();
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return EXIT_FAILURE;
    } catch (...) {
        std::cerr << "error: unknown exception\n";
        return EXIT_FAILURE;
    }
}

int psycles::apps::blender::Command::run() {
    const auto program_begin = std::chrono::steady_clock::now();
    auto emit_phase = [&](std::string_view phase,
                          const std::string &detail = {}) {
        luisa::log_flush();
        const auto now_sys = std::chrono::system_clock::now();
        const auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                now_sys.time_since_epoch()) %
            1000;
        const auto tt = std::chrono::system_clock::to_time_t(now_sys);
        std::tm local_tm{};
#ifdef _WIN32
        localtime_s(&local_tm, &tt);
#else
        localtime_r(&tt, &local_tm);
#endif
        const auto elapsed =
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() - program_begin)
                .count();
        char ts[32];
        std::snprintf(ts, sizeof(ts), "%04d-%02d-%02d %02d:%02d:%02d.%03d",
                      local_tm.tm_year + 1900, local_tm.tm_mon + 1,
                      local_tm.tm_mday, local_tm.tm_hour, local_tm.tm_min,
                      local_tm.tm_sec, static_cast<int>(ms.count()));
        std::cout << "[phase] " << ts << " (+" << std::fixed
                  << std::setprecision(3) << elapsed << "s) " << phase;
        if (!detail.empty()) {
            std::cout << ' ' << detail;
        }
        std::cout << '\n' << std::flush;
        std::fflush(stdout);
    };
    if (show_help || (!devices.list_devices && (bundle.empty() || output.empty()))) {
        (show_help ? std::cout : std::cerr)
            << "usage: psycles_render_blender_scene <export-directory> <output.ppm> [options]\n"
               "  --backend <name> (default fallback)\n"
               "  --width <px> --height <px> --spp <n> (default from scene)\n"
               "  --sample-first <index> --sample-count <n> --progressive-chunk <n>\n"
               "  --crop x,y,w,h (top left origin)\n"
               "  --path-trace <file> --trace-x <x> --trace-y <y> --trace-sample <index>\n"
               "  --sample-chunks <file> --probe-chunk-size <n> --probe-full-frame <0|1>\n"
               "  --surface-closure-count-histogram <file>\n"
               "  --scheduler <megakernel|megakernel-per-sample|wavefront|wavefront-graph|"
               "wavefront-staged|persistent>\n"
               "  --wavefront-frame-capacity <auto|n> --wavefront-execution-block-size <n>\n"
               "  --wavefront-counter-readback-batch-size <n> --wavefront-counter-readback-pipeline-depth <n>\n"
               "  --wavefront-tail-megakernel-threshold <auto|n> --wavefront-graph-worker-count <n>\n"
               "  --wavefront-graph-selective <0|1> --wavefront-graph-refill-threshold <n>\n"
               "  --persistent-worker-count <n> --persistent-block-size <n> --persistent-fetch-size <n>\n"
               "  --staged-surface-sorting <0|1> --parallel-surface-tasks <0|1> --fast-math <0|1>\n"
               "  --spectrum <name> --sampler <name> --integrator <name> (default path)\n"
               "  --nrc-cache               Attach an online RGB radiance cache to the path tracer\n"
               "  --combined-only           Omit default auxiliary passes\n"
               "  --oidn3-weights FILE      Spatial denoising for preview and separate Denoised pass\n"
               "  --oidn3-stripe-rows N     Inference stripe height, multiple of 32 (default 192)\n"
               "  --depth-pass              Include camera Z in the linear EXR\n"
               "  --vram-trace              Record device memory beside the output (.vram.csv)\n"
               "  --require-free-vram-mib N  Require N MiB of device budget before scene upload\n"
            << psycles::apps::device_help;
        return show_help ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (devices.backend.empty()) devices.backend = "fallback";
    const auto backend_name = std::string_view{devices.backend};
    if (!devices.prepare(executable)) return EXIT_FAILURE;
    if (devices.list_devices) return EXIT_SUCCESS;

    emit_phase("start", "backend=" + std::string{backend_name});
    const auto load_begin = std::chrono::steady_clock::now();
    auto imported = [&] {
        [[maybe_unused]] auto zone = psycles::platform::host_profiler::zone("psycles.app.load_blender");
        return psycles::adapter::blender::load_blender_scene_bundle(bundle);
    }();
    const auto load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      load_begin)
            .count();
    emit_phase("scene_loaded", "load_s=" + std::to_string(load_seconds));
    for (const auto &diagnostic : imported.diagnostics) {
        std::cerr
            << (diagnostic.severity ==
                    psycles::adapter::blender::BlenderSceneDiagnosticSeverity::error
                    ? "error: "
                    : "warning: ")
            << diagnostic.message << '\n';
    }
    if (!imported.ok()) {
        return EXIT_FAILURE;
    }
    if (spectrum_override.has_value()) {
        imported.integrator.spectrum = *spectrum_override;
    }
    if (sampler_override.has_value()) {
        imported.integrator.sampler = *sampler_override;
    }
    if (integrator_override.has_value()) {
        const auto prev_samples =
            imported.integrator.integrator_config.ao_samples;
        const auto prev_distance =
            imported.integrator.integrator_config.ao_distance;
        imported.integrator.integrator_config = *integrator_override;
        imported.integrator.integrator_config.ao_samples = prev_samples;
        imported.integrator.integrator_config.ao_distance = prev_distance;
    }
    if (ao_samples_override.has_value()) {
        imported.integrator.integrator_config.ao_samples =
            *ao_samples_override;
    }
    if (ao_distance_override.has_value()) {
        imported.integrator.integrator_config.ao_distance =
            *ao_distance_override;
    }
    if (mlt_bootstrap_override.has_value()) {
        imported.integrator.integrator_config.mlt_bootstrap_samples =
            *mlt_bootstrap_override;
    }
    if (mlt_chains_override.has_value()) {
        imported.integrator.integrator_config.mlt_num_chains =
            *mlt_chains_override;
    }
    if (mlt_large_step_override.has_value()) {
        imported.integrator.integrator_config.mlt_large_step_prob =
            *mlt_large_step_override;
    }
    if (mlt_sigma_override.has_value()) {
        imported.integrator.integrator_config.mlt_sigma =
            *mlt_sigma_override;
    }
    if (veach_manifold_prob_override.has_value()) {
        imported.integrator.integrator_config.veach_manifold_prob =
            *veach_manifold_prob_override;
    }
    if (gdpt_roughness_threshold_override.has_value()) {
        imported.integrator.integrator_config.gdpt_roughness_threshold =
            *gdpt_roughness_threshold_override;
    }
    if (gdpt_min_distance_override.has_value()) {
        imported.integrator.integrator_config.gdpt_min_distance =
            *gdpt_min_distance_override;
    }
    if (gdpt_alpha_override.has_value()) {
        imported.integrator.integrator_config.gdpt_alpha =
            *gdpt_alpha_override;
    }
    if (gdpt_reconstruct_mode_override.has_value()) {
        imported.integrator.integrator_config.gdpt_reconstruct_mode =
            *gdpt_reconstruct_mode_override;
    }
    if (gdpt_reconstruct_iters_override.has_value()) {
        imported.integrator.integrator_config.gdpt_reconstruct_iters =
            *gdpt_reconstruct_iters_override;
    }
    if (caustics_override.has_value()) {
        imported.integrator.caustics_solver = *caustics_override;
    }
    if (sms_unbiased_override.has_value()) {
        imported.integrator.sms_unbiased = *sms_unbiased_override;
    }
    if (sms_max_trials_override.has_value()) {
        imported.integrator.sms_max_trials = *sms_max_trials_override;
    }

    const auto width = width_override.value_or(imported.width);
    const auto height = height_override.value_or(imported.height);
    const auto samples = samples_override.value_or(imported.samples);
    if (crop && (crop->x >= width || crop->y >= height ||
                 crop->width > width - crop->x || crop->height > height - crop->y)) {
        std::cerr << "error: --crop exceeds the full frame\n";
        return EXIT_FAILURE;
    }
    if (sample_first >= samples) {
        std::cerr << "error: --sample-first must be below the total sample count\n";
        return EXIT_FAILURE;
    }
    const auto sample_count = sample_count_override.value_or(samples - sample_first);
    if (sample_count > samples - sample_first || probe_chunk_size > sample_count) {
        std::cerr << "error: invalid sample range or probe chunk size\n";
        return EXIT_FAILURE;
    }
    const auto path_trace_x = trace_x.value_or(width / 2u);
    const auto path_trace_y = trace_y.value_or(height / 2u);
    const auto path_trace_sample = trace_sample.value_or(sample_first);
    if (path_trace_x >= width || path_trace_y >= height || path_trace_sample >= samples ||
        (path_trace_output && (path_trace_sample < sample_first ||
                               path_trace_sample - sample_first >= sample_count))) {
        std::cerr << "error: trace pixel or sample outside the requested range\n";
        return EXIT_FAILURE;
    }
    std::shared_ptr<MemoryPathTraceSink> path_trace_sink;
    if (path_trace_output) {
        path_trace_sink = std::make_shared<MemoryPathTraceSink>();
        backend_options.path_trace = render::PathTraceRequest{
            .pixel_x = path_trace_x,
            .pixel_y = path_trace_y,
            .sample = path_trace_sample,
            .sink = path_trace_sink};
    }
    std::shared_ptr<MemorySurfaceClosureCountHistogramSink> surface_closure_count_histogram_sink;
    if (surface_closure_count_histogram_output) {
        surface_closure_count_histogram_sink = std::make_shared<MemorySurfaceClosureCountHistogramSink>();
        backend_options.surface_closure_count_histogram =
            render::SurfaceClosureCountHistogramRequest{.sink = surface_closure_count_histogram_sink};
    }

    const auto device_begin = std::chrono::steady_clock::now();
    auto device = devices.create_device(executable);
    std::optional<psycles::apps::VramPeakMonitor> memory;
    if (trace_vram || required_free_mib != 0u) {
        memory.emplace(device, trace_vram ? output : std::filesystem::path{}, true);
        const auto start = memory->sample_now();
        std::cout << "PSYCLES_VRAM start_mib=" << start.vram_usage_mib
                  << " budget_mib=" << start.vram_budget_mib << std::endl;
        if (required_free_mib != 0u &&
            (!start.has_vram || start.vram_budget_mib - start.vram_usage_mib < required_free_mib)) {
            std::cerr << "error: insufficient or unknown local memory budget before upload\n";
            return EXIT_FAILURE;
        }
    }
    const auto device_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      device_begin)
            .count();
    emit_phase("device_created", "backend=" + std::string{backend_name} +
                                     " device_s=" +
                                     std::to_string(device_seconds));
    backend_options.build_light_tree = imported.integrator.use_light_tree;
    psycles::render::apply_psycles_env_overrides(backend_options);
    const auto scheduler = backend_options.scheduler;
    const bool denoise = !backend_options.oidn3_weights.empty();
    psycles::render::Engine renderer{
        luisa::compute::Device{device.impl_shared()}, std::move(backend_options)};
    psycles::scene::RenderSettings settings{
        .full_extent = {.width = width, .height = height},
      .window =
          sample_chunk_output && !probe_full_frame
              ? psycles::scene::PixelWindow{.x = path_trace_x,
                            .y = height - 1u - path_trace_y,
                            .width = 1u,
                            .height = 1u}
                      : crop.value_or(psycles::scene::PixelWindow{}),
        .seed = imported.seed,
      .transparent_background = imported.transparent_background,
        .pixel_filter = imported.pixel_filter,
        .filter_width = imported.filter_width,
      .pass_alpha_threshold = imported.pass_alpha_threshold,
        .integrator = imported.integrator,
      .passes = {{.kind = psycles::scene::PassKind::combined,
             .name = "Combined",
             .light_group = {},
             .channels = 4u},
            {.kind = psycles::scene::PassKind::normal,
             .name = "Normal",
             .light_group = {},
             .channels = 3u},
            {.kind = psycles::scene::PassKind::albedo,
             .name = "DiffCol",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::scene::PassKind::glossy_color,
             .name = "GlossCol",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::scene::PassKind::transmission_color,
             .name = "TransCol",
             .light_group = {},
             .channels = 3u},
            {.kind = psycles::scene::PassKind::emission,
             .name = "Emit",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::scene::PassKind::environment,
             .name = "Env",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::scene::PassKind::diffuse_direct,
             .name = "DiffDir",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::scene::PassKind::diffuse_indirect,
             .name = "DiffInd",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::scene::PassKind::glossy_direct,
             .name = "GlossDir",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::scene::PassKind::glossy_indirect,
             .name = "GlossInd",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::scene::PassKind::transmission_direct,
             .name = "TransDir",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::scene::PassKind::transmission_indirect,
             .name = "TransInd",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::scene::PassKind::volume_direct,
             .name = "VolumeDir",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::scene::PassKind::volume_indirect,
             .name = "VolumeInd",
             .light_group = {},
             .channels = 3u}}};
  if (combined_only) {
    settings.passes.resize(1u);
  }
  if (denoise) {
    settings.passes.push_back({.kind = psycles::scene::PassKind::denoised,
                               .name = "Denoised", .channels = 4u});
  }
  if (depth_pass) {
    settings.passes.push_back({.kind = psycles::scene::PassKind::depth,
                               .name = "Depth", .channels = 1u});
  }

    const auto geometry_count = imported.scene->geometries.size();
    const auto instance_count = imported.scene->instances.size();
    const auto material_count = imported.scene->materials.size();
    const auto compile_begin = std::chrono::steady_clock::now();
    auto compilation = renderer.compile_owned_scene(
        std::make_shared<psycles::scene::SceneSnapshot>(std::move(*imported.scene)), settings);
    if (memory) {
        const auto current = memory->sample_now();
        std::cout << "PSYCLES_VRAM compiled_mib=" << current.vram_usage_mib
                  << " peak_mib=" << memory->peak_vram_mib() << std::endl;
    }
    if (!compilation.ok()) {
        for (const auto &diagnostic : compilation.diagnostics) {
            std::cerr << "error: " << diagnostic.message << '\n';
        }
        return EXIT_FAILURE;
    }
    const auto compile_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    compile_begin)
            .count();
    emit_phase("scene_compiled",
               "compile_scene_s=" + std::to_string(compile_seconds));

  emit_phase("session_compile_pso_begin");
  const auto session_begin = std::chrono::steady_clock::now();
  std::unique_ptr<psycles::scene::RenderSession> session;
  try {
      session = renderer.create_session(*compilation.scene, settings);
  } catch (const std::exception &e) {
      std::cerr << "error: " << e.what() << '\n';
      emit_phase("session_compile_pso_failed");
      return EXIT_FAILURE;
  } catch (...) {
      std::cerr << "error: unknown exception while creating render session\n";
      emit_phase("session_compile_pso_failed");
      return EXIT_FAILURE;
  }
    if (!session) {
        emit_phase("session_compile_pso_failed");
        return EXIT_FAILURE;
    }
    const auto session_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    session_begin)
            .count();
    emit_phase("session_compile_pso_done",
               "session_compile_pso_s=" + std::to_string(session_seconds));
    const auto write_surface_closure_histogram_if_requested = [&]() {
        if (!surface_closure_count_histogram_output) {
            return true;
        }
        if (!surface_closure_count_histogram_sink->histogram()) {
            std::cerr << "error: requested surface closure histogram was not "
                         "produced\n";
            return false;
        }
        if (!surface_closure_count_histogram_output->parent_path().empty()) {
            std::filesystem::create_directories(
                surface_closure_count_histogram_output->parent_path());
        }
        return write_surface_closure_count_histogram(
            *surface_closure_count_histogram_sink->histogram(),
            *surface_closure_count_histogram_output);
    };
    if (sample_chunk_output) {
        const auto raster_y = height - 1u - path_trace_y;
    psycles::io::PixelOutputSink pixel_sink{path_trace_x, raster_y};
        psycles::io::ProgressivePixelAccumulator accumulator;
        std::vector<psycles::io::ProgressiveSampleChunk> records;
        records.reserve(1u + (sample_count - 1u) / probe_chunk_size);
    const auto render_begin = std::chrono::steady_clock::now();
    double chunk_integration_seconds = 0.0;
    bool has_chunk_integration_timings = true;
    for (std::uint32_t offset = 0u; offset < sample_count;) {
            const auto absolute_sample = sample_first + offset;
      const auto chunk_count =
          std::min(probe_chunk_size, sample_count - offset);
      if (!session->render_samples({.first = absolute_sample,
                     .count = chunk_count,
                     .offset = 0u,
                     .total = samples},
                    pixel_sink) ||
                pixel_sink.cancelled()) {
        std::cerr << "error: sample-chunk pixel probe failed at "
                    << absolute_sample << '\n';
                return EXIT_FAILURE;
            }
            if (const auto chunk_timings = session->last_render_timings()) {
              chunk_integration_seconds += chunk_timings->integration_seconds;
            } else {
              has_chunk_integration_timings = false;
            }
            const auto &captures = pixel_sink.passes();
            if (captures.size() != settings.passes.size()) {
        std::cerr << "error: sample-chunk pixel probe returned "
                    << captures.size() << " passes, expected "
                    << settings.passes.size() << '\n';
                return EXIT_FAILURE;
            }
      auto record = accumulator.append(absolute_sample, chunk_count, captures);
            if (!record) {
        std::cerr << "error: sample-chunk pixel probe changed pass "
                       "layout at "
                    << absolute_sample << '\n';
                return EXIT_FAILURE;
            }
            records.emplace_back(std::move(*record));
            offset += chunk_count;
        }
        if (!sample_chunk_output->parent_path().empty()) {
      std::filesystem::create_directories(sample_chunk_output->parent_path());
        }
    if (!write_sample_chunk_probe(*sample_chunk_output, path_trace_x,
                                  path_trace_y, samples, records)) {
            return EXIT_FAILURE;
        }
        if (path_trace_output) {
            if (!path_trace_output->parent_path().empty()) {
        std::filesystem::create_directories(path_trace_output->parent_path());
            }
            if (!path_trace_sink->trace() ||
          !write_raw_path_trace(*path_trace_sink->trace(),
                    *path_trace_output)) {
                return EXIT_FAILURE;
            }
        }
        if (!write_surface_closure_histogram_if_requested()) {
            return EXIT_FAILURE;
        }
        const auto render_call_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      render_begin)
                .count();
        const auto render_seconds =
            has_chunk_integration_timings ? chunk_integration_seconds
                                          : render_call_seconds;
    std::cout << "Luisa/" << backend_name << '/'
              << psycles::render::path_scheduler_name(scheduler)
              << " compiled " << geometry_count
              << " geometries, " << instance_count
              << " instances, " << material_count
              << " materials in " << compile_seconds << " s\n"
              << "Luisa shader JIT completed in " << session_seconds << " s\n"
            << "Captured " << records.size()
              << " sample-chunk records for pixel (" << path_trace_x << ", "
              << path_trace_y << ") in " << render_seconds
              << " s: " << *sample_chunk_output << '\n';
        return EXIT_SUCCESS;
    }
    FrameOutput frame;
    const auto &sink = frame.images;
#ifdef _WIN32
    const bool print_render_utilization = [] {
      const auto *raw = std::getenv("PSYCLES_PRINT_RENDER_UTILIZATION");
      return raw != nullptr && std::string_view{raw} == "1";
    }();
    auto filetime_to_seconds = [](const FILETIME &ft) noexcept -> double {
      ULARGE_INTEGER ui{};
      ui.LowPart = ft.dwLowDateTime;
      ui.HighPart = ft.dwHighDateTime;
      return static_cast<double>(ui.QuadPart) * 1e-7;
    };
    FILETIME ft_create0{}, ft_exit0{}, ft_kernel0{}, ft_user0{};
    FILETIME ft_create1{}, ft_exit1{}, ft_kernel1{}, ft_user1{};
    if (print_render_utilization) {
      GetProcessTimes(GetCurrentProcess(), &ft_create0, &ft_exit0, &ft_kernel0,
                      &ft_user0);
    }
#endif
    const auto &spectrum_name = imported.integrator.spectrum.plugin_name;
    const auto &sampler_name = imported.integrator.sampler.plugin_name;
    const auto &integrator_name = imported.integrator.integrator_config.plugin_name;
    emit_phase("render_begin",
               "width=" + std::to_string(width) +
                   " height=" + std::to_string(height) +
                   " samples=" + std::to_string(sample_count) +
                   " integrator=" + integrator_name +
                   " spectrum=" + spectrum_name +
                   " sampler=" + sampler_name +
                   " caustics=" +
                   (imported.integrator.caustics_solver.empty() ? "none" :
                       imported.integrator.caustics_solver) +
                   " scheduler=" +
                   std::string{psycles::render::path_scheduler_name(
                       scheduler)});
    const auto render_begin = std::chrono::steady_clock::now();
    bool render_ok = true;
    std::optional<psycles::scene::RenderSampleTimings> total_session_timings;
    const auto accumulate_chunk_timings = [&]() {
        const auto chunk = session->last_render_timings();
        if (!chunk) {
            return;
        }
        if (!total_session_timings) {
            total_session_timings = *chunk;
        } else {
            total_session_timings->integration_seconds +=
                chunk->integration_seconds;
            total_session_timings->pass_output_seconds +=
                chunk->pass_output_seconds;
            total_session_timings->render_call_seconds +=
                chunk->render_call_seconds;
        }
    };
    if (progressive_chunk && progressive_chunk < sample_count) {
        FrameOutput chunk_sink;
        for (std::uint32_t offset = 0u; offset < sample_count;) {
            const auto step = std::min(progressive_chunk, sample_count - offset);
            const bool is_last = (offset + step) >= sample_count;
            if (!session->render_samples(
                    {.first = sample_first + offset,
                     .count = step,
                     .offset = 0u,
                     .total = samples},
                    is_last ? frame : chunk_sink)) {
                render_ok = false;
                break;
            }
            accumulate_chunk_timings();
            offset += step;
        }
    } else {
        render_ok = session->render_samples(
            {.first = sample_first,
             .count = sample_count,
             .offset = 0u,
             .total = samples},
            frame);
        if (render_ok) {
            accumulate_chunk_timings();
        }
    }
    if (!render_ok) {
    emit_phase("render_failed");
    std::cerr << "error: rendering failed or returned incomplete "
               "sample coverage\n";
        return EXIT_FAILURE;
    }
    const auto render_call_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    render_begin)
            .count();
    {
        const auto &t = total_session_timings;
        const double integ = t ? t->integration_seconds : render_call_seconds;
        const double pass_out = t ? t->pass_output_seconds : 0.0;
        emit_phase("render_done",
                   "render_call_s=" + std::to_string(render_call_seconds) +
                       " integration_s=" + std::to_string(integ) +
                       " pass_output_s=" + std::to_string(pass_out));
    }
#ifdef _WIN32
    if (print_render_utilization) {
      GetProcessTimes(GetCurrentProcess(), &ft_create1, &ft_exit1, &ft_kernel1,
                      &ft_user1);
      const double user_s =
          filetime_to_seconds(ft_user1) - filetime_to_seconds(ft_user0);
      const double kernel_s =
          filetime_to_seconds(ft_kernel1) - filetime_to_seconds(ft_kernel0);
      const double total_cpu_s = user_s + kernel_s;
      DWORD_PTR proc_mask = 0, sys_mask = 0;
      GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask);
      PROCESS_MEMORY_COUNTERS_EX pmc{};
      pmc.cb = sizeof(pmc);
      std::uint64_t peak_rss = 0ull;
      std::uint64_t peak_commit = 0ull;
      if (K32GetProcessMemoryInfo(
              GetCurrentProcess(),
              reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc),
              sizeof(pmc))) {
        peak_rss = static_cast<std::uint64_t>(pmc.PeakWorkingSetSize);
        peak_commit = static_cast<std::uint64_t>(pmc.PeakPagefileUsage);
      }
      const auto &session_t = total_session_timings;
      const double integ_s =
          session_t ? session_t->integration_seconds : render_call_seconds;
      const double eff_threads =
          render_call_seconds > 0.0 ? total_cpu_s / render_call_seconds : 0.0;
      std::printf(
          "PSYCLES_RENDER_UTILIZATION_JSON: "
          "{\"wall_render_call_seconds\":%.9f,\"integration_seconds\":%.9f,"
          "\"user_cpu_seconds\":%.9f,\"kernel_cpu_seconds\":%.9f,"
          "\"total_cpu_seconds\":%.9f,\"effective_threads_wall\":%.4f,"
          "\"peak_working_set_bytes\":%llu,\"peak_pagefile_bytes\":%llu,"
          "\"process_affinity_mask\":\"0x%016llx\","
          "\"system_affinity_mask\":\"0x%016llx\"}\n",
          render_call_seconds, integ_s, user_s, kernel_s, total_cpu_s,
          eff_threads, static_cast<unsigned long long>(peak_rss),
          static_cast<unsigned long long>(peak_commit),
          static_cast<unsigned long long>(proc_mask),
          static_cast<unsigned long long>(sys_mask));
      std::fflush(stdout);
    }
#endif
    if (path_trace_output) {
        if (!path_trace_sink->trace()) {
      std::cerr << "error: requested path trace was not produced\n";
            return EXIT_FAILURE;
        }
        if (!path_trace_output->parent_path().empty()) {
      std::filesystem::create_directories(path_trace_output->parent_path());
        }
    if (!write_raw_path_trace(*path_trace_sink->trace(), *path_trace_output)) {
            return EXIT_FAILURE;
        }
    }
    if (!write_surface_closure_histogram_if_requested()) {
        return EXIT_FAILURE;
    }
    const auto &session_timings = total_session_timings;
    const auto render_seconds =
        session_timings ? session_timings->integration_seconds
                        : render_call_seconds;
  const auto *combined = sink.find(psycles::scene::PassKind::combined);
  const auto *normal = sink.find(psycles::scene::PassKind::normal);
  const auto *albedo = sink.find(psycles::scene::PassKind::albedo);
  if (combined == nullptr || (!combined_only && (normal == nullptr || albedo == nullptr))) {
        return EXIT_FAILURE;
    }
    const auto output_begin = std::chrono::steady_clock::now();
    [[maybe_unused]] auto output_zone = psycles::platform::host_profiler::zone("psycles.app.write_output");
    if (!output.parent_path().empty()) {
        std::filesystem::create_directories(output.parent_path());
    }
  const auto *preview = denoise ? sink.find(psycles::scene::PassKind::denoised) : combined;
  if (!preview || !psycles::io::write_ppm(*preview, output,
            {.exposure_stops = -2.0f,
             .apply_aces_tonemap = true,
             .apply_srgb_transfer = true})) {
        return EXIT_FAILURE;
    }
    const auto stem = output.parent_path() / output.stem();
    if (denoise && !psycles::io::write_pfm(*preview, stem.string() + "-denoised.pfm")) {
        return EXIT_FAILURE;
    }
    const auto combined_path =
        std::filesystem::path{stem.string() + "-combined.pfm"};
  const auto normal_path = std::filesystem::path{stem.string() + "-normal.pfm"};
  const auto albedo_path = std::filesystem::path{stem.string() + "-albedo.pfm"};
    if (!psycles::io::write_pfm(*combined, combined_path) ||
        (!combined_only && (!psycles::io::write_pfm(*normal, normal_path) ||
                            !psycles::io::write_pfm(*albedo, albedo_path)))) {
        return EXIT_FAILURE;
    }
    constexpr std::array component_passes{
      std::pair{psycles::scene::PassKind::glossy_color,
            std::string_view{"glossy-color"}},
      std::pair{psycles::scene::PassKind::transmission_color,
            std::string_view{"transmission-color"}},
      std::pair{psycles::scene::PassKind::emission,
            std::string_view{"emission"}},
      std::pair{psycles::scene::PassKind::environment,
            std::string_view{"environment"}},
      std::pair{psycles::scene::PassKind::diffuse_direct,
            std::string_view{"diffuse-direct"}},
      std::pair{psycles::scene::PassKind::diffuse_indirect,
            std::string_view{"diffuse-indirect"}},
      std::pair{psycles::scene::PassKind::glossy_direct,
            std::string_view{"glossy-direct"}},
      std::pair{psycles::scene::PassKind::glossy_indirect,
            std::string_view{"glossy-indirect"}},
      std::pair{psycles::scene::PassKind::transmission_direct,
            std::string_view{"transmission-direct"}},
      std::pair{psycles::scene::PassKind::transmission_indirect,
            std::string_view{"transmission-indirect"}},
      std::pair{psycles::scene::PassKind::volume_direct,
            std::string_view{"volume-direct"}},
      std::pair{psycles::scene::PassKind::volume_indirect,
            std::string_view{"volume-indirect"}}};
    if (!combined_only) {
      for (const auto &[kind, suffix] : component_passes) {
        const auto *pass = sink.find(kind);
        const auto path = std::filesystem::path{stem.string() + "-" +
                                               std::string{suffix} + ".pfm"};
        if (pass == nullptr || !psycles::io::write_pfm(*pass, path)) {
          return EXIT_FAILURE;
        }
      }
    }

#if defined(PSYCLES_WITH_OPENIMAGEIO)
  const auto exr_path = std::filesystem::path{stem.string() + ".exr"};
    std::string exr_error;
  if (!psycles::io::write_multilayer_exr(sink.images(), exr_path, "ViewLayer",
            &exr_error)) {
    std::cerr << "error: could not write multilayer OpenEXR: " << exr_error
              << '\n';
        return EXIT_FAILURE;
    }
#endif
    const auto output_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      output_begin)
            .count();
    emit_phase("output_written", "output_s=" + std::to_string(output_seconds));

    std::cout
        << "Luisa/" << backend_name << '/'
        << psycles::render::path_scheduler_name(scheduler)
        << " compiled " << geometry_count << " geometries, "
        << instance_count << " instances, "
        << material_count << " materials in "
        << compile_seconds << " s\n"
        << "Luisa shader JIT completed in " << session_seconds << " s\n"
        << "Rendered " << combined->extent.width << 'x' << combined->extent.height
        << " at " << sample_count
        << " spp from absolute sample range [" << sample_first << ", "
        << sample_first + sample_count << ") of " << samples << " in "
        << render_seconds << " s: " << output << '\n';
    if (session_timings) {
        std::cout << "Luisa pass output completed in "
                  << session_timings->pass_output_seconds
                  << " s (render call "
                  << session_timings->render_call_seconds << " s)\n";
    }
    std::cout << "Linear Combined: " << combined_path << '\n';
    if (!combined_only) {
      std::cout << "Linear Normal:   " << normal_path << '\n'
                << "Linear Albedo:   " << albedo_path << '\n';
    }
    std::cout
        << (path_trace_output
                ? "Path trace:      " + path_trace_output->string() + "\n"
                : std::string{})
        << (surface_closure_count_histogram_output
                ? "Closure histogram: " +
                      surface_closure_count_histogram_output->string() + "\n"
                : std::string{})
#if defined(PSYCLES_WITH_OPENIMAGEIO)
        << "Multilayer EXR:  " << exr_path << '\n'
#endif
        ;
    return EXIT_SUCCESS;
}
