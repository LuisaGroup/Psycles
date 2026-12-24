#include <psycles/adapter/blender_scene.h>
#include <psycles/contract/render.h>
#include <psycles/io/image.h>
#include <psycles/io/progressive_pixel_probe.h>
#include <psycles/luisa/path_tracer.h>

#include <algorithm>
#include <array>
#include <charconv>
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
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <luisa/luisa-compute.h>
#include <yyjson.h>

#include "render_device_cli.h"
#include "render_memory_telemetry.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace {

template<typename T>
[[nodiscard]] std::optional<T> parse_unsigned(std::string_view text) {
    T result{};
  const auto parsed =
      std::from_chars(text.data(), text.data() + text.size(), result);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
        return std::nullopt;
    }
    return result;
}

[[nodiscard]] std::optional<psycles::contract::PixelWindow>
parse_crop(std::string_view text) {
    psycles::contract::PixelWindow region{};
    for (auto *field : {&region.x, &region.y, &region.width, &region.height}) {
        const auto comma = text.find(',');
        if ((comma == std::string_view::npos) != (field == &region.height)) {
            return std::nullopt;
        }
        const auto value = parse_unsigned<std::uint32_t>(text.substr(0, comma));
        if (!value) { return std::nullopt; }
        *field = *value;
        if (comma != std::string_view::npos) { text.remove_prefix(comma + 1u); }
    }
    if (!region.width || !region.height) { return std::nullopt; }
    return region;
}

// Preserve the film extent and raster origin through sampling. Only the
// output sink uses crop-local coordinates and allocates crop-sized images.
class FrameOutput final : public psycles::contract::OutputSink {
    psycles::contract::PixelWindow window{};

public:
    psycles::io::MemoryOutputSink images;

    void begin(const psycles::contract::RenderSettings &settings) override {
        window = settings.window;
        if (!window.width) { return images.begin(settings); }
        auto local = settings;
        local.full_extent = {window.width, window.height};
        local.window = {};
        images.begin(local);
    }

    void write(const psycles::contract::PassTile &tile) override {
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
    : public psycles::luisa_backend::LuisaPathTraceSink {

private:
    std::optional<psycles::luisa_backend::LuisaPathTrace> _trace;

public:
  void write(const psycles::luisa_backend::LuisaPathTrace &trace) override {
        _trace = trace;
    }

  [[nodiscard]] const std::optional<psycles::luisa_backend::LuisaPathTrace> &
    trace() const noexcept {
        return _trace;
    }
};

class MemorySurfaceClosureCountHistogramSink final
    : public psycles::luisa_backend::
          LuisaSurfaceClosureCountHistogramSink {

private:
    std::optional<psycles::luisa_backend::
                      LuisaSurfaceClosureCountHistogram>
        _histogram;

public:
    void write(
        const psycles::luisa_backend::
            LuisaSurfaceClosureCountHistogram &histogram) override {
        _histogram = histogram;
    }

    [[nodiscard]] const std::optional<
        psycles::luisa_backend::LuisaSurfaceClosureCountHistogram> &
    histogram() const noexcept {
        return _histogram;
    }
};


[[nodiscard]] bool
write_raw_path_trace(const psycles::luisa_backend::LuisaPathTrace &trace,
    const std::filesystem::path &path) {
    auto *document = yyjson_mut_doc_new(nullptr);
    if (document == nullptr) {
        return false;
    }
    auto *root = yyjson_mut_obj(document);
    yyjson_mut_doc_set_root(document, root);
  yyjson_mut_obj_add_str(document, root, "schema",
        "psycles.cycles-path-trace-raw");
  yyjson_mut_obj_add_uint(document, root, "trace_schema_version",
        psycles::luisa_backend::path_trace_schema::version);
  yyjson_mut_obj_add_uint(document, root, "pixel_x", trace.pixel_x);
  yyjson_mut_obj_add_uint(document, root, "pixel_y", trace.pixel_y);
  yyjson_mut_obj_add_uint(document, root, "sample", trace.sample);
    auto *slots = yyjson_mut_arr(document);
    for (const auto &slot : trace.slots) {
        auto *rgba = yyjson_mut_arr(document);
        for (const auto value : slot) {
      yyjson_mut_arr_add_real(document, rgba, static_cast<double>(value));
        }
        yyjson_mut_arr_add_val(slots, rgba);
    }
    yyjson_mut_obj_add_val(document, root, "slots", slots);
    yyjson_write_err error{};
    const auto written = yyjson_mut_write_file(
      path.string().c_str(), document, YYJSON_WRITE_PRETTY, nullptr, &error);
    if (!written) {
    std::cerr << "error: could not write path trace JSON: "
              << (error.msg != nullptr ? error.msg : "unknown error") << '\n';
    }
    yyjson_mut_doc_free(document);
    return written;
}

[[nodiscard]] bool write_surface_closure_count_histogram(
    const psycles::luisa_backend::LuisaSurfaceClosureCountHistogram
        &histogram,
    const std::filesystem::path &path) {
    auto *document = yyjson_mut_doc_new(nullptr);
    if (document == nullptr) {
        return false;
    }
    auto *root = yyjson_mut_obj(document);
    yyjson_mut_doc_set_root(document, root);
    yyjson_mut_obj_add_str(
        document, root, "schema",
        "psycles.surface-closure-count-histogram.v1");
    yyjson_mut_obj_add_bool(document, root, "exact", histogram.exact);
    auto total = std::uint64_t{0u};
    auto *bins = yyjson_mut_arr(document);
    for (auto count = std::size_t{0u};
         count < histogram.counts.size(); ++count) {
        auto *bin = yyjson_mut_obj(document);
        yyjson_mut_obj_add_uint(document, bin, "closure_count", count);
        yyjson_mut_obj_add_uint(
            document, bin, "surface_events", histogram.counts[count]);
        yyjson_mut_arr_add_val(bins, bin);
        total += histogram.counts[count];
    }
    yyjson_mut_obj_add_uint(document, root, "surface_events", total);
    yyjson_mut_obj_add_val(document, root, "bins", bins);
    yyjson_write_err error{};
    const auto written = yyjson_mut_write_file(
        path.string().c_str(), document, YYJSON_WRITE_PRETTY, nullptr, &error);
    if (!written) {
        std::cerr << "error: could not write surface closure histogram: "
                  << (error.msg != nullptr ? error.msg : "unknown error")
                  << '\n';
    }
    yyjson_mut_doc_free(document);
    return written;
}


[[nodiscard]] bool write_sample_chunk_probe(
    const std::filesystem::path &path, std::uint32_t pixel_x,
    std::uint32_t pixel_y, std::uint32_t total_samples,
    std::span<const psycles::io::ProgressiveSampleChunk> records) {
    auto *document = yyjson_mut_doc_new(nullptr);
    if (document == nullptr) {
        return false;
    }
    auto *root = yyjson_mut_obj(document);
    yyjson_mut_doc_set_root(document, root);
  yyjson_mut_obj_add_str(document, root, "schema",
        "psycles.sample-chunk-pixel.v1");
  yyjson_mut_obj_add_uint(document, root, "pixel_x", pixel_x);
  yyjson_mut_obj_add_uint(document, root, "pixel_y", pixel_y);
  yyjson_mut_obj_add_str(document, root, "coordinate_convention",
        "Cycles film coordinates; origin lower-left");
  yyjson_mut_obj_add_uint(document, root, "total_samples", total_samples);
  yyjson_mut_obj_add_str(document, root, "value_semantics",
        "delta(progressive_output * rendered_sample_count)");
    auto *chunk_array = yyjson_mut_arr(document);
    for (const auto &record : records) {
        auto *chunk = yyjson_mut_obj(document);
    yyjson_mut_obj_add_uint(document, chunk, "sample_first",
            record.sample_first);
    yyjson_mut_obj_add_uint(document, chunk, "sample_count",
            record.sample_count);
        auto *passes = yyjson_mut_obj(document);
        for (const auto &pass : record.passes) {
            auto *values = yyjson_mut_arr(document);
            for (const auto value : pass.values) {
        yyjson_mut_arr_add_real(document, values, value);
            }
      yyjson_mut_obj_add_val(document, passes, pass.pass.name.c_str(), values);
        }
    yyjson_mut_obj_add_val(document, chunk, "passes", passes);
        yyjson_mut_arr_add_val(chunk_array, chunk);
    }
  yyjson_mut_obj_add_val(document, root, "chunks", chunk_array);
    yyjson_write_err error{};
    const auto written = yyjson_mut_write_file(
      path.string().c_str(), document, YYJSON_WRITE_PRETTY, nullptr, &error);
    if (!written) {
    std::cerr << "error: could not write sample-chunk probe JSON: "
              << (error.msg != nullptr ? error.msg : "unknown error") << '\n';
    }
    yyjson_mut_doc_free(document);
    return written;
}

}// namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    psycles::luisa_backend::LuisaVirtualTextureCacheOptions vt_options{};
    bool trace_vram = false;
    bool combined_only = false;
    bool depth_pass = false;
    std::optional<psycles::contract::PixelWindow> crop;
    std::uint32_t required_free_mib = 0u;
    psycles::luisa_backend::LuisaOocAccelCacheOptions ooc_accel_options{};
    auto direct_texture_mip_mode =
        psycles::luisa_backend::LuisaTextureMipMode::mip0;
    std::optional<bool> spectral_override;
    std::optional<psycles::contract::SpectralMode> spectral_mode_override;
    std::optional<psycles::contract::SpectrumConfig> spectrum_override;
    std::optional<psycles::contract::SamplerConfig> sampler_override;
    std::optional<psycles::contract::IntegratorConfig> integrator_override;
    std::optional<std::uint32_t> ao_samples_override;
    std::optional<float> ao_distance_override;
    std::optional<std::uint32_t> mlt_bootstrap_override;
    std::optional<std::uint32_t> mlt_chains_override;
    std::optional<float> mlt_large_step_override;
    std::optional<float> mlt_sigma_override;
    std::optional<float> veach_manifold_prob_override;
    std::optional<float> gdpt_roughness_threshold_override;
    std::optional<float> gdpt_min_distance_override;
    std::optional<float> gdpt_alpha_override;
    std::optional<std::uint32_t> gdpt_reconstruct_mode_override;
    std::optional<std::uint32_t> gdpt_reconstruct_iters_override;
    std::optional<psycles::contract::CausticsMethod> caustics_override;
    std::optional<bool> sms_unbiased_override;
    std::optional<std::uint32_t> sms_max_trials_override;
    psycles::examples::RenderDeviceOptions devices;
    using Parse = psycles::examples::RenderDeviceOptions::Parse;
    bool show_help = false;
    std::vector<char *> positional_argv;
    positional_argv.reserve(static_cast<std::size_t>(argc));
    if (argc > 0) {
        positional_argv.push_back(argv[0]);
    }
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg{argv[i]};
        const auto device_arg = devices.parse(i, argc, argv);
        if (device_arg == Parse::invalid) return EXIT_FAILURE;
        if (device_arg == Parse::handled) continue;
        if (arg == "-h" || arg == "--help") {
            show_help = true;
            continue;
        }
        if (arg == "--crop") {
            if (++i >= argc || !(crop = parse_crop(argv[i]))) {
                std::cerr << "error: --crop expects x,y,width,height with a positive extent\n";
                return EXIT_FAILURE;
            }
            continue;
        }
        if (arg == "--depth-pass") {
            depth_pass = true;
            continue;
        }
        if (arg == "--combined-only") {
            combined_only = true;
            continue;
        }
        if (arg == "--vram-trace") {
            trace_vram = true;
            continue;
        }
        if (arg == "--require-free-vram-mib") {
            if (++i >= argc ||
                !(required_free_mib = parse_unsigned<std::uint32_t>(argv[i]).value_or(0u))) {
                std::cerr << "error: expected a positive MiB count for --require-free-vram-mib\n";
                return EXIT_FAILURE;
            }
            continue;
        }
        if (arg == "--virtual-texture-cache") {
            vt_options.enabled = true;
            continue;
        }
        if (arg == "--no-virtual-texture-cache") {
            vt_options.enabled = false;
            continue;
        }
        if (arg == "--ooc-accel") {
            ooc_accel_options.enabled = true;
            continue;
        }
        if (arg == "--no-ooc-accel") {
            ooc_accel_options.enabled = false;
            continue;
        }
        if (arg == "--ooc-accel-stats") {
            ooc_accel_options.report_stats = true;
            continue;
        }
        if (arg.starts_with("--ooc-accel-budget-mb")) {
            std::string_view val_sv;
            if (arg == "--ooc-accel-budget-mb") {
                if (i + 1 >= argc) {
                    std::cerr << "error: --ooc-accel-budget-mb requires a value\n";
                    return EXIT_FAILURE;
                }
                val_sv = argv[++i];
            } else if (arg.starts_with("--ooc-accel-budget-mb=")) {
                val_sv = arg.substr(22u);
            } else {
                std::cerr << "error: unknown option " << arg << '\n';
                return EXIT_FAILURE;
            }
            const auto mb = parse_unsigned<std::uint64_t>(val_sv);
            if (!mb || *mb == 0ull) {
                std::cerr << "error: invalid --ooc-accel-budget-mb value\n";
                return EXIT_FAILURE;
            }
            ooc_accel_options.gpu_budget_bytes = *mb * 1024ull * 1024ull;
            continue;
        }
        if (arg.starts_with("--ooc-accel-storage")) {
            std::string_view mode;
            if (arg == "--ooc-accel-storage") {
                if (i + 1 >= argc) {
                    std::cerr << "error: --ooc-accel-storage requires auto|disk|memory\n";
                    return EXIT_FAILURE;
                }
                mode = argv[++i];
            } else if (arg.starts_with("--ooc-accel-storage=")) {
                mode = arg.substr(20u);
            } else {
                std::cerr << "error: unknown option " << arg << '\n';
                return EXIT_FAILURE;
            }
            if (mode == "auto") {
                ooc_accel_options.storage_mode =
                    psycles::luisa_backend::LuisaOocAccelStorageMode::auto_select;
            } else if (mode == "disk") {
                ooc_accel_options.storage_mode =
                    psycles::luisa_backend::LuisaOocAccelStorageMode::disk;
            } else if (mode == "memory") {
                ooc_accel_options.storage_mode =
                    psycles::luisa_backend::LuisaOocAccelStorageMode::memory;
            } else {
                std::cerr << "error: --ooc-accel-storage must be auto, disk, or memory\n";
                return EXIT_FAILURE;
            }
            continue;
        }
        if (arg == "--ooc-accel-dir" || arg.starts_with("--ooc-accel-dir=")) {
            if (arg == "--ooc-accel-dir") {
                if (i + 1 >= argc) {
                    std::cerr << "error: --ooc-accel-dir requires a path\n";
                    return EXIT_FAILURE;
                }
                ooc_accel_options.disk_dir = argv[++i];
            } else {
                ooc_accel_options.disk_dir = std::string{arg.substr(16u)};
            }
            continue;
        }
        if (arg == "--ooc-accel-build-batch") {
            if (i + 1 >= argc) {
                std::cerr << "error: --ooc-accel-build-batch requires a value\n";
                return EXIT_FAILURE;
            }
            const auto batch = parse_unsigned<std::uint32_t>(argv[++i]);
            if (!batch || *batch == 0u) {
                std::cerr << "error: --ooc-accel-build-batch must be >= 1\n";
                return EXIT_FAILURE;
            }
            ooc_accel_options.build_batch_size = *batch;
            continue;
        }
        if (arg == "--ooc-accel-max-imports") {
            if (i + 1 >= argc) {
                std::cerr << "error: --ooc-accel-max-imports requires a value\n";
                return EXIT_FAILURE;
            }
            const auto m = parse_unsigned<std::uint32_t>(argv[++i]);
            if (!m || *m == 0u || *m > 256u) {
                std::cerr << "error: --ooc-accel-max-imports must be in [1, 256]\n";
                return EXIT_FAILURE;
            }
            ooc_accel_options.max_imports_per_step = *m;
            continue;
        }
        if (arg == "--ooc-accel-initial-resident") {
            if (i + 1 >= argc) {
                std::cerr << "error: --ooc-accel-initial-resident requires a value\n";
                return EXIT_FAILURE;
            }
            const auto n = parse_unsigned<std::uint32_t>(argv[++i]);
            if (!n) {
                std::cerr << "error: invalid --ooc-accel-initial-resident value\n";
                return EXIT_FAILURE;
            }
            ooc_accel_options.initial_resident_limit = *n;
            continue;
        }
        if (arg == "--ooc-accel-lru-pin-steps") {
            if (i + 1 >= argc) {
                std::cerr << "error: --ooc-accel-lru-pin-steps requires a value\n";
                return EXIT_FAILURE;
            }
            const auto s = parse_unsigned<std::uint32_t>(argv[++i]);
            if (!s) {
                std::cerr << "error: invalid --ooc-accel-lru-pin-steps value\n";
                return EXIT_FAILURE;
            }
            ooc_accel_options.lru_pin_steps = *s;
            continue;
        }
        if (arg == "--ooc-accel-direct-storage") {
            ooc_accel_options.prefer_direct_storage = true;
            continue;
        }
        if (arg == "--no-ooc-accel-direct-storage") {
            ooc_accel_options.prefer_direct_storage = false;
            continue;
        }
        if (arg == "--ooc-accel-pinned-staging") {
            ooc_accel_options.use_pinned_staging = true;
            continue;
        }
        if (arg == "--no-ooc-accel-pinned-staging") {
            ooc_accel_options.use_pinned_staging = false;
            continue;
        }
        if (arg == "--ooc-accel-verify-checksum") {
            ooc_accel_options.verify_checksum = true;
            continue;
        }
        if (arg == "--ooc-accel-bypass-os-cache") {
            ooc_accel_options.bypass_os_file_cache = true;
            continue;
        }
        if (arg == "--vt-stats") {
            vt_options.report_stats = true;
            continue;
        }
        if (arg == "--vt-cache-mb") {
            if (i + 1 >= argc) {
                std::cerr << "error: --vt-cache-mb requires a value\n";
                return EXIT_FAILURE;
            }
            const std::string_view value{argv[++i]};
            if (value == "auto") {
                vt_options.gpu_cache_budget_bytes = 0u;
                continue;
            }
            const auto mb = parse_unsigned<std::uint64_t>(value);
            if (!mb || *mb == 0ull || *mb > (UINT64_MAX >> 20u)) {
                std::cerr << "error: invalid --vt-cache-mb value\n";
                return EXIT_FAILURE;
            }
            vt_options.gpu_cache_budget_bytes = *mb * 1024ull * 1024ull;
            continue;
        }
        if (arg == "--vt-tile-size") {
            if (i + 1 >= argc) {
                std::cerr << "error: --vt-tile-size requires a value (64 or 128)\n";
                return EXIT_FAILURE;
            }
            const auto ts = parse_unsigned<std::uint32_t>(argv[++i]);
            if (!ts || !psycles::luisa_backend::valid_luisa_virtual_texture_tile_size(*ts)) {
                std::cerr << "error: --vt-tile-size must be 64 or 128\n";
                return EXIT_FAILURE;
            }
            vt_options.physical_tile_size = *ts;
            continue;
        }
        if (arg == "--vt-host-cache-mb") {
            if (i + 1 >= argc) {
                std::cerr << "error: --vt-host-cache-mb requires a value\n";
                return EXIT_FAILURE;
            }
            const auto mb = parse_unsigned<std::uint64_t>(argv[++i]);
            if (!mb) {
                std::cerr << "error: invalid --vt-host-cache-mb value\n";
                return EXIT_FAILURE;
            }
            vt_options.host_decoded_cache_budget_bytes = *mb * 1024ull * 1024ull;
            continue;
        }
        if (arg == "--vt-prepack") {
            if (i + 1 >= argc) {
                std::cerr << "error: --vt-prepack requires off|memory|disk\n";
                return EXIT_FAILURE;
            }
            const std::string_view mode{argv[++i]};
            if (mode == "off") {
                vt_options.prepack_mode =
                    psycles::luisa_backend::LuisaVirtualTexturePrepackMode::off;
            } else if (mode == "memory") {
                vt_options.prepack_mode =
                    psycles::luisa_backend::LuisaVirtualTexturePrepackMode::memory;
            } else if (mode == "disk") {
                vt_options.prepack_mode =
                    psycles::luisa_backend::LuisaVirtualTexturePrepackMode::disk;
            } else {
                std::cerr << "error: --vt-prepack must be off, memory, or disk\n";
                return EXIT_FAILURE;
            }
            continue;
        }
        if (arg == "--vt-prepack-mb") {
            if (i + 1 >= argc) {
                std::cerr << "error: --vt-prepack-mb requires a value\n";
                return EXIT_FAILURE;
            }
            const auto mb = parse_unsigned<std::uint64_t>(argv[++i]);
            if (!mb) {
                std::cerr << "error: invalid --vt-prepack-mb value\n";
                return EXIT_FAILURE;
            }
            vt_options.host_prepacked_cache_budget_bytes =
                *mb * 1024ull * 1024ull;
            continue;
        }
        if (arg == "--vt-prepack-warm-init") {
            vt_options.prepack_warm_on_init = true;
            continue;
        }
        if (arg == "--vt-prepack-dir") {
            if (i + 1 >= argc) {
                std::cerr << "error: --vt-prepack-dir requires a path\n";
                return EXIT_FAILURE;
            }
            vt_options.prepack_disk_dir = argv[++i];
            continue;
        }
        if (arg == "--vt-async-worker") {
            vt_options.enable_async_worker = true;
            continue;
        }
        if (arg == "--no-vt-async-worker") {
            vt_options.enable_async_worker = false;
            continue;
        }
        if (arg == "--vt-async-slots") {
            if (i + 1 >= argc) {
                std::cerr << "error: --vt-async-slots requires a value (1..8)\n";
                return EXIT_FAILURE;
            }
            const auto slots = parse_unsigned<std::uint32_t>(argv[++i]);
            if (!slots || *slots < 1u || *slots > 8u) {
                std::cerr << "error: --vt-async-slots must be in [1, 8]\n";
                return EXIT_FAILURE;
            }
            vt_options.async_batch_slots = *slots;
            continue;
        }
        if (arg == "--vt-copy-queue") {
            if (i + 1 >= argc) {
                std::cerr << "error: --vt-copy-queue requires off|direct|staged|staged_shader\n";
                return EXIT_FAILURE;
            }
            const std::string_view mode{argv[++i]};
            if (mode == "off") {
                vt_options.copy_queue_mode =
                    psycles::luisa_backend::LuisaVirtualTextureCopyQueueMode::off;
            } else if (mode == "direct") {
                vt_options.copy_queue_mode =
                    psycles::luisa_backend::LuisaVirtualTextureCopyQueueMode::direct;
            } else if (mode == "staged") {
                vt_options.copy_queue_mode =
                    psycles::luisa_backend::LuisaVirtualTextureCopyQueueMode::staged;
            } else if (mode == "staged_shader") {
                vt_options.copy_queue_mode =
                    psycles::luisa_backend::LuisaVirtualTextureCopyQueueMode::staged_shader;
            } else {
                std::cerr << "error: --vt-copy-queue must be off, direct, staged, or staged_shader\n";
                return EXIT_FAILURE;
            }
            continue;
        }
        if (arg == "--no-vt-copy-queue") {
            vt_options.copy_queue_mode =
                psycles::luisa_backend::LuisaVirtualTextureCopyQueueMode::off;
            continue;
        }
        if (arg == "--vt-compression") {
            if (i + 1 >= argc) {
                std::cerr << "error: --vt-compression requires off|auto|auto_compact|bc7|bc3|bc1\n";
                return EXIT_FAILURE;
            }
            const std::string_view mode{argv[++i]};
            if (mode == "off") {
                vt_options.compression_mode =
                    psycles::luisa_backend::LuisaVirtualTextureCompressionMode::off;
            } else if (mode == "auto" || mode == "auto_hq") {
                vt_options.compression_mode =
                    psycles::luisa_backend::LuisaVirtualTextureCompressionMode::auto_hq;
            } else if (mode == "auto_compact") {
                vt_options.compression_mode =
                    psycles::luisa_backend::LuisaVirtualTextureCompressionMode::auto_compact;
            } else if (mode == "bc7") {
                vt_options.compression_mode =
                    psycles::luisa_backend::LuisaVirtualTextureCompressionMode::bc7;
            } else if (mode == "bc3") {
                vt_options.compression_mode =
                    psycles::luisa_backend::LuisaVirtualTextureCompressionMode::bc3;
            } else if (mode == "bc1") {
                vt_options.compression_mode =
                    psycles::luisa_backend::LuisaVirtualTextureCompressionMode::bc1;
            } else {
                std::cerr << "error: --vt-compression must be off, auto, auto_compact, bc7, bc3, or bc1\n";
                return EXIT_FAILURE;
            }
            continue;
        }
        if (arg == "--no-vt-compression") {
            vt_options.compression_mode =
                psycles::luisa_backend::LuisaVirtualTextureCompressionMode::off;
            continue;
        }
        if (arg == "--vt-compression-quality") {
            if (i + 1 >= argc) {
                std::cerr << "error: --vt-compression-quality requires fast|balanced|high\n";
                return EXIT_FAILURE;
            }
            const std::string_view qual{argv[++i]};
            if (qual == "fast" || qual == "low") {
                vt_options.compression_quality =
                    psycles::luisa_backend::LuisaVirtualTextureCompressionQuality::fast;
            } else if (qual == "balanced" || qual == "medium") {
                vt_options.compression_quality =
                    psycles::luisa_backend::LuisaVirtualTextureCompressionQuality::balanced;
            } else if (qual == "high" || qual == "hq" || qual == "slow") {
                vt_options.compression_quality =
                    psycles::luisa_backend::LuisaVirtualTextureCompressionQuality::high;
            } else {
                std::cerr << "error: --vt-compression-quality must be fast, balanced, or high\n";
                return EXIT_FAILURE;
            }
            continue;
        }
        if (arg == "--vt-preflight") {
            vt_options.enable_preflight = true;
            continue;
        }
        if (arg == "--no-vt-preflight") {
            vt_options.enable_preflight = false;
            continue;
        }
        if (arg == "--vt-preflight-stride") {
            if (i + 1 >= argc) {
                std::cerr << "error: --vt-preflight-stride requires a value (1..16)\n";
                return EXIT_FAILURE;
            }
            const auto stride = parse_unsigned<std::uint32_t>(argv[++i]);
            if (!stride || *stride < 1u || *stride > 16u) {
                std::cerr << "error: --vt-preflight-stride must be in [1, 16]\n";
                return EXIT_FAILURE;
            }
            vt_options.preflight_stride = *stride;
            continue;
        }
        if (arg == "--vt-preflight-bounces") {
            if (i + 1 >= argc) {
                std::cerr << "error: --vt-preflight-bounces requires a value (0..2)\n";
                return EXIT_FAILURE;
            }
            const auto bounces = parse_unsigned<std::uint32_t>(argv[++i]);
            if (!bounces || *bounces > 2u) {
                std::cerr << "error: --vt-preflight-bounces must be in [0, 2]\n";
                return EXIT_FAILURE;
            }
            vt_options.preflight_bounces = *bounces;
            continue;
        }
        if (arg == "--vt-preflight-overlap") {
            vt_options.preflight_overlap_pso = true;
            continue;
        }
        if (arg == "--no-vt-preflight-overlap") {
            vt_options.preflight_overlap_pso = false;
            continue;
        }
        if (arg == "--vt-dstorage") {
            if (i + 1 >= argc) {
                std::cerr << "error: --vt-dstorage requires off|staging|direct_atlas|auto\n";
                return EXIT_FAILURE;
            }
            const std::string_view mode{argv[++i]};
            if (mode == "off" || mode == "0" || mode == "false" ||
                mode == "none") {
                vt_options.dstorage_mode =
                    psycles::luisa_backend::LuisaVirtualTextureDStorageMode::off;
            } else if (mode == "staging" || mode == "stage" || mode == "1") {
                vt_options.dstorage_mode =
                    psycles::luisa_backend::LuisaVirtualTextureDStorageMode::staging;
            } else if (mode == "direct_atlas" || mode == "direct-atlas" ||
                       mode == "direct" || mode == "2") {
                vt_options.dstorage_mode =
                    psycles::luisa_backend::LuisaVirtualTextureDStorageMode::direct_atlas;
            } else if (mode == "auto" || mode == "auto_select" ||
                       mode == "auto-select" || mode == "3") {
                vt_options.dstorage_mode =
                    psycles::luisa_backend::LuisaVirtualTextureDStorageMode::auto_select;
            } else {
                std::cerr << "error: --vt-dstorage must be off, staging, direct_atlas, or auto\n";
                return EXIT_FAILURE;
            }
            continue;
        }
        if (arg == "--no-vt-dstorage") {
            vt_options.dstorage_mode =
                psycles::luisa_backend::LuisaVirtualTextureDStorageMode::off;
            continue;
        }
        if (arg == "--vt-dstorage-bypass-os-cache") {
            vt_options.dstorage_bypass_os_cache = true;
            continue;
        }
        if (arg == "--no-vt-dstorage-bypass-os-cache") {
            vt_options.dstorage_bypass_os_cache = false;
            continue;
        }
        if (arg == "--vt-mip-mode" || arg == "--direct-mip-mode" ||
            arg == "--texture-mip-mode") {
            if (i + 1 >= argc) {
                std::cerr << "error: " << arg
                          << " requires mip0|isotropic|anisotropic\n";
                return EXIT_FAILURE;
            }
            const std::string_view mode{argv[++i]};
            psycles::luisa_backend::LuisaTextureMipMode parsed_mode{};
            if (mode == "mip0") {
                parsed_mode =
                    psycles::luisa_backend::LuisaTextureMipMode::mip0;
            } else if (mode == "isotropic") {
                parsed_mode =
                    psycles::luisa_backend::LuisaTextureMipMode::isotropic;
            } else if (mode == "anisotropic" || mode == "aniso") {
                parsed_mode =
                    psycles::luisa_backend::LuisaTextureMipMode::anisotropic;
            } else {
                std::cerr << "error: " << arg
                          << " must be mip0, isotropic, or anisotropic\n";
                return EXIT_FAILURE;
            }
            if (arg == "--vt-mip-mode" || arg == "--texture-mip-mode") {
                vt_options.mip_mode = parsed_mode;
            }
            if (arg == "--direct-mip-mode" || arg == "--texture-mip-mode") {
                direct_texture_mip_mode = parsed_mode;
            }
            continue;
        }
        if (arg == "--spectral") {
            spectral_override = true;
            continue;
        }
        if (arg == "--no-spectral") {
            spectral_override = false;
            continue;
        }
        if (arg.starts_with("--spectral-mode")) {
            std::string_view mode;
            if (arg == "--spectral-mode") {
                if (i + 1 >= argc) {
                    std::cerr << "error: --spectral-mode requires none|hero4|xyz3\n";
                    return EXIT_FAILURE;
                }
                mode = argv[++i];
            } else if (arg.starts_with("--spectral-mode=")) {
                mode = arg.substr(16u);
            } else {
                std::cerr << "error: unknown option " << arg << '\n';
                return EXIT_FAILURE;
            }
            if (mode == "none") {
                spectral_mode_override = psycles::contract::SpectralMode::none;
            } else if (mode == "hero4") {
                spectral_mode_override = psycles::contract::SpectralMode::hero4;
            } else if (mode == "xyz3") {
                spectral_mode_override = psycles::contract::SpectralMode::xyz3;
            } else {
                std::cerr << "error: --spectral-mode must be none, hero4, or xyz3\n";
                return EXIT_FAILURE;
            }
            continue;
        }
        if (arg.starts_with("--spectrum")) {
            std::string_view model;
            if (arg == "--spectrum") {
                if (i + 1 >= argc) {
                    std::cerr << "error: --spectrum requires a value "
                                 "(srgb|xyz3|hero_4|hero_8|one|<custom>)\n";
                    return EXIT_FAILURE;
                }
                model = argv[++i];
            } else if (arg.starts_with("--spectrum=")) {
                model = arg.substr(11u);
            } else {
                std::cerr << "error: unknown option " << arg << '\n';
                return EXIT_FAILURE;
            }
            psycles::contract::SpectrumConfig cfg{};
            if (model == "srgb" || model == "none") {
                cfg.kind = psycles::contract::SpectrumKind::srgb;
            } else if (model == "xyz3") {
                cfg.kind = psycles::contract::SpectrumKind::xyz3;
            } else if (model == "hero_4" || model == "hero4") {
                cfg.kind = psycles::contract::SpectrumKind::hero_4;
            } else if (model == "hero_8" || model == "hero8") {
                cfg.kind = psycles::contract::SpectrumKind::hero_8;
            } else if (model == "one") {
                cfg.kind = psycles::contract::SpectrumKind::one_wavelength;
            } else if (!model.empty()) {
                cfg.kind = psycles::contract::SpectrumKind::custom;
                cfg.plugin_name = std::string{model};
            } else {
                std::cerr << "error: --spectrum requires a non-empty value\n";
                return EXIT_FAILURE;
            }
            spectrum_override = std::move(cfg);
            continue;
        }
        if (arg.starts_with("--sampler")) {
            std::string_view model;
            if (arg == "--sampler") {
                if (i + 1 >= argc) {
                    std::cerr << "error: --sampler requires a value "
                                 "(tabulated_sobol|sobol_burley|pmj02bn|independent|<custom>)\n";
                    return EXIT_FAILURE;
                }
                model = argv[++i];
            } else if (arg.starts_with("--sampler=")) {
                model = arg.substr(10u);
            } else {
                std::cerr << "error: unknown option " << arg << '\n';
                return EXIT_FAILURE;
            }
            psycles::contract::SamplerConfig cfg{};
            if (model == "tabulated_sobol") {
                cfg.kind = psycles::contract::SamplerKind::tabulated_sobol;
            } else if (model == "sobol_burley") {
                cfg.kind = psycles::contract::SamplerKind::sobol_burley;
            } else if (model == "pmj02bn") {
                cfg.kind = psycles::contract::SamplerKind::pmj02bn;
            } else if (model == "independent") {
                cfg.kind = psycles::contract::SamplerKind::independent;
            } else if (!model.empty()) {
                cfg.kind = psycles::contract::SamplerKind::custom;
                cfg.plugin_name = std::string{model};
            } else {
                std::cerr << "error: --sampler requires a non-empty value\n";
                return EXIT_FAILURE;
            }
            sampler_override = std::move(cfg);
            continue;
        }
        if (arg.starts_with("--integrator")) {
            std::string_view model;
            if (arg == "--integrator") {
                if (i + 1 >= argc) {
                    std::cerr << "error: --integrator requires a value "
                                 "(cycles_path|direct_lighting|debug_albedo|debug_normal|debug_ao|bdpt|pssmlt|mmlt|veach_mlt|gdpt|<custom>)\n";
                    return EXIT_FAILURE;
                }
                model = argv[++i];
            } else if (arg.starts_with("--integrator=")) {
                model = arg.substr(13u);
            } else {
                std::cerr << "error: unknown option " << arg << '\n';
                return EXIT_FAILURE;
            }
            psycles::contract::IntegratorConfig cfg{};
            if (model == "cycles_path" || model == "path") {
                cfg.kind = psycles::contract::IntegratorKind::cycles_path;
            } else if (model == "direct_lighting" || model == "direct") {
                cfg.kind = psycles::contract::IntegratorKind::direct_lighting;
            } else if (model == "debug_albedo" || model == "albedo") {
                cfg.kind = psycles::contract::IntegratorKind::debug_albedo;
            } else if (model == "debug_normal" || model == "normal") {
                cfg.kind = psycles::contract::IntegratorKind::debug_normal;
            } else if (model == "debug_ao" || model == "ao") {
                cfg.kind = psycles::contract::IntegratorKind::debug_ao;
            } else if (model == "bdpt") {
                cfg.kind = psycles::contract::IntegratorKind::bdpt;
            } else if (model == "pssmlt") {
                cfg.kind = psycles::contract::IntegratorKind::pssmlt;
            } else if (model == "mmlt") {
                cfg.kind = psycles::contract::IntegratorKind::mmlt;
            } else if (model == "veach_mlt" || model == "veach") {
                cfg.kind = psycles::contract::IntegratorKind::veach_mlt;
            } else if (model == "gdpt" || model == "gradient_domain") {
                cfg.kind = psycles::contract::IntegratorKind::gdpt;
            } else if (model == "restir_pt" || model == "restir") {
                cfg.kind = psycles::contract::IntegratorKind::restir_pt;
            } else if (model == "nrc" || model == "neural_radiance_cache") {
                cfg.kind = psycles::contract::IntegratorKind::nrc;
            } else if (!model.empty()) {
                cfg.kind = psycles::contract::IntegratorKind::custom;
                cfg.plugin_name = std::string{model};
            } else {
                std::cerr << "error: --integrator requires a non-empty value\n";
                return EXIT_FAILURE;
            }
            integrator_override = std::move(cfg);
            continue;
        }
        if (arg.starts_with("--ao-samples")) {
            std::string_view val_sv;
            if (arg == "--ao-samples") {
                if (i + 1 >= argc) {
                    std::cerr << "error: --ao-samples requires a value\n";
                    return EXIT_FAILURE;
                }
                val_sv = argv[++i];
            } else if (arg.starts_with("--ao-samples=")) {
                val_sv = arg.substr(13u);
            } else {
                std::cerr << "error: unknown option " << arg << '\n';
                return EXIT_FAILURE;
            }
            const auto v = parse_unsigned<std::uint32_t>(val_sv);
            if (!v || *v == 0u) {
                std::cerr << "error: --ao-samples must be >= 1\n";
                return EXIT_FAILURE;
            }
            ao_samples_override = *v;
            continue;
        }
        if (arg.starts_with("--ao-distance")) {
            std::string_view val_sv;
            if (arg == "--ao-distance") {
                if (i + 1 >= argc) {
                    std::cerr << "error: --ao-distance requires a value\n";
                    return EXIT_FAILURE;
                }
                val_sv = argv[++i];
            } else if (arg.starts_with("--ao-distance=")) {
                val_sv = arg.substr(14u);
            } else {
                std::cerr << "error: unknown option " << arg << '\n';
                return EXIT_FAILURE;
            }
            float dist = 0.0f;
            const std::string val_str{val_sv};
            char *end_ptr = nullptr;
            dist = std::strtof(val_str.c_str(), &end_ptr);
            if (end_ptr != val_str.c_str() + val_str.size() ||
                !(dist > 0.0f)) {
                std::cerr << "error: --ao-distance must be positive\n";
                return EXIT_FAILURE;
            }
            ao_distance_override = dist;
            continue;
        }
        if (arg.starts_with("--mlt-bootstrap")) {
            std::string_view val_sv = (arg == "--mlt-bootstrap" && i + 1 < argc)
                                          ? std::string_view{argv[++i]}
                                          : (arg.starts_with("--mlt-bootstrap=") ? arg.substr(16u) : std::string_view{});
            const auto v = parse_unsigned<std::uint32_t>(val_sv);
            if (!v || *v == 0u) {
                std::cerr << "error: --mlt-bootstrap must be >= 1\n";
                return EXIT_FAILURE;
            }
            mlt_bootstrap_override = *v;
            continue;
        }
        if (arg.starts_with("--mlt-chains")) {
            std::string_view val_sv = (arg == "--mlt-chains" && i + 1 < argc)
                                          ? std::string_view{argv[++i]}
                                          : (arg.starts_with("--mlt-chains=") ? arg.substr(13u) : std::string_view{});
            const auto v = parse_unsigned<std::uint32_t>(val_sv);
            if (!v) {
                std::cerr << "error: --mlt-chains must be a non-negative integer\n";
                return EXIT_FAILURE;
            }
            mlt_chains_override = *v;
            continue;
        }
        if (arg.starts_with("--mlt-large-step")) {
            std::string_view val_sv = (arg == "--mlt-large-step" && i + 1 < argc)
                                          ? std::string_view{argv[++i]}
                                          : (arg.starts_with("--mlt-large-step=") ? arg.substr(17u) : std::string_view{});
            const std::string val_str{val_sv};
            char *end_ptr = nullptr;
            const float val = std::strtof(val_str.c_str(), &end_ptr);
            if (val_str.empty() || end_ptr != val_str.c_str() + val_str.size() || val < 0.0f || val > 1.0f) {
                std::cerr << "error: --mlt-large-step must be in [0, 1]\n";
                return EXIT_FAILURE;
            }
            mlt_large_step_override = val;
            continue;
        }
        if (arg.starts_with("--mlt-sigma")) {
            std::string_view val_sv = (arg == "--mlt-sigma" && i + 1 < argc)
                                          ? std::string_view{argv[++i]}
                                          : (arg.starts_with("--mlt-sigma=") ? arg.substr(12u) : std::string_view{});
            const std::string val_str{val_sv};
            char *end_ptr = nullptr;
            const float val = std::strtof(val_str.c_str(), &end_ptr);
            if (val_str.empty() || end_ptr != val_str.c_str() + val_str.size() || !(val > 0.0f)) {
                std::cerr << "error: --mlt-sigma must be positive\n";
                return EXIT_FAILURE;
            }
            mlt_sigma_override = val;
            continue;
        }
        if (arg.starts_with("--veach-manifold-prob")) {
            std::string_view val_sv = (arg == "--veach-manifold-prob" && i + 1 < argc)
                                          ? std::string_view{argv[++i]}
                                          : (arg.starts_with("--veach-manifold-prob=") ? arg.substr(22u) : std::string_view{});
            const std::string val_str{val_sv};
            char *end_ptr = nullptr;
            const float val = std::strtof(val_str.c_str(), &end_ptr);
            if (val_str.empty() || end_ptr != val_str.c_str() + val_str.size() || val < 0.0f) {
                std::cerr << "error: --veach-manifold-prob must be >= 0\n";
                return EXIT_FAILURE;
            }
            veach_manifold_prob_override = val;
            continue;
        }
        if (arg.starts_with("--gdpt-roughness-threshold")) {
            std::string_view val_sv = (arg == "--gdpt-roughness-threshold" && i + 1 < argc)
                                          ? std::string_view{argv[++i]}
                                          : (arg.starts_with("--gdpt-roughness-threshold=") ? arg.substr(27u) : std::string_view{});
            const std::string val_str{val_sv};
            char *end_ptr = nullptr;
            const float val = std::strtof(val_str.c_str(), &end_ptr);
            if (val_str.empty() || end_ptr != val_str.c_str() + val_str.size() || val < 0.0f || val > 1.0f) {
                std::cerr << "error: --gdpt-roughness-threshold must be in [0, 1]\n";
                return EXIT_FAILURE;
            }
            gdpt_roughness_threshold_override = val;
            continue;
        }
        if (arg.starts_with("--gdpt-min-distance")) {
            std::string_view val_sv = (arg == "--gdpt-min-distance" && i + 1 < argc)
                                          ? std::string_view{argv[++i]}
                                          : (arg.starts_with("--gdpt-min-distance=") ? arg.substr(20u) : std::string_view{});
            const std::string val_str{val_sv};
            char *end_ptr = nullptr;
            const float val = std::strtof(val_str.c_str(), &end_ptr);
            if (val_str.empty() || end_ptr != val_str.c_str() + val_str.size() || val < 0.0f) {
                std::cerr << "error: --gdpt-min-distance must be >= 0\n";
                return EXIT_FAILURE;
            }
            gdpt_min_distance_override = val;
            continue;
        }
        if (arg.starts_with("--gdpt-alpha")) {
            std::string_view val_sv = (arg == "--gdpt-alpha" && i + 1 < argc)
                                          ? std::string_view{argv[++i]}
                                          : (arg.starts_with("--gdpt-alpha=") ? arg.substr(13u) : std::string_view{});
            const std::string val_str{val_sv};
            char *end_ptr = nullptr;
            const float val = std::strtof(val_str.c_str(), &end_ptr);
            if (val_str.empty() || end_ptr != val_str.c_str() + val_str.size() || !(val > 0.0f)) {
                std::cerr << "error: --gdpt-alpha must be positive\n";
                return EXIT_FAILURE;
            }
            gdpt_alpha_override = val;
            continue;
        }
        if (arg.starts_with("--gdpt-reconstruct-iters")) {
            std::string_view val_sv = (arg == "--gdpt-reconstruct-iters" && i + 1 < argc)
                                          ? std::string_view{argv[++i]}
                                          : (arg.starts_with("--gdpt-reconstruct-iters=") ? arg.substr(25u) : std::string_view{});
            const auto v = parse_unsigned<std::uint32_t>(val_sv);
            if (!v || *v == 0u) {
                std::cerr << "error: --gdpt-reconstruct-iters must be >= 1\n";
                return EXIT_FAILURE;
            }
            gdpt_reconstruct_iters_override = *v;
            continue;
        }
        if (arg.starts_with("--gdpt-reconstruct")) {
            std::string_view val_sv = (arg == "--gdpt-reconstruct" && i + 1 < argc)
                                          ? std::string_view{argv[++i]}
                                          : (arg.starts_with("--gdpt-reconstruct=") ? arg.substr(19u) : std::string_view{});
            if (val_sv == "l2" || val_sv == "L2") {
                gdpt_reconstruct_mode_override = 0u;
            } else if (val_sv == "l1" || val_sv == "L1") {
                gdpt_reconstruct_mode_override = 1u;
            } else if (val_sv == "primal") {
                gdpt_reconstruct_mode_override = 2u;
            } else if (val_sv == "gx" || val_sv == "Gx") {
                gdpt_reconstruct_mode_override = 3u;
            } else if (val_sv == "gy" || val_sv == "Gy") {
                gdpt_reconstruct_mode_override = 4u;
            } else {
                std::cerr << "error: --gdpt-reconstruct must be l2, l1, primal, gx, or gy\n";
                return EXIT_FAILURE;
            }
            continue;
        }
        if (arg == "--sms-unbiased") {
            sms_unbiased_override = true;
            continue;
        }
        if (arg == "--sms-biased") {
            sms_unbiased_override = false;
            continue;
        }
        if (arg.starts_with("--sms-max-trials")) {
            std::string_view val_sv;
            if (arg == "--sms-max-trials") {
                if (i + 1 >= argc) {
                    std::cerr << "error: --sms-max-trials requires a value\n";
                    return EXIT_FAILURE;
                }
                val_sv = argv[++i];
            } else if (arg.starts_with("--sms-max-trials=")) {
                val_sv = arg.substr(17u);
            } else {
                std::cerr << "error: unknown option " << arg << '\n';
                return EXIT_FAILURE;
            }
            const auto v = parse_unsigned<std::uint32_t>(val_sv);
            if (!v || *v == 0u) {
                std::cerr << "error: --sms-max-trials must be >= 1\n";
                return EXIT_FAILURE;
            }
            sms_max_trials_override = *v;
            continue;
        }
        if (arg.starts_with("--caustics")) {
            std::string_view mode;
            if (arg == "--caustics") {
                if (i + 1 >= argc) {
                    std::cerr << "error: --caustics requires none|mnee|sms\n";
                    return EXIT_FAILURE;
                }
                mode = argv[++i];
            } else if (arg.starts_with("--caustics=")) {
                mode = arg.substr(11u);
            } else {
                std::cerr << "error: unknown option " << arg << '\n';
                return EXIT_FAILURE;
            }
            if (mode == "none") {
                caustics_override = psycles::contract::CausticsMethod::none;
            } else if (mode == "mnee") {
                caustics_override = psycles::contract::CausticsMethod::mnee;
            } else if (mode == "sms") {
                caustics_override = psycles::contract::CausticsMethod::sms;
            } else {
                std::cerr << "error: --caustics must be none, mnee, or sms\n";
                return EXIT_FAILURE;
            }
            continue;
        }
        positional_argv.push_back(argv[i]);
    }
    // Keep the legacy positional layout for the remaining render options.
    if (!devices.backend.empty() && !devices.list_devices && positional_argv.size() >= 3u) {
        positional_argv.insert(positional_argv.begin() + 3, devices.backend.data());
    }
    argc = static_cast<int>(positional_argv.size());
    argv = positional_argv.data();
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
    if (show_help || (!devices.list_devices && (argc < 3 || argc > 33))) {
      (show_help ? std::cout : std::cerr) << "usage: psycles_render_blender_scene "
                   "<export-directory> <output.ppm> "
                   "[backend=fallback] [width] [height] [samples] "
                   "[host-progressive-chunk=0] "
                   "[path-trace.json|-] [trace-x] [trace-y] "
                   "[trace-sample=0] [sample-first=0] "
                   "[sample-count=samples-sample-first] "
                   "[sample-chunk-pixel.json|-] "
                   "[probe-chunk-size=1] [probe-full-frame=0] "
                   "[scheduler=megakernel|megakernel-per-sample|wavefront|"
                   "wavefront-graph|wavefront-staged|persistent] "
                   "[wavefront-execution-block-size=32] "
                   "[persistent-workers=32768] "
                   "[persistent-block-size=32] "
                   "[persistent-fetch-size=1] "
                   "[staged-surface-sorting=1] "
                   "[staged-direct-light-queue=1] "
                   "[wavefront-counter-readback-batch-size=4] "
                   "[wavefront-counter-readback-pipeline-depth=2] "
                   "[wavefront-tail-megakernel-threshold=auto] "
                   "[wavefront-graph-worker-count=0] "
                   "[wavefront-graph-selective=0] "
                   "[wavefront-graph-refill-threshold=0] "
                   "[fast-math=1] "
                   "[wavefront-frame-capacity=auto|N] "
                   "[surface-closure-count-histogram.json|-]\n"
                   "  --backend <name>          Alternative to the positional backend.\n"
                << "  --combined-only           Omit default auxiliary passes\n"
              << "  --depth-pass              Include camera Z in the linear EXR\n"
                << "  --crop x,y,w,h            Render a window of the full frame (top left origin)\n"
                << "  --vram-trace              Record device memory beside the output (.vram.csv)\n"
                << "  --require-free-vram-mib N  Require N MiB of device budget before scene upload\n"
                << psycles::examples::device_help;
      return show_help ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (devices.backend.empty() && argc > 3 &&
        devices.set_backend(argv[3]) == Parse::invalid) return EXIT_FAILURE;
    if (devices.backend.empty()) devices.backend = "fallback";
    const auto backend_name = std::string_view{devices.backend};
    if (!devices.prepare(argv[0])) return EXIT_FAILURE;
    if (devices.list_devices) return EXIT_SUCCESS;
    const auto bundle = std::filesystem::path{argv[1]};
    const auto output = std::filesystem::path{argv[2]};

    emit_phase("start", "backend=" + std::string{backend_name});
    const auto load_begin = std::chrono::steady_clock::now();
  auto imported = psycles::adapter::load_blender_scene_bundle(bundle);
    const auto load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      load_begin)
            .count();
    emit_phase("scene_loaded", "load_s=" + std::to_string(load_seconds));
    for (const auto &diagnostic : imported.diagnostics) {
        std::cerr
            << (diagnostic.severity ==
                    psycles::adapter::BlenderSceneDiagnosticSeverity::error
                    ? "error: "
                    : "warning: ")
            << diagnostic.message << '\n';
    }
    if (!imported.ok()) {
        return EXIT_FAILURE;
    }
    if (spectral_override.has_value()) {
        imported.integrator.spectral_rendering = *spectral_override;
        imported.integrator.spectral_mode =
            *spectral_override ? psycles::contract::SpectralMode::hero4
                               : psycles::contract::SpectralMode::none;
        imported.integrator.spectrum = {};
        imported.integrator.spectrum.kind =
            *spectral_override ? psycles::contract::SpectrumKind::hero_4
                               : psycles::contract::SpectrumKind::srgb;
    }
    if (spectral_mode_override.has_value()) {
        imported.integrator.spectral_mode = *spectral_mode_override;
        imported.integrator.spectral_rendering =
            *spectral_mode_override != psycles::contract::SpectralMode::none;
        imported.integrator.spectrum = {};
        imported.integrator.spectrum.kind =
            *spectral_mode_override == psycles::contract::SpectralMode::xyz3
                ? psycles::contract::SpectrumKind::xyz3
                : (*spectral_mode_override ==
                           psycles::contract::SpectralMode::hero4
                       ? psycles::contract::SpectrumKind::hero_4
                       : psycles::contract::SpectrumKind::srgb);
    }
    if (spectrum_override.has_value()) {
        imported.integrator.spectrum = *spectrum_override;
        imported.integrator.spectral_rendering =
            spectrum_override->kind != psycles::contract::SpectrumKind::srgb ||
            !spectrum_override->plugin_name.empty();
        imported.integrator.spectral_mode =
            psycles::contract::effective_spectral_mode(imported.integrator);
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
        imported.integrator.caustics_method = *caustics_override;
    }
    if (sms_unbiased_override.has_value()) {
        imported.integrator.sms_unbiased = *sms_unbiased_override;
    }
    if (sms_max_trials_override.has_value()) {
        imported.integrator.sms_max_trials = *sms_max_trials_override;
    }

    auto width = imported.width;
    auto height = imported.height;
    auto samples = imported.samples;
    std::optional<std::uint32_t> host_progressive_chunk_samples;
    if (argc > 4) {
        auto value = parse_unsigned<std::uint32_t>(argv[4]);
        if (!value || *value == 0u) {
            return EXIT_FAILURE;
        }
        width = *value;
    }
    if (argc > 5) {
        auto value = parse_unsigned<std::uint32_t>(argv[5]);
        if (!value || *value == 0u) {
            return EXIT_FAILURE;
        }
        height = *value;
    }
    if (crop && (crop->x >= width || crop->y >= height ||
                 crop->width > width - crop->x || crop->height > height - crop->y)) {
        std::cerr << "error: --crop exceeds the full frame\n";
        return EXIT_FAILURE;
    }
    if (argc > 6) {
        auto value = parse_unsigned<std::uint32_t>(argv[6]);
        if (!value || *value == 0u) {
            return EXIT_FAILURE;
        }
        samples = *value;
    }
    if (argc > 7) {
        auto value = parse_unsigned<std::uint32_t>(argv[7]);
        if (!value) {
            return EXIT_FAILURE;
        }
        if (*value > 0u) {
            host_progressive_chunk_samples = *value;
        }
    }
    std::optional<std::filesystem::path> path_trace_output;
    auto path_trace_x = width / 2u;
    auto path_trace_y = height / 2u;
    auto path_trace_sample = std::uint32_t{0u};
    if (argc > 8 && std::string_view{argv[8]} != "-") {
    path_trace_output = std::filesystem::path{argv[8]};
    }
    if (argc > 9) {
        auto value = parse_unsigned<std::uint32_t>(argv[9]);
        if (!value || *value >= width) {
            return EXIT_FAILURE;
        }
        path_trace_x = *value;
    }
    if (argc > 10) {
        auto value = parse_unsigned<std::uint32_t>(argv[10]);
        if (!value || *value >= height) {
            return EXIT_FAILURE;
        }
        path_trace_y = *value;
    }
    if (argc > 11) {
        auto value = parse_unsigned<std::uint32_t>(argv[11]);
        if (!value || *value >= samples) {
            return EXIT_FAILURE;
        }
        path_trace_sample = *value;
    }
    auto sample_first = std::uint32_t{0u};
    if (argc > 12) {
        auto value = parse_unsigned<std::uint32_t>(argv[12]);
        if (!value || *value >= samples) {
            return EXIT_FAILURE;
        }
        sample_first = *value;
    }
    auto sample_count = samples - sample_first;
    if (argc > 13) {
        auto value = parse_unsigned<std::uint32_t>(argv[13]);
        if (!value || *value == 0u ||
            static_cast<std::uint64_t>(sample_first) +
                    static_cast<std::uint64_t>(*value) >
                static_cast<std::uint64_t>(samples)) {
            return EXIT_FAILURE;
        }
        sample_count = *value;
    }
    if (path_trace_output) {
        if (argc <= 11) {
            path_trace_sample = sample_first;
        }
    const auto sample_end = static_cast<std::uint64_t>(sample_first) +
            static_cast<std::uint64_t>(sample_count);
        if (path_trace_sample < sample_first ||
        static_cast<std::uint64_t>(path_trace_sample) >= sample_end) {
            return EXIT_FAILURE;
        }
    }
    std::optional<std::filesystem::path> sample_chunk_output;
    if (argc > 14) {
        const auto output_argument = std::string_view{argv[14]};
        if (output_argument != "-") {
      sample_chunk_output = std::filesystem::path{output_argument};
            if (sample_chunk_output->empty()) {
                return EXIT_FAILURE;
            }
        }
    }
    auto probe_chunk_size = std::uint32_t{1u};
    if (argc > 15) {
        auto value = parse_unsigned<std::uint32_t>(argv[15]);
        if (!value || *value == 0u || *value > sample_count) {
            return EXIT_FAILURE;
        }
        probe_chunk_size = *value;
    }
    auto probe_full_frame = false;
    if (argc > 16) {
        auto value = parse_unsigned<std::uint32_t>(argv[16]);
        if (!value || *value > 1u) {
            return EXIT_FAILURE;
        }
        probe_full_frame = *value != 0u;
    }
  auto scheduler = psycles::luisa_backend::LuisaPathScheduler::megakernel;
    if (argc > 17) {
        const auto parsed =
        psycles::luisa_backend::parse_luisa_path_scheduler(argv[17]);
        if (!parsed) {
      std::cerr << "error: invalid path scheduler '" << argv[17]
                << "' (expected megakernel, megakernel-per-sample, "
                   "wavefront, wavefront-graph, wavefront-staged, or "
                   "persistent)\n";
            return EXIT_FAILURE;
        }
        scheduler = *parsed;
    }
    auto wavefront_execution_block_size = std::uint32_t{32u};
    if (argc > 18) {
        auto value = parse_unsigned<std::uint32_t>(argv[18]);
        if (!value ||
        !psycles::luisa_backend::valid_luisa_wavefront_execution_block_size(
            *value)) {
      std::cerr << "error: wavefront execution block size must be a "
                   "multiple of 32 in [32, 1024]\n";
            return EXIT_FAILURE;
        }
        wavefront_execution_block_size = *value;
    }
    auto persistent_worker_count = std::uint32_t{1u << 15u};
    if (argc > 19) {
        auto value = parse_unsigned<std::uint32_t>(argv[19]);
        if (!value || *value == 0u) {
      std::cerr << "error: persistent worker count must be positive\n";
            return EXIT_FAILURE;
        }
        persistent_worker_count = *value;
    }
    auto persistent_block_size = std::uint32_t{32u};
    if (argc > 20) {
        auto value = parse_unsigned<std::uint32_t>(argv[20]);
        if (!value ||
        !psycles::luisa_backend::valid_luisa_execution_block_size(*value)) {
      std::cerr << "error: persistent block size must be a multiple of 32 "
                   "in [32, 1024]\n";
            return EXIT_FAILURE;
        }
        persistent_block_size = *value;
    }
    auto persistent_fetch_size = std::uint32_t{1u};
    if (argc > 21) {
        auto value = parse_unsigned<std::uint32_t>(argv[21]);
        if (!value || *value == 0u) {
      std::cerr << "error: persistent fetch size must be positive\n";
            return EXIT_FAILURE;
        }
        persistent_fetch_size = *value;
    }
    auto staged_surface_sorting = true;
    if (argc > 22) {
        auto value = parse_unsigned<std::uint32_t>(argv[22]);
        if (!value || *value > 1u) {
      std::cerr << "error: staged surface sorting must be 0 or 1\n";
            return EXIT_FAILURE;
        }
        staged_surface_sorting = *value != 0u;
    }
    auto staged_direct_light_queue = true;
  if (argc > 23) {
    auto value = parse_unsigned<std::uint32_t>(argv[23]);
    if (!value || *value > 1u) {
      std::cerr << "error: staged direct-light queue must be 0 or 1\n";
      return EXIT_FAILURE;
    }
    staged_direct_light_queue = *value != 0u;
  }
  auto wavefront_counter_readback_batch_size = std::uint32_t{4u};
  if (argc > 24) {
    auto value = parse_unsigned<std::uint32_t>(argv[24]);
    if (!value || *value == 0u) {
      std::cerr << "error: wavefront counter readback batch size must be "
                   "positive\n";
      return EXIT_FAILURE;
    }
    wavefront_counter_readback_batch_size = *value;
  }
  auto wavefront_counter_readback_pipeline_depth = std::uint32_t{2u};
  if (argc > 25) {
    auto value = parse_unsigned<std::uint32_t>(argv[25]);
    if (!value || *value == 0u) {
      std::cerr << "error: wavefront counter readback pipeline depth must be "
                   "positive\n";
      return EXIT_FAILURE;
    }
    wavefront_counter_readback_pipeline_depth = *value;
  }
  auto wavefront_tail_megakernel_threshold =
      psycles::luisa_backend::luisa_wavefront_auto_tail_threshold;
  if (argc > 26) {
    if (std::string_view{argv[26]} != "auto") {
      auto value = parse_unsigned<std::uint32_t>(argv[26]);
      if (!value) {
        std::cerr << "error: invalid wavefront tail megakernel threshold\n";
        return EXIT_FAILURE;
      }
      wavefront_tail_megakernel_threshold = *value;
    }
  }
  auto wavefront_graph_worker_count = std::uint32_t{0u};
  if (argc > 27) {
    auto value = parse_unsigned<std::uint32_t>(argv[27]);
    if (!value) {
      std::cerr << "error: invalid graph-wavefront worker count\n";
      return EXIT_FAILURE;
    }
    wavefront_graph_worker_count = *value;
  }
  auto wavefront_graph_selective = false;
  if (argc > 28) {
    auto value = parse_unsigned<std::uint32_t>(argv[28]);
    if (!value || *value > 1u) {
      std::cerr << "error: graph-wavefront selective must be 0 or 1\n";
      return EXIT_FAILURE;
    }
    wavefront_graph_selective = *value != 0u;
  }
  auto wavefront_graph_refill_threshold = std::uint32_t{0u};
  if (argc > 29) {
    auto value = parse_unsigned<std::uint32_t>(argv[29]);
    if (!value) {
      std::cerr << "error: invalid graph-wavefront refill threshold\n";
      return EXIT_FAILURE;
    }
    wavefront_graph_refill_threshold = *value;
  }
  auto enable_fast_math = true;
  if (argc > 30) {
    auto value = parse_unsigned<std::uint32_t>(argv[30]);
    if (!value || *value > 1u) {
      std::cerr << "error: fast math must be 0 or 1\n";
      return EXIT_FAILURE;
    }
    enable_fast_math = *value != 0u;
  }
  auto wavefront_frame_capacity = std::uint32_t{1u << 20u};
  const bool auto_capacity = argc <= 31 || std::string_view{argv[31]} == "auto";
  if (!auto_capacity) {
    auto value = parse_unsigned<std::uint32_t>(argv[31]);
    if (!value || *value == 0u) {
      std::cerr << "error: wavefront frame capacity must be positive\n";
      return EXIT_FAILURE;
    }
    wavefront_frame_capacity = *value;
  }
  std::optional<std::filesystem::path>
      surface_closure_count_histogram_output;
  if (argc > 32 && std::string_view{argv[32]} != "-") {
      surface_closure_count_histogram_output =
          std::filesystem::path{argv[32]};
      if (surface_closure_count_histogram_output->empty()) {
          return EXIT_FAILURE;
      }
  }
  if (!psycles::luisa_backend::valid_luisa_persistent_scheduler_shape(
          persistent_worker_count, persistent_block_size,
                persistent_fetch_size)) {
    std::cerr << "error: persistent block-size times fetch-size exceeds "
               "the uint scheduler ABI\n";
        return EXIT_FAILURE;
    }
  auto path_trace_sink = path_trace_output
            ? std::make_shared<MemoryPathTraceSink>()
            : std::shared_ptr<MemoryPathTraceSink>{};
  auto surface_closure_count_histogram_sink =
      surface_closure_count_histogram_output
          ? std::make_shared<MemorySurfaceClosureCountHistogramSink>()
          : std::shared_ptr<MemorySurfaceClosureCountHistogramSink>{};
  std::optional<psycles::luisa_backend::LuisaPathTraceRequest>
        path_trace_request;
    if (path_trace_sink) {
    path_trace_request = psycles::luisa_backend::LuisaPathTraceRequest{
                .pixel_x = path_trace_x,
                .pixel_y = path_trace_y,
                .sample = path_trace_sample,
                .sink = path_trace_sink};
    }
  std::optional<psycles::luisa_backend::
                    LuisaSurfaceClosureCountHistogramRequest>
      surface_closure_count_histogram_request;
  if (surface_closure_count_histogram_sink) {
    surface_closure_count_histogram_request =
        psycles::luisa_backend::LuisaSurfaceClosureCountHistogramRequest{
            .sink = surface_closure_count_histogram_sink};
  }

    const auto device_begin = std::chrono::steady_clock::now();
    auto device = devices.create_device(argv[0]);
    std::optional<psycles::examples::VramPeakMonitor> memory;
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
    psycles::luisa_backend::LuisaEngineConfig backend_options{
        .next_event_estimation = true,
        .enable_fast_math = enable_fast_math,
        .scheduler = scheduler,
        .wavefront_frame_capacity = wavefront_frame_capacity,
        .wavefront_execution_block_size = wavefront_execution_block_size,
        .wavefront_graph_worker_count = wavefront_graph_worker_count,
        .wavefront_graph_selective_scheduling = wavefront_graph_selective,
        .wavefront_graph_refill_threshold = wavefront_graph_refill_threshold,
        .wavefront_counter_readback_batch_size =
            wavefront_counter_readback_batch_size,
        .wavefront_counter_readback_pipeline_depth =
            wavefront_counter_readback_pipeline_depth,
        .wavefront_tail_megakernel_threshold =
            wavefront_tail_megakernel_threshold,
        .staged_surface_sorting = staged_surface_sorting,
        .staged_direct_light_queue = staged_direct_light_queue,
        .persistent_worker_count = persistent_worker_count,
        .persistent_block_size = persistent_block_size,
        .persistent_fetch_size = persistent_fetch_size,
        .path_trace = path_trace_request,
        .surface_closure_count_histogram =
            surface_closure_count_histogram_request,
        .virtual_texture_cache = vt_options,
        .ooc_accel_cache = ooc_accel_options,
        .direct_texture_mip_mode = direct_texture_mip_mode,
        .build_light_tree = imported.integrator.use_light_tree};
    backend_options.adaptive_wavefront_capacity =
        backend_options.ooc_accel_cache.enabled && auto_capacity;
    psycles::luisa_backend::apply_psycles_env_overrides(backend_options);
    psycles::luisa_backend::LuisaPathTracerBackend renderer{
        luisa::compute::Device{device.impl_shared()}, std::move(backend_options)};
    psycles::contract::RenderSettings settings{
        .full_extent = {.width = width, .height = height},
      .window =
          sample_chunk_output && !probe_full_frame
              ? psycles::contract::PixelWindow{.x = path_trace_x,
                            .y = height - 1u - path_trace_y,
                            .width = 1u,
                            .height = 1u}
                      : crop.value_or(psycles::contract::PixelWindow{}),
        .seed = imported.seed,
      .transparent_background = imported.transparent_background,
        .pixel_filter = imported.pixel_filter,
        .filter_width = imported.filter_width,
      .pass_alpha_threshold = imported.pass_alpha_threshold,
        .integrator = imported.integrator,
      .passes = {{.kind = psycles::contract::PassKind::combined,
             .name = "Combined",
             .light_group = {},
             .channels = 4u},
            {.kind = psycles::contract::PassKind::normal,
             .name = "Normal",
             .light_group = {},
             .channels = 3u},
            {.kind = psycles::contract::PassKind::albedo,
             .name = "DiffCol",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::contract::PassKind::glossy_color,
             .name = "GlossCol",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::contract::PassKind::transmission_color,
             .name = "TransCol",
             .light_group = {},
             .channels = 3u},
            {.kind = psycles::contract::PassKind::emission,
             .name = "Emit",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::contract::PassKind::environment,
             .name = "Env",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::contract::PassKind::diffuse_direct,
             .name = "DiffDir",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::contract::PassKind::diffuse_indirect,
             .name = "DiffInd",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::contract::PassKind::glossy_direct,
             .name = "GlossDir",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::contract::PassKind::glossy_indirect,
             .name = "GlossInd",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::contract::PassKind::transmission_direct,
             .name = "TransDir",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::contract::PassKind::transmission_indirect,
             .name = "TransInd",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::contract::PassKind::volume_direct,
             .name = "VolumeDir",
             .light_group = {},
             .channels = 3u},
                 {.kind = psycles::contract::PassKind::volume_indirect,
             .name = "VolumeInd",
             .light_group = {},
             .channels = 3u}}};
  if (combined_only) {
    settings.passes.resize(1u);
  }
  if (depth_pass) {
    settings.passes.push_back({.kind = psycles::contract::PassKind::depth,
                               .name = "Depth", .channels = 1u});
  }

    const auto compile_begin = std::chrono::steady_clock::now();
    auto compilation = renderer.compile_scene(*imported.scene, settings);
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
  auto session = renderer.create_session(*compilation.scene, settings);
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
    records.reserve((sample_count + probe_chunk_size - 1u) / probe_chunk_size);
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
              << psycles::luisa_backend::luisa_path_scheduler_name(scheduler)
              << " compiled " << imported.scene->geometries.size()
              << " geometries, " << imported.scene->instances.size()
              << " instances, " << imported.scene->materials.size()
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
    const auto resolved_spectrum =
        psycles::contract::effective_spectrum_config(imported.integrator);
    const auto spectrum_name = [&]() -> std::string {
        switch (resolved_spectrum.kind) {
        case psycles::contract::SpectrumKind::xyz3:
            return "xyz3";
        case psycles::contract::SpectrumKind::hero_4:
            return "hero_4";
        case psycles::contract::SpectrumKind::hero_8:
            return "hero_8";
        case psycles::contract::SpectrumKind::one_wavelength:
            return "one";
        case psycles::contract::SpectrumKind::custom:
            return resolved_spectrum.plugin_name.empty()
                       ? "custom"
                       : resolved_spectrum.plugin_name;
        case psycles::contract::SpectrumKind::srgb:
        default:
            return resolved_spectrum.plugin_name.empty()
                       ? "srgb"
                       : resolved_spectrum.plugin_name;
        }
    }();
    const auto sampler_name = [&]() -> std::string {
        switch (imported.integrator.sampler.kind) {
        case psycles::contract::SamplerKind::sobol_burley:
            return "sobol_burley";
        case psycles::contract::SamplerKind::pmj02bn:
            return "pmj02bn";
        case psycles::contract::SamplerKind::independent:
            return "independent";
        case psycles::contract::SamplerKind::custom:
            return imported.integrator.sampler.plugin_name.empty()
                       ? "custom"
                       : imported.integrator.sampler.plugin_name;
        case psycles::contract::SamplerKind::tabulated_sobol:
        default:
            return imported.integrator.sampler.plugin_name.empty()
                       ? "tabulated_sobol"
                       : imported.integrator.sampler.plugin_name;
        }
    }();
    const auto resolved_spectral_mode =
        psycles::contract::effective_spectral_mode(imported.integrator);
    const auto spectral_mode_name = [&]() -> const char * {
        switch (resolved_spectral_mode) {
        case psycles::contract::SpectralMode::hero4:
            return "hero4";
        case psycles::contract::SpectralMode::xyz3:
            return "xyz3";
        case psycles::contract::SpectralMode::none:
        default:
            return "none";
        }
    }();
    const auto integrator_name = [&]() -> std::string {
        switch (imported.integrator.integrator_config.kind) {
        case psycles::contract::IntegratorKind::direct_lighting:
            return "direct_lighting";
        case psycles::contract::IntegratorKind::debug_albedo:
            return "debug_albedo";
        case psycles::contract::IntegratorKind::debug_normal:
            return "debug_normal";
        case psycles::contract::IntegratorKind::debug_ao:
            return "debug_ao";
        case psycles::contract::IntegratorKind::bdpt:
            return "bdpt";
        case psycles::contract::IntegratorKind::pssmlt:
            return "pssmlt";
        case psycles::contract::IntegratorKind::mmlt:
            return "mmlt";
        case psycles::contract::IntegratorKind::veach_mlt:
            return "veach_mlt";
        case psycles::contract::IntegratorKind::gdpt:
            return "gdpt";
        case psycles::contract::IntegratorKind::restir_pt:
            return "restir_pt";
        case psycles::contract::IntegratorKind::nrc:
            return "nrc";
        case psycles::contract::IntegratorKind::custom:
            return imported.integrator.integrator_config.plugin_name.empty()
                       ? "custom"
                       : imported.integrator.integrator_config.plugin_name;
        case psycles::contract::IntegratorKind::cycles_path:
        default:
            return imported.integrator.integrator_config.plugin_name.empty()
                       ? "cycles_path"
                       : imported.integrator.integrator_config.plugin_name;
        }
    }();
    emit_phase("render_begin",
               "width=" + std::to_string(width) +
                   " height=" + std::to_string(height) +
                   " samples=" + std::to_string(sample_count) +
                   " integrator=" + integrator_name +
                   " spectral=" +
                   std::string{resolved_spectral_mode !=
                                       psycles::contract::SpectralMode::none
                                   ? "1"
                                   : "0"} +
                   " spectral_mode=" + std::string{spectral_mode_name} +
                   " spectrum=" + spectrum_name +
                   " sampler=" + sampler_name +
                   " caustics=" +
                   std::to_string(static_cast<unsigned>(
                       imported.integrator.caustics_method)) +
                   " scheduler=" +
                   std::string{psycles::luisa_backend::luisa_path_scheduler_name(
                       scheduler)});
    const auto render_begin = std::chrono::steady_clock::now();
    bool render_ok = true;
    std::optional<psycles::contract::RenderSampleTimings> total_session_timings;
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
    if (host_progressive_chunk_samples.has_value() &&
        *host_progressive_chunk_samples < sample_count) {
        FrameOutput chunk_sink;
        for (std::uint32_t offset = 0u; offset < sample_count;) {
            const auto step = std::min(*host_progressive_chunk_samples,
                                       sample_count - offset);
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
  const auto *combined = sink.find(psycles::contract::PassKind::combined);
  const auto *normal = sink.find(psycles::contract::PassKind::normal);
  const auto *albedo = sink.find(psycles::contract::PassKind::albedo);
  if (combined == nullptr || (!combined_only && (normal == nullptr || albedo == nullptr))) {
        return EXIT_FAILURE;
    }
    const auto output_begin = std::chrono::steady_clock::now();
    if (!output.parent_path().empty()) {
        std::filesystem::create_directories(output.parent_path());
    }
  if (!psycles::io::write_ppm(*combined, output,
            {.exposure_stops = -2.0f,
             .apply_aces_tonemap = true,
             .apply_srgb_transfer = true})) {
        return EXIT_FAILURE;
    }
    const auto stem = output.parent_path() / output.stem();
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
      std::pair{psycles::contract::PassKind::glossy_color,
            std::string_view{"glossy-color"}},
      std::pair{psycles::contract::PassKind::transmission_color,
            std::string_view{"transmission-color"}},
      std::pair{psycles::contract::PassKind::emission,
            std::string_view{"emission"}},
      std::pair{psycles::contract::PassKind::environment,
            std::string_view{"environment"}},
      std::pair{psycles::contract::PassKind::diffuse_direct,
            std::string_view{"diffuse-direct"}},
      std::pair{psycles::contract::PassKind::diffuse_indirect,
            std::string_view{"diffuse-indirect"}},
      std::pair{psycles::contract::PassKind::glossy_direct,
            std::string_view{"glossy-direct"}},
      std::pair{psycles::contract::PassKind::glossy_indirect,
            std::string_view{"glossy-indirect"}},
      std::pair{psycles::contract::PassKind::transmission_direct,
            std::string_view{"transmission-direct"}},
      std::pair{psycles::contract::PassKind::transmission_indirect,
            std::string_view{"transmission-indirect"}},
      std::pair{psycles::contract::PassKind::volume_direct,
            std::string_view{"volume-direct"}},
      std::pair{psycles::contract::PassKind::volume_indirect,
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
        << psycles::luisa_backend::luisa_path_scheduler_name(scheduler)
        << " compiled " << imported.scene->geometries.size() << " geometries, "
        << imported.scene->instances.size() << " instances, "
        << imported.scene->materials.size() << " materials in "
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
