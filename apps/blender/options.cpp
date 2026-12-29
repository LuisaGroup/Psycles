#include "options.h"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

namespace psycles::apps::blender {
namespace {

template<typename T>
[[nodiscard]] std::optional<T> parse_unsigned(std::string_view text) {
    if (text.empty()) return std::nullopt;
    T result{};
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end) return std::nullopt;
    return result;
}

[[nodiscard]] std::optional<psycles::scene::PixelWindow>
parse_crop(std::string_view text) {
    psycles::scene::PixelWindow region{};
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

} // namespace

Command::Parse Command::parse_render_option(int &index, int argc, char **argv) {
    const std::string_view arg{argv[index]};
    const auto equals = arg.find('=');
    const auto name = arg.substr(0, equals);
    const auto value = [&]() -> std::string_view {
        if (equals != arg.npos) return arg.substr(equals + 1u);
        if (index + 1 >= argc || std::string_view{argv[index + 1]}.starts_with("--")) return {};
        return argv[++index];
    };
    const auto invalid = [&](std::string_view expected) {
        std::cerr << "error: " << name << " expects " << expected << '\n';
        return Parse::invalid;
    };
    const auto number = [&](auto &target, std::uint32_t minimum = 0u,
                            std::uint32_t maximum = UINT32_MAX) {
        const auto parsed = parse_unsigned<std::uint32_t>(value());
        if (!parsed || *parsed < minimum || *parsed > maximum) {
            if (maximum == UINT32_MAX) {
                return invalid(minimum ? "a positive integer" : "a non-negative integer");
            }
            return invalid("an integer in [" + std::to_string(minimum) + ", " +
                           std::to_string(maximum) + "]");
        }
        target = *parsed;
        return Parse::handled;
    };
    const auto mode = [&](auto &target, auto parse_mode, std::string_view expected) {
        const auto parsed = parse_mode(value());
        if (!parsed) return invalid(expected);
        target = *parsed;
        return Parse::handled;
    };
    const auto real = [&](std::optional<float> &target, auto accepts, std::string_view expected) {
        const std::string input{value()};
        char *end = nullptr;
        const float parsed = std::strtof(input.c_str(), &end);
        if (input.empty() || end != input.c_str() + input.size() ||
            !std::isfinite(parsed) || !accepts(parsed)) return invalid(expected);
        target = parsed;
        return Parse::handled;
    };
    const auto positive = [](float v) { return v > 0.0f; };
    const auto nonnegative = [](float v) { return v >= 0.0f; };
    const auto unit_interval = [](float v) { return v >= 0.0f && v <= 1.0f; };
    const auto mib = [&](std::uint64_t &target, std::uint64_t minimum, bool allow_auto = false) {
        const auto text = value();
        if (allow_auto && text == "auto") {
            target = 0;
            return Parse::handled;
        }
        const auto parsed = parse_unsigned<std::uint64_t>(text);
        if (!parsed || *parsed < minimum || *parsed > (UINT64_MAX >> 20u)) {
            return invalid(minimum ? "a positive MiB count within range" : "a MiB count within range");
        }
        target = *parsed << 20u;
        return Parse::handled;
    };
    const auto flag = [&](bool &target) {
        const auto parsed = value();
        if (parsed != "0" && parsed != "1") return invalid("0 or 1");
        target = parsed == "1";
        return Parse::handled;
    };
    const auto path = [&](std::optional<std::filesystem::path> &target) {
        const auto parsed = value();
        if (parsed.empty() || parsed == "-") return invalid("an output filename");
        target = std::filesystem::path{parsed};
        return Parse::handled;
    };
    const auto block_size = [&](std::uint32_t &target) {
        const auto parsed = parse_unsigned<std::uint32_t>(value());
        if (!parsed || !render::valid_execution_block_size(*parsed)) {
            return invalid("a multiple of 32 in [32, 1024]");
        }
        target = *parsed;
        return Parse::handled;
    };

    if (name == "--oidn3-weights") {
        const auto file = value();
        if (file.empty() || file == "-") return invalid("an OIDN 3 spatial TZA file");
        backend_options.oidn3_weights = std::filesystem::path{file};
        return Parse::handled;
    }
    if (name == "--oidn3-stripe-rows") {
        const auto rows = parse_unsigned<std::uint32_t>(value());
        if (!rows || !*rows || *rows % 32) return invalid("a positive multiple of 32");
        backend_options.oidn3_stripe_rows = *rows;
        return Parse::handled;
    }
    if (name == "--crop") {
        crop = parse_crop(value());
        return crop ? Parse::handled : invalid("x,y,width,height with a positive extent");
    }
    if (name == "--require-free-vram-mib") return number(required_free_mib, 1u);
    if (name == "--width") return number(width_override, 1u);
    if (name == "--height") return number(height_override, 1u);
    if (name == "--spp") return number(samples_override, 1u);
    if (name == "--progressive-chunk") return number(progressive_chunk);
    if (name == "--sample-first") return number(sample_first);
    if (name == "--sample-count") return number(sample_count_override, 1u);
    if (name == "--path-trace") return path(path_trace_output);
    if (name == "--trace-x") return number(trace_x);
    if (name == "--trace-y") return number(trace_y);
    if (name == "--trace-sample") return number(trace_sample);
    if (name == "--sample-chunks") return path(sample_chunk_output);
    if (name == "--probe-chunk-size") return number(probe_chunk_size, 1u);
    if (name == "--probe-full-frame") return flag(probe_full_frame);
    if (name == "--surface-closure-count-histogram") return path(surface_closure_count_histogram_output);

    auto &config = backend_options;
    if (name == "--scheduler") {
        const auto parsed = render::parse_path_scheduler(value());
        if (!parsed) return invalid("a path scheduler name");
        config.scheduler = *parsed;
        return Parse::handled;
    }
    if (name == "--wavefront-frame-capacity") {
        const auto text = value();
        if (text == "auto") {
            wavefront_capacity.reset();
        } else {
            const auto count = parse_unsigned<std::uint32_t>(text);
            if (!count || !*count) return invalid("auto or a positive integer");
            wavefront_capacity = *count;
        }
        return Parse::handled;
    }
    if (name == "--wavefront-tail-megakernel-threshold") {
        const auto text = value();
        const auto count = text == "auto" ? render::wavefront_auto_tail_threshold
                                          : parse_unsigned<std::uint32_t>(text);
        if (!count) return invalid("auto or a non-negative integer");
        config.wavefront_tail_megakernel_threshold = *count;
        return Parse::handled;
    }
    if (name == "--wavefront-execution-block-size") return block_size(config.wavefront_execution_block_size);
    if (name == "--persistent-worker-count") return number(config.persistent_worker_count, 1u);
    if (name == "--persistent-block-size") return block_size(config.persistent_block_size);
    if (name == "--persistent-fetch-size") return number(config.persistent_fetch_size, 1u);
    if (name == "--staged-surface-sorting") return flag(config.staged_surface_sorting);
    if (name == "--staged-direct-light-queue") return flag(config.staged_direct_light_queue);
    if (name == "--wavefront-counter-readback-batch-size") {
        return number(config.wavefront_counter_readback_batch_size, 1u);
    }
    if (name == "--wavefront-counter-readback-pipeline-depth") {
        return number(config.wavefront_counter_readback_pipeline_depth, 1u);
    }
    if (name == "--wavefront-graph-worker-count") return number(config.wavefront_graph_worker_count);
    if (name == "--wavefront-graph-selective") return flag(config.wavefront_graph_selective_scheduling);
    if (name == "--wavefront-graph-refill-threshold") return number(config.wavefront_graph_refill_threshold);
    if (name == "--fast-math") return flag(config.enable_fast_math);
    auto &ooc = config.ooc_accel_cache;
    if (name == "--ooc-accel-budget-mb") return mib(ooc.gpu_budget_bytes, 1u);
    if (name == "--ooc-accel-storage") {
        return mode(ooc.storage_mode, render::parse_ooc_accel_storage_mode, "auto, disk or memory");
    }
    if (name == "--ooc-accel-build-batch") return number(ooc.build_batch_size, 1u);
    if (name == "--ooc-accel-max-imports") return number(ooc.max_imports_per_step, 1u, 256u);
    if (name == "--ooc-accel-initial-resident") return number(ooc.initial_resident_limit);
    if (name == "--ooc-accel-lru-pin-steps") return number(ooc.lru_pin_steps);

    auto &vt = config.virtual_texture_cache;
    if (name == "--ooc-accel-dir" || name == "--vt-prepack-dir") {
        const auto directory = value();
        if (directory.empty()) return invalid("a directory");
        (name == "--ooc-accel-dir" ? ooc.disk_dir : vt.prepack_disk_dir) = directory;
        return Parse::handled;
    }
    if (name == "--vt-cache-mb") return mib(vt.gpu_cache_budget_bytes, 1u, true);
    if (name == "--vt-host-cache-mb") return mib(vt.host_decoded_cache_budget_bytes, 0u);
    if (name == "--vt-prepack-mb") return mib(vt.host_prepacked_cache_budget_bytes, 0u);
    if (name == "--vt-tile-size") {
        const auto tile = parse_unsigned<std::uint32_t>(value());
        if (!tile || !render::valid_virtual_texture_tile_size(*tile)) return invalid("a supported tile size");
        vt.physical_tile_size = *tile;
        return Parse::handled;
    }
    if (name == "--vt-async-slots") return number(vt.async_batch_slots, 1u, 8u);
    if (name == "--vt-preflight-stride") return number(vt.preflight_stride, 1u, 16u);
    if (name == "--vt-preflight-bounces") return number(vt.preflight_bounces, 0u, 2u);
    if (name == "--vt-prepack") {
        return mode(vt.prepack_mode, render::parse_virtual_texture_prepack_mode, "off, memory or disk");
    }
    if (name == "--vt-copy-queue") {
        return mode(vt.copy_queue_mode, render::parse_virtual_texture_copy_queue_mode,
                    "off, direct, staged or staged_shader");
    }
    if (name == "--vt-compression") {
        return mode(vt.compression_mode, render::parse_virtual_texture_compression_mode,
                    "off, auto, auto_compact, bc7, bc3 or bc1");
    }
    if (name == "--vt-compression-quality") {
        return mode(vt.compression_quality, render::parse_virtual_texture_compression_quality,
                    "fast, balanced or high");
    }
    if (name == "--vt-dstorage") {
        return mode(vt.dstorage_mode, render::parse_virtual_texture_dstorage_mode,
                    "off, staging, direct_atlas or auto");
    }
    if (name == "--vt-mip-mode" || name == "--direct-mip-mode" || name == "--texture-mip-mode") {
        const auto parsed = render::parse_texture_mip_mode(value());
        if (!parsed) return invalid("mip0, isotropic or anisotropic");
        if (name != "--direct-mip-mode") vt.mip_mode = *parsed;
        if (name != "--vt-mip-mode") config.direct_texture_mip_mode = *parsed;
        return Parse::handled;
    }

    if (name == "--spectrum" || name == "--sampler" || name == "--integrator" || name == "--caustics") {
        const auto model = value();
        if (model.empty()) return invalid("a plugin name");
        if (name == "--spectrum") {
            spectrum_override = scene::SpectrumConfig{.plugin_name = std::string{model}};
        } else if (name == "--sampler") {
            sampler_override = scene::SamplerConfig{.plugin_name = std::string{model}};
        } else if (name == "--integrator") {
            if (!integrator_override) integrator_override.emplace();
            integrator_override->plugin_name = model;
        } else {
            caustics_override = model == "none" ? std::string{} : std::string{model};
        }
        return Parse::handled;
    }
    if (name == "--ao-samples") return number(ao_samples_override, 1u);
    if (name == "--ao-distance") return real(ao_distance_override, positive, "a positive distance");
    if (name == "--mlt-bootstrap") return number(mlt_bootstrap_override, 1u);
    if (name == "--mlt-chains") return number(mlt_chains_override);
    if (name == "--mlt-large-step") {
        return real(mlt_large_step_override, unit_interval, "a probability in [0, 1]");
    }
    if (name == "--mlt-sigma") return real(mlt_sigma_override, positive, "a positive sigma");
    if (name == "--veach-manifold-prob") {
        return real(veach_manifold_prob_override, nonnegative, "a non-negative weight");
    }
    if (name == "--gdpt-roughness-threshold") {
        return real(gdpt_roughness_threshold_override, unit_interval, "a threshold in [0, 1]");
    }
    if (name == "--gdpt-min-distance") {
        return real(gdpt_min_distance_override, nonnegative, "a non-negative distance");
    }
    if (name == "--gdpt-alpha") return real(gdpt_alpha_override, positive, "a positive alpha");
    if (name == "--gdpt-reconstruct-iters") return number(gdpt_reconstruct_iters_override, 1u);
    if (name == "--gdpt-reconstruct") {
        const auto method = value();
        if (method == "l2") gdpt_reconstruct_mode_override = 0u;
        else if (method == "l1") gdpt_reconstruct_mode_override = 1u;
        else if (method == "primal") gdpt_reconstruct_mode_override = 2u;
        else if (method == "gx") gdpt_reconstruct_mode_override = 3u;
        else if (method == "gy") gdpt_reconstruct_mode_override = 4u;
        else return invalid("l2, l1, primal, gx or gy");
        return Parse::handled;
    }
    if (name == "--sms-max-trials") return number(sms_max_trials_override, 1u);
    return Parse::unrecognized;
}

int Command::parse(int argc, char **argv) {
    if (argc == 0) return EXIT_FAILURE;
    executable = argv[0];
    auto &vt_options = backend_options.virtual_texture_cache;
    auto &ooc_accel_options = backend_options.ooc_accel_cache;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg{argv[i]};
        const auto device_arg = devices.parse(i, argc, argv);
        if (device_arg == Parse::invalid) return EXIT_FAILURE;
        if (device_arg == Parse::handled) continue;
        if (arg == "-h" || arg == "--help") {
            show_help = true;
            continue;
        }
        if (arg == "--depth-pass") { depth_pass = true; continue; }
        if (arg == "--combined-only") { combined_only = true; continue; }
        if (arg == "--vram-trace") { trace_vram = true; continue; }
        if (arg == "--virtual-texture-cache") { vt_options.enabled = true; continue; }
        if (arg == "--no-virtual-texture-cache") { vt_options.enabled = false; continue; }
        if (arg == "--ooc-accel") { ooc_accel_options.enabled = true; continue; }
        if (arg == "--no-ooc-accel") { ooc_accel_options.enabled = false; continue; }
        if (arg == "--ooc-accel-stats") { ooc_accel_options.report_stats = true; continue; }
        if (arg == "--ooc-accel-direct-storage") { ooc_accel_options.prefer_direct_storage = true; continue; }
        if (arg == "--no-ooc-accel-direct-storage") { ooc_accel_options.prefer_direct_storage = false; continue; }
        if (arg == "--ooc-accel-pinned-staging") { ooc_accel_options.use_pinned_staging = true; continue; }
        if (arg == "--no-ooc-accel-pinned-staging") { ooc_accel_options.use_pinned_staging = false; continue; }
        if (arg == "--ooc-accel-verify-checksum") { ooc_accel_options.verify_checksum = true; continue; }
        if (arg == "--ooc-accel-bypass-os-cache") { ooc_accel_options.bypass_os_file_cache = true; continue; }
        if (arg == "--vt-stats") { vt_options.report_stats = true; continue; }
        if (arg == "--vt-prepack-warm-init") { vt_options.prepack_warm_on_init = true; continue; }
        if (arg == "--vt-async-worker") { vt_options.enable_async_worker = true; continue; }
        if (arg == "--no-vt-async-worker") { vt_options.enable_async_worker = false; continue; }
        if (arg == "--vt-preflight") { vt_options.enable_preflight = true; continue; }
        if (arg == "--no-vt-preflight") { vt_options.enable_preflight = false; continue; }
        if (arg == "--vt-preflight-overlap") { vt_options.preflight_overlap_pso = true; continue; }
        if (arg == "--no-vt-preflight-overlap") { vt_options.preflight_overlap_pso = false; continue; }
        if (arg == "--vt-dstorage-bypass-os-cache") { vt_options.dstorage_bypass_os_cache = true; continue; }
        if (arg == "--no-vt-dstorage-bypass-os-cache") { vt_options.dstorage_bypass_os_cache = false; continue; }
        if (arg == "--nrc-cache") {
            if (!integrator_override) { integrator_override.emplace(); }
            integrator_override->use_nrc = true;
            continue;
        }
        if (arg == "--sms-unbiased") { sms_unbiased_override = true; continue; }
        if (arg == "--sms-biased") { sms_unbiased_override = false; continue; }
        if (arg.starts_with("--")) {
            const auto result = parse_render_option(i, argc, argv);
            if (result == Parse::handled) continue;
            if (result == Parse::unrecognized) std::cerr << "error: unknown option " << arg << '\n';
            return EXIT_FAILURE;
        }
        if (bundle.empty()) {
            bundle = argv[i];
        } else if (output.empty()) {
            output = argv[i];
        } else {
            std::cerr << "error: unexpected argument '" << arg
                      << "'. Use named render options after the two paths.\n";
            return EXIT_FAILURE;
        }
    }
    if (!render::valid_persistent_scheduler_shape(
            backend_options.persistent_worker_count, backend_options.persistent_block_size,
            backend_options.persistent_fetch_size)) {
        std::cerr << "error: persistent block-size times fetch-size exceeds the uint scheduler ABI\n";
        return EXIT_FAILURE;
    }
    if (wavefront_capacity) backend_options.wavefront_frame_capacity = *wavefront_capacity;
    backend_options.adaptive_wavefront_capacity = ooc_accel_options.enabled && !wavefront_capacity;
    return EXIT_SUCCESS;
}

} // namespace psycles::apps::blender
