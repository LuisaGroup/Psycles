#include "options.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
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
    const auto number = [&](auto &target, std::uint32_t minimum = 0u) {
        const auto parsed = parse_unsigned<std::uint32_t>(value());
        if (!parsed || *parsed < minimum) {
            return invalid(minimum ? "a positive integer" : "a non-negative integer");
        }
        target = *parsed;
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
    return Parse::unrecognized;
}

int Command::parse(int argc, char **argv) {
    if (argc == 0) return EXIT_FAILURE;
    executable = argv[0];
    auto &vt_options = backend_options.virtual_texture_cache;
    auto &ooc_accel_options = backend_options.ooc_accel_cache;
    auto &direct_texture_mip_mode = backend_options.direct_texture_mip_mode;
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
                    psycles::render::OocAccelStorageMode::auto_select;
            } else if (mode == "disk") {
                ooc_accel_options.storage_mode =
                    psycles::render::OocAccelStorageMode::disk;
            } else if (mode == "memory") {
                ooc_accel_options.storage_mode =
                    psycles::render::OocAccelStorageMode::memory;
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
            if (!ts || !psycles::render::valid_virtual_texture_tile_size(*ts)) {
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
                    psycles::render::VirtualTexturePrepackMode::off;
            } else if (mode == "memory") {
                vt_options.prepack_mode =
                    psycles::render::VirtualTexturePrepackMode::memory;
            } else if (mode == "disk") {
                vt_options.prepack_mode =
                    psycles::render::VirtualTexturePrepackMode::disk;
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
                    psycles::render::VirtualTextureCopyQueueMode::off;
            } else if (mode == "direct") {
                vt_options.copy_queue_mode =
                    psycles::render::VirtualTextureCopyQueueMode::direct;
            } else if (mode == "staged") {
                vt_options.copy_queue_mode =
                    psycles::render::VirtualTextureCopyQueueMode::staged;
            } else if (mode == "staged_shader") {
                vt_options.copy_queue_mode =
                    psycles::render::VirtualTextureCopyQueueMode::staged_shader;
            } else {
                std::cerr << "error: --vt-copy-queue must be off, direct, staged, or staged_shader\n";
                return EXIT_FAILURE;
            }
            continue;
        }
        if (arg == "--no-vt-copy-queue") {
            vt_options.copy_queue_mode =
                psycles::render::VirtualTextureCopyQueueMode::off;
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
                    psycles::render::VirtualTextureCompressionMode::off;
            } else if (mode == "auto" || mode == "auto_hq") {
                vt_options.compression_mode =
                    psycles::render::VirtualTextureCompressionMode::auto_hq;
            } else if (mode == "auto_compact") {
                vt_options.compression_mode =
                    psycles::render::VirtualTextureCompressionMode::auto_compact;
            } else if (mode == "bc7") {
                vt_options.compression_mode =
                    psycles::render::VirtualTextureCompressionMode::bc7;
            } else if (mode == "bc3") {
                vt_options.compression_mode =
                    psycles::render::VirtualTextureCompressionMode::bc3;
            } else if (mode == "bc1") {
                vt_options.compression_mode =
                    psycles::render::VirtualTextureCompressionMode::bc1;
            } else {
                std::cerr << "error: --vt-compression must be off, auto, auto_compact, bc7, bc3, or bc1\n";
                return EXIT_FAILURE;
            }
            continue;
        }
        if (arg == "--no-vt-compression") {
            vt_options.compression_mode =
                psycles::render::VirtualTextureCompressionMode::off;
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
                    psycles::render::VirtualTextureCompressionQuality::fast;
            } else if (qual == "balanced" || qual == "medium") {
                vt_options.compression_quality =
                    psycles::render::VirtualTextureCompressionQuality::balanced;
            } else if (qual == "high" || qual == "hq" || qual == "slow") {
                vt_options.compression_quality =
                    psycles::render::VirtualTextureCompressionQuality::high;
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
                    psycles::render::VirtualTextureDStorageMode::off;
            } else if (mode == "staging" || mode == "stage" || mode == "1") {
                vt_options.dstorage_mode =
                    psycles::render::VirtualTextureDStorageMode::staging;
            } else if (mode == "direct_atlas" || mode == "direct-atlas" ||
                       mode == "direct" || mode == "2") {
                vt_options.dstorage_mode =
                    psycles::render::VirtualTextureDStorageMode::direct_atlas;
            } else if (mode == "auto" || mode == "auto_select" ||
                       mode == "auto-select" || mode == "3") {
                vt_options.dstorage_mode =
                    psycles::render::VirtualTextureDStorageMode::auto_select;
            } else {
                std::cerr << "error: --vt-dstorage must be off, staging, direct_atlas, or auto\n";
                return EXIT_FAILURE;
            }
            continue;
        }
        if (arg == "--no-vt-dstorage") {
            vt_options.dstorage_mode =
                psycles::render::VirtualTextureDStorageMode::off;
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
            psycles::render::TextureMipMode parsed_mode{};
            if (mode == "mip0") {
                parsed_mode =
                    psycles::render::TextureMipMode::mip0;
            } else if (mode == "isotropic") {
                parsed_mode =
                    psycles::render::TextureMipMode::isotropic;
            } else if (mode == "anisotropic" || mode == "aniso") {
                parsed_mode =
                    psycles::render::TextureMipMode::anisotropic;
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
            if (model.empty()) {
                std::cerr << "error: --spectrum requires a non-empty value\n";
                return EXIT_FAILURE;
            }
            spectrum_override = psycles::scene::SpectrumConfig{
                .plugin_name = std::string{model}};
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
            if (model.empty()) {
                std::cerr << "error: --sampler requires a non-empty value\n";
                return EXIT_FAILURE;
            }
            sampler_override = psycles::scene::SamplerConfig{.plugin_name = std::string{model}};
            continue;
        }
        if (arg == "--nrc-cache") {
            if (!integrator_override) { integrator_override.emplace(); }
            integrator_override->use_nrc = true;
            continue;
        }
        if (arg.starts_with("--integrator")) {
            std::string_view model;
            if (arg == "--integrator") {
                if (i + 1 >= argc) {
                    std::cerr << "error: --integrator requires a value "
                                 "(path|direct_lighting|debug_albedo|debug_normal|debug_ao|sppm|bdpt|pssmlt|mmlt|veach_mlt|gdpt|restir_pt|nrc|<custom>)\n";
                    return EXIT_FAILURE;
                }
                model = argv[++i];
            } else if (arg.starts_with("--integrator=")) {
                model = arg.substr(13u);
            } else {
                std::cerr << "error: unknown option " << arg << '\n';
                return EXIT_FAILURE;
            }
            psycles::scene::IntegratorConfig cfg{};
            if (model.empty()) {
                std::cerr << "error: --integrator requires a non-empty value\n";
                return EXIT_FAILURE;
            }
            cfg.plugin_name = model;
            cfg.use_nrc = integrator_override && integrator_override->use_nrc;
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
            if (mode.empty()) {
                std::cerr << "error: --caustics requires a solver name or none\n";
                return EXIT_FAILURE;
            }
            caustics_override = mode == "none" ? std::string{} : std::string{mode};
            continue;
        }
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
