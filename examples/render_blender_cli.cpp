#include "render_blender_cli.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

namespace blender_render {
namespace {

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

} // namespace

int Command::parse(int argc, char **argv) {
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
    return EXIT_SUCCESS;
}

} // namespace blender_render
