#include "render_usd_cli.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <utility>

namespace usd_render {

void print_usage(const char *argv0) {
    std::cout
        << "Usage: " << argv0 << " --usd <file.usd|usda|usdc> [options]\n"
        << "  --backend <vk|dx|hip|fallback|simd>   (default: vk)\n"
        << psycles::examples::device_help
        << "  --scheduler <wavefront-staged|megakernel|...>\n"
        << "  --camera <name_or_path>\n"
        << "  --camera-fit <horizontal|fit>  Match width (default) or retain the entire USD camera gate\n"
        << "  --camera-model <standard|authored>  Use authored lens or distortion (default standard)\n"
        << "  --frame <time-code>                   (default: authored default or earliest)\n"
        << "  --frame-range <start:end[:step]|auto[:step]>  Render sequence in one loaded scene\n"
        << "  --anim-out-dir <dir>                  Output directory for --frame-range frames\n"
        << "  --anim-save-exr                       Also save frame_XXXX.exr in --anim-out-dir\n"
        << "  --exr-color-space <linear|srgb|acescg>  Untagged EXR color maps (default: linear)\n"
        << "  --disable-depth-of-field --enable-depth-of-field --multiply-baked-occlusion --strict\n"
        << "  --material-purpose <all|preview|full>  (default: all)\n"
        << "  --openpbr-thin-scatter <multi|single|cycles>  Thin dielectric energy (default multi)\n"
        << "  --light-camera-default <visible|hidden>  Unmarked finite analytic lights (default: visible)\n"
        << "  --next-camera <name_or_path> <new_output_dir> (repeatable, reuses the compiled scene)\n"
        << "  --element <name[,name...]>\n"
        << "  --width <px> --height <px>            (default: 1024x429)\n"
        << "  --crop <x,y,w,h>\n"
        << "  --spp <n> --seed <n> --max-bounces <n>\n"
        << "  --progress-spp <n>       Report cumulative progress every n samples\n"
        << "  --checkpoint             Write partial EXRs under sppN/ next to --out-exr\n"
        << "  --volume-bounces <n> --filter-glossy <f> --sample-clamp-indirect <f>\n"
        << "  --spectral-mode <none|hero4|xyz3>    (default: none)\n"
        << "  --no-reflective-caustics --no-refractive-caustics\n"
        << "  --texture-limit <px>                  (default: 2048, 0=unlimited)\n"
        << "  --vt-budget-mb <auto|n> --ooc-budget-mb <n> --ooc-storage <auto|disk|memory> --ooc-disk-dir <dir>\n"
        << "  --vt-compression <off|bc7|bc>  bc7 compresses bytes, bc also packs native EXR pages on demand. Ptex stays exact.\n"
        << "  --vt-pack <file>           Cache regular and native EXR pages in <file> and immutable .part-N files\n"
        << "  --vt-exr-ram-mb <n> --vt-exr-pack <file> --vt-exr-pack-mb <n>\n"
        << "  --vt-exr-warm <exact-pack>    Pre-transcode observed pages before sampling\n"
        << "  --vt-exr-bc <range-catalog>   Opt into lossy BC for range-checked native EXRs\n"
        << "  --vt-host-cache-mb <auto|n>  Decoded host cache including native EXR pages (0 preloads regular images)\n"
        << "  --vt-copy-queue <off|direct|staged|staged_shader>  Upload queue mode (default off)\n"
        << "  --lossless-pi-partition --pi-partition-threshold <n> --pi-partition-max-cells <n> --pi-partition-max-insts-per-cell <n> --pi-partition-page-records <n> --pi-partition-slots <n>\n"
        << "  --load-only  Import and report geometry before device creation\n"
        << "  --reconcile-json <path> --verify-reconcile <path>\n"
        << "  --wavefront-frame-capacity <auto|n>\n"
        << "  --mip-mode <mip0|isotropic|anisotropic> --ptex-max-aniso <n> --legacy-ptex-lod\n"
        << "  --texture-footprint <pixel|sample>  Camera differentials for mip filtering (default: pixel)\n"
        << "  --secondary-footprint <cone|projected>  Texture filtering after scattering (default: cone)\n"
        << "  --film-tile auto|off|WIDTHxHEIGHT\n"
        << "  --vt-tile-size <n> --vt-preflight --dump-lod-dir <dir>\n"
        << "  --pixel-filter <blackman-harris|box|center>  Default Blackman-Harris 1.5, box spans one pixel\n"
        << "  --gaussian-filter <radius> <sigma>   Edge-subtracted Gaussian in pixels\n"
        << "  --sampler <tabulated_sobol|sobol_burley|pmj02bn|independent>\n"
        << "  --box-filter  Legacy alias for --pixel-filter center\n"
        << "  --albedo-only --raw-ptex-only\n"
        << "  --verify-ptex-parity <dir>\n"
        << "  --include-pi --include-curves --include-volumes --enable-ptex\n"
        << "  --volume-grid-max-dim <n>    VDB resolution limit (default: 512, 0: native axis-aligned grid)\n"
        << "  --curve-uv-pair <u-primvar> <v-primvar>  Use scalar attributes only for missing curve st\n"
        << "  --curves-elements <csv> --instancers-elements <csv>\n"
        << "  --pi-cull-frustum-margin-deg <deg> (APPROX PointInstancer frustum culling)\n"
        << "  --no-pi-spatial-batch --pi-bake-max-tris <n> --pi-patch-target-tris <n> --pi-nested-bake-max-tris <n> --pi-nested-fit-budget --pi-max-instances-per-pi <n>\n"
        << "  --subdiv-offscreen <auto|adaptive>    outside the full gate (default: auto)\n"
        << "  --subdiv-level <auto|adaptive|0|1|2|3> --subdiv-pixel-error <px> --flat-cage\n"
        << "  --enable-displacement | --no-displacement\n"
        << "  --debug-material-match <prim-or-material-substring> --debug-material-color <r,g,b> --inspect-prims\n"
        << "  --no-merge [--share-identical-meshes | --no-share-identical-meshes]\n"
        << "  --no-payloads --no-light-tree\n"
        << "  --exposure <stops> --tonemap --no-tonemap (default: plain linear->sRGB)\n"
        << "  --no-shadow-elements <csv> --caustics-casters <csv> --caustics-receivers <csv|all>\n"
        << "  --caustics-lights <csv|all> --caustics-method <mnee|sms|sppm> --disable-lights <csv>\n"
        << "  --sppm-photons <per-iteration> --sppm-radius <world units> --sppm-stats --sppm-pass\n"
        << "  --sppm-ris-candidates <0=auto|1..128> --sppm-guiding | --no-sppm-guiding (default: on)\n"
        << "  --nee-ris-candidates <0=auto|1..64> --nee-ris-adaptive | --no-nee-ris-adaptive (default: on)\n"
        << "  --sppm-volume [--sppm-volume-radius <world units>] [--sppm-volume-pass]\n"
        << "  --photon-only-lights <csv>   Exact analytic light names or USD paths, excluded from ordinary lighting\n"
        << "  --dump-material <substr> --save-light-aovs\n"
        << "  --out-exr <path> --out-png <path> --out-aces-png <path> --out-ppm <path>\n"
        << "  --nrc-cache               Attach an online RGB radiance cache to cycles_path\n"
        << "  --depth-pass                   Include camera Z in the linear EXR\n"
        << "  --save-aovs-dir <dir>\n";
}

[[nodiscard]] bool parse_cli(int argc, char **argv, CliArgs &args) {
    using Parse = psycles::examples::RenderDeviceOptions::Parse;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a{argv[i]};
        const auto device_arg = args.devices.parse(i, argc, argv);
        if (device_arg == Parse::invalid) return false;
        if (device_arg == Parse::handled) continue;
        auto next_val = [&](std::string_view flag) -> std::optional<std::string> {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << '\n';
                return std::nullopt;
            }
            return std::string{argv[++i]};
        };
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (a == "--usd") {
            const auto v = next_val(a);
            if (!v) return false;
            args.usd_path = *v;
        } else if (a == "--scheduler") {
            const auto v = next_val(a);
            if (!v) return false;
            args.scheduler = *v;
        } else if (a == "--camera") {
            const auto v = next_val(a);
            if (!v) return false;
            args.camera = *v;
        } else if (a == "--camera-fit") {
            const auto v = next_val(a);
            if (!v || (*v != "horizontal" && *v != "fit")) {
                std::cerr << "Expected horizontal or fit for --camera-fit\n";
                return false;
            }
            args.fit_camera_window = *v == "fit";
        } else if (a == "--camera-model") {
            const auto v = next_val(a);
            if (!v || (*v != "standard" && *v != "authored")) {
                std::cerr << "Expected standard or authored for --camera-model\n";
                return false;
            }
            args.use_authored_camera_model = *v == "authored";
        } else if (a == "--frame") {
            const auto v = next_val(a);
            if (!v || v->empty()) return false;
            char *end = nullptr;
            const auto frame = std::strtod(v->c_str(), &end);
            if (end != v->c_str() + v->size() || !std::isfinite(frame)) {
                std::cerr << "Invalid USD frame " << *v << '\n';
                return false;
            }
            args.time_code = frame;
        } else if (a == "--frame-range") {
            const auto v = next_val(a);
            if (!v || v->empty()) return false;
            args.frame_range = *v;
        } else if (a == "--anim-out-dir") {
            const auto v = next_val(a);
            if (!v || v->empty()) return false;
            args.anim_out_dir = *v;
        } else if (a == "--anim-save-exr") {
            args.anim_save_exr = true;
        } else if (a == "--disable-depth-of-field") {
            args.enable_depth_of_field = false;
            args.explicit_depth_of_field = true;
        } else if (a == "--enable-depth-of-field") {
            args.enable_depth_of_field = true;
            args.explicit_depth_of_field = true;
        } else if (a == "--strict") {
            args.strict = true;
        } else if (a == "--multiply-baked-occlusion") {
            args.multiply_baked_occlusion = true;
        } else if (a == "--exr-color-space") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "linear") args.exr_color_space = ImageColorSpace::linear;
            else if (*v == "srgb") args.exr_color_space = ImageColorSpace::srgb;
            else if (*v == "acescg") args.exr_color_space = ImageColorSpace::acescg;
            else {
                std::cerr << "Expected linear, srgb or acescg for --exr-color-space\n";
                return false;
            }
        } else if (a == "--openpbr-thin-scatter") {
            using Mode = psycles::compiler::OpenPbrThinScattering;
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "multi") args.open_pbr_thin_scattering = Mode::multi;
            else if (*v == "single") args.open_pbr_thin_scattering = Mode::single;
            else if (*v == "cycles") args.open_pbr_thin_scattering = Mode::cycles;
            else {
                std::cerr << "Expected multi, single or cycles for --openpbr-thin-scatter\n";
                return false;
            }
        } else if (a == "--material-purpose") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "all") args.material_purpose = UsdMaterialPurpose::all;
            else if (*v == "preview") args.material_purpose = UsdMaterialPurpose::preview;
            else if (*v == "full") args.material_purpose = UsdMaterialPurpose::full;
            else {
                std::cerr << "Expected all, preview or full for --material-purpose\n";
                return false;
            }
        } else if (a == "--light-camera-default") {
            const auto v = next_val(a);
            if (!v || (*v != "visible" && *v != "hidden")) {
                std::cerr << "Expected visible or hidden for --light-camera-default\n";
                return false;
            }
            args.default_light_camera_visibility = *v == "visible";
        } else if (a == "--next-camera") {
            const auto name = next_val(a);
            const auto directory = next_val(a);
            if (!name || !directory || name->empty() || directory->empty() ||
                name->starts_with("--") || directory->starts_with("--")) return false;
            args.additional_views.push_back({*name, *directory});
        } else if (a == "--element") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.element.empty()) args.element.push_back(',');
            args.element.append(*v);
        } else if (a == "--width") {
            const auto v = next_val(a);
            if (!v) return false;
            args.width = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--height") {
            const auto v = next_val(a);
            if (!v) return false;
            args.height = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--spp") {
            const auto v = next_val(a);
            if (!v) return false;
            args.spp = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--progress-spp") {
            const auto v = next_val(a);
            if (!v) return false;
            const auto count = std::stoull(*v);
            if (count == 0u || count > UINT32_MAX) return false;
            args.progress_spp = static_cast<std::uint32_t>(count);
        } else if (a == "--checkpoint") {
            args.checkpoint = true;
        } else if (a == "--seed") {
            const auto v = next_val(a);
            if (!v) return false;
            args.seed = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--max-bounces") {
            const auto v = next_val(a);
            if (!v) return false;
            args.max_bounces = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--diffuse-bounces") {
            const auto v = next_val(a);
            if (!v) return false;
            args.diffuse_bounces = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--glossy-bounces") {
            const auto v = next_val(a);
            if (!v) return false;
            args.glossy_bounces = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--transmission-bounces") {
            const auto v = next_val(a);
            if (!v) return false;
            args.transmission_bounces = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--transparent-bounces") {
            const auto v = next_val(a);
            if (!v) return false;
            args.transparent_bounces = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--volume-bounces") {
            const auto v = next_val(a);
            if (!v) return false;
            args.volume_bounces = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--filter-glossy") {
            const auto v = next_val(a);
            if (!v) return false;
            args.filter_glossy = std::stof(*v);
        } else if (a == "--sample-clamp-indirect") {
            const auto v = next_val(a);
            if (!v) return false;
            args.sample_clamp_indirect = std::stof(*v);
        } else if (a == "--spectral-mode" || a.starts_with("--spectral-mode=")) {
            const auto mode = a == "--spectral-mode" ? next_val(a) :
                std::optional<std::string>{a.substr(std::string_view{"--spectral-mode="}.size())};
            if (!mode) return false;
            if (*mode == "none") args.spectral_mode = SpectralMode::none;
            else if (*mode == "hero4") args.spectral_mode = SpectralMode::hero4;
            else if (*mode == "xyz3") args.spectral_mode = SpectralMode::xyz3;
            else {
                std::cerr << "ERROR: --spectral-mode must be none, hero4 or xyz3\n";
                return false;
            }
        } else if (a == "--no-reflective-caustics") {
            args.reflective_caustics = false;
        } else if (a == "--no-refractive-caustics") {
            args.refractive_caustics = false;
        } else if (a == "--texture-limit") {
            const auto v = next_val(a);
            if (!v) return false;
            args.texture_limit = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--vt-budget-mb") {
            const auto v = next_val(a);
            if (!v) return false;
            args.vt_auto = *v == "auto";
            args.vt_budget_mb = args.vt_auto ? 0ull : std::stoull(*v);
            if (args.vt_budget_mb > (UINT64_MAX >> 20u)) {
                std::cerr << "Invalid --vt-budget-mb\n";
                return false;
            }
        } else if (a == "--vt-copy-queue") {
            const auto v = next_val(a);
            if (!v) return false;
            using Mode = LuisaVirtualTextureCopyQueueMode;
            bool found = false;
            for (auto mode : {Mode::off, Mode::direct, Mode::staged, Mode::staged_shader}) {
                if (*v == luisa_virtual_texture_copy_queue_mode_name(mode)) {
                    args.vt_copy_queue = mode;
                    found = true;
                    break;
                }
            }
            if (!found) {
                std::cerr << "Invalid --vt-copy-queue (expected off|direct|staged|staged_shader)\n";
                return false;
            }
        } else if (a == "--vt-compression") {
            const auto v = next_val(a);
            if (!v) return false;
            args.vt_adaptive_bc = *v == "bc";
            if (*v == "off") args.vt_compression = LuisaVirtualTextureCompressionMode::off;
            else if (*v == "bc7" || args.vt_adaptive_bc) args.vt_compression = LuisaVirtualTextureCompressionMode::bc7;
            else {
                std::cerr << "Invalid --vt-compression (expected off|bc7|bc)\n";
                return false;
            }
        } else if (a == "--vt-exr-ram-mb" || a == "--vt-exr-pack-mb" || a == "--vt-host-cache-mb") {
            const auto v = next_val(a);
            if (!v) return false;
            if (a == "--vt-host-cache-mb" && *v == "auto") {
                args.vt_host_bytes = LuisaVirtualTextureCacheOptions::automatic_host_budget;
                continue;
            }
            std::uint64_t mb{};
            const auto *end = v->data() + v->size();
            const auto [ptr, ec] = std::from_chars(v->data(), end, mb);
            if (ec != std::errc{} || ptr != end || mb > (UINT64_MAX >> 20u)) {
                std::cerr << "Expected nonnegative MiB for " << a << "\n";
                return false;
            }
            if (a == "--vt-host-cache-mb") args.vt_host_bytes = mb << 20u;
            else if (a == "--vt-exr-ram-mb") args.vt_native_bytes = mb << 20u;
            else args.vt_pack_bytes = mb << 20u;
        } else if (a == "--vt-exr-warm") {
            const auto v = next_val(a);
            if (!v || v->empty()) return false;
            args.vt_warm_file = *v;
        } else if (a == "--vt-pack" || a == "--vt-exr-pack" || a == "--vt-exr-bc") {
            const auto v = next_val(a);
            if (!v || v->empty()) return false;
            if (a == "--vt-exr-bc") {
                args.vt_bc_catalog = *v;
            } else {
                args.vt_pack_regular = a == "--vt-pack";
                args.vt_native_file = *v;
            }
        } else if (a == "--film-tile") {
            const auto v = next_val(a);
            if (!v) return false;
            args.film_tile = *v;
        } else if (a == "--vt-tile-size") {
            const auto v = next_val(a);
            if (!v) return false;
            args.vt_tile_size = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--texture-footprint") {
            const auto v = next_val(a);
            if (!v || (*v != "pixel" && *v != "sample")) {
                std::cerr << "Expected pixel or sample for --texture-footprint\n";
                return false;
            }
            args.sample_scaled_differentials = *v == "sample";
        } else if (a == "--secondary-footprint") {
            const auto v = next_val(a);
            if (!v || (*v != "cone" && *v != "projected")) {
                std::cerr << "Expected cone or projected for --secondary-footprint\n";
                return false;
            }
            args.secondary_footprint = *v == "projected" ? SecondaryFootprint::projected
                                                          : SecondaryFootprint::ray_cone;
        } else if (a == "--mip-mode") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "mip0") {
                args.mip_mode = LuisaTextureMipMode::mip0;
            } else if (*v == "isotropic") {
                args.mip_mode = LuisaTextureMipMode::isotropic;
            } else if (*v == "anisotropic" || *v == "aniso") {
                args.mip_mode = LuisaTextureMipMode::anisotropic;
            } else {
                std::cerr << "Invalid --mip-mode (expected mip0|isotropic|anisotropic): "
                          << *v << '\n';
                return false;
            }
        } else if (a == "--ptex-max-aniso") {
            const auto v = next_val(a);
            if (!v) return false;
            args.ptex_max_aniso = std::max(1u, static_cast<std::uint32_t>(std::stoul(*v)));
        } else if (a == "--legacy-ptex-lod") {
            args.legacy_ptex_lod = true;
        } else if (a == "--dump-lod-dir") {
            const auto v = next_val(a);
            if (!v) return false;
            args.dump_lod_dir = *v;
        } else if (a == "--vt-preflight") {
            args.vt_preflight = true;
        } else if (a == "--sampler") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "tabulated_sobol") args.sampler = SamplerKind::tabulated_sobol;
            else if (*v == "sobol_burley") args.sampler = SamplerKind::sobol_burley;
            else if (*v == "pmj02bn") args.sampler = SamplerKind::pmj02bn;
            else if (*v == "independent") args.sampler = SamplerKind::independent;
            else {
                std::cerr << "Unknown sampler " << *v << '\n';
                return false;
            }
        } else if (a == "--gaussian-filter") {
            const auto read_positive = [&](float &x) {
                const auto v = next_val(a);
                if (!v) return false;
                const auto *end = v->data() + v->size();
                const auto [ptr, ec] = std::from_chars(v->data(), end, x);
                return ec == std::errc{} && ptr == end && std::isfinite(x) && x > 0.f;
            };
            if (!read_positive(args.filter_width) || !read_positive(args.filter_sigma)) {
                std::cerr << "--gaussian-filter requires positive finite radius and sigma\n";
                return false;
            }
            args.pixel_filter = PixelFilter::edge_subtracted_gaussian;
        } else if (a == "--box-filter" || a == "--pixel-filter") {
            // Keep the old near-point filter for deterministic center-ray diagnostics.
            const auto v = a == "--box-filter" ? std::optional<std::string>{"center"} : next_val(a);
            if (!v) return false;
            if (*v == "center" || *v == "box") {
                args.pixel_filter = PixelFilter::box;
                args.filter_width = *v == "center" ? 1.0e-5f : 1.0f;
            } else if (*v == "blackman-harris") {
                args.pixel_filter = PixelFilter::blackman_harris;
                args.filter_width = 1.5f;
            } else {
                std::cerr << "Expected blackman-harris, box or center for --pixel-filter\n";
                return false;
            }
        } else if (a == "--albedo-only") {
            args.albedo_only = true;
        } else if (a == "--raw-ptex-only") {
            args.raw_ptex_only = true;
        } else if (a == "--verify-ptex-parity") {
            const auto v = next_val(a);
            if (!v) return false;
            args.verify_ptex_parity_dir = *v;
        } else if (a == "--ooc-budget-mb") {
            const auto v = next_val(a);
            if (!v) return false;
            args.ooc_budget_mb = std::stoull(*v);
        } else if (a == "--ooc-storage") {
            const auto v = next_val(a);
            if (!v) return false;
            args.ooc_storage = *v;
        } else if (a == "--ooc-disk-dir") {
            const auto v = next_val(a);
            if (!v) return false;
            args.ooc_disk_dir = *v;
        } else if (a == "--wavefront-frame-capacity") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "auto") {
                args.wavefront_frame_capacity = 0u;
                continue;
            }
            const auto cap = std::stoull(*v);
            if (cap == 0u || cap > std::numeric_limits<std::uint32_t>::max()) {
                std::cerr << "Invalid --wavefront-frame-capacity: " << *v << '\n';
                return false;
            }
            args.wavefront_frame_capacity =
                std::max<std::uint32_t>(4096u, static_cast<std::uint32_t>(cap));
        } else if (a == "--include-pi") {
            args.include_pi = true;
        } else if (a == "--include-curves") {
            args.include_curves = true;
        } else if (a == "--curve-uv-pair") {
            const auto u = next_val(a);
            const auto v = next_val(a);
            if (!u || !v || u->empty() || v->empty() ||
                u->starts_with("--") || v->starts_with("--")) {
                std::cerr << "Expected two primvar names for --curve-uv-pair\n";
                return false;
            }
            args.curve_uv_pair = UsdCurveUvPair{*u, *v};
        } else if (a == "--include-volumes") {
            args.include_volumes = true;
        } else if (a == "--volume-grid-max-dim") {
            const auto v = next_val(a);
            if (!v || v->empty() || v->find_first_not_of("0123456789") != std::string::npos) return false;
            const auto dim = std::stoull(*v);
            if (dim > UINT32_MAX || (dim != 0u && dim < 8u)) return false;
            args.volume_grid_max_dim = static_cast<std::uint32_t>(dim);
        } else if (a == "--enable-ptex") {
            args.enable_ptex = true;
        } else if (a == "--enable-displacement" || a == "--no-displacement") {
            args.enable_displacement = a == "--enable-displacement";
            args.explicit_displacement = true;
        } else if (a == "--subdiv-level") {
            args.explicit_subdivision = true;
            const auto v = next_val(a);
            if (!v) return false;
            args.adaptive_subdivision = *v == "adaptive";
            args.subdiv_level = (*v == "auto" || args.adaptive_subdivision) ? -1 : std::stoi(*v);
        } else if (a == "--subdiv-offscreen") {
            const auto v = next_val(a);
            if (!v || (*v != "adaptive" && *v != "auto")) {
                std::cerr << "Expected auto or adaptive for --subdiv-offscreen\n";
                return false;
            }
            args.adaptive_offscreen = *v == "adaptive";
        } else if (a == "--subdiv-pixel-error") {
            const auto v = next_val(a);
            if (!v) return false;
            args.subdivision_pixel_error = std::stof(*v);
            if (!(std::isfinite(args.subdivision_pixel_error) && args.subdivision_pixel_error > 0.f)) {
                std::cerr << "Expected a finite positive --subdiv-pixel-error\n";
                return false;
            }
        } else if (a == "--flat-cage") {
            args.flat_cage = true;
        } else if (a == "--curves-elements") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.curves_elements.empty()) args.curves_elements.push_back(',');
            args.curves_elements.append(*v);
        } else if (a == "--instancers-elements") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.instancers_elements.empty()) args.instancers_elements.push_back(',');
            args.instancers_elements.append(*v);
        } else if (a == "--pi-cull-frustum-margin-deg") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_cull_frustum_margin_deg = std::stof(*v);
        } else if (a == "--no-pi-spatial-batch") {
            args.pi_spatial_batch = false;
        } else if (a == "--pi-bake-max-tris") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_bake_max_tris_per_pi = std::stoull(*v);
        } else if (a == "--pi-patch-target-tris") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_patch_target_tris = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--pi-nested-bake-max-tris") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_nested_proto_bake_max_tris = std::stoull(*v);
        } else if (a == "--pi-nested-fit-budget") {
            args.pi_nested_fit_budget = true;
        } else if (a == "--pi-max-instances-per-pi") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_max_instances_per_pi = std::stoull(*v);
        } else if (a == "--lossless-pi-partition") {
            args.lossless_pi_partition = true;
        } else if (a == "--pi-partition-threshold") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_partition_threshold = std::stoull(*v);
        } else if (a == "--pi-partition-max-cells") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_partition_max_cells = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--pi-partition-max-insts-per-cell") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_partition_max_insts_per_cell = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--pi-partition-page-records") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_partition_page_records = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--pi-partition-slots") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_partition_slots = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--reconcile-json") {
            const auto v = next_val(a);
            if (!v) return false;
            args.reconcile_json = *v;
        } else if (a == "--verify-reconcile") {
            const auto v = next_val(a);
            if (!v) return false;
            args.verify_reconcile_json = *v;
        } else if (a == "--load-only") {
            args.load_only = true;
        } else if (a == "--inspect-prims") {
            args.inspect_prims = true;
        } else if (a == "--inspect-ptex") {
            const auto v = next_val(a);
            if (!v) return false;
            args.inspect_ptex_path = *v;
        } else if (a == "--debug-material-match") {
            const auto v = next_val(a);
            if (!v) return false;
            args.debug_material_match = *v;
        } else if (a == "--debug-material-color" || a == "--debug-foliage-color") {
            const auto v = next_val(a);
            if (!v) return false;
            std::array<float, 3u> rgb{};
            std::istringstream iss{*v};
            std::string tok;
            std::size_t idx = 0u;
            while (std::getline(iss, tok, ',') && idx < 3u) {
                rgb[idx++] = std::stof(tok);
            }
            if (idx != 3u) {
                std::cerr << "Invalid " << a << " (expected r,g,b): " << *v << '\n';
                return false;
            }
            args.debug_material_color = Vec3f{rgb[0], rgb[1], rgb[2]};
        } else if (a == "--crop") {
            const auto v = next_val(a);
            if (!v) return false;
            std::array<std::uint32_t, 4u> rect{};
            std::istringstream iss{*v};
            std::string tok;
            std::size_t idx = 0u;
            while (std::getline(iss, tok, ',') && idx < 4u) {
                rect[idx++] = static_cast<std::uint32_t>(std::stoul(tok));
            }
            if (idx != 4u || rect[2] == 0u || rect[3] == 0u) {
                std::cerr << "Invalid --crop (expected x,y,w,h with w,h>0): " << *v << '\n';
                return false;
            }
            args.crop = CropRect{.x = rect[0], .y = rect[1], .w = rect[2], .h = rect[3]};
        } else if (a == "--depth-pass") {
            args.depth_pass = true;
        } else if (a == "--save-aovs-dir") {
            const auto v = next_val(a);
            if (!v) return false;
            args.save_aovs_dir = *v;
        } else if (a == "--save-light-aovs") {
            args.save_light_aovs = true;
        } else if (a == "--dump-material") {
            const auto v = next_val(a);
            if (!v) return false;
            args.dump_material = *v;
        } else if (a == "--no-shadow-elements") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.no_shadow_elements.empty()) args.no_shadow_elements.push_back(',');
            args.no_shadow_elements.append(*v);
        } else if (a == "--caustics-casters") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.caustics_casters.empty()) args.caustics_casters.push_back(',');
            args.caustics_casters.append(*v);
        } else if (a == "--caustics-receivers") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.caustics_receivers.empty()) args.caustics_receivers.push_back(',');
            args.caustics_receivers.append(*v);
        } else if (a == "--caustics-lights") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.caustics_lights.empty()) args.caustics_lights.push_back(',');
            args.caustics_lights.append(*v);
        } else if (a == "--photon-only-lights") {
            const auto v = next_val(a);
            if (!v || v->empty()) return false;
            if (!args.photon_only_lights.empty()) args.photon_only_lights.push_back(',');
            args.photon_only_lights.append(*v);
        } else if (a == "--caustics-method") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "mnee") {
                args.caustics_method = CausticsMethod::mnee;
            } else if (*v == "sms") {
                args.caustics_method = CausticsMethod::sms;
            } else if (*v == "sppm") {
                args.caustics_method = CausticsMethod::sppm;
            } else {
                std::cerr << "Invalid --caustics-method (expected mnee|sms|sppm): " << *v << '\n';
                return false;
            }
        } else if (a == "--integrator") {
            const auto v = next_val(a);
            if (!v || v->empty()) return false;
            auto &cfg = args.integrator_config;
            cfg.plugin_name.clear();
            if (*v == "cycles_path" || *v == "path") {
                cfg.kind = IntegratorKind::cycles_path;
            } else if (*v == "direct_lighting" || *v == "direct") {
                cfg.kind = IntegratorKind::direct_lighting;
            } else if (*v == "debug_albedo" || *v == "albedo") {
                cfg.kind = IntegratorKind::debug_albedo;
            } else if (*v == "debug_normal" || *v == "normal") {
                cfg.kind = IntegratorKind::debug_normal;
            } else if (*v == "debug_ao" || *v == "ao") {
                cfg.kind = IntegratorKind::debug_ao;
            } else if (*v == "bdpt") {
                cfg.kind = IntegratorKind::bdpt;
            } else if (*v == "pssmlt") {
                cfg.kind = IntegratorKind::pssmlt;
            } else if (*v == "mmlt") {
                cfg.kind = IntegratorKind::mmlt;
            } else if (*v == "veach_mlt" || *v == "veach") {
                cfg.kind = IntegratorKind::veach_mlt;
            } else if (*v == "gdpt" || *v == "gradient_domain") {
                cfg.kind = IntegratorKind::gdpt;
            } else if (*v == "restir_pt" || *v == "restir") {
                cfg.kind = IntegratorKind::restir_pt;
            } else if (*v == "nrc" || *v == "neural_radiance_cache") {
                cfg.kind = IntegratorKind::nrc;
            } else {
                cfg.kind = IntegratorKind::custom;
                cfg.plugin_name = std::string{*v};
            }
        } else if (a == "--nrc-cache") {
            args.integrator_config.use_nrc = true;
        } else if (a == "--nrc-lr") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.nrc_learning_rate = std::max(1.0e-5f, std::stof(std::string{*v}));
        } else if (a == "--nrc-ema") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.nrc_ema_decay = std::clamp(std::stof(std::string{*v}), 0.0f, 0.9999f);
        } else if (a == "--nrc-area-spread") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.nrc_area_spread_threshold = std::max(0.0f, std::stof(std::string{*v}));
        } else if (a == "--nrc-batch-size") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &dst = args.integrator_config.nrc_train_batch_size;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, dst);
            if (parsed.ec != std::errc{} || parsed.ptr != end || dst == 0u) return false;
        } else if (a == "--nrc-train-steps") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &dst = args.integrator_config.nrc_train_steps_per_pass;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, dst);
            if (parsed.ec != std::errc{} || parsed.ptr != end) return false;
        } else if (a == "--nrc-warmup-steps") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &dst = args.integrator_config.nrc_warmup_steps;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, dst);
            if (parsed.ec != std::errc{} || parsed.ptr != end) return false;
        } else if (a == "--nrc-hash-log2") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &dst = args.integrator_config.nrc_hash_table_log2;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, dst);
            if (parsed.ec != std::errc{} || parsed.ptr != end) return false;
            dst = std::clamp(dst, 10u, 18u);
        } else if (a == "--nrc-self-training") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.nrc_self_training = (*v == "1" || *v == "true" || *v == "on");
        } else if (a == "--nrc-persist") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.nrc_persist_weights = (*v == "1" || *v == "true" || *v == "on");
        } else if (a == "--nrc-mode") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "nrc" || *v == "standard") {
                args.integrator_config.nrc_mode = 0u;
            } else if (*v == "cache" || *v == "cache_vis") {
                args.integrator_config.nrc_mode = 1u;
            } else if (*v == "path" || *v == "path_only") {
                args.integrator_config.nrc_mode = 2u;
            } else {
                std::cerr << "Invalid --nrc-mode (expected nrc|cache_vis|path_only): " << *v << '\n';
                return false;
            }
        } else if (a == "--restir-spatial-rounds") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &dst = args.integrator_config.restir_spatial_rounds;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, dst);
            if (parsed.ec != std::errc{} || parsed.ptr != end) return false;
        } else if (a == "--restir-spatial-neighbors") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &dst = args.integrator_config.restir_spatial_neighbors;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, dst);
            if (parsed.ec != std::errc{} || parsed.ptr != end || dst == 0u) return false;
        } else if (a == "--restir-spatial-radius") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.restir_spatial_radius = std::max(1.0f, std::stof(std::string{*v}));
        } else if (a == "--restir-m-cap") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &dst = args.integrator_config.restir_m_cap;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, dst);
            if (parsed.ec != std::errc{} || parsed.ptr != end || dst == 0u) return false;
        } else if (a == "--restir-temporal") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.restir_temporal_reuse = (*v == "1" || *v == "true" || *v == "on");
        } else if (a == "--restir-roughness-threshold") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.restir_roughness_threshold = std::clamp(std::stof(std::string{*v}), 0.0f, 1.0f);
        } else if (a == "--restir-min-distance") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.restir_min_distance = std::max(0.0f, std::stof(std::string{*v}));
        } else if (a == "--gdpt-reconstruct") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "l2" || *v == "L2") {
                args.integrator_config.gdpt_reconstruct_mode = 0u;
            } else if (*v == "l1" || *v == "L1") {
                args.integrator_config.gdpt_reconstruct_mode = 1u;
            } else if (*v == "primal") {
                args.integrator_config.gdpt_reconstruct_mode = 2u;
            } else if (*v == "gx" || *v == "Gx") {
                args.integrator_config.gdpt_reconstruct_mode = 3u;
            } else if (*v == "gy" || *v == "Gy") {
                args.integrator_config.gdpt_reconstruct_mode = 4u;
            } else {
                std::cerr << "Invalid --gdpt-reconstruct (expected l2|l1|primal|gx|gy): " << *v << '\n';
                return false;
            }
        } else if (a == "--gdpt-roughness-threshold") {
            const auto v = next_val(a);
            if (!v) return false;
            const std::string s{*v};
            char *end_ptr = nullptr;
            const float val = std::strtof(s.c_str(), &end_ptr);
            if (s.empty() || end_ptr != s.c_str() + s.size() || val < 0.0f || val > 1.0f) {
                std::cerr << "Invalid --gdpt-roughness-threshold (expected [0,1]): " << *v << '\n';
                return false;
            }
            args.integrator_config.gdpt_roughness_threshold = val;
        } else if (a == "--gdpt-min-distance") {
            const auto v = next_val(a);
            if (!v) return false;
            const std::string s{*v};
            char *end_ptr = nullptr;
            const float val = std::strtof(s.c_str(), &end_ptr);
            if (s.empty() || end_ptr != s.c_str() + s.size() || val < 0.0f) {
                std::cerr << "Invalid --gdpt-min-distance (expected >= 0): " << *v << '\n';
                return false;
            }
            args.integrator_config.gdpt_min_distance = val;
        } else if (a == "--gdpt-alpha") {
            const auto v = next_val(a);
            if (!v) return false;
            const std::string s{*v};
            char *end_ptr = nullptr;
            const float val = std::strtof(s.c_str(), &end_ptr);
            if (s.empty() || end_ptr != s.c_str() + s.size() || !(val > 0.0f)) {
                std::cerr << "Invalid --gdpt-alpha (expected > 0): " << *v << '\n';
                return false;
            }
            args.integrator_config.gdpt_alpha = val;
        } else if (a == "--gdpt-reconstruct-iters") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &iters = args.integrator_config.gdpt_reconstruct_iters;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, iters);
            if (parsed.ec != std::errc{} || parsed.ptr != end || iters == 0u) {
                std::cerr << "Invalid --gdpt-reconstruct-iters (expected >= 1): " << *v << '\n';
                return false;
            }
        } else if (a == "--sppm-photons") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &count = args.sppm.photons_per_iteration;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, count);
            if (parsed.ec != std::errc{} || parsed.ptr != end || count == 0u ||
                count > (1u << 30u)) {
                std::cerr << "Expected a positive photon count up to 2^30\n";
                return false;
            }
        } else if (a == "--sppm-radius" || a == "--sppm-volume-radius") {
            const auto v = next_val(a);
            if (!v) return false;
            const bool volume = a == "--sppm-volume-radius";
            auto &radius = volume ? args.sppm.volume_radius : args.sppm.initial_radius;
            if (volume) args.sppm.volume = true;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, radius);
            if (parsed.ec != std::errc{} || parsed.ptr != end ||
                !(radius > 0.f && std::isfinite(radius))) {
                std::cerr << "Expected a finite positive radius for " << a << '\n';
                return false;
            }
        } else if (a == "--sppm-volume" || a == "--sppm-volume-pass") {
            args.sppm.volume = true;
            if (a == "--sppm-volume-pass") args.sppm_volume_pass = true;
        } else if (a == "--sppm-pass") {
            args.sppm_pass = true;
        } else if (a == "--sppm-stats") {
            args.sppm.statistics = true;
        } else if (a == "--sppm-ris-candidates") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &cand = args.sppm.ris_candidates;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, cand);
            if (parsed.ec != std::errc{} || parsed.ptr != end || cand > 128u) {
                std::cerr << "Expected --sppm-ris-candidates in [0, 128]\n";
                return false;
            }
        } else if (a == "--sppm-guiding" || a == "--no-sppm-guiding") {
            args.sppm.guiding = a == "--sppm-guiding";
        } else if (a == "--nee-ris-candidates") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &cand = args.nee_ris_candidates;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, cand);
            if (parsed.ec != std::errc{} || parsed.ptr != end || cand > 64u) {
                std::cerr << "Expected --nee-ris-candidates in [0, 64]\n";
                return false;
            }
        } else if (a == "--nee-ris-adaptive" || a == "--no-nee-ris-adaptive") {
            args.nee_ris_adaptive = a == "--nee-ris-adaptive";
        } else if (a == "--disable-lights") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.disable_lights.empty()) args.disable_lights.push_back(',');
            args.disable_lights.append(*v);
        } else if (a == "--no-merge") {
            args.merge_static_meshes = false;
        } else if (a == "--share-identical-meshes" || a == "--no-share-identical-meshes") {
            const bool enabled = (a == "--share-identical-meshes");
            if (args.share_identical_meshes && *args.share_identical_meshes != enabled) {
                std::cerr << "Conflicting " << a << " option\n";
                return false;
            }
            args.share_identical_meshes = enabled;
        } else if (a == "--no-payloads") {
            args.load_payloads = false;
        } else if (a == "--no-light-tree") {
            args.use_light_tree = false;
        } else if (a == "--exposure") {
            const auto v = next_val(a);
            if (!v) return false;
            args.exposure_stops = std::stof(*v);
        } else if (a == "--tonemap") {
            args.apply_tonemap = true;
        } else if (a == "--no-tonemap") {
            args.apply_tonemap = false;
        } else if (a == "--out-exr") {
            const auto v = next_val(a);
            if (!v) return false;
            args.out_exr = *v;
        } else if (a == "--out-png") {
            const auto v = next_val(a);
            if (!v) return false;
            args.out_png = *v;
        } else if (a == "--out-aces-png") {
            const auto v = next_val(a);
            if (!v) return false;
            args.out_aces_png = *v;
        } else if (a == "--out-ppm") {
            const auto v = next_val(a);
            if (!v) return false;
            args.out_ppm = *v;
        } else if (!a.starts_with('-') && args.usd_path.empty()) {
            args.usd_path = a;
        } else {
            std::cerr << "Unknown option: " << a << '\n';
            return false;
        }
    }
    if (args.devices.backend.empty()) args.devices.backend = "vk";
    if (args.devices.list_devices) return true;
    if (args.sppm.volume &&
        (args.caustics_method != CausticsMethod::sppm || !args.include_volumes)) {
        std::cerr << "Volume caustics require --caustics-method sppm and --include-volumes\n";
        return false;
    }
    if (args.sppm_pass && args.caustics_method != CausticsMethod::sppm) {
        std::cerr << "--sppm-pass requires --caustics-method sppm\n";
        return false;
    }
    if (args.spp == 0u || (args.checkpoint && (!args.progress_spp || args.out_exr.empty()))) {
        std::cerr << "Expected positive spp. Checkpoint output requires --progress-spp and --out-exr.\n";
        return false;
    }
    if (args.width == 0u || args.height == 0u) {
        std::cerr << "USD render width and height must be positive\n";
        return false;
    }
    if (args.debug_material_color.has_value() != !args.debug_material_match.empty()) {
        std::cerr << "Specify --debug-material-match <prim-or-material-substring> together with "
                     "--debug-material-color <r,g,b> (formerly --debug-foliage-color).\n";
        return false;
    }
    if (args.usd_path.empty() && args.inspect_ptex_path.empty()) {
        print_usage(argv[0]);
        return false;
    }
    if (!args.additional_views.empty() &&
        (args.camera.empty() || args.pi_cull_frustum_margin_deg >= 0.0f || args.enable_displacement ||
         args.adaptive_subdivision || !args.verify_reconcile_json.empty() || args.inspect_prims || !args.inspect_ptex_path.empty())) {
        std::cerr << "ERROR: --next-camera needs an explicit --camera and a camera-independent "
                     "scene (no frustum culling, adaptive tessellation or displacement).\n";
        return false;
    }
    if (args.frame_range.has_value()) {
        if (args.time_code.has_value()) {
            std::cerr << "ERROR: Specify either --frame or --frame-range, not both.\n";
            return false;
        }
        if (args.anim_out_dir.empty()) {
            std::cerr << "ERROR: --frame-range requires --anim-out-dir <dir>.\n";
            return false;
        }
        if (!args.additional_views.empty() || args.pi_cull_frustum_margin_deg >= 0.0f ||
            args.enable_displacement || args.adaptive_subdivision ||
            !args.verify_reconcile_json.empty() || args.inspect_prims ||
            !args.inspect_ptex_path.empty() || args.load_only || args.checkpoint) {
            std::cerr << "ERROR: --frame-range requires a standard static-topology render "
                         "(no --next-camera, frustum culling, adaptive tessellation, displacement, inspect, --load-only, or --checkpoint).\n";
            return false;
        }
    }
    return true;
}

[[nodiscard]] std::optional<FrameRangeSpec> parse_frame_range_spec(std::string_view spec) {
    if (spec.empty()) return std::nullopt;
    std::vector<std::string_view> parts;
    for (std::size_t pos = 0u;;) {
        const auto colon = spec.find(':', pos);
        if (colon == std::string_view::npos) {
            parts.push_back(spec.substr(pos));
            break;
        }
        parts.push_back(spec.substr(pos, colon - pos));
        pos = colon + 1u;
    }
    auto parse_num = [](std::string_view s, double &out_v) {
        if (s.empty()) return false;
        std::string tmp(s);
        char *endp = nullptr;
        const double v = std::strtod(tmp.c_str(), &endp);
        if (endp != tmp.c_str() + tmp.size() || !std::isfinite(v)) return false;
        out_v = v;
        return true;
    };
    FrameRangeSpec res;
    if (parts[0] == "auto") {
        if (parts.size() > 2u) return std::nullopt;
        res.is_auto = true;
        if (parts.size() == 2u) {
            if (!parse_num(parts[1], res.step) || res.step <= 0.0) return std::nullopt;
        }
        return res;
    }
    if (parts.size() != 2u && parts.size() != 3u) return std::nullopt;
    if (!parse_num(parts[0], res.start) || !parse_num(parts[1], res.end)) return std::nullopt;
    if (parts.size() == 3u) {
        if (!parse_num(parts[2], res.step) || res.step == 0.0) return std::nullopt;
    } else {
        res.step = (res.end >= res.start) ? 1.0 : -1.0;
    }
    if ((res.end > res.start && res.step <= 0.0) ||
        (res.end < res.start && res.step >= 0.0)) {
        return std::nullopt;
    }
    return res;
}


} // namespace usd_render
