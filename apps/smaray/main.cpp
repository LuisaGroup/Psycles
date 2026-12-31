#include "../common/device.h"
#include <psycles/platform/host_profiler.h>
#include "../common/memory_telemetry.h"

#include <psycles/bridge/smaray/scene_loader.h>
#include <psycles/io/post_process.h>
#include <psycles/render/schedule/renderer.h>
#include "../common/batch_film.h"
#ifdef PSYCLES_WITH_OPENIMAGEIO
#include <OpenImageIO/imageio.h>
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace {
using namespace psycles;
using namespace psycles::scene;
using namespace psycles::adapter::smaray;
using namespace psycles::render;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

struct Options {
    fs::path input, exr{"combined.exr"}, png{"combined.png"};
    SmarayLoadOptions load;
    apps::RenderDeviceOptions devices;
    unsigned width{960}, height{540}, samples{8}, seed{};
    std::optional<unsigned> bounces, transmission_depth;
    std::optional<PixelWindow> window;
    bool shared_depth{}, aovs{}, depth_pass{}, checkpoint{}, trace_vram{};
    bool use_file_settings{true};
    bool fast_math{true};
    std::string film_tile{"auto"};
    unsigned vt_mib{}, ooc_mib{}, queue_size{}, progress_spp{};
    bool vt_auto{};
    std::string ooc_dir;
    bool copy_source_blocks{true};
    TextureMipMode mip{TextureMipMode::anisotropic};
    std::string scheduler;
    float exposure{};
    std::optional<float> subdiv_pixel_error;
    bool inspect{}, verify_refinement{};
};

template<typename T>
T number(std::string_view str) {
    T value{};
    const auto end = str.data() + str.size();
    const auto res = std::from_chars(str.data(), end, value);
    if (res.ec != std::errc{} || res.ptr != end || !std::isfinite(value)) {
        throw std::runtime_error{"invalid number " + std::string{str}};
    }
    return value;
}

Options parse(int argc, char **argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const auto dev = o.devices.parse(i, argc, argv);
        if (dev == apps::RenderDeviceOptions::Parse::handled) { continue; }
        if (dev == apps::RenderDeviceOptions::Parse::invalid) { throw std::runtime_error{"invalid device option"}; }
        const std::string_view key{argv[i]};
        auto arg = [&]() {
            if (++i == argc) { throw std::runtime_error{"missing value for " + std::string{key}}; }
            return argv[i];
        };
        if (key == "--help") {
            std::cout << "psycles_render_sms_scene --sms FILE [--camera PATH] [--inspect-only] [--strict]\n"
                         "  [--width N] [--height N] [--spp N] [--progress-spp N] [--seed N] [--max-bounces N]\n"
                         "  [--out-exr FILE] [--out-png FILE] [--exposure STOPS] [--backend NAME]\n"
                         "  [--texture-root DIR]  Mirror missing archive texture keys under DIR\n"
                         "  [--ignore-render-settings]  Ignore file depth and pixel filter defaults\n"
                         "  [--subdivision authored|indexed|adaptive|control]  Dense, indexed, adaptive or control polygons\n"
              "  [--subdiv-pixel-error F]  Adaptive full-film error target (default 0.25 px, authored minimum)\n"
                         "  [--verify-refinement]  Evaluate and inspect topology without a render\n"
                         "  [--transmission-depth N | --shared-depth] [--window X Y W H]\n"
                         "  [--no-fast-math]  Disable shader fast math for numerical comparisons\n"
                         "  [--checkpoint]  Write each partial --progress-spp result to its own directory\n"
                         "  [--vram-trace]  Sample selected-device memory in a .vram.csv next to the EXR\n"
                         "  [--depth-pass] [--aovs]  Include camera Z, or Z and extra lighting passes in the EXR\n"
                         "  [--vt-source-blocks auto|decode]  Use compatible authored blocks directly\n"
                         "  [--scheduler NAME] [--ooc-mib N] [--vt-mib auto|N]\n"
                         "  [--film-tile auto|off|WIDTHxHEIGHT]\n"
                         "  [--ooc-disk-dir DIR] [--queue-size auto|N] [--mip-mode mip0|isotropic|anisotropic]\n"
                         "  [--meters-per-unit SCALE] [--hide-object EXACT_PATH] ...\n"
                      << apps::device_help;
            std::exit(0);
        } else if (key == "--sms") { o.input = arg(); }
        else if (key == "--texture-root") { o.load.texture_root = arg(); }
        else if (key == "--camera") { o.load.camera = arg(); }
        else if (key == "--hide-object") { o.load.hidden_objects.emplace(arg()); }
        else if (key == "--meters-per-unit") { o.load.meters_per_unit = number<float>(arg()); }
        else if (key == "--width") { o.width = number<unsigned>(arg()); }
        else if (key == "--height") { o.height = number<unsigned>(arg()); }
        else if (key == "--spp") { o.samples = number<unsigned>(arg()); }
        else if (key == "--progress-spp") { o.progress_spp = number<unsigned>(arg()); }
        else if (key == "--checkpoint") { o.checkpoint = true; }
        else if (key == "--vram-trace") { o.trace_vram = true; }
        else if (key == "--seed") { o.seed = number<unsigned>(arg()); }
        else if (key == "--max-bounces") { o.bounces = number<unsigned>(arg()); }
        else if (key == "--subdivision") {
            const std::string_view mode{arg()};
            if (mode != "control" && mode != "authored" && mode != "indexed" && mode != "adaptive") {
                throw std::runtime_error{"expected --subdivision authored, indexed, adaptive or control"};
            }
            o.load.control_mesh_only = mode == "control";
            o.load.defer_uniform_quads = mode == "indexed" || mode == "adaptive";
            if (mode == "adaptive") { o.load.adaptive.emplace(); }
            else { o.load.adaptive.reset(); }
        }
        else if (key == "--subdiv-pixel-error") { o.subdiv_pixel_error = number<float>(arg()); }
        else if (key == "--window") {
            o.window = PixelWindow{number<unsigned>(arg()), number<unsigned>(arg()),
                                   number<unsigned>(arg()), number<unsigned>(arg())};
        }
        else if (key == "--no-fast-math") { o.fast_math = false; }
        else if (key == "--depth-pass") { o.depth_pass = true; }
        else if (key == "--aovs") { o.aovs = true; }
        else if (key == "--transmission-depth") { o.transmission_depth = number<unsigned>(arg()); }
        else if (key == "--shared-depth") { o.shared_depth = true; }
        else if (key == "--ignore-render-settings") { o.use_file_settings = false; }
        else if (key == "--vt-mib") {
            const auto v = arg();
            o.vt_auto = std::string_view{v} == "auto";
            o.vt_mib = o.vt_auto ? 0u : number<unsigned>(v);
        }
        else if (key == "--ooc-mib") { o.ooc_mib = number<unsigned>(arg()); }
        else if (key == "--ooc-disk-dir") { o.ooc_dir = arg(); }
        else if (key == "--film-tile") { o.film_tile = arg(); }
        else if (key == "--queue-size") {
            const auto size = arg();
            o.queue_size = std::string_view{size} == "auto" ? 0u : number<unsigned>(size);
        }
        else if (key == "--vt-source-blocks") {
            const std::string_view mode{arg()};
            if (mode == "auto") { o.copy_source_blocks = true; }
            else if (mode == "decode") { o.copy_source_blocks = false; }
            else { throw std::runtime_error{"expected --vt-source-blocks auto or decode"}; }
        }
        else if (key == "--mip-mode") {
            const std::string_view mode{arg()};
            if (mode == "isotropic") { o.mip = TextureMipMode::isotropic; }
            else if (mode == "mip0") { o.mip = TextureMipMode::mip0; }
            else if (mode != "anisotropic") { throw std::runtime_error{"invalid mip mode"}; }
        }
        else if (key == "--out-png") { o.png = arg(); }
        else if (key == "--out-exr") { o.exr = arg(); }
        else if (key == "--scheduler") { o.scheduler = arg(); }
        else if (key == "--exposure") { o.exposure = number<float>(arg()); }
        else if (key == "--strict") { o.load.strict = true; }
        else if (key == "--verify-refinement") { o.inspect = o.verify_refinement = true; }
        else if (key == "--inspect-only") { o.inspect = true; }
        else { throw std::runtime_error{"unknown option " + std::string{key}}; }
    }
    if (o.devices.backend.empty()) { o.devices.backend = "vk"; }
    if (o.devices.list_devices) { return o; }
    if (o.input.empty() || !o.width || !o.height || !o.samples ||
        std::uint64_t{o.width} * o.height > UINT32_MAX) {
        throw std::runtime_error{"need --sms FILE and valid dimensions and sample count"};
    }
    if (o.subdiv_pixel_error && (!o.load.adaptive || *o.subdiv_pixel_error <= 0.f)) {
        throw std::runtime_error{"positive --subdiv-pixel-error requires --subdivision adaptive"};
    }
    if (o.load.adaptive) {
        o.load.adaptive->width = o.width;
        o.load.adaptive->height = o.height;
        if (o.subdiv_pixel_error) { o.load.adaptive->pixel_error = *o.subdiv_pixel_error; }
    }
    if (o.window) {
        const auto w = *o.window;
        if (!w.width || !w.height || w.x >= o.width || w.y >= o.height ||
            w.width > o.width - w.x || w.height > o.height - w.y) {
            throw std::runtime_error{"--window X Y W H must fit within the film"};
        }
    }
    if (o.transmission_depth && (o.shared_depth || !*o.transmission_depth)) {
        throw std::runtime_error{"--transmission-depth must be positive and requires independent depth"};
    }
    return o;
}

double elapsed(Clock::time_point from) {
    return std::chrono::duration<double>(Clock::now() - from).count();
}

void save(const Options &o, const io::MemoryOutputSink &sink) {
    [[maybe_unused]] auto zone = psycles::platform::host_profiler::zone("psycles.app.write_output");
    const auto *image = sink.find(PassKind::combined);
    if (!image || image->channels < 3u) { throw std::runtime_error{"no combined pass"}; }
#ifdef PSYCLES_WITH_OPENIMAGEIO
    for (const auto &path : {o.exr, o.png}) {
        if (path.has_parent_path()) { fs::create_directories(path.parent_path()); }
    }
    std::string error;
    if (!io::write_multilayer_exr(sink.images(), o.exr, "ViewLayer", &error)) { throw std::runtime_error{error}; }
    const io::DisplayTransformOptions display{.exposure_stops = o.exposure};
    auto png = OIIO::ImageOutput::create(o.png.string());
    if (!png || !png->open(o.png.string(), OIIO::ImageSpec(o.width, o.height, 3, OIIO::TypeDesc::UINT8))) {
        throw std::runtime_error{"cannot create PNG"};
    }
    std::vector<std::uint8_t> row(o.width * 3ull);
    const auto gain = std::exp2(o.exposure);
    for (unsigned y = 0; y < o.height; ++y) {
        for (unsigned x = 0; x < o.width; ++x) {
            const auto *p = image->pixels.data() + (std::size_t{y} * o.width + x) * image->channels;
            const auto b = io::linear_rgb_to_srgb8(p[0], p[1], p[2], gain, display);
            std::copy(b.begin(), b.end(), row.data() + x * 3ull);
        }
        if (!png->write_scanline(y, 0, OIIO::TypeDesc::UINT8, row.data())) {
            throw std::runtime_error{png->geterror()};
        }
    }
    if (!png->close()) { throw std::runtime_error{png->geterror()}; }
#else
    auto path = o.exr;
    if (!io::write_pfm(*image, path.replace_extension(".pfm"))) { throw std::runtime_error{"cannot write PFM"}; }
    std::cout << "PNG and EXR require OpenImageIO, wrote " << path << '\n';
#endif
}
} // namespace

int main(int argc, char **argv) try {
    const auto start = Clock::now();
    auto o = parse(argc, argv);
    if (!o.inspect || o.devices.list_devices) {
        if (!o.devices.prepare(argv[0])) { return 1; }
        if (o.devices.list_devices) { return 0; }
    }
    auto loader = std::make_shared<SmaraySceneSession>();
    const auto result = [&] {
        [[maybe_unused]] auto zone = psycles::platform::host_profiler::zone("psycles.app.load_smaray");
        return loader->load_sms_file(o.input, o.load);
    }();
    const auto &s = result.stats;
    for (const auto &d : result.diagnostics) { std::cerr << d << '\n'; }
    std::cout << "SMS v" << s.version << " bytes=" << s.parsed_bytes << "/" << s.file_bytes
              << " meshes=" << s.mesh_records << " vertices=" << s.vertices << " polygons=" << s.polygons
              << " corners=" << s.corners << " triangles=" << s.triangles << " left_handed=" << s.left_handed_meshes
              << " corner_uv=" << s.face_varying_uv_meshes << " subdivision=" << s.subdivision_meshes
              << " indexed=" << s.deferred_meshes << " indexed_triangles=" << s.deferred_triangles
              << " refined=" << s.refined_meshes << " authored_triangles=" << s.authored_triangles << " placements=" << s.placements
              << " incomplete=" << s.incomplete_placements << " hidden=" << s.hidden_placements
              << " grooms=" << s.curve_records << " strands=" << s.strands << " keys=" << s.keys
              << " segments=" << s.curve_segments << " curve_instances=" << s.curve_placements
              << " materials=" << s.materials << " textures=" << s.texture_records
              << " payload=" << s.texture_bytes << " udim_tiles=" << s.udim_tiles
              << " external_textures=" << s.external_textures
              << " lights=" << s.lights << " cameras=" << s.cameras << " load_s=" << elapsed(start) << std::endl;
    if (!result.ok) { return 1; }
    if (o.load.adaptive) {
        std::cout << "SMS adaptive target_px=" << o.load.adaptive->pixel_error
                  << " evaluated=" << s.adaptive_evaluated << " raised=" << s.adaptive_raised
                  << " offscreen=" << s.adaptive_offscreen << " max_level=" << s.adaptive_max_level
                  << " extra_triangles=" << s.adaptive_extra_triangles << std::endl;
    }
    const auto &scene = loader->snapshot();
    std::cout << "Scene meshes=" << scene.geometries.size() << " curves=" << scene.curve_geometries.size()
              << " instances=" << scene.instances.size() << " materials=" << scene.materials.size()
              << " images=" << scene.images.size() << " lights=" << scene.lights.size() << '\n';
    for (const auto &[id, camera] : scene.cameras) {
        std::cout << "Camera " << camera.name << " active=" << (id == scene.active_camera)
                  << " horizontal_fov_rad=" << camera.horizontal_field_of_view << '\n';
    }
    std::cout << std::flush;
    if (o.verify_refinement) {
        std::uint64_t vertices{}, triangles{}, meshes{};
        auto tick = Clock::now();
        for (const auto &[id, mesh] : scene.geometries) {
            if (!mesh.refinement) { triangles += mesh.triangles.size(); continue; }
            const auto q = mesh.refinement->evaluate(mesh.positions);
            const auto n = q.positions.size();
            if (n != q.normals.size() || n != q.uv.size() || n != q.tangents.size() ||
                q.quads.size() != mesh.refinement->quad_count()) {
                throw std::runtime_error{"invalid refined attribute layout " + mesh.name};
            }
            for (std::size_t v = 0; v < n; ++v) {
                const auto &p = q.positions[v], &t = q.tangents[v], &normal = q.normals[v];
                if (!std::isfinite(p.x + p.y + p.z + t.x + t.y + t.z + normal.x + normal.y +
                                   normal.z + q.uv[v].x + q.uv[v].y)) {
                    throw std::runtime_error{"invalid refined vertex " + mesh.name};
                }
            }
            for (const auto &f : q.quads) {
                if (std::max({f[0], f[1], f[2], f[3]}) >= n) {
                    throw std::runtime_error{"invalid refined corner " + mesh.name};
                }
            }
            ++meshes;
            vertices += n;
            triangles += q.quads.size() * 2u;
            if (meshes % 256 == 0 || n > 1000000) {
                std::cout << "SMS verified " << meshes << " mesh=" << id.value << " points=" << n
                          << " faces=" << q.quads.size() << " elapsed=" << elapsed(tick) << std::endl;
            }
        }
        if (triangles != s.authored_triangles || meshes != s.deferred_meshes) {
            throw std::runtime_error{"authored SMS triangle count mismatch"};
        }
        std::cout << "SMS verified indexed_meshes=" << meshes << " indexed_vertices=" << vertices
                  << " total_triangles=" << triangles << " elapsed=" << elapsed(tick) << std::endl;
    }
    if (o.inspect) { return 0; }
    if (!scene.active_camera) { throw std::runtime_error{"no camera in scene"}; }
    EngineConfig config{};
    if (!o.fast_math) { config.enable_fast_math = false; }
    if (o.queue_size) { config.wavefront_frame_capacity = o.queue_size; }
    config.direct_texture_mip_mode = o.mip;
    config.virtual_texture_cache.mip_mode = o.mip;
    if (!o.scheduler.empty()) {
        auto sched = parse_path_scheduler(o.scheduler);
        if (!sched) { throw std::runtime_error{"invalid scheduler"}; }
        config.scheduler = *sched;
    }
    if (o.vt_mib || o.vt_auto) {
        config.virtual_texture_cache.enabled = true;
        config.virtual_texture_cache.copy_source_blocks = o.copy_source_blocks;
        config.virtual_texture_cache.gpu_cache_budget_bytes = std::uint64_t{o.vt_mib} << 20;
        config.virtual_texture_cache.report_stats = true;
    }
    if (o.ooc_mib) {
        config.ooc_accel_cache.enabled = true;
        config.ooc_accel_cache.gpu_budget_bytes = std::uint64_t{o.ooc_mib} << 20;
        config.ooc_accel_cache.report_stats = true;
        if (!o.ooc_dir.empty()) {
            config.ooc_accel_cache.storage_mode = OocAccelStorageMode::disk;
            config.ooc_accel_cache.disk_dir = o.ooc_dir;
        }
    }
    config.adaptive_wavefront_capacity = config.ooc_accel_cache.enabled && !o.queue_size;
    apply_psycles_env_overrides(config);
    config.batch_film = apps::batch_film(o.film_tile, o.samples, !o.progress_spp);
    RenderSettings settings{};
    settings.full_extent = {o.width, o.height};
    settings.window = o.window.value_or(PixelWindow{0u, 0u, o.width, o.height});
    settings.seed = o.seed;
    settings.transparent_background = false;
    auto &integrator = settings.integrator;
    unsigned bounces = o.bounces.value_or(3u);
    if (result.render_settings && o.use_file_settings) {
        const auto &r = *result.render_settings;
        bounces = o.bounces.value_or(r.depth);
        if (r.filter_radius > 0.f && (r.filter == 0 || r.filter == 1)) {
            settings.pixel_filter = r.filter ? PixelFilter::truncated_gaussian : PixelFilter::box;
            settings.filter_width = r.filter_radius;
        } else {
            std::cerr << "Unsupported SMS filter or missing radius, using default box filter\n";
        }
        std::cout << "SMS settings depth=" << r.depth << " effective_depth=" << bounces
                  << " filter=" << r.filter << " radius=" << r.filter_radius
                  << " shadow_bias=" << r.shadow_bias << " filter_glossy=" << r.filter_glossy
                  << " direct_clamp=" << r.direct_clamp << " indirect_clamp=" << r.indirect_clamp
                  << " fog=" << r.fog << " denoise=" << r.denoise << '\n';
        // Smaray applies its radiance clamp using path confidence and luminance.
        // A constant Cycles sample clamp has different units and support.
        std::cerr << "SMS settings applied: pixel filter and depth. Renderer-specific transport, "
                     "bias, clamp, fog and postprocessing are metadata only.\n";
    }
    const bool file_depth = result.render_settings.has_value() && o.use_file_settings;
    if ((file_depth || o.transmission_depth) && !o.shared_depth && bounces > 0u) {
        // The SMS surface integrator has independent rough/auxiliary budgets
        // and a safety ceiling on total events. A ray may cross several glass
        // shells before its first diffuse hit. Cycles socket limits are synced
        // with +1, whereas surface_reflection_limit counts actual events.
        const auto transmission = o.transmission_depth.value_or(std::max(bounces, 16u));
        integrator.max_bounces = 63u;
        integrator.diffuse_bounces = integrator.glossy_bounces = bounces - 1u;
        integrator.surface_reflection_limit = bounces;
        integrator.transmission_bounces = transmission - 1u;
        std::cout << "SMS surface limits reflections=" << bounces
                  << " transmission=" << transmission << " total=64\n";
    } else {
        integrator.max_bounces = integrator.diffuse_bounces = integrator.glossy_bounces =
            integrator.transmission_bounces = bounces;
        std::cout << "SMS shared Cycles bounce limit=" << bounces << '\n';
    }
    integrator.min_bounces = std::min(bounces, 2u);
    settings.passes = {{.kind = PassKind::combined, .name = "Combined", .channels = 4u}};
    if (o.depth_pass || o.aovs) {
        settings.passes.push_back({.kind = PassKind::depth, .name = "Depth", .channels = 1u});
    }
    if (o.aovs) {
        auto add = [&](PassKind kind, const char *name, unsigned channels = 3u) {
            settings.passes.push_back({.kind = kind, .name = name, .channels = channels});
        };
        add(PassKind::normal, "Normal");
        add(PassKind::geometric_normal, "GeomNormal");
        add(PassKind::object_id, "ObjectID", 4u);
        add(PassKind::albedo, "Albedo", 4u);
        add(PassKind::glossy_color, "GlossCol");
        add(PassKind::emission, "Emit");
        add(PassKind::environment, "Env");
        add(PassKind::diffuse_direct, "DiffDir");
        add(PassKind::diffuse_indirect, "DiffInd");
        add(PassKind::glossy_direct, "GlossDir");
        add(PassKind::glossy_indirect, "GlossInd");
        add(PassKind::transmission_direct, "TransDir");
        add(PassKind::transmission_indirect, "TransInd");
        add(PassKind::transmission_color, "TransCol");
    }

    const auto compile = Clock::now();
    auto device = o.devices.create_device(argv[0]);
    std::optional<apps::VramPeakMonitor> memory;
    if (o.trace_vram) {
        if (o.exr.has_parent_path()) { fs::create_directories(o.exr.parent_path()); }
        memory.emplace(device, o.exr, true);
    }
    const auto report_memory = [&](std::string_view phase) {
        if (!memory) { return; }
        const auto now = memory->sample_now();
        std::cout << "PSYCLES_VRAM phase=" << phase << " peak_rss_mib=" << now.peak_rss_mib;
        if (now.has_vram) {
            std::cout << " usage_mib=" << now.vram_usage_mib << " budget_mib=" << now.vram_budget_mib
                      << " peak_mib=" << memory->peak_vram_mib();
        } else {
            std::cout << " device_memory=unavailable";
        }
        std::cout << std::endl;
    };
    report_memory("before_scene");
    Engine renderer{luisa::compute::Device{device.impl_shared()}, config};
    auto program = renderer.compile_owned_scene(
        std::shared_ptr<const SceneSnapshot>{std::move(loader), &scene}, settings);
    for (const auto &d : program.diagnostics) { std::cerr << d.message << '\n'; }
    if (!program.ok()) { return 1; }
    report_memory("scene");
    if (o.window) {
        const auto w = *o.window;
        std::cout << "SMS film window " << w.x << ' ' << w.y << ' ' << w.width << ' ' << w.height << '\n';
    }
    auto session = renderer.create_session(*program.scene, settings);
    if (!session) { throw std::runtime_error{"cannot create render session"}; }
    report_memory("session");
    std::cout << "SMS compile_s=" << elapsed(compile) << std::endl;
    io::MemoryOutputSink sink;
    const auto sampling = Clock::now();
    double integration{}, readback{}, checkpoint_seconds{};
    bool timed = true;
    // Keep total sequence length, seed and the film fixed across progressive
    // submissions. The default is one dispatch range with no interim readback.
    for (unsigned first = 0; first < o.samples;) {
        const auto count = std::min(o.samples - first, o.progress_spp ? o.progress_spp : o.samples);
        const auto begin = Clock::now();
        if (!session->render_samples({.first = first, .count = count, .offset = 0u, .total = o.samples}, sink)) {
            throw std::runtime_error{"render failed"};
        }
        const auto times = session->last_render_timings();
        if (times) {
            integration += times->integration_seconds;
            readback += times->pass_output_seconds;
        } else { timed = false; }
        first += count;
        double save_seconds{};
        if (o.checkpoint && first < o.samples) {
            const auto output_begin = Clock::now();
            auto partial = o;
            const auto dir = "spp" + std::to_string(first);
            partial.exr = o.exr.parent_path() / dir / o.exr.filename();
            partial.png = o.png.parent_path() / dir / o.png.filename();
            save(partial, sink);
            save_seconds = elapsed(output_begin);
            checkpoint_seconds += save_seconds;
        }
        if (o.progress_spp) {
            std::cout << "SMS progress completed=" << first << " total=" << o.samples
                      << " batch=" << count << " batch_s=" << elapsed(begin)
                      << " elapsed_s=" << elapsed(sampling);
            if (times) {
                std::cout << " batch_compute_s=" << times->integration_seconds
                          << " batch_output_s=" << times->pass_output_seconds;
            }
            std::cout << " checkpoint_s=" << save_seconds << std::endl;
        }
    }
    const auto seconds = elapsed(sampling) - checkpoint_seconds;
    report_memory("render");
    if (timed) {
        std::cout << "SMS integration_s=" << integration << " pass_output_s=" << readback << std::endl;
    }
    save(o, sink);
    std::cout << "SMS rendered " << o.width << "x" << o.height << " spp=" << o.samples
              << " seed=" << o.seed << " backend=" << o.devices.backend << " sampling_s=" << seconds
              << " total_s=" << elapsed(start) << std::endl;
    return 0;
} catch (const std::exception &e) {
    std::cerr << "SMS " << e.what() << '\n';
    return 1;
}
