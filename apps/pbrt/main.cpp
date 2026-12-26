#include <psycles/bridge/pbrt/scene_loader.h>
#include "binding_audit.h"

#if defined(PSYCLES_PBRT_RENDER)
#include "../common/device.h"
#include <psycles/platform/host_profiler.h>
#include "../common/memory_telemetry.h"
#include <psycles/io/post_process.h>
#include <psycles/render/sensors/response.h>
#include <psycles/scene/compound_lens.h>
#include <psycles/render/schedule/renderer.h>
#include "../common/batch_film.h"
#ifdef PSYCLES_WITH_OPENIMAGEIO
#include <OpenImageIO/imageio.h>
#endif
#else
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif
#endif
#ifndef _WIN32
#include <sys/resource.h>
#endif

#include <algorithm>
#include <array>
#include <random>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace {
using namespace psycles;
using namespace psycles::scene;
using namespace psycles::adapter::pbrt;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}
double peak_mib() {
#ifdef _WIN32
#ifdef PSYCLES_PBRT_RENDER
    return apps::query_memory_telemetry().peak_rss_mib;
#else
    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(),&counters,sizeof(counters))) {
        return double(counters.PeakWorkingSetSize)/(1024.*1024.);
    }
#endif
#else
    rusage info{};
    if (getrusage(RUSAGE_SELF,&info)==0) {
#ifdef __APPLE__
        return double(info.ru_maxrss)/(1024.*1024.);
#else
        return double(info.ru_maxrss)/1024.;
#endif
    }
#endif
    return -1.;
}
struct Options {
    fs::path input, report, exr, png, bindings, trace;
    std::array<unsigned,3> trace_at{};
    PbrtLoadOptions load;
    std::optional<unsigned> width, height, samples, depth;
    std::optional<std::array<unsigned,4>> bounds;
    unsigned seed{}, vt_mib{}, ooc_mib{};
    bool vt_auto{};
    std::string spectrum{"srgb"}, scheduler;
    bool gbuffer{}, adaptive_capacity{};
    bool skip_sample_limit{}, sppm_volume{}, sppm_stats{};
    std::string limit_mode{"sensor"};
    unsigned photons{};
    float radius{}, volume_radius{};
    std::string film_tile{"auto"};
    std::optional<unsigned> frame_capacity;
#ifdef PSYCLES_PBRT_RENDER
    apps::RenderDeviceOptions devices;
    bool inspect{};
#else
    bool inspect{true};
#endif
};

unsigned integer(std::string_view value, bool allow_zero=false) {
    unsigned n{};
    auto [end,ec]=std::from_chars(value.data(),value.data()+value.size(),n);
    if (ec!=std::errc{} || end!=value.data()+value.size() || (!allow_zero && !n)) {
        throw std::runtime_error("invalid numeric option " + std::string(value));
    }
    return n;
}
#ifdef PSYCLES_PBRT_RENDER
float positive_finite(std::string_view value) {
    float r{};
    const auto [end,ec]=std::from_chars(value.data(),value.data()+value.size(),r);
    if (ec!=std::errc{} || end!=value.data()+value.size() || !(r>0.f) || !std::isfinite(r)) {
        throw std::runtime_error("expected a positive finite value");
    }
    return r;
}
#endif

Options parse(int argc,char **argv) {
    Options o;
    for (int i=1;i<argc;++i) {
#ifdef PSYCLES_PBRT_RENDER
        const auto d=o.devices.parse(i,argc,argv);
        if (d == apps::RenderDeviceOptions::Parse::handled) { continue; }
        if (d == apps::RenderDeviceOptions::Parse::invalid) { throw std::runtime_error("invalid device option"); }
#endif
        const std::string_view arg=argv[i];
        auto value=[&] {
            if (++i>=argc) { throw std::runtime_error("missing value for "+std::string(arg)); }
            return argv[i];
        };
        if (arg=="--help" || arg=="-h") {
            std::cout << "Usage: " << argv[0] << " scene.pbrt [--parse-only|--inspect] [--report result.json]\n"
                      << "  [--strict] [--multi-ggx] [--radial-segments N] [--mesh-block-triangles N [--spatial-mesh-blocks]] [--bindings PATH.jsonl]\n";
#ifdef PSYCLES_PBRT_RENDER
            std::cout << "  --exr image.exr [--png preview.png] [--backend fallback] [--device-index N]\n"
                         "  [--width W] [--height H] [--pixelbounds x0,x1,y0,y1] [--spp N] [--max-depth N] [--seed N]\n"
                         "  [--sample-limit-mode sensor|hue|consistent] [--max-component-value T] [--no-sample-limit]\n"
                         "  [--spectrum srgb|xyz3|hero_4] [--scheduler MODE] [--vt-mib auto|N] [--ooc-mib N]\n"
                         "  [--sppm-world --sppm-radius R [--sppm-photons N] [--sppm-stats]]\n"
                         "  [--sppm-volume [--sppm-volume-radius R]]\n"
                         "  [--film-tile auto|off|WIDTHxHEIGHT]\n"
                         "  [--frame-capacity N] [--adaptive-capacity] [--gbuffer] [--trace X Y SAMPLE PATH.json]\n";
#endif
            std::exit(0);
        } else if (arg=="--parse-only") { o.load.parse_only=o.inspect=true; }
        else if (arg=="--inspect") { o.inspect=true; }
        else if (arg=="--multi-ggx") { o.load.multi_ggx=true; }
        else if (arg=="--strict") { o.load.require_exact=true; }
        else if (arg=="--radial-segments") { o.load.radial_segments=integer(value()); }
        else if (arg=="--spatial-mesh-blocks") { o.load.spatial_mesh_blocks=true; }
        else if (arg=="--mesh-block-triangles") { o.load.mesh_block_triangles=integer(value(),true); }
        else if (arg=="--report") { o.report=value(); }
        else if (arg=="--bindings") { o.bindings=value(); }
#ifdef PSYCLES_PBRT_RENDER
        else if (arg=="--exr") { o.exr=value(); }
        else if (arg=="--png") { o.png=value(); }
        else if (arg=="--gbuffer") { o.gbuffer=true; }
        else if (arg=="--sppm-world") { o.load.mark_caustics=true; }
        else if (arg=="--sppm-photons") { o.photons=integer(value()); }
        else if (arg=="--sppm-radius") { o.radius=positive_finite(value()); }
        else if (arg=="--sppm-volume") { o.sppm_volume=true; }
        else if (arg=="--sppm-volume-radius") { o.volume_radius=positive_finite(value()); }
        else if (arg=="--sppm-stats") { o.sppm_stats=true; }
        else if (arg=="--no-sample-limit") { o.skip_sample_limit=true; }
        else if (arg=="--max-component-value") { o.load.max_component_value=positive_finite(value()); }
        else if (arg=="--sample-limit-mode") {
            o.limit_mode=value();
            if (o.limit_mode!="consistent" && o.limit_mode!="hue" && o.limit_mode!="sensor") {
                throw std::runtime_error("expected --sample-limit-mode sensor, hue or consistent");
            }
        }
        else if (arg=="--trace") {
            for (auto &n:o.trace_at) { n=integer(value(),true); }
            o.trace=value();
        }
        else if (arg=="--film-tile") { o.film_tile=value(); }
        else if (arg=="--frame-capacity") { o.frame_capacity=integer(value()); }
        else if (arg=="--adaptive-capacity") { o.adaptive_capacity=true; }
        else if (arg=="--width") { o.width=integer(value()); }
        else if (arg=="--height") { o.height=integer(value()); }
        else if (arg=="--pixelbounds") {
            std::string_view spec(value());
            std::array<unsigned,4> bounds{};
            for (unsigned j=0;j<4;++j) {
                const auto end=spec.find(',');
                if ((end==spec.npos)!=(j==3)) { throw std::runtime_error("expected x0,x1,y0,y1"); }
                bounds[j]=integer(spec.substr(0,end),true);
                if (end!=spec.npos) { spec.remove_prefix(end+1); }
            }
            o.bounds=bounds;
        }
        else if (arg=="--spp") { o.samples=integer(value()); }
        else if (arg=="--max-depth") { o.depth=integer(value(),true); }
        else if (arg=="--seed") { o.seed=integer(value(),true); }
        else if (arg=="--spectrum") { o.spectrum=value(); }
        else if (arg=="--scheduler") { o.scheduler=value(); }
        else if (arg == "--vt-mib") {
            const auto v = value();
            o.vt_auto = std::string_view{v} == "auto";
            o.vt_mib = o.vt_auto ? 0u : integer(v,true);
        }
        else if (arg=="--ooc-mib") { o.ooc_mib=integer(value(),true); }
#endif
        else if (!arg.starts_with("-") && o.input.empty()) { o.input=arg; }
        else { throw std::runtime_error("unexpected argument "+std::string(arg)); }
    }
#ifdef PSYCLES_PBRT_RENDER
    if (o.devices.backend.empty()) { o.devices.backend="fallback"; }
    if (o.devices.list_devices) { return o; }
    if (!o.inspect && o.exr.empty()) { throw std::runtime_error("rendering requires an explicit --exr path"); }
#endif
    if (o.input.empty()) { throw std::runtime_error("no .pbrt entry supplied"); }
    if (!o.bindings.empty() && o.load.parse_only) { throw std::runtime_error("--bindings requires scene build"); }
    if (!o.trace.empty() && o.inspect) { throw std::runtime_error("--trace requires a render"); }
    if (!o.load.mark_caustics && (o.sppm_volume || o.sppm_stats || o.photons || o.radius || o.volume_radius)) {
        throw std::runtime_error("photon options require --sppm-world");
    }
    if (o.load.mark_caustics && (!o.radius || !o.trace.empty())) {
        throw std::runtime_error("--sppm-world requires --sppm-radius R and a complete path render");
    }
    if (o.volume_radius && !o.sppm_volume) {
        throw std::runtime_error("--sppm-volume-radius requires --sppm-volume");
    }
    std::vector<fs::path> outputs;
    for (const auto &p : {o.report,o.exr,o.png,o.bindings,o.trace}) {
        if (p.empty()) { continue; }
        const auto target=fs::weakly_canonical(p);
        if (std::find(outputs.begin(),outputs.end(),target)!=outputs.end()) {
            throw std::runtime_error("output files must be distinct");
        }
        outputs.push_back(target);
        if (!p.empty() && fs::exists(p) && fs::equivalent(p,o.input)) {
            throw std::runtime_error("output aliases scene file");
        }
        if (p.has_parent_path()) { fs::create_directories(p.parent_path()); }
    }
    return o;
}

std::string quote(std::string_view value) {
    std::string out="\"";
    for (unsigned char ch : value) {
        if (ch=='"' || ch=='\\') { out+='\\'; out+=char(ch); }
        else if (ch<32) {
            constexpr auto hex="0123456789abcdef";
            out+="\\u00"; out+=hex[ch>>4]; out+=hex[ch&15];
        } else { out+=char(ch); }
    }
    return out+'"';
}

#ifdef PSYCLES_PBRT_RENDER
class PbrtPathSink final : public render::PathTraceSink {
public:
    std::optional<render::PathTrace> value;
    void write(const render::PathTrace &v) override { value=v; }
    void save(const fs::path &path,unsigned height) const {
        if (!value) { throw std::runtime_error("missing path trace"); }
        const auto &t=*value;
        std::ofstream out(path,std::ios::binary);
        out << std::setprecision(std::numeric_limits<float>::max_digits10)
            << "{\"schema\":" << quote(render::integrators::transport::trace::name)
            << ",\"version\":" << render::integrators::transport::trace::version
            << ",\"pixel\":[" << t.pixel_x << ',' << height-1u-t.pixel_y << ']'
            << ",\"cycles_y\":" << t.pixel_y << ",\"sample\":" << t.sample << ",\"slots\":[";
        for (std::size_t i=0;i<t.slots.size();++i) {
            if (i) { out << ','; }
            out << '[';
            for (unsigned k=0;k<4u;++k) {
                if (k) { out << ','; }
                const auto x=t.slots[i][k];
                if (std::isfinite(x)) { out << x; } else { out << "null"; }
            }
            out << ']';
        }
        out << "]}\n";
        out.flush();
        if (!out) { throw std::runtime_error("cannot write path trace"); }
    }
};
#endif

struct Measurements {
    unsigned w{},h{},spp{},depth{};
    double load{},compile{},render{},integration{},wall{};
    double min_spp{},max_spp{},mean{},peak{},peak_vram_mib{};
    bool finite{},complete{};
    std::optional<Mat4f> pbrt_camera_to_world;
    unsigned x0{},y0{},crop_w{},crop_h{},time_samples{};
    std::string error;
};

void report(const Options &o,const PbrtLoadResult &r,const Measurements &m) {
    const auto &f=r.settings;
    const auto &s=r.stats;
    std::cout << "PBRT input=" << o.input << " camera=" << f.camera
              << " parsed=" << r.parsed << " assets=" << r.assets_ok << " built=" << r.built
              << " shapes=" << s.shapes << " triangles=" << s.triangles << " spans=" << s.spans
              << " placements=" << s.placements << " materials=" << s.materials
              << " analytic=" << s.lights << " area=" << s.area_lights << " infinite=" << s.infinite_lights
              << " media=" << s.media << " load_s=" << m.load << " rss_mib=" << peak_mib() << std::endl;
    if (o.report.empty()) { return; }
    std::ofstream out(o.report);
    if (!out) { throw std::runtime_error("cannot create report "+o.report.string()); }
    out << std::boolalpha << std::setprecision(10)
        << "{\n \"entry\":" << quote(fs::absolute(o.input).generic_string())
        << ",\"parsed\":" << r.parsed << ",\"assets_ok\":" << r.assets_ok << ",\"built\":" << r.built
        << ",\"load_ok\":" << r.ok << ",\"error\":" << quote(m.error)
        << ",\n \"camera\":" << quote(f.camera) << ",\"film\":" << quote(f.film)
        << ",\"integrator\":" << quote(f.integrator) << ",\"sampler\":" << quote(f.sampler)
        << ",\"effective_sampler\":" << quote(f.sampler_label())
        << ",\"filter\":" << quote(f.filter) << ",\"color_space\":" << quote(f.color_space)
        << ",\"filter_radius\":" << f.filter_radius
        << ",\"filter_sigma\":" << (f.filter=="gaussian" ? f.filter_sigma : 0.f)
        << ",\"source_width\":" << f.width << ",\"source_height\":" << f.height
        << ",\"source_spp\":" << f.samples << ",\"source_depth\":" << f.max_depth
        << ",\"film_exposure\":" << f.exposure << ",\"source_output\":" << quote(f.output_name)
        << ",\"sensor_max_component\":";
    if (f.sample_limit) { out << f.sample_limit->max_component; } else { out << "null"; }
    out << ",\"sensor\":" << quote(f.sensor)
        << ",\"white_balance_kelvin\":" << f.white_balance
        << ",\"sensor_interpolated\":" << (f.interpolated_calibration ? "true" : "false")
        << ",\"sensor_limit_space\":" << (f.sample_limit ? quote(f.sensor) : "null")
        << ",\"gbuffer_requested\":" << o.gbuffer
        << ",\"gbuffer_reference_space\":" << quote(f.gbuffer_coordinate_system)
        << ",\"frame_capacity_override\":" << o.frame_capacity.value_or(0u)
        << ",\"adaptive_capacity\":" << o.adaptive_capacity;
    if (m.pbrt_camera_to_world) {
        if (o.gbuffer) { out << ",\"gbuffer_space\":\"world\""; }
        out << ",\"pbrt_camera_to_world\":[";
        for (unsigned i=0;i<16;++i) {
            if (i) { out << ','; }
            out << m.pbrt_camera_to_world->elements[i];
        }
        out << ']';
    }
    out << ",\n \"stats\":{\"directives\":" << s.directives << ",\"shapes\":" << s.shapes
        << ",\"meshes\":" << s.meshes << ",\"vertices\":" << s.vertices
        << ",\"largest_mesh_triangles\":" << s.largest_mesh_triangles
        << ",\"second_mesh_triangles\":" << s.second_mesh_triangles
        << ",\"largest_mesh_vertices\":" << s.largest_mesh_vertices
        << ",\"mesh_block_triangles\":" << o.load.mesh_block_triangles
        << ",\"spatial_mesh_blocks\":" << (o.load.spatial_mesh_blocks ? "true":"false")
        << ",\"source_vertices\":" << s.source_vertices
        << ",\"source_largest_mesh_triangles\":" << s.source_largest_mesh_triangles
        << ",\"split_shapes\":" << s.split_shapes
        << ",\"persistent_vertices\":" << s.persistent_vertices
        << ",\"persistent_triangles\":" << s.persistent_triangles
        << ",\"curve_geometries\":" << s.curve_geometries
        << ",\"volume_grids\":" << s.volume_grids << ",\"volume_instances\":" << s.volume_instances
        << ",\"volume_payload_bytes\":" << s.volume_payload_bytes
        << ",\"volume_instance_bytes\":" << s.volume_instance_bytes
        << ",\"triangles\":" << s.triangles << ",\"strands\":" << s.strands << ",\"spans\":" << s.spans
        << ",\"definitions\":" << s.definitions << ",\"instance_uses\":" << s.instance_uses
        << ",\"placements\":" << s.placements << ",\"materials\":" << s.materials
        << ",\"authored_materials\":" << s.authored_materials << ",\"authored_textures\":" << s.authored_textures
        << ",\"images\":" << s.textures << ",\"source_lights\":" << s.authored_lights
        << ",\"analytic_lights\":" << s.lights << ",\"area_shapes\":" << s.area_lights
        << ",\"infinite_lights\":" << s.infinite_lights << ",\"media\":" << s.media << "}"
        << ",\n \"features\":{";
    bool first=true;
    for (const auto &[name,n] : s.features) { out << (first ? "":",") << quote(name) << ":" << n; first=false; }
    out << "},\n \"dependencies\":[";
    first=true;
    for (const auto &p : r.dependencies) { out << (first ? "":",") << quote(p.generic_string()); first=false; }
    out << "]";
    auto array=[&](std::string_view key, const auto &a) {
        out << ",\n " << quote(key) << ":[";
        bool initial=true;
        for (const auto &msg : a) { out << (initial ? "":",") << quote(msg); initial=false; }
        out << "]";
    };
    out << ",\n \"mesh_blocks\":[";
    for (std::size_t i=0;i<r.mesh_blocks.size();++i) {
        const auto &block=r.mesh_blocks[i];
        if (i) { out << ','; }
        out << "{\"source_shape\":" << block.shape << ",\"geometry\":" << block.geometry
            << ",\"first_triangle\":" << block.first_triangle << ",\"triangles\":" << block.triangles;
        if (!block.source_runs.empty()) {
            out << ",\"source_runs\":[";
            for (const auto &r:block.source_runs) {
                if (r.local) { out << ','; }
                out << '[' << r.local << ',' << r.source << ']';
            }
            out << ']';
        }
        out << '}';
    }
    out << ']';
    out << ",\n \"sensor_limit_disabled\":" << (o.skip_sample_limit ? "true":"false")
        << ",\"sensor_limit_mode\":" << quote(o.skip_sample_limit || !f.sample_limit ? "off" :
                                               o.limit_mode)
        << ",\"sensor_limit_override\":" << (o.load.max_component_value ? "true":"false")
        << ",\"sppm_world\":" << (o.load.mark_caustics ? "true":"false");
    if (o.load.mark_caustics) {
        out << ",\"sppm_photons\":" << o.photons << ",\"sppm_radius\":" << o.radius
            << ",\"sppm_volume\":" << (o.sppm_volume ? "true":"false")
            << ",\"sppm_volume_radius\":" << (o.volume_radius ? o.volume_radius:o.radius);
    }
    out << ",\n \"multi_ggx\":" << (o.load.multi_ggx ? "true":"false");
    array("missing",r.missing); array("diagnostics",r.diagnostics); array("approximations",r.approximations);
#ifdef PSYCLES_PBRT_RENDER
    out << ",\n \"backend\":" << quote(o.devices.backend) << ",\"spectrum\":" << quote(o.spectrum)
        << ",\"seed\":" << o.seed << ",\"exr\":" << quote(o.exr.generic_string());
#endif
    out << ",\n \"window\":[" << m.x0 << "," << m.x0+m.crop_w << "," << m.y0 << "," << m.y0+m.crop_h << "]"
        << ",\"shutter_samples\":" << m.time_samples
        << ",\n \"width\":" << m.w << ",\"height\":" << m.h << ",\"spp\":" << m.spp
        << ",\"max_depth\":" << m.depth
        << ",\"depth_includes_direct\":true"
        << ",\"min_spp\":" << m.min_spp << ",\"max_spp\":" << m.max_spp
        << ",\"mean_rgb\":" << m.mean << ",\"peak_rgb\":" << m.peak
        << ",\"finite\":" << m.finite << ",\"complete\":" << m.complete
        << ",\n \"load_s\":" << m.load << ",\"compile_s\":" << m.compile << ",\"render_s\":" << m.render
        << ",\"integration_s\":" << m.integration << ",\"wall_s\":" << m.wall
        << ",\"peak_rss_mib\":" << peak_mib() << ",\"peak_vram_mib\":" << m.peak_vram_mib << "\n}\n";
    if (!out) { throw std::runtime_error("report write failed"); }
}

#ifdef PSYCLES_PBRT_RENDER
Mat4f shutter_transform(const std::vector<MotionTransformKey> &keys,float u) {
    const auto &a=keys.front(),&b=keys.back();
    if (keys.size()!=2 || a.time>=b.time) { throw std::runtime_error("invalid PBRT motion keys"); }
    Mat4f out=a.transform;
    for (unsigned i=0;i<12u;++i) {
        if (a.transform.elements[i]!=b.transform.elements[i]) {
            throw std::runtime_error("rotation and scale motion require decomposed affine interpolation");
        }
    }
    const auto v=std::clamp((u-a.time)/(b.time-a.time),0.f,1.f);
    for (unsigned i=12;i<15;++i) {
        out.elements[i]=std::lerp(a.transform.elements[i],b.transform.elements[i],v);
    }
    return out;
}
void render_scene(const char *program,Options &o,const PbrtFilmSettings &f,
            const SceneSnapshot &scene,Measurements &m) {
    using namespace psycles::render;
    m.w=o.width.value_or(f.width); m.h=o.height.value_or(f.height);
    if (o.width && !o.height) { m.h=std::max(1u,unsigned(std::round(double(m.w)*f.height/f.width))); }
    if (o.height && !o.width) { m.w=std::max(1u,unsigned(std::round(double(m.h)*f.width/f.height))); }
    m.spp=o.samples.value_or(f.samples); m.depth=o.depth.value_or(f.max_depth);
    RenderSettings settings;
    settings.full_extent={m.w,m.h};
    const auto pixel=[](float u,unsigned n){return unsigned(std::ceil(std::clamp(u,0.f,1.f)*n));};
    const auto bounds=o.bounds.value_or(std::array<unsigned,4>{
        pixel(f.crop.x,m.w),pixel(f.crop.y,m.w),pixel(f.crop.z,m.h),pixel(f.crop.w,m.h)});
    const auto [x,xmax,y,ymax]=bounds;
    if (x>=xmax || y>=ymax || xmax>m.w || ymax>m.h) { throw std::runtime_error("pixel bounds outside film"); }
    settings.window={x,y,xmax-x,ymax-y};
    m.x0=x; m.y0=y; m.crop_w=xmax-x; m.crop_h=ymax-y;
    if (!settings.window.width || !settings.window.height) { throw std::runtime_error("crop has no pixels"); }
    settings.seed=o.seed;
    if (!o.skip_sample_limit && f.sample_limit) {
        settings.sample_limit=f.sample_limit;
        if (o.limit_mode=="consistent") {
            if (!(f.sample_limit->max_component>0.f)) {
                throw std::runtime_error("consistent sensor response requires maxcomponentvalue > 0");
            }
            settings.sample_limit->mode=FilmSampleLimit::Mode::consistent;
        } else if (o.limit_mode=="hue") {
            settings.sample_limit->mode=FilmSampleLimit::Mode::hue;
        }
    }
    if (o.load.mark_caustics && settings.sample_limit) {
        throw std::runtime_error(
            "SPPM cannot mix the progressive estimate with Film maxcomponentvalue. "
            "Use --no-sample-limit for both PT and SPPM to compare unclamped transport.");
    }
    if (f.filter=="gaussian") {
        settings.pixel_filter=PixelFilter::edge_subtracted_gaussian;
        settings.filter_width=f.filter_radius;
        settings.filter_sigma=f.filter_sigma;
    } else {
        settings.pixel_filter=PixelFilter::box;
        settings.filter_width=2.f*f.filter_radius;
    }
    auto &it=settings.integrator;
    it.max_bounces=it.diffuse_bounces=it.glossy_bounces=it.transmission_bounces=it.volume_bounces=m.depth;
    // PBRT tests depth++ >= maxDepth before sampling direct illumination.
    it.maximum_bounces_include_direct=true;
    it.min_bounces=std::min(m.depth,2u);
    it.transparent_max_bounces=64u;
    it.film_exposure=f.exposure;
    it.light_sampling_threshold=0.f;
    it.caustics_solver.clear();
    if (o.load.mark_caustics) {
        it.integrator_config.plugin_name="sppm";
        it.sppm={.photons_per_iteration=o.photons,.initial_radius=o.radius,
                 .statistics=o.sppm_stats,.volume=o.sppm_volume,.volume_radius=o.volume_radius,
                 .ris_candidates=1u,.guiding=false,.environment_only=true};
    }
    it.nee_ris_candidates=1u;
    it.use_light_tree=true;
    if (f.sampler=="independent" || f.sampler=="pmj02bn") { it.sampler.plugin_name=f.sampler; }
    if (o.spectrum!="srgb" && o.spectrum!="xyz3" && o.spectrum!="hero_4") {
        throw std::runtime_error("expected --spectrum srgb, xyz3 or hero_4");
    }
    it.spectrum.plugin_name=o.spectrum;
    if (f.detector) {
        if (it.spectrum.plugin_name!="xyz3" && it.spectrum.plugin_name!="hero_4") {
            throw std::runtime_error("a spectral film detector requires --spectrum xyz3 or hero_4");
        }
        it.spectrum.detector=f.detector;
        std::cout<<"PBRT detector="<<f.sensor<<" whitebalance="<<f.white_balance
                 <<" calibrated="<<(f.interpolated_calibration ? "interpolated" : "tabulated")
                 <<" measured="<<!f.detector->sensitivity.empty()<<'\n';
    }
    settings.passes={{.kind=PassKind::combined,.name="Combined",.channels=4u},
                     {.kind=PassKind::sample_count,.name="SampleCount",.channels=1u}};
    if (o.load.mark_caustics) {
        settings.passes.push_back({.kind=PassKind::sppm_caustic,.name="SPPM",.channels=3u});
        if (o.sppm_volume) {
            settings.passes.push_back({.kind=PassKind::sppm_volume_caustic,.name="SPPMVolume",.channels=3u});
        }
    }
    if (o.gbuffer) {
        // First accepted surface attributes. Positions and normals use
        // world coordinates. P.A stores fractional surface coverage.
        settings.passes.push_back({.kind=PassKind::position,.name="P",.channels=4u});
        settings.passes.push_back({.kind=PassKind::geometric_normal,.name="N",.channels=3u});
        settings.passes.push_back({.kind=PassKind::normal,.name="Ns",.channels=3u});
        settings.passes.push_back({.kind=PassKind::albedo,.name="Albedo",.channels=3u});
    }
    const auto &camera=scene.cameras.at(*scene.active_camera);
    if (const auto &lens = camera.model.compound_lens; lens && lens->program) {
        if (lens->needs_wavelength() && o.spectrum == "srgb") {
            throw std::runtime_error("a wavelength-dependent lens requires --spectrum xyz3 or hero_4");
        }
        const auto &key = lens->program->key;
        std::cout << "PBRT optical prescription layout=" << key.version
                  << " surfaces=" << key.shapes.size() << " modes=" << key.modes.size()
                  << " pupil_guide=" << key.guided
                  << " packet_attenuation=" << key.packet_attenuation << '\n';
    }
    if (camera.motion.empty()) {
        m.pbrt_camera_to_world=camera.transform;
        for (unsigned i=8;i<11;++i) { m.pbrt_camera_to_world->elements[i]*=-1.f; }
    } else if (o.gbuffer) {
        throw std::runtime_error("GBuffer transform export requires a static camera");
    }
    const auto before=Clock::now();
    EngineConfig config;
    if (o.frame_capacity) { config.wavefront_frame_capacity=*o.frame_capacity; }
    config.adaptive_wavefront_capacity=o.adaptive_capacity;
    if (!o.scheduler.empty()) {
        const auto scheduler=parse_path_scheduler(o.scheduler);
        if (!scheduler) { throw std::runtime_error("unknown scheduler"); }
        config.scheduler=*scheduler;
    }
    if (o.vt_mib || o.vt_auto) {
        config.virtual_texture_cache.enabled=true;
        config.virtual_texture_cache.gpu_cache_budget_bytes=std::uint64_t(o.vt_mib)<<20u;
        config.virtual_texture_cache.report_stats=true;
    }
    if (o.ooc_mib) {
        config.ooc_accel_cache.enabled=true;
        config.ooc_accel_cache.gpu_budget_bytes=std::uint64_t(o.ooc_mib)<<20u;
        config.ooc_accel_cache.report_stats=true;
    }
    apply_psycles_env_overrides(config);
    std::shared_ptr<PbrtPathSink> trace;
    if (!o.trace.empty()) {
        const auto [tx,ty,ts]=o.trace_at;
        if (tx<x || tx>=xmax || ty<y || ty>=ymax || ts>=m.spp) {
            throw std::runtime_error("trace lies outside sample or film window");
        }
        trace=std::make_shared<PbrtPathSink>();
        config.path_trace=PathTraceRequest{tx,m.h-1u-ty,ts,trace};
    }
    auto device=o.devices.create_device(program);
    std::optional<apps::VramPeakMonitor> memory;
    if (o.devices.backend!="fallback" && o.devices.backend!="simd") { memory.emplace(device,o.exr,true); }
    // Luisa accepts static transforms. For translation motion, integrate
    // coherent, stratified shutter samples preserving global sample IDs.
    // This changes spatial noise correlation, never placement coverage.
    const auto animated=[](const auto &items){
        return std::any_of(items.begin(),items.end(),[](const auto &item){return !item.second.motion.empty();});
    };
    const auto motion=animated(scene.instances) || animated(scene.cameras);
    config.batch_film=apps::batch_film(o.film_tile,m.spp,!motion);
    Engine renderer{luisa::compute::Device{device.impl_shared()},config};
    if (motion && o.load.mark_caustics) {
        throw std::runtime_error("progressive photon estimates require static transforms");
    }
    if (motion && trace) { throw std::runtime_error("path trace diagnostics require static transforms"); }
    std::optional<SceneSnapshot> slice;
    if (motion) {
        slice.emplace(scene);
        std::cerr << "PBRT motion: coherent shutter strata, one geometry update per sample" << std::endl;
    }
    // A translated scene uses a fresh session for each shutter stratum.
    // The sink already includes the exposure, so these sensor rows apply
    // directly to each stratum. Final normalization still happens once.
    std::optional<FilmSampleLimit> temporal_limit;
    std::vector<float> retained;
    std::vector<std::array<float,4>> excess;
    if (motion && settings.sample_limit && settings.sample_limit->mode!=FilmSampleLimit::Mode::sensor) {
        temporal_limit=settings.sample_limit;
        settings.sample_limit.reset();
    }
    const auto sensor=[](const FilmSampleLimit &limit,const float *v) {
        const auto channel=[&](Vec3f row) {
            return std::max(0.f,row.x*v[0]+row.y*v[1]+row.z*v[2]);
        };
        return psycles::render::sensors::Sensor<float>{channel(limit.red),channel(limit.green),channel(limit.blue)};
    };
    const auto luma=[](const float *v) {
        return psycles::render::sensors::luminance(v[0],v[1],v[2]);
    };
    const psycles::render::sensors::HostSelect pick;
    std::mt19937 shutter(o.seed ^ 0x3b281f4bu);
    io::MemoryOutputSink sink;
    std::vector<io::PassImage> sum;
    m.time_samples=motion ? m.spp:1u;
    m.compile=elapsed(before);
    for (unsigned i=0;i<m.time_samples;++i) {
        const auto stage=Clock::now();
        if (motion) {
            const auto u=(float(i)+std::generate_canonical<float,24>(shutter))/float(m.spp);
            auto update=[&](const auto &source,auto &out){
                for (const auto &[id,x]:source) {
                    if (x.motion.empty()) { continue; }
                    auto &dst=out.at(id);
                    dst.transform=shutter_transform(x.motion,u);
                    dst.motion.clear();
                }
            };
            update(scene.instances,slice->instances);
            update(scene.cameras,slice->cameras);
        }
        auto compiled=renderer.compile_scene(motion ? *slice:scene,settings);
        for (const auto &d : compiled.diagnostics) { std::cerr << d.message << '\n'; }
        if (!compiled.ok() || !compiled.scene) { throw std::runtime_error("scene compilation failed"); }
        auto session=renderer.create_session(*compiled.scene,settings);
        if (!session) { throw std::runtime_error("render session failed"); }
        m.compile+=elapsed(stage);
        if (i==0) {
            std::cout << "PBRT rendering " << m.w << 'x' << m.h << " spp=" << m.spp
                      << " depth=" << m.depth << " compile_s=" << m.compile << std::endl;
        }
        const auto begin=Clock::now();
        if (!session->render_samples({.first=i,.count=motion ? 1u:m.spp,.offset=0u,.total=m.spp},sink) ||
            sink.cancelled()) { throw std::runtime_error("render did not finish"); }
        m.render+=elapsed(begin);
        if (const auto timings=session->last_render_timings()) { m.integration+=timings->integration_seconds; }
        if (motion) {
            if (!i) {
                sum=sink.images();
                if (!temporal_limit) { continue; }
            }
            for (auto &dst:sum) {
                const auto *src=sink.find(dst.pass.kind);
                if (!src || src->pixels.size()!=dst.pixels.size()) {
                    throw std::runtime_error("missing temporal pass");
                }
                if (!temporal_limit || dst.pass.kind!=PassKind::combined) {
                    if (!i) { continue; }
                    for (std::size_t j=0;j<dst.pixels.size();++j) { dst.pixels[j]+=src->pixels[j]; }
                    continue;
                }
                if (src->channels!=4u || src->pixels.size()%4u!=0u) {
                    throw std::runtime_error("invalid temporal Combined");
                }
                if (!i) { std::fill(dst.pixels.begin(),dst.pixels.end(),0.f); }
                const auto &limit=*temporal_limit;
                const auto count=dst.pixels.size()/4u;
                const bool consistent=limit.mode==FilmSampleLimit::Mode::consistent;
                if (!i && consistent) { excess.resize(count); }
                if (!i && !consistent) { retained.assign(count,-1.f); }
                for (std::size_t j=0;j<count;++j) {
                    const auto *v=&src->pixels[4u*j];
                    auto *b=&dst.pixels[4u*j];
                    const auto scale=psycles::render::sensors::scale_to_limit(
                        psycles::render::sensors::peak(sensor(limit,v),pick),limit.max_component,pick);
                    if (consistent) {
                        auto &r=excess[j];
                        const auto old=sensor(limit,r.data());
                        const float n=float(i+1u);
                        float delta[3];
                        for (auto c=0u;c<3u;++c) {
                            delta[c]=(1.f-scale)*v[c];
                            r[c]+=(delta[c]-r[c])/n;
                        }
                        r[3]=psycles::render::sensors::add_moment(r[3],old,sensor(limit,delta),
                            psycles::render::sensors::peak(sensor(limit,r.data()),pick),n,pick);
                        for (auto c=0u;c<3u;++c) { b[c]+=scale*v[c]; }
                    } else {
                        retained[j]=psycles::render::sensors::retained_luminance(
                            retained[j],luma(b),luma(v),scale,pick);
                        for (auto c=0u;c<3u;++c) { b[c]+=v[c]; }
                    }
                    b[3]+=v[3];
                }
            }
        }
    }
    if (trace) { trace->save(o.trace,m.h); }
    if (memory) { m.peak_vram_mib=memory->peak_vram_mib(); }
    for (auto &dst:sum) {
        if (temporal_limit && dst.pass.kind==PassKind::combined) {
            const auto &limit=*temporal_limit;
            for (std::size_t j=0;j<excess.size();++j) {
                auto *v=&dst.pixels[4u*j];
                const auto &r=excess[j];
                const float n=float(m.spp);
                const float b[3]={v[0]/n,v[1]/n,v[2]/n};
                const auto w=psycles::render::sensors::recovery_weight(
                    sensor(limit,b),sensor(limit,r.data()),r[3],n,pick);
                for (auto c=0u;c<3u;++c) { v[c]+=(w*n)*r[c]; }
            }
            for (std::size_t j=0;j<retained.size();++j) {
                auto *v=&dst.pixels[4u*j];
                const auto gain=psycles::render::sensors::pixel_gain(retained[j],luma(v),
                    psycles::render::sensors::peak(sensor(limit,v),pick),limit.max_component*float(m.spp),pick);
                for (auto c=0u;c<3u;++c) { v[c]*=gain; }
            }
        }
        if (dst.pass.kind!=PassKind::sample_count) {
            for (auto &v:dst.pixels) { v/=float(m.spp); }
        }
    }
    const auto &images=motion ? sum:sink.images();
    const auto find=[&](PassKind kind)->const io::PassImage * {
        for (const auto &im:images) { if (im.pass.kind==kind) { return &im; } }
        return nullptr;
    };
    const auto *image=find(PassKind::combined);
    const auto *counts=find(PassKind::sample_count);
    if (!image || !counts || image->channels!=4u || counts->pixels.empty()) {
        throw std::runtime_error("missing Combined or SampleCount");
    }
    m.min_spp=double(m.spp);
    m.finite=std::all_of(image->pixels.begin(),image->pixels.end(),[](float x){return std::isfinite(x);});
    if (!m.finite) { throw std::runtime_error("nonfinite Combined pass"); }
    if (o.load.mark_caustics) {
        for (auto kind:{PassKind::sppm_caustic,PassKind::sppm_volume_caustic}) {
            if (kind==PassKind::sppm_volume_caustic && !o.sppm_volume) { continue; }
            const auto *pass=find(kind);
            if (!pass || pass->channels!=3u || pass->pixels.size()!=std::size_t(m.w)*m.h*3 ||
                !std::all_of(pass->pixels.begin(),pass->pixels.end(),[](float x){return std::isfinite(x);})) {
                m.finite=false;
                throw std::runtime_error("missing or nonfinite SPPM pass");
            }
        }
    }
    if (o.gbuffer) {
        for (auto kind:{PassKind::position,PassKind::geometric_normal,PassKind::normal,PassKind::albedo}) {
            const auto *pass=find(kind);
            if (!pass || pass->pixels.empty() ||
                !std::all_of(pass->pixels.begin(),pass->pixels.end(),[](float v){return std::isfinite(v);})) {
                m.finite=false;
                throw std::runtime_error("missing or nonfinite GBuffer pass");
            }
        }
    }
    std::uint64_t n{};
    for (std::size_t i=0;i<counts->pixels.size();++i) {
        const auto x0=i%counts->extent.width, y0=i/counts->extent.width;
        if (counts->extent.width==m.w && counts->extent.height==m.h &&
            (x0<x || x0>=x+settings.window.width || y0<y || y0>=y+settings.window.height)) { continue; }
        m.min_spp=std::min(m.min_spp,double(counts->pixels[i]));
        m.max_spp=std::max(m.max_spp,double(counts->pixels[i]));
        if (counts->pixels[i]!=float(m.spp)) { throw std::runtime_error("incorrect SampleCount"); }
        for (unsigned c=0;c<3;++c) {
            const double value=image->pixels.at(i*4u+c);
            m.mean+=value;
            m.peak=std::max(m.peak,value);
        }
        ++n;
    }
    if (n!=std::uint64_t(settings.window.width)*settings.window.height) { throw std::runtime_error("incomplete pass"); }
    m.mean/=double(3u*n);
    [[maybe_unused]] auto output_zone = psycles::platform::host_profiler::zone("psycles.app.write_output");
#ifdef PSYCLES_WITH_OPENIMAGEIO
    std::string error;
    if (!io::write_multilayer_exr(images,o.exr,"ViewLayer",&error)) { throw std::runtime_error(error); }
    if (!o.png.empty()) {
        const auto w=image->extent.width,h=image->extent.height;
        auto file=OIIO::ImageOutput::create(o.png.string());
        if (!file || !file->open(o.png.string(),OIIO::ImageSpec(int(w),int(h),3,OIIO::TypeDesc::UINT8))) {
            throw std::runtime_error("cannot create PNG");
        }
        std::vector<std::uint8_t> row(std::size_t(w)*3u);
        for (unsigned j=0;j<h;++j) {
            for (unsigned i=0;i<w;++i) {
                auto p=image->pixels.data()+4u*(std::size_t(j)*w+i);
                auto col=io::linear_rgb_to_srgb8(p[0],p[1],p[2],1.f,{});
                std::copy(col.begin(),col.end(),row.begin()+3u*i);
            }
            if (!file->write_scanline(int(j),0,OIIO::TypeDesc::UINT8,row.data())) { throw std::runtime_error(file->geterror()); }
        }
        if (!file->close()) { throw std::runtime_error(file->geterror()); }
    }
#else
    throw std::runtime_error("EXR output requires OpenImageIO");
#endif
    m.complete=true;
    std::cout << "PBRT finite render_s=" << m.render << " integration_s=" << m.integration
              << " mean_rgb=" << m.mean << " peak_rgb=" << m.peak << " spp=" << m.min_spp << ".." << m.max_spp
              << " exr=" << o.exr << std::endl;
}
#endif
} // namespace

int main(int argc,char **argv) try {
    const auto start=Clock::now();
    auto o=parse(argc,argv);
#ifdef PSYCLES_PBRT_RENDER
    if (!o.inspect || o.devices.list_devices) {
        if (!o.devices.prepare(argv[0])) { return 1; }
        if (o.devices.list_devices) { return 0; }
    }
#endif
    std::cout << "PBRT_MULTI_GGX=" << (o.load.multi_ggx ? 1 : 0) << '\n';
    PbrtSceneSession frontend;
    Measurements m;
    o.load.bump_samples=o.samples.value_or(0u);
    auto result = [&] {
#ifdef PSYCLES_PBRT_RENDER
        [[maybe_unused]] auto zone = psycles::platform::host_profiler::zone("psycles.app.load_pbrt");
#endif
        return frontend.load_pbrt_file(o.input,o.load);
    }();
    m.load=elapsed(start);
    for (const auto &msg:result.diagnostics) { std::cerr << msg << '\n'; }
    for (const auto &msg:result.approximations) { std::cerr << "Translation: " << msg << '\n'; }
    for (const auto &msg:result.missing) { std::cerr << "Missing: " << msg << '\n'; }
    for (const auto &asset:result.dependencies) {
        for (const auto &out:{o.exr,o.png,o.report,o.bindings,o.trace}) {
            if (!out.empty() && fs::exists(out) && fs::exists(asset) && fs::equivalent(out,asset)) {
                throw std::runtime_error("refusing to overwrite a scene dependency");
            }
        }
    }
    if (result.ok && !o.bindings.empty()) {
        apps::pbrt::audit::bindings(o.bindings,frontend.snapshot(),quote);
    }
#ifdef PSYCLES_PBRT_RENDER
    if (result.ok && !o.inspect) {
        try { render_scene(argv[0],o,result.settings,frontend.snapshot(),m); }
        catch (const std::exception &e) { m.error=e.what(); std::cerr << m.error << '\n'; }
    }
#endif
    m.wall=elapsed(start);
    report(o,result,m);
    return result.ok && (o.inspect || m.complete) ? 0:1;
} catch (const std::exception &e) {
    std::cerr << "PBRT load error: " << e.what() << '\n';
    return 1;
}
