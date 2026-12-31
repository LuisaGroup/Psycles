#include "import.h"

#include <algorithm>
#include <array>
#include <numbers>

#if defined(PSYCLES_SMARAY_HAS_YYJSON)
#include <memory>
#include <yyjson.h>
#endif

namespace psycles::adapter::smaray {
namespace detail {

Graph Import::read_graph() {
    Graph graph;
    graph.root = r.string();
    for (auto n = r.count(40); n; --n) {
        const auto name = r.string();
        auto [it, inserted] = graph.nodes.try_emplace(name);
        if (!inserted) { r.fail("duplicate graph node " + name); }
        auto &node = it->second;
        node.type = r.string();
        for (auto i = r.count(12); i; --i) {
            const auto key = r.string();
            const auto type = r.u32();
            Parameter value;
            switch (type) {
                case 0: value = r.scalar<std::int32_t>(); break;
                case 1: value = r.f32(); break;
                case 2: case 3: case 4: value = r.scalar<Vec4f>(); break;
                case 6: value = r.string(); break;
                case 5: case 7: case 8: case 9: case 10: break;
                default: r.fail("unknown graph parameter type " + std::to_string(type));
            }
            if (!node.parameters.emplace(key, std::move(value)).second) {
                r.fail("duplicate input " + name + "." + key);
            }
        }
        for (auto i = r.count(32); i; --i) {
            const auto key = r.string();
            const auto input = r.string();
            Link source{r.string(), r.string()};
            if (key != input) { warn("input link alias", name + "." + key); }
            if (!node.inputs.emplace(key, std::move(source)).second) {
                r.fail("duplicate input link " + name + "." + key);
            }
        }
        // Output links are redundant. Input links describe every fan-out edge.
        for (auto i = r.count(32); i; --i) {
            for (unsigned j = 0; j < 4; ++j) { (void)r.string(); }
        }
    }
    if (!graph.root.empty() && !graph.nodes.contains(graph.root)) {
        r.fail("shader root absent " + graph.root);
    }
    return graph;
}

void Import::read_camera(CameraId id) {
    CameraDesc c;
    c.name = r.string();
    const float lens = r.f32();
    (void)r.f32(); // radius
    const float width = r.f32(), height = r.f32();
    c.near_clip = r.f32() * options.meters_per_unit;
    c.far_clip = r.f32() * options.meters_per_unit;
    if (!(lens > 0.f && width > 0.f && height > 0.f && c.near_clip >= 0.f &&
          c.far_clip > c.near_clip && std::isfinite(lens + width + height + c.far_clip))) {
        r.fail("invalid optics " + c.name);
    }
    c.sensor = CameraSensor{lens, width, height};
    c.horizontal_field_of_view = 2.f * std::atan(width / (2.f * lens));
    c.field_of_view = 2.f * std::atan(height / (2.f * lens));
    auto sample = [&](float scale = 1.f) {
        auto a = vec3();
        if (auto b = vec3(); b != a) { warn("camera motion uses first sample", c.name); }
        if (!(std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z))) {
            r.fail("non-finite camera transform " + c.name);
        }
        return to_z_up(a, scale);
    };
    column(c.transform, 3, sample(options.meters_per_unit));
    column(c.transform, 2, sample(-1.f));
    column(c.transform, 0, sample());
    column(c.transform, 1, sample());
    if (r.scalar<Vec4f>() != Vec4f{0, 0, 1, 1}) { warn("camera frame crop unsupported", c.name); }
    const float fstop = r.f32();
    c.focal_distance = r.f32() * options.meters_per_unit;
    if (r.u32() != 0u) {
        if (!(fstop > 0.f)) { r.fail("invalid camera f-stop"); }
        c.aperture_radius = lens * 0.0005f / fstop;
        warn("custom aperture curve and distance unsupported", c.name);
    }
    if (r.u32() != 0u) { c.projection = CameraProjection::panorama; }
    switch (r.u32()) {
        case 1: c.sensor_fit = CameraSensorFit::horizontal; break;
        case 2: c.sensor_fit = CameraSensorFit::vertical; break;
        default:
            c.sensor_fit = CameraSensorFit::automatic;
            warn("film fit approximated by automatic fit", c.name);
    }
    (void)r.f32();
    (void)r.f32();
    c.aperture_blades = r.u32();
    if (!cameras.emplace(c.name, id).second) { r.fail("duplicate camera " + c.name); }
    delta.emplace<UpsertCamera>(id, std::move(c));
}

void Import::read_light(LightId id) {
    LightDesc light;
    light.name = r.string();
    auto type = r.u32();
    light.color = vec3();
    light.power = r.f32();
    if (r.f32() > 0.f) { warn("light color temperature unsupported", light.name); }
    if (r.flag()) { warn("per-light volume flag unsupported", light.name); }
    light.cast_shadow = r.flag();
    const bool procedural = r.flag(), spot = r.flag();
    light.spot_angle = r.f32() * (std::numbers::pi_v<float> / 180.f);
    light.spot_smooth = r.f32();
    const auto pos = to_z_up(vec3(), options.meters_per_unit);
    const auto backward = to_z_up(vec3(), -1.f);
    auto up = to_z_up(vec3());
    const auto size = vec3();
    (void)r.f32(); // shadow distance
    if (vec3() != Vec3f{}) { warn("shadow tint unsupported", light.name); }
    const auto gains = r.scalar<std::array<float, 7>>();
    if (std::any_of(gains.begin(), gains.begin() + 6, [](float f) { return f != 1.f; })) {
        warn("per-lobe light multipliers unsupported", light.name);
    }
    if (gains.back() == 0.f) { light.visibility_mask &= ~visibility_bit(RayVisibility::camera); }
    else if (gains.back() != 1.f) { warn("partial light visibility unsupported", light.name); }
    (void)r.u32(); // cached hash
    const auto texture = r.string();
    if (!r.string().empty()) { warn("IES profile unsupported", light.name); }
    const auto group = r.string();
    if (!group.empty() && group != "default") { warn("light group unsupported", light.name); }
    for (auto n = r.count(8); n; --n) { warn("light exclusion set unsupported", r.string()); }
    light.is_portal = r.flag();
    const auto graph = read_graph();
    if (type == 3u) {
        Dome sky{light, texture, {.5f,.5f,.5f,1.f},
                 {-backward.x, -backward.y, -backward.z}, up};
        if (dome) { r.fail("multiple skydomes are not supported"); }
        if (!graph.nodes.empty()) {
            const auto &root = graph.nodes.at(graph.root);
            const auto link = root.inputs.find("emission");
            if (link != root.inputs.end()) {
                const auto &n = graph.nodes.at(link->second.node);
                if (n.type != "tex2d") { r.fail("unsupported skydome emission node " + n.type); }
                sky.path = std::get<std::string>(n.parameters.at("texture"));
                if (auto it = n.parameters.find("fallback"); it != n.parameters.end()) {
                    sky.fallback = std::get<Vec4f>(it->second);
                }
            }
            if (root.inputs.size() > (link != root.inputs.end() ? 1u : 0u)) {
                warn("additional skydome input links unsupported", light.name);
            }
        }
        dome = std::move(sky);
        return;
    }
    if (procedural || graph.nodes.size() > 1u) { warn("procedural light graph unsupported", light.name); }
    if (!texture.empty()) { warn("light texture unsupported", texture); }
    column(light.transform, 3, pos);
    constexpr float pi = std::numbers::pi_v<float>;
    const float scale = options.meters_per_unit;
    if (type == 0u) {
        light.type = spot ? LightType::spot : LightType::point;
        if (!(size.x >= 0.f)) { r.fail("invalid point light radius " + light.name); }
        light.size = size.x * scale;
        if (size.x == 0.f) {
            // SMS delta intensity falls off as 1/d^2 in authored scene units.
            // The normalized point light consumes radiant flux in world units.
            light.power *= 4.f * pi * scale * scale;
        } else {
            // SMS finite lights emit constant radiance over the sampled solid
            // angle. Unnormalized Cycles lights take exitance (pi * radiance).
            light.normalize = false;
            light.power *= pi;
        }
    } else if (type == 1u) {
        light.type = LightType::distant;
        if (!(size.x >= 0.f && size.x <= 180.f)) {
            r.fail("invalid distant light angle " + light.name);
        }
        light.angle = size.x * (pi / 180.f);
        // Convert from a cone solid-angle normalization to projected area.
        const float c = std::cos(0.25f * light.angle);
        light.power *= c * c;
    } else if (type == 2u || type == 4u) {
        light.type = LightType::area;
        light.ellipse = type == 4u;
        // Disk size.x is a radius. Rectangles carry two full side lengths.
        light.size = (light.ellipse ? 2.f : 1.f) * size.x * scale;
        light.size_y = light.ellipse ? light.size : size.y * scale;
        if (!(light.size > 0.f && light.size_y > 0.f)) {
            r.fail("invalid area light size " + light.name);
        }
        light.normalize = false;
        light.power *= pi;
    } else {
        warn("unsupported light type " + std::to_string(type), light.name);
        return;
    }
    if (!std::isfinite(light.power) || !std::isfinite(light.size) || !std::isfinite(light.size_y)) {
        r.fail("non-finite light parameters " + light.name);
    }
    if (light.type != LightType::point) {
        const auto cross = [](Vec3f a, Vec3f b) {
            Vec3f v{a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
            const float d = std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
            return d > 0.f ? Vec3f{v.x/d, v.y/d, v.z/d} : Vec3f{};
        };
        const auto right = cross(up, backward);
        if (right == Vec3f{}) { r.fail("invalid light frame " + light.name); }
        column(light.transform, 0, right);
        column(light.transform, 1, cross(backward, right));
        column(light.transform, 2, backward);
    }
    delta.emplace<UpsertLight>(id, std::move(light));
}

// The render configuration follows the geometry in SMS v3. Resolve it
// before publishing the scene. The linear mode consumes the original
// positions, not the exterior controls needed only by uniform splines.
static void resolve_curve_settings(Import &job) {
    if (!job.stats.curve_records || !job.result.render_settings) { return; }
    const auto &json = job.result.render_settings->configuration;
    if (json.empty()) { return; }
#if defined(PSYCLES_SMARAY_HAS_YYJSON)
    std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc{
        yyjson_read(json.data(), json.size(), 0), yyjson_doc_free};
    if (!doc || !yyjson_is_obj(yyjson_doc_get_root(doc.get()))) {
        job.r.fail("invalid SMS render configuration");
    }
    auto *linear = yyjson_obj_get(yyjson_doc_get_root(doc.get()), "linearCurve");
    if (linear && !yyjson_is_bool(linear)) { job.r.fail("linearCurve must be a boolean"); }
    if (!linear || !yyjson_get_bool(linear)) { return; }
    for (auto &command : job.delta.commands) {
        auto *op = std::get_if<UpsertCurveGeometry>(&command);
        if (!op) { continue; }
        auto &g = op->value;
        if (g.basis == CurveBasis::bspline) {
            std::size_t dest = 0;
            for (std::size_t i = 0; i < g.curve_first_key.size(); ++i) {
                const auto first = g.curve_first_key[i];
                const auto end = i + 1 < g.curve_first_key.size() ? g.curve_first_key[i + 1]
                                                                  : g.keys.size();
                g.curve_first_key[i] = static_cast<std::uint32_t>(dest);
                for (std::size_t k = first + 1; k < end - 1; ++k) { g.keys[dest++] = g.keys[k]; }
            }
            g.keys.resize(dest);
        }
        g.basis = CurveBasis::linear;
        g.shape = CurveShape::thick_linear;
        g.linear_radii = false;
    }
#else
    job.r.fail("Smaray curve settings require yyjson");
#endif
}

void Import::read_scene() {
    stats.file_bytes = r.size();
    stats.version = r.u32();
    if (stats.version != 3u) { r.fail("expected SMS version 3"); }
    r.skip(252);
    (void)r.string(); // scene ID
    (void)r.flag(); // force no texture compression
    (void)r.flag(); // enable texture compression
    (void)r.flag(); // locked
    stats.mesh_records = r.count(128);
    for (std::uint64_t i = 0; i < stats.mesh_records; ++i) { read_mesh(GeometryId{i + 1u}); }
    stats.curve_records = r.count(85);
    for (std::uint64_t i = 0; i < stats.curve_records; ++i) {
        read_curves(GeometryId{stats.mesh_records + i + 1u});
    }
    for (const auto &name : options.hidden_objects) {
        if (!hidden.contains(name)) { r.fail("unknown object override " + name); }
    }
    stats.lights = r.count(180);
    for (std::uint64_t i = 0; i < stats.lights; ++i) { read_light(LightId{i + 1u}); }
    stats.materials = r.count(24);
    for (std::uint64_t i = 0; i < stats.materials; ++i) {
        auto name = r.string();
        material(name);
        if (!graphs.emplace(name, read_graph()).second) { r.fail("duplicate material " + name); }
    }
    stats.texture_records = r.count(33);
    for (std::uint64_t i = 0; i < stats.texture_records; ++i) {
        auto name = r.string();
        Texture t{r.u32(), r.u32(), r.u32(), r.flag(), r.u32()};
        t.size = r.count(1, UINT64_MAX);
        t.start = r.position();
        r.skip(t.size);
        if (!textures.emplace(name, t).second) { r.fail("duplicate texture " + name); }
        stats.texture_bytes += t.size;
    }
    stats.cameras = r.count(208);
    for (std::uint64_t i = 0; i < stats.cameras; ++i) { read_camera(CameraId{i + 1u}); }
    if (!options.camera.empty() && !cameras.contains(options.camera)) {
        r.fail("unknown camera " + options.camera);
    }
    if (!cameras.empty()) {
        const auto active = options.camera.empty() ? CameraId{1u} : cameras.at(options.camera);
        delta.emplace<SetActiveCamera>(active);
        if (!pending_subdivision.empty()) {
            for (const auto &cmd : delta.commands) {
                const auto *op = std::get_if<UpsertCamera>(&cmd);
                if (!op || op->id != active) { continue; }
                if (op->value.projection != CameraProjection::perspective) {
                    r.fail("adaptive subdivision requires a perspective camera");
                }
                for (auto &refine : pending_subdivision) { refine(op->value); refine = {}; }
                pending_subdivision.clear();
                break;
            }
        }
    }
    if (!pending_subdivision.empty()) {
        r.fail("adaptive subdivision requires an active camera");
    }
    // Standalone scenes may be followed by an AOV list and render settings.
    if (r.remaining()) {
        const auto count = r.count(8);
        for (std::size_t i = 0; i < count; ++i) { result.aovs.push_back(r.string()); }
        result.diagnostics.push_back("SMS AOV metadata entries " + std::to_string(count));
    }
    if (r.remaining()) {
        auto &s = result.render_settings.emplace();
        s.configuration = r.string();
        s.filter = r.scalar<std::int32_t>();
        s.filter_radius = r.f32();
        s.shadow_bias = r.f32();
        s.depth = r.u32();
        s.color_management = r.flag();
        s.ao_distance = r.f32();
        s.filter_glossy = r.f32();
        s.direct_clamp = r.f32();
        s.indirect_clamp = r.f32();
        s.fog = r.flag();
        s.fog_density = r.f32();
        s.fog_direction = r.f32();
        s.resource_optimization = r.u32();
        s.photon_resolution = r.u32();
        s.photon_guide = r.flag();
        s.infinite_samples = r.flag();
        s.data_format = r.scalar<std::int32_t>();
        s.denoise = r.flag();
        s.bloom = r.flag();
        s.supersampling = r.flag();
        s.lut = r.flag();
        s.bloom_scale = r.f32();
        s.bloom_intensity = r.f32();
        s.bloom_threshold = r.f32();
        if (!std::isfinite(s.filter_radius) || s.filter_radius < 0.f) {
            r.fail("invalid pixel filter radius");
        }
    }
    if (r.remaining()) { r.fail("unrecognized trailing data"); }
    stats.parsed_bytes = r.position();
    resolve_curve_settings(*this);
    build_materials();
    for (const auto &[name, t] : textures) {
        if ((!t.loaded || t.format == 1023u) && !recovered_textures.contains(name)) {
            warn("embedded texture failed in source", name);
        }
    }
    stats.external_textures = recovered_textures.size();
}

} // namespace detail

std::optional<scene::CameraId> SmaraySceneSession::find_camera(std::string_view name) const noexcept {
    const auto it = _cameras.find(name);
    if (it == _cameras.end()) { return {}; }
    return it->second;
}

std::optional<scene::MaterialId> SmaraySceneSession::find_material(std::string_view name) const noexcept {
    const auto it = _materials.find(name);
    if (it == _materials.end()) { return {}; }
    return it->second;
}

SmarayLoadResult SmaraySceneSession::load_sms_file(const std::filesystem::path &path, const SmarayLoadOptions &options) {
    SmarayLoadResult out;
    try {
        if (!(options.meters_per_unit > 0.f && std::isfinite(options.meters_per_unit))) {
            throw std::runtime_error{"invalid SMS meters per unit"};
        }
        if (options.adaptive &&
            (options.control_mesh_only || !options.adaptive->width || !options.adaptive->height ||
             !(options.adaptive->pixel_error > 0.f) || !std::isfinite(options.adaptive->pixel_error))) {
            throw std::runtime_error{"invalid SMS adaptive subdivision options"};
        }
        if (!options.texture_root.empty() && !std::filesystem::is_directory(options.texture_root)) {
            throw std::runtime_error{"invalid SMS texture root"};
        }
        detail::Import job{path, options, out};
        job.read_scene();
        for (const auto &[key, evidence] : job.warnings) {
            out.diagnostics.emplace_back("warning " + key + " (" + std::to_string(evidence.first) +
                                         ") " + evidence.second);
        }
        if (options.strict && !job.warnings.empty()) {
            throw std::runtime_error{"strict SMS import rejected unsupported content"};
        }
        scene::SceneDatabase next;
        const auto applied = next.apply(std::move(job.delta));
        for (const auto &d : applied.diagnostics) { out.diagnostics.push_back(d.message); }
        if (!applied.committed) { return out; }
        _database = std::move(next);
        _materials = std::move(job.materials);
        _cameras = std::move(job.cameras);
        out.ok = true;
    } catch (const std::exception &e) {
        out.diagnostics.push_back(e.what());
    }
    return out;
}

} // namespace psycles::adapter::smaray
