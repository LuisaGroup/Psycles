#include "import.h"
#include <psycles/render/sensors/pixel_filter.h>
#include <psycles/io/lens_prescription.h>
#include "detector.h"

#include <psycles/compiler/graph/core_nodes.h>

#include <limits>

namespace psycles::adapter::pbrt::detail {

void Import::warn(const std::string &s) {
    if (warnings.emplace(s).second) { result.diagnostics.push_back(location + " " + s); }
}

void Import::approximate(const std::string &s) {
    if (approximations.emplace(s).second) { result.approximations.push_back(location + " " + s); }
}

void Import::check(const Params &p, std::string_view kind) {
    for (const auto &[key,v] : p.values) {
        if (!v.used && !v.inherited) {
            fail("unsupported parameter on " + std::string(kind) + " '" + v.type + " " + key + "'");
        }
    }
}

namespace {
std::uint32_t count(const Params &p, std::string_view name, std::uint32_t fallback, bool allow_zero = false) {
    if (const auto *v = p.get(name)) {
        if (v->indices.size() != 1u || v->indices[0] < (allow_zero ? 0 : 1)) {
            throw std::runtime_error("invalid count for " + std::string(name));
        }
        return std::uint32_t(v->indices.front());
    }
    return fallback;
}

Mat4f camera_basis(Mat4f m) {
    // PBRT's image lies along local +Z. The shared camera faces -Z.
    for (unsigned i = 8u; i < 11u; ++i) { m.elements[i] *= -1.f; }
    return m;
}

void load_settings(Import &job) {
    auto &s = job.result.settings;
    const auto &film = job.film.params, &camera = job.camera.params;
    s.color_space = job.film.color_space;
    s.width = count(film,"xresolution",1280u);
    s.height = count(film,"yresolution",720u);
    s.output_name = film.text("filename","pbrt.exr");
    s.iso = film.number("iso",100.f);
    s.shutter_open = camera.number("shutteropen",0.f);
    s.shutter_close = camera.number("shutterclose",1.f);
    if (s.shutter_open > s.shutter_close) { std::swap(s.shutter_open,s.shutter_close); }
    s.exposure = (s.shutter_close-s.shutter_open) * s.iso / 100.f;
    if (s.iso <= 0.f || !std::isfinite(s.exposure)) { job.fail("invalid Film exposure"); }
    configure_detector(s,film.text("sensor","cie1931"),film.number("whitebalance",0.f),
                       job.options.max_component_value ? job.options.max_component_value :
                       film.get("maxcomponentvalue") ?
                           std::optional{film.number("maxcomponentvalue",0.f)} : std::nullopt);
    if (s.interpolated_calibration) {
        job.approximate("Film detector uses a reciprocal-temperature calibration interpolant");
    }
    if (const auto *v = film.get("cropwindow")) {
        if (v->nums.size() != 4u) { job.fail("expected four cropwindow values"); }
        const auto &c = v->nums;
        s.crop = {std::clamp(std::min(c[0],c[1]),0.f,1.f),std::clamp(std::max(c[0],c[1]),0.f,1.f),
                  std::clamp(std::min(c[2],c[3]),0.f,1.f),std::clamp(std::max(c[2],c[3]),0.f,1.f)};
    }
    if (const auto *v = film.get("pixelbounds")) {
        if (v->indices.size() != 4u) { job.fail("expected four pixelbounds indices"); }
        if (!film.get("cropwindow")) {
            const auto &a = v->indices;
            s.crop = {float(a[0])/float(s.width),float(a[1])/float(s.width),
                      float(a[2])/float(s.height),float(a[3])/float(s.height)};
        }
    }
    if (!(s.crop.x < s.crop.y && s.crop.z < s.crop.w)) { job.fail("empty film bounds"); }
    s.samples = count(job.sampler.params,"pixelsamples",16u);
    if (s.sampler == "stratified") {
        const auto n = std::uint64_t(count(job.sampler.params,"xsamples",4u)) *
                       count(job.sampler.params,"ysamples",4u);
        if (n > std::numeric_limits<std::uint32_t>::max()) { job.fail("too many samples"); }
        s.samples = std::uint32_t(n);
    }
    s.max_depth = count(job.integrator.params,"maxdepth",5u,true);
    if (s.integrator=="path" || s.integrator=="volpath") {
        job.regularize=job.integrator.params.flag("regularize",false);
    }
    if (s.filter != "gaussian" && s.filter != "box") {
        job.fail("unsupported PBRT pixel filter " + s.filter);
    }
    const auto &filter = job.filter.params;
    const float radius = s.filter == "box" ? .5f : 1.5f;
    s.filter_radius = filter.number("xradius",radius);
    if (s.filter_radius != filter.number("yradius",radius)) {
        job.fail("unequal horizontal and vertical filter radii are unsupported");
    }
    if (s.filter == "gaussian") { s.filter_sigma = filter.number("sigma",.5f); }
    if (!std::isfinite(s.filter_radius) || s.filter_radius <= 0.f ||
        (s.filter == "gaussian" && (s.filter_radius < 1.f/32.f ||
         s.filter_radius * 32.f >= psycles::render::sensors::filter_max_segments + 1u || !std::isfinite(s.filter_sigma) || s.filter_sigma <= 0.f))) {
        job.fail("invalid or unsupported PBRT pixel filter radius or sigma");
    }
}

} // namespace

void Import::build_camera() {
    auto &s = result.settings;
    location = film.origin;
    if (s.film == "gbuffer") {
        s.gbuffer_coordinate_system=film.params.text("coordinatesystem","camera");
        if (s.gbuffer_coordinate_system!="camera" && s.gbuffer_coordinate_system!="world") {
            fail("unsupported GBuffer coordinate system "+s.gbuffer_coordinate_system);
        }
        approximate("Film gbuffer has optional world P/N/Ns and shared Albedo; UV, depth gradients and variance unavailable");
    } else if (s.film != "rgb") { approximate("Film " + s.film + " reduced to the scene-linear Combined pass"); }
    if (s.color_space != "srgb") {
        approximate("Film " + s.color_space + " output converted to linear Rec.709");
    }
    const auto &fp = film.params;
    (void)fp.get("savefp16"); // The output writer chooses its own precision.
    (void)fp.get("diagonal"); // Physical sensor size only affects a compound lens.
    check(fp,"Film " + s.film);
    location = integrator.origin;
    if (s.integrator != "path" && s.integrator != "volpath") {
        approximate("unsupported PBRT integrator " + s.integrator + ", rendering with Psycles path tracing");
    }
    for (const auto &[key,v] : integrator.params.values) {
        if (!v.used) { approximate("PBRT integrator option " + key + " is renderer-specific"); }
    }
    location = sampler.origin;
    approximate("PBRT sampler " + s.sampler + " rendered with Psycles " + s.sampler_label());
    for (const auto &[key,v] : sampler.params.values) {
        if (!v.used) { approximate("PBRT sampler option " + key + " is renderer-specific"); }
    }
    location = filter.origin;
    if (s.filter == "gaussian") {
        approximate("PBRT Gaussian sampled from separable midpoint CDFs; float rounding can differ from conditional 2D sampling");
    } else {
        approximate("PBRT box filter sampled via the shared Cycles box table");
    }
    for (const auto &[key,v] : filter.params.values) {
        if (!v.used) { approximate("PBRT reconstruction option " + key + " is renderer-specific"); }
    }

    location = camera.origin;
    const auto &p = camera.params;
    CameraDesc cam;
    cam.name = s.camera;
    cam.transform = camera_basis(camera.transform.start);
    if (camera.transform.animated()) {
        cam.motion = {{0.f,cam.transform},{1.f,camera_basis(camera.transform.end)}};
    }
    const float aspect = float(s.width)/float(s.height);
    if (s.camera == "realistic") {
        const auto filename = p.text("lensfile","");
        if (filename.empty()) { fail("realistic camera requires lensfile"); }
        if (!p.text("aperture","").empty()) { fail("unsupported realistic camera aperture image"); }
        cam.focal_distance = p.number("focusdistance",10.f);
        const auto lens = std::make_shared<scene::CompoundLens>(io::load_lens_prescription(
            resolve(filename),fp.number("diagonal",35.f),cam.focal_distance,p.number("aperturediameter",1.f)));
        if (!lens->valid()) { fail("invalid calibrated camera prescription"); }
        cam.model.kind = CameraModelKind::compound_lens;
        cam.model.compound_lens = lens;
        // Proxy perspective for projected LOD bounds only. Camera rays use
        // the full prescription, including refraction and vignetting.
        const float h = lens->film_diagonal/std::hypot(1.f,aspect);
        cam.sensor_fit = CameraSensorFit::vertical;
        cam.field_of_view = 2.f*std::atan(.5f*h/lens->effective_focal_length);
        cam.horizontal_field_of_view = 2.f*std::atan(.5f*h*aspect/lens->effective_focal_length);
        cam.aperture_radius = lens->aperture_extent();
        cam.near_clip = 1.e-6f;
        cam.far_clip = 1.e20f;
        check(p,"Camera realistic");
        scene.cameras.emplace(CameraId{1u},std::move(cam));
        scene.active_camera = CameraId{1u};
        return;
    }
    const auto frame_ratio = p.number("frameaspectratio",aspect);
    if (!(frame_ratio > 0.f)) { fail("non-positive frameaspectratio"); }
    const float extent_x = std::max(1.f,frame_ratio), extent_y = std::max(1.f,1.f/frame_ratio);
    Vec4f sw{-extent_x,extent_x,-extent_y,extent_y};
    if (const auto *v = p.get("screenwindow")) {
        if (v->nums.size() != 4u) { fail("expected four screenwindow values"); }
        sw = {v->nums[0],v->nums[1],v->nums[2],v->nums[3]};
    }
    const float sx = .5f*(sw.y-sw.x), sy = .5f*(sw.w-sw.z);
    if (!(sx > 0.f && sy > 0.f)) { fail("empty camera screen window"); }
    const auto fov = p.number("fov",90.f);
    if (!(fov > 0.f && fov < 180.f)) { fail("perspective FOV outside (0,180)"); }
    const auto tangent = std::tan(rad(fov)*.5f);
    cam.sensor_fit = CameraSensorFit::vertical;
    cam.field_of_view = 2.f*std::atan(sy*tangent);
    cam.horizontal_field_of_view = 2.f*std::atan(sx*tangent);
    cam.pixel_aspect = {(sx/sy)/aspect,1.f};
    cam.lens_shift_x = .25f*(sw.x+sw.y)/sy;
    cam.lens_shift_y = .25f*(sw.z+sw.w)/sy;
    cam.near_clip = 1.e-6f;
    cam.far_clip = 1.e20f;
    cam.aperture_radius = p.number("lensradius",0.f);
    cam.focal_distance = p.number("focaldistance",1.e6f);
    if (s.camera == "orthographic") {
        cam.projection = CameraProjection::orthographic;
        cam.orthographic_scale = 2.f*sy;
    } else if (s.camera != "perspective") {
        fail("unsupported PBRT camera " + s.camera);
    }
    check(p,"Camera " + s.camera);
    scene.cameras.emplace(CameraId{1u},std::move(cam));
    scene.active_camera = CameraId{1u};
}

void Import::instantiate(const Placement &p) {
    const auto n = scene.instances.size()+1u;
    InstanceDesc instance{.name = "instance-" + std::to_string(n),
                          .geometry = p.geometry, .transform = p.transform.start};
    if (p.transform.animated()) {
        instance.motion = {{0.f,p.transform.start},{1.f,p.transform.end}};
        if (start_time != result.settings.shutter_open || end_time != result.settings.shutter_close) {
            approximate("animated transform intervals are normalized to the camera shutter interval");
        }
    }
    scene.instances.emplace(InstanceId{n},std::move(instance));
}
void Import::place(GeometryId id) {
    const Placement p{id,state.transform};
    if (object.empty()) { instantiate(p); }
    else { objects.at(object).push_back(p); }
}

void Import::finish() {
    if (!world) { fail("missing WorldBegin (include fragment or incomplete entry)"); }
    if (!stack.empty() || !object.empty()) { fail("unclosed scope at end of input"); }
    for (const auto &name : material_refs) {
        if (!materials.contains(name)) { fail("unknown NamedMaterial " + name); }
    }
    for (const auto &name : texture_refs) {
        if (!textures.contains("float:"+name) && !textures.contains("spectrum:"+name)) {
            fail("unknown Texture " + name);
        }
    }
    for (const auto &name : medium_refs) {
        if (!media.contains(name)) { fail("unknown MediumInterface " + name); }
    }
    for (const auto &[name,t] : uses) {
        if (!objects.contains(name)) { fail("unknown ObjectInstance " + name); }
    }
    load_settings(*this);
    result.parsed = true;
    result.assets_ok = result.missing.empty();
    if (!result.assets_ok) { fail("missing PBRT scene dependencies"); }
    if (options.parse_only) { return; }
    for (const auto &[name,t] : uses) {
        for (const auto &p : objects.at(name)) { instantiate({p.geometry,t*p.transform}); }
    }
    scene.medium_boundary_policy = scene::MediumBoundaryPolicy::outgoing_side;
    build_camera();
    build_lights();
    build_materials();
    auto &stats = result.stats;
    stats.meshes = scene.geometries.size();
    stats.placements = scene.instances.size();
    stats.curve_geometries = scene.curve_geometries.size();
    stats.materials = scene.materials.size();
    stats.textures = scene.images.size();
    stats.lights = scene.lights.size();
    for (const auto &[id,m] : scene.geometries) {
        stats.vertices += m.positions.size();
        stats.volume_grids += m.volume_grids.size();
        for (const auto &field : m.volume_grids) { stats.volume_payload_bytes += field.payload.size(); }
        const std::uint64_t count=m.triangles.size();
        stats.triangles += count;
        stats.largest_mesh_vertices=std::max<std::uint64_t>(stats.largest_mesh_vertices,m.positions.size());
        if (count>=stats.largest_mesh_triangles) {
            stats.second_mesh_triangles=stats.largest_mesh_triangles;
            stats.largest_mesh_triangles=count;
        } else {
            stats.second_mesh_triangles=std::max(stats.second_mesh_triangles,count);
        }
    }
    if (stats.volume_grids) {
        for (const auto &[id,instance] : scene.instances) {
            const auto mesh = scene.geometries.find(instance.geometry);
            if (mesh == scene.geometries.end() || mesh->second.volume_grids.empty()) { continue; }
            ++stats.volume_instances;
            for (const auto &field : mesh->second.volume_grids) {
                stats.volume_instance_bytes += field.payload.size();
            }
        }
    }
    for (const auto &[id,c] : scene.curve_geometries) {
        stats.strands += c.curve_first_key.size();
        if (curve_uses_independent_spans(c.basis)) { stats.spans += c.keys.size()/4u; }
        else { stats.spans += c.keys.size()-c.curve_first_key.size()*(curve_uses_four_controls(c.basis) ? 3u : 1u); }
    }
}

} // namespace psycles::adapter::pbrt::detail

namespace psycles::adapter::pbrt {
PbrtLoadResult PbrtSceneSession::load_pbrt_file(const std::filesystem::path &path,
                                                const PbrtLoadOptions &options) {
    detail::Import job;
    job.options = options;
    job.location = path.generic_string();
    auto &r = job.result;
    try {
        if (options.radial_segments < 3u || options.radial_segments > 4096u) {
            job.fail("invalid radial segment count");
        }
        if (options.spatial_mesh_blocks && !options.mesh_block_triangles) {
            job.fail("spatial mesh blocks require a nonzero triangle limit");
        }
        const auto entry = std::filesystem::absolute(path).lexically_normal();
        job.directory = entry.parent_path();
        job.materials.emplace("",detail::Entity{"diffuse"});
        job.parse(entry);
        job.finish();
        if (options.require_exact && !r.approximations.empty()) {
            job.fail("strict mode rejected non-identical PBRT translations");
        }
        if (!options.parse_only) {
            // An empty transaction validates the scene contract, but does
            // not type-check shader graphs already in the snapshot.
            const auto registry = compiler::make_core_node_registry();
            for (const auto &[id,material] : job.scene.materials) {
                auto graph = scene::validate_shader_graph(material.shader,registry);
                if (!graph.ok()) {
                    for (const auto &d : graph.diagnostics) {
                        r.diagnostics.push_back("material " + material.name + ": " + d.message);
                    }
                    job.fail("invalid material graph");
                }
            }
            scene::SceneDatabase db{std::move(job.scene)};
            const auto applied = db.apply({});
            for (const auto &d : applied.diagnostics) { r.diagnostics.push_back(d.message); }
            if (!applied.committed) { job.fail("scene contract validation failed"); }
            _database = std::move(db);
            r.built = true;
        }
        r.ok = true;
    } catch (const std::exception &e) {
        r.diagnostics.push_back(job.location + " " + e.what());
    }
    r.dependencies.assign(job.dependencies.begin(),job.dependencies.end());
    return std::move(r);
}
} // namespace psycles::adapter::pbrt
