#include <psycles/bridge/smaray/scene_loader.h>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace {
using namespace psycles;
using namespace psycles::scene;
using namespace psycles::adapter::smaray;
namespace fs = std::filesystem;

void check(bool condition, const char *message) {
    if (!condition) { throw std::runtime_error{message}; }
}

// Small independent v3 writer. No packaged assets or exporter are needed.
struct Writer {
    std::ofstream f;
    explicit Writer(const fs::path &path) : f{path, std::ios::binary} {
        f.exceptions(std::ios::badbit | std::ios::failbit);
    }
    template<typename T>
    void put(const T &value) { f.write(reinterpret_cast<const char *>(&value), sizeof(value)); }
    void n(std::uint64_t v) { put(v); }
    void bit(bool v) { put(static_cast<std::uint8_t>(v)); }
    void text(std::string_view s) {
        n(s.size());
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
    }
    template<typename T, std::size_t N>
    void array(const std::array<T, N> &a) { n(N); put(a); }
    void mat(std::string_view name, Vec4f color, bool textured, bool partial_glass = false,
             bool diffuse_map = false) {
        text(name);
        text("surface");
        n(textured ? 2u : 1u);
        text("surface");
        text("standard_surface");
        n(partial_glass ? 6u : 4u);
        text("base_color"); put(3u);
        put(partial_glass ? Vec4f{.01f,.02f,.03f,1.f} : Vec4f{});
        if (partial_glass) {
            text("transmission"); put(1u); put(.6f);
            text("transmission_color"); put(3u); put(Vec4f{.5f,.75f,.25f,1.f});
        }
        text("specular_roughness"); put(1u); put(0.25f);
        text("emission"); put(1u); put(diffuse_map ? 0.f : 1.f);
        text("emission_color"); put(3u); put(diffuse_map ? Vec4f{} : color);
        if (!textured) { n(0); n(0); return; }
        const auto socket = diffuse_map ? "base_color" : "emission_color";
        n(1); text(socket); text(socket); text("image"); text("out");
        n(0);
        text("image"); text("tex2d"); n(3);
        text("space"); put(6u); text("ACEScg");
        text("texture"); put(6u); text("/virtual/base.<UDIM>.tx");
        text("fallback"); put(3u); put(Vec4f{.125f,.25f,.5f,1});
        n(0); n(0);
    }
    void tile(std::string_view path, bool green) {
        text(path); put(8u); put(4u); put(4u); bit(true); put(0u); n(64);
        for (unsigned j = 0; j < 16; ++j) {
            put(green ? 0xff00ff00u : j < 8 ? 0xff0000ffu : 0xffff0000u);
        }
    }
    void lamp(std::string_view name, std::uint32_t type, float sx, float sy,
              std::string_view texture = {}) {
        text(name); put(type); put(Vec4f{1,1,1,0}); put(2.f); put(0.f);
        bit(false); bit(true); bit(false); bit(false); put(45.f); put(0.f);
        put(Vec4f{0,0,2,0}); put(Vec4f{0,0,-1,0}); put(Vec4f{0,1,0,0});
        put(Vec4f{sx,sy,0,0}); put(0.f); put(Vec4f{});
        put(std::array<float,7>{1,1,1,1,1,1,1});
        put(0u); text(texture); text(""); text("default"); n(0); bit(false); text(""); n(0);
    }
    void two_faces(bool invalid_index, bool textured, unsigned scheme, int level) {
        text("/two_faces"); text("red"); text("default");
        put(0u); put(0u); put(0u); put(std::uint8_t{255});
        n(2);
        text("uv"); put(4u); put(1u);
        const float u = textured ? 2.f : 1.f;
        const std::array uv{Vec2f{0, 0}, Vec2f{0, 1}, Vec2f{u, 1}, Vec2f{u, 0},
                            Vec2f{2, 0}, Vec2f{2, 1}, Vec2f{3, 0}};
        n(sizeof(uv)); put(uv);
        array(std::array{0u, 1u, 2u, 3u, 4u, 5u, invalid_index ? 9u : 6u});
        put(7u);
        text("material_id"); put(2u); put(4u);
        n(8); put(1u); put(0u); n(0); put(2u);
        bit(false); put(1.f); put(1.f); put(scheme); put(level); put(0u);
        bit(false); bit(false); bit(level != 0); bit(false);
        n(2); text("red"); text("green");
        array(std::array{Vec4f{-1,-.5f,0,0}, Vec4f{-1,.5f,0,0}, Vec4f{0,.5f,0,0},
                         Vec4f{0,-.5f,0,0}, Vec4f{1,-.5f,0,0}});
        array(std::array{0u, 1u, 2u, 3u, 3u, 2u, 4u});
        array(std::array{4u, 3u});
    }
    void indexed_surface(int level) {
        // Single-material bent strip crossing the 1001/1002 seam. Off-origin
        // coordinates and a narrow UV span exercise compact bit-exact groups.
        text("/strip"); text("red"); text("default");
        put(0u); put(0u); put(0u); put(std::uint8_t{255});
        n(1); text("uv"); put(4u); put(1u);
        const std::array uv{Vec2f{.9921875f,.4921875f}, Vec2f{.9921875f,.5078125f},
                            Vec2f{1,.5078125f}, Vec2f{1,.4921875f},
                            Vec2f{1.0078125f,.5078125f}, Vec2f{1.0078125f,.4921875f}};
        const std::array corners{0u,1u,2u,3u,3u,2u,4u,5u};
        n(sizeof(uv)); put(uv); array(corners); put(6u);
        bit(false); put(1.f); put(1.f); put(1u); put(level); put(0u);
        bit(false); bit(false); bit(true); bit(false);
        n(1); text("red");
        array(std::array{Vec4f{7,7.5f,8,0}, Vec4f{7,8.5f,8,0}, Vec4f{8,8.5f,8.25f,0},
                         Vec4f{8,7.5f,8.25f,0}, Vec4f{9,8.5f,8,0}, Vec4f{9,7.5f,8,0}});
        array(corners); array(std::array{4u,4u});
    }
    void fixture(bool invalid_index = false, bool textured = false, bool lights = false,
                 std::string_view sky = {}, unsigned scheme = 0u, int level = 0,
                 bool partial_glass = false, int curve_flags = -1, bool linear = false,
                 bool indexed = false, std::vector<Mat4f> placements = {}) {
        put(3u); put(std::array<char, 252>{});
        text("native scene"); bit(false); bit(false); bit(false);
        n(1);
        if (indexed) {
            indexed_surface(level > 0 ? level : 6);
        } else {
            two_faces(invalid_index, textured, scheme, level);
        }
        bit(true); bit(true);
        n(1); put(0.f); put(Mat4f{}); put(std::array<float, 12>{});
        put(0.f); put(0.f); n(placements.size());
        for (const auto &m : placements) { put(m); put(std::array<float, 12>{}); }
        n(0);
        n(curve_flags < 0 ? 0 : 1);
        if (curve_flags >= 0) {
            text("/groom"); text("fur"); text("default");
            put(0u); put(0u); put(static_cast<unsigned>(curve_flags)); put(std::uint8_t{255});
            n(0); // primvars
            array(std::array{Vec4f{-1,0,0,.1f}, Vec4f{0,0,0,.04f}, Vec4f{1,0,0,0},
                             Vec4f{0,1,0,.05f}, Vec4f{1,1,0,.015f}});
            n(0); array(std::array{3u,2u});
            n(0); n(0); // transform samples and additional instances
        }
        n((lights ? 5u : 0u) + (sky.empty() ? 0u : 1u) + (indexed ? 1u : 0u));
        if (indexed) { lamp("sun", 1, 1.f, 1.f); }
        if (lights) {
            lamp("point", 0, 0, 0);
            lamp("sphere", 0, 5, 5);
            lamp("sun", 1, 20, 0);
            lamp("quad", 2, 3, 4);
            lamp("disk", 4, 3, 3);
        }
        if (!sky.empty()) { lamp("dome", 3, 1, 1, sky); }
        n(curve_flags < 0 ? 2 : 3);
        mat("red", {1,0,0,1}, textured, partial_glass, indexed);
        mat("green", {0,1,0,1}, textured);
        if (curve_flags >= 0) {
            text("fur"); text("fiber"); n(1); text("fiber"); text("hair"); n(9);
            text("base_color"); put(3u); put(Vec4f{.32f,.18f,.08f,1.f});
            text("roughness_x"); put(1u); put(.215f);
            text("roughness_y"); put(1u); put(.6f);
            text("melanin"); put(1u); put(.25f);
            text("pheomelanin"); put(1u); put(.3f);
            text("shift"); put(1u); put(3.f);
            text("specularTint"); put(3u); put(Vec4f{.8f,.2f,.1f,1.f});
            text("transmissionTint"); put(3u); put(Vec4f{.4f,.5f,.6f,1.f});
            text("specular2Tint"); put(3u); put(Vec4f{.01f,.02f,.25f,1.f});
            n(0); n(0);
        }
        n((textured ? 2u : 0u) + (sky.empty() ? 0u : 1u));
        if (!sky.empty()) {
            text(sky); put(1023u); put(4u); put(4u); bit(false); put(0u); n(0);
        }
        if (textured) {
            tile("/virtual/base.1002.tx", true);
            tile("/virtual/base.1001.tx", false);
        }
        n(1); text("/camera");
        put(50.f); put(1.f); put(40.f); put(20.f); put(.01f); put(10.f);
        const auto eye = indexed ? Vec4f{8,8,11,0} : Vec4f{0,0,3,0};
        for (auto v : {eye, Vec4f{0,0,-1,0}, Vec4f{1,0,0,0}, Vec4f{0,1,0,0}}) {
            put(v); put(v);
        }
        put(Vec4f{0,0,1,1}); put(1.f); put(3.f);
        put(0u); put(0u); put(1u); put(0.f); put(0.f); put(0u);
        n(1); text("beauty"); text(linear ? R"({"linearCurve":true})" : "{}");
        put(1u); put(1.5f); put(.01f); put(3u); bit(false);
        put(1.f); put(1.f); put(0.f); put(10.f);
        bit(false); put(.2f); put(0.f); put(0u); put(200u); bit(true); bit(false);
        put(32u); bit(false); bit(false); bit(false); bit(false); put(1.f); put(1.f); put(1.f);
    }
};

void run(const fs::path &dir) {
    auto file = dir / "direct.sms";
    Writer{file}.fixture();
    SmaraySceneSession frontend;
    const auto result = frontend.load_sms_file(file, {.camera = "/camera", .strict = true});
    if (!result.ok) {
        for (const auto &s : result.diagnostics) { std::cerr << s << '\n'; }
    }
    check(result.ok && result.stats.parsed_bytes == fs::file_size(file), "direct load");
    check(result.aovs == std::vector<std::string>{"beauty"} && result.render_settings, "SMS metadata");
    const auto &settings = *result.render_settings;
    check(settings.filter == 1 && settings.filter_radius == 1.5f && settings.depth == 3u &&
          settings.indirect_clamp == 10.f && settings.photon_guide && settings.data_format == 32 &&
          !settings.denoise && settings.bloom_threshold == 1.f, "SMS render settings order");
    const auto &scene = frontend.snapshot();
    check(scene.geometries.size() == 1 && scene.instances.size() == 1, "one instance");
    const auto &m = scene.geometries.begin()->second;
    check(m.triangles == std::vector<std::array<std::uint32_t, 3>>{{0,2,1},{0,3,2},{3,4,2}},
          "left-handed quad and triangle");
    check(m.uv.domain == MeshAttributeDomain::corner &&
          m.uv.values == std::vector<Vec2f>{{0,0},{1,1},{0,1},{0,0},{1,0},{1,1},{2,0},{3,0},{2,1}},
          "face-varying UV seam");
    check(m.triangle_material_slots == std::vector<std::uint32_t>{1,1,0} &&
          m.material_slots[0] == frontend.find_material("red") &&
          m.material_slots[1] == frontend.find_material("green"), "per-face materials");
    check(scene.active_camera == frontend.find_camera("/camera"), "active camera");
    {
        const auto path = dir / "transmission.sms";
        Writer{path}.fixture(false, false, false, {}, 0u, 0, true);
        SmaraySceneSession test;
        check(test.load_sms_file(path, {.strict = true}).ok, "partial transmission import");
        const auto &graph = test.snapshot().materials.at(test.find_material("red").value()).shader;
        const auto &mix = *graph.find(graph.root(ShaderDomain::surface).value().node);
        const auto &a = *graph.find(mix.inputs.at("A").source.value().node);
        const auto &b = *graph.find(mix.inputs.at("B").source.value().node);
        const auto number = [](const ShaderNode &node, const char *socket) {
            return std::get<float>(node.inputs.at(socket).value.value().value);
        };
        check(number(mix, "Factor") == .6f && number(b, "TransmissionWeight") == 1.f,
              "partial transmission weights");
        check(std::get<Vec3f>(a.inputs.at("BaseColor").value.value().value) == Vec3f{.01f,.02f,.03f},
              "transmission tint must not brighten diffuse");
        check(std::get<Vec3f>(b.inputs.at("BaseColor").value.value().value) == Vec3f{.25f,.5625f,.0625f},
              "solid glass per-interface RGB tint");
        check(number(a, "Roughness") == .25f && number(b, "Roughness") == .25f,
              "roughness independent of transmission");
        fs::remove(path);
    }
    // The ribbon modifier affects shading only. Linear mode is a scene
    // setting serialized after the grooms, and must preserve all endpoints.
    for (const auto flags : {0, 2048, 4096, 6144}) {
        for (bool linear : {false, true}) {
            const auto path = dir / "groom.sms";
            Writer{path}.fixture(false, false, false, {}, 0u, 0, false, flags, linear);
            SmaraySceneSession test;
            const auto parsed = test.load_sms_file(path, {.strict = true});
            if (!parsed.ok) {
                for (const auto &reason : parsed.diagnostics) { std::cerr << reason << '\n'; }
            }
            check(parsed.ok && parsed.stats.curve_segments == 3 && parsed.stats.strands == 2 &&
                  test.snapshot().curve_geometries.size() == 1, "SMS hair import");
            const auto &g = test.snapshot().curve_geometries.begin()->second;
            const bool catmull = (flags & 4096) != 0;
            const bool padded = !linear && !catmull;
            check(g.basis == (linear ? CurveBasis::linear : catmull ? CurveBasis::catmull_rom
                                                                    : CurveBasis::bspline) &&
                  g.shape == (linear ? CurveShape::thick_linear : CurveShape::thick) &&
                  g.linear_radii == (!linear && catmull) &&
                  g.ray_facing_normals == ((flags & 2048) != 0), "SMS curve basis and normals");
            check(g.keys.size() == (padded ? 9 : 5) && g.curve_first_key.size() == 2 &&
                  g.curve_first_key[1] == (padded ? 5 : 3) && g.keys.front().w == .1f &&
                  g.keys.front().x == (padded ? -2.f : -1.f) && g.keys.back().w == .015f &&
                  g.keys.back().x == (padded ? 2.f : 1.f), "SMS clamped end widths");
            const auto mat = test.find_material("fur").value();
            check(g.material_slots.size() == 1 && g.material_slots[0] == mat, "groom material");
            const auto &graph = test.snapshot().materials.at(mat).shader;
            const auto &hair = *graph.find(graph.root(ShaderDomain::surface).value().node);
            const auto number = [&](const char *name) {
                return std::get<float>(hair.inputs.at(name).value.value().value);
            };
            const auto color = [&](const char *name) {
                return std::get<Vec3f>(hair.inputs.at(name).value.value().value);
            };
            check(number("Roughness") == .215f && number("RadialRoughness") == .215f &&
                  number("Melanin") == .25f && number("MelaninRedness") == .3f &&
                  std::abs(number("Offset") + std::numbers::pi_v<float> / 60.f) < 1.e-6f,
                  "SMS Standard Hair parameters");
            check(color("Color") == Vec3f{.32f,.18f,.08f} &&
                  color("ReflectionTint") == Vec3f{.8f,.2f,.1f} &&
                  color("TransmissionTint") == Vec3f{.4f,.5f,.6f} &&
                  color("SecondaryReflectionTint") == Vec3f{.01f,.02f,.25f}, "SMS hair lobe colors");
            fs::remove(path);
        }
    }
    const auto &c = scene.cameras.at(*scene.active_camera);
    check(c.sensor_fit == CameraSensorFit::horizontal &&
          std::abs(c.horizontal_field_of_view - 2.f*std::atan(.4f)) < 1.e-6f &&
          c.transform.elements[13] == -3.f && c.transform.elements[6] == 1.f, "camera basis and lens");
    {
        const auto sub = dir / "subdivision.sms";
        SmaraySceneSession sub_scene;
        for (auto scheme : {1u, 2u}) {
            Writer{sub}.fixture(false, false, false, {}, scheme, 2);
            const auto coarse = sub_scene.load_sms_file(sub, {.control_mesh_only = true});
            check(coarse.ok && coarse.stats.triangles == 3 && coarse.stats.authored_triangles == 56 &&
                  !coarse.stats.refined_meshes, "explicit control mesh override");
            const auto refined = sub_scene.load_sms_file(sub, {.strict = true});
            if (!subdivision_available()) {
                check(!refined.ok, "must not silently import control polygons");
                continue;
            }
            if (!refined.ok) { for (const auto &d : refined.diagnostics) { std::cerr << d << '\n'; } }
            check(refined.ok && refined.stats.refined_meshes == 1 && refined.stats.triangles == 56,
                  "uniform subdivision count");
            const auto &out = sub_scene.snapshot().geometries.begin()->second;
            check(out.triangles.size() == 56 && out.uv.values.size() == 168 &&
                  out.triangle_material_slots.size() == 56 &&
                  out.positions.size() == out.normals.values.size(), "refined topology");
            bool rounded = false;
            for (std::size_t k = 0; k < out.triangles.size(); ++k) {
                check(out.triangle_material_slots[k] == (k < 32 ? 1u : 0u), "parent material");
                for (std::size_t j = 0; j < 3; ++j) {
                    const auto id = out.triangles[k][j];
                    const auto st = out.uv.values[3*k+j];
                    check(k < 32 ? st.x <= 1.f : st.x >= 2.f, "face-varying seam");
                    check(out.normals.values[id].z > .999f, "left-handed winding");
                    if (k < 32 && std::abs(out.positions[id].y - (st.y - .5f)) > 1.e-4f) {
                        rounded = true;
                    }
                }
            }
            check(rounded == (scheme == 1u), "Catmull-Clark and bilinear geometry differ");
        }
        if (subdivision_available()) {
            SmarayLoadOptions adaptive{.defer_uniform_quads = true};
            adaptive.adaptive = SmarayLoadOptions::Adaptive{1024, 512, 0.25f};
            const auto view = [&](std::vector<Mat4f> transforms, bool indexed, int level) {
                Writer{sub}.fixture(false, indexed, false, {}, 1u, level,
                                    false, -1, false, indexed, std::move(transforms));
                const auto load = sub_scene.load_sms_file(sub, adaptive);
                if (!load.ok) { for (const auto &d : load.diagnostics) { std::cerr << d << '\n'; } }
                check(load.ok && load.stats.adaptive_evaluated == 1, "adaptive view");
                check(load.stats.triangles == load.stats.authored_triangles +
                      load.stats.adaptive_extra_triangles, "adaptive triangle count");
                return load.stats;
            };
            Mat4f outside;
            outside.elements[12] = 1000.f;
            const auto behind = view({outside}, true, 1);
            check(behind.adaptive_offscreen == 1 && behind.triangles == 16 &&
                  behind.deferred_meshes == 1 && behind.adaptive_raised == 0, "offscreen minimum");
            const auto near_view = view({}, true, 1);
            check(near_view.adaptive_raised == 1 && near_view.triangles > 16 &&
                  near_view.triangles == near_view.deferred_triangles, "adaptive indexed");
            const auto both = view({outside, Mat4f{}}, true, 1);
            check(near_view.triangles == both.triangles && both.placements == 2 &&
                  sub_scene.snapshot().instances.size() == 2, "shared visible placement");
            const auto &bent = sub_scene.snapshot().geometries.begin()->second;
            check(bent.refinement && bent.has_default_uv() &&
                  bent.uv.domain == MeshAttributeDomain::corner &&
                  bent.uv.values.size() == bent.triangles.size() * 3u, "indexed control cage UV count");
            const auto quads = bent.refinement->evaluate(bent.positions);
            check(!quads.uv.empty() && quads.uv.size() == quads.positions.size(), "indexed UV count");
            check(quads.quads.size() * 2 == both.triangles, "adaptive indexed topology");
            adaptive.adaptive->width = 64;
            adaptive.adaptive->height = 32;
            const auto small = view({}, true, 1);
            check(small.triangles < near_view.triangles, "full film sets adaptive rate");
            check(view({}, true, 6).triangles == 16384, "never reduce authored refinement");
            adaptive.adaptive = SmarayLoadOptions::Adaptive{1024, 512, 0.25f};
            const auto dense = view({}, false, 1);
            check(dense.adaptive_raised && dense.refined_meshes == 1, "adaptive multi-material");
            const auto &out = sub_scene.snapshot().geometries.begin()->second;
            const auto split = dense.triangles / 7 * 4;
            for (std::size_t k = 0; k < out.triangles.size(); ++k) {
                check(out.triangle_material_slots[k] == (k < split ? 1u : 0u), "adaptive material");
                const auto uv = out.uv.values[3*k];
                check(k < split ? uv.x <= 1.f : uv.x >= 2.f, "adaptive UV seam");
            }
            adaptive.adaptive->pixel_error = 0.f;
            check(!sub_scene.load_sms_file(sub, adaptive).ok, "invalid adaptive target");
        }
        Writer{sub}.fixture(true, false, false, {}, 1u, 1);
        check(!sub_scene.load_sms_file(sub).ok, "invalid corner index before refinement");
        Writer{sub}.fixture(false, false, false, {}, 1u, 16);
        check(!sub_scene.load_sms_file(sub).ok, "unrepresentable subdivision level");
        fs::remove(sub);
    }
    const auto invalid = dir / "invalid.sms";
    Writer{invalid}.fixture(true);
    check(!frontend.load_sms_file(invalid).ok, "bad UV index");
    fs::resize_file(invalid, 270);
    check(!frontend.load_sms_file(invalid).ok, "truncation");
    {
        Writer w{invalid};
        w.put(3u); w.put(std::array<char, 252>{}); w.n(UINT64_MAX);
    }
    check(!frontend.load_sms_file(invalid).ok, "overflowing length");
    check(!frontend.load_sms_file(file, {.camera = "/missing"}).ok, "missing camera");
    check(frontend.find_camera("/camera").has_value() &&
          frontend.snapshot().geometries.size() == 1, "failed load retained scene");
    {
        const auto &mesh = frontend.snapshot().geometries.begin()->second;
        const auto *positions = mesh.positions.data();
        const auto *indices = mesh.triangles.data();
        const auto *uv = mesh.uv.values.data();
        auto owned = std::move(frontend).take_snapshot();
        check(owned.geometries.size() == 1u, "one geometry after transfer");
        const auto &moved = owned.geometries.begin()->second;
        check(positions && indices && uv && moved.positions.data() == positions &&
              moved.triangles.data() == indices && moved.uv.values.data() == uv,
              "snapshot transfer preserves backing arrays");
        check(owned.active_camera && !owned.materials.empty() &&
              frontend.snapshot().revision == 0u && frontend.snapshot().geometries.empty() &&
              !frontend.find_camera("/camera") && !frontend.find_material("red"),
              "consumed session drops all source indices");
    }
    Writer{invalid}.fixture(false, true);
    auto loaded = frontend.load_sms_file(invalid, {.strict = true});
    check(loaded.ok && loaded.stats.udim_tiles == 2u, "inline UDIMs");
    const auto &images = frontend.snapshot().images;
    check(images.size() == 1 && images.begin()->second.udim, "shared logical image");
    const auto &im = images.begin()->second;
    const auto &tiles = im.udim->tiles;
    check(tiles.size() == 2u && tiles[0].tile_id == 1001 && tiles[1].tile_id == 1002 &&
          tiles[0].source_path.empty() && tiles[1].source_path.empty() &&
          !tiles[0].encoded_data.empty() && !tiles[1].encoded_data.empty() &&
          im.udim->missing_value == Vec4f{.125f,.25f,.5f,1} && im.first_row_at_v_zero,
          "inline tiles, sparse fallback and row convention");
    Writer{invalid}.fixture(false, false, true);
    loaded = frontend.load_sms_file(invalid, {.meters_per_unit = .25f, .strict = true});
    check(loaded.ok && loaded.stats.lights == 5, "light fixture");
    const auto &lights = frontend.snapshot().lights;
    const auto &point = lights.at(LightId{1u});
    const auto &sphere = lights.at(LightId{2u});
    const auto &sun = lights.at(LightId{3u});
    const auto &quad = lights.at(LightId{4u});
    const auto &disk = lights.at(LightId{5u});
    constexpr float pi = std::numbers::pi_v<float>;
    check(point.normalize && point.size == 0 && point.power == .5f*pi, "inverse-square delta flux");
    check(!sphere.normalize && sphere.size == 1.25f && sphere.power == 2*pi, "sphere radiance");
    check(sun.type == LightType::distant && std::abs(sun.angle-pi/9) < 1.e-6f &&
          std::abs(sun.power-(1.f+std::cos(pi/18))) < 1.e-6f, "distant cone");
    check(!quad.ellipse && !quad.normalize && quad.size == .75f && quad.size_y == 1.f &&
          quad.power == 2*pi, "rectangle size and radiance");
    check(disk.ellipse && !disk.normalize && disk.size == 1.5f && disk.size_y == 1.5f &&
          disk.power == 2*pi, "disk diameter and radiance");
#ifdef PSYCLES_WITH_OPENIMAGEIO
    const auto root = dir / "mirror";
    fs::create_directories(root / "virtual");
    const auto sky = root / "virtual" / "sky.ppm";
    std::ofstream(sky, std::ios::binary) << "P6\n2 1\n255\nABCDEF";
    Writer{invalid}.fixture(false, true, false, "/virtual/sky.ppm");
    check(!frontend.load_sms_file(invalid, {.strict = true}).ok, "no implicit file access");
    loaded = frontend.load_sms_file(invalid, {.strict = true, .texture_root = root});
    check(loaded.ok && loaded.stats.external_textures == 1 && loaded.stats.udim_tiles == 2 &&
          frontend.snapshot().world_shader && frontend.snapshot().images.size() == 2,
          "failed texture recovered, inline UDIMs preserved");
    bool found_sky = false;
    for (const auto &[id, image] : frontend.snapshot().images) {
        if (image.source_path.empty()) { continue; }
        check(fs::equivalent(image.source_path, sky) && image.width == 2 && image.height == 1 &&
              !image.first_row_at_v_zero, "external file identity, dimensions and row order");
        found_sky = true;
    }
    check(found_sky, "external dome");
    Writer{invalid}.fixture(false, false, false, "/../mirror/virtual/sky.ppm");
    check(!frontend.load_sms_file(invalid, {.strict = true, .texture_root = root}).ok,
          "parent traversal rejected");
    fs::remove(sky);
    fs::remove(sky.parent_path());
    fs::remove(root);
#endif
    fs::remove(invalid);
}
} // namespace

int main(int argc, char **argv) try {
    if (argc == 3 && std::string_view{argv[1]} == "--write-indexed-fixture") {
        check(!fs::exists(argv[2]), "output already exists");
        Writer{argv[2]}.fixture(false, true, false, {}, 0, 0, false, -1, false, true);
        return 0;
    }
    if (argc == 3 && (std::string_view{argv[1]} == "--write-fixture" ||
                      std::string_view{argv[1]} == "--write-dome-fixture" ||
                      std::string_view{argv[1]} == "--write-texture-fixture")) {
        check(!fs::exists(argv[2]), "output already exists");
        Writer{argv[2]}.fixture(false, std::string_view{argv[1]} == "--write-texture-fixture",
                                false, std::string_view{argv[1]} == "--write-dome-fixture"
                                           ? "/virtual/studio.tx" : "");
        return 0;
    }
    const auto dir = fs::temp_directory_path() /
        ("psycles-sms-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(fs::create_directory(dir), "test directory");
    run(dir);
    fs::remove(dir / "direct.sms");
    fs::remove(dir);
    std::cout << "SMS v3 direct import tests passed\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
