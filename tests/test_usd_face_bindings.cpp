#include <psycles/bridge/usd/import/scene_loader.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace psycles::frontend_usd;

void require(bool condition, const std::string &message) {
    if (!condition) { throw std::runtime_error(message); }
}

const std::string header = R"usd(#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)
def Camera "Camera" {
    float focalLength = 40
    double3 xformOp:translate = (0,0,6)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
def Material "Red" {
    token outputs:surface.connect = </Red/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (1,0,0)
        token outputs:surface
    }
}
def Material "Blue" {
    token outputs:surface.connect = </Blue/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0,0,1)
        token outputs:surface
    }
}
)usd";

std::string mesh(const std::string &extra = {}) {
    return R"usd(
def Mesh "M" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    rel material:binding = </Red>
    uniform token subdivisionScheme = "catmullClark"
    point3f[] points = [(-1,-1,0),(0,-1,0.4),(1,-1,0),(-1,1,0),(0,1,0.4),(1,1,0)]
    int[] faceVertexCounts = [4,4]
    int[] faceVertexIndices = [0,1,4,3,1,2,5,4]
    int primvars:ptexFaceOffset = 7
    def GeomSubset "Parts" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token elementType = "face"
        uniform token familyName = "materialBind"
        int[] indices.timeSamples = {1: [1], 2: [0]}
        rel material:binding:full = </Blue>
        rel material:binding:preview = </Red>
    }
    def GeomSubset "Other" {
        uniform token elementType = "face"
        uniform token familyName = "unrelated"
        int[] indices = [0,1]
    }
)usd" + extra + "\n}\n";
}

struct File {
    std::filesystem::path path;
    explicit File(const std::string &body) {
        path = std::filesystem::temp_directory_path() /
               ("psycles-face-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".usda");
        std::ofstream file{path};
        file << header << body;
        require(file.good(), "writing USD fixture");
    }
    ~File() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

// Index by original Ptex face. This also catches using a refined face number
// or a triangle index to look up a subset in the control-cage domain.
void verify(const std::string &body, const UsdLoadOptions &options, int blue_face, int copies = 1,
            int forced_red = 0) {
    File layer(body);
    UsdSceneSession session;
    const auto result = session.load_usd_file(layer.path, options);
    for (const auto &line : result.diagnostics) { std::cerr << line << '\n'; }
    require(result.ok, "load failed");
    const auto red = session.find_material("/Red");
    const auto blue = session.find_material("/Blue");
    require(red && (blue_face < 0 || (blue && red != blue)), "materials not resolved");
    const auto &data = session.snapshot();
    std::array<int, 2> totals{}, blues{};
    for (const auto &[iid, instance] : data.instances) {
        const auto &m = data.geometries.at(instance.geometry);
        for (std::size_t i = 0; i < m.triangles.size(); ++i) {
            const auto face = m.triangle_ptex_face_id.at(i) - 7u;
            const auto slot = m.triangle_material_slots.at(i);
            const auto id = slot < instance.material_overrides.size() ?
                                instance.material_overrides[slot] : m.material_slots.at(slot);
            require(face < 2u && (red == id || blue == id), "unexpected face or material");
            ++totals[face];
            blues[face] += blue == id;
        }
    }
    for (int f = 0; f < 2; ++f) {
        require(totals[f] > 0, "lost source face");
        if (!options.adaptive_subdivision) {
            require(totals[f] == copies * (2 << (2 * options.subdiv_level)), "wrong triangle count");
        }
        const int expected = f == blue_face ? totals[f] * (copies - forced_red) / copies : 0;
        require(blues[f] == expected, "incorrect material on face " + std::to_string(f) +
                " (blue " + std::to_string(blues[f]) + ", expected " + std::to_string(expected) + ")");
    }
}

void invalid(const std::string &extra, const std::string &message, bool strict = false) {
    File layer(mesh(extra));
    UsdSceneSession session;
    UsdLoadOptions opts;
    opts.camera_name = "Camera";
    opts.time_code = 1.;
    opts.strict = strict;
    auto result = session.load_usd_file(layer.path, opts);
    require(!result.ok && std::any_of(result.diagnostics.begin(), result.diagnostics.end(),
        [&](const auto &s) { return s.find(message) != std::string::npos; }), "missing error for " + message);
}

#ifdef PSYCLES_TEST_ADAPTIVE
void verify_offscreen_policy(UsdLoadOptions options) {
    options.adaptive_subdivision = true;
    options.subdiv_level = 0;
    options.subdivision_pixel_error = .1f;
    options.material_purpose = UsdMaterialPurpose::full;
    options.time_code = 1.;
    const auto counts = [&](std::string property, bool full = false) {
        const auto stage = "class \"Proto\" {\n" + mesh() + R"usd(
}
def Xform "A" (
    instanceable = true
    prepend inherits = </Proto>
) {
    double3 xformOp:translate = (6,0,0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
def Xform "B" (
    instanceable = true
    prepend inherits = </Proto>
) {
    double3 xformOp:translate = (7,0,0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    )usd" + property + "\n}\n";
        File file(stage);
        options.adaptive_offscreen = full;
        UsdSceneSession session;
        auto result = session.load_usd_file(file.path, options);
        require(result.ok && result.stats.logical_meshes == 2u, "offscreen prototype failed");
        const auto &scene = session.snapshot();
        require(scene.instances.size() == 2u && scene.geometries.size() == 1u,
                "offscreen override culled or split the prototype");
        return scene.geometries.begin()->second.triangles.size();
    };
    for (const bool merge : {false, true}) {
        options.merge_static_meshes = merge;
        const auto coarse = counts("");
        const auto all = counts("", true);
        require(coarse == 4u && all > coarse, "offscreen policy did not affect the shared mesh");
        require(counts("token primvars:psycles:subdivision:offscreen = \"adaptive\"") == all,
                "late instance did not preserve adaptive tessellation for reflection");
        require(counts("int primvars:psycles:subdivision:minLevel = 2") == 64u,
                "late instance minimum was not applied");
    }
}

void verify_proxy_batches(UsdLoadOptions options) {
    // Cross a batch boundary. B and C share a material variant. A uses
    // a second variant that collapses both effective bindings to red.
    std::string layer = "class \"Proto\" {\n";
    for (int i = 0; i < 19; ++i) {
        auto part = mesh(R"usd(
    texCoord2f[] primvars:st = [(0,0), (1,0), (1,1), (0,1), (1,0), (2,0), (2,1), (1,1)] (
        interpolation = "faceVarying"
    )
    uniform token[] xformOpOrder = ["xformOp:translate"]
    double3 xformOp:translate = ()usd" + std::to_string(i * 3) + ",0,0)");
        part.replace(part.find("\"M\""), 3, "\"M" + std::to_string(i) + "\"");
        layer += part;
    }
    layer += R"usd(
}
def Xform "A" (
    instanceable = true
    prepend inherits = </Proto>
    prepend apiSchemas = ["MaterialBindingAPI"]
) {
    rel material:binding:full = </Red> (bindMaterialAs = "strongerThanDescendants")
}
def Xform "B" (
    instanceable = true
    prepend inherits = </Proto>
) {
    double3 xformOp:scale = (1,2,1)
    uniform token[] xformOpOrder = ["xformOp:scale"]
}
def Xform "C" (
    instanceable = true
    prepend inherits = </Proto>
) {
    double3 xformOp:translate = (0,3,0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
)usd";
    options.merge_static_meshes = true;
    options.adaptive_subdivision = true;
    options.material_purpose = UsdMaterialPurpose::full;
    options.time_code = 2.;
    File stage(layer);
    UsdSceneSession serial, parallel;
#ifdef _WIN32
    _putenv_s("PSYCLES_USD_FAST_LOAD", "1");
    _putenv_s("PSYCLES_USD_PARALLEL_MESHES", "0");
#else
    setenv("PSYCLES_USD_FAST_LOAD", "1", 1);
    setenv("PSYCLES_USD_PARALLEL_MESHES", "0", 1);
#endif
    const auto a = serial.load_usd_file(stage.path, options);
#ifdef _WIN32
    _putenv_s("PSYCLES_USD_PARALLEL_MESHES", "1");
#else
    setenv("PSYCLES_USD_PARALLEL_MESHES", "1", 1);
#endif
    const auto b = parallel.load_usd_file(stage.path, options);
    require(a.ok && b.ok && a.stats.logical_meshes == 57u && b.stats.logical_meshes == 57u,
            "lost a proxy or an instance");
    const auto &x = serial.snapshot(), &y = parallel.snapshot();
    require(x.geometries.size() == 2 && x.geometries.size() == y.geometries.size() &&
            x.instances.size() == 3 && x.instances.size() == y.instances.size(),
            "proxy batching changed geometry sharing");
    for (const auto &[id, m] : x.geometries) {
        const auto &n = y.geometries.at(id);
        require(!m.triangles.empty() && m.positions == n.positions && m.triangles == n.triangles &&
                !m.normals.values.empty() && m.normals.values == n.normals.values &&
                !m.uv.values.empty() && m.uv.values == n.uv.values &&
                m.triangle_material_slots == n.triangle_material_slots &&
                m.material_slots == n.material_slots && m.triangle_smooth == n.triangle_smooth &&
                m.triangle_ptex_face_data == n.triangle_ptex_face_data &&
                m.triangle_ptex_face_id == n.triangle_ptex_face_id && m.ptex_uv.values == n.ptex_uv.values,
                "proxy mesh buffers changed");
    }
    for (const auto &[id, i] : x.instances) {
        const auto &j = y.instances.at(id);
        require(i.geometry == j.geometry && i.transform == j.transform &&
                i.visibility_mask == j.visibility_mask && i.material_overrides == j.material_overrides,
                "instance slots, transforms or visibility changed");
    }
    verify(layer, options, 0, 57, 19);

    const auto index = layer.find("1: [1], 2: [0]");
    layer.replace(index, std::string("1: [1], 2: [0]").size(), "1: [1], 2: [2]");
    File invalid_layer(layer);
    UsdSceneSession invalid_session;
    const auto bad = invalid_session.load_usd_file(invalid_layer.path, options);
    require(!bad.ok && std::any_of(bad.diagnostics.begin(), bad.diagnostics.end(), [](const auto &line) {
        return line.find("out-of-range face index") != std::string::npos;
    }), "worker lost a subset error");
}
#endif

void run() {
    UsdLoadOptions opt;
    opt.camera_name = "Camera";
    opt.film_width = 480;
    opt.film_height = 320;
    for (bool merge : {false, true}) {
        opt.merge_static_meshes = merge;
        opt.material_purpose = UsdMaterialPurpose::full;
        opt.time_code = 1.;
        verify(mesh(), opt, 1);
        opt.subdiv_level = 2;
        opt.time_code = 2.;
        verify(mesh(), opt, 0);
        opt.subdiv_level = 0;
#ifdef PSYCLES_TEST_ADAPTIVE
        opt.adaptive_subdivision = true;
        verify(mesh(), opt, 0);
        opt.adaptive_subdivision = false;
#endif
        opt.material_purpose = UsdMaterialPurpose::preview;
        verify(mesh(), opt, -1);
        opt.material_purpose = UsdMaterialPurpose::full;
        verify(R"usd(def Xform "A" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    rel material:binding:full = </Red> (bindMaterialAs = "strongerThanDescendants")
)usd" + mesh() + "\n}\n", opt, -1);
        // Both slots on the first placement have the same effective material.
        // A second placement of that prototype must still be able to separate them.
        verify("class \"Proto\" {\n" + mesh() + R"usd(
}
def Xform "A" (
    instanceable = true
    prepend inherits = </Proto>
    prepend apiSchemas = ["MaterialBindingAPI"]
) {
    rel material:binding:full = </Red> (bindMaterialAs = "strongerThanDescendants")
}
def Xform "B" (
    instanceable = true
    prepend inherits = </Proto>
) {}
)usd", opt, 0, 2, 1);
        opt.include_point_instancers = true;
        opt.pi_spatial_batch = merge;
        verify(R"usd(def PointInstancer "Copies" {
    rel prototypes = [</Copies/M>]
    int[] protoIndices = [0,0]
    point3f[] positions = [(-2,0,0),(2,0,0)]
)usd" + mesh() + "\n}\n", opt, 0, 2);
        opt.include_point_instancers = false;
    }
    verify(mesh("    uniform token subsetFamily:materialBind:familyType = \"partition\""), opt, 0);
    invalid("    uniform token subsetFamily:materialBind:familyType = \"partition\"", "incomplete face partition", true);
    for (int face : {-1, 1, 2}) {
        invalid(R"usd(
    def GeomSubset "Invalid" {
        uniform token elementType = "face"
        uniform token familyName = "materialBind"
        int[] indices = [)usd" + std::to_string(face) + "]\n    }\n", "overlapping or out-of-range face index");
    }
#ifdef PSYCLES_TEST_ADAPTIVE
    verify_offscreen_policy(opt);
    verify_proxy_batches(opt);
#endif
}

} // namespace

int main() try {
    run();
    std::cout << "USD face material bindings passed\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "USD face material bindings: " << e.what() << '\n';
    return 1;
}
