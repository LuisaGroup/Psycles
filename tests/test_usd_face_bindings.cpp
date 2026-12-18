#include <psycles/frontend_usd/usd_scene_loader.h>

#include <algorithm>
#include <array>
#include <chrono>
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

void invalid(const std::string &extra, const std::string &message) {
    File layer(mesh(extra));
    UsdSceneSession session;
    UsdLoadOptions opts;
    opts.camera_name = "Camera";
    opts.time_code = 1.;
    auto result = session.load_usd_file(layer.path, opts);
    require(!result.ok && std::any_of(result.diagnostics.begin(), result.diagnostics.end(),
        [&](const auto &s) { return s.find(message) != std::string::npos; }), "missing error for " + message);
}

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
    invalid("    uniform token subsetFamily:materialBind:familyType = \"partition\"", "incomplete face partition");
    for (int face : {-1, 1, 2}) {
        invalid(R"usd(
    def GeomSubset "Invalid" {
        uniform token elementType = "face"
        uniform token familyName = "materialBind"
        int[] indices = [)usd" + std::to_string(face) + "]\n    }\n", "overlapping or out-of-range face index");
    }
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
