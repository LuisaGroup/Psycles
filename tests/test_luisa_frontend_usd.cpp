#include <psycles/compiler/core_nodes.h>
#include <psycles/contract/compound_lens.h>
#include <psycles/sampling/compound_lens_setup.h>
#include <psycles/sampling/compound_lens_table.h>
#include <psycles/contract/render.h>
#include <psycles/contract/scene.h>
#include <psycles/frontend_usd/usd_scene_loader.h>
#include <psycles/frontend_usd/usd_space.h>
#include <psycles/io/image.h>

#if defined(PSYCLES_WITH_OPENIMAGEIO)
#include "native_exr_fixture.h"
#endif
#include <psycles/luisa/device_execution.h>
#include <psycles/luisa/path_tracer.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <utility>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/runtime/context.h>
#include <luisa/runtime/rtx/accel.h>

#if defined(PSYCLES_HAS_PTEX)
#include <Ptexture.h>
#endif

namespace {

using namespace psycles::contract;
using namespace psycles::frontend_usd;
using namespace psycles::luisa_backend;

void expect(bool condition, const std::string &message) {
    if (!condition) {
        std::cerr << "test_luisa_frontend_usd FAIL: " << message << std::endl;
        throw std::runtime_error{message};
    }
}

[[nodiscard]] std::vector<float> render_frame(RenderSession &session,
                                              const RenderSettings &settings,
                                              std::uint32_t samples = 8u) {
    psycles::io::MemoryOutputSink sink;
    expect(session.render_samples(
               SampleRange{.first = 0u, .count = samples, .offset = 0u, .total = samples},
               sink),
           "render_samples failed");
    const auto *combined = sink.find(PassKind::combined);
    expect(combined != nullptr, "Combined pass missing");
    expect(combined->extent.width == settings.full_extent.width &&
               combined->extent.height == settings.full_extent.height,
           "rendered extent mismatch");
    for (const float v : combined->pixels) {
        expect(std::isfinite(v), "non-finite pixel in USD render");
    }
    return combined->pixels;
}

[[nodiscard]] double mean_lum(const std::vector<float> &rgba) {
    const std::size_t n = rgba.size() / 4u;
    double sum = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        sum += (static_cast<double>(rgba[i * 4u + 0u]) +
                static_cast<double>(rgba[i * 4u + 1u]) +
                static_cast<double>(rgba[i * 4u + 2u])) /
               3.0;
    }
    return sum / static_cast<double>(n);
}

[[nodiscard]] double mean_abs_diff(const std::vector<float> &a,
                                   const std::vector<float> &b) {
    expect(a.size() == b.size(), "frame buffer size mismatch");
    const std::size_t n = a.size() / 4u;
    double sum = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        sum += std::abs(a[i * 4u + 0u] - b[i * 4u + 0u]) +
               std::abs(a[i * 4u + 1u] - b[i * 4u + 1u]) +
               std::abs(a[i * 4u + 2u] - b[i * 4u + 2u]);
    }
    return sum / static_cast<double>(n * 3u);
}

[[nodiscard]] double rgb_rmse(const std::vector<float> &a,
                              const std::vector<float> &b) {
    expect(a.size() == b.size(), "rgb_rmse buffer size mismatch");
    const std::size_t n = a.size() / 4u;
    double sq_sum = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        for (std::size_t c = 0u; c < 3u; ++c) {
            const double d = static_cast<double>(a[i * 4u + c]) -
                             static_cast<double>(b[i * 4u + c]);
            sq_sum += d * d;
        }
    }
    return std::sqrt(sq_sum / static_cast<double>(n * 3u));
}

[[nodiscard]] double rgb_max_abs_diff(const std::vector<float> &a,
                                      const std::vector<float> &b) {
    expect(a.size() == b.size(), "rgb_max_abs_diff buffer size mismatch");
    const std::size_t n = a.size() / 4u;
    double m = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        for (std::size_t c = 0u; c < 3u; ++c) {
            m = std::max(m, std::abs(static_cast<double>(a[i * 4u + c]) -
                                     static_cast<double>(b[i * 4u + c])));
        }
    }
    return m;
}

[[nodiscard]] std::uint64_t parse_json_u64_field(
    const std::string &json, std::string_view key) {
    const std::string pat = "\"" + std::string{key} + "\":";
    const std::size_t pos = json.find(pat);
    expect(pos != std::string::npos,
           "missing JSON key '" + std::string{key} + "' in: " + json);
    std::size_t cur = pos + pat.size();
    while (cur < json.size() &&
           (json[cur] == ' ' || json[cur] == '\t')) {
        ++cur;
    }
    std::uint64_t val = 0ull;
    const auto [ptr, ec] = std::from_chars(
        json.data() + cur, json.data() + json.size(), val);
    expect(ec == std::errc{},
           "failed to parse u64 for JSON key '" + std::string{key} + "'");
    return val;
}

constexpr const char *kTestUsdaScene = R"usda(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 0.5
)

def Xform "World"
{
    def Scope "Looks"
    {
        def Material "MatPreview"
        {
            token outputs:surface.connect = </World/Looks/MatPreview/PreviewSurface.outputs:surface>
            def Shader "PreviewSurface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.85, 0.24, 0.14)
                float inputs:roughness = 0.35
                float inputs:metallic = 0.0
            }
        }

        def Material "MatGlass"
        {
            token outputs:surface.connect = </World/Looks/MatGlass/OpenPBR.outputs:out>
            def Shader "OpenPBR"
            {
                uniform token info:id = "ND_open_pbr_surface_surfaceshader"
                float inputs:transmission_weight = 1.0
                color3f inputs:transmission_color = (0.96, 0.99, 1.0)
                float inputs:specular_ior = 1.52
                float inputs:specular_roughness = 0.02
                float inputs:transmission_dispersion_abbe_number = 24.0
            }
        }
    }

    def Mesh "ProtoCube"
    {
        rel material:binding = </World/Looks/MatPreview>
        point3f[] points = [
            (-0.35, -0.35, -0.35), (0.35, -0.35, -0.35), (0.35, 0.35, -0.35), (-0.35, 0.35, -0.35),
            (-0.35, -0.35,  0.35), (0.35, -0.35,  0.35), (0.35, 0.35,  0.35), (-0.35, 0.35,  0.35)
        ]
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [
            0, 3, 2, 1,
            4, 5, 6, 7,
            0, 1, 5, 4,
            3, 7, 6, 2,
            0, 4, 7, 3,
            1, 2, 6, 5
        ]
    }

    def PointInstancer "Instancer"
    {
        rel prototypes = [</World/ProtoCube>]
        int[] protoIndices = [0, 0]
        point3f[] positions = [(-1.3, -0.4, 0.4), (1.3, -0.4, 0.4)]
        float3[] scales = [(1.0, 1.0, 1.0), (1.0, 1.0, 1.0)]
    }

    def Mesh "BackWall"
    {
        rel material:binding = </World/Looks/MatPreview>
        float3 xformOp:translate = (0.0, 0.0, -1.2)
        point3f[] points = [(-3.0, -2.5, 0.0), (3.0, -2.5, 0.0), (3.0, 2.5, 0.0), (-3.0, 2.5, 0.0)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
    }

    def Mesh "GlassBlock"
    {
        rel material:binding = </World/Looks/MatGlass>
        float3 xformOp:translate = (0.0, 0.0, 1.2)
        point3f[] points = [
            (-0.8, -0.8, -0.35), (0.8, -0.8, -0.35), (0.8, 0.8, -0.35), (-0.8, 0.8, -0.35),
            (-0.8, -0.8,  0.35), (0.8, -0.8,  0.35), (0.8, 0.8,  0.35), (-0.8, 0.8,  0.35)
        ]
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [
            0, 3, 2, 1,
            4, 5, 6, 7,
            0, 1, 5, 4,
            3, 7, 6, 2,
            0, 4, 7, 3,
            1, 2, 6, 5
        ]
    }

    def BasisCurves "AccentStrand"
    {
        rel material:binding = </World/Looks/MatPreview>
        point3f[] points = [(-1.4, 1.0, 0.6), (-0.4, 1.2, 0.6), (0.4, 1.2, 0.6), (1.4, 1.0, 0.6)]
        int[] curveVertexCounts = [4]
        float[] widths = [0.22, 0.22, 0.22, 0.22]
    }

    def DomeLight "Sky"
    {
        color3f inputs:color = (0.14, 0.16, 0.22)
        float inputs:intensity = 0.8
    }

    def RectLight "KeyRect"
    {
        float3 xformOp:translate = (0.0, 0.6, 4.8)
        color3f inputs:color = (1.0, 0.95, 0.88)
        float inputs:intensity = 45.0
        float inputs:width = 2.0
        float inputs:height = 2.0
    }

    def Camera "MainCam"
    {
        float3 xformOp:translate = (0.0, 0.0, 6.2)
        float focalLength = 42.0
        float horizontalAperture = 24.0
        float verticalAperture = 24.0
    }
}
)usda";

#ifdef PSYCLES_HAS_OPENUSD
void test_usd_compound_lens(const std::filesystem::path &dir) {
    // Spherical biconvex singlet. File dimensions are mm, independent of USD stage units.
    const auto path = dir / "optical_camera.usda";
    {
        std::ofstream dat(dir / "test_lens.dat");
        dat << "50 5 1.5 22   -50 2 1 22 # two surfaces\n0 0\n0 18\n";
        std::ofstream out(path);
        out << R"usd(#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
    startTimeCode = -5
    endTimeCode = 3
)
def Camera "Eye" {
    float horizontalAperture = 0.24
    float verticalAperture = 0.16
    float focalLength = 0.5
    float focusDistance = 0.887
    float fStop = 2
    custom float[] psycles:lens:abbeNumbers.timeSamples = {
        -5: [60,0,8], -4: [60,10,0], -3: [45], -2: [-45,0,0], -1: [50,0,0], 0: [0,0,0]
    }
    custom asset psycles:lens:file.timeSamples = {
        0: @./test_lens.dat@,
        3: @./missing_lens.dat@
    }
    custom float psycles:lens:stopDiameterMm.timeSamples = {
        0: 8, 1: 12, 2: 0, 3: 8
    }
}
def Mesh "Card" {
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-1,-1,-1),(1,-1,-1),(0,1,-1)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0,1,2]
}
)usd";
    }

    UsdLoadOptions opts;
    opts.time_code = 0.;
    opts.enable_depth_of_field = true;
    UsdSceneSession ordinary;
    expect(ordinary.load_usd_file(path, opts).ok &&
               ordinary.snapshot().cameras.begin()->second.model.effective_kind() == CameraModelKind::standard,
           "compound lens must be opt-in");
    opts.use_authored_camera_model = true;
    opts.enable_depth_of_field = false;
    UsdSceneSession pinhole;
    expect(pinhole.load_usd_file(path, opts).ok &&
               pinhole.snapshot().cameras.begin()->second.model.effective_kind() == CameraModelKind::standard &&
               pinhole.snapshot().cameras.begin()->second.aperture_radius == 0.f,
           "disabled depth of field must not enable a physical pupil");
    opts.enable_depth_of_field = true;
    opts.retain_stage_for_animation = true;
    UsdSceneSession session;
    expect(session.load_usd_file(path, opts).ok, "failed to load relative optical prescription");
    const auto eye = session.find_camera("/Eye").value();
    const auto &cam = session.snapshot().cameras.at(eye);
    const auto lens = cam.model.compound_lens;
    expect(cam.model.effective_kind() == CameraModelKind::compound_lens &&
               lens && lens->valid() && lens->surfaces.size() == 3u,
           "sampled optical prescription must reach the camera contract");
    expect(cam.sensor && std::abs(cam.sensor->width_mm - 24.f) < 1.e-5f &&
               std::abs(cam.sensor->height_mm - 16.f) < 1.e-5f &&
               std::abs(cam.focal_distance - .887f) < 1.e-6f &&
               std::abs(lens->film_diagonal - std::hypot(.024f, .016f)) < 1.e-6f &&
               std::abs(lens->surfaces.front().opening - .004f) < 1.e-7f,
           "gate, focus or stop diameter was not converted to physical units");
    expect(lens->dispersion.empty(), "zero Abbe numbers must keep the achromatic layout");
    const auto revision = session.snapshot().revision;
    expect(session.advance_frame(0.).committed && session.snapshot().revision == revision,
           "reloading equal lens values must not invalidate the camera");
    expect(session.advance_frame(1.).committed && session.snapshot().revision > revision &&
               std::abs(session.snapshot().cameras.at(eye).model.compound_lens->surfaces.front().opening -
                        .006f) < 1.e-7f,
           "iris-only update must reach the calibrated surfaces");
    expect(session.advance_frame(0.).committed, "restore the aperture");
    const auto before_dispersion = session.snapshot().revision;
    expect(session.advance_frame(-1.).committed && session.snapshot().revision > before_dispersion,
           "an Abbe-only edit must invalidate the camera");
    const auto &optics = *session.snapshot().cameras.at(eye).model.compound_lens;
    expect(optics.valid() && optics.dispersion.size() == 3u && optics.pupil == lens->pupil &&
               optics.effective_focal_length == lens->effective_focal_length,
           "chromatic offsets must not refocus the lens or move the physical pupil");
    namespace optical = psycles::sampling::lens;
    const auto eta = [&](size_t i, float wavelength_nm) {
        const auto &c = optics.dispersion.at(i);
        return optical::relative_ior(optics.surfaces.at(i).incident_over_exit,
                                     c[0], c[1], optical::dispersion_coordinate(wavelength_nm));
    };
    for (float nm : {486.1327f, 587.5618f, 656.2725f}) {
        expect(eta(0,nm) == 1.f && std::abs(eta(1,nm)*eta(2,nm)-1.f) < 2.e-6f,
               "stop is neutral and the two singlet interface ratios must be reciprocal");
    }
    expect(std::abs(eta(2,587.5618f)-1.5f) < 2.e-6f &&
               std::abs(eta(2,486.1327f)-eta(2,656.2725f)-.01f) < 2.e-6f,
           "Cauchy interpolation must preserve n_d and the F-C Abbe interval");
    std::vector<float> table(optical::lens_header);
    optical::append_calibration(optics,table);
    const size_t slope = optical::surface_base + 4u*optics.surfaces.size();
    expect(table.size()==slope+6u && table[slope+3u]==table[slope+4u] && table[slope+3u]>0.f,
           "pupil table must preserve the film-to-scene interface order");
    const auto good_revision = session.snapshot().revision;
    for (double frame : {2., 3., -2., -3., -4., -5.}) {
        const auto change = session.advance_frame(frame);
        expect(!change.committed && !change.diagnostics.empty() &&
                   session.snapshot().revision == good_revision,
               "invalid optical input must leave the prior camera intact");
        UsdSceneSession invalid;
        opts.time_code = frame;
        expect(!invalid.load_usd_file(path, opts).ok, "invalid optics must not fall back silently");
    }
}

void test_ptex_face_primvars(const std::filesystem::path &dir) {
    const auto layer = dir / "face_index_domains.usda";
    {
        std::ofstream out(layer);
        out << R"usd(#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Xform "World" {
    def Camera "Camera" {}
    def Xform "Group" {
        int primvars:glimpse:userData:ptexFaceIndexOffset = 141
)usd";
        auto mesh = [&](const char *name, const char *attributes) {
            out << "        def Mesh \"" << name << "\" {\n"
                << attributes << R"usd(
            uniform token subdivisionScheme = "none"
            point3f[] points = [(0,0,0),(1,0,0),(2,0,0),(0,1,0),(1,1,0),(2,1,0)]
            int[] faceVertexCounts = [4,4]
            int[] faceVertexIndices = [0,1,4,3,1,2,5,4]
        }
)usd";
        };
        mesh("Inherited", "");
        mesh("Scalar", "int primvars:glimpse:userData:ptexFaceIndexOffset = 304");
        mesh("Indexed", R"usd(int[] primvars:glimpse:userData:ptexFaceIndexOffset = [0,176]
            int[] primvars:glimpse:userData:ptexFaceIndexOffset:indices = [1])usd");
        mesh("PerFace", R"usd(int[] primvars:glimpse:userData:ptexFaceIndexOffset = [12,6] (interpolation = "uniform")
            int[] primvars:glimpse:userData:ptexFaceIndexOffset:indices = [1,0])usd");
        mesh("Canonical", R"usd(int primvars:ptexFaceOffset = 8
            int primvars:glimpse:userData:ptexFaceIndexOffset = 8)usd");
        mesh("Explicit", R"usd(int[] primvars:ptexFaceIndex = [4,7] (interpolation = "uniform")
            int[] primvars:ptexFaceIndex:indices = [1,0]
            int primvars:glimpse:userData:ptexFaceIndexOffset = 4)usd");
        out << "    }\n}\n";
        expect(out.good(), "could not write Ptex face index test");
    }
    UsdLoadOptions opts;
    opts.camera_name = "Camera";
    opts.merge_static_meshes = false;
    UsdSceneSession scene;
    expect(scene.load_usd_file(layer, opts).ok, "Ptex face index test did not load");
    const auto check = [&](std::string name, unsigned a, unsigned b) {
        const auto id = scene.find_instance("/World/Group/" + name);
        expect(id.has_value(), "missing face index test mesh " + name);
        const auto &data = scene.snapshot();
        const auto &mesh = data.geometries.at(data.instances.at(*id).geometry);
        expect(mesh.triangle_ptex_face_id == std::vector<std::uint32_t>{a, a, b, b} &&
                   mesh.triangle_ptex_face_data ==
                       std::vector<std::uint32_t>{2*a, 2*a+1, 2*b, 2*b+1},
               "incorrect Ptex face index or packed triangle ID for " + name);
    };
    check("Scalar", 304, 305);
    check("Inherited", 141, 142);
    check("Indexed", 176, 177);
    check("PerFace", 6, 12);
    check("Canonical", 8, 9);
    check("Explicit", 7, 4);
}
#endif

#if defined(PSYCLES_HAS_PTEX)
void test_dense_displaced_cage(const std::filesystem::path &dir) {
    // A dense, planar YZ cage separates displacement from tessellation
    // and makes an accidental world-Z displacement easy to detect.
    constexpr int width = 400, height = 251, faces = width * height;
    static_assert(faces > 100000);
    Ptex::String error;
    auto *writer = Ptex::PtexWriter::open((dir / "height.ptx").string().c_str(),
        Ptex::mt_quad, Ptex::dt_float, 1, -1, faces, error, true);
    expect(writer != nullptr, "Ptex displacement writer failed");
    const float texel = 0.75f;
    for (int i = 0; i < faces; ++i) {
        expect(writer->writeConstantFace(i, Ptex::FaceInfo{Ptex::Res{0, 0}}, &texel),
               "Ptex displacement face write failed");
    }
    const bool closed = writer->close(error);
    writer->release();
    expect(closed, "Ptex displacement close failed");
    const auto path = dir / "dense.usda";
    {
        std::ofstream out(path);
        out << R"usd(#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)
def Material "Stone" {
    token outputs:ri:surface.connect = </Stone/Base.outputs:bxdf_out>
    token outputs:ri:displacement.connect = </Stone/Displace.outputs:displace>
    def Shader "Base" {
        uniform token info:id = "PxrDisneyBsdf"
        color3f inputs:baseColor = (1,1,1)
        token outputs:bxdf_out
    }
    def Shader "Displace" {
        uniform token info:id = "PxrDisplace"
        float inputs:dispAmount = 0.5
        float inputs:dispScalar.connect = </Stone/Remap.outputs:resultF>
        token outputs:displace
    }
    def Shader "Remap" {
        uniform token info:id = "PxrDispTransform"
        float inputs:dispCenter = 0.5
        int inputs:dispRemapMode = 2
        float inputs:dispScalar.connect = </Stone/Texture.outputs:resultR>
        float outputs:resultF
    }
    def Shader "Texture" {
        uniform token info:id = "PxrPtexture"
        asset inputs:filename = @height.ptx@
        float outputs:resultR
    }
}
def Mesh "Grid" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    uniform token subdivisionScheme = "catmullClark"
    rel material:binding = </Stone>
    point3f[] points = [)usd";
        for (int y = 0; y <= height; ++y) {
            for (int x = 0; x <= width; ++x) {
                out << (x + y == 0 ? "" : ",") << "(0," << x << ',' << y << ')';
            }
        }
        out << "]\n    int[] faceVertexCounts = [4";
        for (int i = 1; i < faces; ++i) { out << ",4"; }
        out << "]\n    int[] faceVertexIndices = [";
        for (int i = 0; i < faces; ++i) {
            const int p = i + i / width;
            out << (i ? "," : "") << p << ',' << p + 1 << ',' << p + width + 2
                << ',' << p + width + 1;
        }
        out << "]\n}\n";
        expect(out.good(), "dense USD write failed");
    }
    const auto check = [&](bool enabled, int level, bool flat) {
        UsdSceneSession usd;
        UsdLoadOptions opts;
        opts.merge_static_meshes = false;
        opts.enable_ptex_textures = true;
        opts.enable_displacement = enabled;
        opts.subdiv_level = level;
        opts.flat_cage = flat;
        const auto loaded = usd.load_usd_file(path, opts);
        expect(loaded.ok && usd.snapshot().geometries.size() == 1u, "dense USD import failed");
        const auto &mesh = usd.snapshot().geometries.begin()->second;
        expect(mesh.triangles.size() == faces * (level == 1 ? 8u : 2u),
               "dense cage ignored requested tessellation");
        expect(!mesh.positions.empty(), "dense cage has no positions");
        for (const auto &v : mesh.positions) {
            expect(std::abs(v.x - (enabled ? 0.25f : 0.0f)) < 1.0e-5f,
                   "dense cage missing Ptex displacement or used the wrong direction");
        }
        if (flat) { expect(mesh.normals.values.empty(), "flat cage generated shading normals"); }
    };
    check(false, -1, false);
    check(true, -1, false);
    check(true, 0, true);
    check(true, 1, false);
    std::cout << "[PASS] Dense Ptex displacement and explicit tessellation\n";
}

void test_partitioned_ptex_face_offsets(const std::filesystem::path &dir,
                                        luisa::compute::Device &device) {
    // The local file has exactly the two coarse faces of one prototype.
    // The shared atlas contains another prototype's two faces before these.
    const std::array<std::array<std::uint8_t, 3u>, 4u> colors{{
        {255u, 0u, 0u}, {0u, 255u, 0u}, {0u, 0u, 255u}, {255u, 255u, 0u}}};
    const auto write_texture = [&](const char *name, int faces) {
        Ptex::String error;
        auto *writer = Ptex::PtexWriter::open((dir / name).string().c_str(),
            Ptex::mt_quad, Ptex::dt_uint8, 3, -1, faces, error, true);
        expect(writer != nullptr, "Ptex face regression writer failed");
        for (int i = 0; i < faces; ++i) {
            expect(writer->writeConstantFace(i, Ptex::FaceInfo{Ptex::Res{2, 2}}, colors[i].data()),
                   "Ptex face regression write failed");
        }
        if (faces == 2) {
            const std::int32_t physical_corners[]{0, 1, 4, 3, 1, 2, 5, 4};
            writer->writeMeta("PtexFaceVertIndices", physical_corners, 8);
        }
        const bool closed = writer->close(error);
        writer->release();
        expect(closed, "Ptex face regression close failed");
    };
    write_texture("local.ptx", 2);
    write_texture("shared.ptx", 4);
    const auto layer = dir / "prototype_ptex_offsets.usda";
    {
        std::ofstream out(layer);
        out << R"usda(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1
)
def Xform "World" {
    def Camera "Cam" {
        float focalLength = 24
        float horizontalAperture = 24
        float verticalAperture = 12
        double3 xformOp:translate = (0, 0, 6)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
)usda";
        for (const std::string name : {"local", "shared"}) {
            out << "    def Material \"" << name << "\" {\n"
                << "        token outputs:ri:surface.connect = </World/" << name << "/PBR.outputs:bxdf_out>\n"
                << "        def Shader \"PBR\" {\n"
                << "            uniform token info:id = \"PxrDisneyBsdf\"\n"
                << "            color3f inputs:baseColor.connect = </World/" << name << "/Tex.outputs:resultRGB>\n"
                << "            float inputs:roughness = 1\n            token outputs:bxdf_out\n        }\n"
                << "        def Shader \"Tex\" {\n            uniform token info:id = \"PxrPtexture\"\n"
                << "            asset inputs:filename = @" << name << ".ptx@\n"
                << "            int inputs:linearize = 0\n            color3f outputs:resultRGB\n        }\n    }\n";
        }
        out << R"usda(    def PointInstancer "PI" {
        rel prototypes = [</World/PI/Local>, </World/PI/Shared>, </World/PI/Zero>, </World/PI/Explicit>, </World/PI/SmallOffset>, </World/PI/Atlas>, </World/PI/LocalAlias>]
        int[] protoIndices = [0, 1, 2, 3, 4, 5, 6, 3]
        point3f[] positions = [(-2.25,-0.65,0), (-0.75,-0.65,0), (0.75,-0.65,0), (2.25,-0.65,0),
                               (-2.25, 0.65,0), (-0.75, 0.65,0), (0.75, 0.65,0), (2.25, 0.65,0)]
)usda";
        const std::array<const char *, 7u> names{"Local", "Shared", "Zero", "Explicit", "SmallOffset", "Atlas", "LocalAlias"};
        const std::array<const char *, 7u> face_ids{
            "int primvars:ptexFaceOffset = 37", "int primvars:ptexFaceOffset = 2",
            "int primvars:ptexFaceOffset = 0", "int[] primvars:ptexFaceIndex = [1,0]",
            R"usd(int[] primvars:ptexFaceOffset = [1] (interpolation = "constant"))usd",
            "int primvars:glimpse:userData:ptexFaceIndexOffset = 2",
            "int primvars:glimpse:userData:ptexFaceIndexOffset = 141"};
        for (std::size_t i = 0; i < names.size(); ++i) {
            out << "        def Mesh \"" << names[i] << "\" (prepend apiSchemas = [\"MaterialBindingAPI\"]) {\n"
                << "            rel material:binding = </World/" << (i == 1u || i == 5u ? "shared" : "local") << ">\n"
                << "            " << face_ids[i] << '\n'
                << R"usda(            uniform token subdivisionScheme = "none"
            point3f[] points = [(-0.7,-0.45,0), (0,-0.45,0), (0.7,-0.45,0),
                                (-0.7,0.45,0), (0,0.45,0), (0.7,0.45,0)]
            int[] faceVertexCounts = [4, 4]
)usda";
            if (i == 4u) {
                out << "            uniform token orientation = \"leftHanded\"\n"
                    << "            int[] faceVertexIndices = [0,3,4,1, 1,4,5,2]\n";
            } else {
                out << "            int[] faceVertexIndices = [0,1,4,3, 1,2,5,4]\n";
            }
            out << "        }\n";
        }
        out << "    }\n}\n";
        expect(out.good(), "Ptex face regression USD write failed");
    }
    const auto evaluate = [&](bool partitioned) {
        UsdLoadOptions opts;
        opts.camera_name = "Cam";
        opts.include_point_instancers = true;
        opts.merge_static_meshes = false;
        opts.enable_ptex_textures = true;
        opts.pi_spatial_batch = false;
        opts.lossless_pi_partition = partitioned;
        opts.pi_partition_threshold = 1u;
        opts.pi_partition_max_cells = 8u;
        opts.pi_partition_max_insts_per_cell = 2u;
        UsdSceneSession usd;
        const auto loaded = usd.load_usd_file(layer, opts);
        expect(loaded.ok && (partitioned ? loaded.stats.partitioned_pi_instances : loaded.stats.emitted_pi_instances) == 8u,
               "Ptex face regression lost prototype instances");
        // Both cards have the same physical Ptex corner order. SmallOffset
        // authors reversed quad loops and leftHanded orientation. Check the
        // physical UV of each generated triangle corner by source point ID.
        unsigned orientation_cases = 0;
        for (const auto &[gid, mesh] : usd.snapshot().geometries) {
            if (!mesh.name.ends_with("/SmallOffset") && !mesh.name.ends_with("/Local")) continue;
            ++orientation_cases;
            expect(mesh.triangles.size() == 4u && mesh.ptex_uv.values.size() == 12u,
                   "Ptex UV regression lost quad corners");
            for (std::size_t t = 0; t < mesh.triangles.size(); ++t) {
                const auto face = static_cast<unsigned>(t / 2u);
                for (unsigned k = 0; k < 3u; ++k) {
                    const auto point = mesh.triangles[t][k];
                    const auto uv = mesh.ptex_uv.values[t * 3u + k];
                    expect(point < 6u && uv.x == static_cast<float>(point % 3u - face) &&
                               uv.y == static_cast<float>(point / 3u),
                           "Ptex physical corner UV differs on " + mesh.name);
                }
            }
        }
        expect(orientation_cases == 2u, "Ptex UV regression lost local prototype meshes");
        LuisaPathTracerOptions options;
        options.scheduler = LuisaPathScheduler::wavefront_staged;
        options.virtual_texture_cache.enabled = true;
        options.virtual_texture_cache.gpu_cache_budget_bytes = 4ull * 1024ull * 1024ull;
        options.ooc_instance_partition.enabled = partitioned;
        options.ooc_instance_partition.max_resident_slots = 1u;
        options.ooc_instance_partition.report_stats = true;
        LuisaPathTracerBackend renderer{luisa::compute::Device{device.impl_shared()}, options};
        auto compiled = renderer.compile_scene(usd.snapshot());
        expect(compiled.ok() && compiled.scene, "Ptex face regression compile failed");
        RenderSettings settings{
            .full_extent = {.width = 72u, .height = 36u},
            .seed = 31u, .pixel_filter = PixelFilter::box, .filter_width = 1.0f,
            .passes = {{.kind = PassKind::albedo, .name = "Albedo", .channels = 4u}}};
        auto session = renderer.create_session(*compiled.scene, settings);
        psycles::io::MemoryOutputSink sink;
        expect(session && session->render_samples({.count = 1u, .total = 1u}, sink),
               "Ptex face regression render failed");
        const auto *pass = sink.find(PassKind::albedo);
        expect(pass && pass->channels == 4u && pass->pixels.size() == 72u * 36u * 4u,
               "Ptex face regression albedo missing");
        if (partitioned) {
            const auto stats = luisa_compiled_scene_ooc_partition_stats_json(*compiled.scene);
            expect(stats && parse_json_u64_field(*stats, "evictions") > 0u, "Ptex face regression did not evict");
        }
        // Each card spans the two halves of its screen band. Explicit face
        // IDs deliberately swap the local colors. A shared atlas starts at 2.
        const std::array<std::array<unsigned, 2u>, 4u> face_colors{{
            {0u, 1u}, {2u, 3u}, {0u, 1u}, {1u, 0u}}};
        std::array<std::array<std::array<unsigned, 2u>, 4u>, 2u> counts{};
        for (unsigned y = 0; y < 36u; ++y) {
            for (unsigned x = 0; x < 72u; ++x) {
                const float *rgb = &pass->pixels[(y * 72u + x) * 4u];
                const unsigned band = x / 18u;
                const unsigned face = (x % 18u) / 9u;
                const auto &target = colors[face_colors[band][face]];
                bool matches = true;
                for (unsigned c = 0; c < 3u; ++c) {
                    expect(std::isfinite(rgb[c]), "nonfinite Ptex face albedo");
                    matches &= target[c] ? rgb[c] > 0.75f : rgb[c] < 0.1f;
                }
                counts[y / 18u][band][face] += matches;
            }
        }
        // Each row has its own oracle. The two local cards in band zero
        // exercise scalar 37 and a constant singleton array [1] independently.
        bool valid = true;
        for (const auto &row : counts) {
            for (const auto &pair : row) valid &= pair[0] >= 12u && pair[1] >= 12u;
        }
        if (!valid) {
            const auto image_path = dir / (partitioned ? "ptex_offsets_cold.pfm" : "ptex_offsets_eager.pfm");
            std::ofstream image(image_path, std::ios::binary);
            image << "PF\n72 36\n-1.0\n";
            for (int y = 35; y >= 0; --y) for (unsigned x = 0; x < 72u; ++x) {
                const auto offset = (static_cast<unsigned>(y) * 72u + x) * 4u;
                image.write(reinterpret_cast<const char *>(&pass->pixels[offset]), 3 * sizeof(float));
            }
            image.close();
            std::cerr << "Ptex albedo failure image " << image_path << '\n';
            for (unsigned row = 0; row < 2u; ++row) for (unsigned band = 0; band < 4u; ++band) {
                std::array<float, 3u> lo{1e30f,1e30f,1e30f}, hi{-1e30f,-1e30f,-1e30f};
                std::map<std::array<unsigned, 3u>, unsigned> histogram;
                for (unsigned y = row * 18u; y < (row + 1u) * 18u; ++y) {
                    for (unsigned x = band * 18u; x < (band + 1u) * 18u; ++x) {
                        std::array<unsigned, 3u> color{};
                        for (unsigned c = 0; c < 3u; ++c) {
                            const float v = pass->pixels[(y * 72u + x) * 4u + c];
                            lo[c] = std::min(lo[c], v);
                            hi[c] = std::max(hi[c], v);
                            color[c] = static_cast<unsigned>(std::lround(std::clamp(v,0.f,1.f)*255.f));
                        }
                        ++histogram[color];
                    }
                }
                std::cerr << "Ptex row " << row << " band " << band << " counts " << counts[row][band][0]
                          << "," << counts[row][band][1] << " range (" << lo[0] << "," << lo[1] << "," << lo[2]
                          << ")..(" << hi[0] << "," << hi[1] << "," << hi[2] << ") dominant";
                for (unsigned i = 0; i < 4u && !histogram.empty(); ++i) {
                    const auto it = std::max_element(histogram.begin(), histogram.end(),
                        [](const auto &a, const auto &b) { return a.second < b.second; });
                    std::cerr << " (" << it->first[0] << "," << it->first[1] << "," << it->first[2]
                              << ")x" << it->second;
                    histogram.erase(it);
                }
                std::cerr << '\n';
            }
        }
        expect(valid, "Ptex face colors disagree");
        return pass->pixels;
    };
    const auto eager = evaluate(false);
    const auto paged = evaluate(true);
    const auto difference = rgb_max_abs_diff(eager, paged);
    expect(difference < 1.0e-6, "Ptex face offset eviction parity failed");
    std::cout << "[PASS] Ptex scalar and singleton local offsets, shared, zero-offset and explicit face colors, 2592 pixel pairs, max="
              << difference << std::endl;
}
#endif

#ifdef PSYCLES_HAS_OPENUSD
void check_generated_cage_normals(const std::filesystem::path &dir) {
    // Both corners subtend 90 degrees. Their cross products have lengths
    // 8 and 1, so the two averaging rules give very different results.
    for (const bool left : {false, true}) {
        for (const bool authored : {false, true}) {
            const auto path = dir / ("cage_" + std::to_string(left) +
                                     std::to_string(authored) + ".usda");
            std::ofstream file(path);
            file << R"usda(#usda 1.0
(
    defaultPrim = "Stage"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Stage" {
    def Camera "Eye" {}
    def Mesh "Faces" {
        uniform token subdivisionScheme = "catmullClark"
        int[] faceVertexCounts = [3, 3]
        int[] faceVertexIndices = [0, 1, 2, 0, 3, 1]
        point3f[] points = [(0,0,0), (1,0,0), (0,8,0), (0,0,1)]
)usda";
            if (left) file << "        uniform token orientation = \"leftHanded\"\n";
            if (authored) {
                file << "        normal3f[] normals = [(1,0,0), (1,0,0), (1,0,0), (1,0,0)]"
                        " (interpolation = \"vertex\")\n";
            }
            file << "    }\n}\n";
            file.close();
            UsdLoadOptions options;
            options.merge_static_meshes = false;
            UsdSceneSession session;
            expect(session.load_usd_file(path, options).ok, "cage normal fixture load failed");
            const auto &geom = session.snapshot().geometries.begin()->second;
            expect(geom.positions.size() == 4u && geom.triangles.size() == 2u &&
                       geom.normals.values.size() == 6u,
                   "smoothing changed geometry or corner count");
            const float scale = (left ? -1.f : 1.f) / std::sqrt(65.f);
            for (const auto i : {0u, 3u}) {
                const auto n = geom.normals.values[i];
                if (authored) {
                    expect(std::abs(n.x - 1.f) < 1.e-6f && n.y == 0.f && n.z == 0.f,
                           "authored normals must override generated normals");
                } else {
                    expect(n.x == 0.f && std::abs(n.y - scale) < 1.e-6f &&
                               std::abs(n.z - 8.f * scale) < 1.e-6f,
                           "smooth cage normals must accumulate oriented corner cross products");
                }
            }
        }
    }
    std::cout << "[PASS] smooth USD cage normals and authored orientation\n";
}

void check_sampled_import(const std::filesystem::path &dir) {
    const auto layer = dir / "shading";
    std::filesystem::create_directories(layer / "tiles");
    for (const auto *name : {"full.1009.ppm", "full.1008.ppm", "reduced.1001.ppm",
                             "full.0999.ppm", "full.1008.ppm.bak"}) {
        std::ofstream tile(layer / "tiles" / name, std::ios::binary);
        tile << "P6\n2 1\n255\n" << "abcdef";
        expect(tile.good(), "failed to write test tile");
    }
    const auto path = dir / "sampled.usda";
    std::ofstream{path} << "#usda 1.0\n(\n    defaultPrim = \"Stage\"\n"
                           "    metersPerUnit = 0.1\n    upAxis = \"Z\"\n"
                           "    subLayers = [@./shading/surface.usda@]\n)\n";
    std::ofstream{layer / "surface.usda"} << R"usda(#usda 1.0
def Xform "Stage" {
    def Camera "View" {
        float focalLength.timeSamples = { 1: 20, 3: 40 }
        custom bool al_distort_enabled = true
        custom token al_distort_model = "AL_3DE_Classic_LD_Model"
        custom float al_distort_distortion.timeSamples = {1: 0.03, 3: 0.07}
        custom float al_distort_anamorphic_squeeze = 1.25
        custom float al_distort_curvature_x = -0.01
        custom float al_distort_curvature_y = 0.02
        custom float al_distort_quartic_distortion = 0.005
        float horizontalAperture = 36
        float verticalAperture = 24
        float fStop = 2
        float focusDistance = 15
    }
    def RectLight "Emitter" {
        custom bool visibleInPrimaryRay.timeSamples = { 1: 0, 2: 1 }
    }
    def RectLight "Unmarked" {}
    def Xform "Parent" {
        token visibility.timeSamples = { 1: "invisible", 2: "inherited" }
        def RectLight "Child" {}
    }
    def Material "Full" {
        token outputs:surface.connect = </Stage/Full/Surface.outputs:surface>
        def Shader "Reader" {
            uniform token info:id = "UsdPrimvarReader_float2"
            token inputs:varname = "st"
            float2 outputs:result
        }
        def Shader "Tex" {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @./tiles/full.%3CUDIM%3E.ppm@
            float2 inputs:st.connect = </Stage/Full/Reader.outputs:result>
            float3 outputs:rgb
        }
        def Shader "Surface" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Stage/Full/Tex.outputs:rgb>
            token outputs:surface
        }
    }
    def Material "Reduced" {
        token outputs:surface.connect = </Stage/Reduced/Surface.outputs:surface>
        def Shader "Tex" {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @./tiles/reduced.<UDIM>.ppm@
            float3 outputs:rgb
        }
        def Shader "Surface" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Stage/Reduced/Tex.outputs:rgb>
            token outputs:surface
        }
    }
    def Mesh "Plane" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        rel material:binding:full = </Stage/Full>
        rel material:binding:preview = </Stage/Reduced>
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [3,3]
        int[] faceVertexIndices = [0,1,2,0,2,3]
        point3f[] points = [(0,0,0),(1,0,0),(1,1,0),(0,1,0)]
        texCoord2f[] primvars:st = [(7,0),(8,0),(8,1),(9,1)] (interpolation = "faceVarying")
        int[] primvars:st:indices = [0,1,2,1,3,2]
    }
}
)usda";
    for (const auto purpose : {UsdMaterialPurpose::full, UsdMaterialPurpose::preview}) {
        for (const int frame : {1, 2}) {
            const bool full = purpose == UsdMaterialPurpose::full;
            UsdLoadOptions opts;
            opts.time_code = static_cast<double>(frame);
            opts.material_purpose = purpose;
            opts.texture_limit = 0u;
            opts.default_light_camera_visibility = !full;
            opts.enable_depth_of_field = full;
            opts.use_authored_camera_model = full;
            if (full) { opts.camera_fit_aspect = frame == 1 ? 2.0 : 1.0; }
            opts.merge_static_meshes = frame == 1;
            UsdSceneSession session;
            expect(session.load_usd_file(path, opts).ok, "sampled USD fixture failed to load");
            const auto &scene = session.snapshot();
            expect(scene.cameras.size() == 1u, "expected one sampled camera");
            const auto &camera = scene.cameras.begin()->second;
            const float lens = frame == 1 ? 20.f : 30.f;
            expect(camera.sensor && camera.sensor->lens_mm == lens,
                   "camera lens was not interpolated at the requested frame");
            expect(camera.model.effective_kind() ==
                       (full ? CameraModelKind::classic_3de : CameraModelKind::standard),
                   "authored camera model must be opt-in");
            if (full) {
                const auto &model = camera.model.classic_3de;
                expect(std::abs(model.focal_over_radius - lens / std::hypot(18.f, 12.f)) < 1.e-6f &&
                           std::abs(model.distortion - (frame == 1 ? .03f : .05f)) < 1.e-6f &&
                           model.anamorphic_squeeze == 1.25f && model.curvature_x == -.01f &&
                           model.curvature_y == .02f && model.quartic == .005f,
                       "distortion must sample the original physical gate before fitting");
            }
            expect(camera.sensor->width_mm == (full && frame == 1 ? 48.f : 36.f) &&
                       camera.sensor->height_mm == (full && frame == 2 ? 36.f : 24.f),
                   "fit policy must retain the entire authored camera gate");
            expect(std::abs(camera.aperture_radius - (full ? .0025f * lens : 0.f)) < 1.e-6f &&
                       (!full || std::abs(camera.focal_distance - 1.5f) < 1.e-6f),
                   "bad aperture radius or focus distance in meters");
            const auto &light = scene.lights.at(session.find_light("/Stage/Emitter").value());
            const auto &implicit = scene.lights.at(session.find_light("/Stage/Unmarked").value());
            constexpr auto camera_bit = visibility_bit(RayVisibility::camera);
            expect(((light.visibility_mask & camera_bit) != 0u) == (frame == 2) &&
                       light.opaque_to_camera == (frame == 2) &&
                       (light.visibility_mask & visibility_bit(RayVisibility::glossy)) != 0u,
                   "authored primary visibility must be sampled separately from reflection");
            expect(((implicit.visibility_mask & camera_bit) != 0u) == !full &&
                       !implicit.opaque_to_camera,
                   "camera default changed the unmarked emitter's occlusion behavior");
            expect(session.find_light("/Stage/Parent/Child").has_value() == (frame == 2),
                   "inherited invisibility must exclude the light at the requested frame");
            expect(scene.geometries.size() == 1u, "lost the test mesh");
            const auto &uv = scene.geometries.begin()->second.uv.values;
            expect(uv.size() == 6u && uv[0].x == 7.f && uv[3].x == 8.f,
                   "indexed face-varying UV seam was flattened");
#if defined(PSYCLES_WITH_OPENIMAGEIO)
            expect(scene.images.size() == 1u, "unexpected material network");
            const auto &image = scene.images.begin()->second;
            expect(image.udim && image.udim->tiles.size() == (full ? 2u : 1u),
                   "UDIM discovery must be relative to the layer defining the asset");
            const auto &tiles = image.udim->tiles;
            expect(tiles.front().tile_id == (full ? 1008u : 1001u) &&
                       tiles.back().tile_id == (full ? 1009u : 1001u),
                   "UDIM ordering or purpose selection failed for sparse tiles");
            for (const auto &tile : tiles) {
                expect(tile.width == 2u && tile.height == 1u && !tile.load_failed &&
                           std::filesystem::is_regular_file(tile.source_path),
                       "missing UDIM dimensions or resource");
            }
#endif
        }
    }
    std::cout << "[PASS] sampled USD bindings, camera, lights and UV seams\n";
}

void check_light_link_membership(const std::filesystem::path &dir) {
    const auto path = dir / "light_membership.usda";
    std::ofstream{path} << R"usda(#usda 1.0
(
    defaultPrim = "Stage"
    metersPerUnit = 1
    upAxis = "Z"
)
class Xform "Pair" {
    def Mesh "Panel" {
        uniform token subdivisionScheme = "none"
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0,1,2]
    }
    def Mesh "Sibling" {
        uniform token subdivisionScheme = "none"
        point3f[] points = [(4,0,0), (5,0,0), (5,1,0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0,1,2]
    }
}
def Xform "Stage" {
    def Camera "Eye" {}
    def Xform "Left" (
        instanceable = true
        prepend references = </Pair>
    ) {}
    def Xform "Right" (
        instanceable = true
        prepend references = </Pair>
    ) {
        double3 xformOp:translate = (10,0,0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Xform "Rig" {
        int primvars:ri:attributes:visibility:camera = 0 (interpolation = "constant")
        def RectLight "Lamp" {
            float inputs:diffuse = 0.25
            float inputs:specular = 0.5
            rel collection:lightLink:excludes = </Stage/Left/Panel>
            rel collection:shadowLink:excludes = </Stage/Right/Panel>
        }
        def DomeLight "Sky" {
            float inputs:specular = 0.125
            rel collection:shadowLink:excludes = </Stage/Left/Panel>
        }
    }
}
)usda";
    for (const bool merge : {false, true}) {
        UsdLoadOptions options;
        options.merge_static_meshes = merge;
        UsdSceneSession session;
        expect(session.load_usd_file(path, options).ok, "light collection fixture failed to load");
        const auto &scene = session.snapshot();
        const auto key = session.find_light("/Stage/Rig/Lamp").value();
        const auto &light = scene.lights.at(key);
        const auto camera = visibility_bit(RayVisibility::camera);
        expect((light.visibility_mask & camera) == 0u &&
               (scene.world_visibility_mask & camera) == 0u &&
               light.diffuse == 0.25f && light.specular == 0.5f &&
               scene.world_specular == 0.125f, "inherited visibility or UsdLux weights lost");
        const auto get = [&](const char *name) -> const InstanceDesc & {
            const auto id = session.find_instance(name);
            expect(id.has_value(), std::string{"missing composed instance "} + name);
            return scene.instances.at(*id);
        };
        const auto &a = get("/Stage/Left/Panel");
        const auto &b = get("/Stage/Right/Panel");
        expect(a.light_links && b.light_links &&
               a.light_links->excluded_lights == std::vector<LightId>{key} &&
               a.light_links->excluded_shadow_lights.empty() &&
               a.light_links->exclude_world_shadow && !a.light_links->exclude_world &&
               b.light_links->excluded_lights.empty() &&
               b.light_links->excluded_shadow_lights == std::vector<LightId>{key} &&
               !b.light_links->exclude_world_shadow && !b.light_links->exclude_world,
               "receiver and blocker membership must be resolved per placement");
        expect(!get(merge ? "/Stage/Left" : "/Stage/Left/Sibling").light_links &&
               !get(merge ? "/Stage/Right" : "/Stage/Right/Sibling").light_links,
               "a light exclusion leaked to a sibling mesh");
        if (merge) {
            expect(a.geometry == b.geometry,
                   "per-placement light links must preserve shared prototype geometry");
        }
    }
    std::cout << "[PASS] USD receiver, shadow and world links on shared prototypes\n";
}

void check_dome_visibility(const std::filesystem::path &dir) {
    for (const bool hidden : {false, true}) {
        for (const bool excluded : {false, true}) {
            const auto path = dir / ("dome_" + std::to_string(hidden) +
                                     std::to_string(excluded) + ".usda");
            std::ofstream file(path);
            file << R"(#usda 1.0
(defaultPrim = "Stage")
def Xform "Stage" {
    def Camera "Eye" {}
    def DomeLight "Sky" (prepend apiSchemas = ["CollectionAPI:lightLink"]) {
        float inputs:intensity = 3
        asset inputs:texture:file = @./sky_env.ppm@
)";
            if (hidden) { file << "        int primvars:ri:attributes:visibility:camera = 0\n"; }
            if (excluded) { file << "        rel collection:lightLink:excludes = </Stage>\n"; }
            file << "    }\n}\n";
            file.close();
            expect(file.good(), "failed to write dome visibility fixture");
            UsdSceneSession session;
            expect(session.load_usd_file(path).ok, "single dome fixture failed to load");
            const auto &scene = session.snapshot();
            expect(scene.environment.has_value() == !excluded,
                   "lighting preview must follow the root light link");
            const auto &world = scene.materials.at(scene.world_shader.value()).shader;
            float lighting = -1.0f, camera = -1.0f;
            for (const auto &node : world.nodes()) {
                if (node.type != psycles::compiler::node_type::background) { continue; }
                const float strength = std::get<float>(node.inputs.at("Strength").value.value().value);
                if (node.label == "Background" || node.label == "Env_Background") {
                    lighting = strength;
                }
                if (node.label == "Background" || node.label == "Cam_Background") {
                    camera = strength;
                }
            }
            expect(lighting == (excluded ? 0.0f : 3.0f) && camera == (hidden ? 0.0f : 3.0f),
                   "single dome leaked into or was lost from a world branch");
        }
    }
}

void check_orthographic_units(const std::filesystem::path &dir) {
    for (const bool centimeters : {false, true}) {
        const auto path = dir / (centimeters ? "ortho_cm.usda" : "ortho_m.usda");
        std::ofstream file(path);
        file << "#usda 1.0\n(\n    metersPerUnit = " << (centimeters ? 0.01 : 1.)
             << "\n    upAxis = \"Y\"\n)\n"
             << "def Camera \"Eye\" {\n"
             << "    token projection = \"orthographic\"\n"
             << "    float horizontalAperture = " << (centimeters ? 4000 : 40) << "\n"
             << "    float verticalAperture = " << (centimeters ? 2000 : 20) << "\n}\n";
        file.close();
        for (const bool native : {false, true}) {
            UsdSceneSession session;
            const auto result = native ? session.load_usd_file(path) : session.load_usda_file(path);
            const auto eye = session.find_camera("/Eye");
            expect(result.ok && eye.has_value(), "orthographic camera failed to load");
            const auto &camera = session.snapshot().cameras.at(*eye);
            expect(camera.projection == CameraProjection::orthographic &&
                       std::abs(camera.orthographic_scale - 4.f) < 1.e-5f,
                   "orthographic width must be in meters for both USD readers");
        }
    }
}

void check_dome_basis(const std::filesystem::path &dir) {
    struct Case {
        const char *type;
        const char *up;
        const char *pole;
        bool north_z;
        int turn;
        bool houdini_api{false};
    };
    constexpr Case cases[]{
        {"DomeLight", "Y", "", false, 0, false},
        {"DomeLight", "Z", "", false, 0, false},
        {"DomeLight", "Z", "scene", false, 0, false},
        {"DomeLight", "Z", "", false, 90, false},
        {"DomeLight", "Z", "", false, -90, false},
        {"DomeLight", "Z", "scene", true, 0, true},
        {"DomeLight_1", "Z", "", true, 0, false},
        {"DomeLight_1", "Y", "scene", false, 0, false},
        {"DomeLight_1", "Z", "Y", false, 27, false},
        {"DomeLight_1", "Y", "Z", true, 33, false}};
    unsigned index = 0;
    for (const auto &test : cases) {
        const auto path = dir / ("dome_basis_" + std::to_string(index++) + ".usda");
        std::ofstream file(path);
        file << "#usda 1.0\n(upAxis = \"" << test.up << "\")\n"
             << "def Camera \"Eye\" {}\ndef " << test.type << " \"Sky\"";
        if (test.houdini_api) {
            file << " (prepend apiSchemas = [\"HoudiniViewportGuideAPI\"])";
        }
        file << " {\n    asset inputs:texture:file = @./sky_env.ppm@\n";
        if (*test.pole) { file << "    uniform token poleAxis = \"" << test.pole << "\"\n"; }
        file << "    float xformOp:rotateZ = " << test.turn << "\n"
             << "    uniform token[] xformOpOrder = [\"xformOp:rotateZ\"]\n}\n";
        file.close();
        expect(file.good(), "failed to write dome axes fixture");
        UsdSceneSession session;
        expect(session.load_usd_file(path, {.element_filter = "Selected"}).ok,
               "failed to load " + path.string());
        const auto &scene = session.snapshot();
        expect(scene.world_shader && scene.environment, "lost dome " + path.string());
        const auto &shader = scene.materials.at(*scene.world_shader).shader;
        psycles::Mat4f mapping{};
        for (const auto &node : shader.nodes()) {
            if (node.type != psycles::compiler::node_type::mapping) { continue; }
            const auto r = std::get<psycles::Vec3f>(node.inputs.at("Rotation").value.value().value);
            mapping = multiply_mat4(make_rotation_z_mat4(r.z),
                multiply_mat4(make_rotation_y_mat4(r.y), make_rotation_x_mat4(r.x)));
        }
        // In local dome coordinates, the meridian (u=0.5), u=0.25 and
        // north pole must respectively land on the Cycles +X, +Y, +Z axes.
        psycles::Mat4f axes{};
        axes.elements = test.north_z
            ? std::array<float, 16>{0,-1,0,0, 1,0,0,0, 0,0,1,0, 0,0,0,1}
            : std::array<float, 16>{0,0,1,0, 1,0,0,0, 0,1,0,0, 0,0,0,1};
        const auto dome = usd_transform_to_core(
            {session.stage_space().up_axis, 1.0f},
            make_rotation_xyz_deg_mat4({0, 0, static_cast<float>(test.turn)}));
        const auto result = multiply_mat4(mapping, multiply_mat4(dome, axes));
        for (int c = 0; c < 3; ++c) {
            for (int r = 0; r < 3; ++r) {
                expect(std::abs(result.elements[4*c + r] - (r == c ? 1.0f : 0.0f)) < 1e-4f,
                       "incorrect dome orientation " + path.string());
            }
        }
    }
    std::cout << "[PASS] USD legacy and versioned dome orientation\n";
}

void check_stage_selection(const std::filesystem::path &dir) {
    const auto path = dir / "selection.usda";
    {
        std::ofstream file(path);
        file << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "Paint" {
    float inputs:finish = 0.125
    token outputs:ri:surface.connect = </Paint/Surface.outputs:bxdf_out>
    def Shader "Texture" {
        uniform token info:id = "PxrPtexture"
        color3f outputs:resultRGB
    }
    def Shader "Surface" {
        uniform token info:id = "PxrDisneyBsdf"
        color3f inputs:baseColor.connect = </Paint/Texture.outputs:resultRGB>
        float inputs:roughness.connect = </Paint.inputs:finish>
        token outputs:bxdf_out
    }
}
class Mesh "_Panel" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    rel material:binding = </Paint>
}
def Xform "Stage" {
    def Xform "Rig" {
        def Camera "Eye" {}
        def RectLight "Key" {}
        def DomeLight "Environment" {}
        def DomeLight "Camera" {
            int primvars:ri:attributes:visibility:camera = 0
            asset inputs:texture:file = @./sky_env.ppm@
        }
    }
    def Xform "lights" {
        def Mesh "Unselected" (prepend inherits = </_Panel>) {}
    }
    def Xform "Container" {
        def Xform "Subset" {
            def Mesh "Original" (prepend inherits = </_Panel>) {
                float primvars:finish = 0.125
            }
            def Mesh "Leaf" (prepend inherits = </_Panel>) {
                float primvars:finish = 0.125
                color3f primvars:baseColor = (0.1, 0.3, 0.6)
            }
            def Mesh "Third" (prepend inherits = </_Panel>) {
                # Distinct from 0.125 but identical at six significant digits.
                float primvars:finish = 0.1250001
            }
        }
    }
}
)";
        expect(file.good(), "failed to write selection fixture");
    }
    UsdLoadOptions opts{.merge_static_meshes = false, .element_filter = "Subset",
                        .pi_spatial_batch = false,
                        .reconcile_json_path = (dir / "selection.json").string()};
    UsdSceneSession session;
    const auto result = session.load_usd_file(path, opts);
    expect(result.ok && result.stats.logical_meshes == 3u &&
               !session.find_instance("/Stage/lights/Unselected"),
           "element filtering must select nested geometry independent of ancestor names");
    expect(session.find_camera("/Stage/Rig/Eye") && session.find_light("/Stage/Rig/Key"),
           "element filtering lost camera or light in an arbitrary branch");
    const auto &snap = session.snapshot();
    expect(snap.environment && snap.environment->name == "Camera",
           "authored camera visibility must override dome names and stage order");
    const auto material = [](const UsdSceneSession &stage, const std::string &name) {
        const auto iid = stage.find_instance("/Stage/Container/Subset/" + name);
        expect(iid.has_value(), "missing selected mesh " + name);
        const auto &s = stage.snapshot();
        return s.geometries.at(s.instances.at(*iid).geometry).material_slots.at(0);
    };
    expect(material(session, "Leaf") == material(session, "Original") &&
               material(session, "Third") != material(session, "Original"),
           "only declared material inputs should receive mesh primvar overrides");
    std::string error;
    const bool reconciled = verify_usd_reconciliation(path, opts.reconcile_json_path, opts, &error);
    expect(reconciled, "filtered stage did not reconcile: " + error);

    opts.reconcile_json_path.clear();
    opts.debug_material_color = psycles::Vec3f{1.0f, 0.25f, 0.0f};
    UsdSceneSession debug;
    expect(!debug.load_usd_file(path, opts).ok, "debug color requires an explicit match");
    opts.debug_material_match = "tHiRd";
    expect(debug.load_usd_file(path, opts).ok, "debug material selection failed");
    expect(debug.snapshot().materials.at(material(debug, "Third")).name == "UsdDebugMaterial" &&
               debug.snapshot().materials.at(material(debug, "Leaf")).name != "UsdDebugMaterial",
           "debug override must match only the selected path");
}

void check_nodegraph_lux_and_dof(const std::filesystem::path &dir) {
    // Write a tiny 1x1 PPM texture alongside the USD test file.
    const auto ppm = dir / "ng_albedo.ppm";
    {
        std::ofstream pf(ppm, std::ios::binary);
        pf << "P6\n1 1\n255\n\x40\xc0\x80";
    }
    const auto path = dir / "nodegraph_lux_dof.usda";
    {
        std::ofstream f(path);
        f << R"(#usda 1.0
(
    defaultPrim = "Stage"
    upAxis = "Y"
)
def Scope "Render" {
    def RenderSettings "rendersettings" {
        bool karma:global:enable_dof = 0
    }
}
def Material "NgMat" {
    color3f inputs:tint = (1, 1, 1)
    token outputs:ri:surface.connect = </NgMat/Surf.outputs:bxdf_out>
    def NodeGraph "Substance" {
        color3f inputs:tint.connect = </NgMat.inputs:tint>
        color3f outputs:base.connect = </NgMat/Substance/Tex.outputs:rgb>
        color3f outputs:tint_out.connect = </NgMat/Substance.inputs:tint>
        def Shader "Uv" {
            uniform token info:id = "UsdPrimvarReader_float2"
            string inputs:varname = "st"
            float2 outputs:result
        }
        def Shader "Tex" {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @./ng_albedo.ppm@
            float2 inputs:st.connect = </NgMat/Substance/Uv.outputs:result>
            color3f outputs:rgb
        }
    }
    def Shader "Surf" {
        uniform token info:id = "PxrDisneyBsdf"
        color3f inputs:baseColor.connect = </NgMat/Substance.outputs:base>
        float inputs:diffTrans = 0.5
        color3f inputs:transColor.connect = </NgMat/Substance.outputs:tint_out>
        token outputs:bxdf_out
    }
}
def Xform "Stage" {
    def Camera "Eye" {
        float focalLength = 50
        float fStop = 2.8
        float focusDistance = 4
    }
    def DistantLight "WarmSun" {
        bool karma:light:renderlightgeo = 0
        color3f inputs:color = (1, 1, 1)
        bool enableColorTemperature = 1
        float colorTemperature = 3200
    }
    def DiskLight "KeySpot" (prepend apiSchemas = ["ShapingAPI"]) {
        bool karma:light:renderlightgeo = 1
        bool karma:light:singlesided = 1
        float inputs:radius = 0.5
        float inputs:intensity = 10
        bool inputs:normalize = 1
        float shaping:cone:angle = 35
        float shaping:cone:softness = 0.5
    }
    def RectLight "SoftBox" (prepend apiSchemas = ["ShapingAPI"]) {
        bool karma:light:singlesided = 0
        bool karma:light:renderlightgeo = 1
        bool primvars:glimpse:visibility:primary = 0
        float inputs:shaping:cone:angle = 45
        float inputs:shaping:cone:softness = 0
        float inputs:intensity = 1
    }
    def SphereLight "PlainSphere" {
        bool karma:light:singlesided = 0
        bool inputs:karma:light:renderlightgeo = 0
        bool visibleInPrimaryRay = 1
        float inputs:intensity = 1
    }
    def SphereLight "Hemisphere" (prepend apiSchemas = ["ShapingAPI"]) {
        float inputs:shaping:cone:angle = 90
        float inputs:intensity = 1
    }
    def SphereLight "SpotSphere" (prepend apiSchemas = ["ShapingAPI"]) {
        float inputs:shaping:cone:angle = 30
        float inputs:shaping:cone:softness = 1
        float inputs:radius = 0.2
        float inputs:intensity = 1
    }
    def Mesh "A" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </NgMat>
        color3f primvars:tint = (0.2, 0.4, 0.8)
    }
    def Mesh "B" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(2,0,0), (3,0,0), (2,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </NgMat>
    }
}
)";
        expect(f.good(), "failed to write nodegraph/lux/dof fixture");
    }
    UsdSceneSession session;
    UsdLoadOptions opts;
    opts.merge_static_meshes = false;
    opts.strict = true;
    const auto res = session.load_usd_file(path, opts);
    expect(res.ok && res.stats.unknown_shader_ids.empty() && res.stats.emitted_images >= 1u,
           "NodeGraph + strict fixture should succeed");
    const auto &snap = session.snapshot();
    // Respect karma:global:enable_dof = 0 unless explicitly overridden.
    const auto cam_id = session.find_camera("/Stage/Eye");
    expect(cam_id && snap.cameras.at(*cam_id).aperture_radius == 0.0f,
           "RenderSettings karma:global:enable_dof = 0 must disable DOF aperture");
    // Blackbody color temperature on WarmSun should shift red > blue.
    const auto sun_id = session.find_light("/Stage/WarmSun");
    expect(sun_id && snap.lights.at(*sun_id).color.x > snap.lights.at(*sun_id).color.z * 2.0f,
           "UsdLux colorTemperature 3200K must warm light color");
    // Both legacy attributes and ShapingAPI use angular falloff.
    // A camera-facing spot would lose the disk's projected area.
    const auto spot_id = session.find_light("/Stage/KeySpot");
    expect(spot_id &&
               snap.lights.at(*spot_id).type == psycles::contract::LightType::area &&
               snap.lights.at(*spot_id).ellipse && snap.lights.at(*spot_id).normalize &&
               snap.lights.at(*spot_id).angular_cone &&
               std::abs(snap.lights.at(*spot_id).spot_angle - 70.0f * (3.14159265f / 180.0f)) < 1e-4f &&
               std::abs(snap.lights.at(*spot_id).spot_smooth - 0.5f) < 1e-4f,
           "shaped DiskLight must retain the normalized ellipse and angle");
    const auto rect_id = session.find_light("/Stage/SoftBox");
    expect(rect_id && snap.lights.at(*rect_id).angular_cone &&
               snap.lights.at(*rect_id).type == psycles::contract::LightType::area &&
               !snap.lights.at(*rect_id).ellipse && snap.lights.at(*rect_id).spot_smooth == 0.f,
           "a rectangular emitter must honor a hard USD cutoff");
    const auto plain = session.find_light("/Stage/PlainSphere");
    const auto hemi = session.find_light("/Stage/Hemisphere");
    expect(plain && hemi && snap.lights.at(*plain).type == psycles::contract::LightType::point &&
               !snap.lights.at(*plain).angular_cone && snap.lights.at(*hemi).angular_cone &&
               std::abs(snap.lights.at(*hemi).spot_angle - 3.14159265f) < 1.e-5f &&
               snap.lights.at(*hemi).spot_smooth == 0.f,
           "an explicit hemisphere must differ from an unrestricted sphere");
    constexpr auto cam_bit = psycles::contract::visibility_bit(psycles::contract::RayVisibility::camera);
    expect(sun_id && spot_id && rect_id && plain &&
               !(snap.lights.at(*sun_id).visibility_mask & cam_bit) &&
               (snap.lights.at(*spot_id).visibility_mask & cam_bit) &&
               !snap.lights.at(*spot_id).two_sided && snap.lights.at(*rect_id).two_sided &&
               !(snap.lights.at(*rect_id).visibility_mask & cam_bit) &&
               snap.lights.at(*rect_id).power > 0.f &&
               !snap.lights.at(*plain).two_sided && (snap.lights.at(*plain).visibility_mask & cam_bit),
           "planar sidedness, camera-only visibility and ray-specific precedence");
    const auto sphere_id = session.find_light("/Stage/SpotSphere");
    expect(sphere_id && snap.lights.at(*sphere_id).angular_cone &&
               snap.lights.at(*sphere_id).type == psycles::contract::LightType::spot &&
               snap.lights.at(*sphere_id).is_sphere && snap.lights.at(*sphere_id).spot_smooth == 1.f,
           "a shaped sphere must retain its finite surface and angular softness");
    // Per-mesh primvars:tint through NodeGraph keeps A and B distinct materials.
    const auto mat_a = snap.geometries.at(snap.instances.at(*session.find_instance("/Stage/A")).geometry).material_slots.at(0);
    const auto mat_b = snap.geometries.at(snap.instances.at(*session.find_instance("/Stage/B")).geometry).material_slots.at(0);
    expect(mat_a != mat_b, "NodeGraph input forwarding must preserve per-mesh primvar overrides");

    // Explicit DOF enable overrides RenderSettings karma:global:enable_dof = 0.
    UsdLoadOptions explicit_dof = opts;
    explicit_dof.explicit_depth_of_field = true;
    explicit_dof.enable_depth_of_field = true;
    UsdSceneSession dof_sess;
    expect(dof_sess.load_usd_file(path, explicit_dof).ok, "explicit DOF reload failed");
    expect(dof_sess.snapshot().cameras.at(*dof_sess.find_camera("/Stage/Eye")).aperture_radius > 0.0f,
           "explicit_depth_of_field must enable DOF despite stage enable_dof = 0");
    std::cout << "[PASS] USD NodeGraph unwrapping, UsdLux temperature/shaping, and RenderSettings DOF\n";
}

void check_strict_and_pre_subdiv(const std::filesystem::path &dir) {
    // 1. Pre-subdivision cage deduplication merges identical Catmull-Clark meshes into 1 geometry.
    const auto dup_path = dir / "pre_subdiv_dedup.usda";
    {
        std::ofstream f(dup_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "Mat" {
    token outputs:surface.connect = </Mat/Surf.outputs:surface>
    def Shader "Surf" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.3, 0.6, 0.4)
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Eye" {}
)";
        for (int i = 0; i < 4; ++i) {
            f << "    def Mesh \"Quad" << i << "\" (prepend apiSchemas = [\"MaterialBindingAPI\"]) {\n"
              << R"usda(        uniform token subdivisionScheme = "catmullClark"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
        rel material:binding = </Mat>
)usda"
              << "        double3 xformOp:translate = (" << (i * 3) << ", 0, 0)\n"
              << "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }\n";
        }
        f << "}\n";
        expect(f.good(), "failed to write pre-subdiv dedup fixture");
    }
    UsdSceneSession dedup_sess;
    UsdLoadOptions dedup_opts;
    dedup_opts.merge_static_meshes = false;
    dedup_opts.share_identical_meshes = true;
    dedup_opts.subdiv_level = 2;
    dedup_opts.strict = true;
    const auto dedup_res = dedup_sess.load_usd_file(dup_path, dedup_opts);
    expect(dedup_res.ok &&
               dedup_res.stats.emitted_geometries == 1u &&
               dedup_res.stats.emitted_instances == 4u &&
               dedup_sess.snapshot().geometries.begin()->second.triangles.size() == 32u,
           "pre-subdiv cage deduplication must subdivide once and share across 4 placements");

    // 2. Strict mode rejects unbound fallback, unknown shaders, and missing textures while non-strict loads.
    const auto fallback_path = dir / "strict_fallbacks.usda";
    {
        std::ofstream f(fallback_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Xform "Stage" {
    def Camera "Eye" {}
    def Mesh "Unbound" {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
    }
}
)";
    }
    {
        UsdSceneSession s_nonstrict, s_strict;
        expect(s_nonstrict.load_usd_file(fallback_path, {.strict = false}).ok,
               "non-strict mode should permit unbound fallback");
        expect(!s_strict.load_usd_file(fallback_path, {.strict = true}).ok,
               "strict mode must reject unbound fallback");
    }
    const auto miss_tex_path = dir / "strict_missing_tex.usda";
    {
        std::ofstream f(miss_tex_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "BadTexMat" {
    token outputs:surface.connect = </BadTexMat/Surf.outputs:surface>
    def Shader "Tex" {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @./definitely_missing_texture.png@
        color3f inputs:fallback = (0.5, 0.2, 0.1)
        color3f outputs:rgb
    }
    def Shader "Surf" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor.connect = </BadTexMat/Tex.outputs:rgb>
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Eye" {}
    def Mesh "M" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
        rel material:binding = </BadTexMat>
    }
}
)";
    }
    {
        UsdSceneSession s_nonstrict, s_strict;
        expect(s_nonstrict.load_usd_file(miss_tex_path, {.strict = false}).ok,
               "non-strict mode should fall back on missing UsdUVTexture");
        expect(!s_strict.load_usd_file(miss_tex_path, {.strict = true}).ok,
               "strict mode must reject missing UsdUVTexture");
    }

    // A typed blank implementation must not erase valid sibling inputs.
    {
        const auto path = dir / "preview_empty_implementation.usda";
        std::ofstream{path} << R"(#usda 1.0
def Camera "Eye" {}
def Material "Partial" {
    token outputs:surface.connect = </Partial/Surface.outputs:surface>
    def Shader "Empty" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:sourceAsset = @@
        float outputs:result
        normal3f outputs:n
    }
    def Shader "Surface" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.21, 0.34, 0.81)
        float inputs:metallic = 0.25
        float inputs:metallic.connect = </Partial/Empty.outputs:result>
        normal3f inputs:normal.connect = </Partial/Empty.outputs:n>
        token outputs:surface
    }
}
def Mesh "Panel" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
    rel material:binding = </Partial>
}
)";
        UsdSceneSession regular, strict;
        const auto result = regular.load_usd_file(path, {.strict = false});
        const auto id = regular.find_material("/Partial");
        expect(result.ok && id.has_value(), "empty optional input replaced the whole material");
        bool kept = false;
        for (const auto &n : regular.snapshot().materials.at(*id).shader.nodes()) {
            if (n.type != psycles::compiler::node_type::principled_bsdf) continue;
            const auto c = std::get<psycles::Vec3f>(n.inputs.at("BaseColor").value->value);
            const auto m = std::get<float>(n.inputs.at("Metallic").value->value);
            kept = std::abs(c.z - .81f) < 1e-5f && std::abs(m - .25f) < 1e-5f;
        }
        expect(kept, "failed to preserve color or authored fallback input");
        expect(std::count_if(result.diagnostics.begin(), result.diagnostics.end(),
                             [](const auto &s) { return s.find("empty sourceAsset") != std::string::npos; }) == 2,
               "unimplemented PreviewSurface sources went unreported");
        expect(!strict.load_usd_file(path, {.strict = true}).ok,
               "strict mode must still reject empty shader implementations");
        std::cout << "[PASS] optional USD input recovery and strict rejection\n";
    }

    // Unbound export swatches and varying display primvars. Two equal
    // cages using the same shader must retain their distinct corner data.
    {
        const auto path = dir / "unbound_display_mesh.usda";
        std::ofstream stream{path};
        stream << R"(#usda 1.0
def Camera "Eye" {}
def Mesh "Swatch" {
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
    uniform token subdivisionScheme = "none"
    color3f[] primvars:displayColor = [(1,0,0), (0.25,0.5,0.125)] (interpolation="vertex")
    int[] primvars:displayColor:indices = [1,1,1]
    float[] primvars:displayOpacity = [0.625] (interpolation="constant")
}
)";
        for (const auto *name : {"First", "Second"}) {
            stream << "def Mesh \"" << name << R"(" {
    int[] faceVertexCounts = [3, 3]
    int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
    point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
    uniform token subdivisionScheme = "none"
    color3f[] primvars:displayColor = [(1,0,0), (0,1,0)] (interpolation="uniform")
    int[] primvars:displayColor:indices = )" << (name[0] == 'F' ? "[0,1]" : "[1,0]") << R"(
    float[] primvars:displayOpacity = [0.25, 0.75] (interpolation="faceVarying")
    int[] primvars:displayOpacity:indices = [0,0,0,1,1,1]
}
)";
        }
        stream.close();
        UsdSceneSession scene;
        const auto loaded = scene.load_usd_file(path, {.merge_static_meshes = false,
                                                      .share_identical_meshes = true});
        expect(loaded.ok, "display swatch fixture did not load");
        const auto &snap = scene.snapshot();
        const auto &mesh = [&](const char *name) -> const TriangleMeshDesc & {
            const auto iid = scene.find_instance(name);
            expect(iid.has_value(), "display swatch placement missing");
            return snap.geometries.at(snap.instances.at(*iid).geometry);
        };
        const auto &shader = snap.materials.at(mesh("/Swatch").material_slots[0]).shader;
        const auto &inputs = shader.nodes().front().inputs;
        const auto rgb = std::get<psycles::Vec3f>(inputs.at("BaseColor").value->value);
        expect(rgb.x == .25f && rgb.y == .5f && rgb.z == .125f &&
                   std::get<float>(inputs.at("Alpha").value->value) == .625f,
               "indexed mesh swatch or opacity lost");
        const auto &first = mesh("/First").color_attributes.at("displayColor").values;
        const auto &second = mesh("/Second").color_attributes.at("displayColor").values;
        expect(first.size() == 6u && second.size() == 6u &&
                   first[0].x == 1.f && first[3].y == 1.f &&
                   second[0].y == 1.f && second[3].x == 1.f &&
                   first[0].w == .25f && second[3].w == .75f,
               "mesh sharing aliased display primvars or dropped opacity");
        UsdSceneSession merged;
        expect(merged.load_usd_file(path, {.merge_static_meshes = true,
                                          .share_identical_meshes = false}).ok,
               "failed to merge display-color mesh");
        std::size_t colored = 0;
        for (const auto &[id, g] : merged.snapshot().geometries) {
            if (const auto it = g.color_attributes.find("displayColor"); it != g.color_attributes.end()) {
                expect(it->second.values.size() == g.triangles.size() * 3u,
                       "merged display-color attribute lost alignment");
                for (const auto &v : it->second.values) {
                    if (v.w == .25f || v.w == .75f) ++colored;
                }
            }
        }
        expect(colored == 12u, "merge dropped varying display color");
        std::cout << "[PASS] unbound mesh displayColor and displayOpacity\n";
    }

    // 3. Default merge_static_meshes=true + share_identical_meshes=true shares duplicate cages and merges singletons.
    const auto mixed_path = dir / "pre_subdiv_merge_mixed.usda";
    {
        std::ofstream f(mixed_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "Mat" {
    token outputs:surface.connect = </Mat/Surf.outputs:surface>
    def Shader "Surf" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.3, 0.6, 0.4)
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Eye" {
        double3 xformOp:translate = (4, 0.5, 10)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
)";
        for (int i = 0; i < 3; ++i) {
            f << "    def Mesh \"DupQuad" << i << "\" (prepend apiSchemas = [\"MaterialBindingAPI\"]) {\n"
              << R"usda(        uniform token subdivisionScheme = "catmullClark"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
        rel material:binding = </Mat>
)usda"
              << "        double3 xformOp:translate = (" << (i * 3) << ", 0, 0)\n"
              << "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }\n";
        }
        f << R"usda(    def Mesh "SingletonTri" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token subdivisionScheme = "catmullClark"
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
        rel material:binding = </Mat>
        double3 xformOp:translate = (12, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
)usda";
    }
    {
        UsdSceneSession merged_sess;
        UsdLoadOptions mopts;
        mopts.merge_static_meshes = true;
        mopts.share_identical_meshes = true;
        mopts.subdiv_level = 2;
        mopts.strict = true;
        const auto mres = merged_sess.load_usd_file(mixed_path, mopts);
        expect(mres.ok &&
                   mres.stats.emitted_geometries == 2u &&
                   mres.stats.emitted_instances == 4u,
               "merge_static_meshes=true + share_identical_meshes=true must deduplicate repeats and merge singletons");
    }

#ifdef PSYCLES_USD_WITH_OPENSUBDIV
    // 4. Adaptive subdivision works together with pre-subdivision cage deduplication.
    {
        const auto adap_path = dir / "pre_subdiv_adaptive.usda";
        std::ofstream f(adap_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "Mat" {
    token outputs:surface.connect = </Mat/Surf.outputs:surface>
    def Shader "Surf" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.3, 0.6, 0.4)
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Eye" {
        double3 xformOp:translate = (4, 0.5, 6)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
)";
        for (int i = 0; i < 4; ++i) {
            f << "    def Mesh \"Quad" << i << "\" (prepend apiSchemas = [\"MaterialBindingAPI\"]) {\n"
              << R"usda(        uniform token subdivisionScheme = "catmullClark"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
        rel material:binding = </Mat>
)usda"
              << "        double3 xformOp:translate = (" << (i * 2) << ", 0, 0)\n"
              << "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }\n";
        }
        f << "}\n";
        f.close();
        UsdSceneSession adap_sess;
        UsdLoadOptions aopts;
        aopts.merge_static_meshes = false;
        aopts.share_identical_meshes = true;
        aopts.adaptive_subdivision = true;
        aopts.film_width = 128u;
        aopts.film_height = 128u;
        aopts.subdiv_level = -1;
        aopts.strict = true;
        const auto ares = adap_sess.load_usd_file(adap_path, aopts);
        expect(ares.ok &&
                   ares.stats.emitted_geometries == 1u &&
                   ares.stats.emitted_instances == 4u &&
                   ares.stats.emitted_triangles > 8u,
               "adaptive pre-subdiv deduplication must tessellate once and share across placements");
    }
#endif

    // 5. Strict mode rejects incomplete face partition and unknown shader IDs.
    {
        const auto part_path = dir / "strict_incomplete_partition.usda";
        std::ofstream f(part_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "MatA" {
    token outputs:surface.connect = </MatA/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.8, 0.2, 0.2)
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Eye" {}
    def Mesh "TwoFaces" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3, 3]
        int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
        uniform token subsetFamily:materialBind:familyType = "partition"
        rel material:binding = </MatA>
        def GeomSubset "OnlyFirst" (prepend apiSchemas = ["MaterialBindingAPI"]) {
            uniform token elementType = "face"
            uniform token familyName = "materialBind"
            int[] indices = [0]
            rel material:binding = </MatA>
        }
    }
}
)";
        f.close();
        UsdSceneSession s_non, s_strict;
        expect(s_non.load_usd_file(part_path, {.strict = false}).ok,
               "non-strict mode should permit incomplete face partition");
        expect(!s_strict.load_usd_file(part_path, {.strict = true}).ok,
               "strict mode must reject incomplete face partition");
    }
    {
        const auto unk_path = dir / "strict_unknown_shader.usda";
        std::ofstream f(unk_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "UnkMat" {
    token outputs:surface.connect = </UnkMat/Mystery.outputs:surface>
    def Shader "Mystery" {
        uniform token info:id = "NonExistentShaderXYZ"
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Eye" {}
    def Mesh "M" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
        rel material:binding = </UnkMat>
    }
}
)";
        f.close();
        UsdSceneSession s_non, s_strict;
        expect(s_non.load_usd_file(unk_path, {.strict = false}).ok,
               "non-strict mode should tolerate unknown shader ID");
        const auto sres = s_strict.load_usd_file(unk_path, {.strict = true});
        expect(!sres.ok &&
                   sres.stats.unknown_shader_ids.size() == 1u &&
                   sres.stats.unknown_shader_ids[0] == "NonExistentShaderXYZ",
               "strict mode must reject and report unknown shader ID");
    }
    std::cout << "[PASS] USD pre-subdiv cage deduplication and strict fallback checks\n";
}

void check_authored_uniform_iterations(const std::filesystem::path &dir) {
    const auto path = dir / "authored_uniform_iterations.usda";
    {
        std::ofstream f(path);
        f << R"(#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 0.01
)
def Xform "World" {
    def Camera "Eye" {
        double3 xformOp:translate = (0, 0, 10)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Xform "Inherited" {
        int primvars:arnold:subdiv_iterations = 2
        def Mesh "Fine" {
            uniform token subdivisionScheme = "catmullClark"
            token primvars:arnold:subdiv_type = "catclark"
            int[] faceVertexCounts = [4]
            int[] faceVertexIndices = [0,1,2,3]
            point3f[] points = [(0,0,0),(1,0,0),(1,1,0),(0,1,0)]
        }
        def Mesh "Coarse" {
            uniform token subdivisionScheme = "catmullClark"
            uchar primvars:arnold:subdiv_iterations = 1
            int[] faceVertexCounts = [4]
            int[] faceVertexIndices = [0,1,2,3]
            point3f[] points = [(0,0,0),(1,0,0),(1,1,0),(0,1,0)]
        }
        def Mesh "Poly" {
            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [4]
            int[] faceVertexIndices = [0,1,2,3]
            point3f[] points = [(0,0,0),(1,0,0),(1,1,0),(0,1,0)]
        }
    }
}
)";
    }
    const auto check = [&](int level, bool merge, std::size_t count) {
        UsdSceneSession session;
        UsdLoadOptions opts;
        opts.subdiv_level = level;
        opts.merge_static_meshes = merge;
        opts.share_identical_meshes = true;
        const auto load = session.load_usd_file(path, opts);
        expect(load.ok && load.stats.emitted_instances != 0u, "iteration fixture failed to load");
        std::size_t tris = 0;
        for (const auto &[id, instance] : session.snapshot().instances) {
            tris += session.snapshot().geometries.at(instance.geometry).triangles.size();
        }
        expect(tris == count, "iteration, scheme, merge or explicit override mismatch");
    };
    for (const auto merge : {false, true}) {
        check(-1, merge, 32u + 8u + 2u);
        check(0, merge, 6u);
        check(1, merge, 8u + 8u + 2u);
    }
    std::cout << "[PASS] authored uniform subdivision iterations\n";
}

void check_pi_two_tier_dedup_and_lod(const std::filesystem::path &dir) {
    // 1. Two prototypes with identical child cage mesh deduplicate into 1 GeometryId.
    const auto dedup_path = dir / "pi_two_tier_dedup.usda";
    {
        std::ofstream f(dedup_path);
        f << R"(#usda 1.0
(defaultPrim = "World")
def Material "Mat" {
    token outputs:surface.connect = </Mat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.4, 0.5, 0.6)
        token outputs:surface
    }
}
def Xform "World" {
    def Camera "Eye" {
        double3 xformOp:translate = (0, 0, 5)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Xform "Protos" {
        token visibility = "invisible"
        def Xform "ProtoA" {
            def Mesh "CubeA" (prepend apiSchemas = ["MaterialBindingAPI"]) {
                uniform token subdivisionScheme = "catmullClark"
                int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
                int[] faceVertexIndices = [0,1,2,3, 4,7,6,5, 0,4,5,1, 1,5,6,2, 2,6,7,3, 3,7,4,0]
                point3f[] points = [(-0.5,-0.5,-0.5),(0.5,-0.5,-0.5),(0.5,0.5,-0.5),(-0.5,0.5,-0.5),(-0.5,-0.5,0.5),(0.5,-0.5,0.5),(0.5,0.5,0.5),(-0.5,0.5,0.5)]
                rel material:binding = </Mat>
            }
        }
        def Xform "ProtoB" {
            def Mesh "CubeB" (prepend apiSchemas = ["MaterialBindingAPI"]) {
                uniform token subdivisionScheme = "catmullClark"
                int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
                int[] faceVertexIndices = [0,1,2,3, 4,7,6,5, 0,4,5,1, 1,5,6,2, 2,6,7,3, 3,7,4,0]
                point3f[] points = [(-0.5,-0.5,-0.5),(0.5,-0.5,-0.5),(0.5,0.5,-0.5),(-0.5,0.5,-0.5),(-0.5,-0.5,0.5),(0.5,-0.5,0.5),(0.5,0.5,0.5),(-0.5,0.5,0.5)]
                rel material:binding = </Mat>
            }
        }
    }
    def PointInstancer "Scatter" {
        rel prototypes = [</World/Protos/ProtoA>, </World/Protos/ProtoB>]
        int[] protoIndices = [0, 1]
        point3f[] positions = [(-2, 0, 0), (2, 0, 0)]
    }
}
)";
    }
    {
        UsdSceneSession sess;
        UsdLoadOptions opts;
        opts.include_point_instancers = true;
        opts.merge_static_meshes = false;
        opts.share_identical_meshes = true;
        opts.subdiv_level = 1;
        opts.strict = true;
        const auto res = sess.load_usd_file(dedup_path, opts);
        expect(res.ok &&
                   res.stats.emitted_geometries == 1u &&
                   res.stats.emitted_instances == 2u,
               "two disjoint PI prototypes with identical child cage must share 1 GeometryId");
    }

    // The shared cage cannot be reused across different authored prototype levels.
    {
        std::ifstream f(dedup_path);
        std::string text{std::istreambuf_iterator<char>{f}, std::istreambuf_iterator<char>{}};
        for (const auto &[name, level] : {std::pair{"CubeA", "1"}, std::pair{"CubeB", "2"}}) {
            text.insert(text.find("uniform token subdivisionScheme", text.find(name)),
                        std::string{"uchar primvars:arnold:subdiv_iterations = "} + level + "\n");
        }
        const auto authored = dir / "pi_authored_iterations.usda";
        std::ofstream{authored} << text;
        UsdSceneSession sess;
        UsdLoadOptions opts;
        opts.include_point_instancers = true;
        opts.merge_static_meshes = false;
        opts.share_identical_meshes = true;
        opts.subdiv_level = -1;
        const auto result = sess.load_usd_file(authored, opts);
        expect(result.ok && result.stats.emitted_geometries == 2u &&
                   result.stats.emitted_instances == 2u &&
                   result.stats.emitted_triangles == 48u + 192u,
               "PI prototypes with different iteration counts shared the same LOD");
    }

    // 2. Camera-based uniform Catmull-Clark LOD subdivides near PI higher than far PI.
    const auto lod_path = dir / "pi_near_far_lod.usda";
    {
        std::ofstream f(lod_path);
        f << R"(#usda 1.0
(defaultPrim = "World")
def Material "Mat" {
    token outputs:surface.connect = </Mat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.4, 0.5, 0.6)
        token outputs:surface
    }
}
def Xform "World" {
    def Camera "Eye" {
        float focalLength = 35
        float horizontalAperture = 36
        float verticalAperture = 20.25
        double3 xformOp:translate = (0, 0, 5)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Xform "Protos" {
        token visibility = "invisible"
        def Xform "CubeProto" {
            def Mesh "Cube" (prepend apiSchemas = ["MaterialBindingAPI"]) {
                uniform token subdivisionScheme = "catmullClark"
                int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
                int[] faceVertexIndices = [0,1,2,3, 4,7,6,5, 0,4,5,1, 1,5,6,2, 2,6,7,3, 3,7,4,0]
                point3f[] points = [(-0.5,-0.5,-0.5),(0.5,-0.5,-0.5),(0.5,0.5,-0.5),(-0.5,0.5,-0.5),(-0.5,-0.5,0.5),(0.5,-0.5,0.5),(0.5,0.5,0.5),(-0.5,0.5,0.5)]
                rel material:binding = </Mat>
            }
        }
    }
    def PointInstancer "PI_Near" {
        rel prototypes = [</World/Protos/CubeProto>]
        int[] protoIndices = [0]
        point3f[] positions = [(0, 0, 1)]
    }
    def PointInstancer "PI_Far" {
        rel prototypes = [</World/Protos/CubeProto>]
        int[] protoIndices = [0]
        point3f[] positions = [(0, 0, -800)]
    }
}
)";
    }
    {
        UsdSceneSession sess;
        UsdLoadOptions opts;
        opts.include_point_instancers = true;
        opts.merge_static_meshes = false;
        opts.share_identical_meshes = true;
        opts.subdiv_level = -1;
        opts.film_width = 1920u;
        opts.film_height = 1080u;
        opts.strict = true;
        const auto res = sess.load_usd_file(lod_path, opts);
        expect(res.ok &&
                   res.stats.emitted_geometries == 2u &&
                   res.stats.emitted_instances == 2u,
               "near vs far PI placements should produce coarse and fine prototype LODs");
        std::vector<std::size_t> tri_counts;
        for (const auto &[gid, geom] : sess.snapshot().geometries) {
            static_cast<void>(gid);
            tri_counts.push_back(geom.triangles.size());
        }
        std::sort(tri_counts.begin(), tri_counts.end());
        expect(tri_counts.size() == 2u && tri_counts[0] == 12u && tri_counts[1] > tri_counts[0],
               "near PI prototype must have strictly more triangles than far PI prototype");
    }
    std::cout << "[PASS] PI two-tier dedup and camera uniform LOD checks\n";
}

void check_camera_visibility_and_ptex_cli(
    const std::filesystem::path &dir,
    const char *argv0) {
    const auto cam_path = dir / "camera_visibility.usda";
    {
        std::ofstream f(cam_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Xform "Stage" {
    def Camera "HiddenLeafCam" {
        token visibility = "invisible"
    }
    def Xform "HiddenParent" {
        token visibility = "invisible"
        def Camera "ChildCam" {}
    }
}
)";
    }
    {
        UsdSceneSession sess;
        UsdLoadOptions opts;
        opts.camera_name = "/Stage/HiddenLeafCam";
        const auto res = sess.load_usd_file(cam_path, opts);
        expect(res.ok &&
                   sess.find_camera("/Stage/HiddenLeafCam").has_value() &&
                   !sess.find_camera("/Stage/HiddenParent/ChildCam").has_value(),
               "invisible leaf UsdGeomCamera must load while camera under invisible parent stays pruned");
    }

    const auto exe_dir = std::filesystem::weakly_canonical(std::filesystem::path(argv0)).parent_path();
#ifdef _WIN32
    const auto cli_exe = exe_dir / "psycles_render_usd_scene.exe";
#else
    const auto cli_exe = exe_dir / "psycles_render_usd_scene";
#endif
    if (std::filesystem::exists(cli_exe)) {
        const auto tri_path = dir / "ptex_cli_load_only.usda";
        std::ofstream f(tri_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "Mat" {
    token outputs:surface.connect = </Mat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.5, 0.5, 0.5)
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Eye" {}
    def Mesh "Tri" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
        rel material:binding = </Mat>
    }
}
)";
        f.close();
#ifdef _WIN32
        const std::string cmd =
            "\"\"" + cli_exe.string() + "\" --usd \"" + tri_path.string() +
            "\" --enable-ptex --load-only >nul 2>&1\"";
#else
        const std::string cmd =
            "\"" + cli_exe.string() + "\" --usd \"" + tri_path.string() +
            "\" --enable-ptex --load-only >/dev/null 2>&1";
#endif
        const int rc = std::system(cmd.c_str());
        expect(rc == 0,
               "psycles_render_usd_scene --enable-ptex --load-only failed without --vt-budget-mb");
    }
    std::cout << "[PASS] USD camera visibility and --enable-ptex CLI decoupling\n";
}

void check_usd_same_scene_animation(
    const std::filesystem::path &dir,
    luisa::compute::Device &device,
    const std::string &backend) {
    const auto anim_path = dir / "same_scene_anim.usda";
    {
        std::ofstream f(anim_path);
        f << R"(#usda 1.0
(
    defaultPrim = "Stage"
    upAxis = "Y"
    startTimeCode = 0
    endTimeCode = 2
    timeCodesPerSecond = 24
    framesPerSecond = 24
)
def Material "Mat" {
    token outputs:surface.connect = </Mat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.85, 0.25, 0.2)
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Cam" {
        float focalLength = 35
        float horizontalAperture = 36
        float verticalAperture = 36
        double3 xformOp:translate.timeSamples = {
            0: (0, 0, 5),
            1: (1.2, 0, 5),
            2: (1.2, 0.8, 5),
        }
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def RectLight "Key" {
        float inputs:width = 6
        float inputs:height = 6
        color3f inputs:color = (1, 1, 1)
        float inputs:intensity.timeSamples = {
            0: 4.0,
            1: 4.0,
            2: 20.0,
        }
        double3 xformOp:translate = (0, 2, 6)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Xform "Mover" {
        double3 xformOp:translate.timeSamples = {
            0: (-0.8, 0, 0),
            1: (0.8, 0, 0),
            2: (0.8, 0, 0),
        }
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Mesh "Box" (prepend apiSchemas = ["MaterialBindingAPI"]) {
            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = [0,1,2,3, 4,7,6,5, 0,4,5,1, 1,5,6,2, 2,6,7,3, 3,7,4,0]
            point3f[] points = [(-0.8,-0.8,-0.8),(0.8,-0.8,-0.8),(0.8,0.8,-0.8),(-0.8,0.8,-0.8),(-0.8,-0.8,0.8),(0.8,-0.8,0.8),(0.8,0.8,0.8),(-0.8,0.8,0.8)]
            rel material:binding = </Mat>
        }
    }
}
)";
    }

    UsdSceneSession usd;
    UsdLoadOptions load_opts;
    load_opts.time_code = 0.0;
    load_opts.retain_stage_for_animation = true;
    load_opts.merge_static_meshes = true;
    load_opts.share_identical_meshes = true;
    const auto load_res = usd.load_usd_file(anim_path, load_opts);
    expect(load_res.ok &&
               load_res.timing.has_time_range &&
               load_res.timing.start_time_code == 0.0 &&
               load_res.timing.end_time_code == 2.0,
           "failed to load animated USD scene");

    LuisaPathTracerOptions options;
    const auto execution = psycles::luisa_backend::detail::execution_policy(device);
    options.scheduler = execution.is_cpu()
                            ? LuisaPathScheduler::megakernel
                            : LuisaPathScheduler::wavefront_staged;
    LuisaPathTracerBackend renderer{
        luisa::compute::Device{device.impl_shared()}, options};

    RenderSettings settings{
        .full_extent = {.width = 32u, .height = 32u},
        .seed = 101u,
        .pixel_filter = PixelFilter::box,
        .filter_width = 1.0f,
        .passes = {PassRequest{
            .kind = PassKind::combined,
            .name = "Combined",
            .channels = 4u}}};

    auto compiled = renderer.compile_scene(usd.snapshot(), settings);
    expect(compiled.ok() && compiled.scene != nullptr,
           "initial compile_scene failed in same_scene_animation");
    const auto initial_blas = compiled.scene->blas_build_count();

    auto session = renderer.create_session(*compiled.scene, settings);
    expect(session != nullptr, "create_session failed in same_scene_animation");
    const auto f0 = render_frame(*session, settings, 8u);
    expect(session->executor_build_count() == 1u, "expected 1 executor build on frame 0");

    const auto cam_id = usd.snapshot().active_camera.value();

    const auto revision = usd.snapshot().revision;
    const auto *storage = usd.snapshot().geometries.begin()->second.positions.data();
    const auto upd1 = usd.advance_frame(1.0, compiled.scene.get());
    expect(upd1.delta.base_revision == revision &&
               usd.snapshot().geometries.begin()->second.positions.data() == storage,
           "animation must retain static geometry storage");
    expect(upd1.committed && upd1.compiled_result &&
               upd1.compiled_result->updated &&
               upd1.compiled_result->tlas_rebuilt &&
               !upd1.compiled_result->blas_rebuilt &&
               !upd1.compiled_result->materials_rebuilt &&
               compiled.scene->blas_build_count() == initial_blas,
           "frame 1 advance must use fast path without BLAS or material rebuild");
    settings.seed = 102u;
    expect(session->update_camera(usd.snapshot().cameras.at(cam_id), settings),
           "update_camera failed at frame 1");
    const auto f1 = render_frame(*session, settings, 8u);
    expect(session->executor_build_count() == 1u &&
               compiled.scene->blas_build_count() == initial_blas &&
               mean_abs_diff(f0, f1) > 1.0e-3,
           "frame 1 render must differ from frame 0 with 1 executor build");

    const auto upd2 = usd.advance_frame(2.0, compiled.scene.get());
    expect(upd2.committed && upd2.compiled_result &&
               upd2.compiled_result->updated &&
               upd2.compiled_result->lights_rebuilt &&
               !upd2.compiled_result->blas_rebuilt &&
               !upd2.compiled_result->tlas_rebuilt &&
               compiled.scene->blas_build_count() == initial_blas,
           "frame 2 advance must update light and camera without BLAS/TLAS rebuild");
    settings.seed = 103u;
    expect(session->update_camera(usd.snapshot().cameras.at(cam_id), settings),
           "update_camera failed at frame 2");
    const auto f2 = render_frame(*session, settings, 8u);
    expect(session->executor_build_count() == 1u &&
               compiled.scene->blas_build_count() == initial_blas &&
               mean_abs_diff(f1, f2) > 1.0e-3,
           "frame 2 render must differ from frame 1 with 1 executor build");

    const auto last_revision = usd.snapshot().revision;
    expect(upd2.compiled_result->new_revision == last_revision &&
               usd.snapshot().geometries.begin()->second.positions.data() == storage,
           "camera and light animation must preserve mesh storage and revision coherence");
    const auto repeat = usd.advance_frame(2.0, compiled.scene.get());
    expect(repeat.delta.commands.empty() && usd.snapshot().revision == last_revision &&
               usd.snapshot().geometries.begin()->second.positions.data() == storage,
           "advancing to the same time must not republish geometry or bump the revision");
    std::cout << "[PASS] usd_same_scene_animation (" << backend
              << ") blas=" << compiled.scene->blas_build_count()
              << " exec=" << session->executor_build_count() << '\n';
}

void check_usd_lux_area_normalization(const std::filesystem::path &dir) {
    const auto usda = dir / "cm_lights.usda";
    {
        std::ofstream ofs(usda);
        ofs << R"(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 0.01
)
def Xform "World"
{
    def Camera "Eye" {}
    def RectLight "NormRect"
    {
        float inputs:intensity = 100
        float inputs:width = 2
        float inputs:height = 2
        bool inputs:normalize = true
    }
    def RectLight "UnnormRect"
    {
        float inputs:intensity = 100
        float inputs:width = 2
        float inputs:height = 2
        bool inputs:normalize = false
    }
    def SphereLight "NormSphere"
    {
        float inputs:intensity = 100
        float inputs:radius = 3
        bool inputs:normalize = true
    }
    def DistantLight "NormDistant"
    {
        float inputs:intensity = 5
        float inputs:angle = 0.53
        bool inputs:normalize = true
    }
}
)";
    }
    UsdSceneSession session;
    const auto loaded = session.load_usd_file(usda, UsdLoadOptions{});
    expect(loaded.ok, "check_usd_lux_area_normalization stage load failed");
    const auto &snap = session.snapshot();
    constexpr float kPi = 3.14159265358979323846f;
    bool seen_norm_rect = false, seen_unnorm_rect = false;
    bool seen_norm_sphere = false, seen_norm_distant = false;
    for (const auto &[lid, l] : snap.lights) {
        (void)lid;
        if (l.name == "NormRect") {
            seen_norm_rect = true;
            expect(std::abs(l.power - 100.0f * kPi * 1.0e-4f) < 1.0e-5f,
                   "NormRect power mismatch: " + std::to_string(l.power));
        } else if (l.name == "UnnormRect") {
            seen_unnorm_rect = true;
            expect(std::abs(l.power - 100.0f * kPi) < 1.0e-3f,
                   "UnnormRect power mismatch: " + std::to_string(l.power));
        } else if (l.name == "NormSphere") {
            seen_norm_sphere = true;
            expect(std::abs(l.power - 100.0f * kPi * 1.0e-4f) < 1.0e-5f,
                   "NormSphere power mismatch: " + std::to_string(l.power));
            expect(std::abs(l.size - 0.03f) < 1.0e-6f && l.is_sphere,
                   "NormSphere radius/sphere mismatch");
        } else if (l.name == "NormDistant") {
            seen_norm_distant = true;
            expect(std::abs(l.power - 5.0f) < 1.0e-5f,
                   "NormDistant power mismatch: " + std::to_string(l.power));
        }
    }
    expect(seen_norm_rect && seen_unnorm_rect && seen_norm_sphere && seen_norm_distant,
           "check_usd_lux_area_normalization missing expected lights");
    std::cout << "[PASS] check_usd_lux_area_normalization\n";
}

void check_materialx_surface_context(const std::filesystem::path &dir) {
    const auto path = dir / "materialx_terminal.usda";
    std::ofstream file(path);
    file << R"usda(#usda 1.0
def Material "Glass" {
    token outputs:mtlx:surface.connect = </Glass/Graph.outputs:surface>
    bool inputs:sheet = true
    def NodeGraph "Graph" {
        token outputs:surface.connect = </Glass/Graph/Pbr.outputs:out>
        bool inputs:thin.connect = </Glass.inputs:sheet>
        def Shader "Pbr" {
            uniform token info:id = "ND_open_pbr_surface_surfaceshader"
            bool inputs:geometry_thin_walled = false
            bool inputs:geometry_thin_walled.connect = </Glass/Graph.inputs:thin>
            float inputs:geometry_opacity = 0.625
            float inputs:transmission_weight = 1
            color3f inputs:transmission_color = (0.5, 1, 0.05)
            token outputs:out
        }
    }
}
def Material "Dual" {
    token outputs:surface.connect = </Dual/Preview.outputs:surface>
    token outputs:mtlx:surface.connect = </Dual/Standard.outputs:out>
    def Shader "Preview" {
        uniform token info:id = "UsdPreviewSurface"
        float inputs:roughness = 0.75
        token outputs:surface
    }
    def Shader "Standard" {
        uniform token info:id = "ND_standard_surface_surfaceshader"
        float inputs:specular_roughness = 0.25
        token outputs:out
    }
}
def Mesh "A" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    rel material:binding = </Glass>
    point3f[] points = [(0,0,0),(1,0,0),(0,1,0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0,1,2]
    uniform token subdivisionScheme = "none"
}
def Mesh "B" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    rel material:binding = </Dual>
    point3f[] points = [(2,0,0),(3,0,0),(2,1,0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0,1,2]
    uniform token subdivisionScheme = "none"
}
)usda";
    file.close();
    expect(file.good(), "failed to write composed MaterialX stage");
    for (const auto purpose : {UsdMaterialPurpose::all, UsdMaterialPurpose::full,
                               UsdMaterialPurpose::preview}) {
        UsdLoadOptions opts;
        opts.strict = true;
        opts.material_purpose = purpose;
        UsdSceneSession session;
        expect(session.load_usd_file(path, opts).ok, "failed to load the mtlx terminal");
        const auto root = [&](const char *name) {
            const auto id = session.find_material(name);
            expect(id.has_value(), "missing MaterialX binding");
            const auto &graph = session.snapshot().materials.at(*id).shader;
            const auto *node = graph.find(graph.root(ShaderDomain::surface)->node);
            expect(node && node->type == psycles::compiler::node_type::principled_bsdf,
                   "expected a lowered surface");
            return node;
        };
        const auto *glass = root("/Glass");
        expect(std::get<bool>(glass->inputs.at("ThinWall").value->value) &&
                   std::get<float>(glass->inputs.at("Alpha").value->value) == .625f &&
                   std::get<float>(glass->inputs.at("TransmissionWeight").value->value) == 1.f,
               "MaterialX graph lost its interface override, coverage or transmission");
        const auto *dual = root("/Dual");
        const float expected = purpose == UsdMaterialPurpose::preview ? .75f : .25f;
        expect(std::get<float>(dual->inputs.at("Roughness").value->value) == expected,
               "MaterialX and universal surface precedence");
    }
    std::cout << "[PASS] composed MaterialX surface terminals\n";
}

void check_mdl_and_mtlx_ingestion(
    const std::filesystem::path &dir,
    luisa::compute::Device *compile_device = nullptr) {
    const auto tex_dir = dir / "mdl_mtlx_tex";
    std::filesystem::create_directories(tex_dir);
    {
        std::ofstream pf(tex_dir / "hero.1001.ppm", std::ios::binary);
        pf << "P6\n1 1\n255\n\xff\x80\x20";
    }
    const auto mdl_file = dir / "Hero_MDL.mdl";
    {
        std::ofstream mf(mdl_file);
        mf << R"(mdl 1.4;
import ::OmniPBR::OmniPBR;
export material Textured(*) = OmniPBR::OmniPBR(
    reflection_roughness_constant: 0.5f,
    reflection_roughness_texture_influence: 1.f,
    reflectionroughness_texture: texture_2d("./mdl_mtlx_tex/hero.<UDIM>.ppm" /* tag 3 */, ::tex::gamma_linear),
    metallic_constant: 0.25f,
    metallic_texture_influence: 1.f,
    metallic_texture: texture_2d("./mdl_mtlx_tex/hero.<UDIM>.ppm", ::tex::gamma_linear),
    bump_factor: 1.f,
    normalmap_texture: texture_2d("./mdl_mtlx_tex/hero.<UDIM>.ppm", ::tex::gamma_linear));
export material Hero_MDL_Extra(*) = OmniPBR::OmniPBR(
    reflection_roughness_constant: float(0.62),
    reflection_roughness_texture_influence: 0.f);
export material Hero_MDL(*)
 = OmniPBR::OmniPBR(
    diffuse_color_constant: color(0.2f, 0.2f, 0.2f),
    diffuse_texture: texture_2d("./mdl_mtlx_tex/hero.<UDIM>.ppm" /* tag 1 */, ::tex::gamma_srgb),
    reflection_roughness_constant: 0.35f,
    reflection_roughness_texture_influence: 0.f,
    metallic_constant: 0.25f,
    metallic_texture_influence: 0.f,
    bump_factor: 1.f);
)";
    }
    const auto mtlx_file = dir / "sample.mtlx";
    {
        std::ofstream xf(mtlx_file);
        xf << R"(<?xml version="1.0"?>
<materialx version="1.39" colorspace="lin_rec709">
  <geompropvalue name="st" type="vector2">
    <input name="geomprop" type="string" value="st" />
  </geompropvalue>
  <image name="BaseCol" type="color3">
    <input name="file" type="filename" colorspace="srgb_tx" value="./mdl_mtlx_tex/hero.<UDIM>.ppm" />
    <input name="texcoord" type="vector2" nodename="st" />
  </image>
  <colorcorrect name="CC" type="color3">
    <input name="in" type="color3" nodename="BaseCol" />
    <input name="contrast" type="float" value="1.2" />
    <input name="gamma" type="float" value="1.5" />
  </colorcorrect>
  <extract name="Ch0" type="float">
    <input name="in" type="color3" nodename="CC" />
  </extract>
  <invert name="Inv0" type="float">
    <input name="in" type="float" nodename="Ch0" />
  </invert>
  <combine3 name="NVec" type="vector3">
    <input name="in1" type="float" nodename="Ch0" />
    <input name="in2" type="float" nodename="Inv0" />
    <input name="in3" type="float" value="1.0" />
  </combine3>
  <normalmap name="NMap" type="vector3">
    <input name="in" type="vector3" nodename="NVec" />
  </normalmap>
  <ramp4 name="R4" type="float">
    <input name="texcoord" type="vector2" nodename="st" />
    <input name="valuebl" type="float" value="0.2" />
    <input name="valuebr" type="float" value="0.4" />
    <input name="valuetl" type="float" value="0.6" />
    <input name="valuetr" type="float" value="0.8" />
  </ramp4>
  <remap name="Rem" type="color3">
    <input name="in" type="color3" nodename="BaseCol" />
    <input name="inlow" type="color3" value="0.1, 0.1, 0.1" />
    <input name="outhigh" type="color3" value="2, 2, 2" />
  </remap>
  <extract name="Sss" type="float">
    <input name="in" type="color3" nodename="Rem" />
  </extract>
  <multiply name="ScaleRoughness" type="float">
    <input name="in1" type="float" nodename="R4" />
    <input name="in2" type="float" value="0.5" />
  </multiply>
  <constant name="Opacity" type="float">
    <input name="value" type="float" value="0.75" />
  </constant>
  <open_pbr_surface name="Surf" type="surfaceshader">
    <input name="geometry_opacity" type="float" nodename="Opacity" />
    <input name="base_color" type="color3" nodename="CC" />
    <input name="emission_luminance" type="float" value="3" />
    <input name="specular_roughness" type="float" nodename="ScaleRoughness" />
    <input name="subsurface_weight" type="float" nodename="Sss" />
    <input name="subsurface_color" type="color3" value="0.3, 0.5, 0.7" />
    <input name="geometry_normal" type="vector3" nodename="NMap" />
  </open_pbr_surface>
  <surfacematerial name="MtlxMat" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="Surf" />
  </surfacematerial>
</materialx>
)";
    }
    const auto usda_file = dir / "mdl_mtlx_stage.usda";
    {
        std::ofstream f(usda_file);
        f << R"usd(#usda 1.0
(defaultPrim = "Stage")
def Material "DefaultTextures" {
    asset inputs:unassigned
    token outputs:mdl:surface.connect = </DefaultTextures/Surface.outputs:out>
    def Shader "Surface" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @./Hero_MDL.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "Textured"
        asset inputs:reflectionroughness_texture
        asset inputs:metallic_texture.connect = </DefaultTextures.inputs:unassigned>
        asset inputs:normalmap_texture
        token outputs:out
    }
}
def Material "OverriddenTextures" {
    asset inputs:map = @./mdl_mtlx_tex/hero.1001.ppm@
    token outputs:mdl:surface.connect = </OverriddenTextures/Surface.outputs:out>
    def Shader "Surface" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @./Hero_MDL.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "Textured"
        asset inputs:reflectionroughness_texture.connect = </OverriddenTextures.inputs:map>
        float inputs:metallic_texture_influence = 0
        asset inputs:normalmap_texture = @@
        token outputs:out
    }
}
def Material "SecondPreset" {
    token outputs:mdl:surface.connect = </SecondPreset/MdlShader.outputs:out>
    def Shader "MdlShader" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @./Hero_MDL.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "Hero_MDL_Extra(float,float)"
        token outputs:out
    }
}
def Material "MdlMat" {
    token outputs:mdl:surface.connect = </MdlMat/MdlShader.outputs:out>
    token outputs:surface.connect = </MdlMat/Preview.outputs:surface>
    def Shader "MdlShader" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @./Hero_MDL.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "Hero_MDL"
        float inputs:reflection_roughness_constant
        token outputs:out
    }
    def Shader "Preview" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.1, 0.1, 0.1)
        token outputs:surface
    }
}
def Material "GlassMat" {
    token outputs:mdl:surface.connect = </GlassMat/GlassShader.outputs:out>
    def Shader "GlassShader" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @OmniGlass.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "OmniGlass"
        float inputs:glass_ior = 1.52
        bool inputs:thin_walled = 1
        asset inputs:glass_color_texture = @./mdl_mtlx_tex/hero.1001.ppm@ (colorSpace = "RAW")
        asset inputs:reflection_color_texture = @./mdl_mtlx_tex/hero.1001.ppm@ (colorSpace = "sRGB")
        token outputs:out
    }
}
def Material "MtlxMat" (prepend references = @./sample.mtlx@) {
    over "NodeGraphs" {
        over "Opacity" {
            float inputs:value = 0.5
        }
    }
    over "Opacity" {
        float inputs:value = 0.25
    }
    over "Surf" {
        float inputs:coat_weight = 0.75
        float inputs:emission_luminance = 1
        bool inputs:geometry_thin_walled = true
        float inputs:transmission_weight = 0.25
        float inputs:transmission_weight.connect = </MtlxMat/Missing.outputs:out>
    }
}
def Material "InlineMaps" {
    token outputs:mtlx:surface.connect = </InlineMaps/Surface.outputs:out>
    def Shader "Surface" {
        uniform token info:id = "ND_open_pbr_surface_surfaceshader"
        color3f inputs:base_color.connect = </InlineMaps/Base.outputs:out>
        color3f inputs:emission_color.connect = </InlineMaps/Mask.outputs:out>
        float inputs:emission_luminance = 1
        token outputs:out
    }
    def Shader "Base" {
        uniform token info:id = "ND_image_color3"
        asset inputs:file = @./mdl_mtlx_tex/hero.1001.ppm@ (colorSpace = "sRGB")
        color3f outputs:out
    }
    def Shader "Mask" {
        uniform token info:id = "ND_image_color3"
        asset inputs:file = @./mdl_mtlx_tex/hero.1001.ppm@ (colorSpace = "raw")
        color3f outputs:out
    }
}
def Material "OtherMtlx" (
    prepend references = @./sample.mtlx@</MaterialX/Materials/MtlxMat>
) {
    float inputs:emission_luminance = 0.125
    bool inputs:geometry_thin_walled = false
    over "Surf" {
        bool inputs:geometry_thin_walled = true
    }
}
def Material "EnvMat" {
    token outputs:mdl:surface.connect = </EnvMat/EnvShader.outputs:out>
    def Shader "EnvShader" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @OmniProject_Environment.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "OmniProject_Environment_SuperResolution"
        asset inputs:skydome_map = @./mdl_mtlx_tex/hero.1001.ppm@
        float inputs:exposure = 1.0
        token outputs:out
    }
}
def Material "MdlBlendMat" {
    token outputs:mdl:surface.connect = </MdlBlendMat/Surf.outputs:out>
    def Shader "Surf" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR"
        color3f inputs:diffuse_color_constant = (0.1, 0.2, 0.9)
        color3f inputs:diffuse_color_constant.connect = </MdlBlendMat/Blend.outputs:color>
        token outputs:out
    }
    def NodeGraph "FileTex" {
        asset inputs:texture = @./mdl_mtlx_tex/hero.1001.ppm@
        color3f outputs:color.connect = </MdlBlendMat/FileTex/CC.outputs:out>
        def Shader "Tex" {
            uniform token info:implementationSource = "sourceAsset"
            uniform asset info:mdl:sourceAsset = @nvidia/core_definitions.mdl@
            uniform token info:mdl:sourceAsset:subIdentifier = "file_texture(texture_2d,::base::mono_mode,float,float,float2,float2,float,bool,int,bool)"
            asset inputs:texture.connect = </MdlBlendMat/FileTex.inputs:texture>
            token outputs:out
        }
        def Shader "CC" {
            uniform token info:implementationSource = "sourceAsset"
            uniform asset info:mdl:sourceAsset = @nvidia/aux_definitions.mdl@
            uniform token info:mdl:sourceAsset:subIdentifier = "construct_color(::base::texture_return)"
            token inputs:a.connect = </MdlBlendMat/FileTex/Tex.outputs:out>
            color3f outputs:out
        }
    }
    def Shader "TriTex" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @nvidia/core_definitions.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "triplanar_file_texture"
        asset inputs:texture_1 = @./mdl_mtlx_tex/hero.1001.ppm@
        float inputs:blend_range = 0.5
        float2 inputs:scaling_1 = (0.01, 0.01)
        token outputs:out
    }
    def NodeGraph "Blend" {
        color3f inputs:color_1.connect = </MdlBlendMat/FileTex.outputs:color>
        color3f inputs:color_2.connect = </MdlBlendMat/TriTex.outputs:out>
        int inputs:mode = 2
        float inputs:weight = 0.6
        color3f outputs:color.connect = </MdlBlendMat/Blend/CC.outputs:out>
        def Shader "Op" {
            uniform token info:implementationSource = "sourceAsset"
            uniform asset info:mdl:sourceAsset = @nvidia/core_definitions.mdl@
            uniform token info:mdl:sourceAsset:subIdentifier = "blend_colors(color,color,::base::color_layer_mode,float,bool)"
            color3f inputs:color_1.connect = </MdlBlendMat/Blend.inputs:color_1>
            color3f inputs:color_2.connect = </MdlBlendMat/Blend.inputs:color_2>
            int inputs:mode.connect = </MdlBlendMat/Blend.inputs:mode>
            float inputs:weight.connect = </MdlBlendMat/Blend.inputs:weight>
            token outputs:out
        }
        def Shader "CC" {
            uniform token info:implementationSource = "sourceAsset"
            uniform asset info:mdl:sourceAsset = @nvidia/aux_definitions.mdl@
            uniform token info:mdl:sourceAsset:subIdentifier = "construct_color(::base::texture_return)"
            token inputs:a.connect = </MdlBlendMat/Blend/Op.outputs:out>
            color3f outputs:out
        }
    }
}
def Xform "Stage" {
    def Camera "Eye" {}
    def Mesh "M1" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </MdlMat>
    }
    def Mesh "M2" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(2,0,0), (3,0,0), (2,1,0)]
        rel material:binding = </GlassMat>
    }
    def Mesh "M3" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(4,0,0), (5,0,0), (4,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </MtlxMat>
    }
    def Mesh "Other" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(-6,0,0), (-5,0,0), (-6,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </OtherMtlx>
    }
    def Mesh "M4" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(6,0,0), (7,0,0), (6,1,0)]
        rel material:binding = </EnvMat>
    }
    def Mesh "M5" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(8,0,0), (9,0,0), (8,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </MdlBlendMat>
    }
    def Mesh "MDefaultTextures" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(10,0,0), (11,0,0), (10,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </DefaultTextures>
    }
    def Mesh "MOverriddenTextures" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(12,0,0), (13,0,0), (12,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </OverriddenTextures>
    }
    def Mesh "InlineMesh" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(14,0,0), (15,0,0), (14,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </InlineMaps>
    }
    def Mesh "SecondPresetMesh" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(-2,0,0), (-1,0,0), (-2,1,0)]
        rel material:binding = </SecondPreset>
    }
}
)usd";
        expect(f.good(), "failed to write mdl/mtlx stage fixture");
    }
    UsdSceneSession session;
    UsdLoadOptions opts;
    opts.strict = true;
    const auto res = session.load_usd_file(usda_file, opts);
    for (const auto &d : res.diagnostics) { std::cout << "  diag: " << d << "\n"; }
    expect(res.ok && res.stats.unknown_shader_ids.empty() && res.stats.emitted_images >= 1u,
           "MDL wrapper + OmniGlass + referenced .mtlx must load under strict mode");
    const auto glass_id = session.find_material("/GlassMat");
    expect(glass_id.has_value(), "missing OmniGlass material");
    const auto &gshader = session.snapshot().materials.at(*glass_id).shader;
    bool found_glass_pbr = false;
    for (const auto &n : gshader.nodes()) {
        if (n.type == psycles::compiler::node_type::principled_bsdf) {
            const float tw = std::get<float>(n.inputs.at("TransmissionWeight").value->value);
            const float ior = std::get<float>(n.inputs.at("IOR").value->value);
            const bool thin = std::get<bool>(n.inputs.at("ThinWall").value->value);
            found_glass_pbr = (tw == 1.0f && std::abs(ior - 1.52f) < 1e-4f && thin);
        }
    }
    expect(found_glass_pbr, "OmniGlass must lower to transmissive thin-walled Principled BSDF");
    const auto *gp = gshader.find(gshader.root(psycles::contract::ShaderDomain::surface)->node);
    const auto glass_color_id = [&](const char *socket, const char *color_space) {
        const auto &source = gp->inputs.at(socket).source;
        expect(source.has_value(), "glass color map connection missing");
        const auto *tex = gshader.find(source->node);
        expect(tex && tex->type == psycles::compiler::node_type::image_texture &&
                   std::get<std::string>(tex->properties.at("ColorSpace").value) == color_space,
               "MDL asset colorSpace metadata did not reach image sampling");
        return std::get<std::uint64_t>(tex->properties.at("Image").value);
    };
    expect(glass_color_id("TransmissionTint", "Non-Color") !=
               glass_color_id("SpecularTint", "sRGB"),
           "raw and sRGB references to a shared texture must retain separate decode identities");
    const auto preset_roughness = [&](const char *name) {
        const auto id = session.find_material(name);
        expect(id.has_value(), "missing preset in multi-export MDL file");
        const auto &graph = session.snapshot().materials.at(*id).shader;
        const auto *shader = graph.find(graph.root(psycles::contract::ShaderDomain::surface)->node);
        return std::get<float>(shader->inputs.at("Roughness").value->value);
    };
    expect(std::abs(preset_roughness("/MdlMat") - .35f) < 1.e-6f &&
               std::abs(preset_roughness("/SecondPreset") - .62f) < 1.e-6f,
           "MDL export selection and cache must use the full subidentifier name");
    const auto check_maps = [&](const char *path, bool inherit) {
        const auto id = session.find_material(path);
        expect(id.has_value(), "MDL preset material missing");
        const auto &graph = session.snapshot().materials.at(*id).shader;
        const auto *pbr = graph.find(graph.root(psycles::contract::ShaderDomain::surface)->node);
        const auto &rough = pbr->inputs.at("Roughness").source;
        expect(rough.has_value() && rough->socket == "R", "roughness map lost its data channel");
        const auto *split = graph.find(rough->node);
        const auto &rgb = split->inputs.at("Color").source;
        expect(rgb.has_value(), "roughness map disconnected");
        const auto *map = graph.find(rgb->node);
        const auto tex = std::get<std::uint64_t>(map->properties.at("Image").value);
        const auto &image = session.snapshot().images.at(psycles::contract::ImageId{tex});
        expect(std::get<std::string>(map->properties.at("ColorSpace").value) == "Non-Color" &&
                   image.udim.has_value() == inherit, "preset UDIM or connected USD asset was ignored");
        if (inherit) {
            const auto &missing = image.udim->missing_value;
            expect(missing && missing->x == 0.f && missing->y == 0.f &&
                       missing->z == 0.f && missing->w == 0.f,
                   "missing MDL UV tiles must return zero in every channel");
        }
        const auto &metal = pbr->inputs.at("Metallic");
        expect(metal.source.has_value() == inherit, "MDL metallic map or explicit zero influence lost");
        if (!inherit) {
            expect(std::abs(std::get<float>(metal.value->value) - .25f) < 1.e-6f,
                   "zero texture influence did not select the authored constant");
        }
        const auto normal = pbr->inputs.find("Normal");
        expect((normal != pbr->inputs.end() && normal->second.source.has_value()) == inherit,
               "normal map default must survive an unvalued input but respect an explicit empty asset");
    };
    check_maps("/DefaultTextures", true);
    check_maps("/OverriddenTextures", false);
    // Surface values, generated Material interfaces and the cached XML
    // graph must remain independent across two references to one document.
    const auto check_mtlx = [&](const char *path, bool first) {
        const auto id = session.find_material(path);
        expect(id.has_value(), "missing referenced MaterialX binding");
        const auto &graph = session.snapshot().materials.at(*id).shader;
        const auto *surface = graph.find(graph.root(psycles::contract::ShaderDomain::surface)->node);
        const auto scalar = [&](const char *socket) {
            return std::get<float>(surface->inputs.at(socket).value->value);
        };
        expect(scalar("CoatWeight") == (first ? .75f : 0.f), "lost or leaked MaterialX coat override");
        expect(scalar("TransmissionWeight") == (first ? .25f : 0.f), "dangling source lost shader value");
        expect(scalar("EmissionStrength") == (first ? 3.f : .125f), "MaterialX interface must win");
        expect(std::get<bool>(surface->inputs.at("ThinWall").value->value) == first,
               "incorrect thin-wall override precedence");
        expect(surface->inputs.at("BaseColor").source.has_value(), "lost MaterialX graph connection");
        const auto alpha = surface->inputs.at("Alpha").source;
        expect(alpha.has_value(), "lost the connected opacity node");
        const auto &opacity = graph.find(alpha->node)->inputs.at("Value");
        expect(std::get<float>(opacity.value->value) == (first ? .5f : .75f),
               "only the NodeGraphs path can override upstream values");
    };
    check_mtlx("/MtlxMat", true);
    check_mtlx("/OtherMtlx", false);
    const auto inline_id = session.find_material("/InlineMaps");
    expect(inline_id.has_value(), "missing inline MaterialX material");
    const auto &maps = session.snapshot().materials.at(*inline_id).shader;
    const auto &pins = maps.find(maps.root(psycles::contract::ShaderDomain::surface)->node)->inputs;
    const auto input_image = [&](const char *pin, const char *encoding) {
        const auto &connection = pins.at(pin).source;
        expect(connection.has_value(), "inline MaterialX image not connected");
        const auto *image = maps.find(connection->node);
        expect(image && image->type == psycles::compiler::node_type::image_texture &&
                   std::get<std::string>(image->properties.at("ColorSpace").value) == encoding,
               "inline MaterialX file metadata lost");
        return std::get<std::uint64_t>(image->properties.at("Image").value);
    };
    expect(input_image("BaseColor", "sRGB") != input_image("EmissionColor", "Non-Color"),
           "raw and display colors must not share the same decode");
    const auto blend_id = session.find_material("/MdlBlendMat");
    expect(blend_id.has_value(), "missing MdlBlendMat material");
    if (compile_device != nullptr) {
        LuisaPathTracerOptions copts;
        copts.scheduler = psycles::luisa_backend::detail::execution_policy(*compile_device).is_cpu()
                              ? LuisaPathScheduler::megakernel
                              : LuisaPathScheduler::wavefront_staged;
        LuisaPathTracerBackend compiler_backend{
            luisa::compute::Device{compile_device->impl_shared()}, copts};
        const auto compiled = compiler_backend.compile_scene(session.snapshot());
        std::string diag;
        for (const auto &d : compiled.diagnostics) {
            diag += " [" + d.message + "]";
        }
        expect(compiled.ok() && compiled.scene != nullptr,
               "MDL/Mtlx SVM compilation failed:" + diag);
    }
    std::cout << "[PASS] Omniverse MDL wrappers, OmniGlass, and referenced MaterialX .mtlx\n";
}

void check_banked_svm_geometry_buffers(
    const std::filesystem::path &dir,
    luisa::compute::Device &device) {
    const auto tex_path = dir / "banked_tex.ppm";
    {
        std::ofstream pf(tex_path, std::ios::binary);
        pf << "P6\n2 2\n255\n"
           << "\xff\x30\x20\x20\xff\x40"
           << "\x30\x40\xff\xf0\xe0\x40";
        expect(pf.good(), "failed to write banked_tex.ppm");
    }
    const auto usda_path = dir / "banked_svm.usda";
    {
        std::ofstream f(usda_path);
        f << R"usd(#usda 1.0
(
    defaultPrim = "Stage"
    upAxis = "Y"
    metersPerUnit = 1.0
)
def Xform "Stage" {
    def Camera "Eye" {
        float focalLength = 24.0
        float horizontalAperture = 24.0
        float verticalAperture = 24.0
        double3 xformOp:translate = (0, 0, 4.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def DomeLight "Sky" {
        color3f inputs:color = (0.7, 0.75, 0.8)
        float inputs:intensity = 1.2
    }
    def Material "MatA" {
        token outputs:surface.connect = </Stage/MatA/Surf.outputs:surface>
        def Shader "Surf" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Stage/MatA/Tex.outputs:rgb>
            float inputs:roughness.connect = </Stage/MatA/Rough.outputs:result>
            normal3f inputs:normal.connect = </Stage/MatA/Tex.outputs:rgb>
            token outputs:surface
        }
        def Shader "St" {
            uniform token info:id = "UsdPrimvarReader_float2"
            token inputs:varname = "st"
            float2 outputs:result
        }
        def Shader "Rough" {
            uniform token info:id = "UsdPrimvarReader_float"
            token inputs:varname = "rough"
            float outputs:result
        }
        def Shader "Tex" {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @./banked_tex.ppm@
            token inputs:sourceColorSpace = "raw"
            float2 inputs:st.connect = </Stage/MatA/St.outputs:result>
            float3 outputs:rgb
        }
    }
    def Material "MatB" {
        token outputs:surface.connect = </Stage/MatB/Surf.outputs:surface>
        def Shader "Surf" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Stage/MatB/Tint.outputs:result>
            float inputs:roughness.connect = </Stage/MatB/Rough.outputs:result>
            token outputs:surface
        }
        def Shader "Tint" {
            uniform token info:id = "UsdPrimvarReader_float3"
            token inputs:varname = "tint"
            float3 outputs:result
        }
        def Shader "Rough" {
            uniform token info:id = "UsdPrimvarReader_float"
            token inputs:varname = "rough"
            float outputs:result
        }
    }
    def Mesh "GridA" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token subdivisionScheme = "none"
        rel material:binding = </Stage/MatA>
)usd";
        // Emit two 4x4 grids (16 quads = 32 triangles, 96 corners each) so every
        // SVM geometry table exceeds 96 bytes and splits into multiple banks.
        auto emit_grid = [&](float x_off, bool with_uv_tint) {
            f << "        int[] faceVertexCounts = [";
            for (int i = 0; i < 16; ++i) { f << (i ? ",4" : "4"); }
            f << "]\n        int[] faceVertexIndices = [";
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    const int i0 = r * 5 + c;
                    const int i1 = i0 + 1;
                    const int i2 = i0 + 6;
                    const int i3 = i0 + 5;
                    f << ((r || c) ? "," : "") << i0 << "," << i1 << "," << i2 << "," << i3;
                }
            }
            f << "]\n        point3f[] points = [";
            for (int r = 0; r < 5; ++r) {
                for (int c = 0; c < 5; ++c) {
                    const float px = x_off + static_cast<float>(c) * 0.35f;
                    const float py = -0.7f + static_cast<float>(r) * 0.35f;
                    const float pz = ((r + c) & 1) ? 0.08f : -0.08f;
                    f << ((r || c) ? ",(" : "(") << px << "," << py << "," << pz << ")";
                }
            }
            f << "]\n        normal3f[] primvars:normals = [";
            for (int k = 0; k < 64; ++k) {
                const float nx = (k & 1) ? 0.15f : -0.15f;
                f << (k ? ",(" : "(") << nx << ",0.1,0.98)";
            }
            f << "] (interpolation = \"faceVarying\")\n        float[] primvars:rough = [";
            for (int k = 0; k < 64; ++k) {
                f << (k ? "," : "") << (0.2f + 0.01f * static_cast<float>(k % 17));
            }
            f << "] (interpolation = \"faceVarying\")\n";
            if (with_uv_tint) {
                f << "        texCoord2f[] primvars:st = [";
                for (int k = 0; k < 64; ++k) {
                    f << (k ? ",(" : "(")
                      << static_cast<float>(k % 4) * 0.3f << ","
                      << static_cast<float>((k / 4) % 4) * 0.3f << ")";
                }
                f << "] (interpolation = \"faceVarying\")\n";
            } else {
                f << "        float3[] primvars:tint = [";
                for (int k = 0; k < 64; ++k) {
                    f << (k ? ",(" : "(")
                      << 0.25f + 0.01f * static_cast<float>(k % 16) << ",0.55,0.85)";
                }
                f << "] (interpolation = \"faceVarying\")\n";
            }
            f << "    }\n";
        };
        emit_grid(-1.5f, true);
        f << R"usd(    def Mesh "GridB" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token subdivisionScheme = "none"
        rel material:binding = </Stage/MatB>
)usd";
        emit_grid(0.1f, false);
        f << "}\n";
        expect(f.good(), "failed to write banked_svm.usda");
    }

    UsdSceneSession usd;
    UsdLoadOptions load_opts;
    load_opts.merge_static_meshes = false;
    load_opts.camera_name = "Eye";
    load_opts.subdiv_level = 0;
    const auto loaded = usd.load_usd_file(usda_path, load_opts);
    expect(loaded.ok, "check_banked_svm_geometry_buffers USD load failed");

    LuisaPathTracerOptions opts;
    opts.scheduler = psycles::luisa_backend::detail::execution_policy(device).is_cpu()
                         ? LuisaPathScheduler::megakernel
                         : LuisaPathScheduler::wavefront_staged;
    RenderSettings settings{
        .full_extent = {.width = 32u, .height = 32u},
        .seed = 23u,
        .pixel_filter = PixelFilter::box,
        .filter_width = 1.0f,
        .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};

    const auto render_with_limit = [&](const char *limit_override) {
        struct EnvGuard {
            std::optional<std::string> prev;
            EnvGuard(const char *val) {
                if (const char *cur = std::getenv("PSYCLES_INSTANCE_BUFFER_LIMIT_BYTES")) {
                    prev = cur;
                }
                set(val);
            }
            ~EnvGuard() { set(prev ? prev->c_str() : nullptr); }
            static void set(const char *val) {
#ifdef _WIN32
                static_cast<void>(::_putenv_s("PSYCLES_INSTANCE_BUFFER_LIMIT_BYTES", val ? val : ""));
#else
                if (val && val[0]) { static_cast<void>(::setenv("PSYCLES_INSTANCE_BUFFER_LIMIT_BYTES", val, 1)); }
                else { static_cast<void>(::unsetenv("PSYCLES_INSTANCE_BUFFER_LIMIT_BYTES")); }
#endif
            }
        } guard{limit_override};

        LuisaPathTracerBackend backend{luisa::compute::Device{device.impl_shared()}, opts};
        const auto compiled = backend.compile_scene(usd.snapshot());
        expect(compiled.ok() && compiled.scene != nullptr,
               "check_banked_svm_geometry_buffers compile failed");
        auto session = backend.create_session(*compiled.scene, settings);
        expect(session != nullptr, "check_banked_svm_geometry_buffers session failed");
        return render_frame(*session, settings, 4u);
    };

    const auto single_bank = render_with_limit(nullptr);
    const auto multi_bank = render_with_limit("96");
    const double diff = rgb_max_abs_diff(single_bank, multi_bank);
    expect(mean_lum(single_bank) > 0.01 && diff <= 1.0e-5,
           "Banked SVM geometry parity mismatch: mean_lum=" +
               std::to_string(mean_lum(single_bank)) + " max_abs_diff=" + std::to_string(diff));
    std::cout << "[PASS] check_banked_svm_geometry_buffers: max_abs_diff=" << diff << "\n";
}

void check_omniverse_ray_visibility_primvars(
    const std::filesystem::path &dir,
    luisa::compute::Device &device) {
    const auto usda_path = dir / "omniverse_ray_vis.usda";
    {
        std::ofstream f(usda_path);
        f << R"usd(#usda 1.0
(
    defaultPrim = "Stage"
    upAxis = "Y"
    metersPerUnit = 1.0
)
def Xform "Stage" {
    def Camera "Eye" {
        float focalLength = 50.0
        float horizontalAperture = 20.0
        float verticalAperture = 20.0
        double3 xformOp:translate = (0, 0, 3.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def SphereLight "KeyBulb" {
        float inputs:radius = 0.2
        float inputs:intensity = 150.0
        color3f inputs:color = (1.0, 0.9, 0.8)
        bool inputs:normalize = false
        double3 xformOp:translate = (0, 3.0, 2.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Mesh "Receiver" {
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-0.8, -0.8, 0.0), (0.8, -0.8, 0.0), (0.8, 0.8, 0.0), (-0.8, 0.8, 0.0)]
    }
    def Xform "ShadowRoot" {
        bool primvars:doNotCastShadows = 1
        def Mesh "ChildInherit" {
            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [4]
            int[] faceVertexIndices = [0, 1, 2, 3]
            point3f[] points = [(-4.0, 1.5, -4.0), (4.0, 1.5, -4.0), (4.0, 1.5, 4.0), (-4.0, 1.5, 4.0)]
        }
        def Mesh "ChildOverride" {
            bool primvars:doNotCastShadows = 0
            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [4]
            int[] faceVertexIndices = [0, 1, 2, 3]
            point3f[] points = [(9.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 1.0, 0.0), (9.0, 1.0, 0.0)]
        }
    }
    def Mesh "InvisibleSec" {
        bool primvars:invisibleToSecondaryRays = 1
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(12.0, 0.0, 0.0), (13.0, 0.0, 0.0), (13.0, 1.0, 0.0), (12.0, 1.0, 0.0)]
    }
}
)usd";
        expect(f.good(), "failed to write omniverse_ray_vis.usda");
    }

    UsdSceneSession usd;
    UsdLoadOptions load_opts;
    load_opts.merge_static_meshes = false;
    load_opts.camera_name = "Eye";
    load_opts.subdiv_level = 0;
    expect(usd.load_usd_file(usda_path, load_opts).ok, "omniverse_ray_vis USD load failed");

    const auto &snap = usd.snapshot();
    const auto inherit_iid = usd.find_instance("/Stage/ShadowRoot/ChildInherit");
    const auto override_iid = usd.find_instance("/Stage/ShadowRoot/ChildOverride");
    const auto invis_sec_iid = usd.find_instance("/Stage/InvisibleSec");
    expect(inherit_iid.has_value() && override_iid.has_value() && invis_sec_iid.has_value(),
           "omniverse_ray_vis missing expected instances");

    using RV = psycles::contract::RayVisibility;
    const auto cam_bit = psycles::contract::visibility_bit(RV::camera);
    const auto diff_bit = psycles::contract::visibility_bit(RV::diffuse);
    const auto gloss_bit = psycles::contract::visibility_bit(RV::glossy);
    const auto trans_bit = psycles::contract::visibility_bit(RV::transmission);
    const auto vol_bit = psycles::contract::visibility_bit(RV::volume_scatter);
    const auto sh_bit = psycles::contract::visibility_bit(RV::shadow);

    const auto inherit_mask = snap.instances.at(*inherit_iid).visibility_mask;
    expect((inherit_mask & sh_bit) == 0u && (inherit_mask & cam_bit) != 0u &&
               (inherit_mask & (diff_bit | gloss_bit | trans_bit | vol_bit)) ==
                   (diff_bit | gloss_bit | trans_bit | vol_bit),
           "inherited primvars:doNotCastShadows=1 must clear only shadow ray visibility");

    const auto override_mask = snap.instances.at(*override_iid).visibility_mask;
    expect((override_mask & sh_bit) != 0u,
           "child primvars:doNotCastShadows=0 must restore shadow ray visibility");

    const auto invis_mask = snap.instances.at(*invis_sec_iid).visibility_mask;
    expect((invis_mask & (diff_bit | gloss_bit | trans_bit | vol_bit)) == 0u &&
               (invis_mask & (cam_bit | sh_bit)) == (cam_bit | sh_bit),
           "primvars:invisibleToSecondaryRays=1 must clear secondary rays and preserve camera+shadow");

    LuisaPathTracerOptions opts;
    opts.scheduler = psycles::luisa_backend::detail::execution_policy(device).is_cpu()
                         ? LuisaPathScheduler::megakernel
                         : LuisaPathScheduler::wavefront_staged;
    LuisaPathTracerBackend backend{luisa::compute::Device{device.impl_shared()}, opts};
    const auto compiled = backend.compile_scene(snap);
    expect(compiled.ok() && compiled.scene != nullptr,
           "check_omniverse_ray_visibility_primvars compile failed");
    RenderSettings settings{
        .full_extent = {.width = 32u, .height = 32u},
        .seed = 29u,
        .pixel_filter = PixelFilter::box,
        .filter_width = 1.0f,
        .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
    auto session = backend.create_session(*compiled.scene, settings);
    expect(session != nullptr, "check_omniverse_ray_visibility_primvars session failed");
    const auto frame = render_frame(*session, settings, 4u);
    const double lum = mean_lum(frame);
    expect(lum > 0.05,
           "shadow ray must pass through doNotCastShadows=1 pane onto Receiver; lum=" +
               std::to_string(lum));
    std::cout << "[PASS] check_omniverse_ray_visibility_primvars: lum=" << lum << "\n";
}

void check_mdl_overloaded_subid_and_unmerged_st(
    const std::filesystem::path &dir,
    luisa::compute::Device *device) {
    if (device == nullptr) {
        return;
    }
    const auto tex_dir = dir / "mdl_overload_tex";
    std::filesystem::create_directories(tex_dir);
    {
        std::ofstream pf(tex_dir / "split_rb.ppm", std::ios::binary);
        const std::array<std::uint8_t, 6> rgb{
            0xff, 0x00, 0x00, 0x00, 0x00, 0xff};
        pf << "P6\n2 1\n255\n";
        pf.write(reinterpret_cast<const char *>(rgb.data()),
                 static_cast<std::streamsize>(rgb.size()));
        expect(pf.good(), "failed to write split_rb.ppm");
    }
#if defined(PSYCLES_WITH_OPENIMAGEIO)
    {
        std::ofstream tf(tex_dir / "white_alpha0.tga", std::ios::binary);
        const std::array<std::uint8_t, 22> tga{
            0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 32, 0,
            0xff, 0xff, 0xff, 0x00};
        tf.write(reinterpret_cast<const char *>(tga.data()),
                 static_cast<std::streamsize>(tga.size()));
        expect(tf.good(), "failed to write white_alpha0.tga");
    }
#endif
    const auto usda = dir / "mdl_overload_and_unmerged_st.usda";
    {
        std::ofstream f(usda);
        f << R"usd(#usda 1.0
(
    defaultPrim = "Stage"
    upAxis = "Y"
    metersPerUnit = 1.0
)
def Xform "Stage" {
    def Camera "Eye" {
        float focalLength = 35
        float horizontalAperture = 54
        float verticalAperture = 18
        double3 xformOp:translate = (0, 0, 5)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def DomeLight "Sky" {
        float inputs:intensity = 1.0
        color3f inputs:color = (1.0, 1.0, 1.0)
    }
    def Material "MatMdlOverload" {
        token outputs:mdl:surface.connect = </Stage/MatMdlOverload/Mdl.outputs:out>
        token outputs:surface.connect = </Stage/MatMdlOverload/Decoy.outputs:surface>
        def Shader "Mdl" {
            uniform token info:implementationSource = "sourceAsset"
            uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
            uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR(color,texture_2d,float)"
            color3f inputs:diffuse_color_constant = (0.9, 0.05, 0.05)
            float inputs:reflection_roughness_constant = 0.9
            token outputs:out
        }
        def Shader "Decoy" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.05, 0.9, 0.05)
            token outputs:surface
        }
    }
    def Material "MatUnmergedUv" {
        token outputs:surface.connect = </Stage/MatUnmergedUv/Surface.outputs:surface>
        def Shader "StReader" {
            uniform token info:id = "UsdPrimvarReader_float2"
            string inputs:varname = "st"
            float2 outputs:result
        }
        def Shader "SplitTex" {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @./mdl_overload_tex/split_rb.ppm@
            token inputs:wrapS = "clamp"
            token inputs:wrapT = "clamp"
            float2 inputs:st.connect = </Stage/MatUnmergedUv/StReader.outputs:result>
            float3 outputs:rgb
        }
        def Shader "Surface" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Stage/MatUnmergedUv/SplitTex.outputs:rgb>
            float inputs:roughness = 0.9
            token outputs:surface
        }
    }
    def Material "MatBlueBack" {
        token outputs:surface.connect = </Stage/MatBlueBack/Surface.outputs:surface>
        def Shader "Surface" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.05, 0.05, 0.9)
            float inputs:roughness = 0.9
            token outputs:surface
        }
    }
    def Material "MatOpacityAlphaInt" {
        token outputs:mdl:surface.connect = </Stage/MatOpacityAlphaInt/Mdl.outputs:out>
        def Shader "Mdl" {
            uniform token info:implementationSource = "sourceAsset"
            uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
            uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR(color,texture_2d,float)"
            color3f inputs:diffuse_color_constant = (0.05, 0.9, 0.05)
            bool inputs:enable_opacity = 1
            bool inputs:enable_opacity_texture = 1
            int inputs:opacity_mode = 0
            asset inputs:opacity_texture = @./mdl_overload_tex/white_alpha0.tga@
            token outputs:out
        }
    }
    def Mesh "LeftQuad" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-3.4, -0.8, 0), (-1.4, -0.8, 0), (-1.4, 0.8, 0), (-3.4, 0.8, 0)]
        rel material:binding = </Stage/MatMdlOverload>
    }
    def Mesh "MidBack" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-1.0, -0.8, 0), (1.0, -0.8, 0), (1.0, 0.8, 0), (-1.0, 0.8, 0)]
        rel material:binding = </Stage/MatBlueBack>
    }
    def Mesh "MidOpacityCard" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-1.0, -0.8, 0.4), (1.0, -0.8, 0.4), (1.0, 0.8, 0.4), (-1.0, 0.8, 0.4)]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (interpolation = "faceVarying")
        rel material:binding = </Stage/MatOpacityAlphaInt>
    }
    def Mesh "RightQuad" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(1.4, -0.8, 0), (3.4, -0.8, 0), (3.4, 0.8, 0), (1.4, 0.8, 0)]
        texCoord2f[] primvars:st = [(0.1, 0.5), (0.9, 0.5), (0.9, 0.5), (0.1, 0.5)] (interpolation = "faceVarying")
        int[] primvars:st:indices = [0, 1, 2, 3]
        rel material:binding = </Stage/MatUnmergedUv>
    }
}
)usd";
        expect(f.good(), "failed to write mdl_overload_and_unmerged_st.usda");
    }

    UsdSceneSession usd;
    UsdLoadOptions opts;
    opts.camera_name = "Eye";
    opts.merge_static_meshes = false;
    opts.texture_limit = 0u;
    const auto loaded = usd.load_usd_file(usda, opts);
    expect(loaded.ok, "mdl_overload_and_unmerged_st stage load failed");

    LuisaPathTracerOptions ropts;
    ropts.scheduler = psycles::luisa_backend::detail::execution_policy(*device).is_cpu()
                          ? LuisaPathScheduler::megakernel
                          : LuisaPathScheduler::wavefront_staged;
    LuisaPathTracerBackend renderer{
        luisa::compute::Device{device->impl_shared()}, ropts};
    const auto compiled = renderer.compile_scene(usd.snapshot());
    std::string diag;
    for (const auto &d : compiled.diagnostics) {
        diag += " [" + d.message + "]";
    }
    expect(compiled.ok() && compiled.scene != nullptr,
           "mdl_overload_and_unmerged_st compile failed:" + diag);

    RenderSettings rset{
        .full_extent = {.width = 96u, .height = 32u},
        .seed = 7u,
        .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
    auto session = renderer.create_session(*compiled.scene, rset);
    expect(session != nullptr, "mdl_overload_and_unmerged_st create_session failed");
    const auto frame = render_frame(*session, rset, 8u);

    const auto sample_rgb = [&](std::uint32_t px, std::uint32_t py) {
        const std::size_t idx = (static_cast<std::size_t>(py) * 96u + px) * 4u;
        return std::array<float, 3>{frame[idx + 0u], frame[idx + 1u], frame[idx + 2u]};
    };
    const auto left_mdl = sample_rgb(18u, 16u);
    expect(left_mdl[0] > 0.35f && left_mdl[1] < 0.15f,
           "Overloaded OmniPBR(...) subIdentifier fell back to green UsdPreviewSurface decoy: rgb=(" +
               std::to_string(left_mdl[0]) + "," + std::to_string(left_mdl[1]) + "," +
               std::to_string(left_mdl[2]) + ")");
    const auto right_u_lo = sample_rgb(68u, 16u);
    const auto right_u_hi = sample_rgb(88u, 16u);
    expect(right_u_lo[0] > 0.35f && right_u_lo[2] < 0.15f &&
               right_u_hi[2] > 0.35f && right_u_hi[0] < 0.15f,
           "Unmerged faceVarying primvars:st collapsed UVs: left=(" +
               std::to_string(right_u_lo[0]) + "," + std::to_string(right_u_lo[2]) + "), right=(" +
               std::to_string(right_u_hi[0]) + "," + std::to_string(right_u_hi[2]) + ")");
#if defined(PSYCLES_WITH_OPENIMAGEIO)
    const auto mid_alpha = sample_rgb(48u, 16u);
    expect(mid_alpha[2] > 0.35f && mid_alpha[1] < 0.15f,
           "Integer opacity_mode=0 (mono_alpha) rendered opaque green instead of transparent: rgb=(" +
               std::to_string(mid_alpha[0]) + "," + std::to_string(mid_alpha[1]) + "," +
               std::to_string(mid_alpha[2]) + ")");
#endif
    std::cout << "[PASS] check_mdl_overloaded_subid_and_unmerged_st\n";

    // Keep the old st test intact. Select an independent reversed chart,
    // so a fallback to st or a zero attribute is visible in the render.
    const auto named_path = dir / "named_uv.usda";
    {
        std::ofstream file(named_path);
        file << R"usd(#usda 1.0
(
    defaultPrim = "Stage"
    metersPerUnit = 1.0
    subLayers = [@./mdl_overload_and_unmerged_st.usda@]
)
over "Stage" {
    over "MatUnmergedUv" {
        over "StReader" {
            string inputs:varname = "detail"
        }
    }
    over "RightQuad" {
        texCoord2f[] primvars:detail = [(0.1, 0.5), (0.9, 0.5)] (interpolation = "faceVarying")
        int[] primvars:detail:indices = [1, 0, 0, 1]
        texCoord2f[] primvars:extra = [(0,1), (0,0), (1,1), (1,0)] (interpolation = "vertex")
    }
}
)usd";
    }
    UsdSceneSession named;
    auto merged = opts;
    merged.merge_static_meshes = true;
    expect(named.load_usd_file(named_path, merged).ok, "could not import a named USD UV set");
    bool found_detail = false;
    for (const auto &[id, mesh] : named.snapshot().geometries) {
        expect(!mesh.uv_layers.contains("extra"), "copied an unreferenced UV layer");
        if (mesh.uv_layers.contains("detail")) {
            found_detail = true;
            expect(mesh.uv_layers.at("detail").values.size() == mesh.triangles.size() * 3u &&
                       mesh.uv_layers.contains("st"), "merge lost the alignment of named UVs");
        }
    }
    expect(found_detail, "missing explicitly requested UV primvar");
    const auto named_scene = renderer.compile_scene(named.snapshot());
    expect(named_scene.ok() && named_scene.scene, "named UV scene compile failed");
    auto named_session = renderer.create_session(*named_scene.scene, rset);
    expect(named_session != nullptr, "named UV create_session failed");
    const auto pixels = render_frame(*named_session, rset, 8u);
    const auto lo = (16u * 96u + 68u) * 4u;
    const auto hi = (16u * 96u + 88u) * 4u;
    expect(pixels[lo + 2u] > .35f && pixels[lo] < .15f &&
               pixels[hi] > .35f && pixels[hi + 2u] < .15f,
           "material sampled the default set instead of its own indexed chart");
    std::cout << "[PASS] material_named_uv\n";
}

void check_cylinder_light(const std::filesystem::path &dir) {
    const auto path = dir / "cylinder.usda";
    std::ofstream file(path);
    file << R"(#usda 1.0
(defaultPrim = "Stage")
def Xform "Stage" {
    def Camera "Eye" {}
    def CylinderLight "Lamp" {
        float inputs:length = 3
        float inputs:radius = 0.5
        float inputs:intensity = 2
        float inputs:exposure = 1
        bool inputs:normalize = 1
        bool treatAsLine = 1
        float3 xformOp:scale = (2, -1, 3)
        uniform token[] xformOpOrder = ["xformOp:scale"]
    }
}
)";
    file.close();
    expect(file.good(), "failed to write cylinder light fixture");
    UsdSceneSession session;
    UsdLoadOptions options;
    expect(session.load_usd_file(path, options).ok, "cylinder light fixture import");
    const auto &lights = session.snapshot().lights;
    expect(lights.size() == 1u, "expected one finite cylinder");
    const auto &lamp = lights.begin()->second;
    // OpenUSD default metersPerUnit = 0.01 scales area-normalized power by 1e-4.
    expect(lamp.type == psycles::contract::LightType::cylinder &&
           lamp.size == 3.0f && lamp.size_y == 0.5f && lamp.normalize &&
           std::abs(lamp.power - 12.5663706f * 1.0e-4f) < 1.0e-8f,
           "finite cylinder must retain authored length, radius and exposure");
}


void check_default_mesh_uv(const std::filesystem::path &dir) {
    const auto path = dir / "default_mesh_uv.usda";
    {
        std::ofstream file(path);
        file << "#usda 1.0\n(defaultPrim = \"Stage\")\ndef Xform \"Stage\" {\n    def Camera \"Eye\" {}\n";
        for (int i = 0; i < 6; ++i) {
            file << "    def Mesh \"Card" << i << "\" {\n"
                 << R"usda(        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
        float2[] primvars:flow = [(4,0), (5,0), (5,1), (4,1)] (interpolation = "vertex")
)usda";
            if (i != 5) {
                const char *name = i == 2 ? "atlas" : "map1";
                file << "        texCoord2f[] primvars:" << name
                     << " = [(0,0), (1,0), (1,1), (0,1)] (interpolation = \""
                     << (i == 2 ? "vertex" : "faceVarying") << "\")\n"
                     << "        int[] primvars:" << name << ":indices = "
                     << (i == 1 ? "[0, 1, 2, 3]\n" : "[2, 3, 0, 1]\n");
            }
            if (i == 3 || i == 4) {
                file << "        texCoord2f[] primvars:" << (i == 3 ? "st" : "other")
                     << " = [(2,0), (3,0), (3,1), (2,1)] (interpolation = \"vertex\")\n";
            }
            file << "    }\n";
        }
        file << "}\n";
    }
    UsdLoadOptions opts;
    opts.merge_static_meshes = false;
    opts.share_identical_meshes = true;
    UsdSceneSession session;
    expect(session.load_usd_file(path, opts).ok, "failed to import default UV sets");
    for (int i = 0; i < 6; ++i) {
        const auto id = session.find_instance("/Stage/Card" + std::to_string(i));
        expect(id.has_value(), "missing UV test mesh");
        const auto &scene = session.snapshot();
        const auto &mesh = scene.geometries.at(scene.instances.at(*id).geometry);
        const auto &uv = mesh.uv.values;
        if (i >= 4) {
            expect(uv.empty(), "ambiguous or non-texture primvar became a default UV set");
        } else {
            const float u = i == 3 ? 2.f : (i == 1 ? 0.f : 1.f);
            const float v = i == 3 || i == 1 ? 0.f : 1.f;
            expect(uv.size() == (i < 2 ? 6u : 4u) && uv[0].x == u && uv[0].y == v &&
                       mesh.uv_layers.at("st").values.size() == uv.size(),
                   "lost indexed UVs, st precedence or distinct UVs on shared meshes");
        }
    }
    std::cout << "[PASS] default_mesh_uv\n";
}

void check_share_identical_meshes(const std::filesystem::path &dir) {
    // 1. Unmerged static meshes: Card0 authors ptexFaceOffset = 17, whereas
    // Card1..Card7 omit it, yielding 2 distinct payloads across 8 placements.
    const auto path = dir / "share_cards.usda";
    constexpr unsigned count = 8u;
    {
        std::ofstream file(path);
        file << "#usda 1.0\n(defaultPrim = \"Stage\")\ndef Xform \"Stage\" {\n    def Camera \"Eye\" {}\n";
        for (unsigned i = 0; i < count; ++i) {
            file << "    def Mesh \"Card" << i << "\" {\n"
                 << R"usda(        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (1,1), (0,1)] (
            interpolation = "faceVarying"
        )
)usda";
            if (i == 0u) { file << "        int primvars:ptexFaceOffset = 17\n"; }
            file << "    }\n";
        }
        file << "}\n";
    }
    UsdLoadOptions opts;
    opts.merge_static_meshes = false;
    opts.enable_ptex_textures = true;
    UsdSceneSession session;
    expect(session.load_usd_file(path, opts).ok && session.snapshot().geometries.size() == count &&
               session.snapshot().instances.size() == count,
           "baseline unmerged import failed");
    auto reuse = opts;
    reuse.share_identical_meshes = true;
    UsdSceneSession shared;
    const auto imported = shared.load_usd_file(path, reuse);
    expect(imported.ok && shared.snapshot().geometries.size() == 2u &&
               shared.snapshot().instances.size() == count &&
               imported.stats.logical_triangles == count * 2u &&
               imported.stats.emitted_triangles == 4u,
           "sharing lost logical placements or aliased distinct Ptex metadata");
    for (unsigned i = 0; i < count; ++i) {
        const auto name = "/Stage/Card" + std::to_string(i);
        const auto id = session.find_instance(name);
        expect(id && shared.find_instance(name) == id, "sharing changed placement IDs");
        const auto gid = shared.snapshot().instances.at(*id).geometry;
        const auto &mesh = shared.snapshot().geometries.at(gid);
        expect(mesh.triangle_ptex_face_id ==
                   std::vector<std::uint32_t>{i == 0u ? 17u : 0u, i == 0u ? 17u : 0u},
               "sharing lost per-geometry Ptex metadata");
    }

    // 2. Identical PointInstancer prototypes reuse one GeometryId.
    const auto duplicates = dir / "repeated_prototypes.usda";
    {
        std::ofstream pi(duplicates);
        pi << R"usda(#usda 1.0
(defaultPrim = "Stage")
def Xform "Stage" {
    def Camera "Eye" {}
    def PointInstancer "Scatter" {
        rel prototypes = [</Stage/Scatter/First>, </Stage/Scatter/Second>]
        int[] protoIndices = [0, 1, 0, 1]
        point3f[] positions = [(-1, 0, 1), (2, 0, 0), (3, 1, 1), (5, 3, 0)]
)usda";
        for (const char *name : {"First", "Second"}) {
            pi << "        def Mesh \"" << name << "\" {\n";
            pi << R"usda(            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0,0,0), (1,0,0), (1,1,0)]
        }
)usda";
        }
        pi << "    }\n}\n";
    }
    opts.include_point_instancers = true;
    opts.pi_spatial_batch = false;
    UsdSceneSession regular_pi, shared_pi;
    const auto pi_import = regular_pi.load_usd_file(duplicates, opts);
    opts.share_identical_meshes = true;
    const auto pi_shared = shared_pi.load_usd_file(duplicates, opts);
    expect(pi_import.ok && pi_shared.ok && pi_import.stats.emitted_pi_instances == 4u &&
               pi_shared.stats.emitted_pi_instances == 4u &&
               regular_pi.snapshot().geometries.size() == 2u &&
               shared_pi.snapshot().geometries.size() == 1u,
           "sharing changed prototype count or placements");
    auto merged_opts = opts;
    merged_opts.merge_static_meshes = true;
    UsdSceneSession merged_pi;
    const auto merged = merged_pi.load_usd_file(duplicates, merged_opts);
    expect(merged.ok && merged.stats.emitted_pi_instances == 4u &&
               merged_pi.snapshot().geometries.size() == 1u,
           "world-space merging disabled identical prototype reuse");
    for (const auto &[id, placement] : regular_pi.snapshot().instances) {
        const auto &other = shared_pi.snapshot().instances.at(id);
        const auto &combined = merged_pi.snapshot().instances.at(id);
        expect(placement.transform.elements == other.transform.elements &&
                   placement.visibility_mask == other.visibility_mask &&
                   placement.transform.elements == combined.transform.elements &&
                   placement.visibility_mask == combined.visibility_mask,
               "prototype reuse changed transform or visibility");
    }

    // 3. Same positions and material, reversed index winding: bucket collision must not collapse.
    const auto distinct = dir / "different_winding.usda";
    {
        std::ifstream input{duplicates};
        std::string usd{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
        const auto index = usd.rfind("[0, 1, 2]");
        expect(index != std::string::npos, "missing prototype topology in fixture");
        usd.replace(index, 9u, "[0, 2, 1]");
        std::ofstream{distinct} << usd;
    }
    UsdSceneSession distinct_pi;
    const auto different = distinct_pi.load_usd_file(distinct, merged_opts);
    expect(different.ok && different.stats.emitted_pi_instances == 4u &&
               distinct_pi.snapshot().geometries.size() == 2u,
           "prototype reuse collapsed different winding topology");
    std::cout << "[PASS] share_identical_meshes\n";
}

void check_render_purposes(const std::filesystem::path &dir) {
    for (const bool authored : {false, true}) {
        const auto path = dir / (authored ? "selected.usda" : "purposes.usda");
        const auto receipt = dir / (authored ? "selected.json" : "purposes.json");
        {
            std::ofstream file(path);
            file << "#usda 1.0\n";
            if (authored) file << "( renderSettingsPrimPath = \"/Settings\" )\n";
            file << R"usda(
def RenderSettings "Settings" {
    uniform token[] includedPurposes = ["proxy", "render"]
}
class Mesh "Card" {
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0,1,2]
    point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
    uniform token subdivisionScheme = "none"
}
def Xform "Stage" {
    def Camera "Camera" {}
    def Mesh "Base" (inherits = </Card>) {}
    def Xform "ProxyParent" {
        uniform token purpose = "proxy"
        def Mesh "Inherited" (inherits = </Card>) {}
        def Mesh "Full" (inherits = </Card>) {
            uniform token purpose = "render"
        }
        def Mesh "Reset" (inherits = </Card>) {
            uniform token purpose = "default"
        }
    }
    def Xform "Guide" {
        uniform token purpose = "guide"
        def Mesh "Omit" (inherits = </Card>) {}
        def Mesh "Override" (inherits = </Card>) {
            uniform token purpose = "render"
        }
    }
    def PointInstancer "Copies" {
        uniform token purpose = "render"
        rel prototypes = [</Stage/Copies/Prototype>]
        int[] protoIndices = [0, 0]
        point3f[] positions = [(0,0,0), (2,0,0)]
        def Xform "Prototype" {
            def Mesh "Used" (inherits = </Card>) {}
            def Xform "Other" {
                uniform token purpose = "proxy"
                def Mesh "Low" (inherits = </Card>) {}
            }
        }
    }
    def PointInstancer "Hidden" {
        uniform token purpose = "guide"
        rel prototypes = [</Stage/Hidden/Shape>]
        int[] protoIndices = [0]
        point3f[] positions = [(5,5,0)]
        def Mesh "Shape" (inherits = </Card>) {
            uniform token purpose = "render"
        }
    }
}
)usda";
            expect(file.good(), "could not write geometry purpose fixture");
        }
        UsdLoadOptions opts;
        opts.include_point_instancers = true;
        opts.merge_static_meshes = false;
        opts.pi_spatial_batch = false;
        opts.reconcile_json_path = receipt.string();
        UsdSceneSession scene;
        const auto result = scene.load_usd_file(path, opts);
        expect(result.ok, "could not import render purposes");
        expect(scene.find_instance("/Stage/Base").has_value() == !authored &&
               scene.find_instance("/Stage/ProxyParent/Inherited").has_value() == authored &&
               scene.find_instance("/Stage/ProxyParent/Full").has_value() &&
               scene.find_instance("/Stage/ProxyParent/Reset").has_value() == !authored &&
               scene.find_instance("/Stage/Guide/Override").has_value() &&
               !scene.find_instance("/Stage/Guide/Omit") &&
               !scene.find_instance("/Stage/Hidden/Shape"),
               "inherited or overridden geometry purpose was ignored");
        expect(result.stats.emitted_pi_instances == 2u,
               "wrong number of selected point placements");
        std::string error;
        expect(verify_usd_reconciliation(path, receipt, opts, &error),
               "render purpose identity reconciliation failed: " + error);
    }
}

void check_basis_curve_domains(const std::filesystem::path &dir) {
    const auto path = dir / "default_basis.usda";
    constexpr auto source = R"usda(#usda 1.0
def Camera "Camera" {}
def BasisCurves "Fiber" {
    point3f[] points = [(0,0,0),(1,1,0),(2,1,0),(3,0,0),(4,1,0),(5,1,0),(6,0,0),
                        (0,1,1),(1,0,1),(2,0,1),(3,1,1)]
    int[] curveVertexCounts = [7,4]
    float[] widths = [1] (interpolation = "constant")
    float[] primvars:widths = [0.00001,0.08,0,0.04] (interpolation = "varying")
    int[] primvars:widths:indices = [2,1,0,3,2]
    texCoord2f[] primvars:st = [(1,1),(0,0),(.5,0)] (interpolation = "varying")
    int[] primvars:st:indices = [1,2,0,0,1]
    texCoord2f[] primvars:detail = [(0,0),(1,0),(2,0),(3,0),(4,0),(5,0),(6,0),
                                    (7,0),(8,0),(9,0),(10,0)] (interpolation = "vertex")
    normal3f[] primvars:normals = [(0,0,1),(0,1,0)] (interpolation = "varying")
    int[] primvars:normals:indices = [0,0,1,1,0]
}
)usda";
    std::ofstream{path} << source;
    const auto verify = [](const UsdSceneSession &session, const UsdLoadResult &r) {
        expect(r.ok && r.stats.emitted_curves == 2u && r.stats.emitted_curve_geometries == 1u &&
               session.snapshot().curve_geometries.size() == 1u, "Bezier curve import");
        const auto &g = session.snapshot().curve_geometries.begin()->second;
        expect(g.basis == CurveBasis::bezier_spans && g.shape == CurveShape::ribbon &&
               g.curve_first_key == std::vector<std::uint32_t>({0u, 8u}) &&
               g.keys.size() == 12u && g.orientation_normals.size() == 12u &&
               g.linear_normals && g.linear_radii, "Bezier varying topology");
        const auto &st = g.key_uv_layers.at("st");
        const auto &detail = g.key_uv_layers.at("detail");
        expect(st.interpolation == CurveKeyUvLayer::Interpolation::linear &&
               detail.interpolation == CurveKeyUvLayer::Interpolation::basis,
               "knot and vertex UV interpolation");
        constexpr float indices[]{1,0,3,2,4,3,6,5,8,7,10,9};
        for (std::size_t i = 0; i < g.keys.size(); ++i) {
            expect(detail.values.at(i).x == indices[i], "Bezier key UV order");
        }
        expect(g.keys[1].w == 0.f && g.keys[2].w == .04f && g.keys[5].w == .04f &&
               g.keys[6].w == .000005f && g.keys[9].w == .02f && g.keys[10].w == 0.f,
               "width precedence, shared knot, fine radius and zero tip");
        expect(st.values.at(2).x == .5f && st.values.at(5).x == .5f &&
               st.values.at(6).x == 1.f && st.values.at(9).x == 1.f &&
               st.values.at(10).x == 0.f && g.orientation_normals[5].z == 1.f &&
               g.orientation_normals[6].y == 1.f && g.orientation_normals[10].z == 1.f,
               "varying primvar cursor across spans and strands");
    };
    UsdSceneSession session;
    verify(session, session.load_usda_string(source));
    verify(session, session.load_usda_file(path));
    UsdLoadOptions options;
    options.include_curves = true;
    options.merge_static_meshes = false;
    options.reconcile_json_path = (dir / "default_basis.json").string();
    const auto full = session.load_usd_file(path, options);
    verify(session, full);
    expect(full.stats.logical_curves == 2, "Bezier source strand count");
    options.reconcile_json_path.clear();

    // A periodic span closes within its own strand. A second curve in the
    // same primitive detects both endpoint leakage and a drifting knot cursor.
    constexpr auto closed = R"usda(#usda 1.0
def Camera "Camera" {}
def BasisCurves "Loops" {
    uniform token wrap = "periodic"
    int[] curveVertexCounts = [6,3]
    point3f[] points = [(0,0,0),(1,1,0),(2,1,0),(3,0,0),(4,-1,0),(5,-1,0),
                        (6,1,1),(7,0,1),(8,0,1)]
    float[] widths = [0.02,0.04,0.06] (interpolation = "varying")
    texCoord2f[] primvars:st = [(0,0),(1,0),(.5,0)] (interpolation = "varying")
    int[] primvars:st:indices = [0,2,1]
    normal3f[] normals = [(0,0,1),(0,1,0),(0,0,1)] (interpolation = "varying")
}
)usda";
    const auto check_closed = [&](const UsdLoadResult &r) {
        expect(r.ok && r.stats.emitted_curves == 2u, "periodic Bezier strand count");
        const auto &g = session.snapshot().curve_geometries.begin()->second;
        expect(g.curve_first_key == std::vector<std::uint32_t>({0u, 8u}) &&
                   g.keys.size() == 12u, "periodic Bezier span count");
        constexpr float source_index[]{1,0,3,2,4,3,0,5,7,6,6,8};
        const auto &st = g.key_uv_layers.at("st").values;
        for (std::size_t i = 0; i < g.keys.size(); ++i) {
            expect(g.keys[i].x == source_index[i], "periodic Bezier controls");
        }
        expect(g.keys[6].w == .01f && g.keys[9].w == .03f && g.keys[10].w == .03f &&
                   st.at(1).x == 0.f && st.at(2).x == .5f && st.at(6).x == 0.f &&
                   st.at(9).x == 1.f && st.at(10).x == 1.f &&
                   g.orientation_normals.at(5).y == 1.f && g.orientation_normals.at(6).z == 1.f,
               "periodic varying closure");
    };
    std::ofstream{path} << closed;
    check_closed(session.load_usda_string(closed));
    check_closed(session.load_usda_file(path));
    check_closed(session.load_usd_file(path, options));

    // The minimum pinned strand has only two keys. A second strand
    // checks that phantom endpoints never consume the next source value.
    for (const auto *basis : {"bspline", "catmullRom"}) {
        std::string pinned = R"usda(#usda 1.0
def Camera "Camera" {}
def BasisCurves "Pinned" {
    uniform token type = "cubic"
    uniform token basis = "BASIS"
    uniform token wrap = "pinned"
    int[] curveVertexCounts = [2,3]
    point3f[] points = [(0,0,0),(1,1,.5),(10,0,0),(11,2,1),(14,1,2)]
    float[] widths = [.25,0,.5,.25,.125] (interpolation = "varying")
    texCoord2f[] primvars:st = [(0,0),(.5,0),(1,0)] (interpolation = "varying")
    int[] primvars:st:indices = [2,0,0,1,2]
    normal3f[] normals = [(0,1,0),(0,0,1),(1,0,0),(0,1,0),(0,0,1)] (interpolation = "vertex")
}
)usda";
        pinned.replace(pinned.find("BASIS"), 5u, basis);
        const auto check_pinned = [&](const UsdLoadResult &r) {
            expect(r.ok && r.stats.emitted_curves == 2u, "pinned cubic strand count");
            const auto &g = session.snapshot().curve_geometries.begin()->second;
            expect(g.curve_first_key == std::vector<std::uint32_t>({0u, 4u}) &&
                   g.keys.size() == 9u, "pinned strand topology");
            constexpr float x[]{-1, 0, 1, 2, 9, 10, 11, 14, 17};
            constexpr float radii[]{.125f, .125f, 0, 0, .25f, .25f, .125f, .0625f, .0625f};
            constexpr float u[]{1, 1, 0, 0, 0, 0, .5f, 1, 1};
            const auto &st = g.key_uv_layers.at("st").values;
            for (std::size_t i = 0u; i < g.keys.size(); ++i) {
                expect(g.keys[i].x == x[i] && g.keys[i].w == radii[i] && st.at(i).x == u[i],
                       "pinned endpoint position, radius or indexed knot");
            }
            expect(g.keys[0].y == -1.f && g.keys[0].z == -.5f &&
                   g.keys[8].y == 0.f && g.keys[8].z == 3.f &&
                   g.orientation_normals.at(3).z == 1.f && g.orientation_normals.at(4).x == 1.f,
                   "pinned endpoints crossed a strand or extrapolated a normal");
        };
        std::ofstream{path} << pinned;
        check_pinned(session.load_usda_string(pinned));
        check_pinned(session.load_usda_file(path));
        check_pinned(session.load_usd_file(path, options));
    }

    constexpr auto short_curve = R"usda(#usda 1.0
def Camera "Camera" {}
def BasisCurves "Mixed" {
    uniform token basis = "bspline"
    int[] curveVertexCounts = [3,4]
    point3f[] points = [(0,0,0),(1,1,0),(2,1,0),(3,0,0),(4,1,0),(5,1,0),(6,0,0)]
    float[] widths = [1,0.04,0] (interpolation = "varying")
    float2[] primvars:st = [(1,0),(0,0),(.5,0)] (interpolation = "varying")
}
)usda";
    std::ofstream{path} << short_curve;
    const auto check_short = [&](const UsdLoadResult &r) {
        expect(r.ok && r.stats.emitted_curves == 1u, "valid strand after a short entry");
        const auto &g = session.snapshot().curve_geometries.begin()->second;
        expect(g.keys.size() == 4u && g.keys[1].w == .02f && g.keys[2].w == 0.f &&
               g.shape == CurveShape::thick && g.key_uv_layers.at("st").values.at(2).x == .5f,
               "the short entry shifted varying widths or UVs");
    };
    check_short(session.load_usda_string(short_curve));
    check_short(session.load_usd_file(path, options));

    const auto malformed = [&](std::string_view old, std::string_view replacement) {
        std::string text{source};
        text.replace(text.find(old), old.size(), replacement);
        std::ofstream{path} << text;
        expect(!session.load_usda_string(text).ok, "invalid lightweight curve accepted");
        const auto r = session.load_usd_file(path, options);
        expect(r.stats.emitted_curves == 0 && r.stats.unsupported_curves == 2,
               "invalid full curve accepted");
    };
    malformed("[7,4]", "[5,6]");
    malformed("[2,1,0,3,2]", "[2,1,0,3]");
    malformed("[2,1,0,3,2]", "[2,1,0,3,9]");
    malformed("[0.00001,0.08", "[0.00001,-0.08");
    std::cout << "[PASS] default Bezier and curve interpolation domains\n";
}

void check_cubic_nurbs(const std::filesystem::path &dir) {
    const auto path = dir / "clamped.usda";
    const auto manifest = dir / "clamped.json";
    {
        std::ofstream file(path);
        file << R"usda(#usda 1.0
def Xform "Stage" {
    def Camera "Camera" {}
    def NurbsCurves "Strands" {
        int[] curveVertexCounts = [4, 5, 7]
        int[] order = [4, 4, 4]
        double[] knots = [0,0,0,0,1,1,1,1, 0,0,0,0,0.5,1,1,1,1, 2,2,2,2,3.6,4.4,5.2,6,6,6,6]
        double2[] ranges = [(0,1),(0,1),(2,6)]
        point3f[] points = [(0,1,0),(1,5,1),(2,1,2),(3,9,1),
                            (0,2,0),(1,7,1),(2,-5,1),(3,1,3),(4,3,0),
                            (0,2,1),(1,4,0),(2,-7,0),(3,5,1),(4,-1,0),(5,6,1),(6,4,0)]
        float[] widths = [0.00012] ( interpolation = "constant" )
        texCoord2f[] primvars:st = [(0,1),(1,5),(2,1),(3,9),
                                    (0,2),(1,7),(2,-5),(3,1),(4,3),
                                    (0,2),(1,4),(2,-7),(3,5),(4,-1),(5,6),(6,4)] (interpolation="vertex")
    }
}
)usda";
    }
    UsdSceneSession scene;
    UsdLoadOptions opt;
    opt.include_curves = true;
    opt.pi_spatial_batch = false;
    opt.merge_static_meshes = false;
    opt.reconcile_json_path = manifest.string();
    const auto result = scene.load_usd_file(path, opt);
    expect(result.ok && result.stats.logical_curves == 3u && result.stats.emitted_curves == 3u &&
           scene.snapshot().curve_geometries.size() == 1u, "clamped NURBS strand count");
    const auto &g = scene.snapshot().curve_geometries.begin()->second;
    expect(g.basis == CurveBasis::bspline_spans && g.keys.size() == 28 &&
           g.curve_first_key == std::vector<std::uint32_t>({0,4,12}), "ribbon topology");
    const auto &uv = g.key_uv_layers.at("st");
    expect(uv.values.size() == g.keys.size(), "NURBS UV control count mismatch");
    for (std::size_t i = 0; i < g.keys.size(); ++i) {
        expect(uv.values[i].x == g.keys[i].x && uv.values[i].y == g.keys[i].y,
               "NURBS vertex attributes do not follow knot insertion");
    }
    const std::vector<std::vector<double>> controls{{1,5,1,9},{2,7,-5,1,3},{2,4,-7,5,-1,6,4}};
    for (std::size_t c = 0; c < controls.size(); ++c) {
        const int spans = static_cast<int>(controls[c].size()) - 3;
        auto knot = [&](int j) {
            const double uneven[]{0., .4, .6, .8, 1.};
            const int i = std::clamp(j-3, 0, spans);
            return c == 2 ? uneven[i] : static_cast<double>(i) / spans;
        };
        for (int b = 0; b < spans; ++b) {
            const auto *k = g.keys.data() + g.curve_first_key[c] + b*4;
            for (int step = 0; step <= 16; ++step) {
                const auto t = step / 16.;
                const auto s = 1.-t;
                double v[4];
                for (int j = 0; j < 4; ++j) v[j] = controls[c][b+j];
                for (int r = 1; r <= 3; ++r) {
                    for (int j = 3; j >= r; --j) {
                        const auto lo = knot(b+j), hi = knot(b+j+4-r);
                        const auto u = knot(b+3) * (1.-t) + knot(b+4) * t;
                        const auto f = (u-lo)/(hi-lo);
                        v[j] = v[j-1]*(1.-f) + v[j]*f;
                    }
                }
                const auto y = (k[0].y*s*s*s + k[1].y*(4.-6*t*t+3*t*t*t) +
                                k[2].y*(4.-6*s*s+3*s*s*s) + k[3].y*t*t*t) / 6.;
                expect(std::abs(y-v[3]) < 1.e-6, "NURBS span or endpoint changed");
            }
        }
    }
    for (const auto &key : g.keys) expect(std::abs(key.w - .00006f) < 1.e-10f, "thin width changed");
    std::string error;
    const bool verified = verify_usd_reconciliation(path, manifest, opt, &error);
    expect(verified, "NURBS count mismatch: " + error);
    // Rational weights are not polynomial. Never silently sample them as a
    // non-rational curve just because their knots happen to be uniform.
    {
        std::ofstream file(dir / "rational.usda");
        file << R"usda(#usda 1.0
def Camera "Camera" {}
def NurbsCurves "Unsupported" {
    int[] curveVertexCounts = [4]
    int[] order = [4]
    double[] knots = [0,0,0,0,1,1,1,1]
    double[] pointWeights = [1,2,2,1]
    point3f[] points = [(0,0,0),(0,1,0),(1,1,0),(1,0,0)]
}
)usda";
    }
    opt.reconcile_json_path.clear();
    const auto rejected = scene.load_usd_file(dir / "rational.usda", opt);
    expect(rejected.stats.emitted_curves == 0 && rejected.stats.unsupported_curves == 1,
           "rational span silently converted to a polynomial");
}
#endif

} // namespace

int main(int argc, char **argv) {
    const std::string backend = argc > 1 ? argv[1] : "fallback";

    UsdSceneSession usd;
    const auto load_res = usd.load_usda_string(kTestUsdaScene);
    expect(load_res.ok, "load_usda_string failed");
    expect(usd.stage_space().up_axis == UsdUpAxis::y, "expected upAxis == Y");
    expect(std::abs(usd.stage_space().meters_per_unit - 0.5f) < 1.0e-5f,
           "expected metersPerUnit == 0.5");
    expect(usd.snapshot().curve_geometries.size() == 1u, "expected 1 BasisCurves geometry");
    const auto &accent = usd.snapshot().curve_geometries.begin()->second;
    expect(accent.basis == CurveBasis::bezier_spans && accent.shape == CurveShape::thick &&
               accent.keys.size() == 4u && accent.keys[1].w == .11f,
           "unoriented default USD cubic must be round");
    expect(usd.snapshot().instances.size() == 5u,
           "expected 5 instances (BackWall + GlassBlock + AccentStrand + 2 PointInstancer)");

    luisa::compute::Context context{argv[0]};
    auto device = context.create_device(backend);
    LuisaPathTracerOptions options;
    const auto execution = psycles::luisa_backend::detail::execution_policy(device);
    options.scheduler = execution.is_cpu()
                            ? LuisaPathScheduler::megakernel
                            : LuisaPathScheduler::wavefront_staged;
    options.wavefront_frame_capacity = 4096u;
    LuisaPathTracerBackend renderer{
        luisa::compute::Device{device.impl_shared()}, options};

    auto compiled = renderer.compile_scene(usd.snapshot());
    if (!compiled.ok() || compiled.scene == nullptr) {
        std::string msg = "initial USD compile_scene failed:";
        for (const auto &d : compiled.diagnostics) {
            msg += " [" + d.message + "]";
        }
        expect(false, msg);
    }
    expect(compiled.scene->blas_build_count() == 1u, "initial blas_build_count != 1");
    expect(compiled.scene->tlas_build_count() == 1u, "initial tlas_build_count != 1");

    RenderSettings settings{
        .full_extent = {.width = 32u, .height = 32u},
        .seed = 23u,
        .pixel_filter = PixelFilter::box,
        .filter_width = 1.0f,
        .passes = {PassRequest{
            .kind = PassKind::combined,
            .name = "Combined",
            .channels = 4u}}};
    settings.integrator.spectrum.kind = SpectrumKind::xyz3;

    auto session = renderer.create_session(*compiled.scene, settings);
    expect(session != nullptr, "create_session failed");
    expect(session->executor_build_count() == 1u,
           "initial executor_build_count != 1");

    const auto frame0 = render_frame(*session, settings);
    expect(mean_lum(frame0) > 0.03, "initial USD render unexpectedly dark");

    // 1. Prim transform delta -> TLAS update only.
    const auto up1 = usd.update_prim_transform(
        "/World/GlassBlock",
        make_translation_mat4({0.75f, 0.25f, 1.2f}),
        compiled.scene.get());
    expect(up1.committed && up1.compiled_result && up1.compiled_result->updated &&
               !up1.compiled_result->blas_rebuilt && up1.compiled_result->tlas_rebuilt,
           "update_prim_transform must update TLAS only");
    expect(compiled.scene->blas_build_count() == 1u, "blas rebuilt on transform delta");
    expect(compiled.scene->tlas_build_count() == 2u, "tlas_build_count != 2");
    session->reset(settings);
    expect(session->executor_build_count() == 1u,
           "executor rebuilt on transform delta");
    const auto frame1 = render_frame(*session, settings);
    expect(mean_abs_diff(frame0, frame1) > 1.0e-3,
           "transform delta did not change USD render");

    // 2. Analytic RectLight delta -> lights only, zero accel/executor rebuilds.
    const auto up2 = usd.update_light(
        "/World/KeyRect", {1.0f, 0.95f, 0.88f}, 240.0f, 0.0f, compiled.scene.get());
    expect(up2.committed && up2.compiled_result && up2.compiled_result->updated &&
               up2.compiled_result->lights_rebuilt &&
               !up2.compiled_result->blas_rebuilt && !up2.compiled_result->tlas_rebuilt,
           "update_light must update lights in place");
    expect(compiled.scene->blas_build_count() == 1u, "blas rebuilt on light delta");
    expect(compiled.scene->tlas_build_count() == 2u, "tlas rebuilt on light delta");
    session->reset(settings);
    expect(session->executor_build_count() == 1u,
           "executor rebuilt on light delta");
    const auto frame2 = render_frame(*session, settings);
    expect(mean_lum(frame2) > mean_lum(frame1) * 1.25,
           "boosted RectLight did not increase radiance");

    // 3. Camera delta -> zero accel/executor rebuilds.
    const auto up3 = usd.update_camera(
        "/World/MainCam",
        make_translation_mat4({0.7f, 0.3f, 5.4f}),
        35.0f,
        compiled.scene.get());
    expect(up3.committed && up3.compiled_result && up3.compiled_result->updated &&
               !up3.compiled_result->blas_rebuilt && !up3.compiled_result->tlas_rebuilt,
           "update_camera must not rebuild accels");
    expect(compiled.scene->blas_build_count() == 1u, "blas rebuilt on camera delta");
    expect(compiled.scene->tlas_build_count() == 2u, "tlas rebuilt on camera delta");
    session->reset(settings);
    expect(session->executor_build_count() == 1u,
           "executor rebuilt on camera delta");
    const auto frame3 = render_frame(*session, settings);
    expect(mean_abs_diff(frame2, frame3) > 1.0e-3,
           "camera delta did not change USD render");

    // 4. Pixel parity against a fresh compile of the updated USD snapshot.
    auto fresh_compiled = renderer.compile_scene(usd.snapshot());
    expect(fresh_compiled.ok() && fresh_compiled.scene != nullptr,
           "fresh compile_scene failed");
    auto fresh_session = renderer.create_session(*fresh_compiled.scene, settings);
    expect(fresh_session != nullptr, "fresh create_session failed");
    const auto frame_fresh = render_frame(*fresh_session, settings);
    const double parity_diff = mean_abs_diff(frame3, frame_fresh);
    expect(parity_diff < 1.0e-4,
           "incremental USD delta render diverged from fresh compile (diff=" +
               std::to_string(parity_diff) + ")");

    std::cout << "[PASS] frontend_usd (" << backend
              << "): lum0=" << mean_lum(frame0)
              << " lum2=" << mean_lum(frame2)
              << " parity_diff=" << parity_diff << "\n";

#ifdef PSYCLES_HAS_OPENUSD
    {
        namespace fs = std::filesystem;
        const fs::path tmp_dir =
            fs::temp_directory_path() / ("psycles_openusd_test_" + backend);
        fs::create_directories(tmp_dir);
        test_usd_compound_lens(tmp_dir);
        test_ptex_face_primvars(tmp_dir);

        const fs::path apple_double = tmp_dir / "._ignored.usda";
        {
            std::ofstream ofs(apple_double);
            ofs << "#usda 1.0\n";
        }
        UsdSceneSession rejected_session;
        expect(!rejected_session.load_usd_file(apple_double).ok,
               "AppleDouble ._* file must be ignored/rejected");

        const fs::path sub_path = tmp_dir / "materials_sub.usda";
        {
            std::ofstream ofs(sub_path);
            ofs << R"(#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 0.0254
)
class "_class_BaseMaterial"
{
}
def Material "BaseMat" (
    prepend inherits = </_class_BaseMaterial>
)
{
    color3f inputs:baseColor = (0.2, 0.7, 0.25)
    float inputs:roughness = 0.4
    float inputs:specularTint = 0
    token outputs:ri:surface.connect = </BaseMat/Bsdf.outputs:bxdf_out>

    def Shader "Bsdf"
    {
        uniform token info:id = "PxrDisneyBsdf"
        color3f inputs:baseColor.connect = </BaseMat/CC.outputs:resultRGB>
        float inputs:roughness.connect = </BaseMat.inputs:roughness>
        float inputs:specularTint.connect = </BaseMat.inputs:specularTint>
        token outputs:bxdf_out
    }
    def Shader "CC"
    {
        uniform token info:id = "PxrColorCorrect"
        normal3f inputs:gamma = (0.45454547, 0.45454547, 0.45454547)
        color3f inputs:inputRGB.connect = </BaseMat.inputs:baseColor>
        color3f outputs:resultRGB
    }
}
class Xform "ProtoModel"
{
    def Mesh "UnitQuad" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 3, 2, 1]
        point3f[] points = [(-20, 0, -20), (20, 0, -20), (20, 0, 20), (-20, 0, 20)]
        int primvars:ptexFaceOffset = 10
        rel material:binding = </BaseMat>
    }
}
)";
        }

        const fs::path sky_ppm = tmp_dir / "sky_env.ppm";
        {
            std::ofstream ofs(sky_ppm, std::ios::binary);
            ofs << "P6\n4 2\n255\n";
            for (int y = 0; y < 2; ++y) {
                for (int x = 0; x < 4; ++x) {
                    const std::uint8_t r = y == 0 ? 110u : 40u;
                    const std::uint8_t g = y == 0 ? 140u : 35u;
                    const std::uint8_t b = y == 0 ? 210u : 30u;
                    ofs.put(static_cast<char>(r))
                       .put(static_cast<char>(g))
                       .put(static_cast<char>(b));
                }
            }
        }

#if defined(PSYCLES_WITH_OPENIMAGEIO)
        {
            const auto path = tmp_dir / "unlimited_image.usda";
            const std::string stage = R"usda(#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Xform "Root" {
    def Camera "Cam" {
        float focalLength = 45
        float horizontalAperture = 36
        float verticalAperture = 24
        double3 xformOp:translate = (0, 0, 5)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Material "M" {
        token outputs:surface.connect = </Root/M/Emission.outputs:surface>
        def Shader "Emission" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0,0,0)
            color3f inputs:emissiveColor.connect = </Root/M/File.outputs:rgb>
            float inputs:roughness = 1
            token outputs:surface
        }
        def Shader "File" {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @./sky_env.ppm@
            token inputs:sourceColorSpace = "raw"
            float2 inputs:st.connect = </Root/M/Coords.outputs:result>
            float3 outputs:rgb
        }
        def Shader "Coords" {
            uniform token info:id = "UsdPrimvarReader_float2"
            token inputs:varname = "st"
            float2 outputs:result
        }
    }
    def Mesh "Plane" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    ) {
        point3f[] points = [(-2.5,-1.6666666,0),(2.5,-1.6666666,0),(2.5,1.6666666,0),(-2.5,1.6666666,0)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0,1,2,3]
        uniform token subdivisionScheme = "none"
        texCoord2f[] primvars:st = [(0,0),(1,0),(1,1),(0,1)] (interpolation = "vertex")
        rel material:binding = </Root/M>
    }
}
)usda";
            std::ofstream{path} << stage;
            UsdLoadOptions options;
            options.texture_limit = 0u;
            UsdSceneSession session;
            const auto result = session.load_usd_file(path, options);
            expect(result.ok, "failed to load unlimited-resolution UsdUVTexture");
            const auto &images = session.database().snapshot().images;
            expect(images.size() == 1u, "expected one image for UsdUVTexture");
            const auto &image = images.begin()->second;
            expect(!image.load_failed && image.width == 4u && image.height == 2u &&
                       !image.source_path.empty() && image.encoded_data.empty(),
                   "expected a file-backed source with original dimensions");
            std::cout << "[PASS] unlimited_usd_texture_source\n";

            {
                // A non-black base feeds the importance table. The stored
                // tail has distinct values that cannot be regenerated.
                const psycles::tests::NativeExrFixture env{true, true};
                const auto entry = tmp_dir / "unlimited_dome.usda";
                std::ofstream{entry} << "#usda 1.0\ndef Camera \"Eye\" {}\n"
                    << "def DomeLight \"Sky\" {\n    asset inputs:texture:file = @"
                    << env.path.generic_string() << "@\n}\n";
                UsdSceneSession dome;
                expect(dome.load_usd_file(entry, options).ok, "failed to import the tiled EXR dome");
                const auto &snap = dome.snapshot();
                expect(snap.world_shader && snap.environment && snap.images.size() == 1u,
                       "dome must retain both shading and light sampling data");
                const auto &tex = snap.images.begin()->second;
                expect(tex.width == 64 && tex.height == 64 && tex.encoded_data.empty() &&
                           std::filesystem::equivalent(tex.source_path, env.path),
                       "computing the dome distribution flattened the radiance texture");
                const auto &pixels = snap.environment->pixels;
                expect(!pixels.empty() && std::any_of(pixels.begin(), pixels.end(),
                           [](const auto &c) { return c.z > 0.f; }),
                       "dome importance table has no radiance");
                std::cout << "[PASS] unlimited_dome_source_and_importance\n";
            }

            // Force in-memory HDR transcoding, even with the same input
            // container and no wall-clock delay between two imports.
            {
                std::ofstream out(tmp_dir / "input.pfm", std::ios::binary);
                out << "PF\n4 2\n-1.0\n";
                const std::array<float, 24u> pixels{0.25f, 0.5f, 2.0f};
                out.write(reinterpret_cast<const char *>(pixels.data()), sizeof(pixels));
            }
            const auto hdr = tmp_dir / "generated_hdr.usda";
            auto source = stage;
            source.replace(source.find("sky_env.ppm"), std::string_view{"sky_env.ppm"}.size(),
                           "input.pfm");
            std::ofstream{hdr} << source;
            options.texture_limit = 2u;
            UsdSceneSession converted;
            expect(converted.load_usd_file(hdr, options).ok, "failed to import HDR texture");
            const auto &generated = converted.database().snapshot().images;
            expect(generated.size() == 1u, "expected one transcoded image");
            const auto &page = generated.begin()->second;
            expect(page.width == 2u && page.height == 1u && page.source_format == "exr" &&
                       !page.encoded_data.empty(), "expected a resized in-memory EXR");
            const std::string_view bytes{
                reinterpret_cast<const char *>(page.encoded_data.data()), page.encoded_data.size()};
            expect(bytes.find(std::string_view{"capDate\0string\0", 15u}) == std::string_view::npos,
                   "generated EXR capture time invalidates the persistent VT key");
            std::cout << "[PASS] stable_generated_exr_source\n";
        }
#endif

        check_stage_selection(tmp_dir);
        check_default_mesh_uv(tmp_dir);
        check_share_identical_meshes(tmp_dir);
        check_render_purposes(tmp_dir);
        check_cylinder_light(tmp_dir);
        check_basis_curve_domains(tmp_dir);
        check_cubic_nurbs(tmp_dir);
    check_sampled_import(tmp_dir);
    check_generated_cage_normals(tmp_dir);
    check_light_link_membership(tmp_dir);
        check_dome_visibility(tmp_dir);
        check_orthographic_units(tmp_dir);
        check_dome_basis(tmp_dir);
        check_nodegraph_lux_and_dof(tmp_dir);
        check_strict_and_pre_subdiv(tmp_dir);
        check_authored_uniform_iterations(tmp_dir);
        check_pi_two_tier_dedup_and_lod(tmp_dir);
        check_camera_visibility_and_ptex_cli(tmp_dir, argv[0]);
        check_usd_same_scene_animation(tmp_dir, device, backend);
        check_materialx_surface_context(tmp_dir);
        check_mdl_and_mtlx_ingestion(tmp_dir, &device);
        check_banked_svm_geometry_buffers(tmp_dir, device);
        check_omniverse_ray_visibility_primvars(tmp_dir, device);
        check_mdl_overloaded_subid_and_unmerged_st(tmp_dir, &device);
        check_usd_lux_area_normalization(tmp_dir);

        const fs::path main_path = tmp_dir / "stage.usda";
        {
            std::ofstream ofs(main_path);
            ofs << R"(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 0.0254
    subLayers = [@./materials_sub.usda@]
)
def Xform "World"
{
    def Xform "cam"
    {
        def Camera "mainCam"
        {
            float2 clippingRange = (1, 10000)
            float focalLength = 35
            float horizontalAperture = 36
            float verticalAperture = 18
            matrix4d xformOp:transform:lookat = ( (1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1) )
            matrix4d xformOp:transform:transform = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 200, 0, 1) )
            uniform token[] xformOpOrder = ["xformOp:transform:transform", "xformOp:transform:lookat"]
        }
    }
    def DomeLight "sky_dome_env_llc"
    {
        color3f inputs:color = (0.4, 0.55, 0.8)
        float inputs:intensity = 1.0
        asset inputs:texture:file = @./sky_env.ppm@
        float3 xformOp:rotateXYZ = (0, 25, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
        int primvars:ri:attributes:visibility:camera = 0
    }
    def DomeLight "sky_dome_cam_llc"
    {
        color3f inputs:color = (0.15, 0.25, 0.5)
        float inputs:intensity = 1.0
        int primvars:ri:attributes:visibility:camera = 1
    }
    def RectLight "keyRect"
    {
        color3f inputs:color = (1, 0.95, 0.85)
        float inputs:intensity = 15
        float inputs:width = 40
        float inputs:height = 40
        int primvars:ri:attributes:visibility:camera = 0
        double3 xformOp:translate = (0, 120, 0)
        float3 xformOp:rotateXYZ = (-90, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
    }
    def Xform "InstA" (
        instanceable = true
        prepend references = </ProtoModel>
    )
    {
        double3 xformOp:translate = (-45, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Xform "InstB" (
        instanceable = true
        prepend references = </ProtoModel>
    )
    {
        double3 xformOp:translate = (45, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Mesh "LeftHandedFloor" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        uniform token orientation = "leftHanded"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-120, -2, -120), (-120, -2, 120), (120, -2, 120), (120, -2, -120)]
        int primvars:ptexFaceOffset = 10
        color3f primvars:baseColor = (0.75, 0.3, 0.2)
        rel material:binding = </BaseMat>
    }
    def Xform "PrunedInactive" (
        active = false
    )
    {
        def Mesh "HiddenTri"
        {
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 50, 0), (10, 50, 0), (0, 50, 10)]
        }
    }
}
)";
        }

        UsdSceneSession openusd;
        const UsdLoadOptions lopts{.merge_static_meshes = false, .camera_name = "mainCam"};
        const auto res = openusd.load_usd_file(main_path, lopts);
        expect(res.ok, "OpenUSD stage load failed");
        const auto &snap = openusd.snapshot();

        expect(res.stats.logical_meshes == 3u,
               "expected 3 active meshes (2 proxies + 1 leftHanded floor), got " +
                   std::to_string(res.stats.logical_meshes));
        expect(snap.geometries.size() == 2u,
               "instanceable prototype geometry should deduplicate to 1 + 1 = 2 geometries");
        expect(snap.instances.size() == 3u,
               "expected 3 instances across proxies and floor");
        expect(snap.materials.size() >= 4u,
               "expected distinct material for primvars:baseColor override plus dual world");

        const auto floor_iid = openusd.find_instance("/World/LeftHandedFloor");
        expect(floor_iid.has_value(), "missing LeftHandedFloor instance");
        const auto &floor_geom =
            snap.geometries.at(snap.instances.at(*floor_iid).geometry);
        expect(floor_geom.triangles.size() == 2u, "quad should split into 2 tris");
        // leftHanded swaps k and k+1: (0,2,1) and (0,3,2), ptex data (10<<1)|0=20, (10<<1)|1=21.
        expect(floor_geom.triangles[0] == std::array<std::uint32_t, 3u>{0u, 2u, 1u} &&
                   floor_geom.triangles[1] == std::array<std::uint32_t, 3u>{0u, 3u, 2u},
               "leftHanded winding reversal incorrect");
        expect(floor_geom.triangle_ptex_face_data ==
                   std::vector<std::uint32_t>{20u, 21u},
               "ptexFaceOffset packing incorrect");

        const auto rect_lid = openusd.find_light("/World/keyRect");
        expect(rect_lid.has_value(), "missing keyRect");
        const auto &rect_light = snap.lights.at(*rect_lid);
        expect((rect_light.visibility_mask & visibility_bit(RayVisibility::camera)) == 0u,
               "RectLight visibility:camera=0 was not cleared");
        expect(!rect_light.normalize, "RectLight normalize should default false");

        expect(snap.world_shader.has_value(), "missing dual DomeLight world_shader");
        expect(snap.environment.has_value() && !snap.environment->pixels.empty(),
               "expected SetEnvironment preview for textured DomeLight");
        const auto &world_mat = snap.materials.at(*snap.world_shader);
        bool has_lp = false, has_mc = false, has_env_rot = false;
        constexpr float kPiTest = 3.14159265358979323846f;
        for (const auto &n : world_mat.shader.nodes()) {
            if (n.type == psycles::compiler::node_type::light_path) has_lp = true;
            if (n.type == psycles::compiler::node_type::mix_closure) has_mc = true;
            if (n.type == psycles::compiler::node_type::mapping &&
                n.label == "Env_EnvMapping") {
                const auto rit = n.inputs.find("Rotation");
                expect(rit != n.inputs.end() && rit->second.value.has_value(),
                       "Env_EnvMapping missing Rotation input");
                const auto *rot = std::get_if<psycles::Vec3f>(&rit->second.value->value);
                expect(rot != nullptr, "Env_EnvMapping Rotation not Vec3f");
                expect(std::abs(rot->x) < 1.0e-4f && std::abs(rot->y) < 1.0e-4f,
                       "DomeLight Y-up -> Z-up tilt leaked into EnvMapping Rotation");
                const float exp_z = 65.0f * (kPiTest / 180.0f);
                expect(std::abs(rot->z - exp_z) < 1.0e-3f,
                       "DomeLight Y=25 deg azimuth expected +65 deg Z rotation");
                has_env_rot = true;
            }
        }
        expect(has_lp && has_mc, "dual DomeLight did not build light_path + mix_closure world");
        expect(has_env_rot, "Env_EnvMapping rotation node missing from dual world");

        const auto cid = openusd.find_camera("/World/cam/mainCam");
        expect(cid.has_value(), "missing /World/cam/mainCam");
        expect(std::abs(snap.cameras.at(*cid).near_clip - 0.0254f) < 1.0e-4f,
               "camera clippingRange was not scaled by metersPerUnit");

        // Verify --element filtering preserves /World/cam/* cameras while filtering geometry.
        {
            UsdSceneSession elem_usd;
            const UsdLoadOptions eopts{
                .merge_static_meshes = false,
                .camera_name = "mainCam",
                .element_filter = "LeftHandedFloor"};
            const auto eres = elem_usd.load_usd_file(main_path, eopts);
            expect(eres.ok, "OpenUSD --element filter load failed");
            expect(eres.stats.emitted_cameras == 1u &&
                       eres.stats.logical_meshes == 1u &&
                       elem_usd.snapshot().active_camera.has_value(),
                   "--element filter must preserve /cam/* cameras while isolating geometry");
            expect(elem_usd.find_camera("/World/cam/mainCam").has_value(),
                   "element-filtered stage missing /World/cam/mainCam");
        }

        auto compiled = renderer.compile_scene(snap);
        expect(compiled.ok() && compiled.scene != nullptr, "OpenUSD stage compile failed");
        auto sess = renderer.create_session(*compiled.scene, settings);
        expect(sess != nullptr, "OpenUSD session failed");
        const auto open_frame = render_frame(*sess, settings);
        expect(mean_lum(open_frame) > 0.01, "OpenUSD stage rendered black");

        // Verify merge_static_meshes = true preserves shared prototype geometry without material_overrides.
        {
            UsdSceneSession merged_usd;
            const UsdLoadOptions mopts{.merge_static_meshes = true, .camera_name = "mainCam"};
            const auto mres = merged_usd.load_usd_file(main_path, mopts);
            expect(mres.ok, "OpenUSD merge_static_meshes=true load failed");
            const auto &msnap = merged_usd.snapshot();
            expect(mres.stats.logical_meshes == 3u,
                   "merged OpenUSD expected 3 logical meshes");
            expect(msnap.geometries.size() == 2u,
                   "merged OpenUSD expected 2 geometries (1 shared prototype + 1 merged floor)");
            expect(msnap.instances.size() == 3u,
                   "merged OpenUSD expected 3 instances");
            expect(merged_usd.find_instance("/World/InstA").has_value() &&
                       merged_usd.find_instance("/World/InstB").has_value(),
                   "merged OpenUSD missing InstA/InstB instance IDs");
            auto mcompiled = renderer.compile_scene(msnap);
            expect(mcompiled.ok() && mcompiled.scene != nullptr,
                   "merged OpenUSD stage compile failed");
            auto msess = renderer.create_session(*mcompiled.scene, settings);
            expect(msess != nullptr, "merged OpenUSD session failed");
            const auto merged_frame = render_frame(*msess, settings);
            expect(mean_lum(merged_frame) > 0.01, "merged OpenUSD rendered black");
        }

        // Test A: Shading normals (indexed faceVarying primvars:normals) + hard cube edges under
        // non-uniform mirror transform scale = (-2, 1, 0.5) (det < 0), both merged and unmerged.
        {
            const fs::path norm_usda = tmp_dir / "normals_mirror_test.usda";
            {
                std::ofstream nf(norm_usda);
                nf << R"usda(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1.0
)

def Xform "World"
{
    def DomeLight "Env"
    {
        color3f inputs:color = (0.5, 0.5, 0.5)
        float inputs:intensity = 1.0
    }

    def Camera "MainCam"
    {
        float focalLength = 35.0
        float horizontalAperture = 36.0
        float verticalAperture = 36.0
        float2 clippingRange = (0.1, 100.0)
        double3 xformOp:translate = (0, 0, 5.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Mesh "SmoothIndexedGrid"
    {
        uniform token subdivisionScheme = "none"
        double3 xformOp:translate = (-1.0, 0, 0)
        float3 xformOp:scale = (-2.0, 1.0, 0.5)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [
            (-0.35, -0.35, 0.0), (0.35, -0.35, 0.0), (0.35, 0.35, 0.0), (-0.35, 0.35, 0.0)
        ]
        normal3f[] primvars:normals = [
            (0.4, 0.4, 1.0), (-0.4, -0.4, 1.0), (-0.4, 0.4, 1.0), (0.4, -0.4, 1.0)
        ] (
            interpolation = "faceVarying"
        )
        int[] primvars:normals:indices = [1, 3, 0, 2]
    }

    def Mesh "HardMirroredCube"
    {
        uniform token subdivisionScheme = "none"
        double3 xformOp:translate = (1.0, 0, 0)
        float3 xformOp:scale = (-2.0, 1.0, 0.5)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [
            0, 3, 2, 1,
            4, 5, 6, 7,
            0, 1, 5, 4,
            1, 2, 6, 5,
            2, 3, 7, 6,
            3, 0, 4, 7
        ]
        point3f[] points = [
            (-0.35, -0.35, -0.35), (0.35, -0.35, -0.35), (0.35, 0.35, -0.35), (-0.35, 0.35, -0.35),
            (-0.35, -0.35,  0.35), (0.35, -0.35,  0.35), (0.35, 0.35,  0.35), (-0.35, 0.35,  0.35)
        ]
        normal3f[] primvars:normals = [
            (0, 0, -1), (0, 0, -1), (0, 0, -1), (0, 0, -1),
            (0, 0,  1), (0, 0,  1), (0, 0,  1), (0, 0,  1),
            (0, -1, 0), (0, -1, 0), (0, -1, 0), (0, -1, 0),
            (1,  0, 0), (1,  0, 0), (1,  0, 0), (1,  0, 0),
            (0,  1, 0), (0,  1, 0), (0,  1, 0), (0,  1, 0),
            (-1, 0, 0), (-1, 0, 0), (-1, 0, 0), (-1, 0, 0)
        ] (
            interpolation = "faceVarying"
        )
    }
}
)usda";
            }

            for (const bool merge_flag : {false, true}) {
                UsdSceneSession nusd;
                UsdLoadOptions nopts;
                nopts.merge_static_meshes = merge_flag;
                nopts.camera_name = "MainCam";
                nopts.subdiv_level = 0;
                const auto nres = nusd.load_usd_file(norm_usda, nopts);
                expect(nres.ok, "normals_mirror_test load failed");
                auto ncompiled = renderer.compile_scene(nusd.snapshot());
                expect(ncompiled.ok() && ncompiled.scene != nullptr,
                       "normals_mirror_test compile failed");
                RenderSettings nset{
                    .full_extent = {.width = 64u, .height = 64u},
                    .seed = 11u,
                    .pixel_filter = PixelFilter::box,
                    .filter_width = 1.0f,
                    .passes = {
                        PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u},
                        PassRequest{.kind = PassKind::normal, .name = "Normal", .channels = 3u},
                        PassRequest{.kind = PassKind::geometric_normal, .name = "GeometricNormal", .channels = 3u}}};
                auto nsess = renderer.create_session(*ncompiled.scene, nset);
                expect(nsess != nullptr, "normals_mirror_test session failed");
                psycles::io::MemoryOutputSink nsink;
                expect(nsess->render_samples(
                           SampleRange{.first = 0u, .count = 16u, .offset = 0u, .total = 16u},
                           nsink),
                       "normals_mirror_test render failed");
                const auto *nrm_p = nsink.find(PassKind::normal);
                const auto *gnrm_p = nsink.find(PassKind::geometric_normal);
                expect(nrm_p != nullptr && gnrm_p != nullptr,
                       "normals_mirror_test missing Normal/GeometricNormal passes");
                double smooth_diff_sum = 0.0;
                std::size_t smooth_hits = 0u;
                double left_nx_sum = 0.0, right_nx_sum = 0.0;
                std::size_t left_hits = 0u, right_hits = 0u;
                double cube_diff_max = 0.0;
                std::size_t cube_hits = 0u;
                for (std::uint32_t y = 29u; y <= 34u; ++y) {
                    for (std::uint32_t x = 13u; x <= 26u; ++x) {
                        const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 3u;
                        const float gx = gnrm_p->pixels[idx + 0u];
                        const float gy = gnrm_p->pixels[idx + 1u];
                        const float gz = gnrm_p->pixels[idx + 2u];
                        const float nx = nrm_p->pixels[idx + 0u];
                        const float ny = nrm_p->pixels[idx + 1u];
                        const float nz = nrm_p->pixels[idx + 2u];
                        expect(std::isfinite(gx) && std::isfinite(nx), "nonfinite normal pixel");
                        const float g2 = gx * gx + gy * gy + gz * gz;
                        const float n2 = nx * nx + ny * ny + nz * nz;
                        expect(g2 > 0.9f && n2 > 0.9f, "smooth grid interior missed geometry");
                        expect(gy < -0.95f && (nx * gx + ny * gy + nz * gz) > 0.5f,
                               "smooth grid outward/winding normal inconsistent with camera");
                        const double dn = std::sqrt(
                            (nx - gx) * (nx - gx) + (ny - gy) * (ny - gy) + (nz - gz) * (nz - gz));
                        smooth_diff_sum += dn;
                        ++smooth_hits;
                        if (x <= 18u) { left_nx_sum += nx; ++left_hits; }
                        if (x >= 21u) { right_nx_sum += nx; ++right_hits; }
                    }
                    for (std::uint32_t x = 38u; x <= 49u; ++x) {
                        const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 3u;
                        const float gx = gnrm_p->pixels[idx + 0u];
                        const float gy = gnrm_p->pixels[idx + 1u];
                        const float gz = gnrm_p->pixels[idx + 2u];
                        const float nx = nrm_p->pixels[idx + 0u];
                        const float ny = nrm_p->pixels[idx + 1u];
                        const float nz = nrm_p->pixels[idx + 2u];
                        const float g2 = gx * gx + gy * gy + gz * gz;
                        const float n2 = nx * nx + ny * ny + nz * nz;
                        expect(g2 > 0.9f && n2 > 0.9f, "hard cube interior missed geometry");
                        expect(gy < -0.95f && ny < -0.95f,
                               "hard cube outward normal flipped under negative scale");
                        const double dn = std::sqrt(
                            (nx - gx) * (nx - gx) + (ny - gy) * (ny - gy) + (nz - gz) * (nz - gz));
                        cube_diff_max = std::max(cube_diff_max, dn);
                        ++cube_hits;
                    }
                }
                expect(smooth_hits >= 40u && cube_hits >= 40u, "insufficient interior test hits");
                expect(smooth_diff_sum / static_cast<double>(smooth_hits) > 0.05,
                       "indexed smooth shading normals did not diverge from Ng");
                // Under scale.x = -2, left side has x_local > 0 -> M^{-T} gives negative Nx; right side positive Nx.
                expect(left_hits > 0u && right_hits > 0u &&
                           (left_nx_sum / static_cast<double>(left_hits)) < -0.04 &&
                           (right_nx_sum / static_cast<double>(right_hits)) > 0.04,
                       "smooth shading normals failed (M^-1)^T inverse-transpose mirror check");
                expect(cube_diff_max < 1.0e-3,
                       "hard-edged cube did not preserve flat N == Ng");
            }
        }

        // Test B: Catmull-Clark subdiv level=2 with creases + Ptex face/UV + scheme=none isolation.
        {
            const fs::path cc_usda = tmp_dir / "catmull_clark_test.usda";
            {
                std::ofstream cf(cc_usda);
                cf << R"usda(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1.0
)

def Xform "World"
{
    def DomeLight "Env"
    {
        color3f inputs:color = (0.5, 0.5, 0.5)
        float inputs:intensity = 1.0
    }

    def Camera "MainCam"
    {
        float focalLength = 35.0
        float horizontalAperture = 36.0
        float verticalAperture = 36.0
        float2 clippingRange = (0.1, 100.0)
        double3 xformOp:translate = (0, 0, 5.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Mesh "SmoothCreasedCube"
    {
        uniform token subdivisionScheme = "catmullClark"
        uniform token interpolateBoundary = "edgeAndCorner"
        double3 xformOp:translate = (-0.9, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [
            0, 3, 2, 1,
            4, 5, 6, 7,
            0, 1, 5, 4,
            1, 2, 6, 5,
            2, 3, 7, 6,
            3, 0, 4, 7
        ]
        int[] creaseIndices = [0, 3, 2, 1, 0]
        int[] creaseLengths = [5]
        float[] creaseSharpnesses = [10.0]
        point3f[] points = [
            (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
            (-0.5, -0.5,  0.5), (0.5, -0.5,  0.5), (0.5, 0.5,  0.5), (-0.5, 0.5,  0.5)
        ]
    }

    def Mesh "NoneCube"
    {
        uniform token subdivisionScheme = "none"
        double3 xformOp:translate = (0.9, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [
            0, 3, 2, 1,
            4, 5, 6, 7,
            0, 1, 5, 4,
            1, 2, 6, 5,
            2, 3, 7, 6,
            3, 0, 4, 7
        ]
        point3f[] points = [
            (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
            (-0.5, -0.5,  0.5), (0.5, -0.5,  0.5), (0.5, 0.5,  0.5), (-0.5, 0.5,  0.5)
        ]
    }
}
)usda";
            }
            UsdSceneSession cc_usd;
            UsdLoadOptions cc_opts;
            cc_opts.merge_static_meshes = false;
            cc_opts.camera_name = "MainCam";
            cc_opts.subdiv_level = 2;
            const auto cc_res = cc_usd.load_usd_file(cc_usda, cc_opts);
            expect(cc_res.ok, "catmull_clark_test load failed");
            const auto &cc_snap = cc_usd.snapshot();

            const auto none_iid = cc_usd.find_instance("/World/NoneCube");
            const auto cc_iid = cc_usd.find_instance("/World/SmoothCreasedCube");
            expect(none_iid.has_value() && cc_iid.has_value(), "missing Test B instances");
            const auto &none_mesh = cc_snap.geometries.at(cc_snap.instances.at(*none_iid).geometry);
            const auto &cc_mesh = cc_snap.geometries.at(cc_snap.instances.at(*cc_iid).geometry);

            expect(none_mesh.triangles.size() == 12u, "NoneCube must remain 12 tris");
            expect(cc_mesh.triangles.size() == 192u, "SmoothCreasedCube level=2 expected 192 tris");
            expect(cc_mesh.normals.values.size() == 192u * 3u, "SmoothCreasedCube missing corner normals");
            expect(cc_mesh.triangle_ptex_face_id.size() == 192u, "missing triangle_ptex_face_id");
            expect(cc_mesh.ptex_uv.values.size() == 192u * 3u, "missing ptex_uv corners");

            std::array<std::uint32_t, 6u> per_face_tris{};
            std::array<psycles::Vec2f, 6u> min_uv{
                psycles::Vec2f{2.f, 2.f}, psycles::Vec2f{2.f, 2.f}, psycles::Vec2f{2.f, 2.f},
                psycles::Vec2f{2.f, 2.f}, psycles::Vec2f{2.f, 2.f}, psycles::Vec2f{2.f, 2.f}};
            std::array<psycles::Vec2f, 6u> max_uv{
                psycles::Vec2f{-1.f, -1.f}, psycles::Vec2f{-1.f, -1.f}, psycles::Vec2f{-1.f, -1.f},
                psycles::Vec2f{-1.f, -1.f}, psycles::Vec2f{-1.f, -1.f}, psycles::Vec2f{-1.f, -1.f}};
            std::size_t creased_back_flat = 0u;
            std::size_t uncreased_front_smooth = 0u;
            for (std::size_t ti = 0u; ti < 192u; ++ti) {
                const std::uint32_t pid = cc_mesh.triangle_ptex_face_id[ti];
                expect(pid < 6u, "unexpected ptex face id >= 6");
                ++per_face_tris[pid];
                for (std::size_t k = 0u; k < 3u; ++k) {
                    const psycles::Vec2f uv = cc_mesh.ptex_uv.values[ti * 3u + k];
                    expect(uv.x >= -1e-5f && uv.x <= 1.0f + 1e-5f &&
                               uv.y >= -1e-5f && uv.y <= 1.0f + 1e-5f,
                           "ptex_uv out of [0,1]^2");
                    min_uv[pid].x = std::min(min_uv[pid].x, uv.x);
                    min_uv[pid].y = std::min(min_uv[pid].y, uv.y);
                    max_uv[pid].x = std::max(max_uv[pid].x, uv.x);
                    max_uv[pid].y = std::max(max_uv[pid].y, uv.y);
                }
                if (pid == 0u) {
                    expect(cc_mesh.triangle_smooth[ti] == 0u,
                           "creased back face (pid=0) should preserve flat normals across crease");
                    ++creased_back_flat;
                } else if (pid == 1u) {
                    if (cc_mesh.triangle_smooth[ti] == 1u) {
                        ++uncreased_front_smooth;
                    }
                }
            }
            for (std::size_t f = 0u; f < 6u; ++f) {
                expect(per_face_tris[f] == 32u, "expected 32 tris per subdivided quad face");
                expect(std::abs(min_uv[f].x) < 1e-5f && std::abs(min_uv[f].y) < 1e-5f &&
                           std::abs(max_uv[f].x - 1.0f) < 1e-5f && std::abs(max_uv[f].y - 1.0f) < 1e-5f,
                       "subdivided Ptex UV bounds did not cover [0,1]^2");
            }
            expect(creased_back_flat == 32u && uncreased_front_smooth == 32u,
                   "creased face flatness vs uncreased face smoothness mismatch");

            auto cc_compiled = renderer.compile_scene(cc_snap);
            expect(cc_compiled.ok() && cc_compiled.scene != nullptr,
                   "catmull_clark_test compile failed");
            RenderSettings cc_rset{
                .full_extent = {.width = 64u, .height = 64u},
                .seed = 17u,
                .pixel_filter = PixelFilter::box,
                .filter_width = 1.0f,
                .passes = {
                    PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u},
                    PassRequest{.kind = PassKind::normal, .name = "Normal", .channels = 3u},
                    PassRequest{.kind = PassKind::geometric_normal, .name = "GeometricNormal", .channels = 3u}}};
            auto cc_sess = renderer.create_session(*cc_compiled.scene, cc_rset);
            expect(cc_sess != nullptr, "catmull_clark_test session failed");
            psycles::io::MemoryOutputSink cc_sink;
            expect(cc_sess->render_samples(
                       SampleRange{.first = 0u, .count = 16u, .offset = 0u, .total = 16u},
                       cc_sink),
                   "catmull_clark_test render failed");
            const auto *cc_n = cc_sink.find(PassKind::normal);
            const auto *cc_g = cc_sink.find(PassKind::geometric_normal);
            expect(cc_n != nullptr && cc_g != nullptr,
                   "catmull_clark_test missing normal passes");
            double cc_diff_sum = 0.0;
            std::size_t cc_hits = 0u;
            double none_diff_max = 0.0;
            std::size_t none_hits = 0u;
            for (std::uint32_t y = 26u; y <= 38u; ++y) {
                for (std::uint32_t x = 16u; x <= 26u; ++x) {
                    const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 3u;
                    const float gx = cc_g->pixels[idx + 0u];
                    const float gy = cc_g->pixels[idx + 1u];
                    const float gz = cc_g->pixels[idx + 2u];
                    if (gx * gx + gy * gy + gz * gz > 0.5f) {
                        const float nx = cc_n->pixels[idx + 0u];
                        const float ny = cc_n->pixels[idx + 1u];
                        const float nz = cc_n->pixels[idx + 2u];
                        cc_diff_sum += std::sqrt(
                            (nx - gx) * (nx - gx) + (ny - gy) * (ny - gy) + (nz - gz) * (nz - gz));
                        ++cc_hits;
                    }
                }
                for (std::uint32_t x = 38u; x <= 48u; ++x) {
                    const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 3u;
                    const float gx = cc_g->pixels[idx + 0u];
                    const float gy = cc_g->pixels[idx + 1u];
                    const float gz = cc_g->pixels[idx + 2u];
                    if (gx * gx + gy * gy + gz * gz > 0.5f) {
                        const float nx = cc_n->pixels[idx + 0u];
                        const float ny = cc_n->pixels[idx + 1u];
                        const float nz = cc_n->pixels[idx + 2u];
                        none_diff_max = std::max(
                            none_diff_max,
                            std::sqrt(static_cast<double>(
                                (nx - gx) * (nx - gx) + (ny - gy) * (ny - gy) + (nz - gz) * (nz - gz))));
                        ++none_hits;
                    }
                }
            }
            expect(cc_hits >= 40u && none_hits >= 40u, "insufficient Test B cube hits");
            expect(cc_diff_sum / static_cast<double>(cc_hits) > 0.05,
                   "Catmull-Clark SmoothCreasedCube front face did not produce smooth limit normals");
            expect(none_diff_max < 1.0e-3, "NoneCube unexpectedly smoothed normals");
        }

        // F4 Test C: OpenUSD PointInstancer (quath, invisibleIds, 2-mesh Xform prototype,
        // nested PI) + cubic bspline nonperiodic BasisCurves + TLAS limit enforcement.
        {
            const fs::path pi_usda = tmp_dir / "pi_curves_foliage_test.usda";
            {
                std::ofstream pf(pi_usda);
                pf << R"usda(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1.0
)

def Xform "World"
{
    def Scope "Looks"
    {
        def Material "MatRed"
        {
            token outputs:surface.connect = </World/Looks/MatRed/Surf.outputs:surface>
            def Shader "Surf"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.85, 0.15, 0.1)
                float inputs:roughness = 0.5
                token outputs:surface
            }
        }
        def Material "MatBlue"
        {
            token outputs:surface.connect = </World/Looks/MatBlue/Surf.outputs:surface>
            def Shader "Surf"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.1, 0.25, 0.9)
                float inputs:roughness = 0.5
                token outputs:surface
            }
        }
        def Material "MatGreen"
        {
            token outputs:surface.connect = </World/Looks/MatGreen/Surf.outputs:surface>
            def Shader "Surf"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.15, 0.75, 0.2)
                float inputs:roughness = 0.6
                token outputs:surface
            }
        }
    }

    def Camera "MainCam"
    {
        float focalLength = 35.0
        float horizontalAperture = 36.0
        float verticalAperture = 36.0
        float2 clippingRange = (0.1, 200.0)
        double3 xformOp:translate = (0, 0, 12.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def DomeLight "Env"
    {
        color3f inputs:color = (0.45, 0.5, 0.55)
        float inputs:intensity = 1.0
    }

    def PointInstancer "MainPI"
    {
        rel prototypes = [
            </World/MainPI/Prototypes/TwoMeshProto>,
            </World/MainPI/Prototypes/NestedParentProto>
        ]
        int[] protoIndices = [0, 1, 0, 0]
        int64[] invisibleIds = [2]
        point3f[] positions = [
            (1.0, 2.0, 3.0),
            (-2.0, 0.0, 1.0),
            (99.0, 99.0, 99.0),
            (0.0, 0.5, -1.0)
        ]
        # index 0: +90 deg around +Y (w=0.7071, x=0, y=0.7071, z=0) -> +X maps to (0,0,-1) USD = (0,+1,0) core
        quath[] orientations = [
            (0.70710678, 0, 0.70710678, 0),
            (1, 0, 0, 0),
            (1, 0, 0, 0),
            (1, 0, 0, 0)
        ]

        def Scope "Prototypes"
        {
            def Xform "TwoMeshProto"
            {
                def Mesh "PartA" (
                    prepend apiSchemas = ["MaterialBindingAPI"]
                )
                {
                    rel material:binding = </World/Looks/MatRed>
                    point3f[] points = [(0, 0, 0), (0.6, 0, 0), (0, 0.6, 0)]
                    int[] faceVertexCounts = [3]
                    int[] faceVertexIndices = [0, 1, 2]
                }
                def Mesh "PartB" (
                    prepend apiSchemas = ["MaterialBindingAPI"]
                )
                {
                    rel material:binding = </World/Looks/MatBlue>
                    double3 xformOp:translate = (0.7, 0, 0)
                    uniform token[] xformOpOrder = ["xformOp:translate"]
                    point3f[] points = [(0, 0, 0), (0.6, 0, 0), (0, 0.6, 0)]
                    int[] faceVertexCounts = [3]
                    int[] faceVertexIndices = [0, 1, 2]
                }
            }

            def Xform "NestedParentProto"
            {
                def Mesh "Trunk" (
                    prepend apiSchemas = ["MaterialBindingAPI"]
                )
                {
                    rel material:binding = </World/Looks/MatRed>
                    point3f[] points = [(-0.2, 0, 0), (0.2, 0, 0), (0, 1.2, 0)]
                    int[] faceVertexCounts = [3]
                    int[] faceVertexIndices = [0, 1, 2]
                }
                def PointInstancer "LeafPI"
                {
                    rel prototypes = [</World/MainPI/Prototypes/NestedParentProto/LeafPI/Protos/Leaf>]
                    int[] protoIndices = [0, 0]
                    point3f[] positions = [(-0.3, 1.0, 0.0), (0.3, 1.0, 0.0)]
                    def Scope "Protos"
                    {
                        def Mesh "Leaf" (
                            prepend apiSchemas = ["MaterialBindingAPI"]
                        )
                        {
                            rel material:binding = </World/Looks/MatGreen>
                            point3f[] points = [(0, 0, 0), (0.3, 0, 0), (0, 0.3, 0)]
                            int[] faceVertexCounts = [3]
                            int[] faceVertexIndices = [0, 1, 2]
                        }
                    }
                }
            }
        }
    }

    def BasisCurves "TestStrand" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        rel material:binding = </World/Looks/MatGreen>
        uniform token type = "cubic"
        uniform token basis = "bspline"
        uniform token wrap = "nonperiodic"
        int[] curveVertexCounts = [6]
        point3f[] points = [
            (-1.5, -1.0, 0.0), (-0.9, -0.5, 0.0), (-0.3, 0.2, 0.0),
            (0.3, 0.2, 0.0), (0.9, -0.5, 0.0), (1.5, -1.0, 0.0)
        ]
        float[] widths = [0.2, 0.3, 0.4, 0.4, 0.000002, 0] (
            interpolation = "vertex"
        )
        texCoord2f[] primvars:st = [(0,0), (1.25,0.75), (2.5,0.25)] (
            interpolation = "vertex"
        )
        int[] primvars:st:indices = [2, 0, 1, 1, 0, 2]
        texCoord2f[] primvars:knots = [(1,0), (2,0), (3,0), (4,0)] (
            interpolation = "varying"
        )
        texCoord2f[] primvars:root = [(0.125,0.5)] (interpolation = "uniform")
        texCoord2f primvars:base = (2.5,1.5) (interpolation = "constant")
        texCoord2f[] primvars:padded = [
            (0,0), (1,0), (2,0), (3,0), (4,0), (5,0),
            (0,0), (0,0), (0,0), (0,0), (0,0), (0,0)
        ] (interpolation = "vertex")
        texCoord2f[] primvars:invalid = [
            (0,0), (1,0), (2,0), (3,0), (4,0), (5,0),
            (0,0), (0,0), (0,0), (0,0), (0,0), (1,0)
        ] (interpolation = "vertex")
    }
}
)usda";
            }

            // 1. Default flags (PI and curves off): 0 curves, 0 PI instances, existing counts skipped.
            {
                UsdSceneSession off_usd;
                const UsdLoadOptions opts_off{.merge_static_meshes = false, .camera_name = "MainCam"};
                const auto res_off = off_usd.load_usd_file(pi_usda, opts_off);
                expect(res_off.ok, "Test C flags-off load failed");
                const auto &soff = off_usd.snapshot();
                expect(soff.curve_geometries.empty() && soff.geometries.empty() && soff.instances.empty(),
                       "Test C flags-off must not emit PI or BasisCurves");
                expect(res_off.stats.skipped_point_instancers == 1u &&
                           res_off.stats.skipped_curves == 1u &&
                           res_off.stats.emitted_pi_instances == 0u &&
                           res_off.stats.emitted_curves == 0u,
                       "Test C flags-off stats mismatch");
            }

            // 2. Include PointInstancers and BasisCurves:
            // Arithmetic:
            // - BasisCurves "TestStrand": 1 curve geometry, 1 instance.
            // - MainPI has 4 raw indices [0, 1, 0, 0] and invisibleIds=[2] -> 3 unmasked outer instances:
            //   - index 0 -> TwoMeshProto (2 child meshes merged into 1 2-slot geometry) -> 1 instance
            //   - index 1 -> NestedParentProto (1 Trunk mesh + LeafPI with 2 Leaf instances) -> 1 + 2 = 3 instances
            //   - index 3 -> TwoMeshProto -> 1 instance
            // - Total PI instances = 1 + 3 + 1 = 5; total instances = 1 + 5 = 6.
            // - Unique geometries = TestStrand(1) + TwoMeshProto(1) + Trunk(1) + Leaf(1) = 4.
            {
                UsdSceneSession on_usd;
                const UsdLoadOptions opts_on{
                    .include_point_instancers = true,
                    .include_curves = true,
                    .merge_static_meshes = false,
                    .camera_name = "MainCam",
                    .pi_spatial_batch = false};
                const auto res_on = on_usd.load_usd_file(pi_usda, opts_on);
                expect(res_on.ok, "Test C flags-on load failed");
                const auto &son = on_usd.snapshot();

                expect(res_on.stats.emitted_pi_instances == 5u &&
                           res_on.stats.emitted_curves == 1u &&
                           res_on.stats.emitted_curve_geometries == 1u &&
                           res_on.stats.emitted_geometries == 4u &&
                           son.curve_geometries.size() == 1u &&
                           son.geometries.size() == 3u &&
                           son.instances.size() == 6u,
                       "Test C counts mismatch: got instances=" + std::to_string(son.instances.size()) +
                           " pi=" + std::to_string(res_on.stats.emitted_pi_instances) +
                           " geoms=" + std::to_string(son.geometries.size()));

                const auto &cgeom = son.curve_geometries.begin()->second;
                expect(cgeom.basis == CurveBasis::bspline && cgeom.keys.size() == 6u,
                       "Test C BasisCurves basis/key count mismatch");
                expect(std::abs(cgeom.keys[0].w - 0.1f) < 1.0e-4f &&
                           std::abs(cgeom.keys[2].w - 0.2f) < 1.0e-4f &&
                           std::abs(cgeom.keys[4].w - 1.0e-6f) < 1.0e-12f &&
                           cgeom.keys[5].w == 0.0f,
                       "Test C BasisCurves width/2 radius mismatch");
                const auto &st = cgeom.key_uv_layers.at("st");
                expect(cgeom.default_uv_layer == "st" &&
                           st.interpolation == CurveKeyUvLayer::Interpolation::basis &&
                           st.values.size() == 6u && st.values[0].x == 2.5f &&
                           st.values[1].x == 0.0f && st.values[2].y == 0.75f,
                       "Test C indexed vertex UVs lost basis, order or UDIM address");
                const auto &knots = cgeom.key_uv_layers.at("knots");
                expect(knots.interpolation == CurveKeyUvLayer::Interpolation::linear &&
                           knots.values.size() == 6u && knots.values[0].x == 1.0f &&
                           knots.values[1].x == 1.0f && knots.values[4].x == 4.0f &&
                           knots.values[5].x == 4.0f &&
                           cgeom.uv_layers.at("root")[0].x == 0.125f &&
                           cgeom.uv_layers.at("base")[0].y == 1.5f,
                       "Test C varying, uniform or constant curve UVs changed domain");
                expect(cgeom.key_uv_layers.at("padded").values.size() == 6u &&
                           cgeom.key_uv_layers.at("padded").values.back().x == 5.0f &&
                           !cgeom.key_uv_layers.contains("invalid"),
                       "Test C accept only zero-padded excess vertex blocks");
                const auto reported = [&](std::string_view text) {
                    return std::any_of(res_on.diagnostics.begin(), res_on.diagnostics.end(),
                                       [text](const auto &d) {
                                           return d.find(text) != std::string::npos;
                                       });
                };
                expect(reported("extra zero values ignored") &&
                           reported("primvars:invalid has 12 UVs, expected 6"),
                       "Test C nonconforming curve UVs require diagnostics");

                bool found_two_slot_merged = false;
                GeometryId two_mesh_gid{};
                std::string diag_msg;
                for (const auto &[gid, mg] : son.geometries) {
                    diag_msg += " [gid=" + std::to_string(gid.value) +
                                " slots=" + std::to_string(mg.material_slots.size()) +
                                " tris=" + std::to_string(mg.triangles.size()) + "]";
                    if (mg.material_slots.size() == 2u && mg.triangles.size() == 2u) {
                        found_two_slot_merged = true;
                        two_mesh_gid = gid;
                    }
                }
                for (const auto &d : res_on.diagnostics) {
                    diag_msg += " | diag: " + d;
                }
                expect(found_two_slot_merged,
                       "Test C 2-mesh Xform prototype did not merge into 1 2-slot geometry:" +
                           diag_msg);

                bool found_masked_99 = false;
                bool found_rot_inst0 = false;
                for (const auto &[iid, inst] : son.instances) {
                    static_cast<void>(iid);
                    const float tx = inst.transform.elements[12u];
                    const float ty = inst.transform.elements[13u];
                    const float tz = inst.transform.elements[14u];
                    if (std::abs(tx - 99.0f) < 0.5f &&
                        std::abs(ty + 99.0f) < 0.5f &&
                        std::abs(tz - 99.0f) < 0.5f) {
                        found_masked_99 = true;
                    }
                    // Core Y-up->Z-up of (1, 2, 3) is (x, -z, y) = (1, -3, 2), and +Y 90deg sends +X to (0, 1, 0) in core.
                    if (inst.geometry == two_mesh_gid &&
                        std::abs(tx - 1.0f) < 5.0e-3f &&
                        std::abs(ty + 3.0f) < 5.0e-3f &&
                        std::abs(tz - 2.0f) < 5.0e-3f) {
                        const float ax = inst.transform.elements[0u];
                        const float ay = inst.transform.elements[1u];
                        const float az = inst.transform.elements[2u];
                        expect(std::abs(ax) < 5.0e-3f &&
                                   std::abs(ay - 1.0f) < 5.0e-3f &&
                                   std::abs(az) < 5.0e-3f,
                               "Test C quath rotation axis mismatch: got=(" +
                                   std::to_string(ax) + "," + std::to_string(ay) + "," +
                                   std::to_string(az) + ")");
                        found_rot_inst0 = true;
                    }
                }
                expect(!found_masked_99, "Test C invisibleIds=[2] was not masked");
                expect(found_rot_inst0, "Test C translated/rotated instance 0 missing");

                auto ccomp = renderer.compile_scene(son);
                expect(ccomp.ok() && ccomp.scene != nullptr, "Test C compile failed");
                RenderSettings crset{
                    .full_extent = {.width = 32u, .height = 32u},
                    .seed = 42u,
                    .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
                auto csess = renderer.create_session(*ccomp.scene, crset);
                expect(csess != nullptr, "Test C create_session failed");
                const auto cframe = render_frame(*csess, crset, 4u);
                expect(mean_lum(cframe) > 1.0e-4, "Test C render output unexpectedly black");
            }

            // 3. Hard TLAS limit enforcement:
            {
                UsdSceneSession lim_usd;
                const UsdLoadOptions opts_lim{
                    .include_point_instancers = true,
                    .include_curves = true,
                    .camera_name = "MainCam",
                    .pi_spatial_batch = false,
                    .tlas_instance_limit = 3u};
                const auto res_lim = lim_usd.load_usd_file(pi_usda, opts_lim);
                expect(!res_lim.ok && !res_lim.diagnostics.empty(),
                       "Test C tlas_instance_limit=3 should fail");
                bool has_lim_msg = false;
                for (const auto &d : res_lim.diagnostics) {
                    if (d.find("TLAS instance limit exceeded: 6 > 3") != std::string::npos) {
                        has_lim_msg = true;
                    }
                }
                expect(has_lim_msg, "Test C missing expected TLAS limit diagnostic");
            }
        }

        // Test D: Nested PointInstancer prototype baking (68 instances -> 4 instances + render parity).
        {
            const fs::path nested_usda = tmp_dir / "test_pi_nested_bake.usda";
            {
                std::ofstream out(nested_usda);
                out << "#usda 1.0\n"
                       "(\n"
                       "    defaultPrim = \"World\"\n"
                       "    metersPerUnit = 1.0\n"
                       "    upAxis = \"Y\"\n"
                       ")\n"
                       "def Xform \"World\"\n"
                       "{\n"
                       "    def Scope \"Looks\"\n"
                       "    {\n"
                       "        def Material \"MatWood\"\n"
                       "        {\n"
                       "            token outputs:surface.connect = </World/Looks/MatWood/PBR.outputs:surface>\n"
                       "            def Shader \"PBR\"\n"
                       "            {\n"
                       "                uniform token info:id = \"UsdPreviewSurface\"\n"
                       "                color3f inputs:diffuseColor = (0.45, 0.22, 0.10)\n"
                       "                float inputs:roughness = 0.7\n"
                       "                token outputs:surface\n"
                       "            }\n"
                       "        }\n"
                       "        def Material \"MatLeaf\"\n"
                       "        {\n"
                       "            token outputs:surface.connect = </World/Looks/MatLeaf/PBR.outputs:surface>\n"
                       "            def Shader \"PBR\"\n"
                       "            {\n"
                       "                uniform token info:id = \"UsdPreviewSurface\"\n"
                       "                color3f inputs:diffuseColor = (0.12, 0.72, 0.20)\n"
                       "                float inputs:roughness = 0.5\n"
                       "                token outputs:surface\n"
                       "            }\n"
                       "        }\n"
                       "    }\n"
                       "    def Camera \"MainCam\"\n"
                       "    {\n"
                       "        float focalLength = 24.0\n"
                       "        float horizontalAperture = 24.0\n"
                       "        float2 clippingRange = (0.1, 100.0)\n"
                       "        double3 xformOp:translate = (0, 0, 10.0)\n"
                       "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n"
                       "    }\n"
                       "    def DomeLight \"Env\"\n"
                       "    {\n"
                       "        color3f inputs:color = (0.6, 0.65, 0.7)\n"
                       "        float inputs:intensity = 1.0\n"
                       "    }\n"
                       "    def PointInstancer \"OuterTrees\"\n"
                       "    {\n"
                       "        rel prototypes = [</World/OuterTrees/Protos/TreeProto>]\n"
                       "        int[] protoIndices = [0, 0, 0, 0]\n"
                       "        point3f[] positions = [(-2.0, -1.2, 0.0), (2.0, -1.2, 0.0), (-2.0, 1.2, 0.0), (2.0, 1.2, 0.0)]\n"
                       "        def Scope \"Protos\"\n"
                       "        {\n"
                       "            def Xform \"TreeProto\"\n"
                       "            {\n"
                       "                def Mesh \"Trunk\" (prepend apiSchemas = [\"MaterialBindingAPI\"])\n"
                       "                {\n"
                       "                    rel material:binding = </World/Looks/MatWood>\n"
                       "                    point3f[] points = [(-0.2, -0.6, 0), (0.2, -0.6, 0), (0.2, 0.6, 0), (-0.2, 0.6, 0)]\n"
                       "                    int[] faceVertexCounts = [4]\n"
                       "                    int[] faceVertexIndices = [0, 1, 2, 3]\n"
                       "                }\n"
                       "                def PointInstancer \"BranchLeaves\"\n"
                       "                {\n"
                       "                    rel prototypes = [</World/OuterTrees/Protos/TreeProto/BranchLeaves/LeafProtos/Leaf>]\n"
                       "                    int[] protoIndices = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]\n"
                       "                    int64[] invisibleIds = [16]\n"
                       "                    point3f[] positions = [\n"
                       "                        (-0.8, 0.5, 0.0), (-0.4, 0.5, 0.1), (0.0, 0.5, -0.1), (0.4, 0.5, 0.0),\n"
                       "                        (-0.8, 0.8, 0.1), (-0.4, 0.8, 0.0), (0.0, 0.8, 0.1), (0.4, 0.8, -0.1),\n"
                       "                        (-0.6, 1.1, -0.1), (-0.2, 1.1, 0.1), (0.2, 1.1, 0.0), (0.6, 1.1, 0.1),\n"
                       "                        (-0.5, 1.3, 0.0), (-0.1, 1.3, 0.1), (0.3, 1.3, -0.1), (0.7, 1.3, 0.0),\n"
                       "                        (50.0, 50.0, 0.0)\n"
                       "                    ]\n"
                       "                    def Scope \"LeafProtos\"\n"
                       "                    {\n"
                       "                        def Mesh \"Leaf\" (prepend apiSchemas = [\"MaterialBindingAPI\"])\n"
                       "                        {\n"
                       "                            rel material:binding = </World/Looks/MatLeaf>\n"
                       "                            point3f[] points = [(0, 0, 0), (0.35, 0, 0), (0.35, 0.35, 0), (0, 0.35, 0)]\n"
                       "                            int[] faceVertexCounts = [4]\n"
                       "                            int[] faceVertexIndices = [0, 1, 2, 3]\n"
                       "                        }\n"
                       "                    }\n"
                       "                }\n"
                       "            }\n"
                       "        }\n"
                       "    }\n"
                       "}\n";
            }

            auto eval_nested = [&](bool bake_enabled, std::uint64_t expected_instances) -> double {
                UsdSceneSession usd;
                const UsdLoadOptions lopts{
                    .include_point_instancers = true,
                    .camera_name = "MainCam",
                    .pi_spatial_batch = bake_enabled};
                const auto lres = usd.load_usd_file(nested_usda, lopts);
                expect(lres.ok,
                       "Test D load failed (" + std::string(bake_enabled ? "baked" : "unbaked") + ")");
                expect(lres.stats.emitted_instances == expected_instances,
                       "Test D emitted_instances mismatch: expected=" +
                           std::to_string(expected_instances) + " got=" +
                           std::to_string(lres.stats.emitted_instances));
                const auto &scn = usd.snapshot();
                expect(scn.instances.size() == expected_instances,
                       "Test D snapshot instance count mismatch");
                auto comp = renderer.compile_scene(scn);
                expect(comp.ok() && comp.scene != nullptr, "Test D compile failed");
                RenderSettings rset{
                    .full_extent = {.width = 64u, .height = 64u},
                    .seed = 42u,
                    .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
                auto sess = renderer.create_session(*comp.scene, rset);
                expect(sess != nullptr, "Test D create_session failed");
                const auto fr = render_frame(*sess, rset, 8u);
                return mean_lum(fr);
            };
            const double lum_unbaked = eval_nested(false, 68ull);
            const double lum_baked = eval_nested(true, 4ull);
            expect(lum_unbaked > 0.05 && std::abs(lum_baked - lum_unbaked) < 1.0e-4,
                   "Test D baked vs unbaked lum mismatch: unbaked=" +
                       std::to_string(lum_unbaked) + " baked=" + std::to_string(lum_baked));
        }

        // Test E: Spatial patch batching + negative-scale mirrored winding parity (300 instances -> <=4 patches).
        {
            const fs::path batch_usda = tmp_dir / "test_pi_spatial_batch.usda";
            {
                std::ofstream out(batch_usda);
                out << "#usda 1.0\n"
                       "(\n"
                       "    defaultPrim = \"World\"\n"
                       "    metersPerUnit = 1.0\n"
                       "    upAxis = \"Y\"\n"
                       ")\n"
                       "def Xform \"World\"\n"
                       "{\n"
                       "    def Scope \"Looks\"\n"
                       "    {\n"
                       "        def Material \"MatBlade\"\n"
                       "        {\n"
                       "            token outputs:surface.connect = </World/Looks/MatBlade/PBR.outputs:surface>\n"
                       "            def Shader \"PBR\"\n"
                       "            {\n"
                       "                uniform token info:id = \"UsdPreviewSurface\"\n"
                       "                color3f inputs:diffuseColor = (0.20, 0.72, 0.28)\n"
                       "                float inputs:roughness = 0.55\n"
                       "                token outputs:surface\n"
                       "            }\n"
                       "        }\n"
                       "    }\n"
                       "    def Camera \"MainCam\"\n"
                       "    {\n"
                       "        float focalLength = 24.0\n"
                       "        float horizontalAperture = 24.0\n"
                       "        float2 clippingRange = (0.1, 100.0)\n"
                       "        double3 xformOp:translate = (0, 0, 12.0)\n"
                       "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n"
                       "    }\n"
                       "    def DomeLight \"Env\"\n"
                       "    {\n"
                       "        color3f inputs:color = (0.55, 0.60, 0.65)\n"
                       "        float inputs:intensity = 1.0\n"
                       "    }\n"
                       "    def PointInstancer \"GrassPI\"\n"
                       "    {\n"
                       "        rel prototypes = [</World/GrassPI/Protos/Blade>]\n";
                out << "        int[] protoIndices = [";
                for (int k = 0; k < 300; ++k) {
                    out << (k > 0 ? ", " : "") << "0";
                }
                out << "]\n        point3f[] positions = [";
                for (int r = 0; r < 15; ++r) {
                    for (int c = 0; c < 20; ++c) {
                        const int k = r * 20 + c;
                        const double px = -4.2 + 0.44 * static_cast<double>(c);
                        const double py = -3.0 + 0.42 * static_cast<double>(r);
                        out << (k > 0 ? ", " : "") << "(" << px << ", " << py << ", 0.0)";
                    }
                }
                out << "]\n        float3[] scales = [";
                for (int k = 0; k < 300; ++k) {
                    const double sx = (k % 2 == 0) ? -1.0 : 1.0;
                    out << (k > 0 ? ", " : "") << "(" << sx << ", 1.0, 1.0)";
                }
                out << "]\n"
                       "        def Scope \"Protos\"\n"
                       "        {\n"
                       "            def Mesh \"Blade\" (prepend apiSchemas = [\"MaterialBindingAPI\"])\n"
                       "            {\n"
                       "                rel material:binding = </World/Looks/MatBlade>\n"
                       "                point3f[] points = [(-0.15, -0.15, 0), (0.15, -0.15, 0), (0.15, 0.15, 0), (-0.15, 0.15, 0)]\n"
                       "                normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)] (interpolation = \"vertex\")\n"
                       "                int[] faceVertexCounts = [4]\n"
                       "                int[] faceVertexIndices = [0, 1, 2, 3]\n"
                       "            }\n"
                       "        }\n"
                       "    }\n"
                       "}\n";
            }

            auto eval_batch = [&](bool batch_enabled) -> std::pair<std::uint64_t, double> {
                UsdSceneSession usd;
                const UsdLoadOptions lopts{
                    .include_point_instancers = true,
                    .camera_name = "MainCam",
                    .pi_spatial_batch = batch_enabled,
                    .pi_patch_target_tris = 180u};
                const auto lres = usd.load_usd_file(batch_usda, lopts);
                expect(lres.ok,
                       "Test E load failed (" + std::string(batch_enabled ? "batched" : "unbatched") + ")");
                const auto &scn = usd.snapshot();
                auto comp = renderer.compile_scene(scn);
                expect(comp.ok() && comp.scene != nullptr, "Test E compile failed");
                RenderSettings rset{
                    .full_extent = {.width = 64u, .height = 64u},
                    .seed = 17u,
                    .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
                auto sess = renderer.create_session(*comp.scene, rset);
                expect(sess != nullptr, "Test E create_session failed");
                const auto fr = render_frame(*sess, rset, 8u);
                return {lres.stats.emitted_instances, mean_lum(fr)};
            };
            const auto [inst_unbatched, lum_unbatched] = eval_batch(false);
            const auto [inst_batched, lum_batched] = eval_batch(true);
            expect(inst_unbatched == 300ull,
                   "Test E expected 300 unbatched instances, got=" + std::to_string(inst_unbatched));
            expect(inst_batched >= 1ull && inst_batched <= 4ull,
                   "Test E expected <=4 spatial patches, got=" + std::to_string(inst_batched));
            expect(lum_unbatched > 0.05 && std::abs(lum_batched - lum_unbatched) < 1.0e-4,
                   "Test E batched vs unbatched lum mismatch: unbatched=" +
                       std::to_string(lum_unbatched) + " batched=" + std::to_string(lum_batched));
        }

        // Test F: Heterogeneous 3D dense_float32 voxel volume (`ATTR_ELEMENT_VOXEL` +
        // `PrincipledVolume`) renders spatially varying turquoise scatter vs empty half,
        // and OpenVDB `deepWaterVolume.vdb` loads when present.
        {
            const fs::path vol_usda = tmp_dir / "test_dense_volume.usda";
            {
                std::ofstream out(vol_usda);
                out << "#usda 1.0\n"
                       "(\n"
                       "    defaultPrim = \"World\"\n"
                       "    metersPerUnit = 1.0\n"
                       "    upAxis = \"Y\"\n"
                       ")\n"
                       "def Xform \"World\"\n"
                       "{\n"
                       "    def DomeLight \"Env\"\n"
                       "    {\n"
                       "        color3f inputs:color = (1.0, 1.0, 1.0)\n"
                       "        float inputs:intensity = 1.2\n"
                       "    }\n"
                       "    def Camera \"MainCam\"\n"
                       "    {\n"
                       "        float focalLength = 35.0\n"
                       "        float horizontalAperture = 24.0\n"
                       "        float2 clippingRange = (0.1, 100.0)\n"
                       "        double3 xformOp:translate = (0, 0, 5.0)\n"
                       "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n"
                       "    }\n"
                       "    def Material \"WaterVolMat\"\n"
                       "    {\n"
                       "        token outputs:ri:surface.connect = </World/WaterVolMat/PxrVol.outputs:bxdf_out>\n"
                       "        def Shader \"PxrVol\"\n"
                       "        {\n"
                       "            uniform token info:id = \"PxrVolume\"\n"
                       "            string inputs:densityFloatPrimVar = \"density\"\n"
                       "            color3f inputs:diffuseColor = (0.15, 0.90, 0.85)\n"
                       "            token outputs:bxdf_out\n"
                       "        }\n"
                       "    }\n"
                       "    def Mesh \"Backdrop\"\n"
                       "    {\n"
                       "        point3f[] points = [(-5, -5, -2), (5, -5, -2), (5, 5, -2), (-5, 5, -2)]\n"
                       "        int[] faceVertexCounts = [4]\n"
                       "        int[] faceVertexIndices = [0, 1, 2, 3]\n"
                       "    }\n"
                       "    def Mesh \"MatKeeper\" (prepend apiSchemas = [\"MaterialBindingAPI\"])\n"
                       "    {\n"
                       "        rel material:binding = </World/WaterVolMat>\n"
                       "        point3f[] points = [(100, 100, 100), (100.01, 100, 100), (100, 100.01, 100)]\n"
                       "        int[] faceVertexCounts = [3]\n"
                       "        int[] faceVertexIndices = [0, 1, 2]\n"
                       "    }\n"
                       "}\n";
            }

            UsdSceneSession vusd;
            const auto vres = vusd.load_usd_file(
                vol_usda, UsdLoadOptions{.camera_name = "MainCam"});
            expect(vres.ok, "Test F base scene load failed");
            const auto vol_mat = vusd.find_material("/World/WaterVolMat");
            expect(vol_mat.has_value(), "Test F missing WaterVolMat");

            SceneDatabase vdb = vusd.database();
            SceneDelta vdelta;
            vdelta.base_revision = vdb.snapshot().revision;
            TriangleMeshDesc vbox;
            vbox.name = "DenseVoxelCube";
            vbox.positions = {
                {-1.5f, -1.0f, -1.0f}, {1.5f, -1.0f, -1.0f}, {1.5f, 1.0f, -1.0f}, {-1.5f, 1.0f, -1.0f},
                {-1.5f, -1.0f,  1.0f}, {1.5f, -1.0f,  1.0f}, {1.5f, 1.0f,  1.0f}, {-1.5f, 1.0f,  1.0f}};
            vbox.triangles = {
                {0u, 3u, 2u}, {0u, 2u, 1u},
                {4u, 5u, 6u}, {4u, 6u, 7u},
                {0u, 1u, 5u}, {0u, 5u, 4u},
                {1u, 2u, 6u}, {1u, 6u, 5u},
                {2u, 3u, 7u}, {2u, 7u, 6u},
                {3u, 0u, 4u}, {3u, 4u, 7u}};
            vbox.material_slots = {*vol_mat};
            vbox.triangle_material_slots.assign(12u, 0u);
            vbox.triangle_smooth.assign(12u, 0u);

            VolumeGridDesc vgrid;
            vgrid.name = "density";
            vgrid.format = VolumeGridFormat::dense_float32;
            vgrid.channels = 1u;
            vgrid.bounds_min = {-1.5f, -1.0f, -1.0f};
            vgrid.bounds_max = {1.5f, 1.0f, 1.0f};
            const std::uint32_t dx = 8u, dy = 8u, dz = 8u;
            vgrid.payload.resize(16u + static_cast<std::size_t>(dx) * dy * dz * sizeof(float));
            const std::uint32_t hdr[4] = {dx, dy, dz, 0u};
            std::memcpy(vgrid.payload.data(), hdr, 16u);
            std::vector<float> vals(static_cast<std::size_t>(dx) * dy * dz, 0.0f);
            for (std::uint32_t z = 0u; z < dz; ++z) {
                for (std::uint32_t y = 0u; y < dy; ++y) {
                    for (std::uint32_t x = 0u; x < dx; ++x) {
                        vals[(z * dy + y) * dx + x] = (x >= 5u) ? 4.0f : 0.0f;
                    }
                }
            }
            std::memcpy(vgrid.payload.data() + 16u, vals.data(), vals.size() * sizeof(float));
            vbox.volume_grids.push_back(std::move(vgrid));

            const GeometryId vgid{900001u};
            const InstanceId viid{900002u};
            vdelta.emplace<UpsertGeometry>(vgid, std::move(vbox));
            vdelta.emplace<UpsertInstance>(viid, InstanceDesc{.name = "DenseVolInst", .geometry = vgid});
            expect(vdb.apply(vdelta).committed, "Test F failed applying volume grid delta");

            auto vcomp = renderer.compile_scene(vdb.snapshot());
            expect(vcomp.ok() && vcomp.scene != nullptr, "Test F volume compile failed");
            RenderSettings vrset{
                .full_extent = {.width = 64u, .height = 64u},
                .seed = 23u,
                .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
            auto vsess = renderer.create_session(*vcomp.scene, vrset);
            expect(vsess != nullptr, "Test F create_session failed");
            const auto vfr = render_frame(*vsess, vrset, 16u);

            double left_r = 0.0, left_g = 0.0, left_b = 0.0;
            double right_r = 0.0, right_g = 0.0, right_b = 0.0;
            std::size_t left_n = 0u, right_n = 0u;
            for (std::uint32_t y = 24u; y < 40u; ++y) {
                for (std::uint32_t x = 20u; x < 28u; ++x) {
                    const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 4u;
                    left_r += vfr[idx + 0u];
                    left_g += vfr[idx + 1u];
                    left_b += vfr[idx + 2u];
                    ++left_n;
                }
                for (std::uint32_t x = 40u; x < 48u; ++x) {
                    const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 4u;
                    right_r += vfr[idx + 0u];
                    right_g += vfr[idx + 1u];
                    right_b += vfr[idx + 2u];
                    ++right_n;
                }
            }
            left_r /= left_n; left_g /= left_n; left_b /= left_n;
            right_r /= right_n; right_g /= right_n; right_b /= right_n;
            expect(left_r > right_r + 0.05 && right_g > right_r * 1.4 && right_b > right_r * 1.3,
                   "Test F expected empty left half and turquoise right volume half; got left=(" +
                       std::to_string(left_r) + "," + std::to_string(left_g) + "," + std::to_string(left_b) +
                       ") right=(" + std::to_string(right_r) + "," + std::to_string(right_g) + "," +
                       std::to_string(right_b) + ")");

            const auto *vdb_path = std::getenv("PSYCLES_TEST_MOANA_VDB");
            if (execution.is_scalar_cpu() && vdb_path && *vdb_path) {
                const auto moana_vdb_file = fs::absolute(vdb_path);
                expect(fs::is_regular_file(moana_vdb_file), "Invalid PSYCLES_TEST_MOANA_VDB path");
                const fs::path ovdb_usda = tmp_dir / "test_moana_vdb_wrap.usda";
                {
                    std::ofstream out(ovdb_usda);
                    out << "#usda 1.0\n"
                           "(\n"
                           "    defaultPrim = \"World\"\n"
                           "    metersPerUnit = 0.0254\n"
                           "    upAxis = \"Y\"\n"
                           ")\n"
                           "def Xform \"World\" {\n"
                           "    def Camera \"MainCam\" {\n"
                           "        float focalLength = 35\n"
                           "        double3 xformOp:translate = (0, 500, 1000)\n"
                           "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n"
                           "    }\n"
                           "    def Material \"DeepMat\" {\n"
                           "        token outputs:ri:surface.connect = </World/DeepMat/PxrVol.outputs:bxdf_out>\n"
                           "        def Shader \"PxrVol\" {\n"
                           "            uniform token info:id = \"PxrVolume\"\n"
                           "            string inputs:densityFloatPrimVar = \"density\"\n"
                           "            color3f inputs:diffuseColor = (0.62222, 1.0, 0.91056)\n"
                           "            token outputs:bxdf_out\n"
                           "        }\n"
                           "    }\n"
                           "    def Volume \"deepWaterVolume\" (prepend apiSchemas = [\"MaterialBindingAPI\"]) {\n"
                           "        rel material:binding = </World/DeepMat>\n"
                           "        custom rel field:density = </World/deepWaterVolume/density>\n"
                           "        def OpenVDBAsset \"density\" {\n"
                           "            token fieldDataType = \"float\"\n"
                           "            token fieldName = \"density\"\n"
                           "            asset filePath = @" << moana_vdb_file.generic_string() << "@\n"
                           "        }\n"
                           "    }\n"
                           "}\n";
                }
                UsdSceneSession mvdb;
                const auto mvres = mvdb.load_usd_file(
                    ovdb_usda,
                    UsdLoadOptions{.include_volumes = true, .camera_name = "MainCam"});
                expect(mvres.ok, "Test F Moana deepWaterVolume wrap load failed");
                expect(mvres.stats.logical_volumes == 1u && mvres.stats.skipped_volumes == 0u,
                       "Test F expected 1 loaded volume with 0 skipped");
                bool found_dense_grid = false;
                for (const auto &[gid, gm] : mvdb.snapshot().geometries) {
                    static_cast<void>(gid);
                    if (!gm.volume_grids.empty()) {
                        const auto &g = gm.volume_grids[0];
                        expect(g.format == VolumeGridFormat::dense_float32 &&
                               g.payload.size() > 16u &&
                               g.bounds_min.z < -5.0f && g.bounds_max.z < 0.0f,
                               "Test F unexpected deepWaterVolume dense grid bounds/format");
                        std::uint32_t ghdr[4]{};
                        std::memcpy(ghdr, g.payload.data(), 16u);
                        expect(ghdr[0] == 512u && ghdr[1] >= 118u && ghdr[1] <= 122u && ghdr[2] == 41u,
                               "Test F unexpected deepWaterVolume dims=(" + std::to_string(ghdr[0]) +
                                   "," + std::to_string(ghdr[1]) + "," + std::to_string(ghdr[2]) + ")");
                        found_dense_grid = true;
                    }
                }
                expect(found_dense_grid, "Test F missing dense VolumeGridDesc on deepWaterVolume");
            }
        }

        // Test G: timeSamples-only PointInstancer + prototype mesh points recovery & reconciliation.
        {
            const fs::path ts_usda = tmp_dir / "test_timesamples_only_pi.usda";
            const fs::path ts_json = tmp_dir / "test_g_reconcile.json";
            {
                std::ofstream out(ts_usda);
                out << R"usda(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1.0
)

def Xform "World"
{
    def Scope "Looks"
    {
        def Material "MatTS"
        {
            token outputs:surface.connect = </World/Looks/MatTS/PBR.outputs:surface>
            def Shader "PBR"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.85, 0.35, 0.12)
                float inputs:roughness = 0.4
                token outputs:surface
            }
        }
    }

    def Camera "MainCam"
    {
        float focalLength = 24.0
        float horizontalAperture = 24.0
        float verticalAperture = 24.0
        float2 clippingRange = (0.1, 100.0)
        double3 xformOp:translate = (0, 0, 8.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def DomeLight "Env"
    {
        color3f inputs:color = (0.7, 0.72, 0.75)
        float inputs:intensity = 1.0
    }

    def PointInstancer "TimePI"
    {
        rel prototypes = [</World/TimePI/Protos/Quad>]
        int[] protoIndices.timeSamples = {
            1: [0, 0, 0, 0],
        }
        point3f[] positions.timeSamples = {
            1: [(-1.5, -0.6, 0.0), (-0.5, 0.6, 0.0), (0.5, -0.6, 0.0), (1.5, 0.6, 0.0)],
        }
        quath[] orientations.timeSamples = {
            1: [(1, 0, 0, 0), (0.9659258, 0, 0.258819, 0), (0.9659258, 0, -0.258819, 0), (1, 0, 0, 0)],
        }
        float3[] scales.timeSamples = {
            1: [(1, 1, 1), (1.1, 1.1, 1.1), (-1, 1, 1), (0.95, 1.15, 1)],
        }

        def Scope "Protos"
        {
            def Mesh "Quad" (
                prepend apiSchemas = ["MaterialBindingAPI"]
            )
            {
                rel material:binding = </World/Looks/MatTS>
                point3f[] points.timeSamples = {
                    1: [(-0.45, -0.45, 0), (0.45, -0.45, 0), (0.45, 0.45, 0), (-0.45, 0.45, 0)],
                }
                int[] faceVertexCounts = [4]
                int[] faceVertexIndices = [0, 1, 2, 3]
            }
        }
    }
}
)usda";
            }

            UsdSceneSession ts_usd;
            const UsdLoadOptions ts_opts{
                .include_point_instancers = true,
                .merge_static_meshes = false,
                .camera_name = "MainCam",
                .pi_spatial_batch = false,
                .reconcile_json_path = ts_json.string()};
            const auto ts_res = ts_usd.load_usd_file(ts_usda, ts_opts);
            expect(ts_res.ok, "Test G timeSamples-only load failed");
            expect(ts_res.stats.emitted_pi_instances == 4ull &&
                       ts_res.stats.skipped_empty_proto_instances == 0ull &&
                       ts_res.stats.skipped_invalid_proto_index_instances == 0ull,
                   "Test G instance recovery mismatch: emitted=" +
                       std::to_string(ts_res.stats.emitted_pi_instances));

            auto ts_comp = renderer.compile_scene(ts_usd.snapshot());
            expect(ts_comp.ok() && ts_comp.scene != nullptr, "Test G compile failed");
            RenderSettings ts_rset{
                .full_extent = {.width = 32u, .height = 32u},
                .seed = 9u,
                .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
            auto ts_sess = renderer.create_session(*ts_comp.scene, ts_rset);
            expect(ts_sess != nullptr, "Test G create_session failed");
            const auto ts_frame = render_frame(*ts_sess, ts_rset, 8u);
            expect(mean_lum(ts_frame) > 0.05, "Test G rendered unexpectedly dark");

            std::string ts_diag;
            expect(verify_usd_reconciliation(ts_usda, ts_json, ts_opts, &ts_diag),
                   "Test G verify_usd_reconciliation failed: " + ts_diag);
        }

        // Test H: Nested PI + invisibleIds reconciliation positive & negative checks.
        {
            const fs::path h_usda = tmp_dir / "test_reconcile_nested.usda";
            const fs::path h_json = tmp_dir / "test_h_reconcile.json";
            {
                std::ofstream out(h_usda);
                out << R"usda(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1.0
)

def Xform "World"
{
    def Scope "Looks"
    {
        def Material "MatLeaf"
        {
            token outputs:surface.connect = </World/Looks/MatLeaf/PBR.outputs:surface>
            def Shader "PBR"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.18, 0.72, 0.25)
                float inputs:roughness = 0.5
                token outputs:surface
            }
        }
    }

    def Camera "MainCam"
    {
        float focalLength = 24.0
        float horizontalAperture = 24.0
        float verticalAperture = 24.0
        float2 clippingRange = (0.1, 100.0)
        double3 xformOp:translate = (0, 0, 12.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def DomeLight "Env"
    {
        color3f inputs:color = (0.5, 0.55, 0.6)
        float inputs:intensity = 1.0
    }

    def Xform "CurveCopyA" (
        instanceable = true
        prepend references = </CurveAsset>
    ) {}

    def Xform "CurveCopyB" (
        instanceable = true
        prepend references = </CurveAsset>
    ) {}

    def PointInstancer "OuterTrees"
    {
        rel prototypes = [</World/OuterTrees/Protos/TreeProto>]
        int[] protoIndices = [0, 0, 0, 0, 0]
        int64[] invisibleIds = [1]
        point3f[] positions = [(-3.0, 0, 0), (99.0, 99.0, 0), (-1.0, 0, 0), (1.0, 0, 0), (3.0, 0, 0)]

        def Scope "Protos"
        {
            def Xform "TreeProto"
            {
                def Mesh "Trunk" (
                    prepend apiSchemas = ["MaterialBindingAPI"]
                )
                {
                    rel material:binding = </World/Looks/MatLeaf>
                    point3f[] points = [(-0.15, -0.5, 0), (0.15, -0.5, 0), (0.15, 0.5, 0), (-0.15, 0.5, 0)]
                    int[] faceVertexCounts = [4]
                    int[] faceVertexIndices = [0, 1, 2, 3]
                }

                def PointInstancer "LeafPI"
                {
                    rel prototypes = [</World/OuterTrees/Protos/TreeProto/LeafPI/LeafProtos/Leaf>]
                    int[] protoIndices = [0, 0, 0, 0]
                    int64[] invisibleIds = [2]
                    point3f[] positions = [(-0.4, 0.6, 0), (0.0, 0.8, 0), (50.0, 50.0, 0), (0.4, 0.6, 0)]

                    def Scope "LeafProtos"
                    {
                        def Mesh "Leaf" (
                            prepend apiSchemas = ["MaterialBindingAPI"]
                        )
                        {
                            rel material:binding = </World/Looks/MatLeaf>
                            point3f[] points = [(0, 0, 0), (0.3, 0, 0), (0.3, 0.3, 0), (0, 0.3, 0)]
                            int[] faceVertexCounts = [4]
                            int[] faceVertexIndices = [0, 1, 2, 3]
                        }
                    }
                }
            }
        }
    }
}
)usda";
            }

            // Both native instances attach the same two stored strands.
            {
                std::ofstream out(h_usda, std::ios::app);
                out << R"usda(
class Xform "CurveAsset"
{
    def BasisCurves "Strands"
    {
        uniform token type = "cubic"
        uniform token basis = "bspline"
        uniform token wrap = "nonperiodic"
        int[] curveVertexCounts = [4, 4]
        point3f[] points = [(0,0,0), (0,1,0), (0,2,0), (0,3,0),
                            (1,0,0), (1,1,0), (1,2,0), (1,3,0)]
        float[] widths = [1.0] (interpolation = "constant")
        float[] primvars:widths = [0.125, 0.25] (interpolation = "uniform")
        int[] primvars:widths:indices = [1, 0]
    }
}
)usda";
            }
            UsdSceneSession h_usd;
            const UsdLoadOptions h_opts{
                .include_point_instancers = true,
                .include_curves = true,
                .merge_static_meshes = false,
                .camera_name = "MainCam",
                .pi_spatial_batch = false,
                .reconcile_json_path = h_json.string(),
                .lossless_pi_partition = true,
                .pi_partition_threshold = 1ull,
                .pi_partition_max_cells = 8u,
                .pi_partition_max_insts_per_cell = 4u};
            const auto h_res = h_usd.load_usd_file(h_usda, h_opts);
            expect(h_res.ok, "Test H load failed");
            expect(h_res.stats.logical_curves == 4ull && h_res.stats.emitted_curves == 2ull &&
                       h_usd.snapshot().curve_geometries.size() == 1u,
                   "Test H expected four curve strand placements sharing two stored strands");
            {
                const auto &keys = h_usd.snapshot().curve_geometries.begin()->second.keys;
                expect(keys.size() == 8u && keys[0].w == 0.125f && keys[3].w == 0.125f &&
                           keys[4].w == 0.0625f && keys[7].w == 0.0625f,
                       "Test H indexed uniform primvars:widths must override widths");
            }
            expect(h_res.stats.partitioned_pi_instances == 16ull &&
                       h_res.stats.renderer_culled_pi_instances == 0ull &&
                       h_res.stats.renderer_capped_pi_instances == 0ull &&
                       h_res.stats.geometry_substitutions == 0ull,
                   "Test H unexpected partitioned/loss counts: part=" +
                       std::to_string(h_res.stats.partitioned_pi_instances));

            std::string h_diag;
            expect(verify_usd_reconciliation(h_usda, h_json, h_opts, &h_diag),
                   "Test H positive verify_usd_reconciliation failed: " + h_diag);

            std::string raw_json;
            {
                std::ifstream ifs(h_json, std::ios::binary);
                expect(static_cast<bool>(ifs), "Test H failed opening reconcile JSON");
                raw_json.assign(std::istreambuf_iterator<char>(ifs),
                                std::istreambuf_iterator<char>());
            }

            {
                std::string legacy = raw_json;
                const auto schema = legacy.find("psycles.usd_reconcile.v2");
                const auto chunks = legacy.find("\"curve_chunks_by_prim\"");
                const auto next = legacy.find("\"point_instancers\"", chunks);
                expect(schema != std::string::npos && chunks != std::string::npos && next != std::string::npos,
                       "Test H missing v2 curve fields");
                legacy.replace(schema, std::string{"psycles.usd_reconcile.v2"}.size(), "psycles.usd_reconcile.v1");
                legacy.erase(chunks, next - chunks);
                const fs::path legacy_path = tmp_dir / "test_h_legacy_curves.json";
                { std::ofstream ofs(legacy_path); ofs << legacy; }
                std::string diag;
                expect(verify_usd_reconciliation(h_usda, legacy_path, h_opts, &diag) &&
                           diag.find("Per-attachment strand counts are unavailable") != std::string::npos,
                       "Test H failed legacy shared-curve verification");
                const std::string stored = "\"emitted_curves\": 2";
                const auto field = legacy.find(stored);
                expect(field != std::string::npos, "Test H expected two stored strands");
                legacy[field + stored.size() - 1] = '1';
                { std::ofstream ofs(legacy_path); ofs << legacy; }
                expect(!verify_usd_reconciliation(h_usda, legacy_path, h_opts, &diag),
                       "Test H legacy manifest accepted fewer strands than the unique source has");
            }
            {
                std::string missing_strands = raw_json;
                const std::string attachment = "\"/World/CurveCopyB/Strands\": {";
                const auto start = missing_strands.find(attachment);
                expect(start != std::string::npos, "Test H missing native curve attachment");
                const auto data = start + attachment.size();
                missing_strands.erase(data, missing_strands.find('}', data) - data);
                const fs::path missing_path = tmp_dir / "test_h_missing_curve_attachment.json";
                { std::ofstream ofs(missing_path); ofs << missing_strands; }
                std::string diag;
                expect(!verify_usd_reconciliation(h_usda, missing_path, h_opts, &diag) &&
                           diag.find("Curve strand mismatch at /World/CurveCopyB/Strands") != std::string::npos,
                       "Test H expected rejection of a missing native curve attachment");
            }

            {
                std::string bad_count = raw_json;
                const std::string needle = "\"nested_pi_active\": 12";
                const std::size_t p = bad_count.find(needle);
                expect(p != std::string::npos, "Test H missing expected nested_pi_active field");
                bad_count.replace(p, needle.size(), "\"nested_pi_active\": 11");
                const fs::path bad_count_path = tmp_dir / "test_h_bad_count.json";
                {
                    std::ofstream ofs(bad_count_path, std::ios::binary);
                    ofs << bad_count;
                }
                std::string neg_diag;
                expect(!verify_usd_reconciliation(h_usda, bad_count_path, h_opts, &neg_diag),
                       "Test H tampered count unexpectedly passed reconciliation");
            }

            {
                std::string bad_hex = raw_json;
                const std::string needle = "\"nested_pi_sum128\": \"";
                const std::size_t p = bad_hex.find(needle);
                expect(p != std::string::npos, "Test H missing expected nested_pi_sum128 field");
                const std::size_t hex_pos = p + needle.size();
                expect(hex_pos < bad_hex.size(), "Test H truncated nested_pi_sum128");
                bad_hex[hex_pos] = (bad_hex[hex_pos] == '0') ? '1' : '0';
                const fs::path bad_hex_path = tmp_dir / "test_h_bad_hex.json";
                {
                    std::ofstream ofs(bad_hex_path, std::ios::binary);
                    ofs << bad_hex;
                }
                std::string neg_diag;
                expect(!verify_usd_reconciliation(h_usda, bad_hex_path, h_opts, &neg_diag),
                       "Test H tampered 128-bit checksum unexpectedly passed reconciliation");
            }
        }

        // Test I: Forced-eviction max_resident_slots=1 wavefront-staged parity test
        // covering primary/multi-bounce self-exclusion, negative scale, glass refraction,
        // DirectLightTaskQueue off-frustum shadow, VolumeDirectLight off-frustum shadow,
        // Texture Coordinate (Object), Object Info (Location & Random).
        const auto *portable = std::getenv("PSYCLES_TEST_PORTABLE_PARTITIONS");
        const bool has_static_tlas =
            execution.is_gpu() && luisa::compute::Accel::query_static_sizes(device, 1u).host_bytes != 0u;
        const bool test_partitions = execution.is_gpu() &&
            (has_static_tlas || (portable && std::string_view{portable} == "1") ||
             luisa::compute::Accel::query_dynamic_sizes(device, 1u, false, false, false).storage_bytes != 0u);
        if (test_partitions) {
            const fs::path part_usda = tmp_dir / "test_ooc_partition_parity.usda";
            {
                std::ofstream out(part_usda);
                out << R"usda(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1.0
)

def Xform "World"
{
    def Scope "Looks"
    {
        def Material "MatBackdrop"
        {
            token outputs:surface.connect = </World/Looks/MatBackdrop/PBR.outputs:surface>
            def Shader "PBR"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.72, 0.72, 0.72)
                float inputs:roughness = 0.85
                token outputs:surface
            }
        }

        def Material "MatGlass"
        {
            token outputs:surface.connect = </World/Looks/MatGlass/OpenPBR.outputs:out>
            def Shader "OpenPBR"
            {
                uniform token info:id = "ND_open_pbr_surface_surfaceshader"
                float inputs:transmission_weight = 1.0
                color3f inputs:transmission_color = (0.98, 0.99, 1.0)
                float inputs:specular_ior = 1.45
                float inputs:specular_roughness = 0.0
            }
        }

        def Material "MatProto"
        {
            float inputs:alpha = 1
            float inputs:specularTransmission = 0
            token outputs:ri:surface.connect = </World/Looks/MatProto/PBR.outputs:bxdf_out>
            def Shader "PBR"
            {
                uniform token info:id = "PxrDisneyBsdf"
                color3f inputs:baseColor = (0.8, 0.4, 0.2)
                float inputs:opacity.connect = </World/Looks/MatProto.inputs:alpha>
                float inputs:specTrans.connect = </World/Looks/MatProto.inputs:specularTransmission>
                float inputs:roughness = 0.35
                token outputs:bxdf_out
            }
        }
    }

    def Camera "MainCam"
    {
        float focalLength = 24.0
        float horizontalAperture = 24.0
        float verticalAperture = 24.0
        float2 clippingRange = (0.1, 200.0)
        double3 xformOp:translate = (0, 0, 12.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def DomeLight "Env"
    {
        color3f inputs:color = (0.35, 0.40, 0.45)
        float inputs:intensity = 0.08
    }

    def SphereLight "OffFrustumBulb"
    {
        color3f inputs:color = (1.0, 0.96, 0.88)
        float inputs:intensity = 520.0
        float inputs:radius = 0.8
        double3 xformOp:translate = (14.0, 0.5, 1.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Mesh "Backdrop" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        rel material:binding = </World/Looks/MatBackdrop>
        point3f[] points = [(-5.5, -4.5, -2.0), (5.5, -4.5, -2.0), (5.5, 4.5, -2.0), (-5.5, 4.5, -2.0)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
    }

    def Mesh "GlassPane" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        rel material:binding = </World/Looks/MatGlass>
        point3f[] points = [(1.4, -3.4, 2.2), (4.2, -3.4, 2.2), (4.2, -0.6, 2.2), (1.4, -0.6, 2.2)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
    }

    def PointInstancer "CardsPI"
    {
        rel prototypes = [</World/CardsPI/Protos/Card>]
        int[] protoIndices = [
            0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0
        ]
        point3f[] positions = [
            # Cluster A (visible left, pairs & negative scale)
            (-3.6, -1.8, 0.4), (-3.5, -1.7, 0.8), (-2.5, -1.8, 0.4),
            (-3.6,  1.2, 0.4), (-2.5,  1.2, 0.4), (-2.6,  1.3, 0.9),
            # Cluster B (visible right-bottom, refracted through GlassPane)
            (1.9, -2.6, 0.2), (2.8, -2.6, 0.3), (3.6, -2.6, 0.2),
            (1.9, -1.4, 0.3), (2.8, -1.4, 0.2), (3.6, -1.4, 0.3),
            # Cluster C (visible right-top)
            (1.9,  1.4, 0.3), (2.8,  1.4, 0.4), (3.6,  1.4, 0.3),
            (1.9,  2.6, 0.4), (2.8,  2.6, 0.3), (3.6,  2.6, 0.4),
            # Cluster D (off-frustum x=7.5 shadow blocker for y_usd > 0)
            (7.5,  1.1, 0.2), (7.5,  1.1, 1.2), (7.5,  1.1, 2.2),
            (7.5,  2.2, 0.2), (7.5,  2.2, 1.2), (7.5,  2.2, 2.2)
        ]
        quath[] orientations = [
            (1, 0, 0, 0), (1, 0, 0, 0), (1, 0, 0, 0),
            (1, 0, 0, 0), (1, 0, 0, 0), (1, 0, 0, 0),
            (1, 0, 0, 0), (1, 0, 0, 0), (1, 0, 0, 0),
            (1, 0, 0, 0), (1, 0, 0, 0), (1, 0, 0, 0),
            (1, 0, 0, 0), (1, 0, 0, 0), (1, 0, 0, 0),
            (1, 0, 0, 0), (1, 0, 0, 0), (1, 0, 0, 0),
            (0.70710678, 0, 0.70710678, 0), (0.70710678, 0, 0.70710678, 0), (0.70710678, 0, 0.70710678, 0),
            (0.70710678, 0, 0.70710678, 0), (0.70710678, 0, 0.70710678, 0), (0.70710678, 0, 0.70710678, 0)
        ]
        float3[] scales = [
            (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0), (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0), (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0), (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0),
            (1.8, 1.8, 1.8), (1.8, 1.8, 1.8), (1.8, 1.8, 1.8),
            (1.8, 1.8, 1.8), (1.8, 1.8, 1.8), (1.8, 1.8, 1.8)
        ]

        def Scope "Protos"
        {
            def Mesh "Card" (
                prepend apiSchemas = ["MaterialBindingAPI"]
            )
            {
                rel material:binding = </World/Looks/MatProto>
                point3f[] points = [(-0.42, -0.42, 0.0), (0.42, -0.42, 0.0), (0.42, 0.42, 0.0), (-0.42, 0.42, 0.0)]
                int[] faceVertexCounts = [4]
                int[] faceVertexIndices = [0, 1, 2, 3]
            }
        }
    }
}
)usda";
            }

            UsdSceneSession unpart_usd;
            UsdSceneSession part_usd;
            const UsdLoadOptions base_part_opts{
                .include_point_instancers = true,
                .merge_static_meshes = false,
                .camera_name = "MainCam",
                .pi_spatial_batch = false,
                .lossless_pi_partition = false};
            UsdLoadOptions part_opts = base_part_opts;
            part_opts.lossless_pi_partition = true;
            part_opts.pi_partition_threshold = 4ull;
            part_opts.pi_partition_max_cells = 16u;
            part_opts.pi_partition_max_insts_per_cell = 4u;

            const auto unp_res = unpart_usd.load_usd_file(part_usda, base_part_opts);
            // Reconcile the coarse control independently of the page layout.
            const auto coarse_manifest = tmp_dir / "coarse_reconcile.json";
            part_opts.reconcile_json_path = coarse_manifest.string();
            const auto prt_res = part_usd.load_usd_file(part_usda, part_opts);
            expect(unp_res.ok && prt_res.ok, "Test I load failed");
            expect(unp_res.stats.emitted_pi_instances == 24ull &&
                       prt_res.stats.partitioned_pi_instances == 24ull &&
                       prt_res.stats.partitioned_cells >= 4ull,
                   "Test I partition setup mismatch: cells=" +
                       std::to_string(prt_res.stats.partitioned_cells));

            {
                std::string diagnostic;
                const bool reconciled = verify_usd_reconciliation(part_usda, coarse_manifest, part_opts, &diagnostic);
                expect(reconciled, "Coarse occurrence reconciliation failed: " + diagnostic);
                part_opts.reconcile_json_path.clear();
                std::cout << "[PASS] coarse placement reconciliation (" << backend
                          << "): records=" << prt_res.stats.partitioned_pi_instances << '\n';
            }

            // GroundCover connects a unit material-interface alpha to PxrDisneyBsdf.
            // The two controls must stay on the primary TLAS for transparent shadows.
            auto check_unpartitioned_alpha = [&](const char *name, const char *material_override) {
                const auto layer = tmp_dir / name;
                {
                    std::ofstream out(layer);
                    out << "#usda 1.0\n( subLayers = [@test_ooc_partition_parity.usda@] )\n"
                           "over \"World\" {\n over \"Looks\" {\n  over \"MatProto\" {\n"
                        << material_override << "\n  }\n }\n}\n";
                }
                UsdSceneSession alpha_usd;
                const auto result = alpha_usd.load_usd_file(layer, part_opts);
                expect(result.ok && result.stats.partitioned_pi_instances == 0ull &&
                           result.stats.emitted_pi_instances == 24ull,
                       std::string{"Test I transparent-shadow control failed for "} + name);
            };
            check_unpartitioned_alpha("fractional_alpha.usda", "float inputs:alpha = 0.5");
            check_unpartitioned_alpha("textured_alpha.usda", R"usda(
                over "PBR" {
                    float inputs:opacity.connect = </World/Looks/MatProto/Tex.outputs:r>
                }
                def Shader "Tex" {
                    uniform token info:id = "UsdUVTexture"
                    asset inputs:file = @./sky_env.ppm@
                    float outputs:r
                })usda");
            std::cout << "[PASS] partition_material_eligibility: opaque_interface=24 "
                         "fractional_primary=24 textured_primary=24\n";

            // A single unsplit cell retains USD traversal order. Splitting it must
            // preserve the placement identified by each ID used for shading.
            {
                UsdLoadOptions single_cell_opts = part_opts;
                single_cell_opts.pi_partition_max_cells = 1u;
                single_cell_opts.pi_partition_max_insts_per_cell = 24u;
                UsdSceneSession single_cell_usd;
                const auto single_res = single_cell_usd.load_usd_file(part_usda, single_cell_opts);
                expect(single_res.ok && single_res.stats.partitioned_cells == 1ull,
                       "Test I failed to load the single-cell reference");
                const auto single = single_cell_usd.database().snapshot().partitioned_instances;
                const auto split = part_usd.database().snapshot().partitioned_instances;
                expect(single && split && single->records.size() == 24u &&
                           single->records.size() == split->records.size(),
                       "Test I repartition changed the number of placements");
                std::set<std::uint32_t> seen_ids;
                for (const auto &rec : split->records) {
                    expect(rec.global_id < single->records.size() &&
                               seen_ids.insert(rec.global_id).second,
                           "Test I invalid or duplicated placement ID");
                    const auto &ref = single->records[rec.global_id];
                    expect(ref.global_id == rec.global_id && ref.template_index == rec.template_index &&
                               ref.transform_3x4 == rec.transform_3x4,
                           "Test I repartition changed placement for ID " + std::to_string(rec.global_id));
                }
            }

            // Exercise multiple worker blocks, signed authored IDs, masking
            // across block boundaries, tied coarse splits and small subpages.
            // Geometry stays on the CPU. The render fixture below is unchanged.
            {
                const auto layer = tmp_dir / "partition_worker_blocks.usda";
                constexpr std::uint32_t active = 32768u;
                {
                    std::ofstream out(layer);
                    out << "#usda 1.0\n(\n metersPerUnit = 1.0\n upAxis = \"Y\"\n"
                           " subLayers = [@test_ooc_partition_parity.usda@]\n)\n"
                           "over \"World\" {\n over \"CardsPI\" {\n"
                           " quath[] orientations = []\n float3[] scales = []\n"
                           " int64[] invisibleIds = [-1, -4098]\n int[] protoIndices = [";
                    for (auto i = 0u; i < active + 2u; ++i) out << (i ? ",0" : "0");
                    out << "]\n int64[] ids = [";
                    for (auto i = 0u; i < active + 2u; ++i) out << (i ? ",-" : "-") << (i + 1u);
                    out << "]\n point3f[] positions = [";
                    for (auto i = 0u; i < active + 2u; ++i)
                        out << (i ? ",(" : "(") << i << ",0,0)";
                    out << "]\n }\n}\n";
                }
                auto opts = part_opts;
                opts.pi_partition_max_insts_per_cell = 4096u;
                opts.pi_partition_page_records = 512u;
                UsdSceneSession many;
                const auto loaded = many.load_usd_file(layer, opts);
                expect(loaded.ok && loaded.stats.authored_masked_pi_instances == 2u &&
                           loaded.stats.partitioned_pi_instances == active &&
                           loaded.stats.partitioned_cells >= active / opts.pi_partition_page_records,
                       "Test I parallel placement setup changed counts");
                const auto pages = many.database().snapshot().partitioned_instances;
                expect(pages && pages->records.size() == active, "Test I parallel missing records");
                std::vector<bool> seen(active);
                for (const auto &rec : pages->records) {
                    const auto gid = rec.global_id;
                    expect(gid < active && !seen[gid], "Test I parallel duplicated placement");
                    seen[gid] = true;
                    const auto index = gid + (gid < 4096u ? 1u : 2u);
                    expect(rec.transform_3x4[3] == static_cast<float>(index),
                           "Test I masked transform changed across worker blocks");
                }
                const auto masked = tmp_dir / "partition_all_masked.usda";
                {
                    std::ofstream out(masked);
                    out << "#usda 1.0\n( subLayers = [@test_ooc_partition_parity.usda@] )\n"
                           "over \"World\" {\n over \"CardsPI\" {\n int64[] invisibleIds = [";
                    for (auto i = 0u; i < 24u; ++i) out << (i ? "," : "") << i;
                    out << "]\n }\n}\n";
                }
                UsdSceneSession empty;
                const auto zero = empty.load_usd_file(masked, opts);
                expect(zero.ok && zero.stats.authored_masked_pi_instances == 24u &&
                           zero.stats.partitioned_pi_instances == 0u && zero.stats.emitted_pi_instances == 0u,
                       "Test I fully masked instancer lost mask accounting");
                std::cout << "[PASS] partition_worker_blocks active=" << active << " masked=2 all_masked=24\n";
            }
            const auto proto_mat_id = unpart_usd.find_material("/World/Looks/MatProto");
            const auto part_mat_id = part_usd.find_material("/World/Looks/MatProto");
            expect(proto_mat_id.has_value() && part_mat_id.has_value() &&
                       *proto_mat_id == *part_mat_id,
                   "Test I MatProto lookup failed");

            auto apply_parity_a_delta = [&](SceneDatabase &db) {
                ShaderGraph mg;
                const auto tc = mg.add_node(psycles::compiler::node_type::texture_coordinate, "tc");
                const auto p2v = mg.add_node(psycles::compiler::node_type::point_to_vector, "p2v");
                const auto oi = mg.add_node(psycles::compiler::node_type::object_info, "oi");
                const auto vm_s = mg.add_node(psycles::compiler::node_type::vector_math, "scale_loc");
                const auto vm_b = mg.add_node(psycles::compiler::node_type::vector_math, "bias");
                const auto vm_a = mg.add_node(psycles::compiler::node_type::vector_math, "add");
                const auto v2c = mg.add_node(psycles::compiler::node_type::vector_to_color, "v2c");
                const auto bsdf = mg.add_node(psycles::compiler::node_type::principled_bsdf, "bsdf");
                expect(mg.set_property(vm_s, "Operation", SocketValue::string("SCALE")) &&
                           mg.set_input(vm_s, "Scale", SocketValue::floating(0.08f)) &&
                           mg.set_property(vm_b, "Operation", SocketValue::string("ADD")) &&
                           mg.set_input(vm_b, "B", SocketValue::vector({0.55f, 0.55f, 0.55f})) &&
                           mg.set_property(vm_a, "Operation", SocketValue::string("ADD")) &&
                           mg.set_input(bsdf, "Roughness", SocketValue::floating(0.35f)),
                       "Test I Parity A graph setup failed");
                expect(mg.connect({tc, "Object"}, p2v, "Point") &&
                           mg.connect({oi, "Location"}, vm_s, "A") &&
                           mg.connect({vm_s, "Vector"}, vm_b, "A") &&
                           mg.connect({p2v, "Vector"}, vm_a, "A") &&
                           mg.connect({vm_b, "Vector"}, vm_a, "B") &&
                           mg.connect({vm_a, "Vector"}, v2c, "Vector") &&
                           mg.connect({v2c, "Color"}, bsdf, "BaseColor"),
                       "Test I Parity A graph wiring failed");
                mg.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});

                ShaderGraph vg;
                const auto vs = vg.add_node(psycles::compiler::node_type::volume_scatter, "scatter");
                expect(vg.set_input(vs, "Color", SocketValue::color({0.25f, 0.90f, 0.85f})) &&
                           vg.set_input(vs, "Density", SocketValue::floating(0.60f)),
                       "Test I volume_scatter setup failed");
                vg.set_root(ShaderDomain::volume, OutputRef{vs, "Volume"});

                TriangleMeshDesc vbox;
                vbox.name = "HomogeneousScatterBox";
                // Core coordinates: x=[-0.8, 1.2], y=[-2.5, -0.5] (z_usd=[0.5, 2.5]), z=[-1.5, 2.5] (y_usd=[-1.5, 2.5])
                vbox.positions = {
                    {-0.8f, -2.5f, -1.5f}, {1.2f, -2.5f, -1.5f}, {1.2f, -0.5f, -1.5f}, {-0.8f, -0.5f, -1.5f},
                    {-0.8f, -2.5f,  2.5f}, {1.2f, -2.5f,  2.5f}, {1.2f, -0.5f,  2.5f}, {-0.8f, -0.5f,  2.5f}};
                vbox.triangles = {
                    {0u, 3u, 2u}, {0u, 2u, 1u},
                    {4u, 5u, 6u}, {4u, 6u, 7u},
                    {0u, 1u, 5u}, {0u, 5u, 4u},
                    {1u, 2u, 6u}, {1u, 6u, 5u},
                    {2u, 3u, 7u}, {2u, 7u, 6u},
                    {3u, 0u, 4u}, {3u, 4u, 7u}};
                const MaterialId vmat_id{950001u};
                const GeometryId vgeom_id{950002u};
                const InstanceId vinst_id{950003u};
                vbox.material_slots = {vmat_id};
                vbox.triangle_material_slots.assign(12u, 0u);
                vbox.triangle_smooth.assign(12u, 0u);

                SceneDelta d;
                d.base_revision = db.snapshot().revision;
                d.emplace<UpsertMaterial>(*proto_mat_id, MaterialDesc{.name = "MatProto_Obj", .shader = std::move(mg)});
                d.emplace<UpsertMaterial>(vmat_id, MaterialDesc{.name = "MatVolScatter", .shader = std::move(vg)});
                d.emplace<UpsertGeometry>(vgeom_id, std::move(vbox));
                d.emplace<UpsertInstance>(vinst_id, InstanceDesc{.name = "VolScatterBoxInst", .geometry = vgeom_id});
                expect(db.apply(d).committed, "Test I Parity A delta apply failed");
            };

            SceneDatabase db_unpart_a = unpart_usd.database();
            SceneDatabase db_part_a = part_usd.database();
            apply_parity_a_delta(db_unpart_a);
            apply_parity_a_delta(db_part_a);

            LuisaPathTracerOptions opts_unpart = options;
            opts_unpart.scheduler = LuisaPathScheduler::wavefront_staged;
            opts_unpart.ooc_instance_partition.enabled = true;
            opts_unpart.ooc_instance_partition.max_resident_slots = 8u;
            opts_unpart.ooc_instance_partition.report_stats = true;

            LuisaPathTracerOptions opts_part_s1 = opts_unpart;
            opts_part_s1.ooc_instance_partition.max_resident_slots = 1u;

            LuisaPathTracerBackend backend_unpart{
                luisa::compute::Device{device.impl_shared()}, opts_unpart};
            LuisaPathTracerBackend backend_part_s1{
                luisa::compute::Device{device.impl_shared()}, opts_part_s1};

            auto comp_unpart_a = backend_unpart.compile_scene(db_unpart_a.snapshot());
            auto comp_part_a = backend_part_s1.compile_scene(db_part_a.snapshot());
            expect(comp_unpart_a.ok() && comp_unpart_a.scene != nullptr &&
                       comp_part_a.ok() && comp_part_a.scene != nullptr,
                   "Test I Parity A compile failed");

            RenderSettings rset_a{
                .full_extent = {.width = 64u, .height = 64u},
                .seed = 31u,
                .pixel_filter = PixelFilter::box,
                .filter_width = 1.0f,
                .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};

            auto sess_unpart_a = backend_unpart.create_session(*comp_unpart_a.scene, rset_a);
            auto sess_part_a = backend_part_s1.create_session(*comp_part_a.scene, rset_a);
            expect(sess_unpart_a != nullptr && sess_part_a != nullptr,
                   "Test I Parity A create_session failed");

            const auto img_unpart_a = render_frame(*sess_unpart_a, rset_a, 16u);
            const auto img_part_a = render_frame(*sess_part_a, rset_a, 16u);

            if (const char *dump_dir_env = std::getenv("PSYCLES_TEST_I_DUMP_DIR");
                dump_dir_env != nullptr && dump_dir_env[0] != '\0') {
                const fs::path dump_dir{dump_dir_env};
                std::error_code dump_ec;
                fs::create_directories(dump_dir, dump_ec);
                const psycles::io::PassImage unpart_img{
                    .pass = rset_a.passes[0],
                    .extent = rset_a.full_extent,
                    .channels = 4u,
                    .pixels = img_unpart_a};
                const psycles::io::PassImage part_img{
                    .pass = rset_a.passes[0],
                    .extent = rset_a.full_extent,
                    .channels = 4u,
                    .pixels = img_part_a};
                const psycles::io::PpmWriteOptions ppm_opts{
                    .exposure_stops = 0.0f,
                    .apply_aces_tonemap = true,
                    .apply_srgb_transfer = true};
                expect(psycles::io::write_pfm(
                           unpart_img, dump_dir / "parity_a_unpartitioned_post_self_excl_fix.pfm") &&
                           psycles::io::write_ppm(
                               unpart_img, dump_dir / "parity_a_unpartitioned_post_self_excl_fix.ppm", ppm_opts) &&
                           psycles::io::write_pfm(
                               part_img, dump_dir / "parity_a_partitioned_slots1_post_self_excl_fix.pfm") &&
                           psycles::io::write_ppm(
                               part_img, dump_dir / "parity_a_partitioned_slots1_post_self_excl_fix.ppm", ppm_opts),
                       "Test I Parity A failed writing pre-assertion dumps to " + dump_dir.string());
                const double pre_rmse = rgb_rmse(img_unpart_a, img_part_a);
                const double pre_mad = mean_abs_diff(img_unpart_a, img_part_a);
                const double pre_max = rgb_max_abs_diff(img_unpart_a, img_part_a);
                std::cout << "[Test I Parity A Dump][post_self_excl_fix_20261211] dir=" << dump_dir.string()
                          << " rmse=" << pre_rmse << " mad=" << pre_mad << " max=" << pre_max << std::endl;
            }

            const auto s1_stats = luisa_compiled_scene_ooc_partition_stats_json(*comp_part_a.scene);
            expect(s1_stats.has_value(), "Test I missing OocInstancePartition stats JSON");
            const auto stats_cells = parse_json_u64_field(*s1_stats, "cells");
            const auto stats_loads = parse_json_u64_field(*s1_stats, "loads");
            const auto stats_evictions = parse_json_u64_field(*s1_stats, "evictions");
            expect(stats_cells >= 4ull && stats_loads >= 4ull && stats_evictions > 0ull,
                   "Test I forced eviction failed: stats=" + *s1_stats);

            // Verify measurable volume scatter + off-frustum blocker shadow contrast across top vs bottom halves of VolBox.
            double vol_bot_g = 0.0, vol_top_g = 0.0;
            std::size_t vol_bot_n = 0u, vol_top_n = 0u;
            for (std::uint32_t x = 30u; x <= 34u; ++x) {
                for (std::uint32_t y = 20u; y <= 25u; ++y) {
                    const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 4u;
                    vol_top_g += img_part_a[idx + 1u];
                    ++vol_top_n;
                }
                for (std::uint32_t y = 38u; y <= 43u; ++y) {
                    const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 4u;
                    vol_bot_g += img_part_a[idx + 1u];
                    ++vol_bot_n;
                }
            }
            vol_top_g /= static_cast<double>(vol_top_n);
            vol_bot_g /= static_cast<double>(vol_bot_n);
            expect(std::abs(vol_bot_g - vol_top_g) > 0.02,
                   "Test I expected measurable off-frustum blocker shadow contrast on volume/backdrop; top=" +
                       std::to_string(vol_top_g) + " bot=" + std::to_string(vol_bot_g));

            const double parity_a_rmse = rgb_rmse(img_unpart_a, img_part_a);
            const double parity_a_mad = mean_abs_diff(img_unpart_a, img_part_a);
            const double parity_a_max = rgb_max_abs_diff(img_unpart_a, img_part_a);
            if (parity_a_rmse >= 1.0e-3) {
                struct PixDiff {
                    double err;
                    std::uint32_t x;
                    std::uint32_t y;
                };
                std::vector<PixDiff> diffs;
                diffs.reserve(64u * 64u);
                for (std::uint32_t py = 0u; py < 64u; ++py) {
                    for (std::uint32_t px = 0u; px < 64u; ++px) {
                        const std::size_t idx = (static_cast<std::size_t>(py) * 64u + px) * 4u;
                        const double e =
                            std::abs(static_cast<double>(img_unpart_a[idx + 0u]) - img_part_a[idx + 0u]) +
                            std::abs(static_cast<double>(img_unpart_a[idx + 1u]) - img_part_a[idx + 1u]) +
                            std::abs(static_cast<double>(img_unpart_a[idx + 2u]) - img_part_a[idx + 2u]);
                        diffs.push_back({e, px, py});
                    }
                }
                std::partial_sort(diffs.begin(), diffs.begin() + 5, diffs.end(),
                                  [](const PixDiff &a, const PixDiff &b) { return a.err > b.err; });
                for (int k = 0; k < 5; ++k) {
                    const std::size_t idx = (static_cast<std::size_t>(diffs[k].y) * 64u + diffs[k].x) * 4u;
                    std::cerr << "  worst[" << k << "] (" << diffs[k].x << "," << diffs[k].y
                              << ") unpart=(" << img_unpart_a[idx] << "," << img_unpart_a[idx + 1] << "," << img_unpart_a[idx + 2]
                              << ") part=(" << img_part_a[idx] << "," << img_part_a[idx + 1] << "," << img_part_a[idx + 2] << ")\n";
                }
            }
            {
                // With MainCam at z=12 and aperture/focalLength=1, the right
                // edge at these cards is x<6.3. Change only their shadow bit,
                // keeping placement IDs, cell bounds, camera and samples fixed.
                auto control = db_part_a.snapshot();
                auto partitions = std::make_shared<InstancedPartitionSet>(*control.partitioned_instances);
                expect(partitions->templates.size() == 1u, "Test I expected a single card prototype");
                auto no_shadow = partitions->templates.front();
                expect((no_shadow.ray_visibility & visibility_bit(RayVisibility::shadow)) != 0u,
                       "Test I card prototype must cast shadows");
                no_shadow.ray_visibility &= ~visibility_bit(RayVisibility::shadow);
                partitions->templates.push_back(no_shadow);
                std::size_t off_camera_cards = 0u;
                for (auto &card : partitions->records) {
                    if (card.transform_3x4[3] > 7.0f) {
                        card.template_index = 1u;
                        ++off_camera_cards;
                    }
                }
                expect(off_camera_cards == 6u, "Test I expected all six off-camera shadow blockers");
                control.partitioned_instances = std::move(partitions);
                auto compiled = backend_part_s1.compile_scene(control);
                expect(compiled.ok() && compiled.scene != nullptr, "Test I off-camera control compile failed");
                auto session = backend_part_s1.create_session(*compiled.scene, rset_a);
                expect(session != nullptr, "Test I off-camera control session failed");
                const auto unshadowed = render_frame(*session, rset_a, 16u);
                std::size_t brightened_pixels = 0u;
                double max_green_gain = 0.0;
                for (std::size_t i = 1u; i < unshadowed.size(); i += 4u) {
                    const double gain = static_cast<double>(unshadowed[i]) - img_part_a[i];
                    max_green_gain = std::max(max_green_gain, gain);
                    if (gain > 0.01) {
                        ++brightened_pixels;
                    }
                }
                expect(brightened_pixels >= 4u,
                       "Test I off-camera shadow control failed: brightened_pixels=" +
                           std::to_string(brightened_pixels) + " max_green_gain=" + std::to_string(max_green_gain));
                std::cout << "[PASS] off_camera_partition_shadows (" << backend << "): blockers=" << off_camera_cards
                          << " brightened_pixels=" << brightened_pixels << " max_green_gain=" << max_green_gain
                          << '\n';
            }

            // Parity B: Object Info -> Random, partitioned slots=1 vs slots=16 (all 16 cells eager).
            SceneDatabase db_part_b = part_usd.database();
            const auto apply_random_material = [&](SceneDatabase &db) {
                ShaderGraph rg;
                const auto oi = rg.add_node(psycles::compiler::node_type::object_info, "oi");
                const auto s2c = rg.add_node(psycles::compiler::node_type::scalar_to_color, "s2c");
                const auto em = rg.add_node(psycles::compiler::node_type::emission, "em");
                expect(rg.set_input(em, "Strength", SocketValue::floating(1.0f)) &&
                           rg.connect({oi, "Random"}, s2c, "Value") &&
                           rg.connect({s2c, "Color"}, em, "Color"),
                       "Test I Parity B graph setup failed");
                rg.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});

                SceneDelta d;
                d.base_revision = db.snapshot().revision;
                d.emplace<UpsertMaterial>(*part_mat_id, MaterialDesc{.name = "MatProto_Rand", .shader = std::move(rg)});
                expect(db.apply(d).committed, "Test I Parity B delta apply failed");
            };
            apply_random_material(db_part_b);

            LuisaPathTracerOptions opts_part_s16 = opts_unpart;
            opts_part_s16.ooc_instance_partition.max_resident_slots = 16u;
            LuisaPathTracerBackend backend_part_s16{
                luisa::compute::Device{device.impl_shared()}, opts_part_s16};
            auto comp_b_s1 = backend_part_s1.compile_scene(db_part_b.snapshot());
            auto comp_b_s16 = backend_part_s16.compile_scene(db_part_b.snapshot());
            expect(comp_b_s1.ok() && comp_b_s1.scene != nullptr &&
                       comp_b_s16.ok() && comp_b_s16.scene != nullptr,
                   "Test I Parity B compile failed");
            RenderSettings rset_b{
                .full_extent = {.width = 64u, .height = 64u},
                .seed = 31u,
                .pixel_filter = PixelFilter::box,
                .filter_width = 1.0f,
                .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
            auto sess_b_s1 = backend_part_s1.create_session(*comp_b_s1.scene, rset_b);
            auto sess_b_s16 = backend_part_s16.create_session(*comp_b_s16.scene, rset_b);
            expect(sess_b_s1 != nullptr && sess_b_s16 != nullptr,
                   "Test I Parity B create_session failed");

            const auto img_b_s1 = render_frame(*sess_b_s1, rset_b, 8u);
            const auto img_b_s16 = render_frame(*sess_b_s16, rset_b, 8u);
            if (const char *directory = std::getenv("PSYCLES_TEST_I_DUMP_DIR"); directory && directory[0]) {
                const auto write_random = [&](const auto &pixels, const char *name) {
                    const psycles::io::PassImage image{.pass = rset_b.passes[0], .extent = rset_b.full_extent,
                                                       .channels = 4u, .pixels = pixels};
                    return psycles::io::write_pfm(image, fs::path{directory} / name);
                };
                expect(write_random(img_b_s1, "parity_b_slots1.pfm") &&
                           write_random(img_b_s16, "parity_b_slots16.pfm"), "Test I Parity B image export failed");
            }
            const auto b_s1_stats = luisa_compiled_scene_ooc_partition_stats_json(*comp_b_s1.scene);
            const auto b_s16_stats = luisa_compiled_scene_ooc_partition_stats_json(*comp_b_s16.scene);
            expect(b_s1_stats.has_value() && b_s16_stats.has_value(),
                   "Test I Parity B missing stats JSON");
            expect(parse_json_u64_field(*b_s1_stats, "cells") == 16ull &&
                       parse_json_u64_field(*b_s1_stats, "active_slots") == 1ull &&
                       parse_json_u64_field(*b_s1_stats, "evictions") > 0ull &&
                       parse_json_u64_field(*b_s16_stats, "cells") == 16ull &&
                       parse_json_u64_field(*b_s16_stats, "active_slots") == 16ull &&
                       parse_json_u64_field(*b_s16_stats, "loads") == 16ull &&
                       parse_json_u64_field(*b_s16_stats, "evictions") == 0ull,
                   "Test I Parity B unexpected eviction behavior: s1=" + *b_s1_stats +
                       " s16=" + *b_s16_stats);

            const double parity_b_max = rgb_max_abs_diff(img_b_s1, img_b_s16);
            expect(parity_b_max < 1.0e-5,
                   "Test I Parity B slots=1 vs slots=16 max_abs_diff=" +
                       std::to_string(parity_b_max));

            std::set<int> distinct_r;
            for (std::uint32_t y = 10u; y < 54u; ++y) {
                for (std::uint32_t x = 6u; x < 58u; ++x) {
                    const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 4u;
                    const float r = img_b_s16[idx + 0u];
                    const float g = img_b_s16[idx + 1u];
                    const float b = img_b_s16[idx + 2u];
                    if (r > 0.05f && std::abs(r - g) < 1e-3f && std::abs(r - b) < 1e-3f) {
                        distinct_r.insert(static_cast<int>(std::lround(r * 200.0f)));
                    }
                }
            }
            expect(distinct_r.size() >= 4u,
                   "Test I Parity B expected >=4 distinct ObjectInfo.Random levels across instances, got " +
                       std::to_string(distinct_r.size()));

            // Exercise the same page cursor with both native and portable residency.
            {
                // Place the coarse split between the visible left and right clusters.
                // Page identifiers can be permuted independently of record ranges.
                const auto expanded_path = tmp_dir / "test_partition_subpages.usda";
                {
                    std::ofstream out(expanded_path);
                    out << "#usda 1.0\n( subLayers = [@test_ooc_partition_parity.usda@] )\n"
                        << "over \"World\" {\n def PointInstancer \"ZZFar\" {\n"
                        << " rel prototypes = [</World/CardsPI/Protos/Card>]\n int[] protoIndices = [";
                    for (unsigned i = 0; i < 33256; ++i) out << (i ? ",0" : "0");
                    out << "]\n point3f[] positions = [";
                    for (unsigned i = 0; i < 33256; ++i) {
                        const auto x = (i < 16634u ? -100000 : 100000) + static_cast<int>(i);
                        out << (i ? ",(" : "(") << x << ",0,0)";
                    }
                    out << "]\n }\n}\n";
                }
                auto subpage_options = part_opts;
                subpage_options.pi_partition_max_cells = 2u;
                subpage_options.pi_partition_max_insts_per_cell = 20000u;
                subpage_options.pi_partition_page_records = 128u;
                const auto manifest = tmp_dir / "subpages_reconcile.json";
                subpage_options.reconcile_json_path = manifest.string();
                UsdSceneSession paged_source, eager_source;
                const auto paged_result = paged_source.load_usd_file(expanded_path, subpage_options);
                if (!paged_result.ok) {
                    for (const auto &message : paged_result.diagnostics) { std::cerr << message << '\n'; }
                }
                expect(paged_result.ok, "Subpage USD import failed");
                const auto eager_result = eager_source.load_usd_file(expanded_path, base_part_opts);
                if (!eager_result.ok) {
                    for (const auto &message : eager_result.diagnostics) { std::cerr << message << '\n'; }
                }
                expect(eager_result.ok, "Subpage eager control import failed");
                std::string diagnostic;
                expect(verify_usd_reconciliation(expanded_path, manifest, subpage_options, &diagnostic),
                       "Subpage occurrence reconciliation failed: " + diagnostic);
                auto spatial = std::make_shared<InstancedPartitionSet>(*paged_source.snapshot().partitioned_instances);
                expect(spatial->cells.size() >= 260u && spatial->records.size() == 33280u &&
                           spatial->coarse_max_records == 16640u &&
                           std::all_of(spatial->cells.begin(), spatial->cells.end(), [](const auto &cell) {
                               return cell.record_count > 0u && cell.record_count <= 128u;
                           }), "Subpage fixture did not split as requested");
                for (auto target : {255u, 256u}) {
                    const auto match = std::find_if(spatial->cells.begin(), spatial->cells.end(), [&](const auto &page) {
                        const auto first = spatial->records.begin() + page.first_record;
                        return std::any_of(first, first + page.record_count, [&](const auto &record) {
                            const auto x = record.transform_3x4[3];
                            return target == 255u ? x > -5.0f && x < 0.0f : x > 0.0f && x < 5.0f;
                        });
                    });
                    expect(match != spatial->cells.end() &&
                               (target == 255u || match != spatial->cells.begin() + 255u),
                           "Subpage fixture needs a different page for each visible cluster");
                    std::iter_swap(spatial->cells.begin() + target, match);
                }
                auto expanded_eager = eager_source.database();
                auto expanded_paged = paged_source.database();
                apply_parity_a_delta(expanded_eager);
                apply_parity_a_delta(expanded_paged);
                const auto *host_mode = std::getenv("PSYCLES_OOC_PART_HOST_AS");
                const auto *host_limit = std::getenv("PSYCLES_OOC_PART_HOST_LIMIT_MIB");
                const bool force_fallback = host_limit && std::string_view{host_limit} == "0";
                const bool mapped_as = has_static_tlas && host_mode && std::string_view{host_mode} == "1" && !force_fallback;
                auto run_subpages = [&](LuisaPathTracerBackend &rt, const SceneSnapshot &snapshot,
                                        std::uint32_t expected_banks = 1u) {
                    auto compiled = rt.compile_scene(snapshot);
                    expect(compiled.ok() && compiled.scene, "Subpage scene compilation failed");
                    auto session = rt.create_session(*compiled.scene, rset_a);
                    expect(session != nullptr, "Subpage session creation failed");
                    auto pixels = render_frame(*session, rset_a, 16u);
                    if (snapshot.partitioned_instances) {
                        const auto stats = luisa_compiled_scene_ooc_partition_stats_json(*compiled.scene);
                        expect(stats && parse_json_u64_field(*stats, "cells") == spatial->cells.size(),
                               "Subpage fixture lost pages");
                        if (mapped_as) {
                            expect(parse_json_u64_field(*stats, "host_as_bytes") > 0u &&
                                   parse_json_u64_field(*stats, "host_hit_record_bytes") == spatial->records.size() * 64ull &&
                                   parse_json_u64_field(*stats, "loads") == spatial->cells.size() &&
                                   parse_json_u64_field(*stats, "instances_uploaded") == spatial->records.size() &&
                                   parse_json_u64_field(*stats, "evictions") == 0u,
                                   "Mapped TLAS failed full placement residency");
                        } else {
                            expect(parse_json_u64_field(*stats, "host_as_bytes") == 0u &&
                                   parse_json_u64_field(*stats, "host_hit_record_bytes") == 0u &&
                                   parse_json_u64_field(*stats, "active_slots") < spatial->cells.size() &&
                                   parse_json_u64_field(*stats, "evictions") > 0u,
                                   "Subpage fixture did not use dynamic paging with forced evictions");
                        }
                        expect(parse_json_u64_field(*stats, "physical_banks") == expected_banks,
                               "Unexpected number of subpage banks");
                        const auto reserved = parse_json_u64_field(*stats, "reserved_bytes");
                        if (mapped_as || reserved > 0u) {
                            expect(reserved > 0u && reserved <= parse_json_u64_field(*stats, "coarse_budget_bytes"),
                                   "Subpage fixture exceeded its original bank budget");
                        } else {
                            const auto capacity = parse_json_u64_field(*stats, "portable_record_capacity");
                            expect(reserved == 0u && capacity > 0u && capacity <= 128ull * expected_banks &&
                                   parse_json_u64_field(*stats, "active_slots") == expected_banks &&
                                   parse_json_u64_field(*stats, "peak_slot_instances") <= 128u &&
                                   parse_json_u64_field(*stats, "loads") > expected_banks,
                                   "Portable subpages must stay within the requested slot and record limits");
                        }
                    }
                    return pixels;
                };
                const auto expanded_reference = run_subpages(backend_unpart, expanded_eager.snapshot());
                auto expanded_snapshot = expanded_paged.snapshot();
                expanded_snapshot.partitioned_instances = spatial;
                const auto expanded_pixels = run_subpages(backend_part_s1, expanded_snapshot);
                if (mapped_as) {
                    const auto two_banks = run_subpages(backend_part_s16, expanded_snapshot, 2u);
                    expect(two_banks.size() == expanded_reference.size() &&
                           std::all_of(two_banks.begin(), two_banks.end(), [](float f) { return std::isfinite(f); }) &&
                           rgb_rmse(expanded_reference, two_banks) < 1.0e-3 &&
                           rgb_max_abs_diff(expanded_reference, two_banks) < 0.04,
                           "Two mapped TLAS banks changed subpage visibility");
                    std::cout << "[PASS] mapped subpages: two banks, 4096 finite pairs, RMSE="
                              << rgb_rmse(expanded_reference, two_banks) << '\n';
                }
                if (const char *directory = std::getenv("PSYCLES_TEST_I_DUMP_DIR"); directory && directory[0]) {
                    const auto save_expanded = [&](const auto &pixels, const char *name) {
                        const psycles::io::PassImage image{.pass = rset_a.passes[0], .extent = rset_a.full_extent,
                                                           .channels = 4u, .pixels = pixels};
                        return psycles::io::write_pfm(image, fs::path{directory} / name);
                    };
                    expect(save_expanded(expanded_reference, "subpages_eager.pfm") &&
                           save_expanded(expanded_pixels, "subpages_partitioned.pfm"), "Subpage image export failed");
                }
                const auto expanded_error = rgb_rmse(expanded_reference, expanded_pixels);
                const auto expanded_max = rgb_max_abs_diff(expanded_reference, expanded_pixels);
                const auto finite = [](float f) { return std::isfinite(f); };
                expect(expanded_pixels.size() == 4096u * 4u &&
                           std::all_of(expanded_pixels.begin(), expanded_pixels.end(), finite) &&
                           std::all_of(expanded_reference.begin(), expanded_reference.end(), finite) &&
                           expanded_error < 1.0e-3 && expanded_max < 0.04,
                       "Subpage closest/shadow/volume parity failed: RMSE=" + std::to_string(expanded_error) +
                           " max=" + std::to_string(expanded_max));
                std::cout << "[PASS] spatial subpages: " << spatial->cells.size()
                          << " pages, boundary 255/256, 4096 finite pairs, "
                          << (mapped_as ? "host TLAS RMSE=" : "forced eviction RMSE=")
                          << expanded_error << " max=" << expanded_max << '\n';

                auto coarse_options = subpage_options;
                coarse_options.pi_partition_page_records = 0u;
                coarse_options.reconcile_json_path.clear();
                UsdSceneSession coarse_source;
                expect(coarse_source.load_usd_file(expanded_path, coarse_options).ok &&
                           coarse_source.snapshot().partitioned_instances->cells.size() == 2u,
                       "Coarse identity control import failed");
                const auto coarse_set = coarse_source.snapshot().partitioned_instances;
                std::vector<const PartitionedInstanceRecord *> by_gid(coarse_set->records.size(), nullptr);
                for (const auto &record : coarse_set->records) {
                    expect(record.global_id < by_gid.size() && !by_gid[record.global_id], "Duplicate coarse ID");
                    by_gid[record.global_id] = &record;
                }
                for (const auto &record : spatial->records) {
                    const auto *other = by_gid.at(record.global_id);
                    expect(other && other->template_index == record.template_index &&
                               other->transform_3x4 == record.transform_3x4, "Subpage changed authored GID/transform");
                    by_gid[record.global_id] = nullptr;
                }
                enum class IdentityProbe { full, first_surface, separate_off_camera };
                auto identity_pixels = [&](LuisaPathTracerBackend &rt, SceneDatabase db, bool use_boundary_pages,
                                           IdentityProbe probe = IdentityProbe::full) {
                    apply_random_material(db);
                    auto snapshot = db.snapshot();
                    if (use_boundary_pages) { snapshot.partitioned_instances = spatial; }
                    if (probe == IdentityProbe::first_surface) {
                        // Make every surface terminate at its first emission. A zero bounce
                        // limit alone still lets the glass/receiver issue secondary rays.
                        for (auto &[id, material] : snapshot.materials) {
                            if (id == *part_mat_id || snapshot.world_shader == id) { continue; }
                            ShaderGraph graph;
                            const auto emission = graph.add_node(psycles::compiler::node_type::emission, "first_surface");
                            expect(graph.set_input(emission, "Strength", SocketValue::floating(0.0f)),
                                   "First-surface probe emission setup failed");
                            graph.set_root(ShaderDomain::surface, OutputRef{emission, "Closure"});
                            material.shader = std::move(graph);
                        }
                    }
                    if (probe == IdentityProbe::separate_off_camera) {
                        // Attribution control for the six partially overlapping, coplanar
                        // off-camera emitters in this synthetic scene.
                        auto control = std::make_shared<InstancedPartitionSet>(*snapshot.partitioned_instances);
                        unsigned moved = 0;
                        const float unit = paged_source.stage_space().meters_per_unit;
                        for (auto &page : control->cells) {
                            float max_shift = 0.0f;
                            for (unsigned i = 0; i != page.record_count; ++i) {
                                auto &record = control->records[page.first_record + i];
                                if (record.global_id >= 18u && record.global_id <= 23u) {
                                    expect(std::abs(record.transform_3x4[3] - 7.5f * unit) < 1.e-4f * unit,
                                           "Coplanar diagnostic selected the wrong emitter");
                                    const float shift = unit * 0.02f * (1u + record.global_id - 18u);
                                    record.transform_3x4[3] += shift;
                                    max_shift = std::max(max_shift, shift);
                                    ++moved;
                                }
                            }
                            page.bounds_max.x += max_shift;
                        }
                        expect(moved == 6u, "Coplanar diagnostic requires six emitters");
                        snapshot.partitioned_instances = std::move(control);
                    }
                    auto compiled = rt.compile_scene(snapshot);
                    expect(compiled.ok() && compiled.scene, "Subpage identity control compile failed");
                    auto session = rt.create_session(*compiled.scene, rset_b);
                    expect(session != nullptr, "Subpage identity control session failed");
                    return render_frame(*session, rset_b, 8u);
                };
                const auto coarse_ids = identity_pixels(backend_part_s16, coarse_source.database(), false);
                const auto paged_ids = identity_pixels(backend_part_s1, paged_source.database(), true);
                const auto id_error = rgb_max_abs_diff(coarse_ids, paged_ids);
                if (id_error >= 1.0e-5) {
                    unsigned different = 0u;
                    for (unsigned i = 0; i < 4096u; ++i) {
                        if (std::abs(coarse_ids[i*4u] - paged_ids[i*4u]) > 1.0e-5f && ++different <= 12u) {
                            std::cerr << "Subpage random (" << i%64u << ',' << i/64u << ") red "
                                      << coarse_ids[i*4u] << " vs " << paged_ids[i*4u] << '\n';
                        }
                    }
                    const auto coarse_camera = identity_pixels(backend_part_s16, coarse_source.database(), false, IdentityProbe::first_surface);
                    const auto paged_camera = identity_pixels(backend_part_s1, paged_source.database(), true, IdentityProbe::first_surface);
                    std::cerr << "Subpage random RGB max first surface " << rgb_max_abs_diff(coarse_camera, paged_camera)
                              << ", full-transport changed red pixels " << different << '\n';
                    const auto coarse_split = identity_pixels(backend_part_s16, coarse_source.database(), false, IdentityProbe::separate_off_camera);
                    const auto paged_split = identity_pixels(backend_part_s1, paged_source.database(), true, IdentityProbe::separate_off_camera);
                    std::cerr << "Subpage random RGB max with separated off-camera emitters "
                              << rgb_max_abs_diff(coarse_split, paged_split) << '\n';
                }
                expect(std::all_of(coarse_ids.begin(), coarse_ids.end(), finite) &&
                           std::all_of(paged_ids.begin(), paged_ids.end(), finite) && id_error < 1.0e-5,
                       "Object Info Random changed across the subpage boundary: " + std::to_string(id_error));
                std::cout << "[PASS] subpage placement identity: coarse vs streamed RGB max=" << id_error << '\n';
            }

            std::cout << "[Test I Parity B] slots1=" << *b_s1_stats << " slots16=" << *b_s16_stats
                      << " finite_pixel_pairs=" << img_b_s1.size() / 4u
                      << " rgb_max_abs_diff=" << parity_b_max << " distinct_rand=" << distinct_r.size() << '\n';
            expect(parity_a_rmse < 1.0e-3,
                   "Test I Parity A (Unpartitioned vs slots=1) RMSE exceeded threshold: rmse=" +
                       std::to_string(parity_a_rmse) + " mad=" + std::to_string(parity_a_mad) +
                       " max=" + std::to_string(parity_a_max));
            std::cout << "[PASS] ooc_instance_partition_parity (" << backend << "): cells=" << stats_cells
                      << " loads=" << stats_loads << " evictions=" << stats_evictions
                      << " parityA_rmse=" << parity_a_rmse
                      << " parityA_max=" << parity_a_max
                      << " parityB_max=" << parity_b_max
                      << " distinct_rand=" << distinct_r.size() << "\n";
        }

#if defined(PSYCLES_HAS_PTEX)
        test_dense_displaced_cage(tmp_dir);
        if (test_partitions) test_partitioned_ptex_face_offsets(tmp_dir, device);
#endif

        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        std::cout << "[PASS] openusd_stage_loader (" << backend
                  << "): lum=" << mean_lum(open_frame) << "\n";
    }
#endif
    return 0;
}
