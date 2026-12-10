#include <psycles/compiler/core_nodes.h>
#include <psycles/contract/render.h>
#include <psycles/contract/scene.h>
#include <psycles/frontend_usd/usd_scene_loader.h>
#include <psycles/frontend_usd/usd_space.h>
#include <psycles/io/image.h>
#include <psycles/luisa/path_tracer.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <luisa/runtime/context.h>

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
    expect(usd.snapshot().instances.size() == 5u,
           "expected 5 instances (BackWall + GlassBlock + AccentStrand + 2 PointInstancer)");

    luisa::compute::Context context{argv[0]};
    auto device = context.create_device(backend);
    LuisaPathTracerOptions options;
    options.scheduler = (backend == "fallback" || backend == "simd")
                            ? LuisaPathScheduler::megakernel
                            : LuisaPathScheduler::wavefront_staged;
    options.wavefront_frame_capacity = 4096u;
    LuisaPathTracerBackend renderer{std::move(device), options};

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

        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        std::cout << "[PASS] openusd_stage_loader (" << backend
                  << "): lum=" << mean_lum(open_frame) << "\n";
    }
#endif
    return 0;
}
