#include <psycles/contract/render.h>
#include <psycles/contract/scene.h>
#include <psycles/frontend_usd/usd_scene_loader.h>
#include <psycles/frontend_usd/usd_space.h>
#include <psycles/io/image.h>
#include <psycles/luisa/path_tracer.h>

#include <cmath>
#include <cstdint>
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
    return 0;
}
