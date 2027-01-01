#include "usd_import_fixture.h"

#include <utility>

namespace {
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
    using namespace psycles::test_support::usd_import;
    const std::string backend = argc > 1 ? argv[1] : "fallback";

    UsdSceneSession ri;
    const auto ri_result = ri.load_usda_string(R"usda(#usda 1.0
def Material "Glass" {
    token outputs:ri:surface.connect = </Glass/S.outputs:bxdf_out>
    def Shader "S" {
        uniform token info:id = "PxrSurface"
    }
}
def Material "Mist" {
    token outputs:ri:volume.connect = </Mist/V.outputs:bxdf_out>
    def Shader "V" {
        uniform token info:id = "PxrVolume"
        float inputs:densityFloat = 0.5
    }
}
)usda");
    expect(ri_result.ok && ri.find_material("/Glass") && ri.find_material("/Mist"),
           "USDA must resolve RenderMan surface and volume outputs");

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
    EngineConfig options;
    const auto execution = psycles::platform::execution_policy(device);
    options.scheduler = execution.is_cpu()
                            ? PathScheduler::megakernel
                            : PathScheduler::wavefront_staged;
    options.wavefront_frame_capacity = 4096u;
    Engine renderer{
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
    settings.integrator.spectrum.plugin_name = "xyz3";

    auto session = renderer.create_session(*compiled.scene, settings);
    expect(session != nullptr, "create_session failed");
    expect(session->executor_build_count() == 1u,
           "initial executor_build_count != 1");

    const auto frame0 = render_frame(*session, settings);
    expect(mean_lum(frame0) > 0.03, "initial USD render unexpectedly dark");

    {
        UsdSceneSession once;
        expect(once.load_usda_string(kTestUsdaScene).ok, "one-shot USDA import");
        const auto id = once.find_instance("/World/GlassBlock");
        expect(id.has_value() && !once.snapshot().geometries.empty(), "missing test geometry");
        const auto mesh_id = once.snapshot().geometries.begin()->first;
        const auto *positions = once.snapshot().geometries.at(mesh_id).positions.data();
        const auto *keys = once.snapshot().curve_geometries.begin()->second.keys.data();
        auto snapshot = std::move(once).take_snapshot();
        expect(positions && keys && snapshot.geometries.at(mesh_id).positions.data() == positions &&
                   snapshot.curve_geometries.begin()->second.keys.data() == keys,
               "consuming the session copied mesh or curve storage");
        expect(once.snapshot().revision == 0u && once.snapshot().geometries.empty() &&
                   !once.find_instance("/World/GlassBlock"),
               "consumed USD session retained stale prim bindings");
        expect(once.load_usda_string(kTestUsdaScene).ok &&
                   once.find_instance("/World/GlassBlock") == id, "reload consumed USD session");
        auto owned = renderer.compile_owned_scene(
            std::make_shared<SceneSnapshot>(std::move(snapshot)), settings);
        expect(owned.ok() && owned.scene != nullptr, "one-shot USD compile");
        auto view = renderer.create_session(*owned.scene, settings);
        expect(view != nullptr, "one-shot USD session");
        const auto frame = render_frame(*view, settings);
        expect(rgb_max_abs_diff(frame0, frame) <= 2.e-6,
               "one-shot USD transfer changed the rendered image");
    }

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

    std::cout << "[PASS] usd_import (" << backend
              << "): lum0=" << mean_lum(frame0)
              << " lum2=" << mean_lum(frame2)
              << " parity_diff=" << parity_diff << "\n";

#ifdef PSYCLES_HAS_OPENUSD
    {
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
                const psycles::test_support::NativeExrFixture env{true, true};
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

            // Force in-memory HDR transcoding via a non-EXR/HDR dome light
            // container (.pfm) and verify the generated EXR omits wall-clock
            // capture time so the persistent VT key stays stable.
            {
                std::ofstream out(tmp_dir / "input.pfm", std::ios::binary);
                out << "PF\n4 2\n-1.0\n";
                const std::array<float, 24u> pixels{0.25f, 0.5f, 2.0f};
                out.write(reinterpret_cast<const char *>(pixels.data()), sizeof(pixels));
            }
            const auto hdr = tmp_dir / "generated_hdr.usda";
            std::ofstream{hdr} << "#usda 1.0\ndef Camera \"Eye\" {}\n"
                << "def DomeLight \"Sky\" {\n    asset inputs:texture:file = @input.pfm@\n}\n";
            UsdSceneSession converted;
            expect(converted.load_usd_file(hdr, options).ok, "failed to import HDR texture");
            const auto &generated = converted.database().snapshot().images;
            expect(generated.size() == 1u, "expected one transcoded image");
            const auto &page = generated.begin()->second;
            expect(page.width == 4u && page.height == 2u && page.source_format == "exr" &&
                       !page.encoded_data.empty(), "expected a transcoded in-memory EXR");
            const std::string_view bytes{
                reinterpret_cast<const char *>(page.encoded_data.data()), page.encoded_data.size()};
            expect(bytes.find(std::string_view{"capDate\0string\0", 15u}) == std::string_view::npos,
                   "generated EXR capture time invalidates the persistent VT key");
            std::cout << "[PASS] stable_generated_exr_source\n";

            // Verify fast header probing for PNG and parallel UDIM tile probing.
            {
                const auto udim_dir = tmp_dir / "udim_fast_probe";
                std::filesystem::create_directories(udim_dir);
                // Minimal 24-byte PNG header with 1234x567 IHDR dimensions.
                const auto write_fake_png_hdr = [](const std::filesystem::path &p,
                                                   std::uint32_t w, std::uint32_t h) {
                    const std::array<unsigned char, 24u> hdr{
                        0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A,
                        0, 0, 0, 13, 'I', 'H', 'D', 'R',
                        static_cast<unsigned char>((w >> 24u) & 0xFFu),
                        static_cast<unsigned char>((w >> 16u) & 0xFFu),
                        static_cast<unsigned char>((w >> 8u) & 0xFFu),
                        static_cast<unsigned char>(w & 0xFFu),
                        static_cast<unsigned char>((h >> 24u) & 0xFFu),
                        static_cast<unsigned char>((h >> 16u) & 0xFFu),
                        static_cast<unsigned char>((h >> 8u) & 0xFFu),
                        static_cast<unsigned char>(h & 0xFFu)};
                    std::ofstream f(p, std::ios::binary);
                    f.write(reinterpret_cast<const char *>(hdr.data()), hdr.size());
                };
                for (std::uint32_t i = 0u; i < 12u; ++i) {
                    write_fake_png_hdr(
                        udim_dir / ("tile." + std::to_string(1001u + i) + ".png"),
                        100u + i, 200u + i);
                }
                const auto udim_usda = udim_dir / "udim.usda";
                auto udim_stage = stage;
                udim_stage.replace(udim_stage.find("sky_env.ppm"),
                                   std::string_view{"sky_env.ppm"}.size(),
                                   "tile.<UDIM>.png");
                std::ofstream{udim_usda} << udim_stage;
                UsdSceneSession udim_session;
                expect(udim_session.load_usd_file(udim_usda, options).ok,
                       "failed to import parallel-probed PNG UDIM tiles");
                const auto &udim_images = udim_session.database().snapshot().images;
                expect(udim_images.size() == 1u, "expected one UDIM image");
                const auto &udim_img = udim_images.begin()->second;
                expect(udim_img.udim && udim_img.udim->tiles.size() == 12u,
                       "expected 12 probed UDIM tiles");
                for (std::uint32_t i = 0u; i < 12u; ++i) {
                    const auto &t = udim_img.udim->tiles[i];
                    expect(!t.load_failed && t.tile_id == 1001u + i &&
                               t.width == 100u + i && t.height == 200u + i &&
                               t.encoded_data.empty(),
                           "UDIM fast header probe mismatch");
                }
                std::cout << "[PASS] fast_header_and_parallel_udim_probe\n";
            }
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

        exercise_primvars_and_instances(tmp_dir, renderer);
        exercise_volumes_and_lighting(tmp_dir, renderer, execution.is_scalar_cpu());

        // Test I: Forced-eviction max_resident_slots=1 wavefront-staged parity test
        // covering primary/multi-bounce self-exclusion, negative scale, glass refraction,
        // joined NEE off-frustum shadow, VolumeDirectLight off-frustum shadow,
        // Texture Coordinate (Object), Object Info (Location & Random).
        const auto *portable = std::getenv("PSYCLES_TEST_PORTABLE_PARTITIONS");
        const bool has_static_tlas =
            execution.is_gpu() && luisa::compute::Accel::query_static_sizes(device, 1u).host_bytes != 0u;
        const bool test_partitions = execution.is_gpu() &&
            (has_static_tlas || (portable && std::string_view{portable} == "1") ||
             luisa::compute::Accel::query_dynamic_sizes(device, 1u, false, false, false).storage_bytes != 0u);
        if (test_partitions) {
            exercise_partition_parity(tmp_dir, device, options, backend, has_static_tlas);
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
