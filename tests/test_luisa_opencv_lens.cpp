#include "cornell_scene.h"

#include <psycles/core/constants.h>
#include <psycles/core/device/pack.h>
#include <psycles/io/image.h>
#include <psycles/render/lenses/lens.h>
#include <psycles/render/lenses/table.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/render/sensors/pixel_filter.h>
#include <psycles/scene/camera.h>
#include <psycles/scene/scene.h>

#include "../src/render/sensors/camera.h"
#include "../src/render/world/types.h"

#include <luisa/dsl/syntax.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace luisa::compute;
using namespace psycles;
using namespace psycles::render::detail;

[[nodiscard]] bool check(bool cond, const char *msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << '\n';
        return false;
    }
    return true;
}

[[nodiscard]] std::pair<double, double> forward_opencv_pinhole(
    const scene::OpenCvPinholeCoefficients &c,
    double sx, double sy,
    double x, double y) {
    const double r2 = x * x + y * y;
    const double k1 = c.distortion[0], k2 = c.distortion[1];
    const double p1 = c.distortion[2], p2 = c.distortion[3];
    const double k3 = c.distortion[4], k4 = c.distortion[5];
    const double k5 = c.distortion[6], k6 = c.distortion[7];
    const double radial =
        (1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))) /
        (1.0 + r2 * (k4 + r2 * (k5 + r2 * k6)));
    const double xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    const double yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    return {c.fx * sx * xd + c.cx * sx, c.fy * sy * yd + c.cy * sy};
}

[[nodiscard]] std::pair<double, double> forward_equidistant(
    const scene::EquidistantCoefficients &c,
    double sx, double sy,
    double dx, double dy, double dz) {
    const double r = std::hypot(dx, -dy);
    const double theta = std::atan2(r, -dz);
    const double t2 = theta * theta;
    const double t4 = t2 * t2;
    const double t6 = t4 * t2;
    const double t8 = t4 * t4;
    const double theta_d = theta * (1.0 + c.distortion[0] * t2 + c.distortion[1] * t4 +
                                    c.distortion[2] * t6 + c.distortion[3] * t8);
    const double scale = (r > 1.0e-12) ? (theta_d / r) : 1.0;
    const double xd = dx * scale;
    const double yd = (-dy) * scale;
    return {c.fx * sx * xd + c.cx * sx, c.fy * sy * yd + c.cy * sy};
}

[[nodiscard]] bool test_host_validation_and_table() {
    scene::CameraModelDesc m{};
    m.kind = scene::CameraModelKind::opencv_pinhole;
    if (!check(!m.opencv_pinhole.valid(), "default OpenCV pinhole must be invalid")) return false;
    if (!check(render::lenses::calibration_words(m) == 0u, "invalid model has 0 words")) return false;

    m.opencv_pinhole = {
        .width = 640u, .height = 480u,
        .fx = 520.0f, .fy = 515.0f, .cx = 318.5f, .cy = 242.0f,
        .distortion = {-0.28f, 0.11f, 0.002f, -0.003f, -0.02f, 0.04f, -0.01f, 0.005f}};
    if (!check(m.opencv_pinhole.valid(), "valid OpenCV pinhole")) return false;
    if (!check(render::lenses::calibration_words(m) == render::lenses::opencv_pinhole_words,
               "opencv_pinhole word count")) return false;
    if (!check(render::lenses::calibration_bytes(m) ==
                   sizeof(float) * render::lenses::opencv_pinhole_words,
               "opencv_pinhole byte count")) return false;

    std::vector<float> buf;
    render::lenses::append_calibration(m, buf);
    if (!check(buf.size() == 14u && buf[0] == 640.0f && buf[2] == 520.0f && buf[13] == 0.005f,
               "opencv_pinhole table layout")) return false;

    // Non-finite distortion must be rejected.
    auto bad = m.opencv_pinhole;
    bad.distortion[3] = std::numeric_limits<float>::quiet_NaN();
    if (!check(!bad.valid(), "NaN distortion rejected")) return false;

    scene::CameraModelDesc eq{};
    eq.kind = scene::CameraModelKind::equidistant;
    eq.equidistant = {
        .width = 320u, .height = 240u,
        .fx = 120.0f, .fy = 120.0f, .cx = 160.0f, .cy = 120.0f,
        .distortion = {0.06f, -0.02f, 0.008f, -0.002f}};
    if (!check(eq.equidistant.valid(), "valid equidistant")) return false;
    if (!check(render::lenses::calibration_words(eq) == render::lenses::equidistant_words,
               "equidistant word count")) return false;
    buf.clear();
    render::lenses::append_calibration(eq, buf);
    if (!check(buf.size() == 10u && buf[0] == 320.0f && buf[9] == -0.002f,
               "equidistant table layout")) return false;

    // Non-perspective projection must throw from LensPlugin::support().
    scene::CameraDesc ortho{};
    ortho.projection = scene::CameraProjection::orthographic;
    ortho.model = m;
    bool threw = false;
    try {
        auto plugin = render::LensRegistry::instance().find("opencv_pinhole");
        if (!check(plugin != nullptr, "opencv_pinhole registered")) return false;
        (void)plugin->support(ortho);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    if (!check(threw, "opencv_pinhole rejects orthographic camera")) return false;

    // SceneDatabase validation rejects invalid calibration.
    scene::SceneDatabase db;
    scene::CameraDesc bad_cam{};
    bad_cam.name = "bad_opencv";
    bad_cam.model.kind = scene::CameraModelKind::opencv_pinhole;
    scene::SceneDelta d;
    d.emplace<scene::UpsertCamera>(scene::CameraId{1u}, bad_cam);
    const auto applied = db.apply(d);
    if (!check(!applied.committed, "SceneDatabase rejects invalid opencv_pinhole camera")) return false;

    return true;
}

[[nodiscard]] bool test_opencv_pinhole_rays(Device &device, Stream &stream) {
    scene::CameraDesc desc{};
    desc.name = "opencv_cam";
    desc.model.kind = scene::CameraModelKind::opencv_pinhole;
    desc.model.opencv_pinhole = {
        .width = 640u, .height = 480u,
        .fx = 520.0f, .fy = 510.0f, .cx = 316.0f, .cy = 244.0f,
        .distortion = {-0.26f, 0.09f, 0.0018f, -0.0024f, -0.018f, 0.035f, -0.009f, 0.004f}};
    desc.near_clip = 0.1f;
    desc.far_clip = 100.0f;
    desc.focal_distance = 3.0f;
    desc.aperture_blades = 6u;
    desc.aperture_rotation = 0.15f;

    std::vector<float> table_host(render::sensors::pixel_filter_table_size);
    for (std::size_t i = 0u; i < table_host.size(); ++i) {
        table_host[i] = static_cast<float>(i) / static_cast<float>(table_host.size() - 1u);
    }
    render::lenses::append_calibration(desc.model, table_host);
    auto table_buf = device.create_buffer<float>(table_host.size());
    stream << table_buf.copy_from(table_host.data()) << synchronize();

    auto out_buf = device.create_buffer<luisa::float4>(6u);

    for (const auto [render_w, render_h] :
         std::array<std::pair<std::uint32_t, std::uint32_t>, 2>{{{640u, 480u}, {320u, 240u}}}) {
        const double sx = static_cast<double>(render_w) / 640.0;
        const double sy = static_cast<double>(render_h) / 480.0;
        for (const bool dof : {false, true}) {
            desc.aperture_radius = dof ? 0.04f : 0.0f;
            RenderKernelParameters p{};
            p.full_width = render_w;
            p.full_height = render_h;
            p.camera_transform = core::device::pack(Mat4f{});
            p.camera_near = desc.near_clip;
            p.camera_far = desc.far_clip;
            p.camera_focal_distance = desc.focal_distance;
            p.camera_aperture_radius = desc.aperture_radius;
            p.camera_inv_aperture_ratio = 0.85f;
            p.camera_differential_scale = 1.0f;

            const auto cam_prog = bind_camera(desc, false, render_w, render_h);
            Kernel1D<RenderKernelParameters, luisa::float2, Buffer<float>, Buffer<luisa::float4>> k =
                [cam_prog](Var<RenderKernelParameters> params, Float2 raster,
                           BufferFloat table, BufferFloat4 out) {
                    const UInt i = dispatch_id().x;
                    const UInt x = cast<unsigned>(floor(raster.x)) + select(0u, 1u, i == 1u);
                    const UInt y = cast<unsigned>(floor(raster.y)) + select(0u, 1u, i == 2u);
                    const Float fx_frac = raster.x - floor(raster.x);
                    const Float fy_frac = 1.0f - (raster.y - floor(raster.y));
                    CameraDimensionSample draw{
                        params.full_height - 1u - y, UInt{0u},
                        make_float2(fx_frac, fy_frac), make_float3(0.25f, 0.72f, 0.37f)};
                    const auto ray = construct_camera_ray(
                        cam_prog, table, params, x, y, draw, UInt{0u});
                    out.write(2u * i, make_float4(ray.ray->origin(), ray.differential_position));
                    out.write(2u * i + 1u, make_float4(ray.ray->direction(), ray.differential_direction));
                };
            auto shader = device.compile(k);

            const std::array<float, 4> us = {
                static_cast<float>(0.10 * render_w), static_cast<float>(0.35 * render_w),
                static_cast<float>(0.50 * render_w), static_cast<float>(0.88 * render_w)};
            const std::array<float, 3> vs = {
                static_cast<float>(0.12 * render_h), static_cast<float>(0.50 * render_h),
                static_cast<float>(0.86 * render_h)};
            for (const float u : us) {
                for (const float v : vs) {
                    std::array<luisa::float4, 6u> a{};
                    stream << shader(p, luisa::make_float2(u, v), table_buf, out_buf).dispatch(3u)
                           << out_buf.copy_to(a.data()) << synchronize();
                    // Intersect focal plane z = -focal_distance to test both pinhole & DoF.
                    const double t_foc = (-static_cast<double>(desc.focal_distance) - a[0].z) / a[1].z;
                    const double fx_pt = a[0].x + t_foc * a[1].x;
                    const double fy_pt = a[0].y + t_foc * a[1].y;
                    const double x_norm = fx_pt / static_cast<double>(desc.focal_distance);
                    const double y_norm = -fy_pt / static_cast<double>(desc.focal_distance);
                    const auto [u_proj, v_proj] = forward_opencv_pinhole(
                        desc.model.opencv_pinhole, sx, sy, x_norm, y_norm);
                    const double reproj_err = std::hypot(u_proj - u, v_proj - v);
                    if (!(reproj_err < 1.0e-3)) {
                        std::cerr << "[FAIL] opencv_pinhole reproj err=" << reproj_err
                                  << " px at (" << u << ", " << v << ") dof=" << dof << '\n';
                        return false;
                    }
                    // Verify near-plane offset matches camera_near.
                    if (!dof && !(std::abs(-a[0].z - desc.near_clip) < 1.0e-5)) {
                        std::cerr << "[FAIL] opencv_pinhole near clip mismatch: z=" << a[0].z << '\n';
                        return false;
                    }
                    // Verify 1-pixel ray differentials match exact neighbors.
                    for (unsigned k_idx = 0u; k_idx < 2u; ++k_idx) {
                        const auto dist = [&](unsigned off) {
                            return std::hypot(
                                a[k_idx].x - a[k_idx + off].x,
                                a[k_idx].y - a[k_idx + off].y,
                                a[k_idx].z - a[k_idx + off].z);
                        };
                        const double expected = 0.5 * (dist(2u) + dist(4u));
                        if (!(std::abs(a[k_idx].w - expected) < 2.0e-5)) {
                            std::cerr << "[FAIL] opencv_pinhole differential mismatch: got="
                                      << a[k_idx].w << " expected=" << expected << '\n';
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

[[nodiscard]] bool test_equidistant_rays(Device &device, Stream &stream) {
    const std::array<std::array<float, 4>, 2> dist_cases{{
        {0.0f, 0.0f, 0.0f, 0.0f},             // Pure equidistant (179 deg FOV)
        {0.06f, -0.02f, 0.008f, -0.002f},     // Kannala-Brandt 4-parameter fisheye
    }};

    std::vector<float> filter_host(render::sensors::pixel_filter_table_size);
    for (std::size_t i = 0u; i < filter_host.size(); ++i) {
        filter_host[i] = static_cast<float>(i) / static_cast<float>(filter_host.size() - 1u);
    }
    auto out_buf = device.create_buffer<luisa::float4>(6u);

    for (const auto &dist_coeffs : dist_cases) {
        scene::CameraDesc desc{};
        desc.name = "fisheye_cam";
        desc.model.kind = scene::CameraModelKind::equidistant;
        desc.model.equidistant = {
            .width = 320u, .height = 240u,
            // f = 102 px => at r = 158 px, theta ~= 1.549 rad (~177.5 deg full FOV)
            .fx = 102.0f, .fy = 102.0f, .cx = 160.0f, .cy = 120.0f,
            .distortion = dist_coeffs};
        desc.near_clip = 0.1f;
        desc.far_clip = 100.0f;
        desc.focal_distance = 2.5f;
        desc.aperture_blades = 5u;
        desc.aperture_rotation = 0.2f;

        std::vector<float> table_host(filter_host.begin(), filter_host.end());
        render::lenses::append_calibration(desc.model, table_host);
        auto table_buf = device.create_buffer<float>(table_host.size());
        stream << table_buf.copy_from(table_host.data()) << synchronize();

        for (const bool dof : {false, true}) {
            desc.aperture_radius = dof ? 0.03f : 0.0f;
            RenderKernelParameters p{};
            p.full_width = 320u;
            p.full_height = 240u;
            p.camera_transform = core::device::pack(Mat4f{});
            p.camera_near = desc.near_clip;
            p.camera_far = desc.far_clip;
            p.camera_focal_distance = desc.focal_distance;
            p.camera_aperture_radius = desc.aperture_radius;
            p.camera_inv_aperture_ratio = 1.0f;
            p.camera_differential_scale = 1.0f;

            const auto cam_prog = bind_camera(desc, false, 320u, 240u);
            Kernel1D<RenderKernelParameters, luisa::float2, Buffer<float>, Buffer<luisa::float4>> k =
                [cam_prog](Var<RenderKernelParameters> params, Float2 raster,
                           BufferFloat table, BufferFloat4 out) {
                    const UInt i = dispatch_id().x;
                    const UInt x = cast<unsigned>(floor(raster.x)) + select(0u, 1u, i == 1u);
                    const UInt y = cast<unsigned>(floor(raster.y)) + select(0u, 1u, i == 2u);
                    const Float fx_frac = raster.x - floor(raster.x);
                    const Float fy_frac = 1.0f - (raster.y - floor(raster.y));
                    CameraDimensionSample draw{
                        params.full_height - 1u - y, UInt{0u},
                        make_float2(fx_frac, fy_frac), make_float3(0.19f, 0.63f, 0.44f)};
                    const auto ray = construct_camera_ray(
                        cam_prog, table, params, x, y, draw, UInt{0u});
                    out.write(2u * i, make_float4(ray.ray->origin(), ray.differential_position));
                    out.write(2u * i + 1u, make_float4(ray.ray->direction(), ray.differential_direction));
                };
            auto shader = device.compile(k);

            const std::array<std::pair<float, float>, 5> pts{{
                {160.0f, 120.0f},  // optical axis
                {210.5f, 95.25f},  // moderate angle
                {60.25f, 180.5f},  // wide angle
                {2.5f, 120.0f},    // ~177 deg horizontal limb
                {160.0f, 5.5f},    // vertical limb
            }};
            for (const auto [u, v] : pts) {
                std::array<luisa::float4, 6u> a{};
                stream << shader(p, luisa::make_float2(u, v), table_buf, out_buf).dispatch(3u)
                       << out_buf.copy_to(a.data()) << synchronize();
                if (!dof) {
                    const auto [u_proj, v_proj] = forward_equidistant(
                        desc.model.equidistant, 1.0, 1.0, a[1].x, a[1].y, a[1].z);
                    const double err = std::hypot(u_proj - u, v_proj - v);
                    if (!(err < 1.0e-3)) {
                        std::cerr << "[FAIL] equidistant reproj err=" << err
                                  << " px at (" << u << ", " << v << ")\n";
                        return false;
                    }
                } else {
                    // Intersect focus sphere of radius focal_distance around origin.
                    const double ox = a[0].x, oy = a[0].y, oz = a[0].z;
                    const double dx = a[1].x, dy = a[1].y, dz = a[1].z;
                    const double b_dot = ox * dx + oy * dy + oz * dz;
                    const double c_val = (ox * ox + oy * oy + oz * oz) -
                                         static_cast<double>(desc.focal_distance) * desc.focal_distance;
                    const double disc = b_dot * b_dot - c_val;
                    if (!(disc >= 0.0)) return false;
                    const double t_sph = -b_dot + std::sqrt(disc);
                    const double px = ox + t_sph * dx;
                    const double py = oy + t_sph * dy;
                    const double pz = oz + t_sph * dz;
                    const double plen = std::hypot(px, std::hypot(py, pz));
                    const auto [u_proj, v_proj] = forward_equidistant(
                        desc.model.equidistant, 1.0, 1.0, px / plen, py / plen, pz / plen);
                    const double err = std::hypot(u_proj - u, v_proj - v);
                    if (!(err < 1.0e-3)) {
                        std::cerr << "[FAIL] equidistant DoF reproj err=" << err
                                  << " px at (" << u << ", " << v << ")\n";
                        return false;
                    }
                }
                for (unsigned k_idx = 0u; k_idx < 2u; ++k_idx) {
                    const auto dist = [&](unsigned off) {
                        return std::hypot(
                            a[k_idx].x - a[k_idx + off].x,
                            a[k_idx].y - a[k_idx + off].y,
                            a[k_idx].z - a[k_idx + off].z);
                    };
                    const double expected = 0.5 * (dist(2u) + dist(4u));
                    if (!(std::abs(a[k_idx].w - expected) < 2.0e-5)) {
                        std::cerr << "[FAIL] equidistant differential mismatch: got="
                                  << a[k_idx].w << " expected=" << expected << '\n';
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

[[nodiscard]] bool test_end_to_end_engine_render(Device &device) {
    auto snapshot = psycles::test_support::cornell::make_cornell_box(false, false);
    const auto cam_id = *snapshot.active_camera;
    auto &cam = snapshot.cameras.at(cam_id);
    cam.model.kind = scene::CameraModelKind::opencv_pinhole;
    cam.model.opencv_pinhole = {
        .width = 32u, .height = 32u,
        .fx = 28.0f, .fy = 28.0f, .cx = 16.0f, .cy = 16.0f,
        .distortion = {-0.22f, 0.08f, 0.002f, -0.002f, 0.0f, 0.0f, 0.0f, 0.0f}};

    // Coefficient-only edits must preserve the compiled CameraProgram key.
    const auto prog_a = bind_camera(cam, false, 32u, 32u);
    auto cam_mod = cam;
    cam_mod.model.opencv_pinhole.distortion[0] = -0.05f;
    const auto prog_b = bind_camera(cam_mod, false, 32u, 32u);
    if (!check(prog_a == prog_b, "opencv_pinhole coefficient edit must not recompile kernel")) {
        return false;
    }

    render::EngineConfig cfg{};
    cfg.scheduler = render::PathScheduler::megakernel;
    render::Engine engine{device, cfg};
    auto compiled = engine.compile_scene(snapshot);
    if (!check(compiled.ok() && compiled.scene != nullptr, "compile cornell with opencv_pinhole")) {
        return false;
    }

    scene::RenderSettings settings{};
    settings.full_extent = {32u, 32u};
    settings.passes = {{.kind = scene::PassKind::combined, .name = "Combined", .channels = 4u}};
    auto session = engine.create_session(*compiled.scene, settings);
    if (!check(session != nullptr, "create_session for opencv_pinhole")) return false;

    auto render_mean_luma = [&](scene::RenderSession &s) -> double {
        psycles::io::MemoryOutputSink sink;
        if (!s.render_samples({.first = 0u, .count = 4u, .offset = 0u, .total = 4u}, sink)) {
            return -1.0;
        }
        const auto *col = sink.find(scene::PassKind::combined);
        if (!col || col->pixels.size() != 4u * 32u * 32u) return -1.0;
        double sum = 0.0;
        for (std::size_t i = 0u; i < 32u * 32u; ++i) {
            sum += 0.2126 * col->pixels[4u * i] +
                   0.7152 * col->pixels[4u * i + 1u] +
                   0.0722 * col->pixels[4u * i + 2u];
        }
        return sum / (32.0 * 32.0);
    };

    const double lum_pinhole = render_mean_luma(*session);
    if (!check(lum_pinhole > 0.02, "opencv_pinhole cornell render produced dark/invalid image")) {
        return false;
    }

    // Update coefficients via SceneDelta -> must refresh calibration table without recompiling.
    const auto builds_before = session->executor_build_count();
    scene::SceneDelta d_mod;
    d_mod.base_revision = snapshot.revision;
    snapshot.cameras.at(cam_id).model.opencv_pinhole.distortion = {
        0.15f, -0.05f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    snapshot.revision += 1u;
    d_mod.emplace<scene::UpsertCamera>(cam_id, snapshot.cameras.at(cam_id));
    const auto upd = compiled.scene->apply_delta(
        snapshot, d_mod, static_cast<std::uint64_t>(scene::SceneChange::cameras));
    if (!check(upd.updated, "apply_delta for opencv_pinhole coeff change")) {
        return false;
    }
    const double lum_pinhole_2 = render_mean_luma(*session);
    if (!check(lum_pinhole_2 > 0.02, "opencv_pinhole updated render produced dark/invalid image")) {
        return false;
    }
    if (!check(session->executor_build_count() == builds_before,
               "opencv_pinhole coefficient update unexpectedly recompiled kernel")) {
        return false;
    }

    // Switch to equidistant fisheye on the same scene and verify render.
    scene::SceneDelta d_eq;
    d_eq.base_revision = snapshot.revision;
    snapshot.cameras.at(cam_id).model.kind = scene::CameraModelKind::equidistant;
    snapshot.cameras.at(cam_id).model.equidistant = {
        .width = 32u, .height = 32u, .fx = 14.0f, .fy = 14.0f, .cx = 16.0f, .cy = 16.0f};
    snapshot.revision += 1u;
    d_eq.emplace<scene::UpsertCamera>(cam_id, snapshot.cameras.at(cam_id));
    const auto upd_eq = compiled.scene->apply_delta(
        snapshot, d_eq, static_cast<std::uint64_t>(scene::SceneChange::cameras));
    if (!check(upd_eq.updated, "apply_delta to equidistant")) {
        return false;
    }
    const double lum_eq = render_mean_luma(*session);
    if (!check(lum_eq > 0.02, "equidistant cornell render produced dark/invalid image")) {
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    if (!test_host_validation_and_table()) { return EXIT_FAILURE; }
    const std::string backend = argc > 1 ? argv[1] : "fallback";
    Context context{argv[0]};
    Device device = context.create_device(backend);
    Stream stream = device.create_stream();
    if (!test_opencv_pinhole_rays(device, stream)) { return EXIT_FAILURE; }
    if (!test_equidistant_rays(device, stream)) { return EXIT_FAILURE; }
    if (!test_end_to_end_engine_render(device)) { return EXIT_FAILURE; }
    std::cout << "[PASS] opencv_pinhole & equidistant LensPlugin (" << backend << ")\n";
    return EXIT_SUCCESS;
}
