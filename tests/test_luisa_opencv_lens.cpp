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

#ifdef PSYCLES_HAS_USD_IMPORT
#include <psycles/bridge/usd/import/scene_loader.h>
#endif

#include "../src/render/sensors/camera.h"
#include "../src/render/world/types.h"

#include <luisa/dsl/syntax.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace luisa::compute;
using namespace psycles;
using namespace psycles::render::detail;

[[nodiscard]] bool check(bool cond, std::string_view msg) {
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
    return {c.fx * sx * xd + (c.cx + 0.5) * sx, c.fy * sy * yd + (c.cy + 0.5) * sy};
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
    return {c.fx * sx * xd + (c.cx + 0.5) * sx, c.fy * sy * yd + (c.cy + 0.5) * sy};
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
    if (!check(buf.size() == 15u && buf[0] == 640.0f && buf[2] == 520.0f &&
                   buf[13] == 0.005f && buf[14] > 0.5f,
               "opencv_pinhole table layout and principal radius bound")) return false;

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
    if (!check(buf.size() == 12u && buf[0] == 320.0f && buf[9] == -0.002f &&
                   buf[10] > 1.5f && buf[10] < 3.15f &&
                   buf[11] > 1.88f && buf[11] < 1.89f,
               "equidistant table layout and invertible domain")) return false;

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

[[nodiscard]] bool test_principal_point_convergence_and_domain_rejection(
    Device &device, Stream &stream) {
    std::vector<float> filter_host(render::sensors::pixel_filter_table_size);
    for (std::size_t i = 0u; i < filter_host.size(); ++i) {
        filter_host[i] = static_cast<float>(i) / static_cast<float>(filter_host.size() - 1u);
    }

    struct ProbeOut {
        luisa::float4 origin_tmax;
        luisa::float4 dir_weight;
    };
    auto probe_buf = device.create_buffer<luisa::float4>(2u);

    const auto probe = [&](const scene::CameraDesc &desc,
                           std::uint32_t render_w, std::uint32_t render_h,
                           float raster_u, float raster_v) -> ProbeOut {
        std::vector<float> table_host(filter_host.begin(), filter_host.end());
        render::lenses::append_calibration(desc.model, table_host);
        auto table_buf = device.create_buffer<float>(table_host.size());
        stream << table_buf.copy_from(table_host.data()) << synchronize();

        RenderKernelParameters p{};
        p.full_width = render_w;
        p.full_height = render_h;
        p.camera_transform = core::device::pack(Mat4f{});
        p.camera_near = desc.near_clip;
        p.camera_far = desc.far_clip;
        p.camera_focal_distance = desc.focal_distance;
        p.camera_aperture_radius = 0.0f;
        p.camera_inv_aperture_ratio = 1.0f;
        p.camera_differential_scale = 1.0f;

        const auto cam_prog = bind_camera(desc, false, render_w, render_h);
        Kernel1D<RenderKernelParameters, luisa::float2, Buffer<float>, Buffer<luisa::float4>> k =
            [cam_prog](Var<RenderKernelParameters> params, Float2 raster,
                       BufferFloat table, BufferFloat4 out) {
                const UInt x = cast<unsigned>(floor(raster.x));
                const UInt y = cast<unsigned>(floor(raster.y));
                const Float fx_frac = raster.x - floor(raster.x);
                const Float fy_frac = 1.0f - (raster.y - floor(raster.y));
                CameraDimensionSample draw{
                    params.full_height - 1u - y, UInt{0u},
                    make_float2(fx_frac, fy_frac), make_float3(0.5f, 0.5f, 0.5f)};
                const auto ray = construct_camera_ray(
                    cam_prog, table, params, x, y, draw, UInt{0u});
                Float w = 1.0f;
                if (const auto *scalar = std::get_if<Float>(&ray.transmission)) {
                    w = *scalar;
                }
                out.write(0u, make_float4(ray.ray->origin(), ray.ray->t_max()));
                out.write(1u, make_float4(ray.ray->direction(), w));
            };
        auto shader = device.compile(k);
        std::array<luisa::float4, 2u> host{};
        stream << shader(p, luisa::make_float2(raster_u, raster_v), table_buf, probe_buf).dispatch(1u)
               << probe_buf.copy_to(host.data()) << synchronize();
        return {host[0], host[1]};
    };

    // 1. OpenCV pixel-center principal point convention:
    //    5x5 camera with cx=cy=2 has optical axis at middle pixel (i=2, j=2) -> raster (2.5, 2.5).
    for (const bool is_fisheye : {false, true}) {
        scene::CameraDesc desc{};
        desc.name = is_fisheye ? "center_5x5_fe" : "center_5x5_ph";
        desc.near_clip = 0.1f;
        desc.far_clip = 100.0f;
        if (!is_fisheye) {
            desc.model.kind = scene::CameraModelKind::opencv_pinhole;
            desc.model.opencv_pinhole = {
                .width = 5u, .height = 5u, .fx = 10.0f, .fy = 10.0f, .cx = 2.0f, .cy = 2.0f};
        } else {
            desc.model.kind = scene::CameraModelKind::equidistant;
            desc.model.equidistant = {
                .width = 5u, .height = 5u, .fx = 10.0f, .fy = 10.0f, .cx = 2.0f, .cy = 2.0f};
        }
        const auto native = probe(desc, 5u, 5u, 2.5f, 2.5f);
        if (!check(native.origin_tmax.w > 0.0f && native.dir_weight.w == 1.0f &&
                       std::abs(native.dir_weight.x) < 1.0e-6f &&
                       std::abs(native.dir_weight.y) < 1.0e-6f &&
                       std::abs(native.dir_weight.z + 1.0f) < 1.0e-6f,
                   "5x5 center pixel (2.5, 2.5) must align with optical axis for cx=cy=2")) {
            return false;
        }
        // Scaled 5x5 -> 10x10 maps calibration center (2.5, 2.5) to edge coordinate (5.0, 5.0).
        const auto scaled = probe(desc, 10u, 10u, 5.0f, 5.0f);
        if (!check(scaled.origin_tmax.w > 0.0f && scaled.dir_weight.w == 1.0f &&
                       std::abs(scaled.dir_weight.x) < 1.0e-6f &&
                       std::abs(scaled.dir_weight.y) < 1.0e-6f &&
                       std::abs(scaled.dir_weight.z + 1.0f) < 1.0e-6f,
                   "scaled 5x5->10x10 principal point must preserve optical axis")) {
            return false;
        }
    }

    // 2. Strong positive distortion (k1 = 0.5) must converge accurately at image edges & corners.
    {
        scene::CameraDesc desc{};
        desc.name = "strong_k1_pinhole";
        desc.near_clip = 0.1f;
        desc.far_clip = 100.0f;
        desc.model.kind = scene::CameraModelKind::opencv_pinhole;
        desc.model.opencv_pinhole = {
            .width = 640u, .height = 480u,
            .fx = 160.0f, .fy = 160.0f, .cx = 320.0f, .cy = 240.0f,
            .distortion = {0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
        for (const auto [u, v] : std::array<std::pair<float, float>, 2>{{{639.5f, 239.5f}, {639.5f, 479.5f}}}) {
            const auto out = probe(desc, 640u, 480u, u, v);
            if (!check(out.origin_tmax.w > 0.0f && out.dir_weight.w == 1.0f,
                       "strong k1=0.5 pinhole edge/corner must produce valid ray")) {
                return false;
            }
            const double x_norm = static_cast<double>(out.dir_weight.x) / (-static_cast<double>(out.dir_weight.z));
            const double y_norm = -static_cast<double>(out.dir_weight.y) / (-static_cast<double>(out.dir_weight.z));
            const auto [up, vp] = forward_opencv_pinhole(desc.model.opencv_pinhole, 1.0, 1.0, x_norm, y_norm);
            const double err = std::hypot(up - u, vp - v);
            if (!check(err < 1.0e-3, "strong k1=0.5 pinhole reprojection error must be < 1e-3 px")) {
                std::cerr << "  got err=" << err << " px at (" << u << ", " << v << ")\n";
                return false;
            }
        }
    }

    // 3. Out-of-domain folded barrel pinhole sample must be rejected (t_max=0, transmission=0).
    {
        scene::CameraDesc desc{};
        desc.name = "folded_barrel_pinhole";
        desc.near_clip = 0.1f;
        desc.far_clip = 100.0f;
        desc.model.kind = scene::CameraModelKind::opencv_pinhole;
        desc.model.opencv_pinhole = {
            .width = 640u, .height = 480u,
            .fx = 200.0f, .fy = 200.0f, .cx = 320.0f, .cy = 240.0f,
            .distortion = {-0.35f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
        // Peak of x*(1 - 0.35*x^2) is ~0.651; at u=639.5, a=(639.5-320.5)/200=1.595 >> 0.651.
        const auto out = probe(desc, 640u, 480u, 639.5f, 240.5f);
        if (!check(out.origin_tmax.w == 0.0f && out.dir_weight.w == 0.0f,
                   "out-of-domain folded barrel pinhole sample must be rejected")) {
            return false;
        }
    }

    // 3b. Non-monotone radial polynomial with disconnected outer positive-det branch
    //     (k1 = -2, k2 = 1.2): principal branch ends at r_d ~= 0.29004.
    //     Must keep valid inner samples and reject outer samples instead of jumping across fold.
    {
        scene::CameraDesc desc{};
        desc.name = "disconnected_outer_branch_pinhole";
        desc.near_clip = 0.1f;
        desc.far_clip = 100.0f;
        desc.model.kind = scene::CameraModelKind::opencv_pinhole;
        desc.model.opencv_pinhole = {
            .width = 640u, .height = 480u,
            .fx = 500.0f, .fy = 500.0f, .cx = 320.0f, .cy = 240.0f,
            .distortion = {-2.0f, 1.2f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
        // Inner valid point: a = (420.5 - 320.5) / 500 = 0.20 < 0.29004.
        const auto inner = probe(desc, 640u, 480u, 420.5f, 240.5f);
        if (!check(inner.origin_tmax.w > 0.0f && inner.dir_weight.w == 1.0f,
                   "inner principal-branch sample for k1=-2, k2=1.2 must succeed")) {
            return false;
        }
        const double ix = static_cast<double>(inner.dir_weight.x) / (-static_cast<double>(inner.dir_weight.z));
        const double iy = -static_cast<double>(inner.dir_weight.y) / (-static_cast<double>(inner.dir_weight.z));
        const auto [iup, ivp] = forward_opencv_pinhole(desc.model.opencv_pinhole, 1.0, 1.0, ix, iy);
        if (!check(std::hypot(iup - 420.5, ivp - 240.5) < 1.0e-3 && ix < 0.46,
                   "inner principal-branch sample must land on principal root")) {
            return false;
        }
        // Outer folded point: a = (620.5 - 320.5) / 500 = 0.60 > 0.29004.
        const auto outer = probe(desc, 640u, 480u, 620.5f, 240.5f);
        if (!check(outer.origin_tmax.w == 0.0f && outer.dir_weight.w == 0.0f,
                   "outer folded sample for k1=-2, k2=1.2 must not jump to disconnected root")) {
            return false;
        }
        // Same fold with tiny tangential distortion active must still reject outer root.
        desc.model.opencv_pinhole.distortion[3] = 1.0e-6f;
        const auto outer_tan = probe(desc, 640u, 480u, 620.5f, 240.5f);
        if (!check(outer_tan.origin_tmax.w == 0.0f && outer_tan.dir_weight.w == 0.0f,
                   "outer folded sample with tiny tangential must still be rejected")) {
            return false;
        }
    }

    // 3c. Tangential distortion extending the full-warp principal branch beyond
    //     the radial-only fold (k1 = -0.35, p2 = 0.05 -> valid root at (1, 0)).
    {
        scene::CameraDesc desc{};
        desc.name = "tangential_extended_pinhole";
        desc.near_clip = 0.1f;
        desc.far_clip = 100.0f;
        desc.model.kind = scene::CameraModelKind::opencv_pinhole;
        desc.model.opencv_pinhole = {
            .width = 641u, .height = 481u,
            .fx = 300.0f, .fy = 300.0f, .cx = 320.0f, .cy = 240.0f,
            .distortion = {-0.35f, 0.0f, 0.0f, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f}};
        const auto out = probe(desc, 641u, 481u, 560.5f, 240.5f);
        if (!check(out.origin_tmax.w > 0.0f && out.dir_weight.w == 1.0f,
                   "valid tangential-extended principal root at (1, 0) must not be rejected")) {
            return false;
        }
        const double x_norm = static_cast<double>(out.dir_weight.x) / (-static_cast<double>(out.dir_weight.z));
        const double y_norm = -static_cast<double>(out.dir_weight.y) / (-static_cast<double>(out.dir_weight.z));
        const auto [up, vp] = forward_opencv_pinhole(desc.model.opencv_pinhole, 1.0, 1.0, x_norm, y_norm);
        if (!check(std::abs(x_norm - 1.0) < 1.0e-4 && std::abs(y_norm) < 1.0e-4 &&
                       std::hypot(up - 560.5, vp - 240.5) < 1.0e-3,
                   "tangential-extended root mismatch")) {
            return false;
        }
    }

    // 4. Out-of-domain Kannala-Brandt fisheye corner sample must be rejected.
    {
        scene::CameraDesc desc{};
        desc.name = "kb_corner_reject";
        desc.near_clip = 0.1f;
        desc.far_clip = 100.0f;
        desc.model.kind = scene::CameraModelKind::equidistant;
        desc.model.equidistant = {
            .width = 320u, .height = 240u,
            .fx = 102.0f, .fy = 102.0f, .cx = 160.0f, .cy = 120.0f,
            .distortion = {0.06f, -0.02f, 0.008f, -0.002f}};
        // Corner (319.5, 239.5) requests theta_d ~= 1.95 > poly peak (~1.886).
        const auto corner = probe(desc, 320u, 240u, 319.5f, 239.5f);
        if (!check(corner.origin_tmax.w == 0.0f && corner.dir_weight.w == 0.0f,
                   "out-of-domain KB fisheye corner must be rejected")) {
            return false;
        }
        // Narrow derivative fold k = [-1, 0.4499998, 0, 0] (dpoly < 0 only on ~5e-4 rad)
        // ends at theta_max ~= 0.816225, theta_d_max ~= 0.435465.
        desc.model.equidistant = {
            .width = 320u, .height = 240u,
            .fx = 200.0f, .fy = 200.0f, .cx = 160.0f, .cy = 120.0f,
            .distortion = {-1.0f, 0.4499998f, 0.0f, 0.0f}};
        // Inside principal branch: theta_d = 60 / 200 = 0.30 < 0.435465 -> valid.
        const auto narrow_in = probe(desc, 320u, 240u, 220.5f, 120.5f);
        if (!check(narrow_in.origin_tmax.w > 0.0f && narrow_in.dir_weight.w == 1.0f,
                   "narrow-fold KB inner sample must succeed")) {
            return false;
        }
        // Outside principal branch: theta_d = 100 / 200 = 0.50 > 0.435465 -> rejected.
        const auto narrow_out = probe(desc, 320u, 240u, 260.5f, 120.5f);
        if (!check(narrow_out.origin_tmax.w == 0.0f && narrow_out.dir_weight.w == 0.0f,
                   "narrow-fold KB sample past critical point must be rejected")) {
            return false;
        }
        // Pure equidistant beyond theta_d > pi must also be rejected.
        desc.model.equidistant = {
            .width = 320u, .height = 240u,
            .fx = 40.0f, .fy = 40.0f, .cx = 160.0f, .cy = 120.0f,
            .distortion = {0.0f, 0.0f, 0.0f, 0.0f}};
        const auto beyond_pi = probe(desc, 320u, 240u, 319.5f, 239.5f);
        if (!check(beyond_pi.origin_tmax.w == 0.0f && beyond_pi.dir_weight.w == 0.0f,
                   "pure equidistant sample with theta_d > pi must be rejected")) {
            return false;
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

#ifdef PSYCLES_HAS_USD_IMPORT
bool has_diagnostic(
    const std::vector<std::string> &diags,
    std::string_view needle) {
    for (const auto &d : diags) {
        if (d.find(needle) != std::string::npos) { return true; }
    }
    return false;
}

bool render_usd_camera_luma(
    Device &device,
    const scene::SceneSnapshot &snapshot,
    const char *label) {
    render::EngineConfig cfg;
    cfg.scheduler = render::PathScheduler::megakernel;
    render::Engine engine{Device{device.impl_shared()}, cfg};
    auto compiled = engine.compile_scene(snapshot);
    if (!check(compiled.ok() && compiled.scene != nullptr,
               std::string{label} + ": compile_scene failed")) {
        return false;
    }
    scene::RenderSettings settings;
    settings.full_extent = {32u, 24u};
    settings.seed = 7u;
    settings.pixel_filter = scene::PixelFilter::box;
    settings.filter_width = 1.0f;
    settings.passes = {scene::PassRequest{
        .kind = scene::PassKind::combined,
        .name = "Combined",
        .channels = 4u}};
    auto session = engine.create_session(*compiled.scene, settings);
    if (!check(session != nullptr, std::string{label} + ": create_session failed")) {
        return false;
    }
    io::MemoryOutputSink sink;
    if (!check(session->render_samples(
                   scene::SampleRange{.first = 0u, .count = 4u, .offset = 0u, .total = 4u},
                   sink),
               std::string{label} + ": render_samples failed")) {
        return false;
    }
    const auto *combined = sink.find(scene::PassKind::combined);
    if (!check(combined != nullptr && combined->pixels.size() == 32u * 24u * 4u,
               std::string{label} + ": combined pass missing")) {
        return false;
    }
    double sum = 0.0;
    for (std::size_t i = 0u; i < 32u * 24u; ++i) {
        const float r = combined->pixels[i * 4u + 0u];
        const float g = combined->pixels[i * 4u + 1u];
        const float b = combined->pixels[i * 4u + 2u];
        if (!check(std::isfinite(r) && std::isfinite(g) && std::isfinite(b),
                   std::string{label} + ": non-finite pixel")) {
            return false;
        }
        sum += (static_cast<double>(r) + static_cast<double>(g) + static_cast<double>(b)) / 3.0;
    }
    return check(sum / static_cast<double>(32u * 24u) > 0.05,
                 std::string{label} + ": rendered unexpectedly dark");
}

bool test_usda_opencv_lens_schemas(Device &device) {
    using namespace psycles::adapter::usd;
    constexpr const char *kOpenCvUsda = R"usd(#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)
def Xform "World" {
    def Mesh "Wall" {
        float3 xformOp:translate = (0, 0, -2)
        point3f[] points = [(-4, -4, 0), (4, -4, 0), (4, 4, 0), (-4, 4, 0)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
    }
    def DomeLight "Sky" {
        color3f inputs:color = (0.8, 0.85, 0.9)
        float inputs:intensity = 1.0
    }
    def Camera "PinholeCam" (
        prepend apiSchemas = ["OmniLensDistortionOpenCvPinholeAPI"]
    ) {
        float3 xformOp:translate = (0, 0, 2)
        uniform token omni:lensdistortion:model = "opencvPinhole"
        int2 omni:lensdistortion:opencvPinhole:imageSize = (1280, 720)
        float omni:lensdistortion:opencvPinhole:fx = 640
        float omni:lensdistortion:opencvPinhole:fy = 640
        float omni:lensdistortion:opencvPinhole:cx = 640
        float omni:lensdistortion:opencvPinhole:cy = 360
        float omni:lensdistortion:opencvPinhole:k1 = -0.18
        float omni:lensdistortion:opencvPinhole:k2 = 0.05
        float omni:lensdistortion:opencvPinhole:p1 = 0.001
        float omni:lensdistortion:opencvPinhole:p2 = -0.001
        float omni:lensdistortion:opencvPinhole:k3 = -0.01
        float omni:lensdistortion:opencvPinhole:k4 = 0.02
        float omni:lensdistortion:opencvPinhole:k5 = -0.004
        float omni:lensdistortion:opencvPinhole:k6 = 0.001
    }
    def Camera "FisheyeCam" (
        prepend apiSchemas = ["OmniLensDistortionOpenCvFisheyeAPI"]
    ) {
        float3 xformOp:translate = (0, 0, 2)
        int2 omni:lensdistortion:opencvFisheye:imageSize = (640, 480)
        float omni:lensdistortion:opencvFisheye:fx = 300
        float omni:lensdistortion:opencvFisheye:fy = 300
        float omni:lensdistortion:opencvFisheye:k1 = 0.05
        float omni:lensdistortion:opencvFisheye:k2 = -0.01
        float omni:lensdistortion:opencvFisheye:k3 = 0.002
        float omni:lensdistortion:opencvFisheye:k4 = -0.0005
    }
}
)usd";

    // Default (opt-out) keeps standard cameras.
    {
        UsdSceneSession opt_out;
        const auto res = opt_out.load_usda_string(kOpenCvUsda);
        if (!check(res.ok, "standalone USDA opt-out load failed")) { return false; }
        const auto pid = opt_out.find_camera("/World/PinholeCam").value();
        const auto fid = opt_out.find_camera("/World/FisheyeCam").value();
        if (!check(opt_out.snapshot().cameras.at(pid).model.kind == scene::CameraModelKind::standard &&
                       opt_out.snapshot().cameras.at(fid).model.kind == scene::CameraModelKind::standard,
                   "standalone USDA OpenCV lens models must be opt-in")) {
            return false;
        }
    }

    // Opt-in parses both schemas and renders end-to-end on GPU.
    {
        UsdSceneSession sess;
        const auto res = sess.load_usda_string(kOpenCvUsda, {}, true);
        if (!check(res.ok && res.diagnostics.empty(), "standalone USDA OpenCV load failed")) {
            return false;
        }
        const auto pid = sess.find_camera("/World/PinholeCam").value();
        const auto fid = sess.find_camera("/World/FisheyeCam").value();
        const auto &pc = sess.snapshot().cameras.at(pid).model;
        if (!check(pc.kind == scene::CameraModelKind::opencv_pinhole &&
                       pc.opencv_pinhole.width == 1280u && pc.opencv_pinhole.height == 720u &&
                       std::abs(pc.opencv_pinhole.fx - 640.f) < 1e-5f &&
                       std::abs(pc.opencv_pinhole.distortion[0] - (-0.18f)) < 1e-6f &&
                       std::abs(pc.opencv_pinhole.distortion[7] - 0.001f) < 1e-6f,
                   "standalone USDA opencvPinhole coefficients mismatch")) {
            return false;
        }
        const auto &fc = sess.snapshot().cameras.at(fid).model;
        if (!check(fc.kind == scene::CameraModelKind::equidistant &&
                       fc.equidistant.width == 640u && fc.equidistant.height == 480u &&
                       std::abs(fc.equidistant.fx - 300.f) < 1e-5f &&
                       std::abs(fc.equidistant.cx - 319.5f) < 1e-5f &&
                       std::abs(fc.equidistant.cy - 239.5f) < 1e-5f &&
                       std::abs(fc.equidistant.distortion[0] - 0.05f) < 1e-6f &&
                       std::abs(fc.equidistant.distortion[3] - (-0.0005f)) < 1e-6f,
                   "standalone USDA opencvFisheye coefficients or default cx/cy mismatch")) {
            return false;
        }
        if (!render_usd_camera_luma(device, sess.snapshot(), "usda_opencv_pinhole")) {
            return false;
        }
        auto snap_fe = sess.snapshot();
        snap_fe.active_camera = fid;
        if (!render_usd_camera_luma(device, snap_fe, "usda_opencv_fisheye")) {
            return false;
        }
    }

    // Invalid / unsupported fallback checks.
    {
        constexpr const char *kBadUsda = R"usd(#usda 1.0
def Camera "ThinPrism" {
    uniform token omni:lensdistortion:model = "opencvPinhole"
    float omni:lensdistortion:opencvPinhole:fx = 500
    float omni:lensdistortion:opencvPinhole:fy = 500
    float omni:lensdistortion:opencvPinhole:s2 = -0.02
}
def Camera "BadSize" {
    uniform token omni:lensdistortion:model = "opencvFisheye"
    int2 omni:lensdistortion:opencvFisheye:imageSize = (640, 0)
    float omni:lensdistortion:opencvFisheye:fx = 300
    float omni:lensdistortion:opencvFisheye:fy = 300
}
def Camera "ConflictApis" (
    prepend apiSchemas = ["OmniLensDistortionOpenCvPinholeAPI", "OmniLensDistortionOpenCvFisheyeAPI"]
) {
    float omni:lensdistortion:opencvPinhole:fx = 500
    float omni:lensdistortion:opencvPinhole:fy = 500
}
def Camera "UnsupportedModel" {
    uniform token omni:lensdistortion:model = "ftheta"
}
)usd";
        UsdSceneSession bad;
        const auto res = bad.load_usda_string(kBadUsda, {}, true);
        if (!check(res.ok, "invalid USDA OpenCV camera should fall back to standard")) {
            return false;
        }
        for (const char *cam_path : {"/ThinPrism", "/BadSize", "/ConflictApis", "/UnsupportedModel"}) {
            const auto cid = bad.find_camera(cam_path).value();
            if (!check(bad.snapshot().cameras.at(cid).model.kind == scene::CameraModelKind::standard,
                       std::string{cam_path} + " must fall back to standard")) {
                return false;
            }
        }
        if (!check(has_diagnostic(res.diagnostics, "thin-prism") &&
                       has_diagnostic(res.diagnostics, "imageSize") &&
                       has_diagnostic(res.diagnostics, "conflicting OpenCV") &&
                       has_diagnostic(res.diagnostics, "ftheta"),
                   "missing expected standalone USDA OpenCV fallback diagnostics")) {
            return false;
        }
    }
    return true;
}

#ifdef PSYCLES_HAS_OPENUSD
bool test_openusd_opencv_lens_schemas(Device &device) {
    using namespace psycles::adapter::usd;
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "psycles_openusd_opencv_lens_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);

    const fs::path valid_path = dir / "opencv_lenses.usda";
    {
        std::ofstream out(valid_path);
        out << R"usd(#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
    startTimeCode = 1
    endTimeCode = 3
)
def Camera "PinholeCam" (
    prepend apiSchemas = ["OmniLensDistortionOpenCvPinholeAPI"]
) {
    float3 xformOp:translate = (0, 0, 4)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    uniform token omni:lensdistortion:model = "opencvPinhole"
    int2 omni:lensdistortion:opencvPinhole:imageSize = (1280, 720)
    float omni:lensdistortion:opencvPinhole:fx.timeSamples = { 1: 600, 3: 800 }
    float omni:lensdistortion:opencvPinhole:fy = 620
    float omni:lensdistortion:opencvPinhole:cx = 645
    float omni:lensdistortion:opencvPinhole:cy = 355
    float omni:lensdistortion:opencvPinhole:k1.timeSamples = { 1: -0.10, 3: -0.30 }
    float omni:lensdistortion:opencvPinhole:k2 = 0.04
    float omni:lensdistortion:opencvPinhole:p1 = 0.001
    float omni:lensdistortion:opencvPinhole:p2 = -0.002
    float omni:lensdistortion:opencvPinhole:k3 = -0.005
    float omni:lensdistortion:opencvPinhole:k4 = 0.02
    float omni:lensdistortion:opencvPinhole:k5 = -0.01
    float omni:lensdistortion:opencvPinhole:k6 = 0.003
}
def Camera "FisheyeCam" (
    prepend apiSchemas = ["OmniLensDistortionOpenCvFisheyeAPI"]
) {
    float3 xformOp:translate = (0, 0, 4)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    int2 omni:lensdistortion:opencvFisheye:imageSize = (640, 480)
    float omni:lensdistortion:opencvFisheye:fx = 310
    float omni:lensdistortion:opencvFisheye:fy = 312
    float omni:lensdistortion:opencvFisheye:k1 = 0.07
    float omni:lensdistortion:opencvFisheye:k2 = -0.02
    float omni:lensdistortion:opencvFisheye:k3 = 0.005
    float omni:lensdistortion:opencvFisheye:k4 = -0.001
}
def DomeLight "Sky" {
    color3f inputs:color = (0.8, 0.85, 0.9)
    float inputs:intensity = 1.0
}
def Mesh "Card" {
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-2,-2,0),(2,-2,0),(2,2,0),(-2,2,0)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
}
)usd";
    }

    // Opt-out check.
    {
        UsdLoadOptions opts;
        opts.time_code = 1.0;
        UsdSceneSession opt_out;
        const auto res = opt_out.load_usd_file(valid_path, opts);
        if (!check(res.ok, "OpenUSD opt-out load failed")) { return false; }
        const auto pid = opt_out.find_camera("/PinholeCam").value();
        const auto fid = opt_out.find_camera("/FisheyeCam").value();
        if (!check(opt_out.snapshot().cameras.at(pid).model.effective_kind() == scene::CameraModelKind::standard &&
                       opt_out.snapshot().cameras.at(fid).model.effective_kind() == scene::CameraModelKind::standard,
                   "OpenUSD OpenCV distortion schemas must be opt-in")) {
            return false;
        }
    }

    // Opt-in load + timeSamples interpolation via advance_frame() + GPU render.
    {
        UsdLoadOptions opts;
        opts.time_code = 1.0;
        opts.use_authored_camera_model = true;
        opts.retain_stage_for_animation = true;
        UsdSceneSession sess;
        const auto res = sess.load_usd_file(valid_path, opts);
        if (!check(res.ok && res.diagnostics.empty(), "OpenUSD authored load failed")) {
            return false;
        }
        const auto pid = sess.find_camera("/PinholeCam").value();
        const auto fid = sess.find_camera("/FisheyeCam").value();
        const auto &pc = sess.snapshot().cameras.at(pid).model;
        if (!check(pc.kind == scene::CameraModelKind::opencv_pinhole &&
                       pc.opencv_pinhole.width == 1280u && pc.opencv_pinhole.height == 720u &&
                       std::abs(pc.opencv_pinhole.fx - 600.f) < 1e-5f &&
                       std::abs(pc.opencv_pinhole.fy - 620.f) < 1e-5f &&
                       std::abs(pc.opencv_pinhole.cx - 645.f) < 1e-5f &&
                       std::abs(pc.opencv_pinhole.cy - 355.f) < 1e-5f &&
                       std::abs(pc.opencv_pinhole.distortion[0] - (-0.10f)) < 1e-6f &&
                       std::abs(pc.opencv_pinhole.distortion[7] - 0.003f) < 1e-6f,
                   "OpenUSD opencvPinhole coefficients mismatch")) {
            return false;
        }
        const auto &fc = sess.snapshot().cameras.at(fid).model;
        if (!check(fc.kind == scene::CameraModelKind::equidistant &&
                       fc.equidistant.width == 640u && fc.equidistant.height == 480u &&
                       std::abs(fc.equidistant.fx - 310.f) < 1e-5f &&
                       std::abs(fc.equidistant.fy - 312.f) < 1e-5f &&
                       std::abs(fc.equidistant.cx - 319.5f) < 1e-5f &&
                       std::abs(fc.equidistant.cy - 239.5f) < 1e-5f &&
                       std::abs(fc.equidistant.distortion[0] - 0.07f) < 1e-6f &&
                       std::abs(fc.equidistant.distortion[3] - (-0.001f)) < 1e-6f,
                   "OpenUSD opencvFisheye coefficients or default cx/cy mismatch")) {
            return false;
        }

        const auto rev1 = sess.snapshot().revision;
        if (!check(sess.advance_frame(1.0).committed && sess.snapshot().revision == rev1,
                   "OpenUSD unchanged OpenCV frame must not bump revision")) {
            return false;
        }
        if (!check(sess.advance_frame(2.0).committed && sess.snapshot().revision > rev1,
                   "OpenUSD animated OpenCV fx/k1 must update on advance_frame")) {
            return false;
        }
        const auto &pc2 = sess.snapshot().cameras.at(pid).model.opencv_pinhole;
        if (!check(std::abs(pc2.fx - 700.f) < 1e-4f &&
                       std::abs(pc2.distortion[0] - (-0.20f)) < 1e-5f,
                   "OpenUSD interpolated OpenCV pinhole timeSamples mismatch")) {
            return false;
        }
        if (!render_usd_camera_luma(device, sess.snapshot(), "openusd_opencv_pinhole")) {
            return false;
        }
        auto snap_fe = sess.snapshot();
        snap_fe.active_camera = fid;
        if (!render_usd_camera_luma(device, snap_fe, "openusd_opencv_fisheye")) {
            return false;
        }
    }

    // Invalid / unsupported fallback checks in OpenUSD.
    const fs::path invalid_path = dir / "opencv_lenses_invalid.usda";
    {
        std::ofstream out(invalid_path);
        out << R"usd(#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Camera "ThinPrism" {
    uniform token omni:lensdistortion:model = "opencvPinhole"
    float omni:lensdistortion:opencvPinhole:fx = 500
    float omni:lensdistortion:opencvPinhole:fy = 500
    float omni:lensdistortion:opencvPinhole:s1 = 0.01
}
def Camera "BadFx" {
    uniform token omni:lensdistortion:model = "opencvFisheye"
    float omni:lensdistortion:opencvFisheye:fx = -10
    float omni:lensdistortion:opencvFisheye:fy = 300
}
def Camera "OrthoOpenCv" {
    token projection = "orthographic"
    uniform token omni:lensdistortion:model = "opencvPinhole"
    float omni:lensdistortion:opencvPinhole:fx = 500
    float omni:lensdistortion:opencvPinhole:fy = 500
}
def Camera "ConflictApis" (
    prepend apiSchemas = ["OmniLensDistortionOpenCvPinholeAPI", "OmniLensDistortionOpenCvFisheyeAPI"]
) {
    float omni:lensdistortion:opencvPinhole:fx = 500
    float omni:lensdistortion:opencvPinhole:fy = 500
}
def Camera "Conflict3DE" {
    custom bool al_distort_enabled = true
    custom token al_distort_model = "AL_3DE_Classic_LD_Model"
    uniform token omni:lensdistortion:model = "opencvPinhole"
    float omni:lensdistortion:opencvPinhole:fx = 500
    float omni:lensdistortion:opencvPinhole:fy = 500
}
def Camera "UnsupportedModel" {
    uniform token omni:lensdistortion:model = "ftheta"
}
)usd";
    }
    {
        UsdLoadOptions opts;
        opts.use_authored_camera_model = true;
        UsdSceneSession bad;
        const auto res = bad.load_usd_file(invalid_path, opts);
        if (!check(res.ok, "OpenUSD invalid OpenCV camera should fall back to standard")) {
            return false;
        }
        for (const char *cam_path : {"/ThinPrism", "/BadFx", "/OrthoOpenCv",
                                     "/ConflictApis", "/Conflict3DE", "/UnsupportedModel"}) {
            const auto cid = bad.find_camera(cam_path).value();
            if (!check(bad.snapshot().cameras.at(cid).model.effective_kind() == scene::CameraModelKind::standard,
                       std::string{cam_path} + " must fall back to standard")) {
                return false;
            }
        }
        if (!check(has_diagnostic(res.diagnostics, "thin-prism") &&
                       has_diagnostic(res.diagnostics, "OpenCV fisheye calibration") &&
                       has_diagnostic(res.diagnostics, "perspective camera") &&
                       has_diagnostic(res.diagnostics, "conflicting OpenCV") &&
                       has_diagnostic(res.diagnostics, "multiple authored camera distortion") &&
                       has_diagnostic(res.diagnostics, "ftheta"),
                   "missing expected OpenUSD OpenCV fallback diagnostics")) {
            return false;
        }
    }
    fs::remove_all(dir, ec);
    return true;
}
#endif
#endif

} // namespace

int main(int argc, char **argv) {
    if (!test_host_validation_and_table()) { return EXIT_FAILURE; }
    const std::string backend = argc > 1 ? argv[1] : "fallback";
    Context context{argv[0]};
    Device device = context.create_device(backend);
    Stream stream = device.create_stream();
    if (!test_opencv_pinhole_rays(device, stream)) { return EXIT_FAILURE; }
    if (!test_equidistant_rays(device, stream)) { return EXIT_FAILURE; }
    if (!test_principal_point_convergence_and_domain_rejection(device, stream)) { return EXIT_FAILURE; }
    if (!test_end_to_end_engine_render(device)) { return EXIT_FAILURE; }
#ifdef PSYCLES_HAS_USD_IMPORT
    if (!test_usda_opencv_lens_schemas(device)) { return EXIT_FAILURE; }
#ifdef PSYCLES_HAS_OPENUSD
    if (!test_openusd_opencv_lens_schemas(device)) { return EXIT_FAILURE; }
#endif
#endif
    std::cout << "[PASS] opencv_pinhole & equidistant LensPlugin (" << backend << ")\n";
    return EXIT_SUCCESS;
}
