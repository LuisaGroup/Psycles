#include "projection.h"

#include <psycles/core/constants.h>
#include <psycles/core/device/transform.h>
#include <psycles/core/device/vector_math.h>
#include <psycles/render/lenses/aperture.h>
#include <psycles/render/lenses/ray.h>
#include <psycles/render/lenses/table.h>

#include <stdexcept>
#include <utility>

namespace psycles::render::detail {
using namespace luisa::compute;

namespace {

struct CalibratedIntrinsics {
    Float fx;
    Float fy;
    Float cx;
    Float cy;
};

[[nodiscard]] CalibratedIntrinsics load_scaled_intrinsics(
    const LensTable &calibration, const LensParameters &parameters) noexcept {
    const auto &table = calibration.data;
    const UInt base = calibration.offset;
    const Float cal_w = table.read(base + 0u);
    const Float cal_h = table.read(base + 1u);
    const Float sx = select(1.0f, cast<float>(parameters.full_width) / max(cal_w, 1.0f), cal_w > 0.0f);
    const Float sy = select(1.0f, cast<float>(parameters.full_height) / max(cal_h, 1.0f), cal_h > 0.0f);
    return {
        .fx = table.read(base + 2u) * sx,
        .fy = table.read(base + 3u) * sy,
        .cx = table.read(base + 4u) * sx,
        .cy = table.read(base + 5u) * sy};
}

[[nodiscard]] Float2 sample_thin_lens_pupil(const LensSample &sample) noexcept {
    if (!sample.depth_of_field) { return make_float2(0.0f); }
    const auto &parameters = sample.parameters;
    Float2 lens = lenses::sample_aperture(
        sample.lens_time_sample.yz(),
        sample.aperture_blades < 3u ? 0u : sample.aperture_blades,
        sample.aperture_rotation);
    lens.x *= parameters.camera_inv_aperture_ratio;
    lens *= parameters.camera_aperture_radius;
    return lens;
}

class OpenCvPinholeLens final : public LensPlugin {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "opencv_pinhole"; }

    [[nodiscard]] LensSupport support(const scene::CameraDesc &camera) const override {
        if (camera.projection != scene::CameraProjection::perspective ||
            camera.model.kind != scene::CameraModelKind::opencv_pinhole ||
            !camera.model.opencv_pinhole.valid()) {
            throw std::invalid_argument{
                "OpenCV pinhole requires a calibrated perspective camera."};
        }
        return {.ideal_projection = false, .top_left_raster = true};
    }

    [[nodiscard]] CameraRaySample project(const LensSample &sample) const noexcept override {
        const auto &parameters = sample.parameters;
        const auto &table = sample.calibration.data;
        const UInt base = sample.calibration.offset;
        const auto intr = load_scaled_intrinsics(sample.calibration, parameters);
        const Float k1 = table.read(base + 6u);
        const Float k2 = table.read(base + 7u);
        const Float p1 = table.read(base + 8u);
        const Float p2 = table.read(base + 9u);
        const Float k3 = table.read(base + 10u);
        const Float k4 = table.read(base + 11u);
        const Float k5 = table.read(base + 12u);
        const Float k6 = table.read(base + 13u);

        const Float3 pupil = make_float3(sample_thin_lens_pupil(sample), 0.0f);
        const Float tmax_base = parameters.camera_far - parameters.camera_near;

        struct RayEval {
            Float3 direction;
            Float3 near_offset;
            Float z_inverse;
        };

        const auto eval = [&](Float2 px) noexcept -> RayEval {
            const Float a = (px.x - intr.cx) / intr.fx;
            const Float b = (px.y - intr.cy) / intr.fy;
            Float x = a;
            Float y = b;
            // Fixed-point inversion matching OpenCV cv::undistortPointsIter.
            $for(iter, 12u) {
                (void)iter;
                const Float r2 = x * x + y * y;
                const Float num = 1.0f + r2 * (k4 + r2 * (k5 + r2 * k6));
                const Float den = 1.0f + r2 * (k1 + r2 * (k2 + r2 * k3));
                const Float inv_radial = select(1.0f, num / den, abs(den) > 1.0e-7f);
                const Float dx = 2.0f * p1 * x * y + p2 * (r2 + 2.0f * x * x);
                const Float dy = p1 * (r2 + 2.0f * y * y) + 2.0f * p2 * x * y;
                x = (a - dx) * inv_radial;
                y = (b - dy) * inv_radial;
            };
            // Cycles camera space: +X right, +Y up, -Z forward.
            Float3 local = make_float3(x, -y, -1.0f);
            if (sample.depth_of_field) {
                local = local * parameters.camera_focal_distance - pupil;
            }
            const Float3 local_unit = normalize(local);
            const Float inv_z = 1.0f / max(-local_unit.z, 1.0e-6f);
            const auto world = lenses::camera_to_world_ray(
                parameters.camera_transform, pupil, local_unit);
            const Float3 dir = normalize(world.direction);
            return {dir, dir * (parameters.camera_near * inv_z), inv_z};
        };

        const auto center = eval(sample.raster);
        const auto dx = eval(sample.raster + make_float2(1.0f, 0.0f));
        const auto dy = eval(sample.raster + make_float2(0.0f, 1.0f));
        const Float3 origin =
            core::transform::point(parameters.camera_transform, pupil) + center.near_offset;
        const Float dP = 0.5f * (length(dx.near_offset - center.near_offset) +
                                 length(dy.near_offset - center.near_offset));
        const Float dD = 0.5f * (length(dx.direction - center.direction) +
                                 length(dy.direction - center.direction));
        return {make_ray(origin, center.direction, 0.0f, tmax_base * center.z_inverse), dP, dD};
    }
};

class EquidistantLens final : public LensPlugin {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "equidistant"; }

    [[nodiscard]] LensSupport support(const scene::CameraDesc &camera) const override {
        if (camera.projection != scene::CameraProjection::perspective ||
            camera.model.kind != scene::CameraModelKind::equidistant ||
            !camera.model.equidistant.valid()) {
            throw std::invalid_argument{
                "Equidistant lens requires a calibrated perspective camera."};
        }
        return {.ideal_projection = false, .top_left_raster = true};
    }

    [[nodiscard]] CameraRaySample project(const LensSample &sample) const noexcept override {
        const auto &parameters = sample.parameters;
        const auto &table = sample.calibration.data;
        const UInt base = sample.calibration.offset;
        const auto intr = load_scaled_intrinsics(sample.calibration, parameters);
        const Float k1 = table.read(base + 6u);
        const Float k2 = table.read(base + 7u);
        const Float k3 = table.read(base + 8u);
        const Float k4 = table.read(base + 9u);
        const Bool has_kb = (k1 != 0.0f) | (k2 != 0.0f) | (k3 != 0.0f) | (k4 != 0.0f);

        const Float3 pupil = make_float3(sample_thin_lens_pupil(sample), 0.0f);
        const Float tmax = parameters.camera_far - parameters.camera_near;

        const auto eval_dir = [&](Float2 px) noexcept -> Float3 {
            const Float a = (px.x - intr.cx) / intr.fx;
            const Float b = (px.y - intr.cy) / intr.fy;
            const Float theta_d = sqrt(a * a + b * b);
            Float theta = theta_d;
            $if(has_kb & (theta_d > 1.0e-7f)) {
                theta = clamp(theta_d, 0.0f, core::pi);
                $for(iter, 8u) {
                    (void)iter;
                    const Float t2 = theta * theta;
                    const Float t4 = t2 * t2;
                    const Float t6 = t4 * t2;
                    const Float t8 = t4 * t4;
                    const Float f = theta * (1.0f + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - theta_d;
                    const Float df = 1.0f + 3.0f * k1 * t2 + 5.0f * k2 * t4 +
                                     7.0f * k3 * t6 + 9.0f * k4 * t8;
                    const Float step = select(0.0f, f / df, abs(df) > 1.0e-7f);
                    theta = clamp(theta - step, 0.0f, core::pi);
                };
            };
            const Float scale = select(sin(theta) / max(theta_d, 1.0e-7f),
                                       1.0f, theta_d < 1.0e-7f);
            Float3 local = make_float3(a * scale, -b * scale, -cos(theta));
            if (sample.depth_of_field) {
                local = normalize(local * parameters.camera_focal_distance - pupil);
            }
            const auto world = lenses::camera_to_world_ray(
                parameters.camera_transform, pupil, local);
            return core::vector_math::normalize_or_z(world.direction, make_float3(0.0f, 0.0f, -1.0f));
        };

        const Float3 center = eval_dir(sample.raster);
        const Float3 dx = eval_dir(sample.raster + make_float2(1.0f, 0.0f));
        const Float3 dy = eval_dir(sample.raster + make_float2(0.0f, 1.0f));
        const Float3 origin =
            core::transform::point(parameters.camera_transform, pupil) +
            parameters.camera_near * center;
        const Float dD = 0.5f * (length(dx - center) + length(dy - center));
        const Float dP = parameters.camera_near * dD;
        return {make_ray(origin, center, 0.0f, tmax), dP, dD};
    }
};

} // namespace

std::shared_ptr<const LensPlugin> make_opencv_pinhole_lens() {
    return std::make_shared<OpenCvPinholeLens>();
}

std::shared_ptr<const LensPlugin> make_equidistant_lens() {
    return std::make_shared<EquidistantLens>();
}

} // namespace psycles::render::detail
