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
using luisa::compute::isinf;
using luisa::compute::isnan;

namespace {

struct CalibratedIntrinsics {
    Float fx;
    Float fy;
    Float cx;
    Float cy;
};

// OpenCV assigns integer coordinates (i, j) to pixel centers, whereas Psycles's
// raster coordinates are edge-based (pixel (i, j) is centered at (i + 0.5, j + 0.5)).
// Shift by +0.5 in calibration space before scaling to the active full raster.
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
        .cx = (table.read(base + 4u) + 0.5f) * sx,
        .cy = (table.read(base + 5u) + 0.5f) * sy};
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

struct PinholeForwardEval {
    Float xd;
    Float yd;
    Float den;
    Float j00;
    Float j01;
    Float j10;
    Float j11;
    Float det;
};

[[nodiscard]] PinholeForwardEval eval_pinhole_forward(
    Float x, Float y,
    Float k1, Float k2, Float p1, Float p2,
    Float k3, Float k4, Float k5, Float k6) noexcept {
    const Float r2 = x * x + y * y;
    const Float num = 1.0f + r2 * (k1 + r2 * (k2 + r2 * k3));
    const Float den = 1.0f + r2 * (k4 + r2 * (k5 + r2 * k6));
    const Float safe_den = select(1.0f, den, abs(den) > 1.0e-7f);
    const Float inv_den = 1.0f / safe_den;
    const Float radial = num * inv_den;
    const Float xd = x * radial + 2.0f * p1 * x * y + p2 * (r2 + 2.0f * x * x);
    const Float yd = y * radial + p1 * (r2 + 2.0f * y * y) + 2.0f * p2 * x * y;

    const Float dnum = k1 + r2 * (2.0f * k2 + 3.0f * k3 * r2);
    const Float dden = k4 + r2 * (2.0f * k5 + 3.0f * k6 * r2);
    const Float dr_dr2 = (dnum * safe_den - num * dden) * (inv_den * inv_den);
    const Float dr_dx = 2.0f * x * dr_dr2;
    const Float dr_dy = 2.0f * y * dr_dr2;
    const Float j00 = radial + x * dr_dx + 2.0f * p1 * y + 6.0f * p2 * x;
    const Float j01 = x * dr_dy + 2.0f * p1 * x + 2.0f * p2 * y;
    const Float j10 = y * dr_dx + 2.0f * p1 * x + 2.0f * p2 * y;
    const Float j11 = radial + y * dr_dy + 6.0f * p1 * y + 2.0f * p2 * x;
    const Float det = j00 * j11 - j01 * j10;
    return {xd, yd, den, j00, j01, j10, j11, det};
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
        const Float r_max = table.read(base + 14u);
        const Float r2_max = r_max * r_max;
        const Bool has_tangential = (p1 != 0.0f) | (p2 != 0.0f);
        const Float base_step_cap = select(0.75f, 0.35f, has_tangential);
        const Float step_cap = luisa::compute::min(base_step_cap, 0.5f * r_max);
        const Bool has_dist = (k1 != 0.0f) | (k2 != 0.0f) | has_tangential |
                              (k3 != 0.0f) | (k4 != 0.0f) | (k5 != 0.0f) | (k6 != 0.0f);

        const Float3 pupil = make_float3(sample_thin_lens_pupil(sample), 0.0f);
        const Float tmax_base = parameters.camera_far - parameters.camera_near;

        struct RayEval {
            Float3 direction;
            Float3 near_offset;
            Float z_inverse;
            Bool valid;
        };

        const auto eval = [&](Float2 px) noexcept -> RayEval {
            const Float a = (px.x - intr.cx) / intr.fx;
            const Float b = (px.y - intr.cy) / intr.fy;
            Float x = a;
            Float y = b;
            Bool valid = Bool(true);

            $if(has_dist) {
                // Start at the optical axis (den = 1, det = 1) and follow the
                // principal orientation-preserving branch via damped 2D Newton
                // with backtracking so strong distortion converges while folded
                // or singular outer pixels stay bounded and are rejected.
                x = 0.0f;
                y = 0.0f;
                auto fwd = eval_pinhole_forward(x, y, k1, k2, p1, p2, k3, k4, k5, k6);
                Float rx = fwd.xd - a;
                Float ry = fwd.yd - b;
                Float err2 = rx * rx + ry * ry;
                Float cur_den = fwd.den;
                Float cur_det = fwd.det;
                Float j00 = fwd.j00;
                Float j01 = fwd.j01;
                Float j10 = fwd.j10;
                Float j11 = fwd.j11;

                $for(iter, 20u) {
                    (void)iter;
                    $if((err2 < 1.0e-13f) | (abs(cur_det) <= 1.0e-7f)) { $break; };
                    Float sx = -(j11 * rx - j01 * ry) / cur_det;
                    Float sy = -(-j10 * rx + j00 * ry) / cur_det;
                    const Float slen = sqrt(sx * sx + sy * sy);
                    $if(slen > step_cap) {
                        const Float scale = step_cap / slen;
                        sx *= scale;
                        sy *= scale;
                    };
                    Float alpha = 1.0f;
                    Bool accepted = false;
                    $for(bt, 4u) {
                        (void)bt;
                        const Float nx = x + alpha * sx;
                        const Float ny = y + alpha * sy;
                        const Float nr2 = nx * nx + ny * ny;
                        const auto nf = eval_pinhole_forward(
                            nx, ny, k1, k2, p1, p2, k3, k4, k5, k6);
                        const Float nrx = nf.xd - a;
                        const Float nry = nf.yd - b;
                        const Float nerr2 = nrx * nrx + nry * nry;
                        Bool step_ok = (nr2 <= r2_max) &
                                       (nf.den > 1.0e-4f) & (nf.det > 1.0e-4f) &
                                       (nerr2 < err2);
                        $if(step_ok) {
                            $for(sub, 3u) {
                                const Float frac = 0.25f * cast<float>(sub + 1u);
                                const auto mf = eval_pinhole_forward(
                                    x + frac * (nx - x), y + frac * (ny - y),
                                    k1, k2, p1, p2, k3, k4, k5, k6);
                                step_ok = step_ok & (mf.den > 1.0e-4f) & (mf.det > 1.0e-4f);
                            };
                        };
                        $if(step_ok) {
                            x = nx;
                            y = ny;
                            rx = nrx;
                            ry = nry;
                            err2 = nerr2;
                            cur_den = nf.den;
                            cur_det = nf.det;
                            j00 = nf.j00;
                            j01 = nf.j01;
                            j10 = nf.j10;
                            j11 = nf.j11;
                            accepted = true;
                            $break;
                        };
                        alpha *= 0.5f;
                    };
                    $if(!accepted) { $break; };
                };

                const Float ex = rx * intr.fx;
                const Float ey = ry * intr.fy;
                const Float err_px = sqrt(ex * ex + ey * ey);
                valid = ((x * x + y * y) <= r2_max) &
                        (cur_den > 1.0e-4f) & (cur_det > 1.0e-4f) & (err_px < 1.0e-2f) &
                        !isnan(x) & !isnan(y) & !isinf(x) & !isinf(y);
                $if(valid & has_tangential) {
                    // Verify the radial segment from the optical axis stays in the
                    // orientation-preserving principal component under tangential warp.
                    $for(seg, 15u) {
                        const Float frac = (1.0f / 16.0f) * cast<float>(seg + 1u);
                        const auto sf = eval_pinhole_forward(
                            frac * x, frac * y, k1, k2, p1, p2, k3, k4, k5, k6);
                        valid = valid & (sf.den > 1.0e-4f) & (sf.det > 1.0e-4f);
                    };
                };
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
            const Float3 dir = core::vector_math::normalize_or_z(
                world.direction, make_float3(0.0f, 0.0f, -1.0f));
            return {dir, dir * (parameters.camera_near * inv_z), inv_z, valid};
        };

        const auto center = eval(sample.raster);
        const auto dx = eval(sample.raster + make_float2(1.0f, 0.0f));
        const auto dy = eval(sample.raster + make_float2(0.0f, 1.0f));
        const Float3 origin =
            core::transform::point(parameters.camera_transform, pupil) + center.near_offset;
        const Float norm = 1.0f / max(cast<float>(dx.valid) + cast<float>(dy.valid), 1.0f);
        const Float dP = select(
            0.0f,
            norm * (select(0.0f, length(dx.near_offset - center.near_offset), dx.valid) +
                    select(0.0f, length(dy.near_offset - center.near_offset), dy.valid)),
            center.valid);
        const Float dD = select(
            0.0f,
            norm * (select(0.0f, length(dx.direction - center.direction), dx.valid) +
                    select(0.0f, length(dy.direction - center.direction), dy.valid)),
            center.valid);
        const Float weight = select(0.0f, 1.0f, center.valid);
        // Count out-of-domain / non-convergent samples as black without intersecting geometry.
        return {
            make_ray(origin, center.direction, 0.0f, select(0.0f, tmax_base * center.z_inverse, center.valid)),
            dP, dD, weight};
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
        const Float theta_max = table.read(base + 10u);
        const Float theta_d_max = table.read(base + 11u);
        const Bool has_kb = (k1 != 0.0f) | (k2 != 0.0f) | (k3 != 0.0f) | (k4 != 0.0f);

        const Float3 pupil = make_float3(sample_thin_lens_pupil(sample), 0.0f);
        const Float tmax = parameters.camera_far - parameters.camera_near;
        const Float f_max = luisa::compute::max(intr.fx, intr.fy);

        struct DirEval {
            Float3 direction;
            Bool valid;
        };

        const auto eval_dir = [&](Float2 px) noexcept -> DirEval {
            const Float a = (px.x - intr.cx) / intr.fx;
            const Float b = (px.y - intr.cy) / intr.fy;
            const Float theta_d = sqrt(a * a + b * b);
            Bool valid = (theta_d <= theta_d_max) & !isnan(theta_d) & !isinf(theta_d);
            Float theta = luisa::compute::min(theta_d, theta_max);

            $if(valid & has_kb & (theta_d > 1.0e-7f)) {
                // Safeguarded bracketed Newton-Bisection on the strictly
                // monotone invertible domain [0, theta_max].
                Float lo = 0.0f;
                Float hi = theta_max;
                $for(iter, 16u) {
                    (void)iter;
                    const Float t2 = theta * theta;
                    const Float f = theta * (1.0f + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - theta_d;
                    $if(abs(f) <= 1.0e-7f) { $break; };
                    const Float df = 1.0f + t2 * (3.0f * k1 + t2 * (5.0f * k2 + t2 * (7.0f * k3 + t2 * 9.0f * k4)));
                    lo = select(lo, theta, f < 0.0f);
                    hi = select(hi, theta, f > 0.0f);
                    const Float step = select(0.0f, f / df, df > 1.0e-7f);
                    const Float cand = theta - step;
                    const Bool in_bracket = (df > 1.0e-7f) & (cand > lo) & (cand < hi);
                    theta = select(0.5f * (lo + hi), cand, in_bracket);
                };
                const Float t2 = theta * theta;
                const Float p_theta = theta * (1.0f + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))));
                const Float err_px = abs(p_theta - theta_d) * f_max;
                valid = valid & (err_px < 1.0e-2f);
            };

            const Float scale = select(sin(theta) / max(theta_d, 1.0e-7f),
                                       1.0f, theta_d < 1.0e-7f);
            Float3 local = make_float3(a * scale, -b * scale, -cos(theta));
            if (sample.depth_of_field) {
                local = normalize(local * parameters.camera_focal_distance - pupil);
            }
            const auto world = lenses::camera_to_world_ray(
                parameters.camera_transform, pupil, local);
            const Float3 dir = core::vector_math::normalize_or_z(
                world.direction, make_float3(0.0f, 0.0f, -1.0f));
            return {dir, valid};
        };

        const auto center = eval_dir(sample.raster);
        const auto dx = eval_dir(sample.raster + make_float2(1.0f, 0.0f));
        const auto dy = eval_dir(sample.raster + make_float2(0.0f, 1.0f));
        const Float3 origin =
            core::transform::point(parameters.camera_transform, pupil) +
            parameters.camera_near * center.direction;
        const Float norm = 1.0f / max(cast<float>(dx.valid) + cast<float>(dy.valid), 1.0f);
        const Float dD = select(
            0.0f,
            norm * (select(0.0f, length(dx.direction - center.direction), dx.valid) +
                    select(0.0f, length(dy.direction - center.direction), dy.valid)),
            center.valid);
        const Float dP = parameters.camera_near * dD;
        const Float weight = select(0.0f, 1.0f, center.valid);
        // Count out-of-domain fisheye samples as black without intersecting geometry.
        return {make_ray(origin, center.direction, 0.0f, select(0.0f, tmax, center.valid)),
                dP, dD, weight};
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
