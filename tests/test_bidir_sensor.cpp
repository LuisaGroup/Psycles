// SPDX-License-Identifier: Apache-2.0
#include "../src/render/lenses/projection.h"
#include "../src/render/sensors/bidirectional.h"
#include "../src/render/world/types.h"

#include <psycles/core/constants.h>
#include <psycles/core/device/pack.h>
#include <psycles/core/device/transform.h>
#include <psycles/render/sensors/projection.h>
#include <psycles/scene/camera.h>
#include <luisa/luisa-compute.h>

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace luisa::compute;
namespace sensor = psycles::render::detail::bidir;
using psycles::scene::CameraProjection;
using psycles::scene::PixelWindow;
using psycles::render::detail::RenderKernelParameters;

constexpr PixelWindow full{0u, 0u, 8u, 6u};
constexpr PixelWindow crop{2u, 1u, 4u, 3u};
constexpr float u = 0.25f, v = 0.75f;
constexpr float clip = 0.125f;
constexpr unsigned stride = 5u;

RenderKernelParameters parameters(bool ortho) {
  RenderKernelParameters params{};
  params.full_width = full.width;
  params.full_height = full.height;
  params.camera_near = clip;
  params.camera_far = 100.0f;
  params.camera_transform = luisa::float4x4{
      luisa::make_float4(1.f, 0.f, 0.f, 0.f), luisa::make_float4(0.f, 1.f, 0.f, 0.f),
      luisa::make_float4(0.f, 0.f, 1.f, 0.f), luisa::make_float4(1.f, -2.f, 3.f, 1.f)};
  const auto cam_to_raster = luisa::float4x4{
      luisa::make_float4(8.f, 0.f, 0.f, 0.f), luisa::make_float4(0.f, 8.f, 0.f, 0.f),
      ortho ? luisa::make_float4(0.f, 0.f, 1.f, 0.f) : luisa::make_float4(4.f, 3.f, 1.f, 1.f),
      ortho ? luisa::make_float4(4.f, 3.f, 0.f, 1.f) : luisa::make_float4(0.f, 0.f, -1.f, 0.f)};
  params.camera_raster_to_camera = luisa::inverse(cam_to_raster);
  return params;
}

bool close_to(float value, float expected) {
  return std::abs(value - expected) <= 2.0e-5f;
}

bool check(const luisa::float4 *result, unsigned x, unsigned y, bool ortho) {
  // Analytic projection of a top-down film sample onto the unit plane.
  const float dx = (static_cast<float>(x) + u - 4.f) / 8.f;
  const float dy = (3.f - static_cast<float>(y) - v) / 8.f;
  const float norm = std::sqrt(1.f + dx * dx + dy * dy);
  const float pdf = norm * norm * norm / 0.75f;
  const auto &origin = result[0];
  const auto &direction = result[1];
  const auto &weights = result[2];
  const float offset = ortho ? 1.f : clip;
  if (origin.w != 1.f || !close_to(origin.x, 1.f + dx * offset) ||
      !close_to(origin.y, -2.f + dy * offset) || !close_to(origin.z, 3.f - clip) ||
      !close_to(direction.x, ortho ? 0.f : dx / norm) ||
      !close_to(direction.y, ortho ? 0.f : dy / norm) ||
      !close_to(direction.z, ortho ? -1.f : -1.f / norm) ||
      !close_to(direction.w, ortho ? 1.f : pdf) || weights.w != 0.f) {
    return false;
  }
  // Current orthographic support is forward-only. Reverse connections and
  // directional density queries are explicitly unavailable.
  if (ortho) { return weights.x == 0.f && weights.y == 0.f; }

  // Directional density uses the whole film. Only splatting is crop-limited.
  if (!close_to(weights.x, pdf)) { return false; }
  if (x < crop.x || x >= crop.x + crop.width || y < crop.y || y >= crop.y + crop.height) {
    return weights.y == 0.f;
  }
  const float px = static_cast<float>(x - crop.x);
  const float py = static_cast<float>(y - crop.y);
  const auto &pixel = result[3];
  const auto &reverse = result[4];
  return weights.y == 1.f && close_to(weights.z, pdf) &&
         close_to(pixel.x, px + u) && close_to(pixel.y, py + v) &&
         pixel.z == px && pixel.w == py &&
         close_to(reverse.x, direction.x) && close_to(reverse.y, direction.y) &&
         close_to(reverse.z, direction.z) && close_to(reverse.w, 2.f + clip * norm);
}

RenderKernelParameters thin_lens_parameters(
    bool ortho, float aperture_radius, unsigned blades, float rotation, float ratio) {
  auto params = parameters(ortho);
  const float angle = 0.4363323f; // 25 deg yaw
  const float ca = std::cos(angle);
  const float sa = std::sin(angle);
  params.camera_far = 50.0f;
  params.camera_transform = luisa::float4x4{
      luisa::make_float4(ca, 0.f, -sa, 0.f),
      luisa::make_float4(0.f, 1.f, 0.f, 0.f),
      luisa::make_float4(sa, 0.f, ca, 0.f),
      luisa::make_float4(1.2f, -0.7f, 3.4f, 1.f)};
  params.camera_aperture_radius = aperture_radius;
  params.camera_focal_distance = 3.5f;
  params.camera_aperture_ratio = ratio;
  params.camera_inv_aperture_ratio = 1.0f / ratio;
  params.camera_aperture_blades = blades;
  params.camera_aperture_rotation = rotation;
  return params;
}

bool close_rel(float value, float expected, float tol = 2.0e-5f) {
  return std::abs(value - expected) <= tol * std::max(1.0f, std::abs(expected));
}

bool check_thin_lens(Device &device, Stream &stream) {
  // 1. Forward/reverse focus-plane round-trip, obliquity Jacobian, and aperture boundaries.
  // Output stride per pixel: 16 float4 records.
  constexpr unsigned tl_stride = 16u;
  Kernel1D tl_probe = [tl_stride](Var<sensor::BidirCameraParams> source,
                         Var<sensor::BidirCameraParams> target,
                         Float2 lens_u_a, Float2 lens_u_b,
                         Float t_near, Float t_far,
                         Float3 pupil_inside, Float3 pupil_outside,
                         BufferFloat4 out) noexcept {
    const UInt i = dispatch_x();
    const UInt base = i * tl_stride;
    const UInt px = i % source.window_w;
    const UInt py = i / source.window_w;
    const auto ray_a = sensor::bidir_camera_generate_ray(
        source, px, py, make_float2(u, v), lens_u_a);
    const auto ray_b = sensor::bidir_camera_generate_ray(
        source, px, py, make_float2(u, v), lens_u_b);
    const auto ray_p = sensor::bidir_camera_ray_from_pupil(
        source, px, py, make_float2(u, v), ray_a.lens_pos);

    const Float3 focus_a = ray_a.lens_pos + ray_a.dir *
        ((source.focal_distance - dot(ray_a.lens_pos - source.cam_pos, source.cam_forward)) /
         max(dot(ray_a.dir, source.cam_forward), 1.0e-6f));
    const Float3 focus_b = ray_b.lens_pos + ray_b.dir *
        ((source.focal_distance - dot(ray_b.lens_pos - source.cam_pos, source.cam_forward)) /
         max(dot(ray_b.dir, source.cam_forward), 1.0e-6f));

    const Float3 ref_near = ray_a.lens_pos + ray_a.dir * t_near;
    const Float3 ref_far = ray_b.lens_pos + ray_b.dir * t_far;
    const auto wi_near = sensor::bidir_camera_eval_wi_at_pupil(target, ref_near, ray_a.lens_pos);
    const auto wi_far = sensor::bidir_camera_eval_wi_at_pupil(target, ref_far, ray_b.lens_pos);
    const Float pdf_a = sensor::bidir_camera_pdf_we_dir(target, ray_a.lens_pos, ray_a.dir);
    const Float we_a = sensor::bidir_camera_we(target, ray_a.lens_pos, ray_a.dir);

    const auto ray_in_edge = sensor::bidir_camera_ray_from_pupil(
        source, px, py, make_float2(u, v), pupil_inside);
    const auto wi_in_edge = sensor::bidir_camera_eval_wi_at_pupil(
        target, ray_in_edge.lens_pos + ray_in_edge.dir * t_near, pupil_inside);
    const Float pdf_in_edge = sensor::bidir_camera_pdf_we_dir(
        target, pupil_inside, ray_in_edge.dir);

    const auto ray_out_edge = sensor::bidir_camera_ray_from_pupil(
        source, px, py, make_float2(u, v), pupil_outside);
    const auto wi_out_edge = sensor::bidir_camera_eval_wi_at_pupil(
        target, ref_near, pupil_outside);
    const Float pdf_out_edge = sensor::bidir_camera_pdf_we_dir(
        target, pupil_outside, ray_a.dir);

    out.write(base + 0u, make_float4(ray_a.origin, cast<float>(ray_a.valid)));
    out.write(base + 1u, make_float4(ray_a.dir, ray_a.pdf_we_dir));
    out.write(base + 2u, make_float4(ray_a.lens_pos, cast<float>(ray_p.valid)));
    out.write(base + 3u, make_float4(focus_a - focus_b, length(ray_p.origin - ray_a.origin) +
                                                        length(ray_p.dir - ray_a.dir)));
    out.write(base + 4u, make_float4(ray_b.lens_pos - ray_a.lens_pos, abs(ray_p.pdf_we_dir - ray_a.pdf_we_dir)));
    out.write(base + 5u, make_float4(pdf_a, we_a, cast<float>(wi_near.valid), cast<float>(wi_far.valid)));
    out.write(base + 6u, make_float4(wi_near.pixel.x, wi_near.pixel.y,
                                     cast<float>(wi_near.px), cast<float>(wi_near.py)));
    out.write(base + 7u, make_float4(wi_near.wi_from_cam, wi_near.dist));
    out.write(base + 8u, make_float4(wi_near.we_splat, wi_near.pdf_wi,
                                     dot(wi_near.wi_from_cam, target.cam_forward), 0.f));
    out.write(base + 9u, make_float4(wi_far.pixel.x, wi_far.pixel.y, wi_far.dist, wi_far.pdf_wi));
    out.write(base + 10u, make_float4(wi_far.we_splat, dot(wi_far.wi_from_cam, target.cam_forward),
                                      wi_far.cam_pos.x, wi_far.cam_pos.y));
    out.write(base + 11u, make_float4(cast<float>(ray_in_edge.valid), cast<float>(wi_in_edge.valid),
                                      pdf_in_edge, cast<float>(ray_out_edge.valid)));
    out.write(base + 12u, make_float4(cast<float>(wi_out_edge.valid), pdf_out_edge, 0.f, 0.f));
    out.write(base + 13u, make_float4(wi_near.cam_pos - ray_a.lens_pos, 0.f));
  };
  auto tl_shader = device.compile(tl_probe);

  struct ThinLensCase {
    const char *label;
    bool ortho;
    float aperture_radius;
    unsigned blades;
    float rotation;
    float ratio;
  };
  const std::array<ThinLensCase, 4u> cases{{
      {"circular_dof", false, 0.45f, 0u, 0.0f, 1.0f},
      {"hex_anamorphic_dof", false, 0.45f, 6u, 0.37f, 1.6f},
      {"pinhole_delta", false, 0.0f, 6u, 0.37f, 1.6f},
      {"ortho_hex_dof", true, 0.45f, 6u, 0.37f, 1.6f},
  }};
  constexpr float t_near = 1.2f;
  constexpr float t_far = 6.8f;

  for (const auto &tc : cases) {
    const auto params = thin_lens_parameters(
        tc.ortho, tc.aperture_radius, tc.blades, tc.rotation, tc.ratio);
    const auto proj = tc.ortho ? CameraProjection::orthographic : CameraProjection::perspective;
    const auto sensor_for = [&](PixelWindow window) {
      auto launch = params;
      launch.window_x = window.x;
      launch.window_y = window.y;
      launch.window_width = window.width;
      return sensor::build_bidir_camera_params(launch, proj, {window.width, window.height});
    };
    const auto target = sensor_for(crop);
    // Test points along the edge normal (angle = rotation):
    // circumradius = 1.0, 6-blade apothem = cos(pi/6) = 0.8660254.
    const auto world_pupil_at = [&](float norm_r, float ang) -> luisa::float3 {
      const float lx = norm_r * std::cos(ang) * target.inv_aperture_ratio * target.aperture_radius;
      const float ly = norm_r * std::sin(ang) * target.aperture_radius;
      const auto p = target.cam_to_world * luisa::make_float4(lx, ly, 0.0f, 1.0f);
      return luisa::make_float3(p.x, p.y, p.z);
    };
    const luisa::float3 pupil_inside =
        tc.aperture_radius > 0.f ? world_pupil_at(0.80f, tc.rotation) : target.cam_pos;
    const float outside_r = tc.blades < 3u ? 1.05f : 0.94f;
    const luisa::float3 pupil_outside =
        tc.aperture_radius > 0.f ? world_pupil_at(outside_r, tc.rotation)
                                 : (target.cam_pos + target.cam_right * 0.05f);

    for (const auto window : {full, crop}) {
      const auto source = sensor_for(window);
      const unsigned count = window.width * window.height;
      std::vector<luisa::float4> result(count * tl_stride);
      auto output = device.create_buffer<luisa::float4>(result.size());
      stream << tl_shader(source, target, luisa::make_float2(0.83f, 0.19f),
                          luisa::make_float2(0.11f, 0.77f), t_near, t_far,
                          pupil_inside, pupil_outside, output)
                    .dispatch(count)
             << output.copy_to(result.data())
             << synchronize();

      for (unsigned i = 0u; i < count; ++i) {
        const unsigned x = window.x + i % window.width;
        const unsigned y = window.y + i / window.width;
        const bool in_crop =
            x >= crop.x && x < crop.x + crop.width && y >= crop.y && y < crop.y + crop.height;
        const auto *r = result.data() + i * tl_stride;
        if (r[0].w != 1.f || r[2].w != 1.f) {
          std::cerr << tc.label << ": invalid forward ray at (" << x << "," << y << ")\n";
          return false;
        }
        const float focus_diff = std::sqrt(r[3].x * r[3].x + r[3].y * r[3].y + r[3].z * r[3].z);
        if (focus_diff > 1.0e-4f || r[3].w > 2.0e-5f || r[4].w > 1.0e-5f) {
          std::cerr << tc.label << ": focus convergence or ray_from_pupil mismatch at ("
                    << x << "," << y << ") focus_diff=" << focus_diff << "\n";
          return false;
        }
        const float pupil_sep = std::sqrt(r[4].x * r[4].x + r[4].y * r[4].y + r[4].z * r[4].z);
        if (tc.aperture_radius > 0.f && pupil_sep < 0.05f) {
          std::cerr << tc.label << ": distinct lens_u did not move pupil\n";
          return false;
        }
        if (tc.aperture_radius == 0.f) {
          const float len_diff =
              std::sqrt(r[13].x * r[13].x + r[13].y * r[13].y + r[13].z * r[13].z);
          if (len_diff > 1.0e-5f || pupil_sep > 1.0e-5f) {
            std::cerr << tc.label << ": pinhole delta moved pupil\n";
            return false;
          }
        }
        if (tc.ortho) {
          if (r[5].x != 0.f || r[5].y != 0.f || r[5].z != 0.f || r[5].w != 0.f) {
            std::cerr << tc.label << ": ortho must disable reverse connections\n";
            return false;
          }
          continue;
        }
        // Perspective assertions: directional PDF on full film, reverse round-trip in crop.
        const float expected_cos_a =
            r[1].x * target.cam_forward.x + r[1].y * target.cam_forward.y + r[1].z * target.cam_forward.z;
        const float expected_pdf_dir_a =
            1.0f / (target.image_area * expected_cos_a * expected_cos_a * expected_cos_a);
        if (!close_rel(r[1].w, expected_pdf_dir_a) || !close_rel(r[5].x, expected_pdf_dir_a)) {
          std::cerr << tc.label << ": pdf_we_dir mismatch at (" << x << "," << y << ")\n";
          return false;
        }
        if (tc.aperture_radius > 0.f) {
          const float expected_we_a = expected_pdf_dir_a / (target.lens_area * expected_cos_a);
          if (!close_rel(r[5].y, expected_we_a)) {
            std::cerr << tc.label << ": We mismatch\n";
            return false;
          }
          if (r[11].x != 1.f || r[11].z <= 0.f || r[11].w != 0.f || r[12].x != 0.f || r[12].y != 0.f) {
            std::cerr << tc.label << ": aperture boundary check failed (inside vs outside)\n";
            return false;
          }
          if (in_crop && r[11].y != 1.f) {
            std::cerr << tc.label << ": inside-apothem reverse check rejected inside crop\n";
            return false;
          }
        } else {
          if (r[5].y != 0.f || r[8].y != 0.f || r[11].w != 0.f || r[12].x != 0.f || r[12].y != 0.f) {
            std::cerr << tc.label << ": pinhole control leaked non-zero aperture terms\n";
            return false;
          }
        }
        if (!in_crop) {
          if (r[5].z != 0.f || r[5].w != 0.f) {
            std::cerr << tc.label << ": crop-outside accepted reverse splat\n";
            return false;
          }
          continue;
        }
        if (r[5].z != 1.f || r[5].w != 1.f) {
          std::cerr << tc.label << ": crop-inside rejected reverse round-trip at ("
                    << x << "," << y << ")\n";
          return false;
        }
        const float px = static_cast<float>(x - crop.x);
        const float py = static_cast<float>(y - crop.y);
        if (!close_rel(r[6].x, px + u) || !close_rel(r[6].y, py + v) ||
            r[6].z != px || r[6].w != py ||
            !close_rel(r[7].x, r[1].x) || !close_rel(r[7].y, r[1].y) ||
            !close_rel(r[7].z, r[1].z) || !close_rel(r[7].w, t_near) ||
            !close_rel(r[9].x, px + u) || !close_rel(r[9].y, py + v) || !close_rel(r[9].z, t_far)) {
          std::cerr << tc.label << ": round-trip pixel/dir/dist mismatch\n";
          return false;
        }
        if (tc.aperture_radius > 0.f) {
          const float expected_pdf_wi_near = (t_near * t_near) / (target.lens_area * r[8].z);
          const float expected_pdf_wi_far = (t_far * t_far) / (target.lens_area * r[10].y);
          if (!close_rel(r[8].y, expected_pdf_wi_near) || !close_rel(r[9].w, expected_pdf_wi_far)) {
            std::cerr << tc.label << ": solid-angle connection pdf_wi Jacobian mismatch\n";
            return false;
          }
          const float ratio_we = r[5].y / r[8].y;
          const float ratio_splat = r[8].x / (t_near * t_near);
          if (!close_rel(ratio_we, ratio_splat)) {
            std::cerr << tc.label << ": We / pdf_wi != we_splat / dist^2\n";
            return false;
          }
        }
      }
    }
  }

  // 2. Hemisphere solid-angle normalization integral of bidir_camera_pdf_we_dir at an off-center pupil point.
  constexpr unsigned grid = 256u;
  constexpr unsigned hemi_n = grid * grid;
  Kernel1D hemi_int = [grid](Var<sensor::BidirCameraParams> cam, Float2 u_lens, BufferFloat out) noexcept {
    const UInt idx = dispatch_x();
    const UInt ix = idx % grid;
    const UInt iy = idx / grid;
    const Float cos_t = (cast<float>(iy) + 0.5f) / cast<float>(grid);
    const Float sin_t = sqrt(max(1.0f - cos_t * cos_t, 0.0f));
    const Float phi = psycles::core::two_pi * ((cast<float>(ix) + 0.5f) / cast<float>(grid));
    const Float3 local_dir = make_float3(sin_t * cos(phi), sin_t * sin(phi), cos_t);
    const Float3 world_dir = normalize(psycles::core::transform::direction(cam.cam_to_world, local_dir));
    const auto ray = sensor::bidir_camera_generate_ray(cam, 0u, 0u, make_float2(0.5f, 0.5f), u_lens);
    const Float pdf = sensor::bidir_camera_pdf_we_dir(cam, ray.lens_pos, world_dir);
    out.write(idx, pdf * psycles::core::two_pi);
  };
  auto hemi_shader = device.compile(hemi_int);
  auto hemi_buf = device.create_buffer<float>(hemi_n);
  std::vector<float> hemi_host(hemi_n);
  for (unsigned blades : {0u, 6u}) {
    const auto p = thin_lens_parameters(false, 0.45f, blades, 0.37f, 1.6f);
    const auto cam = sensor::build_bidir_camera_params(
        p, CameraProjection::perspective, {full.width, full.height});
    stream << hemi_shader(cam, luisa::make_float2(0.81f, 0.27f), hemi_buf).dispatch(hemi_n)
           << hemi_buf.copy_to(hemi_host.data())
           << synchronize();
    double sum = 0.0;
    for (float x : hemi_host) { sum += static_cast<double>(x); }
    const double integral = sum / static_cast<double>(hemi_n);
    if (std::abs(integral - 1.0) > 1.5e-2) {
      std::cerr << "Hemisphere integral of bidir_camera_pdf_we_dir failed for blades="
                << blades << ": integral=" << integral << "\n";
      return false;
    }
  }
  return true;
}

bool check_differentials(Device &dev, Stream &stream) {
  auto standard_lens = psycles::render::detail::make_standard_lens();
  auto dummy_table = dev.create_buffer<float>(16u);
  const auto compile_probe = [&](CameraProjection proj, bool dof, unsigned blades, float rot) {
    Kernel1D k = [standard_lens, proj, dof, blades, rot](
                     Var<RenderKernelParameters> rp,
                     Var<sensor::BidirCameraParams> cam,
                     BufferFloat dummy,
                     Float2 lens_u,
                     BufferFloat4 out) noexcept {
      const UInt i = dispatch_x();
      const UInt px = i % cam.window_w;
      const UInt py = i / cam.window_w;
      const UInt full_x = cam.window_x + px;
      const UInt full_y = cam.window_y + py;
      const Float film_y = cast<float>(cam.full_height - 1u - full_y);
      const Float2 raster = make_float2(cast<float>(full_x) + u, film_y + (1.0f - v));
      const UInt dummy_u = 0u;
      const Float3 lens_time = make_float3(0.5f, lens_u.x, lens_u.y);
      const psycles::render::LensParameters lp{
          rp.full_width, rp.full_height, rp.camera_transform, rp.camera_raster_to_camera,
          rp.camera_dx, rp.camera_dy, rp.camera_near, rp.camera_far, rp.camera_shift_x, rp.camera_shift_y,
          rp.camera_focal_distance, rp.camera_aperture_radius, rp.camera_inv_aperture_ratio,
          rp.camera_differential_scale, rp.camera_distortion, rp.camera_film};
      const auto ref = standard_lens->project({
          {dummy, 0u}, lp, raster, lens_time, proj, dof, blades, rot,
          dummy_u, dummy_u, nullptr, nullptr, false});
      const auto br = sensor::bidir_camera_generate_ray(
          cam, px, py, make_float2(u, v), lens_u);
      const auto br_p = sensor::bidir_camera_ray_from_pupil(
          cam, px, py, make_float2(u, v), br.lens_pos);
      out.write(i * 2u + 0u, make_float4(ref.differential_position, ref.differential_direction,
                                         br.dP, br.dD));
      out.write(i * 2u + 1u, make_float4(br_p.dP, br_p.dD,
                                         length(br.origin - ref.ray->origin()),
                                         length(br.dir - ref.ray->direction())));
    };
    return dev.compile(k);
  };

  struct DiffCase {
    const char *label;
    CameraProjection proj;
    float aperture_radius;
    float diff_scale;
  };
  const std::array<DiffCase, 5u> cases{{
      {"persp_pinhole", CameraProjection::perspective, 0.0f, 1.0f},
      {"persp_dof", CameraProjection::perspective, 0.35f, 1.0f},
      {"persp_dof_scaled", CameraProjection::perspective, 0.35f, 0.25f},
      {"ortho_pinhole", CameraProjection::orthographic, 0.0f, 1.0f},
      {"ortho_dof_scaled", CameraProjection::orthographic, 0.35f, 0.25f},
  }};

  for (const auto &dc : cases) {
    psycles::scene::CameraDesc desc{};
    desc.projection = dc.proj;
    desc.near_clip = 0.1f;
    desc.far_clip = 100.0f;
    desc.aperture_radius = dc.aperture_radius;
    desc.focal_distance = 4.0f;
    desc.aperture_ratio = 1.4f;
    desc.aperture_blades = 6u;
    desc.aperture_rotation = 0.25f;
    desc.orthographic_scale = 6.0f;
    const float ang = 0.35f;
    const float ca = std::cos(ang);
    const float sa = std::sin(ang);
    desc.transform.elements = {
        ca,  0.f, -sa, 0.f,
        0.f, 1.f,  0.f, 0.f,
        sa,  0.f,  ca,  0.f,
        1.5f, -0.8f, 5.2f, 1.f};
    const auto proj_data = psycles::render::sensors::make_projection(desc, full.width, full.height);
    RenderKernelParameters rp{};
    rp.window_x = crop.x;
    rp.window_y = crop.y;
    rp.window_width = crop.width;
    rp.full_width = full.width;
    rp.full_height = full.height;
    rp.camera_near = desc.near_clip;
    rp.camera_far = desc.far_clip;
    rp.camera_focal_distance = desc.focal_distance;
    rp.camera_aperture_radius = desc.aperture_radius;
    rp.camera_aperture_ratio = desc.aperture_ratio;
    rp.camera_inv_aperture_ratio = 1.0f / desc.aperture_ratio;
    rp.camera_aperture_blades = desc.aperture_blades;
    rp.camera_aperture_rotation = desc.aperture_rotation;
    rp.camera_transform = psycles::core::device::pack(desc.transform);
    rp.camera_raster_to_camera = psycles::core::device::pack(proj_data.raster_to_camera);
    rp.camera_dx = psycles::core::device::pack(proj_data.dx);
    rp.camera_dy = psycles::core::device::pack(proj_data.dy);
    rp.camera_differential_scale = dc.diff_scale;

    const auto cam = sensor::build_bidir_camera_params(rp, dc.proj, {crop.width, crop.height});
    const unsigned count = crop.width * crop.height;
    auto probe_shader = compile_probe(dc.proj, dc.aperture_radius > 0.f, 6u, 0.25f);
    std::vector<luisa::float4> host_out(count * 2u);
    auto dev_out = dev.create_buffer<luisa::float4>(host_out.size());
    stream << probe_shader(rp, cam, dummy_table, luisa::make_float2(0.73f, 0.29f), dev_out)
                  .dispatch(count)
           << dev_out.copy_to(host_out.data())
           << synchronize();
    for (unsigned i = 0u; i < count; ++i) {
      const auto &d = host_out[i * 2u + 0u];
      const auto &p = host_out[i * 2u + 1u];
      if (!(d.x > 0.0f) || std::abs(d.z - d.x) > 1.0e-5f || std::abs(d.w - d.y) > 1.0e-5f ||
          std::abs(p.x - d.x) > 1.0e-5f || std::abs(p.y - d.y) > 1.0e-5f ||
          p.z > 1.0e-4f || p.w > 1.0e-4f) {
        std::cerr << dc.label << " differential mismatch at idx=" << i
                  << ": ref=(" << d.x << "," << d.y << ") bidir=(" << d.z << "," << d.w
                  << ") pupil=(" << p.x << "," << p.y << ") ray_diff=(" << p.z << "," << p.w << ")\n";
        return false;
      }
    }
  }
  return true;
}
} // namespace

int main(int argc, char **argv) {
  Context context{argv[0]};
  auto device = context.create_device(argc > 1 ? argv[1] : "fallback");
  auto stream = device.create_stream();
  Kernel1D probe = [](Var<sensor::BidirCameraParams> source,
                      Var<sensor::BidirCameraParams> target, BufferFloat4 out) noexcept {
    const UInt i = dispatch_x();
    const UInt base = i * stride;
    const auto ray = sensor::bidir_camera_generate_ray(
        source, i % source.window_w, i / source.window_w, make_float2(u, v));
    const auto pdf = sensor::bidir_camera_pdf_we_dir(target, ray.dir);
    const auto back_pdf = sensor::bidir_camera_pdf_we_dir(target, -ray.dir);
    const auto wi = sensor::bidir_camera_sample_wi(target, ray.origin + ray.dir * 2.f);
    out.write(base, make_float4(ray.origin, cast<float>(ray.valid)));
    out.write(base + 1u, make_float4(ray.dir, ray.pdf_we_dir));
    Float splat = 0.f;
    $if(wi.valid) {
      splat = wi.we_splat;
      out.write(base + 3u, make_float4(wi.pixel.x, wi.pixel.y, cast<float>(wi.px), cast<float>(wi.py)));
      out.write(base + 4u, make_float4(wi.wi_from_cam, wi.dist));
    };
    out.write(base + 2u, make_float4(pdf, cast<float>(wi.valid), splat, back_pdf));
  };
  auto shader = device.compile(probe);
  for (const bool ortho : {false, true}) {
    const auto params = parameters(ortho);
    const auto projection = ortho ? CameraProjection::orthographic : CameraProjection::perspective;
    const auto sensor_for = [&](auto window) {
      auto launch = params;
      launch.window_x = window.x;
      launch.window_y = window.y;
      launch.window_width = window.width;
      return sensor::build_bidir_camera_params(launch, projection, {window.width, window.height});
    };
    const auto target = sensor_for(crop);
    for (const auto window : {full, crop}) {
      const auto source = sensor_for(window);
      const unsigned count = window.width * window.height;
      std::vector<luisa::float4> result(count * stride);
      auto output = device.create_buffer<luisa::float4>(result.size());
      stream << shader(source, target, output).dispatch(count)
             << output.copy_to(result.data()) << synchronize();
      for (unsigned i = 0; i < count; ++i) {
        const unsigned x = window.x + i % window.width;
        const unsigned y = window.y + i / window.width;
        if (!check(result.data() + i * stride, x, y, ortho)) {
          std::cerr << "Bidirectional sensor mismatch at full pixel (" << x << ", " << y
                    << "), origin (" << window.x << ", " << window.y
                    << "), orthographic=" << ortho << '\n';
          return 1;
        }
      }
    }
  }
  if (!check_thin_lens(device, stream) || !check_differentials(device, stream)) {
    return 1;
  }
  std::cout << "[PASS] bidir_sensor pinhole + thin-lens DoF + differential checks\n";
  return 0;
}
