#include "bidirectional.h"

#include "../integrators/transport/bidir/normalize.h"
#include "../world/types.h"

#include <psycles/core/device/transform.h>
#include <luisa/core/mathematics.h>
#include <algorithm>
#include <cmath>

namespace psycles::render::detail::bidir {

using scene::CameraProjection;

BidirCameraParams build_bidir_camera_params(
    const RenderKernelParameters &params,
    CameraProjection projection,
    scene::ImageExtent extent) noexcept {
  BidirCameraParams out{};
  const auto &t = params.camera_transform;
  // Matches path_tracer_camera.cpp:105: flip Z so camera forward is +Z in local space.
  out.cam_to_world = luisa::float4x4{t[0], t[1], -t[2], t[3]};
  out.world_to_cam = luisa::inverse(out.cam_to_world);
  out.raster_to_cam = params.camera_raster_to_camera;
  out.cam_to_raster = luisa::inverse(out.raster_to_cam);
  out.cam_pos = luisa::make_float3(out.cam_to_world[3].x,
                                   out.cam_to_world[3].y,
                                   out.cam_to_world[3].z);
  out.cam_right = luisa::normalize(luisa::make_float3(
      out.cam_to_world[0].x, out.cam_to_world[0].y, out.cam_to_world[0].z));
  out.cam_up = luisa::normalize(luisa::make_float3(
      out.cam_to_world[1].x, out.cam_to_world[1].y, out.cam_to_world[1].z));
  out.cam_forward = luisa::normalize(luisa::make_float3(
      out.cam_to_world[2].x, out.cam_to_world[2].y, out.cam_to_world[2].z));
  out.near_clip = params.camera_near;
  out.far_clip = params.camera_far;
  out.is_ortho = (projection == CameraProjection::orthographic) ? 1u : 0u;
  out.full_width = std::max(params.full_width, 1u);
  out.full_height = std::max(params.full_height, 1u);
  out.window_x = params.window_x;
  out.window_y = params.window_y;
  out.window_w = std::max(extent.width, 1u);
  out.window_h = std::max(extent.height, 1u);

  const auto persp_pt = [&](float rx, float ry) -> luisa::float3 {
    const luisa::float4 p = out.raster_to_cam * luisa::make_float4(rx, ry, 0.0f, 1.0f);
    const float w = std::abs(p.w) > 1.0e-12f ? (1.0f / p.w) : 1.0f;
    return luisa::make_float3(p.x * w, p.y * w, p.z * w);
  };
  const luisa::float3 p00 = persp_pt(0.0f, 0.0f);
  const luisa::float3 p10 = persp_pt(static_cast<float>(out.full_width), 0.0f);
  const luisa::float3 p01 = persp_pt(0.0f, static_cast<float>(out.full_height));
  if (out.is_ortho == 0u) {
    const luisa::float3 d00 = p00 / (std::abs(p00.z) > 1.0e-12f ? p00.z : 1.0f);
    const luisa::float3 d10 = p10 / (std::abs(p10.z) > 1.0e-12f ? p10.z : 1.0f);
    const luisa::float3 d01 = p01 / (std::abs(p01.z) > 1.0e-12f ? p01.z : 1.0f);
    const luisa::float3 dx = d10 - d00;
    const luisa::float3 dy = d01 - d00;
    out.image_area = std::max(std::abs(dx.x * dy.y - dx.y * dy.x), 1.0e-12f);
  } else {
    const luisa::float3 dx = p10 - p00;
    const luisa::float3 dy = p01 - p00;
    out.image_area = std::max(std::abs(dx.x * dy.y - dx.y * dy.x), 1.0e-12f);
  }
  return out;
}

Var<BidirCameraRay> bidir_camera_generate_ray(
    const Var<BidirCameraParams> &cam,
    UInt px, UInt py, Float2 sub_u) noexcept {
  Var<BidirCameraRay> out{};
  const UInt full_x = cam.window_x + px;
  const UInt full_y = cam.window_y + py;
  const Bool in_full = (full_x < cam.full_width) & (full_y < cam.full_height);
  // Psycles film rows are top-to-bottom; Cycles raster rows are bottom-to-top.
  const Float film_y = cast<float>(select(0u, cam.full_height - 1u - full_y, in_full));
  const Float raster_x = cast<float>(full_x) + sub_u.x;
  const Float raster_y = film_y + (1.0f - sub_u.y);
  const Float3 p_cam = core::transform::perspective(
      cam.raster_to_cam, make_float3(raster_x, raster_y, 0.0f));
  $if(cam.is_ortho != 0u) {
    out.origin = core::transform::point(cam.cam_to_world, p_cam + make_float3(0.0f, 0.0f, cam.near_clip));
    out.dir = normalize(cam.cam_forward);
    out.pdf_we_dir = 1.0f;
    out.valid = in_full;
  }
  $else {
    const Float3 d_world = safe_normalize(core::transform::direction(cam.cam_to_world, p_cam), cam.cam_forward);
    const Float z_inv = 1.0f / max(abs(normalize(p_cam).z), 1.0e-6f);
    out.origin = cam.cam_pos + d_world * (cam.near_clip * z_inv);
    out.dir = d_world;
    const Float cos_t = max(dot(d_world, cam.cam_forward), 1.0e-6f);
    out.pdf_we_dir = 1.0f / (cam.image_area * cos_t * cos_t * cos_t);
    out.valid = in_full;
  };
  return out;
}

Float bidir_camera_pdf_we_dir(
    const Var<BidirCameraParams> &cam,
    Float3 dir_world) noexcept {
  Float result = 0.0f;
  $if(cam.is_ortho == 0u) {
    const Float cos_t = dot(dir_world, cam.cam_forward);
    $if(cos_t > 1.0e-6f) {
      const Float3 d_cam = core::transform::direction(cam.world_to_cam, dir_world);
      $if(d_cam.z > 1.0e-6f) {
        const Float3 r = core::transform::perspective(cam.cam_to_raster, d_cam);
        const Float fx = r.x;
        const Float fy = r.y;
        $if((fx >= 0.0f) & (fx < cast<float>(cam.full_width)) &
            (fy >= 0.0f) & (fy < cast<float>(cam.full_height))) {
          result = 1.0f / (cam.image_area * cos_t * cos_t * cos_t);
        };
      };
    };
  };
  return result;
}

Var<BidirCameraWiSample> bidir_camera_sample_wi(
    const Var<BidirCameraParams> &cam,
    Float3 ref_p) noexcept {
  Var<BidirCameraWiSample> out{};
  out.valid = false;
  out.cam_pos = cam.cam_pos;
  $if(cam.is_ortho == 0u) {
    const Float3 d = ref_p - cam.cam_pos;
    const Float dist2 = dot(d, d);
    $if(dist2 > 1.0e-12f) {
      const Float dist = sqrt(dist2);
      const Float3 wi = d / dist;
      const Float cos_t = dot(wi, cam.cam_forward);
      $if(cos_t > 1.0e-6f) {
        const Float3 p_cam = core::transform::point(cam.world_to_cam, ref_p);
        $if(p_cam.z > 1.0e-6f) {
          const Float3 r = core::transform::perspective(cam.cam_to_raster, p_cam);
          const Float rx = r.x;
          const Float ry = r.y;
          $if((rx >= 0.0f) & (rx < cast<float>(cam.full_width)) &
              (ry >= 0.0f) & (ry < cast<float>(cam.full_height))) {
            const Int full_x = clamp(cast<int>(rx), 0, cast<int>(cam.full_width) - 1);
            const Int film_y = clamp(cast<int>(ry), 0, cast<int>(cam.full_height) - 1);
            const Int full_y = cast<int>(cam.full_height) - 1 - film_y;
            $if((full_x >= cast<int>(cam.window_x)) &
                (full_x < cast<int>(cam.window_x + cam.window_w)) &
                (full_y >= cast<int>(cam.window_y)) &
                (full_y < cast<int>(cam.window_y + cam.window_h))) {
              out.wi_from_cam = wi;
              out.dist = dist;
              out.we_splat = 1.0f / (cam.image_area * cos_t * cos_t * cos_t);
              out.pixel = make_float2(
                  rx - cast<float>(cam.window_x),
                  cast<float>(cam.full_height) - ry - cast<float>(cam.window_y));
              out.px = cast<luisa::uint>(full_x - cast<int>(cam.window_x));
              out.py = cast<luisa::uint>(full_y - cast<int>(cam.window_y));
              out.valid = true;
            };
          };
        };
      };
    };
  };
  return out;
}

} // namespace psycles::render::detail::bidir
