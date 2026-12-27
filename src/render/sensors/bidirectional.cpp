#include "bidirectional.h"

#include "../integrators/transport/bidir/normalize.h"
#include "../world/types.h"

#include <psycles/core/constants.h>
#include <psycles/core/device/disk.h>
#include <psycles/core/device/transform.h>
#include <luisa/core/mathematics.h>
#include <algorithm>
#include <cmath>

namespace psycles::render::detail::bidir {

using scene::CameraProjection;

namespace {

[[nodiscard]] Float2 sample_bidir_aperture(
    const Var<BidirCameraParams> &cam, Float2 lens_u) noexcept {
  Float2 q = make_float2(0.0f);
  $if(cam.aperture_blades < 3u) {
    q = core::sampling::sample_uniform_disk(lens_u);
  }
  $else {
    const Float corners = cast<float>(cam.aperture_blades);
    const Float u0 = clamp(lens_u.x, 0.0f, 0.99999994f);
    const Float corner = floor(u0 * corners);
    Float u = u0 * corners - corner;
    u = sqrt(max(u, 0.0f));
    const Float v = lens_u.y * u;
    u = 1.0f - u;
    const Float half_angle = core::pi / corners;
    const Float2 pt = make_float2((u + v) * cos(half_angle), (u - v) * sin(half_angle));
    const Float angle = cam.aperture_rotation + corner * (2.0f * half_angle);
    const Float c = cos(angle);
    const Float s = sin(angle);
    q = make_float2(c * pt.x - s * pt.y, s * pt.x + c * pt.y);
  };
  return make_float2(q.x * cam.inv_aperture_ratio * cam.aperture_radius,
                     q.y * cam.aperture_radius);
}

[[nodiscard]] Bool bidir_point_in_aperture(
    const Var<BidirCameraParams> &cam, Float3 pupil_cam) noexcept {
  Bool inside = false;
  $if(cam.has_dof == 0u) {
    const Float tol = 1.0e-4f * max(1.0f, length(cam.cam_pos));
    inside = dot(pupil_cam, pupil_cam) <= tol * tol;
  }
  $else {
    const Float z_tol = 1.0e-3f * max(1.0f, cam.focal_distance);
    $if(abs(pupil_cam.z) <= z_tol) {
      const Float rx = max(cam.aperture_radius * cam.inv_aperture_ratio, 1.0e-12f);
      const Float ry = max(cam.aperture_radius, 1.0e-12f);
      const Float qx = pupil_cam.x / rx;
      const Float qy = pupil_cam.y / ry;
      const Float r2 = qx * qx + qy * qy;
      $if(cam.aperture_blades < 3u) {
        inside = r2 <= 1.0f + 1.0e-5f;
      }
      $elif(r2 <= 1.0e-10f) {
        inside = true;
      }
      $else {
        const Float corners = cast<float>(cam.aperture_blades);
        const Float half_angle = core::pi / corners;
        const Float step = 2.0f * half_angle;
        const Float dphi = atan2(qy, qx) - cam.aperture_rotation;
        const Float sector = floor((dphi + half_angle) / step);
        const Float edge_angle = cam.aperture_rotation + sector * step;
        inside = (qx * cos(edge_angle) + qy * sin(edge_angle)) <= (cos(half_angle) + 1.0e-5f);
      };
    };
  };
  return inside;
}

[[nodiscard]] Var<BidirCameraRay> generate_ray_local_pupil(
    const Var<BidirCameraParams> &cam,
    UInt px, UInt py, Float2 sub_u,
    Float3 pupil_cam, Bool pupil_ok) noexcept {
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
    $if(cam.has_dof != 0u) {
      const Float3 focus_cam = make_float3(0.0f, 0.0f, cam.focal_distance);
      const Float3 dir_cam = safe_normalize(
          focus_cam - pupil_cam, make_float3(0.0f, 0.0f, 1.0f));
      const Float3 world_pupil_cam = p_cam + pupil_cam;
      const Float3 origin_cam =
          world_pupil_cam + dir_cam * (cam.near_clip / max(dir_cam.z, 1.0e-6f));
      out.lens_pos = core::transform::point(cam.cam_to_world, world_pupil_cam);
      out.origin = core::transform::point(cam.cam_to_world, origin_cam);
      out.dir = safe_normalize(
          core::transform::direction(cam.cam_to_world, dir_cam), cam.cam_forward);
    }
    $else {
      out.lens_pos = core::transform::point(cam.cam_to_world, p_cam);
      out.origin = core::transform::point(
          cam.cam_to_world, p_cam + make_float3(0.0f, 0.0f, cam.near_clip));
      out.dir = normalize(cam.cam_forward);
    };
    out.dP = 0.5f * (length(cam.camera_dx) + length(cam.camera_dy)) * cam.differential_scale;
    out.dD = 0.0f;
    out.pdf_we_dir = 1.0f;
    out.valid = in_full & pupil_ok;
  }
  $else {
    const Float3 focus_cam = p_cam * (cam.focal_distance / select(p_cam.z, 1.0f, abs(p_cam.z) <= 1.0e-12f));
    const Float3 dir_cam = select(p_cam, focus_cam - pupil_cam, cam.has_dof != 0u);
    const Float3 d_world = safe_normalize(
        core::transform::direction(cam.cam_to_world, dir_cam), cam.cam_forward);
    const Float3 lens_world = select(
        cam.cam_pos, core::transform::point(cam.cam_to_world, pupil_cam), cam.has_dof != 0u);
    const Float z_inv = 1.0f / max(abs(normalize(p_cam).z), 1.0e-6f);
    const Float3 center = core::transform::direction(cam.cam_to_world, p_cam);
    const Float3 nc = safe_normalize(center, cam.cam_forward);
    const Float raw_dD = 0.5f * (length(safe_normalize(center + cam.camera_dx, nc) - nc) +
                                 length(safe_normalize(center + cam.camera_dy, nc) - nc));
    const Float near_t = cam.near_clip * z_inv;
    out.lens_pos = lens_world;
    out.origin = lens_world + d_world * near_t;
    out.dP = near_t * raw_dD * cam.differential_scale;
    out.dir = d_world;
    out.dD = raw_dD * cam.differential_scale;
    const Float cos_t = max(dot(d_world, cam.cam_forward), 1.0e-6f);
    out.pdf_we_dir = 1.0f / (cam.image_area * cos_t * cos_t * cos_t);
    out.valid = in_full & pupil_ok;
  };
  return out;
}

} // namespace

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
  out.camera_dx = params.camera_dx;
  out.camera_dy = params.camera_dy;
  out.differential_scale =
      params.camera_differential_scale > 0.0f ? params.camera_differential_scale : 1.0f;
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

  const bool dof = (projection != CameraProjection::panorama) &&
                   (params.camera_aperture_radius > 0.0f) &&
                   (params.camera_focal_distance > 0.0f);
  out.has_dof = dof ? 1u : 0u;
  out.aperture_radius = dof ? params.camera_aperture_radius : 0.0f;
  out.focal_distance = dof ? params.camera_focal_distance : 0.0f;
  const float ratio = params.camera_aperture_ratio > 0.0f ? params.camera_aperture_ratio : 1.0f;
  out.inv_aperture_ratio = params.camera_inv_aperture_ratio > 0.0f
                               ? params.camera_inv_aperture_ratio
                               : (1.0f / ratio);
  out.aperture_blades = params.camera_aperture_blades < 3u ? 0u : params.camera_aperture_blades;
  out.aperture_rotation = params.camera_aperture_rotation;
  if (dof) {
    const float unit_area =
        out.aperture_blades == 0u
            ? core::pi
            : (0.5f * static_cast<float>(out.aperture_blades) *
               std::sin(core::two_pi / static_cast<float>(out.aperture_blades)));
    const luisa::float3 c0 = luisa::make_float3(out.cam_to_world[0]);
    const luisa::float3 c1 = luisa::make_float3(out.cam_to_world[1]);
    const float xy_scale = std::max(luisa::length(luisa::cross(c0, c1)), 1.0e-12f);
    out.lens_area = std::max(
        xy_scale * out.aperture_radius * out.aperture_radius * out.inv_aperture_ratio * unit_area,
        1.0e-20f);
  }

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
    UInt px, UInt py, Float2 sub_u,
    Float2 lens_u) noexcept {
  Float3 pupil_cam = make_float3(0.0f);
  $if(cam.has_dof != 0u) {
    pupil_cam = make_float3(sample_bidir_aperture(cam, lens_u), 0.0f);
  };
  return generate_ray_local_pupil(cam, px, py, sub_u, pupil_cam, Bool{true});
}

Var<BidirCameraRay> bidir_camera_ray_from_pupil(
    const Var<BidirCameraParams> &cam,
    UInt px, UInt py, Float2 sub_u,
    Float3 pupil_pos_world) noexcept {
  Float3 pupil_cam = make_float3(0.0f);
  const Float3 local = core::transform::point(cam.world_to_cam, pupil_pos_world);
  Bool pupil_ok = false;
  $if(cam.is_ortho != 0u) {
    const UInt full_x = cam.window_x + px;
    const UInt full_y = cam.window_y + py;
    const Bool in_full = (full_x < cam.full_width) & (full_y < cam.full_height);
    const Float film_y = cast<float>(select(0u, cam.full_height - 1u - full_y, in_full));
    const Float raster_x = cast<float>(full_x) + sub_u.x;
    const Float raster_y = film_y + (1.0f - sub_u.y);
    const Float3 p_cam = core::transform::perspective(
        cam.raster_to_cam, make_float3(raster_x, raster_y, 0.0f));
    const Float3 rel = local - p_cam;
    pupil_ok = in_full & bidir_point_in_aperture(cam, rel);
    $if(cam.has_dof != 0u) {
      pupil_cam = make_float3(rel.x, rel.y, 0.0f);
    };
  }
  $else {
    pupil_ok = bidir_point_in_aperture(cam, local);
    $if(cam.has_dof != 0u) {
      pupil_cam = make_float3(local.x, local.y, 0.0f);
    };
  };
  return generate_ray_local_pupil(cam, px, py, sub_u, pupil_cam, pupil_ok);
}

Float bidir_camera_pdf_we_dir(
    const Var<BidirCameraParams> &cam,
    Float3 lens_pos_world,
    Float3 dir_world) noexcept {
  Float result = 0.0f;
  $if(cam.is_ortho == 0u) {
    const Float cos_t = dot(dir_world, cam.cam_forward);
    $if(cos_t > 1.0e-6f) {
      const Float3 d_cam = core::transform::direction(cam.world_to_cam, dir_world);
      $if(d_cam.z > 1.0e-6f) {
        const Float3 pupil_cam = core::transform::point(cam.world_to_cam, lens_pos_world);
        const Bool pupil_ok = bidir_point_in_aperture(cam, pupil_cam);
        Float3 proj_cam = d_cam;
        $if(cam.has_dof != 0u) {
          const Float3 pupil_xy = make_float3(pupil_cam.x, pupil_cam.y, 0.0f);
          proj_cam = pupil_xy + d_cam * (cam.focal_distance / d_cam.z);
        };
        $if(pupil_ok) {
          const Float3 r = core::transform::perspective(cam.cam_to_raster, proj_cam);
          const Float fx = r.x;
          const Float fy = r.y;
          $if((fx >= 0.0f) & (fx < cast<float>(cam.full_width)) &
              (fy >= 0.0f) & (fy < cast<float>(cam.full_height))) {
            result = 1.0f / (cam.image_area * cos_t * cos_t * cos_t);
          };
        };
      };
    };
  };
  return result;
}

Float bidir_camera_pdf_we_dir(
    const Var<BidirCameraParams> &cam,
    Float3 dir_world) noexcept {
  return bidir_camera_pdf_we_dir(cam, cam.cam_pos, dir_world);
}

Float bidir_camera_we(
    const Var<BidirCameraParams> &cam,
    Float3 lens_pos_world,
    Float3 dir_world) noexcept {
  Float result = 0.0f;
  $if((cam.has_dof != 0u) & (cam.lens_area > 0.0f)) {
    const Float pdf_dir = bidir_camera_pdf_we_dir(cam, lens_pos_world, dir_world);
    $if(pdf_dir > 0.0f) {
      const Float cos_t = max(dot(dir_world, cam.cam_forward), 1.0e-6f);
      result = pdf_dir / (cam.lens_area * cos_t);
    };
  };
  return result;
}

Var<BidirCameraWiSample> bidir_camera_eval_wi_at_pupil(
    const Var<BidirCameraParams> &cam,
    Float3 ref_p,
    Float3 pupil_pos_world) noexcept {
  Var<BidirCameraWiSample> out{};
  out.valid = false;
  out.cam_pos = cam.cam_pos;
  $if(cam.is_ortho == 0u) {
    const Float3 pupil_cam = core::transform::point(cam.world_to_cam, pupil_pos_world);
    const Bool pupil_ok = bidir_point_in_aperture(cam, pupil_cam);
    Float3 pupil_cam_xy = make_float3(0.0f);
    Float3 eff_pupil_world = cam.cam_pos;
    $if(cam.has_dof != 0u) {
      pupil_cam_xy = make_float3(pupil_cam.x, pupil_cam.y, 0.0f);
      eff_pupil_world = core::transform::point(cam.cam_to_world, pupil_cam_xy);
    };
    out.cam_pos = eff_pupil_world;
    $if(pupil_ok) {
      const Float3 d = ref_p - eff_pupil_world;
      const Float dist2 = dot(d, d);
      $if(dist2 > 1.0e-12f) {
        const Float dist = sqrt(dist2);
        const Float3 wi = d / dist;
        const Float cos_t = dot(wi, cam.cam_forward);
        $if(cos_t > 1.0e-6f) {
          const Float3 p_cam = core::transform::point(cam.world_to_cam, ref_p);
          const Float3 d_cam = core::transform::direction(cam.world_to_cam, wi);
          $if((p_cam.z > 1.0e-6f) & (d_cam.z > 1.0e-6f)) {
            const Float3 proj_cam = select(
                p_cam, pupil_cam_xy + d_cam * (cam.focal_distance / d_cam.z), cam.has_dof != 0u);
            const Float z_inv = 1.0f / max(abs(normalize(proj_cam).z), 1.0e-6f);
            const Float near_t = max(cam.near_clip * z_inv, 1.0e-5f);
            const Float far_t = select(1.0e30f, cam.far_clip * z_inv, cam.far_clip > cam.near_clip);
            $if((dist > near_t) & (dist < far_t)) {
              const Float3 r = core::transform::perspective(cam.cam_to_raster, proj_cam);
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
                  out.pdf_wi = select(
                      0.0f, dist2 / max(cam.lens_area * cos_t, 1.0e-20f), cam.has_dof != 0u);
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
    };
  };
  return out;
}

Var<BidirCameraWiSample> bidir_camera_sample_wi(
    const Var<BidirCameraParams> &cam,
    Float3 ref_p,
    Float2 lens_u) noexcept {
  Float3 pupil_world = cam.cam_pos;
  $if((cam.is_ortho == 0u) & (cam.has_dof != 0u)) {
    const Float2 lens = sample_bidir_aperture(cam, lens_u);
    pupil_world = core::transform::point(cam.cam_to_world, make_float3(lens, 0.0f));
  };
  return bidir_camera_eval_wi_at_pupil(cam, ref_p, pupil_world);
}

} // namespace psycles::render::detail::bidir
