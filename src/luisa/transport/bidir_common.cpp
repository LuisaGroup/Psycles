#include "bidir_common.h"

#include <algorithm>
#include <cmath>

namespace psycles::luisa_backend::detail::bidir {

void HostAliasTable::build(const std::vector<float> &weights) {
  prob.clear();
  alias.clear();
  pmf.clear();
  total_weight = 0.0;
  const std::size_t n = weights.size();
  if (n == 0u) {
    return;
  }
  double sum = 0.0;
  for (float w : weights) {
    if (w > 0.0f && std::isfinite(w)) {
      sum += static_cast<double>(w);
    }
  }
  if (sum <= 0.0) {
    return;
  }
  total_weight = sum;
  prob.assign(n, 0.0f);
  alias.assign(n, 0u);
  pmf.assign(n, 0.0f);

  std::vector<double> scaled(n, 0.0);
  std::vector<std::uint32_t> small;
  std::vector<std::uint32_t> large;
  small.reserve(n);
  large.reserve(n);
  const double inv_sum = 1.0 / sum;
  for (std::size_t i = 0u; i < n; ++i) {
    const double w = (weights[i] > 0.0f && std::isfinite(weights[i]))
                         ? static_cast<double>(weights[i])
                         : 0.0;
    const double p = w * inv_sum;
    pmf[i] = static_cast<float>(p);
    scaled[i] = p * static_cast<double>(n);
    if (scaled[i] < 1.0) {
      small.push_back(static_cast<std::uint32_t>(i));
    } else {
      large.push_back(static_cast<std::uint32_t>(i));
    }
  }
  while (!small.empty() && !large.empty()) {
    const auto l = small.back();
    small.pop_back();
    const auto g = large.back();
    large.pop_back();
    prob[l] = static_cast<float>(scaled[l]);
    alias[l] = g;
    scaled[g] = (scaled[g] + scaled[l]) - 1.0;
    if (scaled[g] < 1.0) {
      small.push_back(g);
    } else {
      large.push_back(g);
    }
  }
  for (auto g : large) {
    prob[g] = 1.0f;
    alias[g] = g;
  }
  for (auto l : small) {
    prob[l] = 1.0f;
    alias[l] = l;
  }
}

std::uint32_t HostAliasTable::sample_host(float u, float *out_pmf) const noexcept {
  if (prob.empty()) {
    if (out_pmf) {
      *out_pmf = 0.0f;
    }
    return 0u;
  }
  const float clamped = std::clamp(u, 0.0f, 0.99999994f);
  const float scaled = clamped * static_cast<float>(prob.size());
  const std::uint32_t i = std::min(
      static_cast<std::uint32_t>(scaled),
      static_cast<std::uint32_t>(prob.size() - 1u));
  const float frac = scaled - static_cast<float>(i);
  const std::uint32_t picked = (frac < prob[i]) ? i : alias[i];
  if (out_pmf) {
    *out_pmf = pmf[picked];
  }
  return picked;
}

BidirCameraParams build_bidir_camera_params(
    const RenderKernelParameters &params,
    CameraProjection projection,
    const PixelWindow &window) noexcept {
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
  out.window_x = window.x;
  out.window_y = window.y;
  out.window_w = std::max(window.width, 1u);
  out.window_h = std::max(window.height, 1u);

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
  // Psycles film rows are top-to-bottom; Cycles raster rows are bottom-to-top.
  const Float cycles_y = cast<float>(cam.full_height - 1u - full_y);
  const Float raster_x = cast<float>(full_x) + sub_u.x;
  const Float raster_y = cycles_y + (1.0f - sub_u.y);
  const Float3 p_cam = cycles_transform::perspective(
      cam.raster_to_cam, make_float3(raster_x, raster_y, 0.0f));
  $if(cam.is_ortho != 0u) {
    out.origin = cycles_transform::point(cam.cam_to_world, p_cam + make_float3(0.0f, 0.0f, cam.near_clip));
    out.dir = normalize(cam.cam_forward);
    out.pdf_we_dir = 1.0f;
    out.valid = true;
  }
  $else {
    const Float3 d_world = safe_normalize(cycles_transform::direction(cam.cam_to_world, p_cam), cam.cam_forward);
    const Float z_inv = 1.0f / max(abs(normalize(p_cam).z), 1.0e-6f);
    out.origin = cam.cam_pos + d_world * (cam.near_clip * z_inv);
    out.dir = d_world;
    const Float cos_t = max(dot(d_world, cam.cam_forward), 1.0e-6f);
    out.pdf_we_dir = 1.0f / (cam.image_area * cos_t * cos_t * cos_t);
    out.valid = true;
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
      const Float3 d_cam = cycles_transform::direction(cam.world_to_cam, dir_world);
      $if(d_cam.z > 1.0e-6f) {
        const Float3 r = cycles_transform::perspective(cam.cam_to_raster, d_cam);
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
        const Float3 p_cam = cycles_transform::point(cam.world_to_cam, ref_p);
        $if(p_cam.z > 1.0e-6f) {
          const Float3 r = cycles_transform::perspective(cam.cam_to_raster, p_cam);
          const Float rx = r.x;
          const Float ry = r.y;
          $if((rx >= 0.0f) & (rx < cast<float>(cam.full_width)) &
              (ry >= 0.0f) & (ry < cast<float>(cam.full_height))) {
            const Int full_x = clamp(cast<int>(rx), 0, cast<int>(cam.full_width) - 1);
            const Int cycles_y = clamp(cast<int>(ry), 0, cast<int>(cam.full_height) - 1);
            const Int full_y = cast<int>(cam.full_height) - 1 - cycles_y;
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

void BidirSplatFilm::initialize(Device &device,
                                std::uint32_t pixel_count,
                                bool enable_shader_cache) {
  _pixel_count = std::max(pixel_count, 1u);
  if (!_splat_rgb || _splat_rgb.size() < static_cast<std::size_t>(_pixel_count) * 3u) {
    _splat_rgb = device.create_buffer<float>(static_cast<std::size_t>(_pixel_count) * 3u);
  }
  const ShaderOption opt{.enable_cache = enable_shader_cache};
  if (!_clear_shader) {
    Kernel1D clear_k = [](BufferFloat splat, UInt n) noexcept {
      set_block_size(256u);
      const UInt i = dispatch_x();
      $if(i < n) {
        splat.write(i, 0.0f);
      };
    };
    _clear_shader = device.compile(clear_k, opt);
  }
  if (!_resolve_shader) {
    Kernel1D resolve_k = [](BufferFloat splat,
                            BufferFloat4 combined,
                            BufferUInt sample_count,
                            UInt px_count,
                            UInt samples,
                            Float splat_scale,
                            UInt add_count) noexcept {
      set_block_size(256u);
      const UInt i = dispatch_x();
      $if(i < px_count) {
        const UInt base = i * 3u;
        const Float3 s = make_float3(splat.read(base + 0u),
                                     splat.read(base + 1u),
                                     splat.read(base + 2u)) * splat_scale;
        Float4 c = combined.read(i);
        c.x += select(0.0f, s.x, !isnan(s.x) & !isinf(s.x));
        c.y += select(0.0f, s.y, !isnan(s.y) & !isinf(s.y));
        c.z += select(0.0f, s.z, !isnan(s.z) & !isinf(s.z));
        $if(add_count != 0u) {
          c.w += cast<float>(samples);
          sample_count.write(i, sample_count.read(i) + samples);
        };
        combined.write(i, c);
      };
    };
    _resolve_shader = device.compile(resolve_k, opt);
  }
}

void BidirSplatFilm::clear(Stream &stream) {
  const std::uint32_t total = _pixel_count * 3u;
  stream << _clear_shader(_splat_rgb, total).dispatch(total);
}

void BidirSplatFilm::add_to_combined(Stream &stream,
                                     BufferView<luisa::float4> combined,
                                     BufferView<luisa::uint> sample_count,
                                     std::uint32_t pixel_count,
                                     std::uint32_t samples,
                                     float splat_scale,
                                     bool also_add_sample_count) {
  stream << _resolve_shader(_splat_rgb, combined, sample_count,
                            pixel_count, samples, splat_scale,
                            also_add_sample_count ? 1u : 0u)
                .dispatch(pixel_count);
}

} // namespace psycles::luisa_backend::detail::bidir
