// SPDX-License-Identifier: Apache-2.0
#include "../src/render/sensors/bidirectional.h"
#include "../src/render/world/types.h"

#include <luisa/luisa-compute.h>

#include <cmath>
#include <iostream>
#include <vector>

namespace {
using namespace luisa::compute;
namespace sensor = psycles::luisa_backend::detail::bidir;
using psycles::contract::CameraProjection;
using psycles::contract::PixelWindow;
using psycles::luisa_backend::detail::RenderKernelParameters;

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
  return 0;
}
