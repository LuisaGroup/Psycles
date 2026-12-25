#pragma once

#include <psycles/io/image.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

#include <luisa/runtime/device.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace psycles::test_support {

struct SampleLimits {
  float direct{};
  float indirect{};
};

[[nodiscard]] inline bool render_with(
    render::PathScheduler scheduler,
    luisa::compute::Device &device,
    const scene::CompiledScene &compiled,
    const scene::IntegratorConfig &int_cfg,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t spp,
    std::uint32_t max_bounces,
    std::vector<float> &out_pixels,
    std::uint32_t batch_size = 0u,
    std::uint32_t frame_capacity = 4096u,
    SampleLimits limits = {}) {
  render::Engine renderer{
      luisa::compute::Device{device.impl_shared()},
      {.next_event_estimation = true,
       .scheduler = scheduler,
       .wavefront_frame_capacity = frame_capacity}};
  scene::RenderSettings settings{.full_extent = {width, height},
                             .seed = 42u,
                             .pixel_filter = scene::PixelFilter::box,
                             .filter_width = 1.0f};
  settings.integrator.integrator_config = int_cfg;
  settings.integrator.caustics_solver.clear();
  settings.integrator.max_bounces = max_bounces;
  settings.integrator.sample_clamp_direct = limits.direct;
  settings.integrator.sample_clamp_indirect = limits.indirect;
  settings.integrator.diffuse_bounces = max_bounces;
  settings.integrator.glossy_bounces = max_bounces;
  settings.integrator.transmission_bounces = max_bounces;
  settings.integrator.direct_light_sampling =
      scene::DirectLightSampling::multiple_importance_sampling;
  settings.passes = {{.kind = scene::PassKind::combined, .channels = 4u}};

  auto session = renderer.create_session(compiled, settings);
  if (!session) {
    return false;
  }
  psycles::io::MemoryOutputSink output;
  const std::uint32_t step = (batch_size > 0u) ? batch_size : spp;
  for (std::uint32_t s = 0u; s < spp; s += step) {
    const std::uint32_t cnt = std::min(step, spp - s);
    if (!session->render_samples(
            {.first = s, .count = cnt, .offset = 0u, .total = spp}, output)) {
      return false;
    }
  }
  const auto tile = output.find(scene::PassKind::combined);
  if (!tile || tile->pixels.size() != static_cast<std::size_t>(width) * height * 4u) {
    return false;
  }
  for (float v : tile->pixels) {
    if (!std::isfinite(v)) {
      return false;
    }
  }
  out_pixels = tile->pixels;
  return true;
}

[[nodiscard]] inline double mean_lum(const std::vector<float> &rgba) {
  const std::size_t n = rgba.size() / 4u;
  double s = 0.0;
  for (std::size_t i = 0u; i < n; ++i) {
    s += 0.2126 * rgba[i * 4u + 0u] + 0.7152 * rgba[i * 4u + 1u] + 0.0722 * rgba[i * 4u + 2u];
  }
  return n > 0u ? s / static_cast<double>(n) : 0.0;
}

[[nodiscard]] inline std::array<double, 3> mean_rgb_region(
    const std::vector<float> &rgba,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t y0,
    std::uint32_t y1,
    std::uint32_t x0,
    std::uint32_t x1) {
  std::array<double, 3> sum{0.0, 0.0, 0.0};
  std::size_t count = 0u;
  const std::uint32_t ey = std::min(y1, height);
  const std::uint32_t ex = std::min(x1, width);
  for (std::uint32_t y = y0; y < ey; ++y) {
    for (std::uint32_t x = x0; x < ex; ++x) {
      const std::size_t i = static_cast<std::size_t>(y) * width + x;
      sum[0] += rgba[i * 4u + 0u];
      sum[1] += rgba[i * 4u + 1u];
      sum[2] += rgba[i * 4u + 2u];
      ++count;
    }
  }
  const double inv = count > 0u ? 1.0 / static_cast<double>(count) : 0.0;
  return {sum[0] * inv, sum[1] * inv, sum[2] * inv};
}

[[nodiscard]] inline std::array<double, 3> mean_rgb(const std::vector<float> &rgba) {
  std::array<double, 3> sum{0.0, 0.0, 0.0};
  const std::size_t n = rgba.size() / 4u;
  for (std::size_t i = 0u; i < n; ++i) {
    sum[0] += rgba[i * 4u + 0u];
    sum[1] += rgba[i * 4u + 1u];
    sum[2] += rgba[i * 4u + 2u];
  }
  const double inv = n > 0u ? 1.0 / static_cast<double>(n) : 0.0;
  return {sum[0] * inv, sum[1] * inv, sum[2] * inv};
}

[[nodiscard]] inline double lum(const std::array<double, 3> &rgb) {
  return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
}

[[nodiscard]] inline double rel_err(double a, double ref) {
  return std::abs(a - ref) / std::max(std::abs(ref), 1.0e-6);
}

} // namespace psycles::test_support
