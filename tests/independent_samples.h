#pragma once

#include <psycles/io/image.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

#include <luisa/runtime/device.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace psycles::test_support {

// Only use this fixture for an estimator with independent samples. Disable
// temporal reuse, image-space reconstruction and neighbor sampling before
// comparing to a full raster. The film sink expands a crop and clears its
// exterior, so a window-local indexing mistake is observable in both passes.
inline bool check_independent_samples(render::Engine &engine,
                                      const scene::CompiledScene &compiled,
                                      scene::RenderSettings settings,
                                      bool compare_full = true) {
  constexpr unsigned width = 7u, height = 5u, spp = 12u;
  constexpr scene::PixelWindow full{0u, 0u, width, height};
  constexpr scene::PixelWindow crop{2u, 2u, 3u, 2u};
  settings.full_extent = {width, height};
  settings.passes = {{.kind = scene::PassKind::combined, .channels = 4u},
                     {.kind = scene::PassKind::sample_count, .channels = 1u}};
  const auto inside = [](unsigned i, scene::PixelWindow w) {
    const auto x = i % width, y = i / width;
    return x >= w.x && x < w.x + w.width && y >= w.y && y < w.y + w.height;
  };
  const auto draw = [&](scene::RenderSession &session, unsigned first, unsigned count,
                        std::vector<float> &rgba) {
    io::MemoryOutputSink sink;
    if (!session.render_samples({.first = first, .count = count, .offset = 0u, .total = spp}, sink) ||
        sink.cancelled()) { return false; }
    const auto *color = sink.find(scene::PassKind::combined);
    const auto *samples = sink.find(scene::PassKind::sample_count);
    if (!color || !samples || color->pixels.size() != width * height * 4u ||
        samples->pixels.size() != width * height) { return false; }
    for (unsigned i = 0u; i < width * height; ++i) {
      const bool active = inside(i, settings.window);
      if (samples->pixels[i] != (active ? static_cast<float>(count) : 0.f)) {
        std::cerr << "Sample count mismatch at " << i << " first=" << first
                  << " count=" << count << " actual=" << samples->pixels[i] << '\n';
        return false;
      }
      for (unsigned c = 0u; c < 4u; ++c) {
        const auto value = color->pixels[i * 4u + c];
        if (!std::isfinite(value) || (!active && value != 0.f)) { return false; }
      }
    }
    rgba = color->pixels;
    return true;
  };

  settings.window = crop;
  auto session = engine.create_session(compiled, settings);
  std::vector<float> batch, single, reference;
  if (!session || !draw(*session, 0u, spp, batch)) { return false; }
  std::vector<double> average(batch.size(), 0.0);
  for (unsigned s = 0u; s < spp; ++s) {
    session->reset(settings);
    if (!draw(*session, s, 1u, single)) { return false; }
    for (std::size_t i = 0u; i < batch.size(); ++i) { average[i] += double(single[i]) / spp; }
  }
  if (compare_full) {
    settings.window = full;
    session->reset(settings);
    if (!draw(*session, 0u, spp, reference)) { return false; }
  }

  double split_error = 0.0, crop_error = 0.0, signal = 0.0;
  for (std::size_t i = 0u; i < batch.size(); ++i) {
    if (!inside(static_cast<unsigned>(i / 4u), crop)) { continue; }
    if (i % 4u != 3u) { signal += std::abs(average[i]); }
    const double scale = std::max(1.0, std::abs(average[i]));
    split_error = std::max(split_error, std::abs(batch[i] - average[i]) / scale);
    if (compare_full) {
      crop_error = std::max(crop_error, std::abs(double(batch[i]) - reference[i]) / scale);
    }
  }
  std::cout << "Independent samples " << settings.integrator.integrator_config.plugin_name
            << " seed=" << settings.seed << " spp=" << spp << " split_error=" << split_error
            << " compare_full=" << compare_full << " crop_error=" << crop_error
            << " signal=" << signal << std::endl;
  // One accumulation and normalization per channel versus independent readback.
  constexpr auto limit = 16.0 * std::numeric_limits<float>::epsilon();
  return signal > 0.0 && split_error <= limit && crop_error <= limit;
}

inline bool check_seeded_samples(luisa::compute::Device &device,
                                 const scene::SceneSnapshot &source,
                                 const scene::IntegratorConfig &config,
                                 bool compare_full = true) {
  render::Engine engine{luisa::compute::Device{device.impl_shared()},
                        {.next_event_estimation = true,
                         .scheduler = render::PathScheduler::wavefront_staged,
                         .wavefront_frame_capacity = 64u}};
  const auto compiled = engine.compile_scene(source);
  if (!compiled.ok()) { return false; }
  bool ok = true;
  for (const auto seed : {42u, 113u}) {
    scene::RenderSettings settings{.seed = seed, .pixel_filter = scene::PixelFilter::box,
                                   .filter_width = 1.0f};
    auto &integrator = settings.integrator;
    integrator.caustics_solver.clear();
    integrator.max_bounces = integrator.diffuse_bounces = 6u;
    integrator.glossy_bounces = integrator.transmission_bounces = 6u;
    integrator.direct_light_sampling = scene::DirectLightSampling::multiple_importance_sampling;
    integrator.integrator_config = config;
    ok &= check_independent_samples(engine, *compiled.scene, settings, compare_full);
  }
  return ok;
}

} // namespace psycles::test_support
