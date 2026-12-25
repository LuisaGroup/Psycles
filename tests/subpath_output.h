#pragma once

#include <psycles/io/image.h>
#include <psycles/render/schedule/path_scheduler.h>
#include <psycles/scene/render.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string_view>
#include <vector>

namespace psycles::test_support {

// Compare the same estimator and seed across scheduling modes. Check every
// RGBA channel and the complete sample-count image, including crop borders.
inline bool compare_subpath_output(const io::MemoryOutputSink &output,
                                   const scene::RenderSettings &settings, unsigned spp,
                                   std::string_view label, render::PathScheduler schedule,
                                   unsigned capacity, bool change_depth,
                                   std::vector<float> &reference) {
  const auto mode = render::path_scheduler_name(schedule);
  const auto [width, height] = settings.full_extent;
  const auto &window = settings.window;
  const auto seed = settings.seed;
  const auto *image = output.find(scene::PassKind::combined);
  const auto *counts = output.find(scene::PassKind::sample_count);
  if (!image || !counts || image->pixels.size() != width * height * 4u ||
      counts->pixels.size() != width * height) {
    return false;
  }
  float maximum = 0.f;
  unsigned signal = 0u;
  double signed_sum = 0.;
  for (unsigned i = 0u; i < width * height; ++i) {
    const auto x = i % width, y = i / width;
    const bool inside = x >= window.x && y >= window.y &&
                        x < window.x + window.width && y < window.y + window.height;
    if (counts->pixels[i] != (inside ? float(spp) : 0.f)) { return false; }
    for (unsigned ch = 0u; ch < 4u; ++ch) {
      const auto k = 4u * i + ch;
      const auto sample = image->pixels[k];
      if (!std::isfinite(sample) || (!inside && sample != 0.f)) { return false; }
      if (ch < 3u && sample > 0.f) { ++signal; }
      if (reference.empty()) { continue; }
      const float delta = std::abs(sample - reference[k]);
      const float scale = std::max(std::abs(sample), std::abs(reference[k]));
      // The RGB reductions can use atomics. Alpha and sample counts
      // must be exact even when the order of additions changes.
      const float bound = ch == 3u ? 0.f : 1.e-5f + 2.e-5f * scale;
      if (delta > bound) {
        std::cerr << label << " mismatch seed=" << seed << " pixel=(" << x << ',' << y
                  << ") channel=" << ch << " queued=" << reference[k]
                  << " capacity=" << capacity << " " << mode << "=" << sample
                  << " delta=" << delta << " bound=" << bound << '\n';
        return false;
      }
      signed_sum += sample - reference[k];
      maximum = std::max(maximum, delta);
    }
  }
  if (!signal) { return false; }
  if (reference.empty()) {
    reference = image->pixels;
  } else {
    std::cout << "[PASS] " << label << " subpaths " << mode << " seed=" << seed
              << " depth_update=" << change_depth
              << " capacity=" << capacity << " origin=(" << window.x << ','
              << window.y << ") max_abs=" << maximum << " signed_sum=" << signed_sum << '\n';
  }
  return true;
}

} // namespace psycles::test_support
