// SPDX-License-Identifier: Apache-2.0
// A black environment, a transparent shell and a collimated source leave
// no ordinary surface contribution. Every visible term requires a phase
// event, including direct light when no continuation bounce is allowed.
#include "volume_path_fixture.h"

#include <luisa/runtime/context.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace volume_path_fixture;
using Image = std::array<float, 11u * 9u * 3u>;

Image render_scattering(render::Engine &engine, const SceneSnapshot &scene,
                        const std::string &plugin, unsigned depth, bool split) {
  const auto compilation = engine.compile_scene(scene);
  if (!compilation.ok()) {
    for (const auto &d : compilation.diagnostics) { std::cerr << d.message << '\n'; }
    throw std::runtime_error{"Cannot compile scattering test scene"};
  }
  auto settings = make_direct_settings();
  settings.full_extent = {11u, 9u};
  settings.window = {2u, 1u, 8u, 6u};
  settings.passes = {{.kind = PassKind::combined, .name = "Combined", .channels = 4u},
                     {.kind = PassKind::sample_count, .name = "Samples", .channels = 1u}};
  auto &cfg = settings.integrator.integrator_config;
  cfg.plugin_name = plugin;
  cfg.nrc_train_batch_size = 512u;
  cfg.nrc_train_steps_per_pass = 1u;
  cfg.nrc_warmup_steps = 2u;
  cfg.nrc_hash_table_log2 = 10u;
  cfg.nrc_mode = 0u;
  cfg.mlt_bootstrap_samples = 256u;
  cfg.mlt_num_chains = 64u;
  cfg.veach_manifold_prob = 0.f;
  cfg.gdpt_reconstruct_mode = 2u;
  cfg.restir_spatial_rounds = 1u;
  cfg.restir_temporal_reuse = true;
  settings.integrator.max_bounces = depth + 1u;
  settings.integrator.caustics_solver.clear();
  settings.integrator.volume_bounces = depth;
  auto session = engine.create_session(*compilation.scene, settings);
  io::MemoryOutputSink sink;
  if (!session) { throw std::runtime_error{"Missing scattering session"}; }
  Image result{};
  auto inspect = [&](unsigned first, unsigned count) {
    if (!session->render_samples({.first = first, .count = count, .offset = 0u, .total = 3u}, sink)) {
      throw std::runtime_error{"Cannot render scattering batch"};
    }
    const auto *combined = sink.find(PassKind::combined);
    const auto *counts = sink.find(PassKind::sample_count);
    if (!combined || !counts || combined->pixels.size() != 99u * 4u || counts->pixels.size() != 99u) {
      throw std::runtime_error{"Missing scattering film or sample count"};
    }
    for (auto p = 0u; p < 99u; ++p) {
      const bool inside = p % 11u >= 2u && p % 11u < 10u && p / 11u >= 1u && p / 11u < 7u;
      if (counts->pixels[p] != (inside ? static_cast<float>(first + count) : 0.f)) {
        throw std::runtime_error{"A scattering path changed sample ownership"};
      }
      for (auto c = 0u; c < 3u; ++c) {
        const auto x = combined->pixels[p * 4u + c];
        if (!std::isfinite(x) || (!inside && x != 0.f)) {
          throw std::runtime_error{"Invalid scattering result or crop"};
        }
        result[p * 3u + c] = x;
      }
    }
  };
  if (split) {
    inspect(0u, 1u);
    inspect(1u, 2u);
  } else {
    inspect(0u, 3u);
  }
  return result;
}

void check(render::Engine &engine, const std::string &plugin, bool heterogeneous) {
  const auto scene = heterogeneous ? make_heterogeneous_direct_scene() : make_direct_scene();
  Image first{};
  for (auto depth : {0u, 2u}) {
    const auto control = render_scattering(engine, scene, "path", depth, false);
    const auto actual = render_scattering(engine, scene, plugin, depth, true);
    auto maximum = 0.f;
    auto delta = 0.f;
    auto extra = 0.f;
    for (auto i = 0u; i < control.size(); ++i) {
      maximum = std::max(maximum, control[i]);
      delta = std::max(delta, std::abs(control[i] - actual[i]));
      extra = std::max(extra, control[i] - first[i]);
    }
    std::cout << "phase support " << plugin << " heterogeneous=" << heterogeneous
              << " depth=" << depth << " peak=" << maximum << " excess=" << extra
              << " max_diff=" << delta << std::endl;
    if (!(maximum > 1.e-4f) || !(extra > 1.e-5f)) {
      throw std::runtime_error{"Reference must exercise direct and secondary scattering"};
    }
    if (delta > 2.e-6f) {
      throw std::runtime_error{"Scattered energy differs from the shared camera walk"};
    }
    first = control;
  }
}
} // namespace

int main(int argc, char **argv) try {
  namespace render = psycles::render;
  luisa::compute::Context context{argv[0]};
  auto device = context.create_device(argc > 1 ? argv[1] : "fallback");
  const std::string plugin = argc > 2 ? argv[2] : "bdpt";
  render::EngineConfig options{.next_event_estimation = true,
                               .scheduler = render::PathScheduler::wavefront_staged,
                               .wavefront_frame_capacity = 64u};
  options.virtual_texture_cache.enabled = false;
  render::Engine engine{std::move(device), options};
  check(engine, plugin, false);
  check(engine, plugin, true);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
