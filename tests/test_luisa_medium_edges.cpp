// SPDX-License-Identifier: Apache-2.0
#include "volume_path_fixture.h"

#include <luisa/runtime/context.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

using namespace volume_path_fixture;

enum class Case { clear, vacuum, absorption, emission, transparent };

SceneSnapshot fixture(Case test) {
  auto scene = make_scene();
  // Orthographic projection fixes the distance in the medium at four
  // world units, independent of the estimator's pixel filter and sampler.
  scene.cameras.at(CameraId{5u}).transform = translated(0.f, 0.f, 4.f);
  if (test == Case::clear) {
    scene.instances.clear();
    scene.geometries.clear();
    scene.materials.erase(MaterialId{1u});
  } else if (test != Case::transparent) {
    ShaderGraph graph;
    const bool emit = test == Case::emission;
    const auto node = graph.add_node(emit ? node_type::volume_emission : node_type::volume_absorption,
                                     "Interior");
    const auto tint = test == Case::vacuum ? Vec3f{1.f, 1.f, 1.f} : Vec3f{0.25f, 0.5f, 0.875f};
    if (!graph.set_input(node, "Color", SocketValue::color(tint)) ||
        !graph.set_input(node, emit ? "Strength" : "Density", SocketValue::floating(0.25f))) {
      throw std::runtime_error{"Cannot configure the medium"};
    }
    graph.set_root(ShaderDomain::volume, OutputRef{.node = node, .socket = "Volume"});
    scene.materials.at(MaterialId{1u}).shader = std::move(graph);
  }
  return scene;
}

std::array<double, 4u> expected(Case test, double d = 4.) {
  // Absorption coefficients are density * (1 - color). The transparent
  // boundary uses the fixture's density 0.5 and tint (0.2, 0.5, 0.8).
  switch (test) {
    case Case::clear:
    case Case::vacuum: return {1., 1., 1., 1.};
    case Case::absorption: return {std::exp(-0.1875 * d), std::exp(-0.125 * d), std::exp(-0.03125 * d), 1.};
    case Case::emission: return {1. + d * .0625, 1. + d * .125, 1. + d * .21875, 1.};
    case Case::transparent: return {std::exp(-0.4 * d), std::exp(-0.25 * d), std::exp(-0.1 * d), 1.};
  }
  throw std::logic_error{"Invalid medium case"};
}

using Occupancy = std::array<unsigned, 99u>;

void check(render::Engine &renderer, Case test, const std::string &plugin, Occupancy &clear) {
  const bool metropolis = plugin == "pssmlt" || plugin == "mmlt";
  auto snapshot = fixture(test);
  const auto compilation = renderer.compile_scene(snapshot);
  if (!compilation.ok()) {
    for (const auto &d : compilation.diagnostics) { std::cerr << d.message << '\n'; }
    throw std::runtime_error{"Cannot compile test scene"};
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
  settings.integrator.max_bounces = 3u;
  settings.integrator.caustics_solver.clear();
  settings.integrator.volume_bounces = 0u;
  settings.integrator.transparent_max_bounces = 6u;
  auto session = renderer.create_session(*compilation.scene, settings);
  io::MemoryOutputSink sink;
  const auto target = expected(test);
  if (!session ||
      !session->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 3u}, sink)) {
    throw std::runtime_error{"Cannot render first medium batch"};
  }
  Occupancy first{};
  unsigned first_total = 0u;
  if (metropolis) {
    const auto *initial = sink.find(PassKind::combined);
    if (!initial || initial->pixels.size() != 99u * 4u) {
      throw std::runtime_error{"Missing first medium batch"};
    }
    for (auto p = 0u; p < first.size(); ++p) {
      const double r = initial->pixels[p * 4u] / target[0];
      if (!std::isfinite(r) || r < 0. || r > 48.00001) {
        throw std::runtime_error{"Invalid first mutation weight"};
      }
      first[p] = static_cast<unsigned>(std::round(r));
      first_total += first[p];
      for (auto c = 0u; c < 3u; ++c) {
        const auto x = initial->pixels[p * 4u + c] / std::max(1u, first[p]);
        if (!std::isfinite(x) || std::abs(x - (first[p] ? target[c] : 0.)) > 1.e-6) {
          throw std::runtime_error{"Wrong first batch contribution"};
        }
      }
    }
  }
  if (!session->render_samples({.first = 1u, .count = 2u, .offset = 0u, .total = 3u}, sink)) {
    throw std::runtime_error{"Cannot render second medium batch"};
  }
  const auto *combined = sink.find(PassKind::combined);
  const auto *counts = sink.find(PassKind::sample_count);
  if (!combined || !counts || combined->pixels.size() != 99u * 4u || counts->pixels.size() != 99u) {
    throw std::runtime_error{"Missing full-frame output or count"};
  }
  auto splats = 0u;
  for (auto p = 0u; p < 99u; ++p) {
    const bool inside = (p % 11u >= 2u && p % 11u < 10u && p / 11u >= 1u && p / 11u < 7u);
    if (counts->pixels[p] != (inside ? 3.f : 0.f)) {
      std::cerr << "count p=" << p << " got=" << counts->pixels[p] << '\n';
      throw std::runtime_error{"Incorrect sample count"};
    }
    // Each successful constant-radiance mutation deposits exactly one
    // contribution. The transparent material also samples a closure, so it
    // changes subsequent primary-sample proposals, unlike a vacuum shell.
    double weight = 1.;
    if (metropolis && inside) {
      const auto r = combined->pixels[p * 4u];
      if (!std::isfinite(r) || r < 0.f || r > 48. * target[0] + 1.e-6) {
        throw std::runtime_error{"Invalid Metropolis radiance"};
      }
      // 48 one-step chains, then 64 two-step chains for 96 nominal
      // samples. Each mutation in the second batch has mass 96 / 128.
      const auto count = (r * 3. / target[0] - first[p]) / .75;
      if (count < -.5 || count > 128.5) { throw std::runtime_error{"Invalid splat count"}; }
      const auto hits = static_cast<unsigned>(std::round(count));
      const auto pair = (first[p] << 16u) | hits;
      if (test == Case::clear) { clear[p] = pair; }
      if (test != Case::transparent && pair != clear[p]) {
        throw std::runtime_error{"Empty medium boundary changed the chain's pixel sequence"};
      }
      splats += hits;
      weight = (first[p] + .75 * hits) / 3.;
    }
    for (auto c = 0u; c < 4u; ++c) {
      const auto raw = combined->pixels[4u * p + c];
      const double x = c == 3u || weight == 0. ? raw : raw / weight;
      const auto y = inside && (c == 3u || weight != 0.) ? target[c] : 0.;
      if (!std::isfinite(x) || std::abs(x - y) > 1.e-6) {
        std::cerr << "pixel=" << p << " channel=" << c << " expected=" << y << " got=" << x << '\n';
        throw std::runtime_error{"Medium radiance or alpha mismatch"};
      }
    }
  }
  if (metropolis && (first_total != 48u || splats != 128u)) {
    throw std::runtime_error{"Lost or duplicated a Metropolis proposal"};
  }
}

// The same camera sample must see the same chord through the box for
// emission, an empty boundary and an explicitly transparent surface.
// Emitter slope is known. This also catches a probe that mistakes an
// outgoing point for an enclosed one and absorbs the entire background.
void check_oblique_edges(render::Engine &renderer, const std::string &plugin) {
  constexpr unsigned pixels = 48u, samples = 4u;
  std::array<double, pixels * samples> length{};
  for (auto test : {Case::emission, Case::absorption, Case::transparent}) {
    auto scene = fixture(test);
    auto &camera = scene.cameras.at(CameraId{5u});
    camera.projection = CameraProjection::perspective;
    camera.horizontal_field_of_view = 0.78539816339f;
    const auto compilation = renderer.compile_scene(scene);
    if (!compilation.ok()) { throw std::runtime_error{"Cannot compile perspective scene"}; }
    auto settings = make_direct_settings();
    settings.full_extent = {8u, 6u};
    settings.passes.resize(1u);
    settings.integrator.integrator_config.plugin_name = plugin;
    settings.integrator.max_bounces = 3u;
    settings.integrator.caustics_solver.clear();
    settings.integrator.volume_bounces = 0u;
    settings.integrator.transparent_max_bounces = 6u;
    for (auto k = 0u; k < samples; ++k) {
      auto session = renderer.create_session(*compilation.scene, settings);
      io::MemoryOutputSink sink;
      if (!session ||
          !session->render_samples({.first = k, .count = 1u, .offset = 0u, .total = samples}, sink)) {
        throw std::runtime_error{"Cannot render perspective sample"};
      }
      const auto *frame = sink.find(PassKind::combined);
      if (!frame || frame->pixels.size() != 4u * pixels) {
        throw std::runtime_error{"Missing perspective image"};
      }
      for (auto p = 0u; p < pixels; ++p) {
        auto &d = length[k * pixels + p];
        if (test == Case::emission) {
          d = (frame->pixels[4u * p + 2u] - 1.) / 0.21875;
          // 45-degree horizontal FOV. Rays enter at z=2 and can exit
          // through the back or either side. Allow for the filter LUT.
          if (!(d > 2.8 && d < 4.6)) { throw std::runtime_error{"Invalid chord through medium"}; }
        }
        const auto ref = expected(test, d);
        for (auto c = 0u; c < 4u; ++c) {
          const auto x = frame->pixels[4u * p + c];
          if (!std::isfinite(x) || std::abs(x - ref[c]) > 1.e-6) {
            std::cerr << "sample=" << k << " pixel=" << p << " length=" << d
                      << " channel=" << c << " expected=" << ref[c] << " got=" << x << '\n';
            throw std::runtime_error{"Oblique medium boundary mismatch"};
          }
        }
      }
    }
  }
}

// Three constant area lights at distinct distances inside the same medium.
// Normalize each color by the corresponding vacuum measurement so neither
// area-light power units nor aperture exposure enter the Beer-law test.
void check_light_prefixes(render::Engine &renderer, const std::string &plugin) {
  using namespace psycles::scene;
  constexpr std::array<float, 3u> z{1.f, -1.f, -1.5f};
  constexpr std::array<Vec3f, 3u> rgb{{{1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}}};
  std::array<float, 8u * 6u * 4u> reference{};
  for (auto test : {Case::vacuum, Case::absorption}) {
    auto scene = fixture(test);
    scene.materials.at(MaterialId{2u}).shader = black_world_shader();
    ensure_source_metadata(scene).background_object_index = 4u;
    for (auto i = 0u; i < z.size(); ++i) {
      auto area = make_area_direct_scene().lights.at(LightId{6u});
      area.transform = translated(0.f, 0.f, z[i]);
      area.transform.elements[10] = -1.f;
      area.color = rgb[i];
      area.two_sided = true;
      area.opaque_to_camera = i == 2u;
      area.size = area.size_y = 4.f;
      area.power = 12.f;
      ensure_source_metadata(area).shader_index = 2u + i;
      ensure_source_metadata(area).object_index = 1u + i;
      scene.lights.emplace(LightId{6u + i}, std::move(area));
    }
    const auto compilation = renderer.compile_scene(scene);
    if (!compilation.ok()) {
      for (const auto &e : compilation.diagnostics) { std::cerr << e.message << '\n'; }
      throw std::runtime_error{"Cannot compile nested emitters"};
    }
    auto settings = make_direct_settings();
    settings.full_extent = {8u, 6u};
    settings.passes.resize(1u);
    settings.integrator.integrator_config.plugin_name = plugin;
    settings.integrator.max_bounces = 3u;
    settings.integrator.caustics_solver.clear();
    settings.integrator.volume_bounces = 0u;
    auto session = renderer.create_session(*compilation.scene, settings);
    io::MemoryOutputSink sink;
    if (!session ||
        !session->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, sink)) {
      throw std::runtime_error{"Cannot render nested emitters"};
    }
    const auto *frame = sink.find(PassKind::combined);
    if (!frame || frame->pixels.size() != reference.size()) { throw std::runtime_error{"Missing lights"}; }
    for (auto p = 0u; p < 48u; ++p) {
      for (auto c = 0u; c < 3u; ++c) {
        const auto idx = p * 4u + c;
        const auto value = frame->pixels[idx];
        if (test == Case::vacuum) {
          if (!(value > 0.f) || !std::isfinite(value)) {
            std::cerr << "pixel=" << p << " channel=" << c << " light=" << value << '\n';
            throw std::runtime_error{"Vacuum camera did not see all lights"};
          }
          reference[idx] = value;
        } else {
          const auto tr = expected(Case::absorption, 2. - z[c])[c];
          const auto actual = value / reference[idx];
          if (!std::isfinite(value) || std::abs(actual - tr) > 1.e-6) {
            std::cerr << "pixel=" << p << " channel=" << c << " expected=" << tr
                      << " ratio=" << actual << " vacuum=" << reference[idx] << '\n';
            throw std::runtime_error{"Wrong attenuation at light"};
          }
        }
      }
    }
  }
}

// An emissive field can have zero extinction. No collision is then
// available to estimate the source along an unscattered segment.
void check_emissive_field(render::Engine &renderer) {
  auto scene = fixture(Case::vacuum);
  ShaderGraph graph;
  const auto xyz = graph.add_node(node_type::texture_coordinate, "Generated");
  const auto vec = graph.add_node(node_type::point_to_vector, "Vector");
  const auto as_rgb = graph.add_node(node_type::vector_to_color, "Components");
  const auto component = graph.add_node(node_type::separate_xyz, "X");
  const auto complement = graph.add_node(node_type::subtract_float, "1-X");
  const auto join = graph.add_node(node_type::combine_xyz, "Color");
  const auto rgb = graph.add_node(node_type::vector_to_color, "RGB");
  const auto node = graph.add_node(node_type::volume_emission, "Emission");
  if (!graph.connect({xyz, "Generated"}, vec, "Point") ||
      !graph.connect({vec, "Vector"}, as_rgb, "Vector") ||
      !graph.connect({as_rgb, "Color"}, component, "Vector") ||
      !graph.connect({component, "X"}, join, "X") ||
      !graph.set_input(complement, "A", SocketValue::floating(1.f)) ||
      !graph.connect({component, "X"}, complement, "B") ||
      !graph.connect({complement, "Value"}, join, "Y") ||
      !graph.set_input(join, "Z", SocketValue::floating(.25f)) ||
      !graph.connect({join, "Vector"}, rgb, "Vector") ||
      !graph.connect({rgb, "Color"}, node, "Color") ||
      !graph.set_input(node, "Strength", SocketValue::floating(1.f))) {
    throw std::runtime_error{"invalid graph"};
  }
  graph.set_root(ShaderDomain::volume, OutputRef{.node = node, .socket = "Volume"});
  scene.materials.at(MaterialId{1u}).shader = std::move(graph);
  const auto compiled = renderer.compile_scene(scene);
  if (!compiled.ok()) { throw std::runtime_error{"Cannot compile emission field"}; }
  auto settings = make_direct_settings();
  settings.full_extent = {11u, 9u};
  settings.window = {2u, 1u, 8u, 6u};
  settings.passes.resize(1u);
  settings.integrator.integrator_config.plugin_name = "bdpt";
  settings.integrator.max_bounces = 3u;
  settings.integrator.caustics_solver.clear();
  settings.integrator.volume_bounces = 0u;
  auto session = renderer.create_session(*compiled.scene, settings);
  io::MemoryOutputSink sink;
  if (!session || !session->render_samples(
          {.first = 0u, .count = 2u, .offset = 0u, .total = 2u}, sink)) {
    throw std::runtime_error{"Cannot render emission field"};
  }
  const auto *pass = sink.find(PassKind::combined);
  if (!pass || pass->pixels.size() != 396u) { throw std::runtime_error{"Emission field size"}; }
  // Each orthographic camera ray integrates (x, 1-x, 1/4) over four
  // units. Its sampling position cannot change R+G, blue or alpha.
  for (auto j = 1u; j < 7u; ++j) {
    const auto at = [&](unsigned i) { return &pass->pixels[(11u * j + i) * 4u]; };
    if (!(at(9)[0] > at(2)[0])) { throw std::runtime_error{"Lost emission gradient"}; }
    for (auto i = 2u; i < 10u; ++i) {
      const auto *x = at(i);
      if (!(std::abs(x[0] + x[1] - 6.) <= 1.e-6 && std::abs(x[2] - 2.) <= 1.e-6 &&
            x[3] == 1.f)) {
        throw std::runtime_error{"Emission integral changed along the medium edge"};
      }
    }
  }
}

} // namespace

int main(int argc, char **argv) try {
  namespace render = psycles::render;
  luisa::compute::Context context{argv[0]};
  auto device = context.create_device(argc > 1 ? argv[1] : "fallback");
  const std::string plugin = argc > 2 ? argv[2] : "bdpt";
  render::EngineConfig options{
      .next_event_estimation = true,
      .scheduler = render::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 64u};
  options.virtual_texture_cache.enabled = false;
  render::Engine renderer{std::move(device), options};
  Occupancy clear{};
  for (auto test : {Case::clear, Case::vacuum, Case::absorption, Case::emission, Case::transparent}) {
    std::cout << plugin << " medium case " << static_cast<int>(test) << std::endl;
    check(renderer, test, plugin, clear);
  }
  if (plugin == "bdpt" || plugin == "path" || plugin == "direct_lighting") {
    check_oblique_edges(renderer, plugin);
    check_light_prefixes(renderer, plugin);
  }
  if (plugin == "bdpt") { check_emissive_field(renderer); }
  std::cout << "medium segment cases passed" << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
