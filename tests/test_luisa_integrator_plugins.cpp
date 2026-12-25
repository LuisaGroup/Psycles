#include "../src/render/schedule/builder.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/renderer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

namespace b = psycles::render;
namespace c = psycles::scene;
using namespace luisa::compute;

class CustomConstantIntegratorInstance final : public b::IntegratorInstance {
private:
  c::IntegratorConfig _config;

public:
  explicit CustomConstantIntegratorInstance(
      c::IntegratorConfig config) noexcept
      : _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override {
    return "test_custom_constant";
  }

  [[nodiscard]] const c::IntegratorConfig &
  config() const noexcept override {
    return _config;
  }

  [[nodiscard]] b::IntegratorCapabilities
  capabilities() const noexcept override {
    return b::IntegratorCapabilities{
        .supports_direct_light_queue = false,
        .supports_caustics_queue = false,
        .supports_surface_sorting = false,
        .supports_volume_guiding = false,
        .uses_cycles_stage_partition = false};
  }

  void emit_sample(
      const b::detail::PathKernelConfig &,
      b::detail::PathSampleContext &sample, b::detail::PathCoroutineCutPolicy,
      const SampleCompleteHandler &on_sample_complete) const noexcept override {
    if (on_sample_complete) {
      UInt step = 0u;
      $loop {
        sample.accumulate_radiance(make_float3(0.25f, 0.5f, 0.75f));
        $if(on_sample_complete(sample, step)) { $break; };
      };
    } else {
      sample.accumulate_radiance(make_float3(0.25f, 0.5f, 0.75f));
    }
  }
};

class CustomConstantIntegratorPlugin final : public b::IntegratorPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "test_custom_constant";
  }

  [[nodiscard]] std::shared_ptr<b::IntegratorInstance>
  create(const c::IntegratorConfig &config) const override {
    return std::make_shared<CustomConstantIntegratorInstance>(config);
  }
};

[[nodiscard]] c::ShaderGraph diffuse_graph(psycles::Vec3f color) {
  c::ShaderGraph graph;
  const auto bsdf =
      graph.add_node(psycles::compiler::node_type::diffuse_bsdf, "diff");
  static_cast<void>(
      graph.set_input(bsdf, "Color", c::SocketValue::color(color)));
  static_cast<void>(
      graph.set_input(bsdf, "Roughness", c::SocketValue::floating(0.0f)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph emission_graph(psycles::Vec3f color,
                                              float strength) {
  c::ShaderGraph graph;
  const auto em =
      graph.add_node(psycles::compiler::node_type::emission, "em");
  static_cast<void>(
      graph.set_input(em, "Color", c::SocketValue::color(color)));
  static_cast<void>(
      graph.set_input(em, "Strength", c::SocketValue::floating(strength)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{em, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph background_graph(psycles::Vec3f color,
                                                float strength) {
  c::ShaderGraph graph;
  const auto bg =
      graph.add_node(psycles::compiler::node_type::background, "bg");
  static_cast<void>(
      graph.set_input(bg, "Color", c::SocketValue::color(color)));
  static_cast<void>(
      graph.set_input(bg, "Strength", c::SocketValue::floating(strength)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bg, "Closure"});
  return graph;
}

[[nodiscard]] c::TriangleMeshDesc make_quad(
    std::array<psycles::Vec3f, 4> verts, c::MaterialId mat_id) {
  c::TriangleMeshDesc mesh;
  mesh.positions.assign(verts.begin(), verts.end());
  mesh.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
  mesh.material_slots = {mat_id};
  mesh.triangle_material_slots = {0u, 0u};
  return mesh;
}

[[nodiscard]] c::SceneSnapshot make_integrator_test_scene() {
  c::SceneSnapshot scene;

  scene.materials.emplace(c::MaterialId{10u},
                          c::MaterialDesc{.name = "World",
                                          .shader = background_graph(
                                              {0.0f, 0.0f, 0.0f}, 0.0f),
                                          .cycles_compat = ::psycles::scene::CyclesMaterialCompatMeta{.shader_index = 0u}});
  scene.world_shader = c::MaterialId{10u};
  scene.world_sampling = c::WorldSampling::automatic;

  scene.materials.emplace(c::MaterialId{1u},
                          c::MaterialDesc{.name = "FloorGreen",
                                          .shader = diffuse_graph(
                                              {0.2f, 0.7f, 0.3f}),
                                          .cycles_compat = ::psycles::scene::CyclesMaterialCompatMeta{.shader_index = 1u}});
  scene.materials.emplace(c::MaterialId{2u},
                          c::MaterialDesc{.name = "BaffleRed",
                                          .shader = diffuse_graph(
                                              {0.8f, 0.15f, 0.1f}),
                                          .cycles_compat = ::psycles::scene::CyclesMaterialCompatMeta{.shader_index = 2u}});
  scene.materials.emplace(c::MaterialId{3u},
                          c::MaterialDesc{.name = "BounceWhite",
                                          .shader = diffuse_graph(
                                              {0.9f, 0.9f, 0.9f}),
                                          .cycles_compat = ::psycles::scene::CyclesMaterialCompatMeta{.shader_index = 3u}});
  scene.materials.emplace(c::MaterialId{4u},
                          c::MaterialDesc{.name = "LightQuad",
                                          .shader = emission_graph(
                                              {1.0f, 0.95f, 0.85f}, 18.0f),
                                          .cycles_compat = ::psycles::scene::CyclesMaterialCompatMeta{.shader_index = 4u}});

  // Floor at z = 0 spanning [-0.85, 0.85]^2 (outer corners miss into sky).
  scene.geometries.emplace(
      c::GeometryId{1u},
      make_quad({{{-0.85f, -0.85f, 0.0f},
                  {0.85f, -0.85f, 0.0f},
                  {0.85f, 0.85f, 0.0f},
                  {-0.85f, 0.85f, 0.0f}}},
                c::MaterialId{1u}));
  scene.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u}, .cycles_compat = ::psycles::scene::CyclesInstanceCompatMeta{.object_index = 0u}});

  // Baffle blocker at x in [-0.15, 0.15], y in [-0.85, 0.85], z in [0.0, 0.65]
  // casting direct shadow to the left floor (x < -0.15) while creating an AO
  // crevice right beside it. Top face is at z = 0.65 (normal +Z) and covers
  // full center pixels (e.g. px = 16 in 32x32 over [-1.2, 1.2]).
  scene.geometries.emplace(
      c::GeometryId{2u},
      make_quad({{{-0.15f, -0.85f, 0.65f},
                  {0.15f, -0.85f, 0.65f},
                  {0.15f, 0.85f, 0.65f},
                  {-0.15f, 0.85f, 0.65f}}},
                c::MaterialId{2u}));
  scene.instances.emplace(
      c::InstanceId{2u},
      c::InstanceDesc{.geometry = c::GeometryId{2u}, .cycles_compat = ::psycles::scene::CyclesInstanceCompatMeta{.object_index = 1u}});

  scene.geometries.emplace(
      c::GeometryId{3u},
      make_quad({{{0.15f, -0.85f, 0.0f},
                  {0.15f, 0.85f, 0.0f},
                  {0.15f, 0.85f, 0.65f},
                  {0.15f, -0.85f, 0.65f}}},
                c::MaterialId{2u}));
  scene.instances.emplace(
      c::InstanceId{3u},
      c::InstanceDesc{.geometry = c::GeometryId{3u}, .cycles_compat = ::psycles::scene::CyclesInstanceCompatMeta{.object_index = 2u}});

  scene.geometries.emplace(
      c::GeometryId{4u},
      make_quad({{{-0.15f, -0.85f, 0.0f},
                  {-0.15f, -0.85f, 0.65f},
                  {-0.15f, 0.85f, 0.65f},
                  {-0.15f, 0.85f, 0.0f}}},
                c::MaterialId{2u}));
  scene.instances.emplace(
      c::InstanceId{4u},
      c::InstanceDesc{.geometry = c::GeometryId{4u}, .cycles_compat = ::psycles::scene::CyclesInstanceCompatMeta{.object_index = 3u}});

  // Off-camera bounce card at y = 1.25 (facing -Y) to deliver indirect bounce
  // light over the baffle into the shadowed left floor.
  scene.geometries.emplace(
      c::GeometryId{5u},
      make_quad({{{-0.9f, 1.25f, 0.0f},
                  {0.9f, 1.25f, 0.0f},
                  {0.9f, 1.25f, 1.1f},
                  {-0.9f, 1.25f, 1.1f}}},
                c::MaterialId{3u}));
  scene.instances.emplace(
      c::InstanceId{5u},
      c::InstanceDesc{.geometry = c::GeometryId{5u}, .cycles_compat = ::psycles::scene::CyclesInstanceCompatMeta{.object_index = 4u}});

  // Off-camera emissive light quad on the right facing (-1, 0, -0.5).
  scene.geometries.emplace(
      c::GeometryId{6u},
      make_quad({{{1.4f, -0.8f, 0.25f},
                  {1.4f, 0.8f, 0.25f},
                  {1.15f, 0.8f, 0.85f},
                  {1.15f, -0.8f, 0.85f}}},
                c::MaterialId{4u}));
  scene.instances.emplace(
      c::InstanceId{6u},
      c::InstanceDesc{.geometry = c::GeometryId{6u}, .cycles_compat = ::psycles::scene::CyclesInstanceCompatMeta{.object_index = 5u}});

  psycles::Mat4f cam_tfm;
  cam_tfm.elements[14] = 3.0f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::orthographic,
                    .transform = cam_tfm,
                    .orthographic_scale = 2.4f});
  scene.active_camera = c::CameraId{1u};
  return scene;
}

[[nodiscard]] bool render_with(
    Device &device, const c::CompiledScene &compiled,
    b::PathScheduler scheduler, const c::IntegratorConfig &int_cfg,
    std::uint32_t width, std::uint32_t height, std::uint32_t spp,
    std::vector<float> &out_pixels) {
  b::Engine renderer{
      Device{device.impl_shared()},
      {.next_event_estimation = true,
       .scheduler = scheduler,
       .wavefront_frame_capacity = 4096u}};
  c::RenderSettings settings{.full_extent = {width, height},
                             .seed = 7u,
                             .pixel_filter = c::PixelFilter::box,
                             .filter_width = 1.0f};
  settings.integrator.integrator_config = int_cfg;
  settings.integrator.caustics_solver.clear();
  settings.integrator.max_bounces = 4u;
  settings.integrator.diffuse_bounces = 4u;
  settings.integrator.direct_light_sampling =
      c::DirectLightSampling::multiple_importance_sampling;
  settings.passes = {{.kind = c::PassKind::combined, .channels = 4u}};

  auto session = renderer.create_session(compiled, settings);
  if (!session) {
    return false;
  }
  psycles::io::MemoryOutputSink output;
  if (!session->render_samples(
          {.first = 0u, .count = spp, .offset = 0u, .total = spp}, output)) {
    return false;
  }
  const auto tile = output.find(c::PassKind::combined);
  if (!tile || tile->pixels.size() != static_cast<std::size_t>(width) * height * 4u) {
    return false;
  }
  for (const float v : tile->pixels) {
    if (!std::isfinite(v)) {
      return false;
    }
  }
  out_pixels = tile->pixels;
  return true;
}

[[nodiscard]] std::array<float, 3> pixel_rgb(
    const std::vector<float> &pixels, std::uint32_t width,
    std::uint32_t px, std::uint32_t py) {
  const auto idx = (static_cast<std::size_t>(py) * width + px) * 4u;
  return {pixels[idx + 0u], pixels[idx + 1u], pixels[idx + 2u]};
}

[[nodiscard]] bool near_rgb(std::array<float, 3> a, std::array<float, 3> b,
                            float tol) {
  return std::abs(a[0] - b[0]) <= tol && std::abs(a[1] - b[1]) <= tol &&
         std::abs(a[2] - b[2]) <= tol;
}

[[nodiscard]] double mean_abs_rgb_diff(const std::vector<float> &a,
                                       const std::vector<float> &b) {
  double sum = 0.0;
  std::size_t n = 0u;
  for (std::size_t i = 0u; i + 3u < a.size(); i += 4u) {
    for (std::size_t c_idx = 0u; c_idx < 3u; ++c_idx) {
      sum += std::abs(static_cast<double>(a[i + c_idx]) -
                      static_cast<double>(b[i + c_idx]));
      ++n;
    }
  }
  return n == 0u ? 0.0 : sum / static_cast<double>(n);
}

[[nodiscard]] bool test_registry_and_custom_plugin(Device &device,
                                                   const c::CompiledScene &compiled,
                                                   std::string_view backend) {
  auto &reg = b::IntegratorRegistry::instance();
  for (const std::string_view expected :
       {"path", "direct_lighting", "debug_albedo", "debug_normal", "debug_ao", "sppm",
        "bdpt", "pssmlt", "mmlt", "veach_mlt", "gdpt", "restir_pt", "nrc"}) {
    const auto plugin = reg.find(expected);
    if (!plugin || plugin->name() != expected) {
      std::cerr << "Missing built-in IntegratorPlugin '" << expected << "'\n";
      return false;
    }
    c::IntegratorConfig request{.plugin_name = std::string{expected}, .ao_samples = 7u};
    auto instance = reg.create(request);
    request.plugin_name.clear();
    request.ao_samples = 1u;
    if (!instance || instance->name() != expected || instance->config().plugin_name != expected ||
        instance->config().ao_samples != 7u) {
      std::cerr << "Wrong instance or borrowed configuration for '" << expected << "'\n";
      return false;
    }
    const bool path = expected == "path" || expected == "sppm";
    if ((dynamic_cast<const b::PhotonProvider *>(plugin.get()) != nullptr) != (expected == "sppm")) {
      return false;
    }
    const auto caps = instance->capabilities();
    if (caps.uses_cycles_stage_partition != path || caps.supports_volume_guiding != path ||
        caps.supports_surface_sorting != path || caps.supports_caustics_queue != path ||
        caps.supports_direct_light_queue != (path || expected == "direct_lighting")) {
      std::cerr << "Unexpected queue capabilities for '" << expected << "'\n";
      return false;
    }
  }
  const auto standard = reg.find(c::IntegratorConfig{});
  if (!standard || standard->name() != "path" || !standard->support().tiled_film ||
      !standard->support().surface_cache || reg.find("cycles_path")) {
    std::cerr << "Default path plugin identity or capabilities are ambiguous\n";
    return false;
  }
  c::RenderSettings ordinary;
  if (reg.resolve(ordinary)) { return false; }
  auto compatibility = ordinary;
  compatibility.integrator.caustics_solver.clear();
  compatibility.integrator.sppm.enabled = true;
  compatibility.integrator.sppm.volume = true;
  compatibility.integrator.sppm.photons_per_iteration = 32771u;
  auto explicit_request = compatibility;
  explicit_request.integrator.sppm.enabled = false;
  explicit_request.integrator.integrator_config.plugin_name = "sppm";
  const auto legacy = reg.resolve(compatibility);
  const auto selected = reg.resolve(explicit_request);
  if (!legacy || !selected || reg.resolve(*legacy) || reg.resolve(*selected) ||
      legacy->integrator.integrator_config.plugin_name != "sppm" ||
      legacy->integrator.integrator_config != selected->integrator.integrator_config ||
      legacy->integrator.sppm != selected->integrator.sppm ||
      legacy->integrator.sppm != compatibility.integrator.sppm ||
      !legacy->integrator.caustics_solver.empty() || !selected->integrator.caustics_solver.empty()) {
    std::cerr << "SPPM registry resolution lost the requested photon settings\n";
    return false;
  }
  ordinary.integrator.integrator_config.plugin_name = "sppm";
  const auto direct = reg.resolve(ordinary);
  if (!direct || !direct->integrator.sppm.enabled ||
      !direct->integrator.caustics_solver.empty() || ordinary.integrator.sppm.enabled) {
    return false;
  }
  reg.register_plugin(std::make_shared<CustomConstantIntegratorPlugin>());
  const c::IntegratorConfig custom_cfg{
      .plugin_name = "test_custom_constant"};
  const auto custom = reg.find(custom_cfg);
  if (!custom || custom != reg.find("test_custom_constant") ||
      custom->support().tiled_film || custom->support().surface_cache) {
    std::cerr << "Custom IntegratorPlugin lookup failed\n";
    return false;
  }

  for (const auto sched : {b::PathScheduler::megakernel,
                           b::PathScheduler::wavefront_staged}) {
    std::vector<float> pixels;
    if (!render_with(device, compiled, sched, custom_cfg, 8u, 8u, 2u, pixels)) {
      std::cerr << "Custom integrator render failed on " << backend << '\n';
      return false;
    }
    const auto rgb = pixel_rgb(pixels, 8u, 4u, 4u);
    if (!near_rgb(rgb, {0.25f, 0.5f, 0.75f}, 1.0e-4f)) {
      std::cerr << "Custom integrator pixel mismatch on " << backend << ": ("
                << rgb[0] << ", " << rgb[1] << ", " << rgb[2] << ")\n";
      return false;
    }
  }
  std::cout << "  [PASS] IntegratorRegistry & custom plugin verified on "
            << backend << '\n';
  return true;
}

[[nodiscard]] bool test_builtin_integrators(Device &device,
                                            const c::CompiledScene &compiled,
                                            std::string_view backend) {
  constexpr std::uint32_t kW = 32u;
  constexpr std::uint32_t kH = 32u;
  constexpr std::uint32_t kSpp = 16u;

  struct Case {
    const char *label;
    c::IntegratorConfig cfg;
  };
  const std::vector<Case> cases{
      {"path", {.plugin_name = "path"}},
      {"direct_lighting", {.plugin_name = "direct_lighting"}},
      {"debug_albedo", {.plugin_name = "debug_albedo"}},
      {"debug_normal", {.plugin_name = "debug_normal"}},
      {"debug_ao",
       {.plugin_name = "debug_ao",
        .ao_samples = 8u,
        .ao_distance = 1.0f}},
  };

  std::vector<std::vector<float>> mk_images(cases.size());
  std::vector<std::vector<float>> wf_images(cases.size());
  for (std::size_t idx = 0u; idx < cases.size(); ++idx) {
    std::cout << "  Comparing schedulers for " << cases[idx].label << '\n';
    if (!render_with(device, compiled, b::PathScheduler::megakernel,
                     cases[idx].cfg, kW, kH, kSpp, mk_images[idx]) ||
        !render_with(device, compiled, b::PathScheduler::wavefront_staged,
                     cases[idx].cfg, kW, kH, kSpp, wf_images[idx])) {
      std::cerr << "Integrator render failed for '" << cases[idx].label
                << "' on " << backend << '\n';
      return false;
    }
    const double diff = mean_abs_rgb_diff(mk_images[idx], wf_images[idx]);
    if (diff > 0.05) {
      std::cerr << "megakernel vs wavefront_staged mismatch for '"
                << cases[idx].label << "' on " << backend << ": diff=" << diff
                << '\n';
      return false;
    }
    std::cout << "  [PASS] Integrator '" << cases[idx].label
              << "' mk vs wf diff=" << diff << " on " << backend << '\n';
  }

  // Pixel coordinates on orthographic [-1.2, 1.2]^2 over 32x32 grid (dx = 0.075):
  // px = 23 -> x in [+0.525, +0.600] (lit right floor)
  // px = 16 -> x in [0.0, +0.075] (strictly on top of red baffle [-0.15, +0.15])
  // px = 13 -> x in [-0.225, -0.150] (crevice beside baffle, in direct shadow)
  // px = 10 -> x in [-0.450, -0.375] (shadowed left floor)
  // px = 0, py = 0 -> outer sky miss
  const auto py_mid = kH / 2u;

  // 1) debug_albedo checks: green floor, red baffle, black sky.
  {
    const auto &img = mk_images[2];
    const auto floor_rgb = pixel_rgb(img, kW, 23u, py_mid);
    const auto baffle_rgb = pixel_rgb(img, kW, 16u, py_mid);
    const auto sky_rgb = pixel_rgb(img, kW, 0u, 0u);
    if (!near_rgb(floor_rgb, {0.2f, 0.7f, 0.3f}, 1.0e-3f) ||
        !near_rgb(baffle_rgb, {0.8f, 0.15f, 0.1f}, 1.0e-3f) ||
        !near_rgb(sky_rgb, {0.0f, 0.0f, 0.0f}, 1.0e-3f)) {
      std::cerr << "debug_albedo pixel mismatch on " << backend << ": floor=("
                << floor_rgb[0] << "," << floor_rgb[1] << "," << floor_rgb[2]
                << ") baffle=(" << baffle_rgb[0] << "," << baffle_rgb[1] << ","
                << baffle_rgb[2] << ")\n";
      return false;
    }
  }

  // 2) debug_normal checks: all in [0, 1], floor/baffle top = (0.5, 0.5, 1.0), sky = (0,0,0).
  {
    const auto &img = mk_images[3];
    for (std::size_t i = 0u; i + 3u < img.size(); i += 4u) {
      for (std::size_t c_idx = 0u; c_idx < 3u; ++c_idx) {
        if (img[i + c_idx] < -1.0e-4f || img[i + c_idx] > 1.0f + 1.0e-4f) {
          std::cerr << "debug_normal out of [0,1] on " << backend << '\n';
          return false;
        }
      }
    }
    const auto floor_n = pixel_rgb(img, kW, 23u, py_mid);
    const auto sky_n = pixel_rgb(img, kW, 0u, 0u);
    if (!near_rgb(floor_n, {0.5f, 0.5f, 1.0f}, 1.0e-3f) ||
        !near_rgb(sky_n, {0.0f, 0.0f, 0.0f}, 1.0e-3f)) {
      std::cerr << "debug_normal value mismatch on " << backend << '\n';
      return false;
    }
  }

  // 3) debug_ao checks: all in [0,1], sky = 1.0, crevice next to baffle < top of baffle.
  {
    const auto &img = mk_images[4];
    for (std::size_t i = 0u; i + 3u < img.size(); i += 4u) {
      if (img[i] < -1.0e-4f || img[i] > 1.0f + 1.0e-4f) {
        std::cerr << "debug_ao out of [0,1] on " << backend << '\n';
        return false;
      }
    }
    const auto sky_ao = pixel_rgb(img, kW, 0u, 0u)[0];
    const auto crevice_ao = pixel_rgb(img, kW, 13u, py_mid)[0];
    const auto top_ao = pixel_rgb(img, kW, 16u, py_mid)[0];
    if (std::abs(sky_ao - 1.0f) > 1.0e-3f || !(crevice_ao + 0.1f < top_ao)) {
      std::cerr << "debug_ao occlusion ordering mismatch on " << backend
                << ": sky=" << sky_ao << " crevice=" << crevice_ao
                << " top=" << top_ao << '\n';
      return false;
    }
  }

  // 4) direct_lighting vs path: lit floor is positive in both; shadowed left floor
  //    gets near-zero direct light and strictly more indirect light in path.
  {
    const auto &path_img = mk_images[0];
    const auto &direct_img = mk_images[1];
    const auto lit_direct = pixel_rgb(direct_img, kW, 23u, py_mid);
    const auto lit_path = pixel_rgb(path_img, kW, 23u, py_mid);
    const auto sh_direct = pixel_rgb(direct_img, kW, 10u, py_mid);
    const auto sh_path = pixel_rgb(path_img, kW, 10u, py_mid);
    const float lit_direct_sum = lit_direct[0] + lit_direct[1] + lit_direct[2];
    const float lit_path_sum = lit_path[0] + lit_path[1] + lit_path[2];
    const float sh_direct_sum = sh_direct[0] + sh_direct[1] + sh_direct[2];
    const float sh_path_sum = sh_path[0] + sh_path[1] + sh_path[2];
    if (lit_direct_sum <= 0.05f || lit_path_sum < lit_direct_sum ||
        sh_direct_sum > 1.0e-4f || sh_path_sum <= 0.01f) {
      std::cerr << "direct_lighting vs path energy check failed on "
                << backend << ": lit_direct=" << lit_direct_sum
                << " lit_path=" << lit_path_sum
                << " sh_direct=" << sh_direct_sum
                << " sh_path=" << sh_path_sum << '\n';
      return false;
    }
  }

  return true;
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::string_view backend{argc > 1 ? argv[1] : "fallback"};
    Context context{argv[0]};
    auto device = context.create_device(backend);
    b::Engine scene_compiler{
        Device{device.impl_shared()}, {}};
    auto compiled = scene_compiler.compile_scene(make_integrator_test_scene());
    if (!compiled.ok()) {
      for (const auto &d : compiled.diagnostics) {
        std::cerr << d.message << '\n';
      }
      return EXIT_FAILURE;
    }
    std::cout << std::unitbuf << "Running test_luisa_integrator_plugins on " << backend
              << "...\n";
    // The regular backend test exercises both groups. A separate process can
    // still report built-in parity if custom DSL compilation aborts the first.
    const bool builtins_only = argc == 3 && std::string_view{argv[2]} == "--builtins";
    if (!builtins_only && !test_registry_and_custom_plugin(device, *compiled.scene, backend)) {
      return EXIT_FAILURE;
    }
    if (!test_builtin_integrators(device, *compiled.scene, backend)) {
      return EXIT_FAILURE;
    }
    std::cout << (builtins_only ? "builtin integrators" : "test_luisa_integrator_plugins")
              << " PASSED on " << backend << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception &e) {
    std::cerr << "Exception in test_luisa_integrator_plugins: " << e.what()
              << '\n';
    return EXIT_FAILURE;
  }
}
