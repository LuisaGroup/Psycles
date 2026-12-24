#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/renderer.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

namespace b = psycles::luisa_backend;
namespace c = psycles::contract;
using namespace luisa::compute;

[[nodiscard]] c::ShaderGraph diffuse_graph(psycles::Vec3f color) {
  c::ShaderGraph graph;
  const auto bsdf = graph.add_node(psycles::compiler::node_type::diffuse_bsdf, "diff");
  static_cast<void>(graph.set_input(bsdf, "Color", c::SocketValue::color(color)));
  static_cast<void>(graph.set_input(bsdf, "Roughness", c::SocketValue::floating(0.0f)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph glossy_graph(psycles::Vec3f color, float roughness) {
  c::ShaderGraph graph;
  const auto bsdf = graph.add_node(psycles::compiler::node_type::glossy_bsdf, "glossy");
  static_cast<void>(graph.set_input(bsdf, "Color", c::SocketValue::color(color)));
  static_cast<void>(graph.set_input(bsdf, "Roughness", c::SocketValue::floating(roughness)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph glass_graph(psycles::Vec3f color, float ior, float roughness) {
  c::ShaderGraph graph;
  const auto bsdf = graph.add_node(psycles::compiler::node_type::glass_bsdf, "glass");
  static_cast<void>(graph.set_input(bsdf, "Color", c::SocketValue::color(color)));
  static_cast<void>(graph.set_input(bsdf, "IOR", c::SocketValue::floating(ior)));
  static_cast<void>(graph.set_input(bsdf, "Roughness", c::SocketValue::floating(roughness)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph emission_graph(psycles::Vec3f color, float strength) {
  c::ShaderGraph graph;
  const auto em = graph.add_node(psycles::compiler::node_type::emission, "em");
  static_cast<void>(graph.set_input(em, "Color", c::SocketValue::color(color)));
  static_cast<void>(graph.set_input(em, "Strength", c::SocketValue::floating(strength)));
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{em, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph background_graph(psycles::Vec3f color, float strength) {
  c::ShaderGraph graph;
  const auto bg = graph.add_node(psycles::compiler::node_type::background, "bg");
  static_cast<void>(graph.set_input(bg, "Color", c::SocketValue::color(color)));
  static_cast<void>(graph.set_input(bg, "Strength", c::SocketValue::floating(strength)));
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

[[nodiscard]] c::TriangleMeshDesc make_uv_sphere(
    psycles::Vec3f center, float radius, std::uint32_t rings,
    std::uint32_t sectors, c::MaterialId mat_id) {
  constexpr float kPi = 3.14159265358979323846f;
  c::TriangleMeshDesc mesh;
  mesh.material_slots = {mat_id};
  mesh.normals.domain = c::MeshAttributeDomain::point;
  for (std::uint32_t r = 0u; r <= rings; ++r) {
    const float theta = (static_cast<float>(r) / static_cast<float>(rings)) * kPi;
    const float st = std::sin(theta);
    const float ct = std::cos(theta);
    for (std::uint32_t s = 0u; s <= sectors; ++s) {
      const float phi = (static_cast<float>(s) / static_cast<float>(sectors)) * 2.0f * kPi;
      const float nx = st * std::cos(phi);
      const float ny = st * std::sin(phi);
      const float nz = ct;
      mesh.positions.push_back({center.x + radius * nx, center.y + radius * ny, center.z + radius * nz});
      mesh.normals.values.push_back({nx, ny, nz});
    }
  }
  const std::uint32_t stride = sectors + 1u;
  for (std::uint32_t r = 0u; r < rings; ++r) {
    for (std::uint32_t s = 0u; s < sectors; ++s) {
      const std::uint32_t i0 = r * stride + s;
      const std::uint32_t i1 = i0 + 1u;
      const std::uint32_t i2 = (r + 1u) * stride + s;
      const std::uint32_t i3 = i2 + 1u;
      if (r > 0u) {
        mesh.triangles.push_back({i0, i2, i1});
        mesh.triangle_material_slots.push_back(0u);
      }
      if (r + 1u < rings) {
        mesh.triangles.push_back({i1, i2, i3});
        mesh.triangle_material_slots.push_back(0u);
      }
    }
  }
  return mesh;
}

[[nodiscard]] c::SceneSnapshot make_cornell_box(bool with_glass_sphere, bool rough_glossy_floor) {
  c::SceneSnapshot scene;

  scene.materials.emplace(
      c::MaterialId{10u},
      c::MaterialDesc{.name = "World",
                      .shader = background_graph({0.0f, 0.0f, 0.0f}, 0.0f),
                      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 0u}});
  scene.world_shader = c::MaterialId{10u};
  scene.world_sampling = c::WorldSampling::automatic;

  scene.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "White",
                      .shader = diffuse_graph({0.73f, 0.73f, 0.73f}),
                      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 1u}});
  scene.materials.emplace(
      c::MaterialId{2u},
      c::MaterialDesc{.name = "Red",
                      .shader = diffuse_graph({0.65f, 0.05f, 0.05f}),
                      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 2u}});
  scene.materials.emplace(
      c::MaterialId{3u},
      c::MaterialDesc{.name = "Green",
                      .shader = diffuse_graph({0.12f, 0.45f, 0.15f}),
                      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 3u}});
  scene.materials.emplace(
      c::MaterialId{4u},
      c::MaterialDesc{.name = "Light",
                      .shader = emission_graph({1.0f, 0.92f, 0.80f}, with_glass_sphere ? 28.0f : 14.0f),
                      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 4u}});
  scene.materials.emplace(
      c::MaterialId{5u},
      c::MaterialDesc{.name = "Glass",
                      .shader = glass_graph({0.98f, 0.99f, 1.0f}, 1.5f, 0.0f),
                      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 5u}});
  scene.materials.emplace(
      c::MaterialId{6u},
      c::MaterialDesc{.name = "Floor",
                      .shader = rough_glossy_floor ? glossy_graph({0.75f, 0.72f, 0.68f}, 0.45f)
                                                   : diffuse_graph({0.73f, 0.73f, 0.73f}),
                      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = 6u}});

  std::uint32_t gid = 1u;
  auto add_mesh = [&](c::TriangleMeshDesc m) {
    scene.geometries.emplace(c::GeometryId{gid}, std::move(m));
    scene.instances.emplace(
        c::InstanceId{gid},
        c::InstanceDesc{.geometry = c::GeometryId{gid},
                        .cycles_compat = c::CyclesInstanceCompatMeta{.object_index = gid - 1u}});
    ++gid;
  };

  add_mesh(make_quad({{{-1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, 1.0f}, {-1.0f, 0.0f, 1.0f}}}, c::MaterialId{6u}));
  add_mesh(make_quad({{{-1.0f, 2.0f, 1.0f}, {1.0f, 2.0f, 1.0f}, {1.0f, 2.0f, -1.0f}, {-1.0f, 2.0f, -1.0f}}}, c::MaterialId{1u}));
  add_mesh(make_quad({{{-1.0f, 0.0f, -1.0f}, {-1.0f, 2.0f, -1.0f}, {1.0f, 2.0f, -1.0f}, {1.0f, 0.0f, -1.0f}}}, c::MaterialId{1u}));
  add_mesh(make_quad({{{-1.0f, 0.0f, 1.0f}, {-1.0f, 2.0f, 1.0f}, {-1.0f, 2.0f, -1.0f}, {-1.0f, 0.0f, -1.0f}}}, c::MaterialId{2u}));
  add_mesh(make_quad({{{1.0f, 0.0f, -1.0f}, {1.0f, 2.0f, -1.0f}, {1.0f, 2.0f, 1.0f}, {1.0f, 0.0f, 1.0f}}}, c::MaterialId{3u}));
  const float ls = with_glass_sphere ? 0.30f : 0.45f;
  add_mesh(make_quad({{{-ls, 1.99f, -ls}, {ls, 1.99f, -ls}, {ls, 1.99f, ls}, {-ls, 1.99f, ls}}}, c::MaterialId{4u}));

  if (with_glass_sphere) {
    add_mesh(make_uv_sphere({0.0f, 0.50f, -0.1f}, 0.46f, 20u, 32u, c::MaterialId{5u}));
  } else {
    add_mesh(make_quad({{{-0.35f, 0.0f, 0.25f}, {0.35f, 0.0f, 0.25f}, {0.35f, 0.7f, 0.25f}, {-0.35f, 0.7f, 0.25f}}}, c::MaterialId{1u}));
    add_mesh(make_quad({{{-0.35f, 0.7f, 0.25f}, {0.35f, 0.7f, 0.25f}, {0.35f, 0.7f, -0.35f}, {-0.35f, 0.7f, -0.35f}}}, c::MaterialId{1u}));
    add_mesh(make_quad({{{-0.35f, 0.0f, -0.35f}, {-0.35f, 0.7f, -0.35f}, {-0.35f, 0.7f, 0.25f}, {-0.35f, 0.0f, 0.25f}}}, c::MaterialId{1u}));
    add_mesh(make_quad({{{0.35f, 0.0f, 0.25f}, {0.35f, 0.7f, 0.25f}, {0.35f, 0.7f, -0.35f}, {0.35f, 0.0f, -0.35f}}}, c::MaterialId{1u}));
  }

  psycles::Mat4f cam_tfm;
  cam_tfm.elements[12] = 0.0f;
  cam_tfm.elements[13] = 1.0f;
  cam_tfm.elements[14] = 3.6f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::perspective,
                    .transform = cam_tfm,
                    .field_of_view = 0.68f,
                    .horizontal_field_of_view = 0.68f,
                    .near_clip = 0.01f,
                    .far_clip = 100.0f});
  scene.active_camera = c::CameraId{1u};
  return scene;
}

[[nodiscard]] bool render_with(
    Device &device,
    const c::CompiledScene &compiled,
    const c::IntegratorConfig &int_cfg,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t spp,
    std::uint32_t max_bounces,
    std::vector<float> &out_pixels) {
  b::LuisaPathTracerBackend renderer{
      Device{device.impl_shared()},
      {.next_event_estimation = true,
       .scheduler = b::LuisaPathScheduler::wavefront_staged,
       .wavefront_frame_capacity = 4096u}};
  c::RenderSettings settings{.full_extent = {width, height},
                             .seed = 42u,
                             .pixel_filter = c::PixelFilter::box,
                             .filter_width = 1.0f};
  settings.integrator.integrator_config = int_cfg;
  settings.integrator.caustics_method = c::CausticsMethod::none;
  settings.integrator.max_bounces = max_bounces;
  settings.integrator.diffuse_bounces = max_bounces;
  settings.integrator.glossy_bounces = max_bounces;
  settings.integrator.transmission_bounces = max_bounces;
  settings.integrator.direct_light_sampling = c::DirectLightSampling::multiple_importance_sampling;
  settings.passes = {{.kind = c::PassKind::combined, .channels = 4u}};

  auto session = renderer.create_session(compiled, settings);
  if (!session) return false;
  psycles::io::MemoryOutputSink output;
  if (!session->render_samples({.first = 0u, .count = spp, .offset = 0u, .total = spp}, output)) {
    return false;
  }
  const auto tile = output.find(c::PassKind::combined);
  if (!tile || tile->pixels.size() != static_cast<std::size_t>(width) * height * 4u) return false;
  for (float v : tile->pixels) {
    if (!std::isfinite(v)) return false;
  }
  out_pixels = tile->pixels;
  return true;
}

[[nodiscard]] double mean_lum(const std::vector<float> &rgba) {
  const std::size_t n = rgba.size() / 4u;
  double s = 0.0;
  for (std::size_t i = 0u; i < n; ++i) {
    s += 0.2126 * rgba[i * 4u + 0u] + 0.7152 * rgba[i * 4u + 1u] + 0.0722 * rgba[i * 4u + 2u];
  }
  return n > 0u ? s / static_cast<double>(n) : 0.0;
}

[[nodiscard]] double rmse_rgb(const std::vector<float> &a, const std::vector<float> &b) {
  const std::size_t n = std::min(a.size(), b.size()) / 4u;
  double sum_sq = 0.0;
  for (std::size_t i = 0u; i < n; ++i) {
    for (std::size_t ch = 0u; ch < 3u; ++ch) {
      const double d = static_cast<double>(a[i * 4u + ch]) - static_cast<double>(b[i * 4u + ch]);
      sum_sq += d * d;
    }
  }
  return n > 0u ? std::sqrt(sum_sq / static_cast<double>(n * 3u)) : 0.0;
}

// RMSE restricted to non-emitter pixels (reference luminance < 3.0) to measure GI quality cleanly.
[[nodiscard]] double rmse_rgb_non_emitter(const std::vector<float> &a, const std::vector<float> &ref) {
  const std::size_t n = std::min(a.size(), ref.size()) / 4u;
  double sum_sq = 0.0;
  std::size_t cnt = 0u;
  for (std::size_t i = 0u; i < n; ++i) {
    const double rl = 0.2126 * ref[i * 4u + 0u] + 0.7152 * ref[i * 4u + 1u] + 0.0722 * ref[i * 4u + 2u];
    if (rl >= 3.0) continue;
    for (std::size_t ch = 0u; ch < 3u; ++ch) {
      const double d = static_cast<double>(a[i * 4u + ch]) - static_cast<double>(ref[i * 4u + ch]);
      sum_sq += d * d;
    }
    ++cnt;
  }
  return cnt > 0u ? std::sqrt(sum_sq / static_cast<double>(cnt * 3u)) : 0.0;
}

[[nodiscard]] double rel_err(double a, double ref) {
  return std::abs(a - ref) / std::max(std::abs(ref), 1.0e-6);
}

namespace transport {

using Output = psycles::io::MemoryOutputSink;
using Scheduler = b::LuisaPathScheduler;
enum class TestMode {
  path_only, delayed, online, visualization,
  path, attached_delayed, attached_online,
};

constexpr c::PixelWindow full{0u, 0u, 31u, 23u};
constexpr std::array crops{c::PixelWindow{2u, 1u, 13u, 19u},
                           c::PixelWindow{15u, 1u, 14u, 19u}};
constexpr unsigned capacity = 128u;
constexpr unsigned spp = 3u;
static_assert(crops[0].width * crops[0].height > capacity &&
              crops[1].width * crops[1].height > capacity);

struct Pass {
  c::PassKind kind;
  const char *label;
  unsigned channels;
};
constexpr std::array passes{Pass{c::PassKind::combined, "Combined", 4u},
                            Pass{c::PassKind::normal, "Normal", 3u},
                            Pass{c::PassKind::albedo, "Albedo", 3u},
                            Pass{c::PassKind::sample_count, "SampleCount", 1u}};

bool draw(Device &device, const c::CompiledScene &scene, Scheduler scheduler,
          unsigned seed, c::PixelWindow window, Output &output, TestMode mode) {
  std::cout << "NRC transport scheduler=" << b::luisa_path_scheduler_name(scheduler)
            << " seed=" << seed << " window=(" << window.x << ',' << window.y
            << ") " << window.width << 'x' << window.height << " spp=" << spp
            << " capacity=" << capacity << std::endl;
  // Fresh sessions keep the frame number identical across cropped calls.
  b::LuisaPathTracerBackend renderer{
      Device{device.impl_shared()},
      {.next_event_estimation = true,
       .scheduler = scheduler,
       .wavefront_frame_capacity = capacity,
       .wavefront_tail_megakernel_threshold = 0u}};
  c::RenderSettings settings{.full_extent = {full.width, full.height},
                             .window = window,
                             .seed = seed,
                             .pixel_filter = c::PixelFilter::box,
                             .filter_width = 1.0f};
  auto &integrator = settings.integrator;
  integrator.integrator_config.plugin_name = "nrc";
  auto &config = integrator.integrator_config;
  config.nrc_mode = 0x102u; // Profile uncached transport without training.
  if (mode == TestMode::path || mode == TestMode::attached_delayed ||
      mode == TestMode::attached_online) {
    config.plugin_name = "path";
    config.use_nrc = mode != TestMode::path;
    config.nrc_mode = 0x201u; // Force portable inference on the first non-delta surface.
    config.nrc_hash_table_log2 = 10u;
    config.nrc_train_batch_size = 128u;
    config.nrc_train_steps_per_pass = mode == TestMode::attached_online ? 2u : 0u;
    config.nrc_warmup_steps = mode == TestMode::attached_online ? 4u : 0u;
  } else if (mode != TestMode::path_only) {
    // The delayed case has no published model. It exercises the complete
    // query buffer and resolve pipeline with the uncached estimator.
    config.nrc_mode = mode == TestMode::visualization ? 0x301u : 0x300u;
    config.nrc_train_batch_size = 128u;
    config.nrc_train_steps_per_pass = mode == TestMode::delayed ? 0u : 2u;
    config.nrc_warmup_steps = mode == TestMode::delayed ? 0u : 4u;
    config.nrc_hash_table_log2 = 10u;
  }
  integrator.caustics_method = c::CausticsMethod::none;
  integrator.max_bounces = 6u;
  integrator.diffuse_bounces = 6u;
  integrator.glossy_bounces = 6u;
  integrator.transmission_bounces = 6u;
  integrator.direct_light_sampling = c::DirectLightSampling::multiple_importance_sampling;
  for (const auto &pass : passes) {
    settings.passes.push_back({.kind = pass.kind, .channels = pass.channels});
  }
  auto session = renderer.create_session(scene, settings);
  if (!session || !session->render_samples(
          {.first = 0u, .count = spp, .offset = 0u, .total = spp}, output) ||
      output.cancelled()) {
    std::cerr << "NRC transport session creation or render failed\n";
    return false;
  }

  // MemoryOutputSink expands a cropped tile into a zero-filled full raster.
  for (const auto &pass : passes) {
    const auto *image = output.find(pass.kind);
    if (!image || image->extent.width != full.width || image->extent.height != full.height ||
        image->channels != pass.channels ||
        image->pixels.size() != full.width * full.height * pass.channels) {
      std::cerr << "Missing or malformed " << pass.label << " pass\n";
      return false;
    }
    unsigned covered = 0u;
    for (unsigned y = 0u; y < full.height; ++y) {
      for (unsigned x = 0u; x < full.width; ++x) {
        const bool inside = x >= window.x && x < window.x + window.width &&
                            y >= window.y && y < window.y + window.height;
        bool signal = false;
        for (unsigned ch = 0u; ch < pass.channels; ++ch) {
          const float v = image->pixels[(y * full.width + x) * pass.channels + ch];
          if (!std::isfinite(v) || (!inside && v != 0.0f) ||
              (inside && pass.kind == c::PassKind::sample_count && v != float(spp))) {
            std::cerr << "Invalid " << pass.label << " at (" << x << ',' << y
                      << ") channel=" << ch << " value=" << v << " inside=" << inside << '\n';
            return false;
          }
          if (ch < 3u && std::abs(v) > 1.0e-4f) { signal = true; }
        }
        if (signal) { ++covered; }
      }
    }
    if (covered * 10u < window.width * window.height) {
      std::cerr << "Insufficient " << pass.label << " coverage, pixels=" << covered << '\n';
      return false;
    }
  }
  return true;
}

bool compare(const Output &reference, const Output &candidate, c::PixelWindow window,
             const char *comparison, bool learning = false) {
  constexpr float abs_tol = 1.0e-5f;
  constexpr float rel_tol = 2.0e-5f;
  for (const auto &pass : passes) {
    const auto &a = reference.find(pass.kind)->pixels;
    const auto &b = candidate.find(pass.kind)->pixels;
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    unsigned bad = 0u;
    for (unsigned y = window.y; y < window.y + window.height; ++y) {
      for (unsigned x = window.x; x < window.x + window.width; ++x) {
        for (unsigned ch = 0u; ch < pass.channels; ++ch) {
          const auto i = (y * full.width + x) * pass.channels + ch;
          const float delta = std::abs(a[i] - b[i]);
          const float scale = std::max(std::abs(a[i]), std::abs(b[i]));
          max_abs = std::max(max_abs, delta);
          if (scale > 0.0f) { max_rel = std::max(max_rel, delta / scale); }
          // Independently trained models use unordered gradient reductions
          // and different training rays per crop. Compare their RGB in the
          // diagnostic dump, not as deterministic samples. All other channels
          // must still agree, including alpha and sample count.
          if (learning && pass.kind == c::PassKind::combined && ch < 3u) { continue; }
          const bool exact = pass.kind == c::PassKind::sample_count ||
                             (pass.kind == c::PassKind::combined && ch == 3u);
          if (delta > (exact ? 0.0f : abs_tol + rel_tol * scale) && ++bad == 1u) {
            std::cerr << comparison << ' ' << pass.label << " mismatch at (" << x << ','
                      << y << ") channel=" << ch << " reference=" << a[i]
                      << " candidate=" << b[i] << " delta=" << delta
                      << " bound=" << (abs_tol + rel_tol * scale) << '\n';
          }
        }
      }
    }
    std::cout << comparison << ' ' << pass.label << " max_abs=" << max_abs
              << " max_rel=" << max_rel << " failed_channels=" << bad << '\n';
    if (bad != 0u) { return false; }
  }
  return true;
}

// Raw native float32 vectors in seed, window, scheduler, pass order. Every
// window uses the complete 31x23 raster, including zero borders. Pass order is
// Combined RGBA, Normal RGB, Albedo RGB, SampleCount (one float).
bool dump_pair(std::ofstream &dump, const Output &serial, const Output &staged) {
  if (!dump.is_open()) { return true; }
  for (const auto *output : {&serial, &staged}) {
    for (const auto &pass : passes) {
      const auto &values = output->find(pass.kind)->pixels;
      dump.write(reinterpret_cast<const char *>(values.data()),
                 static_cast<std::streamsize>(values.size() * sizeof(float)));
    }
  }
  if (!dump) { std::cerr << "Failed to write NRC transport dump\n"; }
  return static_cast<bool>(dump);
}

int check_attachment(Device &device) {
  b::LuisaPathTracerBackend compiler{Device{device.impl_shared()}};
  const auto compiled = compiler.compile_scene(make_cornell_box(false, true));
  if (!compiled.ok()) { return 1; }
  c::RenderSettings invalid{.full_extent = {full.width, full.height}};
  invalid.integrator.integrator_config.use_nrc = true;
  invalid.integrator.integrator_config.plugin_name = "direct_lighting";
  if (compiler.create_session(*compiled.scene, invalid)) {
    std::cerr << "An integrator without cache hooks accepted a surface cache\n";
    return 2;
  }
  invalid.integrator.integrator_config.plugin_name = "path";
  invalid.integrator.spectrum.kind = c::SpectrumKind::hero_4;
  if (compiler.create_session(*compiled.scene, invalid)) {
    std::cerr << "An RGB cache was accepted for a spectral transport request\n";
    return 2;
  }
  for (auto scheduler : {Scheduler::megakernel, Scheduler::wavefront_staged}) {
    const auto seed = scheduler == Scheduler::megakernel ? 42u : 113u;
    for (const auto window : {full, crops[0]}) {
      Output reference, delayed, trained;
      if (!draw(device, *compiled.scene, scheduler, seed, window, reference, TestMode::path) ||
          !draw(device, *compiled.scene, scheduler, seed, window, delayed, TestMode::attached_delayed) ||
          !compare(reference, delayed, window, "normal vs delayed path transport")) {
        return 3;
      }
      if (!draw(device, *compiled.scene, scheduler, seed, window, trained, TestMode::attached_online) ||
          !compare(reference, trained, window, "online path auxiliary passes", true)) {
        return 4;
      }
      const auto &a = reference.find(c::PassKind::combined)->pixels;
      const auto &b = trained.find(c::PassKind::combined)->pixels;
      unsigned changed = 0u;
      for (std::size_t k = 0; k < a.size(); ++k) {
        if (k % 4u != 3u && std::abs(a[k] - b[k]) > 1.e-4f) { ++changed; }
      }
      if (changed < window.width * window.height / 10u) {
        std::cerr << "No measurable first-hit cache response, changed channels=" << changed << '\n';
        return 5;
      }
      std::cout << "[PASS] Cycles NRC attachment, changed RGB channels=" << changed << '\n';
    }
  }
  return 0;
}

int run(Device &device, TestMode mode, const char *dump_path) {
  const bool learning = mode == TestMode::online || mode == TestMode::visualization;
  if (learning && !dump_path) {
    std::cerr << "Online comparisons require a dump for analysis of independent models\n";
    return 1;
  }
  b::LuisaPathTracerBackend compiler{Device{device.impl_shared()}};
  const auto cornell = make_cornell_box(false, true);
  const auto compiled = compiler.compile_scene(cornell);
  if (!compiled.ok()) {
    std::cerr << "NRC transport Cornell compilation failed\n";
    for (const auto &diagnostic : compiled.diagnostics) {
      std::cerr << diagnostic.message << '\n';
    }
    return 1;
  }
  std::ofstream dump;
  if (dump_path) {
    dump.open(dump_path, std::ios::binary | std::ios::trunc);
    if (!dump) {
      std::cerr << "Cannot open NRC transport dump " << dump_path << '\n';
      return 1;
    }
  }
  // Preserve later diagnostic images even if an earlier comparison failed.
  bool passed = true;
  std::vector<float> previous;
  for (unsigned seed : {42u, 113u}) {
    Output serial, staged;
    if (!draw(device, *compiled.scene, Scheduler::megakernel, seed, full, serial, mode) ||
        !draw(device, *compiled.scene, Scheduler::wavefront_staged, seed, full, staged, mode) ||
        !dump_pair(dump, serial, staged)) { return 1; }
    passed &= compare(serial, staged, full, "full serial/staged", learning);
    const auto &pixels = serial.find(c::PassKind::combined)->pixels;
    if (previous == pixels) {
      std::cerr << "Different seeds produced identical Cornell images\n";
      passed = false;
    }
    previous = pixels;
    for (const auto &window : crops) {
      Output serial_crop, staged_crop;
      if (!draw(device, *compiled.scene, Scheduler::megakernel, seed, window, serial_crop, mode) ||
          !draw(device, *compiled.scene, Scheduler::wavefront_staged, seed, window, staged_crop, mode) ||
          !dump_pair(dump, serial_crop, staged_crop)) { return 1; }
      passed &= compare(serial, serial_crop, window, "serial full/crop", learning);
      passed &= compare(staged, staged_crop, window, "staged full/crop", learning);
      passed &= compare(serial_crop, staged_crop, window, "crop serial/staged", learning);
    }
  }
  if (dump.is_open()) {
    dump.close();
    if (!dump) {
      std::cerr << "Failed to close NRC transport dump " << dump_path << '\n';
      return 1;
    }
  }
  if (!passed) { return 1; }
  std::cout << (learning ? "[PASS] Online NRC dump and auxiliary parity\n" :
                mode == TestMode::delayed ? "[PASS] NRC delayed resolve parity\n" :
                                            "[PASS] NRC path-only transport parity\n");
  return 0;
}

// Opt-in timing only. Measure a complete synchronous render with profiling
// disabled first. Stage counters deliberately insert fences, so keep their
// runs separate. The first batch includes lazy compilation and NRC warmup.
int benchmark(Device &device, unsigned slots, bool path_only) {
  using Clock = std::chrono::steady_clock;
  const auto ms = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
  constexpr unsigned width = 512u, height = 384u;
  constexpr unsigned batch = 4u, batches = 6u;
  b::LuisaPathTracerBackend compiler{Device{device.impl_shared()}};
  const auto scene = make_cornell_box(false, true);
  const auto scene_start = Clock::now();
  const auto compiled = compiler.compile_scene(scene);
  if (!compiled.ok()) { return 1; }
  std::cout << "Cornell scene compilation ms=" << ms(scene_start) << std::endl;

  for (bool profile : {false, true}) {
    for (unsigned seed : {42u, 113u}) {
      // Reverse the order for the second seed.
      for (bool staged : {seed == 113u, seed != 113u}) {
        const auto schedule = staged ? Scheduler::wavefront_staged : Scheduler::megakernel;
        b::LuisaPathTracerBackend renderer{
            Device{device.impl_shared()},
            {.next_event_estimation = true,
             .scheduler = schedule,
             .wavefront_frame_capacity = slots,
             .wavefront_tail_megakernel_threshold = 0u}};
        c::RenderSettings settings{.full_extent = {width, height},
                                   .seed = seed,
                                   .pixel_filter = c::PixelFilter::box,
                                   .filter_width = 1.0f};
        auto &integrator = settings.integrator;
        integrator.integrator_config = {
            .plugin_name = "nrc",
            .nrc_train_batch_size = 2048u,
            .nrc_train_steps_per_pass = 2u,
            .nrc_warmup_steps = 12u,
            .nrc_hash_table_log2 = 12u,
            .nrc_mode = (profile ? 0x100u : 0u) | (path_only ? 2u : 0u)};
        integrator.caustics_method = c::CausticsMethod::none;
        integrator.max_bounces = 6u;
        integrator.diffuse_bounces = 6u;
        integrator.glossy_bounces = 6u;
        integrator.transmission_bounces = 6u;
        integrator.direct_light_sampling = c::DirectLightSampling::multiple_importance_sampling;
        for (const auto &pass : passes) {
          settings.passes.push_back({.kind = pass.kind, .channels = pass.channels});
        }
        const auto start = Clock::now();
        auto session = renderer.create_session(*compiled.scene, settings);
        if (!session) { return 2; }
        const auto init_ms = ms(start);
        Output output;
        for (unsigned i = 0; i < batches; ++i) {
          const auto t = Clock::now();
          if (!session->render_samples({.first = batch * i, .count = batch,
                                        .offset = 0u, .total = batch * batches}, output) ||
              output.cancelled()) { return 3; }
          const double elapsed = ms(t);
          const auto *counts = output.find(c::PassKind::sample_count);
          const auto *image = output.find(c::PassKind::combined);
          if (!counts || !image || counts->pixels.size() != width * height ||
              image->pixels.size() != 4u * width * height ||
              !std::all_of(counts->pixels.begin(), counts->pixels.end(),
                           [i](float x) { return x == float((i + 1u) * batch); })) {
            std::cerr << "Invalid progressive sample count at batch " << i << '\n';
            return 4;
          }
          double rgb = 0.0;
          for (std::size_t p = 0; p < image->pixels.size(); ++p) {
            if (!std::isfinite(image->pixels[p])) { return 5; }
            if (p % 4u != 3u) { rgb += image->pixels[p]; }
          }
          if (!(rgb > 0.0)) { return 6; }
          std::cout << "NRC_TIMING scheduler=" << b::luisa_path_scheduler_name(schedule)
                    << " mode=" << (path_only ? "path" : "online")
                    << " profile=" << profile << " slots=" << slots
                    << " width=" << width << " height=" << height
                    << " seed=" << seed << " spp=" << batch << " batch=" << i
                    << " setup_ms=" << init_ms << " render_ms=" << elapsed
                    << " mean=" << rgb / (width * height * 3u) << std::endl;
        }
        if (session->executor_build_count() != 1u) { return 7; }
      }
    }
  }
  return 0;
}

} // namespace transport

} // namespace

int main(int argc, char **argv) {
  Context context{argv[0]};
  const char *backend_env = std::getenv("PSYCLES_TEST_BACKEND");
  const std::string backend = (argc > 1 && argv[1][0] != '\0')
                                  ? std::string{argv[1]}
                                  : (backend_env ? std::string{backend_env} : std::string{"cuda"});
  std::cout << "Running NRC (HashGrid + MLP) tests on backend: " << backend << "\n";
  Device device = context.create_device(backend);
  if (!device) {
    std::cerr << "Failed to create device for backend " << backend << "\n";
    return 1;
  }

  if (argc > 2) {
    using Mode = transport::TestMode;
    const std::string option{argv[2]};
    if (option == "--timing" || option == "--timing-path") {
      const auto slots = argc > 3 ? std::stoul(argv[3]) : 65536ul;
      if (slots == 0u || slots > (1ul << 24u)) { return 1; }
      return transport::benchmark(device, static_cast<unsigned>(slots), option == "--timing-path");
    }
    const char *dump = argc > 3 ? argv[3] : nullptr;
    if (option == "--attachment") { return transport::check_attachment(device); }
    if (option == "--transport") { return transport::run(device, Mode::path_only, dump); }
    if (option == "--delayed") { return transport::run(device, Mode::delayed, dump); }
    if (option == "--online") { return transport::run(device, Mode::online, dump); }
    if (option == "--visualization") { return transport::run(device, Mode::visualization, dump); }
  }

  // Test 1: Registry includes nrc
  const auto names = b::IntegratorRegistry::instance().registered_names();
  if (std::find(names.begin(), names.end(), "nrc") == names.end() ||
      !b::IntegratorRegistry::instance().find(c::IntegratorConfig{.plugin_name = "nrc"})) {
    std::cerr << "Missing registered integrator: nrc\n";
    return 2;
  }
  std::cout << "[PASS] Test 1: nrc registered\n";

  const bool is_cpu = (backend == "fallback");
  const std::uint32_t W = is_cpu ? 32u : 64u;
  const std::uint32_t H = is_cpu ? 32u : 64u;
  const std::uint32_t ref_spp = is_cpu ? 64u : 256u;
  const std::uint32_t nrc_spp = is_cpu ? 8u : 16u;

  b::LuisaPathTracerBackend compiler_backend{
      Device{device.impl_shared()},
      {.next_event_estimation = true, .scheduler = b::LuisaPathScheduler::wavefront_staged}};

  // Test 2: Cornell diffuse + rough glossy floor (standard NRC + primary cache visualization + RMSE)
  {
    const auto scene = make_cornell_box(false, true);
    const auto compiled = compiler_backend.compile_scene(scene);
    if (!compiled.ok()) return 3;

    std::vector<float> ref_px, nrc_px, cache_vis_px, pt_low_px;
    if (!render_with(device, *compiled.scene, {.plugin_name = "path"}, W, H, ref_spp, 6u, ref_px)) return 4;

    c::IntegratorConfig nrc_cfg{
        .plugin_name = "nrc",
        .nrc_train_batch_size = is_cpu ? 512u : 2048u,
        .nrc_train_steps_per_pass = is_cpu ? 2u : 4u,
        .nrc_warmup_steps = is_cpu ? 6u : 20u,
        .nrc_hash_table_log2 = is_cpu ? 12u : 14u};
    if (!render_with(device, *compiled.scene, nrc_cfg, W, H, nrc_spp, 6u, nrc_px)) return 5;

    c::IntegratorConfig vis_cfg = nrc_cfg;
    vis_cfg.nrc_mode = 1u; // Direct primary-hit cache visualization
    if (!render_with(device, *compiled.scene, vis_cfg, W, H, nrc_spp, 6u, cache_vis_px)) return 6;

    if (!render_with(device, *compiled.scene, {.plugin_name = "path"}, W, H, nrc_spp, 6u, pt_low_px)) return 7;

    const double ref_l = mean_lum(ref_px);
    const double nrc_l = mean_lum(nrc_px);
    const double vis_l = mean_lum(cache_vis_px);
    const double nrc_rmse = rmse_rgb(nrc_px, ref_px);
    const double nrc_gi_rmse = rmse_rgb_non_emitter(nrc_px, ref_px);
    const double vis_rmse = rmse_rgb(cache_vis_px, ref_px);
    const double vis_gi_rmse = rmse_rgb_non_emitter(cache_vis_px, ref_px);
    const double pt_rmse = rmse_rgb(pt_low_px, ref_px);
    const double pt_gi_rmse = rmse_rgb_non_emitter(pt_low_px, ref_px);

    std::cout << "  diffuse+glossy ref_lum=" << ref_l << "\n"
              << "    nrc        lum=" << nrc_l << " (rel_err=" << rel_err(nrc_l, ref_l) * 100.0
              << "%, rmse=" << nrc_rmse << ", gi_rmse=" << nrc_gi_rmse << ")\n"
              << "    cache_vis  lum=" << vis_l << " (rel_err=" << rel_err(vis_l, ref_l) * 100.0
              << "%, rmse=" << vis_rmse << ", gi_rmse=" << vis_gi_rmse << ")\n"
              << "    pt@" << nrc_spp << "spp   rmse=" << pt_rmse
              << ", gi_rmse=" << pt_gi_rmse << "\n";

    const double nrc_tol = is_cpu ? 0.12 : 0.08;
    const double vis_tol = is_cpu ? 0.25 : 0.15;
    if (rel_err(nrc_l, ref_l) > nrc_tol) return 8;
    if (rel_err(vis_l, ref_l) > vis_tol) return 9;
    std::cout << "[PASS] Test 2: Cornell diffuse+glossy NRC & primary cache convergence\n";
  }

  // Test 3: Cornell glass sphere (exercises delta continuation before cache query)
  {
    const auto scene = make_cornell_box(true, false);
    const auto compiled = compiler_backend.compile_scene(scene);
    if (!compiled.ok()) return 10;

    std::vector<float> ref_px, nrc_px;
    if (!render_with(device, *compiled.scene, {.plugin_name = "path"}, W, H, ref_spp, 6u, ref_px)) return 11;

    c::IntegratorConfig nrc_cfg{
        .plugin_name = "nrc",
        .nrc_train_batch_size = is_cpu ? 512u : 2048u,
        .nrc_train_steps_per_pass = is_cpu ? 2u : 4u,
        .nrc_warmup_steps = is_cpu ? 6u : 20u,
        .nrc_hash_table_log2 = is_cpu ? 12u : 14u};
    if (!render_with(device, *compiled.scene, nrc_cfg, W, H, nrc_spp, 6u, nrc_px)) return 12;

    const double ref_l = mean_lum(ref_px);
    const double nrc_l = mean_lum(nrc_px);
    std::cout << "  glass sphere ref_lum=" << ref_l << " nrc_lum=" << nrc_l
              << " (rel_err=" << rel_err(nrc_l, ref_l) * 100.0 << "%)\n";
    const double tol = is_cpu ? 0.15 : 0.10;
    if (rel_err(nrc_l, ref_l) > tol) return 13;
    std::cout << "[PASS] Test 3: Cornell glass sphere NRC accuracy\n";
  }

  // Test 4: Multi-frame animation online persistence via session->update_camera
  {
    const auto scene = make_cornell_box(false, false);
    const auto compiled = compiler_backend.compile_scene(scene);
    if (!compiled.ok()) return 14;

    b::LuisaPathTracerBackend renderer{
        Device{device.impl_shared()},
        {.next_event_estimation = true, .scheduler = b::LuisaPathScheduler::wavefront_staged}};
    c::RenderSettings settings{.full_extent = {W, H},
                               .seed = 7u,
                               .pixel_filter = c::PixelFilter::box,
                               .filter_width = 1.0f};
    settings.integrator.integrator_config = c::IntegratorConfig{
        .plugin_name = "nrc",
        .nrc_train_batch_size = is_cpu ? 512u : 2048u,
        .nrc_train_steps_per_pass = 2u,
        .nrc_warmup_steps = is_cpu ? 4u : 12u,
        .nrc_hash_table_log2 = 12u,
        .nrc_persist_weights = true};
    settings.integrator.caustics_method = c::CausticsMethod::none;
    settings.integrator.max_bounces = 6u;
    settings.passes = {{.kind = c::PassKind::combined, .channels = 4u}};

    auto session = renderer.create_session(*compiled.scene, settings);
    if (!session) return 15;

    for (std::uint32_t frame = 0u; frame < 3u; ++frame) {
      c::CameraDesc cam = scene.cameras.at(c::CameraId{1u});
      cam.transform.elements[12] = -0.15f + 0.15f * static_cast<float>(frame);
      settings.seed = 7u + frame;
      if (frame > 0u && !session->update_camera(cam, settings)) return 16;

      psycles::io::MemoryOutputSink out;
      if (!session->render_samples({.first = 0u, .count = 4u, .offset = 0u, .total = 4u}, out)) {
        return 17;
      }
      const auto tile = out.find(c::PassKind::combined);
      if (!tile) return 18;
      for (float v : tile->pixels) {
        if (!std::isfinite(v)) return 19;
      }
      const double lum = mean_lum(tile->pixels);
      std::cout << "  anim frame " << frame << " lum=" << lum
                << " executor_builds=" << session->executor_build_count() << "\n";
      if (lum <= 0.01) return 20;
    }
    if (session->executor_build_count() != 1u) {
      std::cerr << "Expected single executor build across camera animation frames\n";
      return 21;
    }
    std::cout << "[PASS] Test 4: Multi-frame animation online NRC persistence\n";
  }

  // Reuse a single online model across changes to the local film extent.
  // A fixed frame cap keeps the executor signature identical in all windows.
  {
    const auto scene = make_cornell_box(false, false);
    const auto compiled = compiler_backend.compile_scene(scene);
    if (!compiled.ok()) { return 22; }
    b::LuisaPathTracerBackend renderer{
        Device{device.impl_shared()},
        {.next_event_estimation = true,
         .scheduler = b::LuisaPathScheduler::wavefront_staged,
         .wavefront_frame_capacity = transport::capacity}};
    c::RenderSettings settings{.full_extent = {transport::full.width, transport::full.height},
                               .window = transport::crops[0],
                               .seed = 47u,
                               .pixel_filter = c::PixelFilter::box,
                               .filter_width = 1.0f};
    settings.integrator.integrator_config = {
        .plugin_name = "nrc",
        .nrc_train_batch_size = 128u,
        .nrc_train_steps_per_pass = 2u,
        .nrc_warmup_steps = 4u,
        .nrc_hash_table_log2 = 10u,
        .nrc_persist_weights = true,
        .nrc_mode = 0x300u}; // Profile portable online updates.
    settings.integrator.caustics_method = c::CausticsMethod::none;
    settings.integrator.max_bounces = 6u;
    settings.passes = {{.kind = c::PassKind::combined, .channels = 4u},
                       {.kind = c::PassKind::sample_count, .channels = 1u}};
    auto session = renderer.create_session(*compiled.scene, settings);
    if (!session) { return 23; }
    const auto &camera = scene.cameras.at(c::CameraId{1u});
    for (auto window : {transport::crops[0], transport::full, transport::crops[1]}) {
      if (settings.window.width != window.width) {
        settings.window = window;
        if (!session->update_camera(camera, settings)) { return 24; }
      }
      transport::Output output;
      if (!session->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, output)) {
        return 25;
      }
      const auto *counts = output.find(c::PassKind::sample_count);
      const auto *film = output.find(c::PassKind::combined);
      const auto pixels = transport::full.width * transport::full.height;
      if (!counts || !film || counts->pixels.size() != pixels || film->pixels.size() != pixels * 4u ||
          !std::all_of(film->pixels.begin(), film->pixels.end(),
                       [](float v) { return std::isfinite(v); })) { return 26; }
      for (unsigned i = 0u; i < pixels; ++i) {
        const auto x = i % transport::full.width;
        const auto y = i / transport::full.width;
        const bool inside = x >= window.x && x < window.x + window.width &&
                            y >= window.y && y < window.y + window.height;
        if (counts->pixels[i] != (inside ? 1.0f : 0.0f)) { return 27; }
      }
    }
    if (session->executor_build_count() != 1u) {
      std::cerr << "Resizing the NRC records rebuilt the online model\n";
      return 28;
    }
    std::cout << "[PASS] Test 5: Online NRC window growth and reuse\n";
  }

  return 0;
}
