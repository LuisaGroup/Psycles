#include "independent_samples.h"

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
#include <string>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

namespace b = psycles::render;
namespace c = psycles::scene;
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
  b::Engine renderer{
      Device{device.impl_shared()},
      {.next_event_estimation = true,
       .scheduler = b::PathScheduler::wavefront_staged,
       .wavefront_frame_capacity = 4096u}};
  c::RenderSettings settings{.full_extent = {width, height},
                             .seed = 42u,
                             .pixel_filter = c::PixelFilter::box,
                             .filter_width = 1.0f};
  settings.integrator.integrator_config = int_cfg;
  settings.integrator.caustics_solver.clear();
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

[[nodiscard]] double mean_lum_region(const std::vector<float> &rgba, std::uint32_t w, std::uint32_t h,
                                     std::uint32_t y0, std::uint32_t y1) {
  double s = 0.0;
  std::size_t cnt = 0u;
  for (std::uint32_t y = y0; y < std::min(y1, h); ++y) {
    for (std::uint32_t x = 0u; x < w; ++x) {
      const std::size_t i = static_cast<std::size_t>(y) * w + x;
      s += 0.2126 * rgba[i * 4u + 0u] + 0.7152 * rgba[i * 4u + 1u] + 0.0722 * rgba[i * 4u + 2u];
      ++cnt;
    }
  }
  return cnt > 0u ? s / static_cast<double>(cnt) : 0.0;
}

[[nodiscard]] double rel_err(double a, double ref) {
  return std::abs(a - ref) / std::max(std::abs(ref), 1.0e-6);
}

// No sample can determine whether a later one will encounter an eligible
// glossy or smooth event. Exercise a small crop where a queue may be empty.
bool check_sample_isolation(Device &device) {
  b::Engine engine{Device{device.impl_shared()},
                   {.next_event_estimation = true,
                    .scheduler = b::PathScheduler::wavefront_staged,
                    .wavefront_frame_capacity = 64u}};
  const auto compiled = engine.compile_scene(make_cornell_box(true, true));
  if (!compiled.ok()) { return false; }
  bool ok = true;
  for (const auto seed : {42u, 113u}) {
    c::RenderSettings settings{.seed = seed, .pixel_filter = c::PixelFilter::box,
                               .filter_width = 1.0f};
    auto &integrator = settings.integrator;
    integrator.caustics_solver.clear();
    integrator.max_bounces = integrator.diffuse_bounces = 6u;
    integrator.glossy_bounces = integrator.transmission_bounces = 6u;
    integrator.direct_light_sampling = c::DirectLightSampling::multiple_importance_sampling;
    for (const auto rounds : {0u, 2u}) {
      integrator.integrator_config = {.plugin_name = "restir_pt",
                                      .restir_spatial_rounds = rounds,
                                      .restir_temporal_reuse = false};
      ok &= psycles::test_support::check_independent_samples(
          engine, *compiled.scene, settings, rounds == 0u);
    }
  }
  return ok;
}

} // namespace

int main(int argc, char **argv) {
  Context context{argv[0]};
  const char *backend_env = std::getenv("PSYCLES_TEST_BACKEND");
  const std::string backend = (argc > 1 && argv[1][0] != '\0')
                                  ? std::string{argv[1]}
                                  : (backend_env ? std::string{backend_env} : std::string{"cuda"});
  std::cout << "Running ReSTIR PT tests on backend: " << backend << "\n";
  Device device = context.create_device(backend);
  if (!device) {
    std::cerr << "Failed to create device for backend " << backend << "\n";
    return 1;
  }

  if (argc > 2 && std::string{argv[2]} == "--independent-samples") {
    return check_sample_isolation(device) ? 0 : 13;
  }

  // Test 1: Registry includes restir_pt
  const auto names = b::IntegratorRegistry::instance().registered_names();
  if (std::find(names.begin(), names.end(), "restir_pt") == names.end()) {
    std::cerr << "Missing registered integrator: restir_pt\n";
    return 2;
  }
  std::cout << "[PASS] Test 1: restir_pt registered\n";

  const bool is_cpu = (backend == "fallback");
  const std::uint32_t W = is_cpu ? 32u : 64u;
  const std::uint32_t H = is_cpu ? 32u : 64u;
  const std::uint32_t ref_spp = is_cpu ? 64u : 256u;
  const std::uint32_t test_spp = is_cpu ? 16u : 32u;

  b::Engine compiler_backend{
      Device{device.impl_shared()},
      {.next_event_estimation = true, .scheduler = b::PathScheduler::wavefront_staged}};

  // Test 2: Cornell diffuse + rough glossy floor (exercises both Lambertian fast-path & non-Lambertian x2 SVM!)
  {
    const auto scene = make_cornell_box(false, true);
    const auto compiled = compiler_backend.compile_scene(scene);
    if (!compiled.ok()) return 3;

    std::vector<float> ref_px, sp_px, st_px;
    if (!render_with(device, *compiled.scene, {.plugin_name = "path"}, W, H, ref_spp, 6u, ref_px)) return 4;
    if (!render_with(device, *compiled.scene,
                     {.plugin_name = "restir_pt", .restir_spatial_rounds = 2u, .restir_temporal_reuse = false},
                     W, H, test_spp, 6u, sp_px)) return 5;
    if (!render_with(device, *compiled.scene,
                     {.plugin_name = "restir_pt", .restir_spatial_rounds = 2u, .restir_temporal_reuse = true},
                     W, H, test_spp, 6u, st_px)) return 6;

    const double ref_l = mean_lum(ref_px);
    const double ref_low = mean_lum_region(ref_px, W, H, H / 2u, H);
    const double sp_l = mean_lum(sp_px);
    const double sp_low = mean_lum_region(sp_px, W, H, H / 2u, H);
    const double st_l = mean_lum(st_px);
    const double st_low = mean_lum_region(st_px, W, H, H / 2u, H);

    std::cout << "  diffuse+glossy ref=" << ref_l << " (low=" << ref_low << ")\n"
              << "    restir spatial-only=" << sp_l << " (err=" << rel_err(sp_l, ref_l) * 100.0
              << "%, low=" << sp_low << ", err=" << rel_err(sp_low, ref_low) * 100.0 << "%)\n"
              << "    restir spatiotemporal=" << st_l << " (err=" << rel_err(st_l, ref_l) * 100.0
              << "%, low=" << st_low << ", err=" << rel_err(st_low, ref_low) * 100.0 << "%)\n";
    const double tol = is_cpu ? 0.08 : 0.05;
    if (rel_err(sp_l, ref_l) > tol || rel_err(sp_low, ref_low) > tol) return 7;
    if (rel_err(st_l, ref_l) > tol || rel_err(st_low, ref_low) > tol) return 8;
    std::cout << "[PASS] Test 2: Cornell diffuse+glossy unbiasedness\n";
  }

  // Test 3: Cornell glass caustic sphere (exercises hybrid shift replay + delayed reconnection!)
  {
    const auto scene = make_cornell_box(true, false);
    const auto compiled = compiler_backend.compile_scene(scene);
    if (!compiled.ok()) return 9;

    std::vector<float> ref_px, restir_px;
    if (!render_with(device, *compiled.scene, {.plugin_name = "path"}, W, H, ref_spp, 6u, ref_px)) return 10;
    if (!render_with(device, *compiled.scene,
                     {.plugin_name = "restir_pt", .restir_spatial_rounds = 2u, .restir_temporal_reuse = true},
                     W, H, test_spp, 6u, restir_px)) return 11;

    const double ref_l = mean_lum(ref_px);
    const double ref_low = mean_lum_region(ref_px, W, H, H / 2u, H);
    const double r_l = mean_lum(restir_px);
    const double r_low = mean_lum_region(restir_px, W, H, H / 2u, H);
    std::cout << "  caustic ref=" << ref_l << " (low=" << ref_low << ") restir=" << r_l
              << " (err=" << rel_err(r_l, ref_l) * 100.0 << "%, low=" << r_low
              << ", err=" << rel_err(r_low, ref_low) * 100.0 << "%)\n";
    const double tol = is_cpu ? 0.12 : 0.07;
    if (rel_err(r_l, ref_l) > tol || rel_err(r_low, ref_low) > tol) return 12;
    std::cout << "[PASS] Test 3: Cornell glass caustic unbiasedness\n";
  }

  return 0;
}
