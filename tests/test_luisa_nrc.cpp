#include <psycles/compiler/core_nodes.h>
#include <psycles/contract/render.h>
#include <psycles/contract/scene.h>
#include <psycles/io/image.h>
#include <psycles/luisa/integrator.h>
#include <psycles/luisa/path_tracer.h>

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

  // Test 1: Registry includes nrc
  const auto names = b::IntegratorRegistry::instance().registered_names();
  if (std::find(names.begin(), names.end(), "nrc") == names.end() ||
      b::default_integrator_plugin_name(c::IntegratorKind::nrc) != "nrc") {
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
    if (!render_with(device, *compiled.scene, {.kind = c::IntegratorKind::cycles_path}, W, H, ref_spp, 6u, ref_px)) return 4;

    c::IntegratorConfig nrc_cfg{
        .kind = c::IntegratorKind::nrc,
        .nrc_train_batch_size = is_cpu ? 512u : 2048u,
        .nrc_train_steps_per_pass = is_cpu ? 2u : 4u,
        .nrc_warmup_steps = is_cpu ? 6u : 20u,
        .nrc_hash_table_log2 = is_cpu ? 12u : 14u};
    if (!render_with(device, *compiled.scene, nrc_cfg, W, H, nrc_spp, 6u, nrc_px)) return 5;

    c::IntegratorConfig vis_cfg = nrc_cfg;
    vis_cfg.nrc_mode = 1u; // Direct primary-hit cache visualization
    if (!render_with(device, *compiled.scene, vis_cfg, W, H, nrc_spp, 6u, cache_vis_px)) return 6;

    if (!render_with(device, *compiled.scene, {.kind = c::IntegratorKind::cycles_path}, W, H, nrc_spp, 6u, pt_low_px)) return 7;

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
    if (!render_with(device, *compiled.scene, {.kind = c::IntegratorKind::cycles_path}, W, H, ref_spp, 6u, ref_px)) return 11;

    c::IntegratorConfig nrc_cfg{
        .kind = c::IntegratorKind::nrc,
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
        .kind = c::IntegratorKind::nrc,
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

  return 0;
}
