/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/compiler/core_nodes.h>
#include <psycles/contract/render.h>
#include <psycles/contract/scene.h>
#include <psycles/io/image.h>
#include <psycles/luisa/path_tracer.h>

#include "ooc_accel_cache.h"
#include "path_tracer_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

namespace b = psycles::luisa_backend;
namespace c = psycles::contract;
using namespace luisa::compute;

void require(bool cond, std::string_view msg) {
  if (!cond) {
    throw std::runtime_error{std::string{msg}};
  }
}

struct ScopedTempDir {
  std::filesystem::path path;
  explicit ScopedTempDir(std::filesystem::path p) : path{std::move(p)} {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
    std::filesystem::create_directories(path, ec);
  }
  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

[[nodiscard]] c::MaterialDesc make_diffuse_material(
    std::string name, psycles::Vec3f rgb, std::uint32_t shader_index) {
  c::ShaderGraph graph;
  const auto node =
      graph.add_node(psycles::compiler::node_type::diffuse_bsdf, "diff");
  require(graph.set_input(node, "Color", c::SocketValue::color(rgb)) &&
              graph.set_input(node, "Roughness", c::SocketValue::floating(0.0f)),
          "failed to configure diffuse node");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{node, "Closure"});
  return c::MaterialDesc{
      .name = std::move(name),
      .shader = std::move(graph),
      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = shader_index}};
}

[[nodiscard]] c::MaterialDesc make_emission_material(
    std::string name, psycles::Vec3f rgb, float strength,
    std::uint32_t shader_index) {
  c::ShaderGraph graph;
  const auto node =
      graph.add_node(psycles::compiler::node_type::emission, "em");
  require(graph.set_input(node, "Color", c::SocketValue::color(rgb)) &&
              graph.set_input(node, "Strength",
                              c::SocketValue::floating(strength)),
          "failed to configure emission node");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{node, "Closure"});
  return c::MaterialDesc{
      .name = std::move(name),
      .shader = std::move(graph),
      .cycles_compat = c::CyclesMaterialCompatMeta{.shader_index = shader_index}};
}

[[nodiscard]] c::TriangleMeshDesc make_grid_mesh(
    float cx, float cy, float cz, float half_w, float half_h,
    std::uint32_t nx, std::uint32_t ny, c::MaterialId mat_id,
    float z_wave = 0.0f) {
  c::TriangleMeshDesc mesh;
  mesh.positions.reserve(static_cast<std::size_t>(nx + 1u) * (ny + 1u));
  for (std::uint32_t j = 0u; j <= ny; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(ny);
    const float y = cy + (v * 2.0f - 1.0f) * half_h;
    for (std::uint32_t i = 0u; i <= nx; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(nx);
      const float x = cx + (u * 2.0f - 1.0f) * half_w;
      const float z = cz + z_wave * std::sin(u * 6.28318f) * std::cos(v * 6.28318f);
      mesh.positions.push_back({x, y, z});
    }
  }
  mesh.triangles.reserve(static_cast<std::size_t>(nx) * ny * 2u);
  for (std::uint32_t j = 0u; j < ny; ++j) {
    for (std::uint32_t i = 0u; i < nx; ++i) {
      const std::uint32_t v00 = j * (nx + 1u) + i;
      const std::uint32_t v10 = v00 + 1u;
      const std::uint32_t v01 = v00 + (nx + 1u);
      const std::uint32_t v11 = v01 + 1u;
      mesh.triangles.push_back({v00, v10, v11});
      mesh.triangles.push_back({v00, v11, v01});
    }
  }
  mesh.material_slots = {mat_id};
  mesh.triangle_material_slots.assign(mesh.triangles.size(), 0u);
  return mesh;
}

void attach_orthographic_camera(c::SceneSnapshot &scene, float z, float scale) {
  psycles::Mat4f cam_tfm;
  cam_tfm.elements[14] = z;
  scene.cameras.emplace(c::CameraId{1u},
                        c::CameraDesc{.projection = c::CameraProjection::orthographic,
                                      .transform = cam_tfm,
                                      .orthographic_scale = scale});
  scene.active_camera = c::CameraId{1u};
}

[[nodiscard]] c::SceneSnapshot make_tiled_multi_mesh_scene() {
  c::SceneSnapshot scene;
  std::uint32_t shader_idx = 0u;
  scene.materials.emplace(
      c::MaterialId{100u},
      make_emission_material("AreaEmissive", {1.0f, 0.96f, 0.9f}, 18.0f,
                             shader_idx++));

  // Emissive quad above the 3x3 patch grid (slightly tilted away from screen center).
  auto light_mesh = make_grid_mesh(0.0f, 0.0f, 3.0f, 1.5f, 1.5f, 8u, 8u,
                                   c::MaterialId{100u});
  scene.geometries.emplace(c::GeometryId{100u}, std::move(light_mesh));
  scene.instances.emplace(
      c::InstanceId{100u},
      c::InstanceDesc{
          .geometry = c::GeometryId{100u},
          .visibility_mask = c::all_ray_visibility &
                             ~c::visibility_bit(c::RayVisibility::camera),
          .cycles_compat = c::CyclesInstanceCompatMeta{.object_index = 0u}});

  const std::array<psycles::Vec3f, 9u> colors{{
      {0.85f, 0.25f, 0.20f},
      {0.20f, 0.80f, 0.25f},
      {0.25f, 0.30f, 0.90f},
      {0.90f, 0.80f, 0.20f},
      {0.85f, 0.25f, 0.80f},
      {0.20f, 0.85f, 0.85f},
      {0.90f, 0.50f, 0.20f},
      {0.55f, 0.85f, 0.35f},
      {0.75f, 0.75f, 0.80f},
  }};
  std::uint32_t obj_idx = 1u;
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      const std::uint32_t id = static_cast<std::uint32_t>(row * 3 + col + 1);
      scene.materials.emplace(
          c::MaterialId{id},
          make_diffuse_material("TileMat_" + std::to_string(id),
                                colors[id - 1u], shader_idx++));
      const float cx = (static_cast<float>(col) - 1.0f) * 1.25f;
      const float cy = (static_cast<float>(row) - 1.0f) * 1.25f;
      scene.geometries.emplace(
          c::GeometryId{id},
          make_grid_mesh(cx, cy, 0.0f, 0.58f, 0.58f, 40u, 40u,
                         c::MaterialId{id}, 0.04f));
      scene.instances.emplace(
          c::InstanceId{id},
          c::InstanceDesc{
              .geometry = c::GeometryId{id},
              .cycles_compat =
                  c::CyclesInstanceCompatMeta{.object_index = obj_idx++}});
    }
  }
  attach_orthographic_camera(scene, 5.0f, 4.0f);
  return scene;
}

[[nodiscard]] c::SceneSnapshot make_offscreen_shadow_blocker_scene() {
  c::SceneSnapshot scene;
  std::uint32_t shader_idx = 0u;
  scene.materials.emplace(
      c::MaterialId{1u},
      make_diffuse_material("FloorMat", {0.85f, 0.85f, 0.85f}, shader_idx++));
  scene.materials.emplace(
      c::MaterialId{2u},
      make_diffuse_material("BlockerMat", {0.1f, 0.1f, 0.1f}, shader_idx++));
  scene.materials.emplace(
      c::MaterialId{3u},
      make_emission_material("SideLightMat", {1.0f, 1.0f, 1.0f}, 36.0f,
                             shader_idx++));

  // Floor fills the camera viewport [-2, 2] x [-2, 2] at z = 0.
  scene.geometries.emplace(
      c::GeometryId{1u},
      make_grid_mesh(0.0f, 0.0f, 0.0f, 2.0f, 2.0f, 24u, 24u,
                     c::MaterialId{1u}));
  scene.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{
          .geometry = c::GeometryId{1u},
          .cycles_compat = c::CyclesInstanceCompatMeta{.object_index = 0u}});

  // Off-screen blocker outside camera frustum [-2, 2], spanning X in [2.85, 3.55],
  // Y in [-0.55, 0.55], Z in [0.05, 1.45], casting a partial crisp shadow
  // across the center of the floor while leaving |Y| > 1 lit by the side light.
  c::TriangleMeshDesc wall = make_grid_mesh(3.2f, 0.0f, 0.75f, 0.35f, 0.55f,
                                            40u, 40u, c::MaterialId{2u});
  for (auto &p : wall.positions) {
    // Rotate wall vertical along YZ plane at X ~ 3.2 so shadow rays to light at X=6 hit it.
    const float local_x = p.x - 3.2f;
    const float local_z = p.z - 0.75f;
    p.x = 3.2f + local_z;
    p.z = 0.75f + local_x * 2.0f;
  }
  scene.geometries.emplace(c::GeometryId{2u}, std::move(wall));
  scene.instances.emplace(
      c::InstanceId{2u},
      c::InstanceDesc{
          .geometry = c::GeometryId{2u},
          .cycles_compat = c::CyclesInstanceCompatMeta{.object_index = 1u}});

  // Off-screen emissive panel at X = 6.0, Z = 1.4 (facing towards -X).
  c::TriangleMeshDesc side_light =
      make_grid_mesh(6.0f, 0.0f, 1.4f, 0.4f, 1.2f, 4u, 4u, c::MaterialId{3u});
  for (auto &p : side_light.positions) {
    const float local_x = p.x - 6.0f;
    const float local_z = p.z - 1.4f;
    p.x = 6.0f + local_z;
    p.z = 1.4f + local_x;
  }
  scene.geometries.emplace(c::GeometryId{3u}, std::move(side_light));
  scene.instances.emplace(
      c::InstanceId{3u},
      c::InstanceDesc{
          .geometry = c::GeometryId{3u},
          .visibility_mask = c::all_ray_visibility &
                             ~c::visibility_bit(c::RayVisibility::camera),
          .cycles_compat = c::CyclesInstanceCompatMeta{.object_index = 2u}});

  attach_orthographic_camera(scene, 5.0f, 4.0f);
  return scene;
}

[[nodiscard]] c::SceneSnapshot make_overlapping_aabb_scene() {
  c::SceneSnapshot scene;
  std::uint32_t shader_idx = 0u;
  scene.materials.emplace(
      c::MaterialId{10u},
      make_emission_material("EnvLight", {1.0f, 1.0f, 1.0f}, 14.0f,
                             shader_idx++));
  scene.geometries.emplace(
      c::GeometryId{10u},
      make_grid_mesh(0.0f, 0.0f, 3.0f, 2.0f, 2.0f, 6u, 6u,
                     c::MaterialId{10u}));
  scene.instances.emplace(
      c::InstanceId{10u},
      c::InstanceDesc{
          .geometry = c::GeometryId{10u},
          .visibility_mask = c::all_ray_visibility &
                             ~c::visibility_bit(c::RayVisibility::camera),
          .cycles_compat = c::CyclesInstanceCompatMeta{.object_index = 0u}});

  // Three overlapping meshes occupying the exact same screen footprint [-1.5, 1.5]^2
  // so rays traversing through the topmost perforated/slotted heights hit multiple AABBs.
  const std::array<psycles::Vec3f, 3u> colors{{
      {0.9f, 0.2f, 0.2f},
      {0.2f, 0.9f, 0.2f},
      {0.2f, 0.2f, 0.9f},
  }};
  for (std::uint32_t i = 0u; i < 3u; ++i) {
    scene.materials.emplace(
        c::MaterialId{i + 1u},
        make_diffuse_material("OverlapMat_" + std::to_string(i), colors[i],
                              shader_idx++));
    scene.geometries.emplace(
        c::GeometryId{i + 1u},
        make_grid_mesh(0.0f, 0.0f, 0.15f * static_cast<float>(i), 1.5f, 1.5f,
                       48u, 48u, c::MaterialId{i + 1u}, 0.22f));
    scene.instances.emplace(
        c::InstanceId{i + 1u},
        c::InstanceDesc{
            .geometry = c::GeometryId{i + 1u},
            .cycles_compat =
                c::CyclesInstanceCompatMeta{.object_index = i + 1u}});
  }
  attach_orthographic_camera(scene, 5.0f, 3.5f);
  return scene;
}

struct RenderOutcome {
  std::vector<float> pixels;
  b::detail::OocAccelCacheStats stats{};
  bool has_ooc{false};
};

[[nodiscard]] RenderOutcome run_render(
    Device &device, const c::SceneSnapshot &scene,
    b::LuisaPathScheduler scheduler,
    const b::LuisaOocAccelCacheOptions &ooc_opts, std::uint32_t size = 32u,
    std::uint32_t spp = 8u, std::uint32_t max_bounces = 2u,
    std::uint32_t diffuse_bounces = 1u) {
  b::LuisaPathTracerOptions opts{
      .next_event_estimation = true,
      .scheduler = scheduler,
      .wavefront_frame_capacity = 4096u,
      .ooc_accel_cache = ooc_opts};
  b::LuisaPathTracerBackend backend{Device{device.impl_shared()}, std::move(opts)};
  auto compilation = backend.compile_scene(scene);
  if (!compilation.ok()) {
    std::string msg = "compile_scene failed:";
    for (const auto &d : compilation.diagnostics) {
      msg += " " + d.message;
    }
    throw std::runtime_error{msg};
  }

  c::RenderSettings settings{
      .full_extent = {size, size},
      .seed = 42u,
      .pixel_filter = c::PixelFilter::box,
      .filter_width = 1.0f};
  settings.integrator.spectral_rendering = false;
  settings.integrator.spectral_mode = c::SpectralMode::none;
  settings.integrator.spectrum = {.kind = c::SpectrumKind::srgb};
  settings.integrator.caustics_method = c::CausticsMethod::none;
  settings.integrator.max_bounces = max_bounces;
  settings.integrator.diffuse_bounces = diffuse_bounces;
  settings.integrator.direct_light_sampling =
      c::DirectLightSampling::multiple_importance_sampling;
  settings.passes = {{.kind = c::PassKind::combined, .channels = 4u}};

  auto session = backend.create_session(*compilation.scene, settings);
  require(session != nullptr, "create_session failed");

  psycles::io::MemoryOutputSink sink;
  require(session->render_samples(
              {.first = 0u, .count = spp, .offset = 0u, .total = spp}, sink),
          "render_samples failed");

  const auto *img = sink.find(c::PassKind::combined);
  require(img != nullptr && img->pixels.size() == size * size * 4u,
          "combined image mismatch");

  RenderOutcome out;
  out.pixels = img->pixels;
  const auto *native =
      dynamic_cast<const b::detail::LuisaCompiledScene *>(compilation.scene.get());
  if (native != nullptr && native->data()->ooc_accel_cache != nullptr) {
    out.has_ooc = true;
    out.stats = native->data()->ooc_accel_cache->stats();
  }
  return out;
}

[[nodiscard]] double compute_rgb_rmse(const std::vector<float> &a,
                                      const std::vector<float> &b_px,
                                      double &out_max_abs,
                                      double &out_mean_lum) {
  require(a.size() == b_px.size() && (a.size() % 4u) == 0u,
          "pixel buffer size mismatch");
  double sq_sum = 0.0;
  double lum_sum = 0.0;
  out_max_abs = 0.0;
  const std::size_t n = a.size() / 4u;
  for (std::size_t i = 0u; i < n; ++i) {
    for (std::size_t c_idx = 0u; c_idx < 3u; ++c_idx) {
      const double va = a[i * 4u + c_idx];
      const double vb = b_px[i * 4u + c_idx];
      require(std::isfinite(va) && std::isfinite(vb),
              "non-finite rendered pixel");
      const double d = std::abs(va - vb);
      out_max_abs = std::max(out_max_abs, d);
      sq_sum += d * d;
      lum_sum += va;
    }
  }
  out_mean_lum = lum_sum / static_cast<double>(n * 3u);
  return std::sqrt(sq_sum / static_cast<double>(n * 3u));
}

void verify_parity(std::string_view label, const RenderOutcome &ref,
                   const RenderOutcome &got, bool is_cpu_embree) {
  double max_abs = 0.0;
  double mean_lum = 0.0;
  const double rmse = compute_rgb_rmse(ref.pixels, got.pixels, max_abs, mean_lum);
  std::size_t diff_pixels = 0u;
  const std::size_t n = ref.pixels.size() / 4u;
  for (std::size_t i = 0u; i < n; ++i) {
    bool differs = false;
    for (std::size_t c_idx = 0u; c_idx < 3u; ++c_idx) {
      if (std::abs(ref.pixels[i * 4u + c_idx] - got.pixels[i * 4u + c_idx]) >
          1e-3f) {
        differs = true;
      }
    }
    if (differs) {
      ++diff_pixels;
    }
  }
  const double max_abs_limit = is_cpu_embree ? 5e-2 : 5e-3;
  std::cout << "  [" << label << "] mean_lum=" << mean_lum
            << " rmse=" << rmse << " max_abs=" << max_abs
            << " diff_px(>1e-3)=" << diff_pixels << std::endl;
  require(mean_lum > 1e-3, std::string{label} + ": rendered image is near black");
  require(rmse < 1e-3 && max_abs < max_abs_limit,
          std::string{label} + ": parity failure (rmse=" +
              std::to_string(rmse) + ", max_abs=" + std::to_string(max_abs) +
              ")");
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::string_view backend_name{argc > 1 ? argv[1] : "fallback"};
    const bool is_cpu_embree =
        (backend_name == "fallback" || backend_name == "simd");
    Context context{argv[0]};
    Device device = context.create_device(backend_name);

    const auto cache_root =
        std::filesystem::temp_directory_path() /
        ("psycles_ooc_accel_test_" + std::string{backend_name});
    ScopedTempDir temp_dir{cache_root};
    const auto disk_dir = (cache_root / "archives").string();

    std::cout << "Running Psycles OOC Accel tests on backend: " << backend_name
              << '\n';

    const auto multi_scene = make_tiled_multi_mesh_scene();
    const auto ref_multi = run_render(
        device, multi_scene, b::LuisaPathScheduler::wavefront_staged, {});

    // Test 1: Bounded-VRAM disk streaming parity on wavefront-staged.
    {
      b::LuisaOocAccelCacheOptions opts{};
      opts.enabled = true;
      opts.gpu_budget_bytes = 350ull * 1024ull;
      opts.storage_mode = b::LuisaOocAccelStorageMode::disk;
      opts.disk_dir = disk_dir;
      opts.build_batch_size = 3u;
      opts.max_imports_per_step = 2u;
      opts.initial_resident_limit = 1u;
      opts.lru_pin_steps = 1u;
      opts.prefer_direct_storage = true;
      opts.report_stats = true;

      const auto ooc = run_render(
          device, multi_scene, b::LuisaPathScheduler::wavefront_staged, opts);
      require(ooc.has_ooc && ooc.stats.supported,
              "Test 1: AccelArchiveExt not active");
      std::cout << "  [Test 1 Disk Cold Stats] " << ooc.stats.stats_json()
                << '\n';
      require(ooc.stats.archive_exports == 10ull &&
                  ooc.stats.archive_cache_builds == 10ull &&
                  ooc.stats.archive_cache_hits == 0ull,
              "Test 1: expected cold builds + exports == 10");
      require(ooc.stats.blas_imports > 0ull && ooc.stats.evictions > 0ull,
              "Test 1: expected dynamic imports and evictions under tiny budget");
      verify_parity("Test 1 Disk Cold", ref_multi, ooc, is_cpu_embree);
    }

    // Test 2: Warm-start disk cache hits (0 BLAS builds, 10 cache hits).
    {
      b::LuisaOocAccelCacheOptions opts{};
      opts.enabled = true;
      opts.gpu_budget_bytes = 350ull * 1024ull;
      opts.storage_mode = b::LuisaOocAccelStorageMode::disk;
      opts.disk_dir = disk_dir;
      opts.max_imports_per_step = 2u;
      opts.initial_resident_limit = 0u;
      opts.lru_pin_steps = 1u;
      opts.prefer_direct_storage = true;
      opts.report_stats = true;

      const auto warm = run_render(
          device, multi_scene, b::LuisaPathScheduler::wavefront_staged, opts);
      std::cout << "  [Test 2 Disk Warm Stats] " << warm.stats.stats_json()
                << '\n';
      require(warm.stats.archive_cache_hits == 10ull &&
                  warm.stats.archive_cache_builds == 0ull,
              "Test 2: expected 10 disk archive cache hits with 0 builds");
      require(warm.stats.blas_imports > 0ull && warm.stats.evictions > 0ull,
              "Test 2: expected imports and evictions on warm start");
      verify_parity("Test 2 Disk Warm", ref_multi, warm, is_cpu_embree);
    }

    // Test 3: Memory archive backing + pinned staging + non-staged wavefront.
    {
      b::LuisaOocAccelCacheOptions opts{};
      opts.enabled = true;
      opts.gpu_budget_bytes = 350ull * 1024ull;
      opts.storage_mode = b::LuisaOocAccelStorageMode::memory;
      opts.use_pinned_staging = true;
      opts.prefer_direct_storage = false;
      opts.max_imports_per_step = 3u;
      opts.initial_resident_limit = 0u;
      opts.lru_pin_steps = 1u;

      const auto mem = run_render(
          device, multi_scene, b::LuisaPathScheduler::wavefront, opts);
      std::cout << "  [Test 3 Memory Wavefront Stats] "
                << mem.stats.stats_json() << '\n';
      require(mem.stats.blas_imports > 0ull && mem.stats.evictions > 0ull,
              "Test 3: expected imports and evictions on non-staged wavefront");
      verify_parity("Test 3 Memory Wavefront", ref_multi, mem, is_cpu_embree);
    }

    // Test 4: Off-screen shadow blocker in DirectLightQueue (aux miss service).
    {
      const auto shadow_scene = make_offscreen_shadow_blocker_scene();
      const auto ref_shadow = run_render(
          device, shadow_scene, b::LuisaPathScheduler::wavefront_staged, {},
          32u, 8u, 1u, 0u);
      b::LuisaOocAccelCacheOptions opts{};
      opts.enabled = true;
      opts.gpu_budget_bytes = 64ull * 1024ull * 1024ull;
      opts.storage_mode = b::LuisaOocAccelStorageMode::disk;
      opts.disk_dir = (cache_root / "shadow_archives").string();
      opts.initial_resident_limit = 0u;
      opts.max_imports_per_step = 1u;

      const auto ooc_shadow = run_render(
          device, shadow_scene, b::LuisaPathScheduler::wavefront_staged, opts,
          32u, 8u, 1u, 0u);
      std::cout << "  [Test 4 Offscreen Shadow Stats] "
                << ooc_shadow.stats.stats_json() << '\n';
      require(ooc_shadow.stats.aux_service_passes > 0ull,
              "Test 4: expected off-screen blocker to trigger DirectLightQueue "
              "aux_service_passes > 0");
      verify_parity("Test 4 Offscreen Shadow", ref_shadow, ooc_shadow,
                    is_cpu_embree);
    }

    // Test 5: Overlapping-AABB ping-pong thrash guard (no livelock, exact parity).
    {
      const auto overlap_scene = make_overlapping_aabb_scene();
      const auto ref_overlap = run_render(
          device, overlap_scene, b::LuisaPathScheduler::wavefront_staged, {});
      b::LuisaOocAccelCacheOptions opts{};
      opts.enabled = true;
      opts.gpu_budget_bytes = 250ull * 1024ull;
      opts.storage_mode = b::LuisaOocAccelStorageMode::memory;
      opts.max_imports_per_step = 1u;
      opts.initial_resident_limit = 0u;
      opts.lru_pin_steps = 2u;

      const auto thrash = run_render(
          device, overlap_scene, b::LuisaPathScheduler::wavefront_staged, opts);
      std::cout << "  [Test 5 Overlapping Thrash Guard Stats] "
                << thrash.stats.stats_json() << '\n';
      require(thrash.stats.thrash_guard_expansions > 0ull ||
                  thrash.stats.peak_resident_blas_bytes > opts.gpu_budget_bytes,
              "Test 5: expected co-residency / thrash guard expansion on overlapping AABBs");
      verify_parity("Test 5 Overlapping Thrash Guard", ref_overlap, thrash,
                    is_cpu_embree);
    }

    // Test 6: Megakernel eager warm-start from disk archives.
    {
      b::LuisaOocAccelCacheOptions opts{};
      opts.enabled = true;
      opts.gpu_budget_bytes = 350ull * 1024ull;
      opts.storage_mode = b::LuisaOocAccelStorageMode::disk;
      opts.disk_dir = disk_dir;
      opts.initial_resident_limit = 0u;

      const auto mega = run_render(
          device, multi_scene, b::LuisaPathScheduler::megakernel, opts);
      std::cout << "  [Test 6 Megakernel Warm Stats] "
                << mega.stats.stats_json() << '\n';
      require(mega.stats.archive_cache_hits == 10ull &&
                  mega.stats.archive_cache_builds == 0ull &&
                  mega.stats.blas_imports == 10ull,
              "Test 6: expected megakernel eager restore from warm disk cache");
      verify_parity("Test 6 Megakernel Warm", ref_multi, mega, is_cpu_embree);
    }

    std::cout << "ALL 6 OOC ACCEL TESTS PASSED on " << backend_name << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception &e) {
    std::cerr << "FAILED: " << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
