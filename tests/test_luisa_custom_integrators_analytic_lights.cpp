#include "custom_integrator_replay_fixture.h"

#include "../src/render/world/compiled_scene.h"
#include "../src/render/world/scene_data.h"

#include <psycles/platform/device_execution.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace b = psycles::render;
namespace bd = psycles::render::detail;
namespace c = psycles::scene;
using luisa::compute::Context;
using luisa::compute::Device;
using namespace psycles::test_support::custom_replay;

[[nodiscard]] psycles::Mat4f make_frame(
    psycles::Vec3f ax, psycles::Vec3f ay, psycles::Vec3f az, psycles::Vec3f pos) {
  psycles::Mat4f m{};
  m.elements = {
      ax.x, ax.y, ax.z, 0.0f,
      ay.x, ay.y, ay.z, 0.0f,
      az.x, az.y, az.z, 0.0f,
      pos.x, pos.y, pos.z, 1.0f};
  return m;
}

[[nodiscard]] psycles::Mat4f make_translated(psycles::Vec3f pos) {
  return make_frame({1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, pos);
}

[[nodiscard]] c::TriangleMeshDesc make_axis_quad_mesh(
    psycles::Vec3f p0, psycles::Vec3f p1, psycles::Vec3f p2, psycles::Vec3f p3,
    psycles::Vec3f normal, c::MaterialId mat_id) {
  c::TriangleMeshDesc mesh;
  mesh.positions = {p0, p1, p2, p3};
  mesh.normals = {c::MeshAttributeDomain::point, {normal, normal, normal, normal}};
  mesh.uv = {c::MeshAttributeDomain::corner,
             {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f},
              {0.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}}};
  mesh.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
  mesh.material_slots = {mat_id};
  mesh.triangle_material_slots = {0u, 0u};
  return mesh;
}

[[nodiscard]] RenderedPixels extract_and_audit(
    const psycles::io::MemoryOutputSink &sink, std::uint32_t expected_spp,
    std::string_view label, bool require_positive_mean = true) {
  const auto *combined = sink.find(c::PassKind::combined);
  const auto *counts = sink.find(c::PassKind::sample_count);
  require(combined != nullptr && counts != nullptr,
          std::string{label} + ": missing Combined or SampleCount pass");
  require(combined->channels == 4u && counts->channels == 1u &&
              combined->pixels.size() == 32u * 32u * 4u &&
              counts->pixels.size() == 32u * 32u,
          std::string{label} + ": buffer extent mismatch");
  RenderedPixels out;
  out.rgba = combined->pixels;
  out.counts = counts->pixels;
  double lum_sum = 0.0;
  for (std::size_t i = 0u; i < 32u * 32u; ++i) {
    require(out.counts[i] == static_cast<float>(expected_spp),
            std::string{label} + ": SampleCount mismatch");
    const float r = out.rgba[i * 4u + 0u];
    const float g = out.rgba[i * 4u + 1u];
    const float bl = out.rgba[i * 4u + 2u];
    const float a = out.rgba[i * 4u + 3u];
    require(std::isfinite(r) && std::isfinite(g) && std::isfinite(bl) && std::isfinite(a),
            std::string{label} + ": non-finite pixel");
    require(a >= 0.0f && a <= 1.0f + 1.0e-5f,
            std::string{label} + ": out-of-range alpha " + std::to_string(a));
    lum_sum += 0.2126 * std::max(0.0, static_cast<double>(r)) +
               0.7152 * std::max(0.0, static_cast<double>(g)) +
               0.0722 * std::max(0.0, static_cast<double>(bl));
  }
  out.mean_lum = lum_sum / (32.0 * 32.0);
  if (require_positive_mean) {
    require(out.mean_lum > 0.01,
            std::string{label} + ": unexpected dark image mean_lum=" +
                std::to_string(out.mean_lum));
  }
  return out;
}

[[nodiscard]] RenderedPixels render_scene_32(
    Device &device, const c::SceneSnapshot &scene, std::string_view plugin,
    std::uint32_t spp, std::uint32_t max_bounces, bool use_nrc = false,
    std::optional<std::uint32_t> nrc_mode_override = std::nullopt,
    bd::VolumeSceneMetadata *out_volume_meta = nullptr,
    std::string_view tag_prefix = "al",
    bool require_positive_mean = true) {
  const b::EngineConfig opts{
      .next_event_estimation = true,
      .scheduler = b::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 1024u,
      .virtual_texture_cache = {.enabled = false}};
  auto s = make_render_settings(plugin, max_bounces, use_nrc, false, 2u, 1u);
  s.integrator.integrator_config.mlt_bootstrap_samples = (spp <= 8u) ? 512u : 2048u;
  s.integrator.integrator_config.mlt_num_chains = (spp <= 8u) ? 64u : 128u;
  s.integrator.nee_ris_candidates = 1u;
  if (nrc_mode_override.has_value()) {
    const bool is_cpu = psycles::platform::execution_policy(device).is_scalar_cpu();
    auto &ncfg = s.integrator.integrator_config;
    ncfg.nrc_mode = *nrc_mode_override;
    if (*nrc_mode_override == 2u) {
      ncfg.nrc_train_batch_size = 256u;
      ncfg.nrc_warmup_steps = 0u;
      ncfg.nrc_train_steps_per_pass = 0u;
      ncfg.nrc_hash_table_log2 = 10u;
    } else {
      ncfg.nrc_train_batch_size = is_cpu ? 512u : 2048u;
      ncfg.nrc_warmup_steps = is_cpu ? 6u : 20u;
      ncfg.nrc_train_steps_per_pass = is_cpu ? 2u : 4u;
      ncfg.nrc_train_suffix_bounces = 4u;
      ncfg.nrc_hash_table_log2 = is_cpu ? 12u : 14u;
    }
  }
  b::Engine eng{Device{device.impl_shared()}, opts};
  const auto comp = eng.compile_scene(scene, s);
  const std::string label = std::string{tag_prefix} + "_" + std::string{plugin};
  require(comp.ok(), label + ": compile_scene failed");
  const auto *ds = dynamic_cast<const bd::DeviceScene *>(comp.scene.get());
  require(ds && ds->data(), label + ": missing DeviceScene");
  if (out_volume_meta != nullptr) {
    *out_volume_meta = ds->data()->volume_metadata;
  }
  auto sess = eng.create_session(*comp.scene, s);
  require(sess != nullptr, label + ": create_session failed");
  psycles::io::MemoryOutputSink sink;
  require(sess->render_samples({.first = 0u, .count = spp, .offset = 0u, .total = spp}, sink),
          label + ": render_samples failed");
  return extract_and_audit(sink, spp, label, require_positive_mean);
}

[[nodiscard]] std::array<double, 4u> mean_rgba_rect(
    const RenderedPixels &px, std::uint32_t x0, std::uint32_t x1_excl,
    std::uint32_t y0, std::uint32_t y1_excl) noexcept {
  std::array<double, 4u> sum{0.0, 0.0, 0.0, 0.0};
  std::uint32_t cnt = 0u;
  for (std::uint32_t y = y0; y < y1_excl; ++y) {
    for (std::uint32_t x = x0; x < x1_excl; ++x) {
      const std::size_t idx = (static_cast<std::size_t>(y) * 32u + x) * 4u;
      for (std::size_t ch = 0u; ch < 4u; ++ch) {
        sum[ch] += static_cast<double>(px.rgba[idx + ch]);
      }
      ++cnt;
    }
  }
  const double inv = cnt > 0u ? 1.0 / static_cast<double>(cnt) : 0.0;
  return {sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv};
}

[[nodiscard]] double mean_lum_rect(const RenderedPixels &px, std::uint32_t x0,
                                   std::uint32_t x1_excl, std::uint32_t y0,
                                   std::uint32_t y1_excl) noexcept {
  const auto rgba = mean_rgba_rect(px, x0, x1_excl, y0, y1_excl);
  return 0.2126 * std::max(0.0, rgba[0]) +
         0.7152 * std::max(0.0, rgba[1]) +
         0.0722 * std::max(0.0, rgba[2]);
}

[[nodiscard]] float max_rgb_rect(const RenderedPixels &px, std::uint32_t x0,
                                 std::uint32_t x1_excl, std::uint32_t y0,
                                 std::uint32_t y1_excl) noexcept {
  float mx = 0.0f;
  for (std::uint32_t y = y0; y < y1_excl; ++y) {
    for (std::uint32_t x = x0; x < x1_excl; ++x) {
      const std::size_t idx = (static_cast<std::size_t>(y) * 32u + x) * 4u;
      mx = std::max({mx, std::abs(px.rgba[idx + 0u]),
                     std::abs(px.rgba[idx + 1u]),
                     std::abs(px.rgba[idx + 2u])});
    }
  }
  return mx;
}

void add_black_world(c::SceneSnapshot &s) {
  s.materials.emplace(
      c::MaterialId{100u},
      c::MaterialDesc{.name = "BlackBg",
                      .shader = make_solid_background_shader({0.0f, 0.0f, 0.0f}, 0.0f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  s.world_shader = c::MaterialId{100u};
  s.world_sampling = c::WorldSampling::none;
}

struct IntegratorSpec {
  const char *plugin;
  const char *tag;
  bool use_nrc;
  std::optional<std::uint32_t> nrc_mode;
  std::uint32_t spp;
  std::uint32_t max_bounces;
  double rel_tol;
};

// Test 1: Finite-cone Spot light + smooth blend + strict outside-cone zero-bleed
void test_spot_cone_and_outside_zero_bleed(Device &device) {
  std::cout << "[Test 1] Analytic Spot light (cone illumination + dark outer ROI)...\n";
  c::SceneSnapshot s;
  add_black_world(s);
  s.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "Slab",
                      .shader = make_solid_diffuse_shader({0.75f, 0.72f, 0.68f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  s.geometries.emplace(
      c::GeometryId{1u},
      make_uv_grid_mesh(0.0f, 0.0f, 0.0f, 2.8f, 2.8f, 4u, 4u, c::MaterialId{1u}));
  s.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});

  c::LightDesc spot;
  spot.name = "SpotCone";
  spot.type = c::LightType::spot;
  spot.transform = make_translated({0.0f, 0.0f, 2.2f});
  spot.color = {1.0f, 0.90f, 0.75f};
  spot.power = 80.0f;
  spot.size = 0.12f;
  spot.is_sphere = true;
  spot.spot_angle = 0.62f;
  spot.spot_smooth = 0.20f;
  spot.use_mis = true;
  c::ensure_source_metadata(spot).shader_index = 10u;
  c::ensure_source_metadata(spot).object_index = 1u;
  s.lights.emplace(c::LightId{1u}, spot);

  s.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::perspective,
                    .transform = make_translated({0.0f, 0.0f, 3.6f}),
                    .field_of_view = 1.05f,
                    .horizontal_field_of_view = 1.05f,
                    .sensor_fit = c::CameraSensorFit::vertical});
  s.active_camera = c::CameraId{1u};

  const auto pt_ref = render_scene_32(
      device, s, "path", 64u, 2u, false, std::nullopt, nullptr, "spot", false);
  const double pt_center = mean_lum_rect(pt_ref, 13u, 19u, 13u, 19u);
  const float pt_outer_max = std::max(max_rgb_rect(pt_ref, 2u, 6u, 2u, 6u),
                                      max_rgb_rect(pt_ref, 26u, 30u, 26u, 30u));
  std::cout << "  [PT spot] center_lum=" << pt_center << " outer_max=" << pt_outer_max << '\n';
  require(pt_center > 0.18 && pt_outer_max <= 1.0e-4f,
          "PT reference spot cone/outside-cone setup failed");

  const std::array<IntegratorSpec, 9u> specs{{
      {"direct_lighting", "direct_lighting", false, std::nullopt, 32u, 0u, 0.12},
      {"bdpt", "bdpt", false, std::nullopt, 32u, 2u, 0.15},
      {"pssmlt", "pssmlt", false, std::nullopt, 64u, 2u, 0.22},
      {"mmlt", "mmlt", false, std::nullopt, 64u, 2u, 0.22},
      {"veach_mlt", "veach_mlt", false, std::nullopt, 64u, 2u, 0.22},
      {"gdpt", "gdpt", false, std::nullopt, 32u, 2u, 0.16},
      {"restir_pt", "restir_pt", false, std::nullopt, 32u, 2u, 0.15},
      {"nrc", "nrc_frozen", false, 2u, 32u, 2u, 0.15},
      {"path", "path_cached_nrc", true, 2u, 32u, 2u, 0.15},
  }};
  for (const auto &sp : specs) {
    const auto px = render_scene_32(
        device, s, sp.plugin, sp.spp, sp.max_bounces, sp.use_nrc, sp.nrc_mode,
        nullptr, "spot", false);
    const double center_lum = mean_lum_rect(px, 13u, 19u, 13u, 19u);
    const double outer_lum = 0.5 * (mean_lum_rect(px, 2u, 6u, 2u, 6u) +
                                    mean_lum_rect(px, 26u, 30u, 26u, 30u));
    const float outer_max = std::max(max_rgb_rect(px, 2u, 6u, 2u, 6u),
                                     max_rgb_rect(px, 26u, 30u, 26u, 30u));
    const double rel = std::abs(center_lum - pt_center) / pt_center;
    std::cout << "  [spot " << sp.tag << "] center_lum=" << center_lum
              << " rel=" << rel << " outer_lum=" << outer_lum
              << " outer_max=" << outer_max << '\n';
    require(rel <= sp.rel_tol,
            std::string{sp.tag} + ": spot center lum mismatch (rel=" + std::to_string(rel) + ")");
    const float outer_limit = (std::string_view{sp.plugin} == "gdpt") ? 0.05f : 1.0e-3f;
    require(outer_lum <= 0.008 && outer_max <= outer_limit,
            std::string{sp.tag} + ": outside-cone spot bleeding detected (outer_max=" +
                std::to_string(outer_max) + ")");
  }
}

// Test 2: Analytic Cylinder light camera pass-through + direct/indirect wall illumination
void test_cylinder_light_camera_and_indirect_all_integrators(Device &device) {
  std::cout << "[Test 2] Analytic Cylinder light (camera pass-through + wall bounce)...\n";
  c::SceneSnapshot s;
  add_black_world(s);
  s.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "Wall",
                      .shader = make_solid_diffuse_shader({0.65f, 0.65f, 0.65f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  s.geometries.emplace(
      c::GeometryId{1u},
      make_uv_grid_mesh(0.0f, 0.0f, -0.8f, 2.8f, 2.8f, 4u, 4u, c::MaterialId{1u}));
  s.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});

  c::LightDesc cyl;
  cyl.name = "NeonTube";
  cyl.type = c::LightType::cylinder;
  cyl.transform = make_translated({0.0f, 0.0f, 1.0f});
  cyl.color = {1.0f, 0.80f, 0.45f};
  cyl.power = 60.0f;
  cyl.size = 1.6f;
  cyl.size_y = 0.14f;
  cyl.opaque_to_camera = false;
  cyl.use_mis = true;
  c::ensure_source_metadata(cyl).shader_index = 10u;
  c::ensure_source_metadata(cyl).object_index = 1u;
  s.lights.emplace(c::LightId{1u}, cyl);

  s.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::perspective,
                    .transform = make_translated({0.0f, 0.0f, 3.2f}),
                    .field_of_view = 0.95f,
                    .horizontal_field_of_view = 0.95f,
                    .sensor_fit = c::CameraSensorFit::vertical});
  s.active_camera = c::CameraId{1u};

  const auto pt_ref = render_scene_32(device, s, "path", 64u, 2u, false, std::nullopt, nullptr, "cyl");
  const double pt_strip = mean_lum_rect(pt_ref, 10u, 22u, 15u, 17u);
  const double pt_wall = 0.5 * (mean_lum_rect(pt_ref, 10u, 22u, 5u, 9u) +
                                mean_lum_rect(pt_ref, 10u, 22u, 23u, 27u));
  std::cout << "  [PT cyl] strip_lum=" << pt_strip << " wall_lum=" << pt_wall << '\n';
  require(pt_wall > 0.05 && pt_strip > pt_wall + 0.25,
          "PT cylinder test must show bright camera tube + illuminated wall");

  const std::array<IntegratorSpec, 9u> specs{{
      {"direct_lighting", "direct_lighting", false, std::nullopt, 32u, 0u, 0.12},
      {"bdpt", "bdpt", false, std::nullopt, 32u, 2u, 0.16},
      {"pssmlt", "pssmlt", false, std::nullopt, 64u, 2u, 0.24},
      {"mmlt", "mmlt", false, std::nullopt, 64u, 2u, 0.24},
      {"veach_mlt", "veach_mlt", false, std::nullopt, 64u, 2u, 0.24},
      {"gdpt", "gdpt", false, std::nullopt, 32u, 2u, 0.16},
      {"restir_pt", "restir_pt", false, std::nullopt, 32u, 2u, 0.16},
      {"nrc", "nrc_frozen", false, 2u, 32u, 2u, 0.16},
      {"path", "path_cached_nrc", true, 2u, 32u, 2u, 0.16},
  }};
  for (const auto &sp : specs) {
    const auto px = render_scene_32(
        device, s, sp.plugin, sp.spp, sp.max_bounces, sp.use_nrc, sp.nrc_mode, nullptr, "cyl");
    const double strip_lum = mean_lum_rect(px, 10u, 22u, 15u, 17u);
    const double wall_lum = 0.5 * (mean_lum_rect(px, 10u, 22u, 5u, 9u) +
                                   mean_lum_rect(px, 10u, 22u, 23u, 27u));
    const double rel_strip = std::abs(strip_lum - pt_strip) / pt_strip;
    const double rel_wall = std::abs(wall_lum - pt_wall) / pt_wall;
    std::cout << "  [cyl " << sp.tag << "] strip=" << strip_lum << " (rel=" << rel_strip
              << ") wall=" << wall_lum << " (rel=" << rel_wall << ")\n";
    require(rel_strip <= sp.rel_tol && rel_wall <= sp.rel_tol,
            std::string{sp.tag} + ": cylinder strip/wall mismatch");
  }
}

// Test 3: Analytic Area light with ellipse + spread + two_sided
void test_area_ellipse_spread_twosided(Device &device) {
  std::cout << "[Test 3] Analytic Area light (ellipse + spread + two_sided)...\n";
  c::SceneSnapshot s;
  add_black_world(s);
  s.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "FloorCeiling",
                      .shader = make_solid_diffuse_shader({0.78f, 0.78f, 0.78f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  s.geometries.emplace(
      c::GeometryId{1u},
      make_axis_quad_mesh({-2.5f, -2.0f, -1.1f}, {2.5f, -2.0f, -1.1f},
                          {2.5f, 2.0f, -1.1f}, {-2.5f, 2.0f, -1.1f},
                          {0.0f, 0.0f, 1.0f}, c::MaterialId{1u}));
  s.geometries.emplace(
      c::GeometryId{2u},
      make_axis_quad_mesh({-2.5f, 2.0f, 1.1f}, {2.5f, 2.0f, 1.1f},
                          {2.5f, -2.0f, 1.1f}, {-2.5f, -2.0f, 1.1f},
                          {0.0f, 0.0f, -1.0f}, c::MaterialId{1u}));
  s.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});
  s.instances.emplace(
      c::InstanceId{2u},
      c::InstanceDesc{.geometry = c::GeometryId{2u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 1u}});

  c::LightDesc area;
  area.name = "SpreadDiskPanel";
  area.type = c::LightType::area;
  area.transform = make_frame(
      {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, -1.0f},
      {0.0f, 0.0f, 0.0f});
  area.size = 1.2f;
  area.size_y = 0.85f;
  area.ellipse = true;
  area.spread = 0.85f;
  area.two_sided = true;
  area.color = {1.0f, 0.92f, 0.82f};
  area.power = 28.0f;
  area.opaque_to_camera = false;
  area.use_mis = true;
  c::ensure_source_metadata(area).shader_index = 10u;
  c::ensure_source_metadata(area).object_index = 2u;
  s.lights.emplace(c::LightId{1u}, area);

  s.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::perspective,
                    .transform = make_frame(
                        {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, -1.0f, 0.0f},
                        {0.0f, -4.2f, 0.0f}),
                    .field_of_view = 0.95f,
                    .horizontal_field_of_view = 0.95f,
                    .sensor_fit = c::CameraSensorFit::vertical});
  s.active_camera = c::CameraId{1u};

  const auto pt_ref = render_scene_32(device, s, "path", 64u, 2u, false, std::nullopt, nullptr, "area");
  const double pt_a = mean_lum_rect(pt_ref, 10u, 22u, 4u, 10u);
  const double pt_b = mean_lum_rect(pt_ref, 10u, 22u, 22u, 28u);
  std::cout << "  [PT area] roiA=" << pt_a << " roiB=" << pt_b << '\n';
  require(pt_a > 0.12 && pt_b > 0.12,
          "PT two-sided spread ellipse area must illuminate both floor and ceiling");

  const auto pt_d0 = render_scene_32(device, s, "path", 64u, 0u, false, std::nullopt, nullptr, "area_d0");
  const double pt_d0_a = mean_lum_rect(pt_d0, 10u, 22u, 4u, 10u);
  const double pt_d0_b = mean_lum_rect(pt_d0, 10u, 22u, 22u, 28u);
  std::cout << "  [PT area d0] roiA=" << pt_d0_a << " roiB=" << pt_d0_b << '\n';
  require(pt_d0_a > 0.12 && pt_d0_b > 0.12 && pt_a > pt_d0_a && pt_b > pt_d0_b,
          "PT two-sided spread ellipse direct/GI reference check failed");

  const std::array<IntegratorSpec, 9u> specs{{
      {"direct_lighting", "direct_lighting", false, std::nullopt, 32u, 0u, 0.08},
      {"bdpt", "bdpt", false, std::nullopt, 32u, 2u, 0.16},
      {"pssmlt", "pssmlt", false, std::nullopt, 64u, 2u, 0.24},
      {"mmlt", "mmlt", false, std::nullopt, 64u, 2u, 0.24},
      {"veach_mlt", "veach_mlt", false, std::nullopt, 64u, 2u, 0.24},
      {"gdpt", "gdpt", false, std::nullopt, 32u, 2u, 0.16},
      {"restir_pt", "restir_pt", false, std::nullopt, 32u, 2u, 0.16},
      {"nrc", "nrc_frozen", false, 2u, 32u, 2u, 0.16},
      {"path", "path_cached_nrc", true, 2u, 32u, 2u, 0.16},
  }};
  for (const auto &sp : specs) {
    const auto px = render_scene_32(
        device, s, sp.plugin, sp.spp, sp.max_bounces, sp.use_nrc, sp.nrc_mode, nullptr, "area");
    const double lum_a = mean_lum_rect(px, 10u, 22u, 4u, 10u);
    const double lum_b = mean_lum_rect(px, 10u, 22u, 22u, 28u);
    const double ref_a = (sp.max_bounces == 0u) ? pt_d0_a : pt_a;
    const double ref_b = (sp.max_bounces == 0u) ? pt_d0_b : pt_b;
    const double rel_a = std::abs(lum_a - ref_a) / ref_a;
    const double rel_b = std::abs(lum_b - ref_b) / ref_b;
    std::cout << "  [area " << sp.tag << "] roiA=" << lum_a << " (rel=" << rel_a
              << ") roiB=" << lum_b << " (rel=" << rel_b << ")\n";
    require(rel_a <= sp.rel_tol && rel_b <= sp.rel_tol,
            std::string{sp.tag} + ": two-sided ellipse spread mismatch");
  }
}

// Test 4: Finite-radius spherical Point light (additive pass-through vs opaque_to_camera)
void test_point_sphere_additive_vs_opaque_camera(Device &device) {
  std::cout << "[Test 4] Spherical Point light (opaque_to_camera=false vs true)...\n";
  auto build_scene = [](bool opaque_camera) {
    c::SceneSnapshot s;
    s.materials.emplace(
        c::MaterialId{100u},
        c::MaterialDesc{.name = "BlackBg",
                        .shader = make_solid_background_shader({0.0f, 0.0f, 0.0f}, 0.0f),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
    s.world_shader = c::MaterialId{100u};
    s.world_sampling = c::WorldSampling::none;

    s.materials.emplace(
        c::MaterialId{1u},
        c::MaterialDesc{.name = "BlueWall",
                        .shader = make_solid_diffuse_shader({0.02f, 0.25f, 0.95f}),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
    s.geometries.emplace(
        c::GeometryId{1u},
        make_uv_grid_mesh(0.0f, 0.0f, -1.0f, 3.0f, 3.0f, 4u, 4u, c::MaterialId{1u}));
    s.instances.emplace(
        c::InstanceId{1u},
        c::InstanceDesc{.geometry = c::GeometryId{1u},
                        .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});

    c::LightDesc sun;
    sun.name = "BlueSun";
    sun.type = c::LightType::distant;
    sun.transform = make_translated({0.0f, 0.0f, 5.0f});
    sun.color = {0.2f, 0.6f, 1.0f};
    sun.power = 2.8f;
    sun.angle = 0.08f;
    sun.use_mis = true;
    c::ensure_source_metadata(sun).shader_index = 10u;
    c::ensure_source_metadata(sun).object_index = 1u;
    s.lights.emplace(c::LightId{1u}, sun);

    c::LightDesc pt_sph;
    pt_sph.name = "RedSpherePoint";
    pt_sph.type = c::LightType::point;
    pt_sph.transform = make_translated({0.0f, 0.0f, 1.0f});
    pt_sph.color = {1.0f, 0.15f, 0.0f};
    pt_sph.power = 8.0f;
    pt_sph.size = 0.55f;
    pt_sph.is_sphere = true;
    pt_sph.opaque_to_camera = opaque_camera;
    pt_sph.use_mis = true;
    c::ensure_source_metadata(pt_sph).shader_index = 11u;
    c::ensure_source_metadata(pt_sph).object_index = 2u;
    s.lights.emplace(c::LightId{2u}, pt_sph);

    s.cameras.emplace(
        c::CameraId{1u},
        c::CameraDesc{.projection = c::CameraProjection::perspective,
                      .transform = make_translated({0.0f, 0.0f, 3.2f}),
                      .field_of_view = 0.95f,
                      .horizontal_field_of_view = 0.95f,
                      .sensor_fit = c::CameraSensorFit::vertical});
    s.active_camera = c::CameraId{1u};
    return s;
  };

  for (const bool opaque : {false, true}) {
    const auto scene = build_scene(opaque);
    const std::string tag = opaque ? "pt_opaq" : "pt_add";
    const auto pt_ref = render_scene_32(device, scene, "path", 64u, 2u, false, std::nullopt, nullptr, tag);
    const auto pt_c = mean_rgba_rect(pt_ref, 14u, 18u, 14u, 18u);
    std::cout << "  [PT " << tag << "] center=(" << pt_c[0] << "," << pt_c[1] << "," << pt_c[2] << ")\n";
    require(pt_c[0] > 0.30, "PT red sphere point center too dim");
    if (opaque) {
      require(pt_c[2] <= 1.0e-4, "PT opaque sphere must block blue backdrop");
    } else {
      require(pt_c[2] > 0.20, "PT additive sphere must transmit blue backdrop");
    }

    const std::array<IntegratorSpec, 9u> specs{{
        {"direct_lighting", "direct_lighting", false, std::nullopt, 32u, 0u, 0.14},
        {"bdpt", "bdpt", false, std::nullopt, 32u, 2u, 0.16},
        {"pssmlt", "pssmlt", false, std::nullopt, 64u, 2u, 0.24},
        {"mmlt", "mmlt", false, std::nullopt, 64u, 2u, 0.24},
        {"veach_mlt", "veach_mlt", false, std::nullopt, 64u, 2u, 0.24},
        {"gdpt", "gdpt", false, std::nullopt, 32u, 2u, 0.18},
        {"restir_pt", "restir_pt", false, std::nullopt, 32u, 2u, 0.16},
        {"nrc", "nrc_frozen", false, 2u, 32u, 2u, 0.16},
        {"path", "path_cached_nrc", true, 2u, 32u, 2u, 0.16},
    }};
    for (const auto &sp : specs) {
      const auto px = render_scene_32(
          device, scene, sp.plugin, sp.spp, sp.max_bounces, sp.use_nrc, sp.nrc_mode, nullptr, tag);
      const auto cc = mean_rgba_rect(px, 14u, 18u, 14u, 18u);
      const double rel_r = std::abs(cc[0] - pt_c[0]) / pt_c[0];
      std::cout << "  [" << tag << " " << sp.tag << "] rgb=(" << cc[0] << "," << cc[1] << "," << cc[2]
                << ") rel_r=" << rel_r << '\n';
      require(rel_r <= sp.rel_tol,
              std::string{sp.tag} + ": sphere point red channel mismatch");
      if (opaque) {
        const float blue_limit = (std::string_view{sp.plugin} == "gdpt") ? 0.04f : 1.0e-3f;
        require(cc[2] <= blue_limit,
                std::string{sp.tag} + ": opaque sphere point failed to occlude blue wall (" +
                    std::to_string(cc[2]) + ")");
      } else {
        const double rel_b = std::abs(cc[2] - pt_c[2]) / pt_c[2];
        require(rel_b <= sp.rel_tol,
                std::string{sp.tag} + ": additive sphere point blue backdrop mismatch (rel=" +
                    std::to_string(rel_b) + ")");
      }
    }
  }
}

// Test 5: Off-origin non-volume SceneBounds + finite-angle Distant + Spot + online NRC
void test_off_origin_nonvolume_scene_bounds_and_online_nrc(Device &device) {
  std::cout << "[Test 5] Off-origin (85,-60,30) non-volume SceneBounds + Distant + Spot + online NRC...\n";
  const psycles::Vec3f off{85.0f, -60.0f, 30.0f};
  c::SceneSnapshot s;
  add_black_world(s);
  s.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "OffWall",
                      .shader = make_solid_diffuse_shader({0.72f, 0.72f, 0.72f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  s.geometries.emplace(
      c::GeometryId{1u},
      make_uv_grid_mesh(off.x, off.y, off.z, 2.5f, 2.5f, 4u, 4u, c::MaterialId{1u}));
  s.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});

  c::LightDesc dist;
  dist.name = "OffOriginSun";
  dist.type = c::LightType::distant;
  dist.transform = make_frame(
      {1.0f, 0.0f, 0.0f}, {0.0f, 0.98f, 0.199f}, {0.0f, -0.199f, 0.98f},
      {off.x, off.y, off.z + 5.0f});
  dist.color = {0.75f, 0.85f, 1.0f};
  dist.power = 2.6f;
  dist.angle = 0.18f;
  dist.use_mis = true;
  c::ensure_source_metadata(dist).shader_index = 10u;
  c::ensure_source_metadata(dist).object_index = 1u;
  s.lights.emplace(c::LightId{1u}, dist);

  c::LightDesc spot;
  spot.name = "OffOriginSpot";
  spot.type = c::LightType::spot;
  spot.transform = make_translated({off.x, off.y, off.z + 2.0f});
  spot.color = {1.0f, 0.75f, 0.45f};
  spot.power = 64.0f;
  spot.size = 0.10f;
  spot.is_sphere = true;
  spot.spot_angle = 0.72f;
  spot.spot_smooth = 0.20f;
  spot.use_mis = true;
  c::ensure_source_metadata(spot).shader_index = 11u;
  c::ensure_source_metadata(spot).object_index = 2u;
  s.lights.emplace(c::LightId{2u}, spot);

  s.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::perspective,
                    .transform = make_translated({off.x, off.y, off.z + 3.6f}),
                    .field_of_view = 1.0f,
                    .horizontal_field_of_view = 1.0f,
                    .sensor_fit = c::CameraSensorFit::vertical});
  s.active_camera = c::CameraId{1u};

  bd::VolumeSceneMetadata vm{};
  const auto pt_ref = render_scene_32(
      device, s, "path", 64u, 2u, false, std::nullopt, &vm, "offorg");
  require(vm.objects.empty() && vm.scene_bounds.valid,
          "expected empty volume objects and valid non-volume scene_bounds");
  const auto &sb = vm.scene_bounds;
  require(sb.minimum.x <= off.x - 2.0f && sb.maximum.x >= off.x + 2.0f &&
              sb.minimum.y <= off.y - 2.0f && sb.maximum.y >= off.y + 2.0f &&
              sb.minimum.z <= off.z + 0.01f && sb.maximum.z >= off.z + 3.0f,
          "scene_bounds did not capture off-origin scene");

  const double pt_center = mean_lum_rect(pt_ref, 12u, 20u, 12u, 20u);
  const double pt_outer = mean_lum_rect(pt_ref, 2u, 8u, 2u, 8u);
  std::cout << "  [PT offorg] center=" << pt_center << " outer=" << pt_outer << '\n';
  require(pt_outer > 0.15 && pt_center > pt_outer + 0.15,
          "PT off-origin scene must show distant background + spot center");

  const std::array<IntegratorSpec, 10u> specs{{
      {"direct_lighting", "direct_lighting", false, std::nullopt, 32u, 0u, 0.14},
      {"bdpt", "bdpt", false, std::nullopt, 32u, 2u, 0.18},
      {"pssmlt", "pssmlt", false, std::nullopt, 64u, 2u, 0.24},
      {"mmlt", "mmlt", false, std::nullopt, 64u, 2u, 0.24},
      {"veach_mlt", "veach_mlt", false, std::nullopt, 64u, 2u, 0.24},
      {"gdpt", "gdpt", false, std::nullopt, 32u, 2u, 0.16},
      {"restir_pt", "restir_pt", false, std::nullopt, 32u, 2u, 0.16},
      {"nrc", "nrc_frozen", false, 2u, 32u, 2u, 0.16},
      {"nrc", "nrc_online", false, 0u, 32u, 2u, 0.24},
      {"path", "path_cached_nrc", true, 2u, 32u, 2u, 0.16},
  }};
  for (const auto &sp : specs) {
    const auto px = render_scene_32(
        device, s, sp.plugin, sp.spp, sp.max_bounces, sp.use_nrc, sp.nrc_mode, nullptr, "offorg");
    const double center = mean_lum_rect(px, 12u, 20u, 12u, 20u);
    const double outer = mean_lum_rect(px, 2u, 8u, 2u, 8u);
    const double rel_c = std::abs(center - pt_center) / pt_center;
    const double rel_o = std::abs(outer - pt_outer) / pt_outer;
    std::cout << "  [offorg " << sp.tag << "] center=" << center << " (rel=" << rel_c
              << ") outer=" << outer << " (rel=" << rel_o << ")\n";
    require(rel_c <= sp.rel_tol && rel_o <= sp.rel_tol,
            std::string{sp.tag} + ": off-origin SceneBounds mismatch");
  }
}

} // namespace

int main(int argc, char **argv) try {
  const std::string_view backend{argc > 1 ? argv[1] : "fallback"};
  Context context{argv[0]};
  auto device = context.create_device(backend);

  std::cout << std::unitbuf << "Running test_luisa_custom_integrators_analytic_lights on "
            << backend << "...\n";
  test_spot_cone_and_outside_zero_bleed(device);
  test_cylinder_light_camera_and_indirect_all_integrators(device);
  test_area_ellipse_spread_twosided(device);
  test_point_sphere_additive_vs_opaque_camera(device);
  test_off_origin_nonvolume_scene_bounds_and_online_nrc(device);
  std::cout << "ALL CUSTOM INTEGRATOR ANALYTIC LIGHT TESTS PASSED on " << backend << '\n';
  return EXIT_SUCCESS;
} catch (const std::exception &e) {
  std::cerr << "FAILED: " << e.what() << '\n';
  return EXIT_FAILURE;
}
