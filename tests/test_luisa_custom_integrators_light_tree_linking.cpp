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
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace b = psycles::render;
namespace bd = psycles::render::detail;
namespace c = psycles::scene;
namespace nc = psycles::compiler::node_type;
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

[[nodiscard]] c::ShaderGraph make_solid_glossy_shader(psycles::Vec3f color, float roughness) {
  c::ShaderGraph graph;
  const auto bsdf = graph.add_node(nc::glossy_bsdf, "Glossy");
  require(graph.set_input(bsdf, "Color", c::SocketValue::color(color)) &&
              graph.set_input(bsdf, "Roughness", c::SocketValue::floating(roughness)),
          "failed to configure solid glossy shader");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph make_solid_emission_shader(psycles::Vec3f color, float strength) {
  c::ShaderGraph graph;
  const auto em = graph.add_node(nc::emission, "Emit");
  require(graph.set_input(em, "Color", c::SocketValue::color(color)) &&
              graph.set_input(em, "Strength", c::SocketValue::floating(strength)),
          "failed to configure solid emission shader");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{em, "Closure"});
  return graph;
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
    std::uint32_t spp, std::uint32_t max_bounces, bool use_light_tree = false,
    bool use_nrc = false, std::optional<std::uint32_t> nrc_mode_override = std::nullopt,
    const std::function<void(const bd::SceneData &)> &inspect_scene = {},
    std::string_view tag_prefix = "lt", bool require_positive_mean = true,
    std::optional<std::uint32_t> gdpt_mode_override = std::nullopt) {
  const b::EngineConfig opts{
      .next_event_estimation = true,
      .scheduler = b::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 1024u,
      .virtual_texture_cache = {.enabled = false}};
  auto s = make_render_settings(plugin, max_bounces, use_nrc, false, 2u, 1u);
  s.integrator.use_light_tree = use_light_tree;
  const bool large_mlt = (plugin == "pssmlt" || plugin == "mmlt");
  s.integrator.integrator_config.mlt_bootstrap_samples =
      (spp <= 8u) ? 512u : (large_mlt ? 16384u : 2048u);
  s.integrator.integrator_config.mlt_num_chains =
      (spp <= 8u) ? 64u : (large_mlt ? 512u : 128u);
  s.integrator.nee_ris_candidates = 1u;
  if (gdpt_mode_override.has_value()) {
    s.integrator.integrator_config.gdpt_reconstruct_mode = *gdpt_mode_override;
  }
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
  if (inspect_scene) {
    inspect_scene(*ds->data());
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

void add_black_world(c::SceneSnapshot &s, std::uint32_t &shader_idx, std::uint32_t &obj_idx) {
  s.materials.emplace(
      c::MaterialId{100u},
      c::MaterialDesc{.name = "BlackBg",
                      .shader = make_solid_background_shader({0.0f, 0.0f, 0.0f}, 0.0f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
  s.world_shader = c::MaterialId{100u};
  s.world_sampling = c::WorldSampling::none;
  c::ensure_source_metadata(s).background_object_index = obj_idx++;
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

constexpr std::array<IntegratorSpec, 9u> kAllCustomSpecs{{
    {"direct_lighting", "direct_lighting", false, std::nullopt, 32u, 0u, 0.14},
    {"bdpt", "bdpt", false, std::nullopt, 32u, 2u, 0.16},
    {"pssmlt", "pssmlt", false, std::nullopt, 128u, 2u, 0.22},
    {"mmlt", "mmlt", false, std::nullopt, 128u, 2u, 0.22},
    {"veach_mlt", "veach_mlt", false, std::nullopt, 64u, 2u, 0.24},
    {"gdpt", "gdpt", false, std::nullopt, 32u, 2u, 0.18},
    {"restir_pt", "restir_pt", false, std::nullopt, 32u, 2u, 0.16},
    {"nrc", "nrc_frozen", false, 2u, 32u, 2u, 0.16},
    {"path", "path_cached_nrc", true, 2u, 32u, 2u, 0.18},
}};

// Test 1: LightTree multi-emitter MIS parity (area + emissive tri + sphere point + dim decoys)
void test_light_tree_multi_emitter_mis_parity(Device &device) {
  std::cout << "[Test 1] LightTree multi-emitter importance sampling & MIS parity...\n";
  c::SceneSnapshot s;
  std::uint32_t shader_idx = 0u;
  std::uint32_t obj_idx = 0u;
  add_black_world(s, shader_idx, obj_idx);

  s.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "Receiver",
                      .shader = make_solid_diffuse_shader({0.78f, 0.78f, 0.78f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
  s.materials.emplace(
      c::MaterialId{2u},
      c::MaterialDesc{.name = "CoolTriEmit",
                      .shader = make_solid_emission_shader({0.15f, 0.55f, 1.0f}, 14.0f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});

  s.geometries.emplace(
      c::GeometryId{1u},
      make_uv_grid_mesh(0.0f, 0.0f, 0.0f, 2.2f, 2.2f, 4u, 4u, c::MaterialId{1u}));
  s.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++}});

  s.geometries.emplace(
      c::GeometryId{2u},
      make_uv_grid_mesh(0.85f, 0.0f, 1.5f, 0.35f, 0.35f, 2u, 2u,
                        c::MaterialId{2u}, 0.0f, true));
  s.instances.emplace(
      c::InstanceId{2u},
      c::InstanceDesc{
          .geometry = c::GeometryId{2u},
          .visibility_mask = c::all_ray_visibility & ~c::visibility_bit(c::RayVisibility::camera),
          .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++}});

  c::LightDesc warm_area;
  warm_area.name = "WarmArea";
  warm_area.type = c::LightType::area;
  warm_area.transform = make_translated({-0.85f, 0.0f, 1.6f});
  warm_area.color = {1.0f, 0.35f, 0.15f};
  warm_area.power = 18.0f;
  warm_area.size = 0.55f;
  warm_area.size_y = 0.55f;
  warm_area.use_mis = true;
  warm_area.visibility_mask =
      c::all_ray_visibility & ~c::visibility_bit(c::RayVisibility::camera);
  c::ensure_source_metadata(warm_area).shader_index = shader_idx++;
  c::ensure_source_metadata(warm_area).object_index = obj_idx++;
  s.lights.emplace(c::LightId{1u}, warm_area);

  c::LightDesc green_point;
  green_point.name = "GreenSpherePoint";
  green_point.type = c::LightType::point;
  green_point.transform = make_translated({0.0f, 0.65f, 1.5f});
  green_point.color = {0.25f, 1.0f, 0.30f};
  green_point.power = 16.0f;
  green_point.size = 0.16f;
  green_point.is_sphere = true;
  green_point.use_mis = true;
  green_point.visibility_mask =
      c::all_ray_visibility & ~c::visibility_bit(c::RayVisibility::camera);
  c::ensure_source_metadata(green_point).shader_index = shader_idx++;
  c::ensure_source_metadata(green_point).object_index = obj_idx++;
  s.lights.emplace(c::LightId{2u}, green_point);

  constexpr std::array<std::array<float, 2u>, 4u> kDecoys{{
      {-3.2f, -3.2f}, {3.2f, -3.2f}, {-3.2f, 3.2f}, {3.2f, 3.2f},
  }};
  for (std::uint32_t i = 0u; i < 4u; ++i) {
    c::LightDesc decoy;
    decoy.name = "Decoy" + std::to_string(i);
    decoy.type = c::LightType::point;
    decoy.transform = make_translated({kDecoys[i][0], kDecoys[i][1], 2.5f});
    decoy.color = {1.0f, 1.0f, 1.0f};
    decoy.power = 0.02f;
    decoy.size = 0.05f;
    decoy.is_sphere = true;
    decoy.use_mis = true;
    decoy.visibility_mask =
        c::all_ray_visibility & ~c::visibility_bit(c::RayVisibility::camera);
    c::ensure_source_metadata(decoy).shader_index = shader_idx++;
    c::ensure_source_metadata(decoy).object_index = obj_idx++;
    s.lights.emplace(c::LightId{10u + i}, decoy);
  }

  s.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::orthographic,
                    .transform = make_translated({0.0f, 0.0f, 4.0f}),
                    .orthographic_scale = 3.0f});
  s.active_camera = c::CameraId{1u};

  const auto pt_ref = render_scene_32(
      device, s, "path", 64u, 2u, true, false, std::nullopt,
      [](const bd::SceneData &data) {
        require(data.light_tree_node_count > 0u,
                "Test 1 expected uploaded LightTree nodes");
      },
      "t1_lt");
  const auto pt_left = mean_rgba_rect(pt_ref, 3u, 11u, 10u, 22u);
  const auto pt_right = mean_rgba_rect(pt_ref, 21u, 29u, 10u, 22u);
  const double pt_left_l = mean_lum_rect(pt_ref, 3u, 11u, 10u, 22u);
  const double pt_right_l = mean_lum_rect(pt_ref, 21u, 29u, 10u, 22u);
  std::cout << "  [PT lt] mean=" << pt_ref.mean_lum
            << " left=(" << pt_left[0] << "," << pt_left[1] << "," << pt_left[2] << ")"
            << " right=(" << pt_right[0] << "," << pt_right[1] << "," << pt_right[2] << ")\n";
  require(pt_left[0] > pt_left[2] && pt_right[2] > pt_right[0] &&
              pt_left_l > 0.08 && pt_right_l > 0.08,
          "Test 1 PT reference did not resolve distinct left/right emitters");

  std::vector<std::string> failures;
  for (const auto &sp : kAllCustomSpecs) {
    const auto px = render_scene_32(
        device, s, sp.plugin, sp.spp, sp.max_bounces, true,
        sp.use_nrc, sp.nrc_mode, nullptr, "t1_lt");
    const double left_l = mean_lum_rect(px, 3u, 11u, 10u, 22u);
    const double right_l = mean_lum_rect(px, 21u, 29u, 10u, 22u);
    const double rel_m = std::abs(px.mean_lum - pt_ref.mean_lum) / pt_ref.mean_lum;
    const double rel_l = std::abs(left_l - pt_left_l) / pt_left_l;
    const double rel_r = std::abs(right_l - pt_right_l) / pt_right_l;
    std::cout << "  [t1_lt " << sp.tag << "] mean=" << px.mean_lum
              << " rel_m=" << rel_m << " rel_l=" << rel_l << " rel_r=" << rel_r << '\n';
    if (!(rel_m <= sp.rel_tol && rel_l <= sp.rel_tol && rel_r <= sp.rel_tol)) {
      const std::string msg =
          std::string{sp.tag} + ": LightTree multi-emitter MIS parity failed";
      std::cerr << "  [FAIL] " << msg << '\n';
      failures.push_back(msg);
    }
  }
  require(failures.empty(), "Test 1 failed with " + std::to_string(failures.size()) + " integrator(s)");
}

// Test 2: Receiver light linking + shadow linking (uses_linked_shadows MIS) + cast_shadow=false
void test_receiver_and_shadow_linking_and_shadowless_lights(Device &device) {
  std::cout << "[Test 2] Receiver linking, shadow linking + MIS suppression, and cast_shadow=false...\n";
  c::SceneSnapshot s;
  std::uint32_t shader_idx = 0u;
  std::uint32_t obj_idx = 0u;
  add_black_world(s, shader_idx, obj_idx);

  s.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "WhiteDiff",
                      .shader = make_solid_diffuse_shader({0.80f, 0.80f, 0.80f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
  s.materials.emplace(
      c::MaterialId{2u},
      c::MaterialDesc{.name = "DarkBlocker",
                      .shader = make_solid_diffuse_shader({0.0f, 0.0f, 0.0f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});

  auto left_links = std::make_shared<c::InstanceLightLinks>();
  left_links->excluded_lights = {c::LightId{2u}};
  s.geometries.emplace(
      c::GeometryId{1u},
      make_axis_quad_mesh({-1.45f, -1.4f, 0.0f}, {-0.05f, -1.4f, 0.0f},
                          {-0.05f, 1.4f, 0.0f}, {-1.45f, 1.4f, 0.0f},
                          {0.0f, 0.0f, 1.0f}, c::MaterialId{1u}));
  s.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++},
                      .light_links = left_links});

  auto right_links = std::make_shared<c::InstanceLightLinks>();
  right_links->excluded_lights = {c::LightId{1u}};
  s.geometries.emplace(
      c::GeometryId{2u},
      make_axis_quad_mesh({0.05f, -1.4f, 0.0f}, {1.45f, -1.4f, 0.0f},
                          {1.45f, 1.4f, 0.0f}, {0.05f, 1.4f, 0.0f},
                          {0.0f, 0.0f, 1.0f}, c::MaterialId{1u}));
  s.instances.emplace(
      c::InstanceId{2u},
      c::InstanceDesc{.geometry = c::GeometryId{2u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++},
                      .light_links = right_links});

  auto blocker_links = std::make_shared<c::InstanceLightLinks>();
  blocker_links->excluded_shadow_lights = {c::LightId{2u}};
  s.geometries.emplace(
      c::GeometryId{3u},
      make_axis_quad_mesh({-0.95f, -0.42f, 0.9f}, {0.95f, -0.42f, 0.9f},
                          {0.95f, 0.42f, 0.9f}, {-0.95f, 0.42f, 0.9f},
                          {0.0f, 0.0f, 1.0f}, c::MaterialId{2u}));
  s.instances.emplace(
      c::InstanceId{3u},
      c::InstanceDesc{
          .geometry = c::GeometryId{3u},
          .visibility_mask = c::all_ray_visibility & ~c::visibility_bit(c::RayVisibility::camera),
          .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++},
          .light_links = blocker_links});

  auto add_area = [&](c::LightId id, std::string name, psycles::Vec3f pos,
                      psycles::Vec3f col, float power, bool cast_shadow) {
    c::LightDesc l;
    l.name = std::move(name);
    l.type = c::LightType::area;
    l.transform = make_translated(pos);
    l.color = col;
    l.power = power;
    l.size = 0.7f;
    l.size_y = 0.7f;
    l.cast_shadow = cast_shadow;
    l.use_mis = true;
    l.visibility_mask =
        c::all_ray_visibility & ~c::visibility_bit(c::RayVisibility::camera);
    c::ensure_source_metadata(l).shader_index = shader_idx++;
    c::ensure_source_metadata(l).object_index = obj_idx++;
    s.lights.emplace(id, std::move(l));
  };
  add_area(c::LightId{1u}, "RedShadowed", {0.0f, 0.0f, 2.1f}, {1.0f, 0.0f, 0.0f}, 30.0f, true);
  add_area(c::LightId{2u}, "BlueLinkedShadow", {0.0f, 0.0f, 2.15f}, {0.0f, 0.0f, 1.0f}, 30.0f, true);
  add_area(c::LightId{3u}, "GreenShadowless", {0.0f, 0.0f, 2.2f}, {0.0f, 1.0f, 0.0f}, 24.0f, false);

  s.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::orthographic,
                    .transform = make_translated({0.0f, 0.0f, 4.0f}),
                    .orthographic_scale = 3.0f});
  s.active_camera = c::CameraId{1u};

  const auto pt_ref = render_scene_32(
      device, s, "path", 64u, 2u, true, false, std::nullopt,
      [](const bd::SceneData &data) {
        require(data.has_receiver_links && data.has_shadow_links &&
                    data.light_tree_node_count > 0u,
                "Test 2 expected receiver links, shadow links, and LightTree");
      },
      "t2_link");
  const auto pt_l_shad = mean_rgba_rect(pt_ref, 6u, 13u, 13u, 19u);
  const auto pt_l_top = mean_rgba_rect(pt_ref, 6u, 13u, 3u, 8u);
  const auto pt_r_exempt = mean_rgba_rect(pt_ref, 19u, 26u, 13u, 19u);
  const auto pt_l_all = mean_rgba_rect(pt_ref, 3u, 14u, 3u, 29u);
  const auto pt_r_all = mean_rgba_rect(pt_ref, 18u, 29u, 3u, 29u);
  std::cout << "  [PT link] l_shad=(" << pt_l_shad[0] << "," << pt_l_shad[1] << "," << pt_l_shad[2]
            << ") l_top=(" << pt_l_top[0] << "," << pt_l_top[1] << "," << pt_l_top[2] << ")"
            << " r_exempt=(" << pt_r_exempt[0] << "," << pt_r_exempt[1] << "," << pt_r_exempt[2] << ")\n";
  require(pt_l_all[2] <= 5.0e-4 && pt_r_all[0] <= 5.0e-4 &&
              pt_l_shad[0] <= 5.0e-4 && pt_l_top[0] > 0.15 && pt_l_top[1] > 0.15 &&
              pt_l_shad[1] > 0.15 && pt_r_exempt[1] > 0.15 && pt_r_exempt[2] > 0.15,
          "Test 2 PT reference linking/shadow behavior failed");

  std::vector<std::string> failures;
  for (const auto &sp : kAllCustomSpecs) {
    const auto px = render_scene_32(
        device, s, sp.plugin, sp.spp, sp.max_bounces, true,
        sp.use_nrc, sp.nrc_mode, nullptr, "t2_link");
    const auto l_shad = mean_rgba_rect(px, 6u, 13u, 13u, 19u);
    const auto l_top = mean_rgba_rect(px, 6u, 13u, 3u, 8u);
    const auto r_exempt = mean_rgba_rect(px, 19u, 26u, 13u, 19u);
    const auto l_all = mean_rgba_rect(px, 3u, 14u, 3u, 29u);
    const auto r_all = mean_rgba_rect(px, 18u, 29u, 3u, 29u);
    const double rel_l_top_r = std::abs(l_top[0] - pt_l_top[0]) / pt_l_top[0];
    const double rel_l_top_g = std::abs(l_top[1] - pt_l_top[1]) / pt_l_top[1];
    const double rel_l_shad_g = std::abs(l_shad[1] - pt_l_shad[1]) / pt_l_shad[1];
    const double rel_r_g = std::abs(r_exempt[1] - pt_r_exempt[1]) / pt_r_exempt[1];
    const double rel_r_b = std::abs(r_exempt[2] - pt_r_exempt[2]) / pt_r_exempt[2];
    const double recv_lim = (std::string_view{sp.plugin} == "gdpt") ? 0.015 : 2.0e-3;
    const double shad_red_lim = (std::string_view{sp.plugin} == "gdpt") ? 0.045 : 3.0e-3;
    std::cout << "  [t2_link " << sp.tag << "] l_b=" << l_all[2] << " r_r=" << r_all[0]
              << " l_shad_r=" << l_shad[0] << " rel(topR=" << rel_l_top_r
              << ",topG=" << rel_l_top_g << ",shadG=" << rel_l_shad_g
              << ",rG=" << rel_r_g << ",rB=" << rel_r_b << ")\n";
    if (!(l_all[2] <= recv_lim && r_all[0] <= recv_lim)) {
      const std::string msg = std::string{sp.tag} + ": receiver link exclusion failed";
      std::cerr << "  [FAIL] " << msg << '\n';
      failures.push_back(msg);
    } else if (!(l_shad[0] <= shad_red_lim)) {
      const std::string msg = std::string{sp.tag} + ": red light shadow blocker failed (r=" +
                              std::to_string(l_shad[0]) + ")";
      std::cerr << "  [FAIL] " << msg << '\n';
      failures.push_back(msg);
    } else if (!(rel_l_top_r <= sp.rel_tol && rel_l_top_g <= sp.rel_tol &&
                 rel_l_shad_g <= sp.rel_tol && rel_r_g <= sp.rel_tol &&
                 rel_r_b <= sp.rel_tol)) {
      const std::string msg =
          std::string{sp.tag} + ": shadow-link / cast_shadow=false parity mismatch";
      std::cerr << "  [FAIL] " << msg << '\n';
      failures.push_back(msg);
    }
    if (std::string_view{sp.plugin} == "gdpt") {
      const auto primal = render_scene_32(
          device, s, sp.plugin, sp.spp, sp.max_bounces, true,
          sp.use_nrc, sp.nrc_mode, nullptr, "t2_link_primal", true, 2u);
      const auto p_l_all = mean_rgba_rect(primal, 3u, 14u, 3u, 29u);
      const auto p_r_all = mean_rgba_rect(primal, 18u, 29u, 3u, 29u);
      const auto p_l_shad = mean_rgba_rect(primal, 6u, 13u, 13u, 19u);
      std::cout << "  [t2_link gdpt_primal] l_b=" << p_l_all[2]
                << " r_r=" << p_r_all[0] << " l_shad_r=" << p_l_shad[0] << '\n';
      if (!(std::abs(p_l_all[2]) <= 1.0e-6 && std::abs(p_r_all[0]) <= 1.0e-6 &&
            std::abs(p_l_shad[0]) <= 1.0e-6)) {
        const std::string msg =
            "gdpt_primal: receiver link or shadow blocker leakage detected";
        std::cerr << "  [FAIL] " << msg << '\n';
        failures.push_back(msg);
      }
    }
  }
  require(failures.empty(), "Test 2 failed with " + std::to_string(failures.size()) + " integrator(s)");
}

// Test 3A: light_contributions (diffuse/specular + world_diffuse/world_specular) + ray visibility exclusions
void test_light_contributions_and_exclusions(Device &device) {
  std::cout << "[Test 3A] Light/world diffuse & specular weights + shader_exclude_*...\n";
  c::SceneSnapshot s;
  std::uint32_t shader_idx = 0u;
  std::uint32_t obj_idx = 0u;

  s.materials.emplace(
      c::MaterialId{100u},
      c::MaterialDesc{.name = "BlueWorld",
                      .shader = make_solid_background_shader({0.0f, 0.0f, 1.0f}, 2.0f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
  s.world_shader = c::MaterialId{100u};
  s.world_sampling = c::WorldSampling::automatic;
  s.world_diffuse = 0.5f;
  s.world_specular = 0.0f;
  s.world_visibility_mask =
      c::all_ray_visibility & ~c::visibility_bit(c::RayVisibility::camera);
  c::ensure_source_metadata(s).background_object_index = obj_idx++;

  s.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "UpperDiffuse",
                      .shader = make_solid_diffuse_shader({0.80f, 0.80f, 0.80f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
  s.materials.emplace(
      c::MaterialId{2u},
      c::MaterialDesc{.name = "LowerGlossy",
                      .shader = make_solid_glossy_shader({0.85f, 0.85f, 0.85f}, 0.35f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});

  s.geometries.emplace(
      c::GeometryId{1u},
      make_axis_quad_mesh({-1.4f, 0.08f, 0.0f}, {1.4f, 0.08f, 0.0f},
                          {1.4f, 1.42f, 0.0f}, {-1.4f, 1.42f, 0.0f},
                          {0.0f, 0.0f, 1.0f}, c::MaterialId{1u}));
  s.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++}});

  s.geometries.emplace(
      c::GeometryId{2u},
      make_axis_quad_mesh({-1.4f, -1.42f, 0.0f}, {1.4f, -1.42f, 0.0f},
                          {1.4f, -0.08f, 0.0f}, {-1.4f, -0.08f, 0.0f},
                          {0.0f, 0.0f, 1.0f}, c::MaterialId{2u}));
  s.instances.emplace(
      c::InstanceId{2u},
      c::InstanceDesc{.geometry = c::GeometryId{2u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++}});

  c::LightDesc red_l;
  red_l.name = "RedContrib";
  red_l.type = c::LightType::area;
  red_l.transform = make_translated({-0.50f, 0.0f, 2.0f});
  red_l.color = {1.0f, 0.0f, 0.0f};
  red_l.power = 36.0f;
  red_l.size = 0.85f;
  red_l.size_y = 0.85f;
  red_l.use_mis = true;
  red_l.diffuse = 0.25f;
  red_l.specular = 1.0f;
  red_l.visibility_mask =
      c::all_ray_visibility & ~c::visibility_bit(c::RayVisibility::camera);
  c::ensure_source_metadata(red_l).shader_index = shader_idx++;
  c::ensure_source_metadata(red_l).object_index = obj_idx++;
  s.lights.emplace(c::LightId{1u}, std::move(red_l));

  c::LightDesc green_l;
  green_l.name = "GreenNoDiff";
  green_l.type = c::LightType::area;
  green_l.transform = make_translated({0.50f, 0.0f, 2.0f});
  green_l.color = {0.0f, 1.0f, 0.0f};
  green_l.power = 36.0f;
  green_l.size = 0.85f;
  green_l.size_y = 0.85f;
  green_l.use_mis = true;
  green_l.visibility_mask =
      c::all_ray_visibility & ~(c::visibility_bit(c::RayVisibility::camera) |
                                c::visibility_bit(c::RayVisibility::diffuse));
  c::ensure_source_metadata(green_l).shader_index = shader_idx++;
  c::ensure_source_metadata(green_l).object_index = obj_idx++;
  s.lights.emplace(c::LightId{2u}, std::move(green_l));

  s.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::orthographic,
                    .transform = make_translated({0.0f, 0.0f, 4.0f}),
                    .orthographic_scale = 3.0f});
  s.active_camera = c::CameraId{1u};

  const auto pt_ref = render_scene_32(
      device, s, "path", 64u, 2u, false, false, std::nullopt,
      [](const bd::SceneData &data) {
        require(data.light_contributions.has_value(),
                "Test 3A expected light_contributions buffer");
      },
      "t3a_contrib");

  const auto band_lo = mean_rgba_rect(pt_ref, 8u, 24u, 4u, 12u);
  const auto band_hi = mean_rgba_rect(pt_ref, 8u, 24u, 20u, 28u);
  const bool lo_is_diffuse = band_lo[2] > band_hi[2];
  const std::uint32_t diff_y0 = lo_is_diffuse ? 4u : 20u;
  const std::uint32_t diff_y1 = lo_is_diffuse ? 12u : 28u;
  const std::uint32_t gloss_y0 = lo_is_diffuse ? 20u : 4u;
  const std::uint32_t gloss_y1 = lo_is_diffuse ? 28u : 12u;
  const auto pt_diff = mean_rgba_rect(pt_ref, 8u, 24u, diff_y0, diff_y1);
  const auto pt_gloss = mean_rgba_rect(pt_ref, 8u, 24u, gloss_y0, gloss_y1);
  std::cout << "  [PT 3A] diff=(" << pt_diff[0] << "," << pt_diff[1] << "," << pt_diff[2]
            << ") gloss=(" << pt_gloss[0] << "," << pt_gloss[1] << "," << pt_gloss[2] << ")\n";
  require(pt_diff[0] > 0.05 && pt_diff[1] <= 5.0e-4 && pt_diff[2] > 0.10 &&
              pt_gloss[0] > 0.15 && pt_gloss[1] > 0.15 && pt_gloss[2] <= 5.0e-4,
          "Test 3A PT reference contributions/exclusions invalid");

  std::vector<std::string> failures;
  for (const auto &sp : kAllCustomSpecs) {
    const auto px = render_scene_32(
        device, s, sp.plugin, sp.spp, sp.max_bounces, false,
        sp.use_nrc, sp.nrc_mode, nullptr, "t3a_contrib");
    const auto d_c = mean_rgba_rect(px, 8u, 24u, diff_y0, diff_y1);
    const auto g_c = mean_rgba_rect(px, 8u, 24u, gloss_y0, gloss_y1);
    const double rel_dr = std::abs(d_c[0] - pt_diff[0]) / pt_diff[0];
    const double rel_db = std::abs(d_c[2] - pt_diff[2]) / pt_diff[2];
    const double rel_gr = std::abs(g_c[0] - pt_gloss[0]) / pt_gloss[0];
    const double rel_gg = std::abs(g_c[1] - pt_gloss[1]) / pt_gloss[1];
    const double diff_g_lim = (std::string_view{sp.plugin} == "gdpt") ? 0.03 : 3.0e-3;
    const double gloss_b_lim = (std::string_view{sp.plugin} == "gdpt") ? 0.03 : 3.0e-3;
    std::cout << "  [t3a " << sp.tag << "] diff_g=" << d_c[1] << " gloss_b=" << g_c[2]
              << " rel(dR=" << rel_dr << ",dB=" << rel_db << ",gR=" << rel_gr
              << ",gG=" << rel_gg << ")\n";
    if (!(d_c[1] <= diff_g_lim && g_c[2] <= gloss_b_lim)) {
      const std::string msg =
          std::string{sp.tag} + ": shader_exclude_diffuse or world_specular=0 failed";
      std::cerr << "  [FAIL] " << msg << '\n';
      failures.push_back(msg);
    } else if (!(rel_dr <= sp.rel_tol && rel_db <= sp.rel_tol &&
                 rel_gr <= sp.rel_tol && rel_gg <= sp.rel_tol)) {
      const std::string msg =
          std::string{sp.tag} + ": light/world contribution parity mismatch";
      std::cerr << "  [FAIL] " << msg << '\n';
      failures.push_back(msg);
    }
    if (std::string_view{sp.plugin} == "gdpt") {
      const auto primal = render_scene_32(
          device, s, sp.plugin, sp.spp, sp.max_bounces, false,
          sp.use_nrc, sp.nrc_mode, nullptr, "t3a_contrib_primal", true, 2u);
      const auto p_d_c = mean_rgba_rect(primal, 8u, 24u, diff_y0, diff_y1);
      const auto p_g_c = mean_rgba_rect(primal, 8u, 24u, gloss_y0, gloss_y1);
      std::cout << "  [t3a gdpt_primal] diff_g=" << p_d_c[1]
                << " gloss_b=" << p_g_c[2] << '\n';
      if (!(std::abs(p_d_c[1]) <= 1.0e-6 && std::abs(p_g_c[2]) <= 1.0e-6)) {
        const std::string msg =
            "gdpt_primal: shader_exclude_diffuse or world_specular=0 leakage detected";
        std::cerr << "  [FAIL] " << msg << '\n';
        failures.push_back(msg);
      }
    }
  }
  require(failures.empty(), "Test 3A failed with " + std::to_string(failures.size()) + " integrator(s)");
}

// Test 3B: Inclusive LightDesc::max_bounces cutoff (0 vs 1 bounce control)
void test_light_max_bounces_cutoff(Device &device) {
  std::cout << "[Test 3B] Inclusive LightDesc::max_bounces=0 indirect bounce cutoff...\n";
  c::SceneSnapshot s;
  std::uint32_t shader_idx = 0u;
  std::uint32_t obj_idx = 0u;
  add_black_world(s, shader_idx, obj_idx);

  s.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "WhiteWall",
                      .shader = make_solid_diffuse_shader({0.85f, 0.85f, 0.85f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
  s.materials.emplace(
      c::MaterialId{2u},
      c::MaterialDesc{.name = "BlackShelf",
                      .shader = make_solid_diffuse_shader({0.0f, 0.0f, 0.0f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});

  s.geometries.emplace(
      c::GeometryId{1u},
      make_axis_quad_mesh({-1.4f, -0.85f, 2.0f}, {1.4f, -0.85f, 2.0f},
                          {1.4f, -0.85f, 0.0f}, {-1.4f, -0.85f, 0.0f},
                          {0.0f, 1.0f, 0.0f}, c::MaterialId{1u}));
  s.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++}});

  s.geometries.emplace(
      c::GeometryId{2u},
      make_axis_quad_mesh({-1.4f, -0.85f, 0.0f}, {1.4f, -0.85f, 0.0f},
                          {1.4f, 1.85f, 0.0f}, {-1.4f, 1.85f, 0.0f},
                          {0.0f, 0.0f, 1.0f}, c::MaterialId{1u}));
  s.instances.emplace(
      c::InstanceId{2u},
      c::InstanceDesc{.geometry = c::GeometryId{2u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++}});

  s.geometries.emplace(
      c::GeometryId{3u},
      make_axis_quad_mesh({-1.6f, 0.0f, 1.65f}, {1.6f, 0.0f, 1.65f},
                          {1.6f, 0.0f, 0.80f}, {-1.6f, 0.0f, 0.80f},
                          {0.0f, -1.0f, 0.0f}, c::MaterialId{2u}));
  s.instances.emplace(
      c::InstanceId{3u},
      c::InstanceDesc{
          .geometry = c::GeometryId{3u},
          .visibility_mask = c::all_ray_visibility & ~c::visibility_bit(c::RayVisibility::camera),
          .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++}});

  c::LightDesc pt_light;
  pt_light.name = "BouncePoint";
  pt_light.type = c::LightType::point;
  pt_light.transform = make_translated({0.0f, -0.15f, 1.35f});
  pt_light.color = {1.0f, 0.9f, 0.8f};
  pt_light.power = 95.0f;
  pt_light.size = 0.0f;
  pt_light.is_sphere = false;
  pt_light.use_mis = false;
  pt_light.max_bounces = 1u;
  c::ensure_source_metadata(pt_light).shader_index = shader_idx++;
  c::ensure_source_metadata(pt_light).object_index = obj_idx++;
  s.lights.emplace(c::LightId{1u}, pt_light);

  s.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::perspective,
                    .transform = make_translated({0.0f, 0.0f, 3.6f}),
                    .field_of_view = 1.0f,
                    .horizontal_field_of_view = 1.0f,
                    .sensor_fit = c::CameraSensorFit::vertical});
  s.active_camera = c::CameraId{1u};

  const auto pt_b1 = render_scene_32(
      device, s, "path", 64u, 2u, false, false, std::nullopt, nullptr, "t3b_b1");
  s.lights.at(c::LightId{1u}).max_bounces = 0u;
  const auto pt_b0 = render_scene_32(
      device, s, "path", 64u, 2u, false, false, std::nullopt, nullptr, "t3b_b0");

  const double b0_lo = mean_lum_rect(pt_b0, 8u, 24u, 4u, 11u);
  const double b0_hi = mean_lum_rect(pt_b0, 8u, 24u, 23u, 30u);
  const bool floor_is_hi = b0_hi > b0_lo;
  const std::uint32_t floor_y0 = floor_is_hi ? 23u : 4u;
  const std::uint32_t floor_y1 = floor_is_hi ? 30u : 11u;
  const std::uint32_t wall_y0 = floor_is_hi ? 4u : 23u;
  const std::uint32_t wall_y1 = floor_is_hi ? 11u : 30u;

  const double pt_wall_b1 = mean_lum_rect(pt_b1, 8u, 24u, wall_y0, wall_y1);
  const double pt_floor_b1 = mean_lum_rect(pt_b1, 8u, 24u, floor_y0, floor_y1);
  const double pt_wall_b0 = mean_lum_rect(pt_b0, 8u, 24u, wall_y0, wall_y1);
  const double pt_floor_b0 = mean_lum_rect(pt_b0, 8u, 24u, floor_y0, floor_y1);
  std::cout << "  [PT 3B] b1(floor=" << pt_floor_b1 << ", wall=" << pt_wall_b1
            << ") b0(floor=" << pt_floor_b0 << ", wall=" << pt_wall_b0 << ")\n";
  require(pt_wall_b1 > 0.035 && pt_floor_b1 > 0.15 &&
              pt_wall_b0 <= 1.0e-4 && pt_floor_b0 > 0.15,
          "Test 3B PT control did not demonstrate max_bounces 1->0 indirect cutoff");

  std::vector<std::string> failures;
  for (const auto &sp : kAllCustomSpecs) {
    const auto px = render_scene_32(
        device, s, sp.plugin, sp.spp, sp.max_bounces, false,
        sp.use_nrc, sp.nrc_mode, nullptr, "t3b_b0");
    const double fl = mean_lum_rect(px, 8u, 24u, floor_y0, floor_y1);
    const double wl = mean_lum_rect(px, 8u, 24u, wall_y0, wall_y1);
    const double rel_f = std::abs(fl - pt_floor_b0) / pt_floor_b0;
    const double wall_lim = (std::string_view{sp.plugin} == "gdpt") ? 0.035 : 3.0e-3;
    std::cout << "  [t3b_b0 " << sp.tag << "] floor=" << fl << " (rel=" << rel_f
              << ") wall=" << wl << '\n';
    if (!(rel_f <= sp.rel_tol)) {
      const std::string msg =
          std::string{sp.tag} + ": max_bounces=0 direct floor mismatch";
      std::cerr << "  [FAIL] " << msg << '\n';
      failures.push_back(msg);
    } else if (!(wl <= wall_lim)) {
      const std::string msg = std::string{sp.tag} +
                              ": max_bounces=0 failed to cut off 1-bounce wall illumination (" +
                              std::to_string(wl) + ")";
      std::cerr << "  [FAIL] " << msg << '\n';
      failures.push_back(msg);
    }
  }
  require(failures.empty(), "Test 3B failed with " + std::to_string(failures.size()) + " integrator(s)");
}

} // namespace

int main(int argc, char **argv) try {
  const std::string_view backend{argc > 1 ? argv[1] : "fallback"};
  Context context{argv[0]};
  auto device = context.create_device(backend);

  std::cout << std::unitbuf
            << "Running test_luisa_custom_integrators_light_tree_linking on "
            << backend << "...\n";
  std::uint32_t failed_subtests = 0u;
  const auto run_subtest = [&](const auto &fn) {
    try {
      fn();
    } catch (const std::exception &e) {
      std::cerr << "SUBTEST FAILED: " << e.what() << '\n';
      ++failed_subtests;
    }
  };
  run_subtest([&] { test_light_tree_multi_emitter_mis_parity(device); });
  run_subtest([&] { test_receiver_and_shadow_linking_and_shadowless_lights(device); });
  run_subtest([&] { test_light_contributions_and_exclusions(device); });
  run_subtest([&] { test_light_max_bounces_cutoff(device); });
  require(failed_subtests == 0u,
          std::to_string(failed_subtests) + " subtest(s) failed");
  std::cout << "ALL CUSTOM INTEGRATOR LIGHT TREE & LINKING TESTS PASSED on "
            << backend << '\n';
  return EXIT_SUCCESS;
} catch (const std::exception &e) {
  std::cerr << "FAILED: " << e.what() << '\n';
  return EXIT_FAILURE;
}
