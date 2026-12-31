// SPDX-License-Identifier: Apache-2.0
#include "cornell_scene.h"
#include "volume_path_fixture.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/io/image.h>
#include <psycles/platform/device_execution.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/scene/beam_diffusion.h>
#include <psycles/scene/integrator.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace b = psycles::render;
namespace c = psycles::scene;
namespace nc = psycles::compiler::node_type;
namespace cornell = psycles::test_support::cornell;
using luisa::compute::Context;
using luisa::compute::Device;

void require(bool ok, const std::string &msg) {
  if (!ok) {
    throw std::runtime_error(msg);
  }
}

[[nodiscard]] psycles::Mat4f make_translation(psycles::Vec3f pos) {
  psycles::Mat4f m{};
  m.elements = {
      1.0f, 0.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f, 0.0f,
      0.0f, 0.0f, 1.0f, 0.0f,
      pos.x, pos.y, pos.z, 1.0f};
  return m;
}

[[nodiscard]] c::CameraDesc make_ortho_camera(float scale, float z_pos) {
  c::CameraDesc cam{};
  cam.projection = c::CameraProjection::orthographic;
  cam.transform = make_translation({0.0f, 0.0f, z_pos});
  cam.orthographic_scale = scale;
  cam.near_clip = 0.05f;
  cam.far_clip = 100.0f;
  return cam;
}

[[nodiscard]] c::CameraDesc make_persp_camera(
    std::uint32_t w, std::uint32_t h, psycles::Vec3f pos, float fov_y) {
  c::CameraDesc cam{};
  cam.projection = c::CameraProjection::perspective;
  cam.transform = make_translation(pos);
  cam.field_of_view = fov_y;
  const float aspect = static_cast<float>(w) / static_cast<float>(h);
  cam.horizontal_field_of_view = 2.0f * std::atan(aspect * std::tan(0.5f * fov_y));
  cam.sensor_fit = c::CameraSensorFit::vertical;
  cam.near_clip = 0.05f;
  cam.far_clip = 100.0f;
  return cam;
}

void append_quad(
    c::TriangleMeshDesc &mesh,
    std::array<psycles::Vec3f, 4> pts,
    std::array<psycles::Vec2f, 4> uvs,
    psycles::Vec3f normal,
    std::uint32_t slot) {
  const std::uint32_t base = static_cast<std::uint32_t>(mesh.positions.size());
  for (std::uint32_t i = 0u; i < 4u; ++i) {
    mesh.positions.push_back(pts[i]);
    mesh.normals.values.push_back(normal);
  }
  mesh.triangles.push_back({base + 0u, base + 1u, base + 2u});
  mesh.triangles.push_back({base + 0u, base + 2u, base + 3u});
  mesh.triangle_material_slots.push_back(slot);
  mesh.triangle_material_slots.push_back(slot);
  mesh.uv.values.push_back(uvs[0]);
  mesh.uv.values.push_back(uvs[1]);
  mesh.uv.values.push_back(uvs[2]);
  mesh.uv.values.push_back(uvs[0]);
  mesh.uv.values.push_back(uvs[2]);
  mesh.uv.values.push_back(uvs[3]);
}

// Closed rectangular prism with outward CCW winding, per-point outward normals, and [0,1] UVs.
[[nodiscard]] c::TriangleMeshDesc make_closed_box(
    psycles::Vec3f center, psycles::Vec3f half_extents, c::MaterialId mat_id) {
  c::TriangleMeshDesc mesh;
  mesh.material_slots = {mat_id};
  mesh.normals.domain = c::MeshAttributeDomain::point;
  mesh.uv.domain = c::MeshAttributeDomain::corner;
  const float x0 = center.x - half_extents.x, x1 = center.x + half_extents.x;
  const float y0 = center.y - half_extents.y, y1 = center.y + half_extents.y;
  const float z0 = center.z - half_extents.z, z1 = center.z + half_extents.z;
  const std::array<psycles::Vec2f, 4> uv{{{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}}};
  append_quad(mesh, {{{x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}}}, uv, {0, 0, 1}, 0u);
  append_quad(mesh, {{{x1, y0, z0}, {x0, y0, z0}, {x0, y1, z0}, {x1, y1, z0}}}, uv, {0, 0, -1}, 0u);
  append_quad(mesh, {{{x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, {x0, y1, z0}}}, uv, {-1, 0, 0}, 0u);
  append_quad(mesh, {{{x1, y0, z1}, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}}}, uv, {1, 0, 0}, 0u);
  append_quad(mesh, {{{x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}, {x0, y1, z0}}}, uv, {0, 1, 0}, 0u);
  append_quad(mesh, {{{x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}}}, uv, {0, -1, 0}, 0u);
  return mesh;
}

// Inward-facing box room (for rear cavity or Cornell enclosure).
[[nodiscard]] c::TriangleMeshDesc make_inward_box_cavity(
    float x0, float x1, float y0, float y1, float z0, float z1,
    c::MaterialId wall_mat, bool open_front = false) {
  c::TriangleMeshDesc mesh;
  mesh.material_slots = {wall_mat};
  mesh.normals.domain = c::MeshAttributeDomain::point;
  mesh.uv.domain = c::MeshAttributeDomain::corner;
  const std::array<psycles::Vec2f, 4> uv{{{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}}};
  append_quad(mesh, {{{x0, y0, z0}, {x1, y0, z0}, {x1, y1, z0}, {x0, y1, z0}}}, uv, {0, 0, 1}, 0u);
  if (!open_front) {
    append_quad(mesh, {{{x1, y0, z1}, {x0, y0, z1}, {x0, y1, z1}, {x1, y1, z1}}}, uv, {0, 0, -1}, 0u);
  }
  append_quad(mesh, {{{x0, y0, z1}, {x0, y0, z0}, {x0, y1, z0}, {x0, y1, z1}}}, uv, {1, 0, 0}, 0u);
  append_quad(mesh, {{{x1, y0, z0}, {x1, y0, z1}, {x1, y1, z1}, {x1, y1, z0}}}, uv, {-1, 0, 0}, 0u);
  append_quad(mesh, {{{x0, y1, z0}, {x1, y1, z0}, {x1, y1, z1}, {x0, y1, z1}}}, uv, {0, -1, 0}, 0u);
  append_quad(mesh, {{{x0, y0, z1}, {x1, y0, z1}, {x1, y0, z0}, {x0, y0, z0}}}, uv, {0, 1, 0}, 0u);
  return mesh;
}

[[nodiscard]] c::ShaderGraph make_classic_bssrdf_shader(
    std::string_view method, psycles::Vec3f color, psycles::Vec3f radius,
    float scale, float ior, float roughness, float anisotropy, bool with_bump = false) {
  c::ShaderGraph g;
  const auto sss = g.add_node(nc::subsurface_scattering, "sss");
  require(g.set_property(sss, "Method", c::SocketValue::string(std::string{method})) &&
              g.set_input(sss, "Color", c::SocketValue::color(color)) &&
              g.set_input(sss, "Radius", c::SocketValue::vector(radius)) &&
              g.set_input(sss, "Scale", c::SocketValue::floating(scale)) &&
              g.set_input(sss, "IOR", c::SocketValue::floating(ior)) &&
              g.set_input(sss, "Roughness", c::SocketValue::floating(roughness)) &&
              g.set_input(sss, "Anisotropy", c::SocketValue::floating(anisotropy)),
          "failed to configure subsurface_scattering node");
  if (with_bump) {
    const auto noise = g.add_node(nc::noise_texture, "bump_noise");
    const auto bump = g.add_node(nc::bump, "sss_bump");
    require(g.set_property(noise, "Dimensions", c::SocketValue::unsigned_integer(3u)) &&
                g.set_property(noise, "NoiseType", c::SocketValue::string("MULTIFRACTAL")) &&
                g.set_property(noise, "Normalize", c::SocketValue::boolean(false)) &&
                g.set_input(noise, "Scale", c::SocketValue::floating(6.0f)) &&
                g.set_property(bump, "Invert", c::SocketValue::boolean(false)) &&
                g.set_property(bump, "UseObjectSpace", c::SocketValue::boolean(false)) &&
                g.set_input(bump, "Strength", c::SocketValue::floating(1.0f)) &&
                g.set_input(bump, "Distance", c::SocketValue::floating(0.35f)) &&
                g.connect({noise, "Factor"}, bump, "Height") &&
                g.connect({bump, "Normal"}, sss, "Normal"),
            "failed to connect BSSRDF bump chain");
  }
  g.set_root(c::ShaderDomain::surface, c::OutputRef{sss, "Closure"});
  return g;
}

[[nodiscard]] c::ShaderGraph make_beam_diffusion_shader(
    std::uint32_t table_handle, float ior,
    psycles::Vec3f reflectance, psycles::Vec3f mfp) {
  c::ShaderGraph g;
  const auto sc = g.add_node(nc::scattering_bsdf, "beam_sss");
  require(g.set_property(sc, "Model", c::SocketValue::string("SUBSURFACE")) &&
              g.set_property(sc, "FromReflectance", c::SocketValue::boolean(true)) &&
              g.set_property(sc, "DiffusionTable", c::SocketValue::unsigned_integer(table_handle)) &&
              g.set_input(sc, "IOR", c::SocketValue::floating(ior)) &&
              g.set_input(sc, "Reflectance", c::SocketValue::color(reflectance)) &&
              g.set_input(sc, "MeanFreePath", c::SocketValue::color(mfp)),
          "failed to configure PBRT beam diffusion shader");
  g.set_root(c::ShaderDomain::surface, c::OutputRef{sc, "Closure"});
  return g;
}

[[nodiscard]] c::ShaderGraph make_mixed_principled_bssrdf_shader() {
  c::ShaderGraph g;
  const auto p = g.add_node(nc::principled_bsdf, "mixed_coat_sss");
  require(g.set_property(p, "SubsurfaceMethod", c::SocketValue::string("RANDOM_WALK")) &&
              g.set_input(p, "BaseColor", c::SocketValue::color({0.85f, 0.45f, 0.30f})) &&
              g.set_input(p, "SubsurfaceWeight", c::SocketValue::floating(0.65f)) &&
              g.set_input(p, "SubsurfaceRadius", c::SocketValue::vector({1.0f, 0.40f, 0.18f})) &&
              g.set_input(p, "SubsurfaceScale", c::SocketValue::floating(0.08f)) &&
              g.set_input(p, "SubsurfaceIOR", c::SocketValue::floating(1.45f)) &&
              g.set_input(p, "Roughness", c::SocketValue::floating(0.22f)) &&
              g.set_input(p, "IOR", c::SocketValue::floating(1.45f)) &&
              g.set_input(p, "SpecularIORLevel", c::SocketValue::floating(0.5f)),
          "failed to configure mixed Principled BSDF+BSSRDF shader");
  g.set_root(c::ShaderDomain::surface, c::OutputRef{p, "Closure"});
  return g;
}

struct ImageStats {
  std::vector<float> rgba;
  std::array<double, 3> mean_rgb{};
  double mean_lum{0.0};
  double mean_alpha{0.0};
};

[[nodiscard]] ImageStats render_stats(
    b::Engine &engine, const c::CompiledScene &compiled,
    const c::CameraDesc &cam, std::uint32_t w, std::uint32_t h,
    c::IntegratorConfig cfg, std::uint32_t spp, std::uint32_t seed,
    std::uint32_t max_bounces, bool is_cpu, std::string_view label) {
  if (cfg.plugin_name == "nrc" || cfg.use_nrc) {
    cfg.nrc_train_batch_size = is_cpu ? 512u : 1024u;
    cfg.nrc_warmup_steps = is_cpu ? 4u : 8u;
    cfg.nrc_train_steps_per_pass = is_cpu ? 1u : 2u;
    cfg.nrc_train_suffix_bounces = 4u;
    cfg.nrc_hash_table_log2 = is_cpu ? 10u : 12u;
  }

  c::RenderSettings settings{};
  settings.full_extent = {w, h};
  settings.seed = seed;
  settings.pixel_filter = c::PixelFilter::box;
  settings.filter_width = 1.0f;
  settings.transparent_background = false;
  settings.integrator.integrator_config = std::move(cfg);
  settings.integrator.max_bounces = max_bounces;
  settings.integrator.diffuse_bounces = max_bounces;
  settings.integrator.glossy_bounces = max_bounces;
  settings.integrator.transmission_bounces = max_bounces;
  settings.integrator.min_bounces = std::min(max_bounces, 4u);
  settings.integrator.caustics_solver.clear();
  settings.integrator.nee_ris_candidates = 1u;
  settings.integrator.spectrum.plugin_name = "srgb";
  settings.passes = {{.kind = c::PassKind::combined, .channels = 4u},
                     {.kind = c::PassKind::sample_count, .channels = 1u}};

  auto session = engine.create_session(compiled, settings);
  require(session != nullptr, std::string{label} + ": create_session returned null");
  require(session->update_camera(cam, settings), std::string{label} + ": update_camera failed");

  psycles::io::MemoryOutputSink sink;
  require(session->render_samples({.first = 0u, .count = spp, .offset = 0u, .total = spp}, sink),
          std::string{label} + ": render_samples failed");
  const auto *combined = sink.find(c::PassKind::combined);
  const auto *counts = sink.find(c::PassKind::sample_count);
  require(combined && counts && combined->pixels.size() == w * h * 4u &&
              counts->pixels.size() == w * h,
          std::string{label} + ": unexpected pass layout");

  ImageStats out;
  out.rgba = combined->pixels;
  for (std::size_t i = 0u; i < w * h; ++i) {
    require(counts->pixels[i] == static_cast<float>(spp),
            std::string{label} + ": sample_count mismatch");
    const float *px = out.rgba.data() + i * 4u;
    for (unsigned ch = 0u; ch < 4u; ++ch) {
      require(std::isfinite(px[ch]), std::string{label} + ": non-finite pixel value");
    }
    require(px[3] >= -1.0e-5f && px[3] <= 1.0f + 1.0e-5f,
            std::string{label} + ": out-of-range alpha " + std::to_string(px[3]));
    out.mean_rgb[0] += std::max(0.0, static_cast<double>(px[0]));
    out.mean_rgb[1] += std::max(0.0, static_cast<double>(px[1]));
    out.mean_rgb[2] += std::max(0.0, static_cast<double>(px[2]));
    out.mean_alpha += static_cast<double>(px[3]);
  }
  const double inv_n = 1.0 / static_cast<double>(w * h);
  for (double &v : out.mean_rgb) { v *= inv_n; }
  out.mean_alpha *= inv_n;
  out.mean_lum = 0.2126 * out.mean_rgb[0] + 0.7152 * out.mean_rgb[1] + 0.0722 * out.mean_rgb[2];
  return out;
}

struct IntegratorSpec {
  const char *name;
  c::IntegratorConfig cfg;
  std::uint32_t spp;
  double rel_tol;
};

[[nodiscard]] std::vector<IntegratorSpec> custom_integrator_specs(bool is_cpu) {
  const std::uint32_t boot = is_cpu ? 4096u : 8192u;
  const std::uint32_t chains = 256u;
  return {
      {"bdpt", {.plugin_name = "bdpt"}, is_cpu ? 48u : 64u, 0.12},
      {"pssmlt",
       {.plugin_name = "pssmlt", .mlt_bootstrap_samples = boot, .mlt_num_chains = chains},
       is_cpu ? 96u : 192u, 0.16},
      {"mmlt",
       {.plugin_name = "mmlt", .mlt_bootstrap_samples = boot, .mlt_num_chains = chains},
       is_cpu ? 128u : 192u, 0.16},
      {"veach_mlt",
       {.plugin_name = "veach_mlt", .mlt_bootstrap_samples = is_cpu ? 1024u : 2048u,
        .mlt_num_chains = is_cpu ? 128u : 256u},
       is_cpu ? 64u : 128u, 0.18},
      {"gdpt", {.plugin_name = "gdpt"}, is_cpu ? 48u : 64u, 0.12},
      {"restir_pt",
       {.plugin_name = "restir_pt", .restir_spatial_rounds = 1u,
        .restir_spatial_neighbors = 4u, .restir_temporal_reuse = true},
       is_cpu ? 48u : 64u, 0.12},
      {"nrc", {.plugin_name = "nrc", .nrc_mode = 0u}, is_cpu ? 48u : 64u, 0.15},
      {"path_cached_nrc",
       {.plugin_name = "path", .nrc_mode = 0u, .use_nrc = true},
       is_cpu ? 48u : 64u, 0.15},
  };
}

[[nodiscard]] c::SceneSnapshot make_backlit_slab_scene(
    c::ShaderGraph slab_shader,
    std::shared_ptr<std::vector<float>> tables = {}) {
  c::SceneSnapshot snap;
  snap.measured_brdf_tables = std::move(tables);
  snap.materials.emplace(
      c::MaterialId{10u},
      c::MaterialDesc{.name = "BlackBg",
                      .shader = cornell::background_graph({0.0f, 0.0f, 0.0f}, 0.0f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  snap.world_shader = c::MaterialId{10u};
  snap.world_sampling = c::WorldSampling::none;

  snap.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "Slab",
                      .shader = std::move(slab_shader),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  snap.materials.emplace(
      c::MaterialId{2u},
      c::MaterialDesc{.name = "RearLight",
                      .shader = cornell::emission_graph({1.0f, 1.0f, 1.0f}, 24.0f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 2u}});
  snap.materials.emplace(
      c::MaterialId{3u},
      c::MaterialDesc{.name = "CavityWall",
                      .shader = cornell::diffuse_graph({0.70f, 0.70f, 0.70f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 3u}});

  snap.geometries.emplace(
      c::GeometryId{1u},
      make_closed_box({0.0f, 0.0f, 0.0f}, {2.0f, 2.0f, 0.04f}, c::MaterialId{1u}));
  snap.geometries.emplace(
      c::GeometryId{2u},
      make_closed_box({0.0f, 0.0f, -0.35f}, {0.45f, 0.45f, 0.08f}, c::MaterialId{2u}));
  snap.geometries.emplace(
      c::GeometryId{3u},
      make_inward_box_cavity(-1.8f, 1.8f, -1.8f, 1.8f, -0.75f, -0.041f,
                             c::MaterialId{3u}, true));

  snap.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});
  snap.instances.emplace(
      c::InstanceId{2u},
      c::InstanceDesc{.geometry = c::GeometryId{2u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 1u}});
  snap.instances.emplace(
      c::InstanceId{3u},
      c::InstanceDesc{.geometry = c::GeometryId{3u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 2u}});

  const auto cam = make_ortho_camera(1.6f, 2.0f);
  snap.cameras.emplace(c::CameraId{1u}, cam);
  snap.active_camera = c::CameraId{1u};
  return snap;
}

void run_parity_suite(
    b::Engine &engine, const c::SceneSnapshot &snap,
    std::uint32_t w, std::uint32_t h,
    std::uint32_t max_bounces, std::uint32_t pt_spp,
    bool check_chromatic_order, bool is_cpu, std::string_view suite_name,
    std::string &failures) {
  const auto compiled = engine.compile_scene(snap);
  require(compiled.ok() && compiled.scene != nullptr,
          std::string{suite_name} + ": compile_scene failed");
  const auto &cam = snap.cameras.at(*snap.active_camera);
  const auto ref = render_stats(
      engine, *compiled.scene, cam, w, h, {.plugin_name = "path"},
      pt_spp, 100u, max_bounces, is_cpu, std::string{suite_name} + "_path");
  require(ref.mean_lum > 0.02,
          std::string{suite_name} + ": reference path luminance unexpectedly low " +
              std::to_string(ref.mean_lum));
  if (check_chromatic_order) {
    require(ref.mean_rgb[2] > 1.0e-3 &&
                ref.mean_rgb[0] > 1.4 * ref.mean_rgb[2] &&
                ref.mean_rgb[0] > ref.mean_rgb[1] &&
                ref.mean_rgb[1] > ref.mean_rgb[2],
            std::string{suite_name} + ": reference path lost chromatic R>G>B>0 order");
  }

  std::uint32_t seed = 300u;
  for (const auto &sp : custom_integrator_specs(is_cpu)) {
    const auto got = render_stats(
        engine, *compiled.scene, cam, w, h, sp.cfg,
        sp.spp, ++seed, max_bounces, is_cpu, std::string{suite_name} + "_" + sp.name);
    const double rel = std::abs(got.mean_lum - ref.mean_lum) / std::max(ref.mean_lum, 1.0e-5);
    bool ok = (rel <= sp.rel_tol) && (got.mean_lum > 0.01);
    if (check_chromatic_order) {
      ok = ok && (got.mean_rgb[2] > 1.0e-3) && (got.mean_rgb[0] > 1.3 * got.mean_rgb[2]) &&
           (got.mean_rgb[0] > got.mean_rgb[1]) && (got.mean_rgb[1] > got.mean_rgb[2]);
    }
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << suite_name << "/" << sp.name
              << ": rgb=(" << got.mean_rgb[0] << "," << got.mean_rgb[1] << "," << got.mean_rgb[2]
              << ") lum=" << got.mean_lum << " (ref " << ref.mean_lum
              << ", rel=" << rel << ")\n";
    if (!ok) {
      if (!failures.empty()) { failures += "; "; }
      failures += std::string{suite_name} + "/" + sp.name +
                  " (lum=" + std::to_string(got.mean_lum) +
                  ", ref=" + std::to_string(ref.mean_lum) + ", rel=" + std::to_string(rel) + ")";
    }
  }
}

void check_backlit_translucency(b::Engine &engine, bool is_cpu, std::string &failures) {
  constexpr std::uint32_t kDim = 16u;
  const auto rw_snap = make_backlit_slab_scene(make_classic_bssrdf_shader(
      "RANDOM_WALK", {0.90f, 0.55f, 0.35f}, {0.35f, 0.12f, 0.04f}, 1.0f, 1.4f, 0.0f, 0.0f));
  run_parity_suite(engine, rw_snap, kDim, kDim, 3u, is_cpu ? 96u : 192u,
                   true, is_cpu, "backlit_random_walk", failures);

  const auto skin_snap = make_backlit_slab_scene(make_classic_bssrdf_shader(
      "RANDOM_WALK_SKIN", {0.88f, 0.52f, 0.32f}, {0.35f, 0.12f, 0.04f}, 1.0f, 1.4f, 0.25f, 0.3f));
  run_parity_suite(engine, skin_snap, kDim, kDim, 3u, is_cpu ? 96u : 192u,
                   true, is_cpu, "backlit_random_walk_skin", failures);

  const auto burley_snap = make_backlit_slab_scene(make_classic_bssrdf_shader(
      "BURLEY", {0.90f, 0.65f, 0.45f}, {1.50f, 0.65f, 0.25f}, 1.0f, 1.4f, 0.0f, 0.0f));
  run_parity_suite(engine, burley_snap, kDim, kDim, 3u, is_cpu ? 96u : 192u,
                   true, is_cpu, "backlit_burley", failures);

  auto table = std::make_shared<std::vector<float>>(
      psycles::scene::beam_diffusion::make_table(1.4f, 0.0f, true));
  const auto beam_snap = make_backlit_slab_scene(
      make_beam_diffusion_shader(1u, 1.4f, {0.85f, 0.55f, 0.30f}, {0.25f, 0.12f, 0.05f}),
      std::move(table));
  run_parity_suite(engine, beam_snap, kDim, kDim, 3u, is_cpu ? 96u : 192u,
                   true, is_cpu, "backlit_beam_diffusion", failures);
}

void check_mixed_glossy_bssrdf_box(b::Engine &engine, bool is_cpu, std::string &failures) {
  constexpr std::uint32_t kDim = 20u;
  c::SceneSnapshot snap;
  snap.materials.emplace(
      c::MaterialId{10u},
      c::MaterialDesc{.name = "BlackBg",
                      .shader = cornell::background_graph({0.0f, 0.0f, 0.0f}, 0.0f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  snap.world_shader = c::MaterialId{10u};
  snap.world_sampling = c::WorldSampling::none;

  snap.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "WhiteWall",
                      .shader = cornell::diffuse_graph({0.72f, 0.72f, 0.72f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  snap.materials.emplace(
      c::MaterialId{2u},
      c::MaterialDesc{.name = "CeilingLight",
                      .shader = cornell::emission_graph({1.0f, 0.95f, 0.88f}, 18.0f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 2u}});
  snap.materials.emplace(
      c::MaterialId{3u},
      c::MaterialDesc{.name = "MixedPrincipledSSS",
                      .shader = make_mixed_principled_bssrdf_shader(),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 3u}});

  snap.geometries.emplace(
      c::GeometryId{1u},
      make_inward_box_cavity(-1.5f, 1.5f, -1.2f, 1.2f, -1.5f, 1.5f, c::MaterialId{1u}));
  snap.geometries.emplace(
      c::GeometryId{2u},
      cornell::make_quad({{{-0.45f, 1.18f, -0.45f}, {0.45f, 1.18f, -0.45f},
                           {0.45f, 1.18f, 0.45f}, {-0.45f, 1.18f, 0.45f}}},
                         c::MaterialId{2u}));
  snap.geometries.emplace(
      c::GeometryId{3u},
      make_closed_box({0.0f, -0.25f, 0.0f}, {0.48f, 0.48f, 0.48f}, c::MaterialId{3u}));

  snap.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});
  snap.instances.emplace(
      c::InstanceId{2u},
      c::InstanceDesc{.geometry = c::GeometryId{2u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 1u}});
  snap.instances.emplace(
      c::InstanceId{3u},
      c::InstanceDesc{.geometry = c::GeometryId{3u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 2u}});

  const auto cam = make_persp_camera(kDim, kDim, {0.0f, 0.1f, 1.40f}, 0.9f);
  snap.cameras.emplace(c::CameraId{1u}, cam);
  snap.active_camera = c::CameraId{1u};

  run_parity_suite(engine, snap, kDim, kDim, 3u, is_cpu ? 96u : 192u,
                   false, is_cpu, "mixed_principled_coat_bssrdf", failures);
}

void check_bumped_bssrdf_and_mlt_determinism(
    b::Engine &engine, bool is_cpu, std::string &failures) {
  constexpr std::uint32_t kDim = 20u;
  auto make_grazing_scene = [](bool bumped) {
    c::SceneSnapshot snap;
    snap.materials.emplace(
        c::MaterialId{10u},
        c::MaterialDesc{.name = "BlackBg",
                        .shader = cornell::background_graph({0.0f, 0.0f, 0.0f}, 0.0f),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
    snap.world_shader = c::MaterialId{10u};
    snap.world_sampling = c::WorldSampling::none;

    snap.materials.emplace(
        c::MaterialId{1u},
        c::MaterialDesc{.name = bumped ? "BumpedSSS" : "FlatSSS",
                        .shader = make_classic_bssrdf_shader(
                            "RANDOM_WALK", {0.85f, 0.65f, 0.50f}, {0.20f, 0.12f, 0.06f},
                            1.0f, 1.4f, 0.0f, 0.0f, bumped),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
    snap.materials.emplace(
        c::MaterialId{2u},
        c::MaterialDesc{.name = "GrazingLight",
                        .shader = cornell::emission_graph({1.0f, 0.95f, 0.90f}, 28.0f),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = 2u}});

    snap.geometries.emplace(
        c::GeometryId{1u},
        make_closed_box({0.0f, 0.0f, 0.0f}, {2.0f, 2.0f, 0.10f}, c::MaterialId{1u}));
    snap.geometries.emplace(
        c::GeometryId{2u},
        make_closed_box({0.75f, 0.75f, 0.32f}, {0.30f, 0.30f, 0.06f}, c::MaterialId{2u}));

    snap.instances.emplace(
        c::InstanceId{1u},
        c::InstanceDesc{.geometry = c::GeometryId{1u},
                        .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});
    snap.instances.emplace(
        c::InstanceId{2u},
        c::InstanceDesc{.geometry = c::GeometryId{2u},
                        .source_metadata = c::InstanceSourceMetadata{.object_index = 1u}});

    const auto cam = make_ortho_camera(1.6f, 2.0f);
    snap.cameras.emplace(c::CameraId{1u}, cam);
    snap.active_camera = c::CameraId{1u};
    return snap;
  };

  const auto bumped_snap = make_grazing_scene(true);
  run_parity_suite(engine, bumped_snap, kDim, kDim, 3u, is_cpu ? 96u : 192u,
                   false, is_cpu, "bumped_bssrdf", failures);

  const auto compiled = engine.compile_scene(bumped_snap);
  require(compiled.ok() && compiled.scene != nullptr, "mlt determinism compile failed");
  const auto &cam = bumped_snap.cameras.at(*bumped_snap.active_camera);
  const std::uint32_t boot = is_cpu ? 256u : 1024u;
  const std::uint32_t chains = is_cpu ? 32u : 64u;
  for (const char *mlt_name : {"pssmlt", "mmlt"}) {
    // 1. Single-chain exact bit-identity (zero cross-chain atomic contention).
    {
      const c::IntegratorConfig cfg_single{
          .plugin_name = mlt_name,
          .mlt_bootstrap_samples = boot,
          .mlt_num_chains = 1u};
      const auto a1 = render_stats(
          engine, *compiled.scene, cam, kDim, kDim, cfg_single, 4u, 777u, 3u, is_cpu,
          std::string{mlt_name} + "_det_1c_a");
      const auto b1 = render_stats(
          engine, *compiled.scene, cam, kDim, kDim, cfg_single, 4u, 777u, 3u, is_cpu,
          std::string{mlt_name} + "_det_1c_b");
      double max_diff = 0.0;
      for (std::size_t i = 0u; i < a1.rgba.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(static_cast<double>(a1.rgba[i]) -
                                               static_cast<double>(b1.rgba[i])));
      }
      const bool ok = (max_diff == 0.0);
      std::cout << (ok ? "[PASS] " : "[FAIL] ") << "mlt_determinism_1chain/" << mlt_name
                << ": max_diff=" << max_diff << '\n';
      if (!ok) {
        if (!failures.empty()) { failures += "; "; }
        failures += std::string{mlt_name} + " 1-chain not bit-identical (diff=" +
                    std::to_string(max_diff) + ")";
      }
    }

    // 2. Multi-chain repeatability (bit-identical on CPU; strict atomic splat tol on GPU).
    {
      const c::IntegratorConfig cfg{
          .plugin_name = mlt_name,
          .mlt_bootstrap_samples = boot,
          .mlt_num_chains = chains};
      const auto run_a = render_stats(
          engine, *compiled.scene, cam, kDim, kDim, cfg, 32u, 777u, 3u, is_cpu,
          std::string{mlt_name} + "_det_a");
      const auto run_b = render_stats(
          engine, *compiled.scene, cam, kDim, kDim, cfg, 32u, 777u, 3u, is_cpu,
          std::string{mlt_name} + "_det_b");
      double max_rgb_diff = 0.0;
      double max_alpha_diff = 0.0;
      std::size_t rgb_outliers = 0u;
      for (std::size_t i = 0u; i < run_a.rgba.size(); ++i) {
        const double va = static_cast<double>(run_a.rgba[i]);
        const double vb = static_cast<double>(run_b.rgba[i]);
        const double diff = std::abs(va - vb);
        if ((i & 3u) == 3u) {
          max_alpha_diff = std::max(max_alpha_diff, diff);
        } else {
          max_rgb_diff = std::max(max_rgb_diff, diff);
          const double bound = 1.0e-5 + 2.0e-5 * std::max(std::abs(va), std::abs(vb));
          if (diff > bound) { ++rgb_outliers; }
        }
      }
      const bool ok = is_cpu
                          ? (max_rgb_diff == 0.0 && max_alpha_diff == 0.0)
                          : (max_alpha_diff == 0.0 && rgb_outliers == 0u && max_rgb_diff <= 5.0e-4);
      std::cout << (ok ? "[PASS] " : "[FAIL] ") << "mlt_determinism/" << mlt_name
                << ": max_rgb_diff=" << max_rgb_diff << " max_alpha_diff=" << max_alpha_diff
                << " outliers=" << rgb_outliers << '\n';
      if (!ok) {
        if (!failures.empty()) { failures += "; "; }
        failures += std::string{mlt_name} + ": same-seed BSSRDF render diverged (max_rgb_diff=" +
                    std::to_string(max_rgb_diff) + ", outliers=" +
                    std::to_string(rgb_outliers) + ", max_alpha_diff=" +
                    std::to_string(max_alpha_diff) + ")";
      }
    }
  }
}

void check_joined_surface_continuation(Device &device, bool is_cpu) {
  auto snap = make_backlit_slab_scene(make_classic_bssrdf_shader(
      "RANDOM_WALK_SKIN", {0.88f, 0.52f, 0.32f}, {0.35f, 0.12f, 0.04f},
      1.0f, 1.4f, 0.25f, 0.3f));
  // The closed transparent medium sits between the camera and the slab.
  // Its nonzero instance exercises the continuation's self-exclusion index.
  // The skin entry separately consumes the original incoming direction.
  for (std::uint32_t i = 4u; i <= 11u; ++i) {
    const bool shell = i == 4u;
    const c::MaterialId material{100u + i};
    snap.materials.emplace(
        material, c::MaterialDesc{
                      .name = "Layer" + std::to_string(i),
                      .shader = shell ? volume_path_fixture::volume_boundary_shader() :
                                        cornell::diffuse_graph({0.06f * i, 0.45f, 0.35f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = i}});
    const c::GeometryId geometry{100u + i};
    const auto x = shell ? 0.0f : 10.0f * i;
    snap.geometries.emplace(
        geometry, make_closed_box({x, 0.0f, 0.25f}, {1.25f, 1.25f, 0.05f}, material));
    snap.instances.emplace(
        c::InstanceId{100u + i},
        c::InstanceDesc{.geometry = geometry,
                        .source_metadata = c::InstanceSourceMetadata{.object_index = i - 1u}});
  }
  const auto run = [&](bool shared, bool collect) {
    b::Engine engine{Device{device.impl_shared()},
                     {.scheduler = b::PathScheduler::wavefront_staged,
                      .wavefront_frame_capacity = 256u,
                      .parallel_surface_tasks = shared,
                      .tuning = {.surface_bucket_mode = b::SurfaceBucketMode::large_only,
                                 .surface_bucket_max_shaders = 8u,
                                 .wavefront_collect_intersect = collect,
                                 .post_closure_order = true}}};
    const auto compiled = engine.compile_scene(snap);
    require(compiled.ok() && compiled.scene != nullptr,
            "Could not compile the multi-material slab");
    const auto &camera = snap.cameras.at(*snap.active_camera);
    return render_stats(engine, *compiled.scene, camera, 17u, 13u,
                        {.plugin_name = "path"}, 8u, 100u, 4u, is_cpu,
                        collect ? "collected_rays" :
                        shared ? "joined_surface" : "local_surface");
  };
  const auto local = run(false, false);
  const auto joined = run(true, false);
  const auto collected = run(true, true);
  require(joined.rgba.size() == local.rgba.size() &&
              collected.rgba.size() == local.rgba.size(),
          "Lost pixels when gathering visibility rays");
  require(local.mean_lum > 0.001, "Unlit subsurface entry reference");
  for (std::size_t i = 0u; i < local.rgba.size(); ++i) {
    const auto diff = std::abs(joined.rgba[i] - local.rgba[i]);
    require(diff <= 2.0e-5f * std::max(1.0f, std::abs(local.rgba[i])),
            "Joined surface differed at component " + std::to_string(i) +
                " by " + std::to_string(diff));
    const auto gathered_diff = std::abs(collected.rgba[i] - joined.rgba[i]);
    require(gathered_diff <= 2.0e-5f * std::max(1.0f, std::abs(joined.rgba[i])),
            "Collected visibility differed at component " + std::to_string(i) +
                " by " + std::to_string(gathered_diff));
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    Context context{argv[0]};
    const std::string backend = argc > 1 ? argv[1] : "fallback";
    Device device = context.create_device(backend);
    const bool is_cpu = psycles::platform::execution_policy(device).is_scalar_cpu();
    if (argc > 2 && std::string_view{argv[2]} == "--joined-surface") {
      check_joined_surface_continuation(device, is_cpu);
      std::cout << "[PASS] joined_surface (" << backend << ")\n";
      return 0;
    }
    b::Engine engine{std::move(device), b::EngineConfig{}};
    std::string failures;
    check_backlit_translucency(engine, is_cpu, failures);
    check_mixed_glossy_bssrdf_box(engine, is_cpu, failures);
    check_bumped_bssrdf_and_mlt_determinism(engine, is_cpu, failures);
    require(failures.empty(), failures);
    std::cout << "[PASS] luisa_custom_integrators_bssrdf (" << backend << ")\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL luisa_custom_integrators_bssrdf: " << e.what() << '\n';
    return 1;
  }
}
