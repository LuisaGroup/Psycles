#include "cornell_scene.h"
#include "custom_integrator_replay_fixture.h"

#include <psycles/bridge/blender/import/scene.h>
#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/io/image.h>
#include <psycles/platform/device_execution.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

#include <luisa/runtime/context.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

namespace b = psycles::render;
namespace c = psycles::scene;
namespace nc = psycles::compiler::node_type;
namespace cornell = psycles::test_support::cornell;
namespace cr = psycles::test_support::custom_replay;
using psycles::Vec2f;
using psycles::Vec3f;

void check_req(bool cond, std::string_view msg) {
  if (!cond) {
    throw std::runtime_error{std::string{msg}};
  }
}

void add_failure(std::vector<std::string> &failures, std::string_view msg) {
  std::cerr << "[FAIL] " << msg << '\n';
  failures.emplace_back(msg);
}

[[nodiscard]] c::TriangleMeshDesc make_quad_n(
    std::array<Vec3f, 4u> pts, Vec3f desired_n, c::MaterialId mat_id) {
  auto cross3 = [](Vec3f a, Vec3f b) -> Vec3f {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
  };
  auto dot3 = [](Vec3f a, Vec3f b) -> float { return a.x * b.x + a.y * b.y + a.z * b.z; };
  const Vec3f e1{pts[1].x - pts[0].x, pts[1].y - pts[0].y, pts[1].z - pts[0].z};
  const Vec3f e2{pts[2].x - pts[0].x, pts[2].y - pts[0].y, pts[2].z - pts[0].z};
  Vec3f ng = cross3(e1, e2);
  if (dot3(ng, desired_n) < 0.0f) {
    std::swap(pts[1], pts[3]);
    ng = {-ng.x, -ng.y, -ng.z};
  }
  const float len = std::sqrt(std::max(dot3(ng, ng), 1.0e-20f));
  ng = {ng.x / len, ng.y / len, ng.z / len};
  c::TriangleMeshDesc m;
  m.positions.assign(pts.begin(), pts.end());
  m.normals = {c::MeshAttributeDomain::point, {ng, ng, ng, ng}};
  m.uv = {c::MeshAttributeDomain::corner,
          {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f},
           {0.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}}};
  m.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
  m.material_slots = {mat_id};
  m.triangle_material_slots = {0u, 0u};
  return m;
}

void add_mat(c::SceneSnapshot &s, std::uint32_t id, std::string name,
             c::ShaderGraph graph, std::uint32_t &shader_idx,
             c::EmissionSampling es = c::EmissionSampling::automatic) {
  s.materials.emplace(
      c::MaterialId{id},
      c::MaterialDesc{.name = std::move(name),
                      .shader = std::move(graph),
                      .emission_sampling = es,
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
}

void add_mesh_inst(c::SceneSnapshot &s, std::uint32_t &id_seq,
                   c::TriangleMeshDesc mesh,
                   std::uint8_t vis = c::all_ray_visibility) {
  const std::uint32_t id = id_seq++;
  s.geometries.emplace(c::GeometryId{id}, std::move(mesh));
  s.instances.emplace(
      c::InstanceId{id},
      c::InstanceDesc{.geometry = c::GeometryId{id},
                      .visibility_mask = vis,
                      .source_metadata = c::InstanceSourceMetadata{.object_index = id - 1u}});
}

[[nodiscard]] c::SceneSnapshot make_base_ortho_scene(
    std::uint32_t &shader_idx, Vec3f bg_color = {0.0f, 0.0f, 0.0f},
    float bg_strength = 0.0f, c::WorldSampling bg_samp = c::WorldSampling::none,
    float ortho_scale = 2.0f, float cam_z = 3.0f) {
  c::SceneSnapshot s;
  add_mat(s, 100u, "World", cornell::background_graph(bg_color, bg_strength), shader_idx);
  s.world_shader = c::MaterialId{100u};
  s.world_sampling = bg_samp;
  psycles::Mat4f cam_tfm;
  cam_tfm.elements[14] = cam_z;
  s.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::orthographic,
                    .transform = cam_tfm,
                    .orthographic_scale = ortho_scale});
  s.active_camera = c::CameraId{1u};
  return s;
}

[[nodiscard]] c::ShaderGraph make_transparent_shader(Vec3f color) {
  c::ShaderGraph g;
  const auto tr = g.add_node(nc::transparent_bsdf, "Trans");
  check_req(g.set_input(tr, "Color", c::SocketValue::color(color)), "transparent Color");
  g.set_root(c::ShaderDomain::surface, c::OutputRef{tr, "Closure"});
  return g;
}

[[nodiscard]] c::ShaderGraph make_ao_diffuse_shader(float distance, std::uint32_t samples) {
  c::ShaderGraph g;
  const auto ao = g.add_node(nc::ambient_occlusion, "AO");
  const auto comb = g.add_node(nc::combine_color, "CombAO");
  const auto diff = g.add_node(nc::diffuse_bsdf, "AODiff");
  check_req(g.set_property(ao, "Samples", c::SocketValue::unsigned_integer(samples)) &&
                g.set_input(ao, "Distance", c::SocketValue::floating(distance)) &&
                g.set_property(comb, "Mode", c::SocketValue::string("RGB")) &&
                g.connect({ao, "AO"}, comb, "R") &&
                g.connect({ao, "AO"}, comb, "G") &&
                g.connect({ao, "AO"}, comb, "B") &&
                g.connect({comb, "Color"}, diff, "Color") &&
                g.set_input(diff, "Roughness", c::SocketValue::floating(0.0f)),
            "ao diffuse graph");
  g.set_root(c::ShaderDomain::surface, c::OutputRef{diff, "Closure"});
  return g;
}

[[nodiscard]] c::ShaderGraph make_bevel_diffuse_shader(
    Vec3f color, float radius, std::uint32_t samples) {
  c::ShaderGraph g;
  const auto bev = g.add_node(nc::bevel, "Bevel");
  const auto diff = g.add_node(nc::diffuse_bsdf, "BevDiff");
  check_req(g.set_property(bev, "Samples", c::SocketValue::unsigned_integer(samples)) &&
                g.set_input(bev, "Radius", c::SocketValue::floating(radius)) &&
                g.set_input(diff, "Color", c::SocketValue::color(color)) &&
                g.set_input(diff, "Roughness", c::SocketValue::floating(0.0f)) &&
                g.connect({bev, "Normal"}, diff, "Normal"),
            "bevel diffuse graph");
  g.set_root(c::ShaderDomain::surface, c::OutputRef{diff, "Closure"});
  return g;
}

[[nodiscard]] auto compile_checked(
    b::Engine &engine, const c::SceneSnapshot &scene, std::string_view label) {
  auto comp = engine.compile_scene(scene);
  if (!comp.ok() || comp.scene == nullptr) {
    std::ostringstream oss;
    oss << label << " compile failed";
    for (const auto &d : comp.diagnostics) {
      oss << " | " << d.message;
    }
    throw std::runtime_error{oss.str()};
  }
  return comp;
}

[[nodiscard]] c::ShaderGraph make_uv_spectral_node_diffuse_shader(
    bool use_blackbody, bool use_v_axis, float scale, float offset) {
  c::ShaderGraph g;
  const auto tc = g.add_node(nc::texture_coordinate, "TC");
  const auto p2v = g.add_node(nc::point_to_vector, "PointToVec");
  const auto v2c = g.add_node(nc::vector_to_color, "VecToColor");
  const auto sep = g.add_node(nc::separate_xyz, "SepUV");
  const auto m = g.add_node(nc::math, "ScaleAdd");
  const auto node = g.add_node(use_blackbody ? nc::blackbody : nc::wavelength,
                               use_blackbody ? "Blackbody" : "Wavelength");
  const auto diff = g.add_node(nc::diffuse_bsdf, "SpecDiff");
  check_req(g.connect({tc, "UV"}, p2v, "Point") &&
                g.connect({p2v, "Vector"}, v2c, "Vector") &&
                g.connect({v2c, "Color"}, sep, "Vector") &&
                g.set_property(m, "Operation", c::SocketValue::string("MULTIPLY_ADD")) &&
                g.connect({sep, use_v_axis ? "Y" : "X"}, m, "A") &&
                g.set_input(m, "B", c::SocketValue::floating(scale)) &&
                g.set_input(m, "C", c::SocketValue::floating(offset)) &&
                g.connect({m, "Value"}, node, use_blackbody ? "Temperature" : "Wavelength") &&
                g.connect({node, "Color"}, diff, "Color") &&
                g.set_input(diff, "Roughness", c::SocketValue::floating(0.0f)),
            "dynamic spectral node diffuse graph");
  g.set_root(c::ShaderDomain::surface, c::OutputRef{diff, "Closure"});
  return g;
}

struct ImageResult {
  std::uint32_t w{};
  std::uint32_t h{};
  std::vector<float> rgba;
  double mean_lum{};
  float min_rgb{};
  float max_rgb{};
};

struct RoiStats {
  std::array<double, 3u> mean_rgb{};
  double mean_lum{};
  float min_rgb{};
  float max_rgb{};
};

[[nodiscard]] RoiStats roi_stats(
    const ImageResult &img, std::uint32_t x0, std::uint32_t x1,
    std::uint32_t y0, std::uint32_t y1) {
  RoiStats r{};
  r.min_rgb = std::numeric_limits<float>::max();
  r.max_rgb = 0.0f;
  std::uint32_t n = 0u;
  for (std::uint32_t y = y0; y < y1; ++y) {
    for (std::uint32_t x = x0; x < x1; ++x) {
      const float *p = img.rgba.data() + (static_cast<std::size_t>(y) * img.w + x) * 4u;
      for (int k = 0; k < 3; ++k) {
        r.mean_rgb[k] += static_cast<double>(p[k]);
        r.min_rgb = std::min(r.min_rgb, p[k]);
        r.max_rgb = std::max(r.max_rgb, std::abs(p[k]));
      }
      ++n;
    }
  }
  const double inv = n > 0u ? 1.0 / static_cast<double>(n) : 0.0;
  for (int k = 0; k < 3; ++k) {
    r.mean_rgb[k] *= inv;
  }
  r.mean_lum = 0.2126 * r.mean_rgb[0] + 0.7152 * r.mean_rgb[1] + 0.0722 * r.mean_rgb[2];
  return r;
}

struct ModeSpec {
  const char *name;
  c::IntegratorConfig cfg;
  std::uint32_t spp_scale;
  double rel_tol;
};

[[nodiscard]] std::vector<ModeSpec> custom_modes(bool is_cpu) {
  const std::uint32_t boot = is_cpu ? 2048u : 4096u;
  const std::uint32_t mmlt_chains = is_cpu ? 256u : 512u;
  const std::uint32_t veach_chains = 1024u;
  return {
      {"bdpt", {.plugin_name = "bdpt"}, 1u, 0.14},
      {"pssmlt",
       {.plugin_name = "pssmlt", .mlt_bootstrap_samples = boot * 4u, .mlt_num_chains = mmlt_chains},
       3u, 0.22},
      {"mmlt",
       {.plugin_name = "mmlt", .mlt_bootstrap_samples = boot * 4u, .mlt_num_chains = mmlt_chains},
       4u, 0.22},
      {"veach_mlt",
       {.plugin_name = "veach_mlt", .mlt_bootstrap_samples = boot * 4u, .mlt_num_chains = veach_chains},
       2u, 0.24},
      {"gdpt", {.plugin_name = "gdpt"}, 1u, 0.15},
      {"restir_pt",
       {.plugin_name = "restir_pt", .restir_spatial_rounds = 1u,
        .restir_spatial_neighbors = 4u, .restir_temporal_reuse = true},
       1u, 0.15},
      {"nrc", {.plugin_name = "nrc", .nrc_mode = 0u}, 1u, 0.16},
      {"path_cached_nrc", {.plugin_name = "path", .nrc_mode = 0u, .use_nrc = true}, 1u, 0.16},
  };
}

[[nodiscard]] c::RenderSettings make_mode_settings(
    std::uint32_t w, std::uint32_t h, const c::IntegratorConfig &cfg,
    std::uint32_t seed, bool is_cpu) {
  c::RenderSettings s;
  s.full_extent = {w, h};
  s.seed = seed;
  s.pixel_filter = c::PixelFilter::box;
  s.filter_width = 1.0f;
  s.transparent_background = false;
  s.integrator.integrator_config = cfg;
  if (cfg.plugin_name == "nrc" || cfg.use_nrc) {
    auto &ncfg = s.integrator.integrator_config;
    ncfg.nrc_train_batch_size = is_cpu ? 1024u : 2048u;
    ncfg.nrc_warmup_steps = 16u;
    ncfg.nrc_train_steps_per_pass = 4u;
    ncfg.nrc_train_suffix_bounces = 4u;
    ncfg.nrc_hash_table_log2 = is_cpu ? 13u : 14u;
  }
  s.integrator.spectrum = {.plugin_name = "srgb"};
  s.integrator.caustics_solver.clear();
  s.integrator.nee_ris_candidates = 1u;
  s.passes = {{.kind = c::PassKind::combined, .channels = 4u},
              {.kind = c::PassKind::sample_count, .channels = 1u}};
  return s;
}

[[nodiscard]] ImageResult render_mode(
    b::Engine &engine, const c::CompiledScene &compiled,
    c::RenderSettings s, std::uint32_t spp, std::string_view label) {
  auto session = engine.create_session(compiled, s);
  check_req(session != nullptr, std::string{label} + ": create_session failed");
  psycles::io::MemoryOutputSink sink;
  check_req(session->render_samples({.first = 0u, .count = spp, .offset = 0u, .total = spp}, sink),
            std::string{label} + ": render_samples failed");
  const auto *combined = sink.find(c::PassKind::combined);
  const auto *counts = sink.find(c::PassKind::sample_count);
  check_req(combined && counts &&
                combined->pixels.size() == s.full_extent.width * s.full_extent.height * 4u &&
                counts->pixels.size() == s.full_extent.width * s.full_extent.height,
            std::string{label} + ": pass buffer size mismatch");
  ImageResult out;
  out.w = s.full_extent.width;
  out.h = s.full_extent.height;
  out.rgba = combined->pixels;
  const auto full = roi_stats(out, 0u, out.w, 0u, out.h);
  out.mean_lum = full.mean_lum;
  out.min_rgb = full.min_rgb;
  out.max_rgb = full.max_rgb;
  for (std::size_t i = 0u; i < out.w * out.h; ++i) {
    check_req(counts->pixels[i] == static_cast<float>(spp),
              std::string{label} + ": SampleCount mismatch");
    for (int ch = 0; ch < 4; ++ch) {
      check_req(std::isfinite(out.rgba[i * 4u + ch]),
                std::string{label} + ": non-finite pixel value");
    }
  }
  return out;
}

struct ZeroRoiChecker {
  b::Engine &engine;
  const c::CompiledScene &compiled;
  const c::RenderSettings &settings;
  std::uint32_t spp;
  std::string_view tag;
  const ModeSpec &mode;
  const ImageResult &got;
  mutable std::optional<ImageResult> gdpt_primal;

  void operator()(std::string_view roi_label,
                  std::uint32_t x0, std::uint32_t x1,
                  std::uint32_t y0, std::uint32_t y1,
                  std::string_view err_msg) const {
    const auto stats = roi_stats(got, x0, x1, y0, y1);
    if (mode.cfg.plugin_name != "gdpt") {
      check_req(stats.max_rgb < 1.0e-4f,
                std::string{err_msg} + " (max=" + std::to_string(stats.max_rgb) + ")");
      return;
    }
    check_req(stats.max_rgb < 0.08f,
              std::string{err_msg} + " [gdpt poisson] (max=" + std::to_string(stats.max_rgb) + ")");
    if (!gdpt_primal.has_value()) {
      auto ps = settings;
      ps.integrator.integrator_config.gdpt_reconstruct_mode = 2u;
      gdpt_primal = render_mode(
          engine, compiled, ps, spp, std::string{tag} + "_gdpt_primal");
    }
    const auto pstats = roi_stats(*gdpt_primal, x0, x1, y0, y1);
    check_req(pstats.max_rgb < 1.0e-4f,
              std::string{err_msg} + " [gdpt primal " + std::string{roi_label} +
                  "] (max=" + std::to_string(pstats.max_rgb) + ")");
  }
};

template<typename ApplyFn, typename CheckFn>
void run_all_modes(
    b::Engine &engine, const c::CompiledScene &compiled,
    std::uint32_t w, std::uint32_t h, std::uint32_t base_spp,
    bool is_cpu, std::string_view tag,
    ApplyFn &&apply_settings, CheckFn &&check_case,
    std::vector<std::string> &failures) {
  const std::uint32_t ref_spp = (base_spp * 4u > 256u) ? (base_spp * 4u) : 256u;
  auto ref_s = make_mode_settings(w, h, {.plugin_name = "path"}, 100u, is_cpu);
  apply_settings(ref_s);
  const ImageResult ref = render_mode(
      engine, compiled, ref_s, ref_spp, std::string{tag} + "_path");

  std::uint32_t seed = 200u;
  for (const auto &m : custom_modes(is_cpu)) {
    try {
      auto s = make_mode_settings(w, h, m.cfg, ++seed, is_cpu);
      apply_settings(s);
      const std::uint32_t spp = base_spp * m.spp_scale;
      const ImageResult got = render_mode(
          engine, compiled, s, spp, std::string{tag} + "_" + m.name);
      if constexpr (std::is_invocable_v<CheckFn, const ModeSpec &, const ImageResult &,
                                       const ImageResult &, const ZeroRoiChecker &>) {
        const ZeroRoiChecker assert_zero_roi{engine, compiled, s, spp, tag, m, got, std::nullopt};
        check_case(m, ref, got, assert_zero_roi);
      } else {
        check_case(m, ref, got);
      }
      std::cout << "[PASS] " << tag << "/" << m.name
                << " mean_lum=" << got.mean_lum << " ref=" << ref.mean_lum << '\n';
    } catch (const std::exception &e) {
      add_failure(failures, std::string{tag} + "/" + m.name + ": " + e.what());
    }
  }
}

void assert_rel_lum(
    std::string_view sublabel, double got_lum, double ref_lum, double rel_tol) {
  const double rel = std::abs(got_lum - ref_lum) / std::max(ref_lum, 1.0e-4);
  if (rel > rel_tol) {
    std::ostringstream oss;
    oss << sublabel << ": lum=" << got_lum << " ref=" << ref_lum
        << " rel=" << rel << " > tol=" << rel_tol;
    throw std::runtime_error{oss.str()};
  }
}

// Subcase 1A: maximum_bounces = 0 with maximum_bounces_include_direct = true vs false.
void test_max_zero_include_direct(
    b::Engine &engine, bool is_cpu, std::vector<std::string> &failures) {
  std::cout << "[Subcase 1A] maximum_bounces=0 include_direct parity...\n";
  std::uint32_t sidx = 0u;
  std::uint32_t gid = 1u;
  auto scene = make_base_ortho_scene(sidx);
  add_mat(scene, 1u, "Diff", cornell::diffuse_graph({0.78f, 0.78f, 0.78f}), sidx);
  add_mat(scene, 2u, "Emit", cornell::emission_graph({1.0f, 0.90f, 0.75f}, 4.0f), sidx);
  // Direct visible top emitter (rows 1..4 in top-to-bottom film) and bottom diffuse floor (rows 8..14).
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-0.9f, 0.35f, 0.0f}, {0.9f, 0.35f, 0.0f},
        {0.9f, 0.90f, 0.0f}, {-0.9f, 0.90f, 0.0f}}},
      {0.0f, 0.0f, 1.0f}, c::MaterialId{2u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-0.9f, -0.90f, 0.0f}, {0.9f, -0.90f, 0.0f},
        {0.9f, 0.15f, 0.0f}, {-0.9f, 0.15f, 0.0f}}},
      {0.0f, 0.0f, 1.0f}, c::MaterialId{1u}));
  // Large out-of-FOV area light at z=+1.5 illuminating the diffuse floor.
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.4f, -2.4f, 1.5f}, {1.4f, -2.4f, 1.5f},
        {1.4f, -1.1f, 1.5f}, {-1.4f, -1.1f, 1.5f}}},
      {0.0f, 0.0f, -1.0f}, c::MaterialId{2u}));

  const auto comp = compile_checked(engine, scene, "1A");

  for (bool include_direct : {false, true}) {
    const std::string tag = include_direct ? "max0_inc_direct" : "max0_default";
    run_all_modes(
        engine, *comp.scene, 16u, 16u, 32u, is_cpu, tag,
        [&](c::RenderSettings &s) {
          s.integrator.max_bounces = 0u;
          s.integrator.diffuse_bounces = 4u;
          s.integrator.glossy_bounces = 4u;
          s.integrator.transmission_bounces = 4u;
          s.integrator.maximum_bounces_include_direct = include_direct;
        },
        [&](const ModeSpec &m, const ImageResult &ref, const ImageResult &got,
            const ZeroRoiChecker &assert_zero_roi) {
          const auto ref_top = roi_stats(ref, 2u, 14u, 1u, 5u);
          const auto got_top = roi_stats(got, 2u, 14u, 1u, 5u);
          const auto ref_bot = roi_stats(ref, 2u, 14u, 8u, 15u);
          const auto got_bot = roi_stats(got, 2u, 14u, 8u, 15u);
          check_req(ref_top.mean_lum > 1.0, "ref top emitter should stay bright");
          assert_rel_lum("top_emit", got_top.mean_lum, ref_top.mean_lum, m.rel_tol);
          if (include_direct) {
            check_req(ref_bot.max_rgb < 1.0e-4f, "ref floor should be zero for include_direct=true");
            assert_zero_roi("bot_floor", 2u, 14u, 8u, 15u,
                            "floor must be suppressed for max_bounces=0 include_direct=true");
          } else {
            check_req(ref_bot.mean_lum > 0.25, "ref floor should be lit for include_direct=false");
            assert_rel_lum("bot_floor", got_bot.mean_lum, ref_bot.mean_lum, m.rel_tol);
          }
        },
        failures);
  }
}

// Subcase 1B: diffuse_bounces = 0 vs 2 (direct lit red reflector + indirect-only white target).
void test_diffuse_bounces(
    b::Engine &engine, bool is_cpu, std::vector<std::string> &failures) {
  std::cout << "[Subcase 1B] diffuse_bounces=0 vs 2 parity...\n";
  std::uint32_t sidx = 0u;
  std::uint32_t gid = 1u;
  auto scene = make_base_ortho_scene(sidx);
  add_mat(scene, 1u, "White", cornell::diffuse_graph({0.82f, 0.82f, 0.82f}), sidx);
  add_mat(scene, 2u, "Red", cornell::diffuse_graph({0.85f, 0.12f, 0.12f}), sidx);
  add_mat(scene, 3u, "Emit", cornell::emission_graph({1.0f, 0.96f, 0.92f}, 32.0f), sidx,
          c::EmissionSampling::front);
  add_mat(scene, 4u, "Black", cornell::diffuse_graph({0.0f, 0.0f, 0.0f}), sidx);

  // Upper directly lit white wall (y in [0.15, 0.90], z=0, +Z).
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-0.9f, 0.15f, 0.0f}, {0.9f, 0.15f, 0.0f},
        {0.9f, 0.90f, 0.0f}, {-0.9f, 0.90f, 0.0f}}},
      {0.0f, 0.0f, 1.0f}, c::MaterialId{1u}));
  // Lower target (y in [-0.90, -0.15], tilted z=-0.10 -> -0.533013, geometric normal (0, 0.5, 0.866)).
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-0.9f, -0.90f, -0.10f}, {0.9f, -0.90f, -0.10f},
        {0.9f, -0.15f, -0.533013f}, {-0.9f, -0.15f, -0.533013f}}},
      {0.0f, 0.50f, 0.866025f}, c::MaterialId{1u}));
  // One-sided +Y emitter at y=0, z in [0.55, 1.25] + black plate at y=-0.002 facing -Y.
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.4f, 0.0f, 0.55f}, {1.4f, 0.0f, 0.55f},
        {1.4f, 0.0f, 1.25f}, {-1.4f, 0.0f, 1.25f}}},
      {0.0f, 1.0f, 0.0f}, c::MaterialId{3u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.5f, -0.002f, 0.53f}, {1.5f, -0.002f, 0.53f},
        {1.5f, -0.002f, 1.27f}, {-1.5f, -0.002f, 1.27f}}},
      {0.0f, -1.0f, 0.0f}, c::MaterialId{4u}));
  // Overhead red reflector ceiling (y=+1.05, z in [0.10, 1.35], -Y) lit by emitter & visible to lower.
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.6f, 1.05f, 0.10f}, {1.6f, 1.05f, 0.10f},
        {1.6f, 1.05f, 1.35f}, {-1.6f, 1.05f, 1.35f}}},
      {0.0f, -1.0f, 0.0f}, c::MaterialId{2u}));

  const auto comp = compile_checked(engine, scene, "1B");

  for (std::uint32_t db : {0u, 2u}) {
    const std::string tag = "diff_bounces_" + std::to_string(db);
    run_all_modes(
        engine, *comp.scene, 16u, 16u, (db == 0u) ? 64u : 128u, is_cpu, tag,
        [&](c::RenderSettings &s) {
          s.transparent_background = true;
          s.integrator.max_bounces = 3u;
          s.integrator.diffuse_bounces = db;
          s.integrator.glossy_bounces = 3u;
          s.integrator.transmission_bounces = 3u;
        },
        [&](const ModeSpec &m, const ImageResult &ref, const ImageResult &got,
            const ZeroRoiChecker &assert_zero_roi) {
          const auto ref_top = roi_stats(ref, 2u, 14u, 2u, 6u);
          const auto got_top = roi_stats(got, 2u, 14u, 2u, 6u);
          const auto ref_bot = roi_stats(ref, 2u, 14u, 10u, 14u);
          const auto got_bot = roi_stats(got, 2u, 14u, 10u, 14u);
          check_req(ref_top.mean_lum > 0.15, "ref upper direct wall dark");
          assert_rel_lum("upper_direct", got_top.mean_lum, ref_top.mean_lum, m.rel_tol);
          if (db == 0u) {
            check_req(ref_bot.max_rgb < 1.0e-4f, "ref indirect target should be zero at db=0");
            assert_zero_roi("lower_indirect_db0", 2u, 14u, 10u, 14u,
                            "indirect diffuse bounce leaked at diffuse_bounces=0");
          } else {
            check_req(ref_bot.mean_lum > 0.04, "ref indirect target unexpectedly dark");
            assert_rel_lum("lower_indirect_red", got_bot.mean_lum, ref_bot.mean_lum, m.rel_tol);
          }
        },
        failures);
  }
}

// Subcase 1C: glossy_bounces = 0 vs 3, reflective_caustics = false vs true, filter_glossy = 0 vs 2.
void test_glossy_caustics_and_filter(
    b::Engine &engine, bool is_cpu, std::vector<std::string> &failures) {
  std::cout << "[Subcase 1C] glossy_bounces / reflective_caustics / filter_glossy parity...\n";
  std::uint32_t sidx = 0u;
  std::uint32_t gid = 1u;
  auto scene = make_base_ortho_scene(sidx);
  add_mat(scene, 1u, "Diff", cornell::diffuse_graph({0.85f, 0.85f, 0.85f}), sidx);
  add_mat(scene, 2u, "MirrorSharp", cornell::glossy_graph({0.95f, 0.95f, 0.95f}, 0.01f), sidx);
  add_mat(scene, 3u, "MirrorCaust", cornell::glossy_graph({0.95f, 0.95f, 0.95f}, 0.045f), sidx);
  add_mat(scene, 4u, "Emit", cornell::emission_graph({1.0f, 0.95f, 0.90f}, 24.0f), sidx,
          c::EmissionSampling::front);
  add_mat(scene, 5u, "Black", cornell::diffuse_graph({0.0f, 0.0f, 0.0f}), sidx);
  add_mat(scene, 6u, "EmitCaust", cornell::emission_graph({1.0f, 0.95f, 0.90f}, 60.0f), sidx,
          c::EmissionSampling::front);

  // Upper half (y in [0.15, 0.90], z=0.38 -> -0.37, n=(0, 1/sqrt2, 1/sqrt2)): mirror reflecting overhead lit diffuse.
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-0.9f, 0.15f, 0.38f}, {0.9f, 0.15f, 0.38f},
        {0.9f, 0.90f, -0.37f}, {-0.9f, 0.90f, -0.37f}}},
      {0.0f, 0.707107f, 0.707107f}, c::MaterialId{2u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.4f, 1.55f, -0.9f}, {1.4f, 1.55f, -0.9f},
        {1.4f, 1.55f, 0.9f}, {-1.4f, 1.55f, 0.9f}}},
      {0.0f, -1.0f, 0.0f}, c::MaterialId{1u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.4f, 1.15f, 0.42f}, {1.4f, 1.15f, 0.42f},
        {1.4f, 1.15f, 1.32f}, {-1.4f, 1.15f, 1.32f}}},
      {0.0f, 1.0f, 0.0f}, c::MaterialId{4u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.5f, 1.148f, 0.40f}, {1.5f, 1.148f, 0.40f},
        {1.5f, 1.148f, 1.34f}, {-1.5f, 1.148f, 1.34f}}},
      {0.0f, -1.0f, 0.0f}, c::MaterialId{5u}));

  // Lower half: diffuse floor (z=0, y in [-0.90, -0.15], n=(0,0,1)) -> narrow MirrorCaust (x in [-0.30, 0.30], z=1.40)
  // -> asymmetric +Z EmitCaust (x in [0.35, 0.95], z=0.60, y in [-3.2,-1.35]) backed by black plate at z=0.598.
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-0.9f, -0.90f, 0.0f}, {0.9f, -0.90f, 0.0f},
        {0.9f, -0.15f, 0.0f}, {-0.9f, -0.15f, 0.0f}}},
      {0.0f, 0.0f, 1.0f}, c::MaterialId{1u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-0.30f, -2.00f, 1.40f}, {0.30f, -2.00f, 1.40f},
        {0.30f, -1.15f, 1.40f}, {-0.30f, -1.15f, 1.40f}}},
      {0.0f, 0.0f, -1.0f}, c::MaterialId{3u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{0.35f, -3.20f, 0.60f}, {0.95f, -3.20f, 0.60f},
        {0.95f, -1.35f, 0.60f}, {0.35f, -1.35f, 0.60f}}},
      {0.0f, 0.0f, 1.0f}, c::MaterialId{6u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{0.33f, -3.30f, 0.598f}, {0.97f, -3.30f, 0.598f},
        {0.97f, -1.34f, 0.598f}, {0.33f, -1.34f, 0.598f}}},
      {0.0f, 0.0f, -1.0f}, c::MaterialId{5u}));

  // Horizontal matte-black divider at y=0 isolating upper compartment (with +Y/-Y emission) from lower caustic floor.
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.6f, 0.0f, -0.5f}, {1.6f, 0.0f, -0.5f},
        {1.6f, 0.0f, 2.0f}, {-1.6f, 0.0f, 2.0f}}},
      {0.0f, -1.0f, 0.0f}, c::MaterialId{5u}));

  const auto comp = compile_checked(engine, scene, "1C");
  auto scene_fg = scene;
  for (std::uint32_t uid = 1u; uid <= 4u; ++uid) {
    scene_fg.instances.erase(c::InstanceId{uid});
    scene_fg.geometries.erase(c::GeometryId{uid});
  }
  const auto comp_fg = compile_checked(engine, scene_fg, "1C_fg");

  auto ref_fg0_s = make_mode_settings(16u, 16u, {.plugin_name = "path"}, 100u, is_cpu);
  ref_fg0_s.transparent_background = true;
  ref_fg0_s.integrator.max_bounces = 4u;
  ref_fg0_s.integrator.diffuse_bounces = 3u;
  ref_fg0_s.integrator.glossy_bounces = 3u;
  ref_fg0_s.integrator.transmission_bounces = 3u;
  ref_fg0_s.integrator.reflective_caustics = true;
  ref_fg0_s.integrator.filter_glossy = 0.0f;
  const auto ref_fg0 = render_mode(engine, *comp_fg.scene, ref_fg0_s, 256u, "fg0_ref");
  const auto fg0_bot_right = roi_stats(ref_fg0, 12u, 15u, 10u, 15u);

  struct GlossyCase {
    const char *tag;
    std::uint32_t mb;
    std::uint32_t gb;
    bool inc_direct;
    bool refl_caustics;
    float filter_glossy;
  };
  const std::array gcases{
      GlossyCase{"glossy_bounces_0", 4u, 0u, false, true, 0.0f},
      GlossyCase{"glossy_bounces_0_inc_direct_m1", 1u, 0u, true, true, 0.0f},
      GlossyCase{"refl_caustics_off", 4u, 3u, false, false, 0.0f},
      GlossyCase{"refl_caustics_on", 4u, 3u, false, true, 0.0f},
      GlossyCase{"filter_glossy_4", 4u, 3u, false, true, 4.0f},
  };
  for (const auto &gc : gcases) {
    const std::uint32_t base_spp =
        gc.inc_direct ? 64u : (!gc.refl_caustics ? 256u : 1024u);
    run_all_modes(
        engine, (gc.filter_glossy > 0.0f) ? *comp_fg.scene : *comp.scene,
        16u, 16u, base_spp, is_cpu, gc.tag,
        [&](c::RenderSettings &s) {
          s.transparent_background = true;
          s.integrator.max_bounces = gc.mb;
          s.integrator.diffuse_bounces = 3u;
          s.integrator.glossy_bounces = gc.gb;
          s.integrator.transmission_bounces = 3u;
          s.integrator.maximum_bounces_include_direct = gc.inc_direct;
          s.integrator.reflective_caustics = gc.refl_caustics;
          s.integrator.filter_glossy = gc.filter_glossy;
          if (!gc.inc_direct && gc.refl_caustics) {
            auto &icfg = s.integrator.integrator_config;
            if (icfg.plugin_name == "veach_mlt") {
              icfg.mlt_bootstrap_samples = 65536u;
              icfg.mlt_num_chains = is_cpu ? 512u : 1024u;
            } else if (icfg.plugin_name == "mmlt" || icfg.plugin_name == "pssmlt") {
              icfg.mlt_bootstrap_samples = 65536u;
            }
          }
        },
        [&](const ModeSpec &m, const ImageResult &ref, const ImageResult &got,
            const ZeroRoiChecker &assert_zero_roi) {
          const auto ref_top = roi_stats(ref, 2u, 14u, 2u, 6u);
          const auto got_top = roi_stats(got, 2u, 14u, 2u, 6u);
          const auto ref_bot_left = roi_stats(ref, 1u, 5u, 10u, 15u);
          const auto got_bot_left = roi_stats(got, 1u, 5u, 10u, 15u);
          const auto ref_bot_right = roi_stats(ref, 12u, 15u, 10u, 15u);
          const auto got_bot_right = roi_stats(got, 12u, 15u, 10u, 15u);
          if (gc.inc_direct) {
            check_req(ref_top.max_rgb < 1.0e-4f && ref_bot_left.max_rgb < 1.0e-4f &&
                          ref_bot_right.max_rgb < 1.0e-4f,
                      "ref gb=0 include_direct m1 not dark");
            assert_zero_roi("gb0_inc_top", 2u, 14u, 2u, 6u,
                            "glossy_bounces=0 include_direct=true leaked upper");
            assert_zero_roi("gb0_inc_bot_left", 1u, 5u, 10u, 15u,
                            "glossy_bounces=0 include_direct=true leaked caustic left");
            assert_zero_roi("gb0_inc_bot_right", 12u, 15u, 10u, 15u,
                            "glossy_bounces=0 include_direct=true leaked caustic right");
          } else if (gc.gb == 0u) {
            check_req(ref_top.max_rgb < 1.0e-4f, "ref gb=0 top not dark");
            assert_zero_roi("gb0_top", 2u, 14u, 2u, 6u,
                            "glossy_bounces=0 leaked cam->mirror->diffuse");
            check_req(ref_bot_left.mean_lum > 0.03,
                      "ref gb=0 include_direct=false should keep final caustic bounce");
            assert_rel_lum("gb0_caustic_left", got_bot_left.mean_lum, ref_bot_left.mean_lum,
                           std::max(m.rel_tol, 0.28));
          } else if (!gc.refl_caustics) {
            check_req(ref_top.mean_lum > 0.15, "ref cam->mirror->diff->light dark");
            check_req(ref_bot_left.max_rgb < 1.0e-4f && ref_bot_right.max_rgb < 1.0e-4f,
                      "ref caustic floor not suppressed");
            assert_rel_lum("cam_mirror_diff", got_top.mean_lum, ref_top.mean_lum, m.rel_tol);
            assert_zero_roi("refl_caust_bot_left", 1u, 5u, 10u, 15u,
                            "reflective_caustics=false leaked caustic left");
            assert_zero_roi("refl_caust_bot_right", 12u, 15u, 10u, 15u,
                            "reflective_caustics=false leaked caustic right");
          } else if (gc.filter_glossy <= 0.0f) {
            check_req(ref_top.mean_lum > 0.15 && ref_bot_left.mean_lum > 0.03,
                      "ref glossy caustics scene unexpectedly dark");
            assert_rel_lum("cam_mirror_diff", got_top.mean_lum, ref_top.mean_lum, m.rel_tol);
            assert_rel_lum("caustic_left", got_bot_left.mean_lum, ref_bot_left.mean_lum,
                           std::max(m.rel_tol, 0.28));
          } else {
            check_req(ref_top.max_rgb < 1.0e-4f && ref_bot_left.mean_lum > 0.03,
                      "ref filter_glossy caustic scene unexpectedly invalid");
            assert_zero_roi("fg_top", 2u, 14u, 2u, 6u,
                            "filter_glossy scene upper compartment not dark");
            assert_rel_lum("caustic_left", got_bot_left.mean_lum, ref_bot_left.mean_lum,
                           std::max(m.rel_tol, 0.28));
            check_req(fg0_bot_right.max_rgb < 1.0e-3f && ref_bot_right.mean_lum > 0.015,
                      "ref filter_glossy=4 did not broaden caustic into outer floor");
            if (m.cfg.plugin_name == "nrc" || m.cfg.use_nrc) {
              check_req(got_bot_right.mean_lum > 0.004,
                        "filter_glossy=4 did not broaden caustic into outer floor");
              const auto ref_floor = roi_stats(ref, 1u, 15u, 10u, 15u);
              const auto got_floor = roi_stats(got, 1u, 15u, 10u, 15u);
              assert_rel_lum("caustic_fg_floor", got_floor.mean_lum, ref_floor.mean_lum, 0.30);
            } else {
              check_req(got_bot_right.mean_lum > 0.008,
                        "filter_glossy=4 did not broaden caustic into outer floor");
              assert_rel_lum("caustic_fg_right", got_bot_right.mean_lum, ref_bot_right.mean_lum,
                             std::max(m.rel_tol, 0.30));
            }
          }
        },
        failures);
  }
}

// Subcase 1D: transmission_bounces = 0 vs 3 and refractive_caustics = false vs true.
void test_transmission_and_refractive_caustics(
    b::Engine &engine, bool is_cpu, std::vector<std::string> &failures) {
  std::cout << "[Subcase 1D] transmission_bounces / refractive_caustics parity...\n";
  std::uint32_t sidx = 0u;
  std::uint32_t gid = 1u;
  auto scene = make_base_ortho_scene(sidx);
  add_mat(scene, 1u, "Diff", cornell::diffuse_graph({0.85f, 0.85f, 0.85f}), sidx);
  add_mat(scene, 2u, "GlassDirect", cornell::glass_graph({0.98f, 0.98f, 0.98f}, 1.04f, 0.0f), sidx);
  add_mat(scene, 3u, "GlassCaust", cornell::glass_graph({0.98f, 0.98f, 0.98f}, 1.04f, 0.04f), sidx);
  add_mat(scene, 4u, "Emit", cornell::emission_graph({1.0f, 0.95f, 0.90f}, 26.0f), sidx,
          c::EmissionSampling::front);
  add_mat(scene, 5u, "Black", cornell::diffuse_graph({0.0f, 0.0f, 0.0f}), sidx);

  // Upper half: GlassDirect pane at z=+0.60 behind which an emitter lights the Diffuse wall at z=0.0.
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-0.9f, 0.15f, 0.60f}, {0.9f, 0.15f, 0.60f},
        {0.9f, 0.90f, 0.60f}, {-0.9f, 0.90f, 0.60f}}},
      {0.0f, 0.0f, 1.0f}, c::MaterialId{2u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-0.9f, 0.15f, 0.00f}, {0.9f, 0.15f, 0.00f},
        {0.9f, 0.90f, 0.00f}, {-0.9f, 0.90f, 0.00f}}},
      {0.0f, 0.0f, 1.0f}, c::MaterialId{1u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.2f, 1.15f, 0.02f}, {1.2f, 1.15f, 0.02f},
        {1.2f, 1.15f, 0.55f}, {-1.2f, 1.15f, 0.55f}}},
      {0.0f, -1.0f, 0.0f}, c::MaterialId{4u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.3f, 0.92f, 0.58f}, {1.3f, 0.92f, 0.58f},
        {1.3f, 1.25f, 0.58f}, {-1.3f, 1.25f, 0.58f}}},
      {0.0f, 0.0f, 1.0f}, c::MaterialId{5u}));

  // Lower half: diffuse floor at z=0 -> GlassCaust window at z=+1.20 (y in [-2.14,-1.11])
  // wrapping a dark sleeve around Emitter at z=+1.65 (y in [-2.08,-1.17]) so floor light MUST refract through glass.
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-0.9f, -0.90f, 0.0f}, {0.9f, -0.90f, 0.0f},
        {0.9f, -0.15f, 0.0f}, {-0.9f, -0.15f, 0.0f}}},
      {0.0f, 0.0f, 1.0f}, c::MaterialId{1u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.44f, -2.14f, 1.20f}, {1.44f, -2.14f, 1.20f},
        {1.44f, -1.11f, 1.20f}, {-1.44f, -1.11f, 1.20f}}},
      {0.0f, 0.0f, -1.0f}, c::MaterialId{3u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.38f, -2.08f, 1.65f}, {1.38f, -2.08f, 1.65f},
        {1.38f, -1.17f, 1.65f}, {-1.38f, -1.17f, 1.65f}}},
      {0.0f, 0.0f, -1.0f}, c::MaterialId{4u}));
  // Dark sleeve walls (y=-1.13, y=-2.12, x=-1.42, x=+1.42, z=1.195..1.665) sealing the emitter behind GlassCaust.
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.42f, -1.13f, 1.195f}, {1.42f, -1.13f, 1.195f},
        {1.42f, -1.13f, 1.665f}, {-1.42f, -1.13f, 1.665f}}},
      {0.0f, -1.0f, 0.0f}, c::MaterialId{5u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.42f, -2.12f, 1.665f}, {1.42f, -2.12f, 1.665f},
        {1.42f, -2.12f, 1.195f}, {-1.42f, -2.12f, 1.195f}}},
      {0.0f, 1.0f, 0.0f}, c::MaterialId{5u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.42f, -2.12f, 1.195f}, {-1.42f, -1.13f, 1.195f},
        {-1.42f, -1.13f, 1.665f}, {-1.42f, -2.12f, 1.665f}}},
      {1.0f, 0.0f, 0.0f}, c::MaterialId{5u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{1.42f, -1.13f, 1.195f}, {1.42f, -2.12f, 1.195f},
        {1.42f, -2.12f, 1.665f}, {1.42f, -1.13f, 1.665f}}},
      {-1.0f, 0.0f, 0.0f}, c::MaterialId{5u}));

  // Horizontal matte-black divider at y=0 isolating upper and lower compartments.
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.6f, 0.0f, -0.2f}, {1.6f, 0.0f, -0.2f},
        {1.6f, 0.0f, 1.8f}, {-1.6f, 0.0f, 1.8f}}},
      {0.0f, 1.0f, 0.0f}, c::MaterialId{5u}));

  const auto comp = compile_checked(engine, scene, "1D");

  struct TransCase {
    const char *tag;
    std::uint32_t mb;
    std::uint32_t tb;
    bool inc_direct;
    bool refr_caustics;
  };
  const std::array tcases{
      TransCase{"trans_bounces_0", 4u, 0u, false, true},
      TransCase{"trans_bounces_0_inc_direct_m1", 1u, 0u, true, true},
      TransCase{"refr_caustics_off", 4u, 3u, false, false},
      TransCase{"refr_caustics_on", 4u, 3u, false, true},
  };
  for (const auto &tc : tcases) {
    run_all_modes(
        engine, *comp.scene, 16u, 16u, 96u, is_cpu, tc.tag,
        [&](c::RenderSettings &s) {
          s.integrator.max_bounces = tc.mb;
          s.integrator.diffuse_bounces = 3u;
          s.integrator.glossy_bounces = 3u;
          s.integrator.transmission_bounces = tc.tb;
          s.integrator.maximum_bounces_include_direct = tc.inc_direct;
          s.integrator.refractive_caustics = tc.refr_caustics;
        },
        [&](const ModeSpec &m, const ImageResult &ref, const ImageResult &got,
            const ZeroRoiChecker &assert_zero_roi) {
          const auto ref_top = roi_stats(ref, 2u, 14u, 2u, 6u);
          const auto got_top = roi_stats(got, 2u, 14u, 2u, 6u);
          const auto ref_bot = roi_stats(ref, 2u, 14u, 10u, 15u);
          const auto got_bot = roi_stats(got, 2u, 14u, 10u, 15u);
          if (tc.inc_direct) {
            check_req(ref_top.max_rgb < 1.0e-4f && ref_bot.max_rgb < 1.0e-4f,
                      "ref tb=0 include_direct m1 not dark");
            assert_zero_roi("tb0_inc_top", 2u, 14u, 2u, 6u,
                            "transmission_bounces=0 include_direct=true leaked upper");
            assert_zero_roi("tb0_inc_bot", 2u, 14u, 10u, 15u,
                            "transmission_bounces=0 include_direct=true leaked lower");
          } else if (tc.tb == 0u) {
            check_req(ref_top.max_rgb < 1.0e-4f, "ref tb=0 top not dark");
            assert_zero_roi("tb0_top", 2u, 14u, 2u, 6u,
                            "transmission_bounces=0 leaked cam->glass->diffuse");
            check_req(ref_bot.mean_lum > 0.03,
                      "ref tb=0 include_direct=false should keep final caustic bounce");
            assert_rel_lum("tb0_refr_caustic_floor", got_bot.mean_lum, ref_bot.mean_lum,
                           std::max(m.rel_tol, 0.25));
          } else if (!tc.refr_caustics) {
            check_req(ref_top.mean_lum > 0.15, "ref cam->glass->diff->light dark");
            check_req(ref_bot.max_rgb < 1.0e-4f, "ref refractive caustic not suppressed");
            assert_rel_lum("cam_glass_diff", got_top.mean_lum, ref_top.mean_lum, m.rel_tol);
            assert_zero_roi("refr_caust_bot", 2u, 14u, 10u, 15u,
                            "refractive_caustics=false leaked caustic");
          } else {
            check_req(ref_top.mean_lum > 0.15 && ref_bot.mean_lum > 0.03,
                      "ref refractive caustics scene unexpectedly dark");
            assert_rel_lum("cam_glass_diff", got_top.mean_lum, ref_top.mean_lum, m.rel_tol);
            assert_rel_lum("refr_caustic_floor", got_bot.mean_lum, ref_bot.mean_lum,
                           std::max(m.rel_tol, 0.25));
          }
        },
        failures);
  }
}

// Subcase 2: 18 (>15) stacked transparent sheets + transparent shadow remaining budget.
void test_transparent_stack_18_and_shadow_budget(
    b::Engine &engine, bool is_cpu, std::vector<std::string> &failures) {
  std::cout << "[Subcase 2] 18 transparent sheets (>15) + shadow budget parity...\n";
  std::uint32_t sidx = 0u;
  std::uint32_t gid = 1u;
  auto scene = make_base_ortho_scene(sidx);
  add_mat(scene, 1u, "Trans95", make_transparent_shader({0.95f, 0.95f, 0.95f}), sidx);
  add_mat(scene, 2u, "Emit", cornell::emission_graph({1.0f, 0.90f, 0.78f}, 4.0f), sidx);
  scene.materials.at(c::MaterialId{2u}).emission_sampling = c::EmissionSampling::front;
  add_mat(scene, 3u, "Diff", cornell::diffuse_graph({0.85f, 0.85f, 0.85f}), sidx);
  add_mat(scene, 4u, "Black", cornell::diffuse_graph({0.0f, 0.0f, 0.0f}), sidx);

  // Strip 1 (left, x in [-0.95, -0.35]): 18 camera transparent sheets -> emitter at z=0 (+ black backplate at z=-0.02).
  for (std::uint32_t i = 0u; i < 18u; ++i) {
    const float z = 1.20f - 0.04f * static_cast<float>(i);
    add_mesh_inst(scene, gid, make_quad_n(
        {{{-0.95f, -0.8f, z}, {-0.35f, -0.8f, z},
          {-0.35f, 0.8f, z}, {-0.95f, 0.8f, z}}},
        {0.0f, 0.0f, 1.0f}, c::MaterialId{1u}));
  }
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-0.95f, -0.8f, 0.0f}, {-0.35f, -0.8f, 0.0f},
        {-0.35f, 0.8f, 0.0f}, {-0.95f, 0.8f, 0.0f}}},
      {0.0f, 0.0f, 1.0f}, c::MaterialId{2u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-0.97f, -0.82f, -0.02f}, {-0.33f, -0.82f, -0.02f},
        {-0.33f, 0.82f, -0.02f}, {-0.97f, 0.82f, -0.02f}}},
      {0.0f, 0.0f, -1.0f}, c::MaterialId{4u}));
  // Matte-black strip dividers at x=-0.30 and x=+0.30 so strips are optically isolated.
  for (float x_div : {-0.30f, 0.30f}) {
    add_mesh_inst(scene, gid, make_quad_n(
        {{{x_div, -2.05f, -0.50f}, {x_div, 0.95f, -0.50f},
          {x_div, 0.95f, 1.50f}, {x_div, -2.05f, 1.50f}}},
        {1.0f, 0.0f, 0.0f}, c::MaterialId{4u}));
  }

  // Helper: right strips use an enclosed side sleeve opening toward -Y? Wait:
  // Strip 2 (center, x in [-0.25, +0.25]): diffuse at z=0, lit by emitter at y=-1.9 facing +Y through 18 shadow sheets.
  // Strip 3 (right, x in [+0.35, +0.95]): 3 camera sheets -> diffuse at z=0, lit by emitter at y=-1.9 through 3 shadow sheets.
  auto add_lit_strip = [&](float x0, float x1, std::uint32_t n_cam, std::uint32_t n_shadow) {
    for (std::uint32_t i = 0u; i < n_cam; ++i) {
      const float z = 1.0f - 0.05f * static_cast<float>(i);
      add_mesh_inst(scene, gid, make_quad_n(
          {{{x0, -0.8f, z}, {x1, -0.8f, z}, {x1, 0.8f, z}, {x0, 0.8f, z}}},
          {0.0f, 0.0f, 1.0f}, c::MaterialId{1u}));
    }
    // Diffuse quad tilted so geometric normal faces +Z and -Y toward lower emitter.
    add_mesh_inst(scene, gid, make_quad_n(
        {{{x0, -0.8f, -0.35f}, {x1, -0.8f, -0.35f}, {x1, 0.8f, 0.35f}, {x0, 0.8f, 0.35f}}},
        {0.0f, -0.4008f, 0.9161f}, c::MaterialId{3u}));
    // Enclosed matte-black lower light sleeve (x0, x1, z=-0.45, z=1.45, y=-1.97).
    add_mesh_inst(scene, gid, make_quad_n(
        {{{x0, -2.0f, -0.46f}, {x0, -1.0f, -0.46f}, {x0, -1.0f, 1.46f}, {x0, -2.0f, 1.46f}}},
        {1.0f, 0.0f, 0.0f}, c::MaterialId{4u}));
    add_mesh_inst(scene, gid, make_quad_n(
        {{{x1, -1.0f, -0.46f}, {x1, -2.0f, -0.46f}, {x1, -2.0f, 1.46f}, {x1, -1.0f, 1.46f}}},
        {-1.0f, 0.0f, 0.0f}, c::MaterialId{4u}));
    add_mesh_inst(scene, gid, make_quad_n(
        {{{x0, -2.0f, -0.46f}, {x1, -2.0f, -0.46f}, {x1, -1.0f, -0.46f}, {x0, -1.0f, -0.46f}}},
        {0.0f, 0.0f, 1.0f}, c::MaterialId{4u}));
    add_mesh_inst(scene, gid, make_quad_n(
        {{{x0, -1.0f, 1.46f}, {x1, -1.0f, 1.46f}, {x1, -2.0f, 1.46f}, {x0, -2.0f, 1.46f}}},
        {0.0f, 0.0f, -1.0f}, c::MaterialId{4u}));
    add_mesh_inst(scene, gid, make_quad_n(
        {{{x0, -1.97f, -0.46f}, {x1, -1.97f, -0.46f}, {x1, -1.97f, 1.46f}, {x0, -1.97f, 1.46f}}},
        {0.0f, 1.0f, 0.0f}, c::MaterialId{4u}));
    for (std::uint32_t j = 0u; j < n_shadow; ++j) {
      const float y = -1.05f - 0.04f * static_cast<float>(j);
      add_mesh_inst(scene, gid, make_quad_n(
          {{{x0 + 0.01f, y, -0.44f}, {x1 - 0.01f, y, -0.44f},
            {x1 - 0.01f, y, 1.44f}, {x0 + 0.01f, y, 1.44f}}},
          {0.0f, 1.0f, 0.0f}, c::MaterialId{1u}));
    }
    add_mesh_inst(scene, gid, make_quad_n(
        {{{x0 + 0.01f, -1.95f, -0.44f}, {x1 - 0.01f, -1.95f, -0.44f},
          {x1 - 0.01f, -1.95f, 1.44f}, {x0 + 0.01f, -1.95f, 1.44f}}},
        {0.0f, 1.0f, 0.0f}, c::MaterialId{2u}));
  };
  add_lit_strip(-0.25f, 0.25f, 0u, 18u);
  add_lit_strip(0.35f, 0.95f, 3u, 3u);

  const auto comp = engine.compile_scene(scene);
  check_req(comp.ok() && comp.scene != nullptr, "Subcase 2 compile failed");

  for (std::uint32_t tb : {20u, 10u, 4u}) {
    const std::string tag = "trans_max_" + std::to_string(tb);
    run_all_modes(
        engine, *comp.scene, 16u, 16u, tb == 20u ? 96u : 24u, is_cpu, tag,
        [&](c::RenderSettings &s) {
          s.integrator.max_bounces = 2u;
          s.integrator.diffuse_bounces = 2u;
          s.integrator.transparent_max_bounces = tb;
        },
        [&](const ModeSpec &m, const ImageResult &ref, const ImageResult &got,
            const ZeroRoiChecker &assert_zero_roi) {
          const auto ref_s1 = roi_stats(ref, 1u, 4u, 2u, 14u);
          const auto got_s1 = roi_stats(got, 1u, 4u, 2u, 14u);
          const auto ref_s2 = roi_stats(ref, 7u, 9u, 2u, 14u);
          const auto got_s2 = roi_stats(got, 7u, 9u, 2u, 14u);
          const auto ref_s3 = roi_stats(ref, 12u, 15u, 2u, 14u);
          const auto got_s3 = roi_stats(got, 12u, 15u, 2u, 14u);
          if (tb == 20u) {
            check_req(ref_s1.mean_lum > 0.5 && ref_s2.mean_lum > 0.04 && ref_s3.mean_lum > 0.08,
                      "ref tb=20 expected all 3 strips transmitted");
            assert_rel_lum("strip1_18cam", got_s1.mean_lum, ref_s1.mean_lum, m.rel_tol);
            assert_rel_lum("strip2_18shadow", got_s2.mean_lum, ref_s2.mean_lum, m.rel_tol);
            assert_rel_lum("strip3_3cam_3shad", got_s3.mean_lum, ref_s3.mean_lum, m.rel_tol);
          } else if (tb == 10u) {
            check_req(ref_s1.max_rgb < 1.0e-4f && ref_s2.max_rgb < 1.0e-4f && ref_s3.mean_lum > 0.08,
                      "ref tb=10 mismatch");
            assert_zero_roi("strip1_tb10", 1u, 4u, 2u, 14u, "tb=10 leaked 18 camera sheets");
            assert_zero_roi("strip2_tb10", 7u, 9u, 2u, 14u, "tb=10 leaked 18 shadow sheets");
            assert_rel_lum("strip3_3cam_3shad", got_s3.mean_lum, ref_s3.mean_lum, m.rel_tol);
          } else {
            // tb=4: strip 3 has 3 camera sheets + 3 shadow sheets (total 6 > 4), so remaining shadow budget = 1 < 3 blocks it.
            check_req(ref_s3.max_rgb < 1.0e-4f, "ref tb=4 remaining budget should block strip 3");
            assert_zero_roi("strip3_tb4", 12u, 15u, 2u, 14u,
                            "remaining shadow transparent budget not enforced at tb=4");
          }
        },
        failures);
  }
}

// Subcase 3: NODE_AMBIENT_OCCLUSION, NODE_BEVEL, Fast GI Replace, & recoverable additive AO rejection.
void test_ao_bevel_fastgi_and_rejection(
    b::Engine &engine, bool is_cpu, std::vector<std::string> &failures) {
  std::cout << "[Subcase 3] NODE_AMBIENT_OCCLUSION, NODE_BEVEL, Fast GI & additive AO rejection...\n";
  // Part A: AO corner + Bevel wedge
  {
    std::uint32_t sidx = 0u;
    std::uint32_t gid = 1u;
    auto scene = make_base_ortho_scene(sidx);
    add_mat(scene, 1u, "AODiff", make_ao_diffuse_shader(0.6f, 4u), sidx);
    add_mat(scene, 2u, "BevelDiff", make_bevel_diffuse_shader({0.78f, 0.78f, 0.78f}, 0.25f, 4u), sidx);
    add_mat(scene, 3u, "Emit", cornell::emission_graph({1.0f, 1.0f, 1.0f}, 18.0f), sidx);

    // Left (x in [-0.95, -0.05]): AO floor at z=0 and vertical corner wall at x=-0.95 (z in [0, 0.9]).
    add_mesh_inst(scene, gid, make_quad_n(
        {{{-0.95f, -0.85f, 0.0f}, {-0.05f, -0.85f, 0.0f},
          {-0.05f, 0.85f, 0.0f}, {-0.95f, 0.85f, 0.0f}}},
        {0.0f, 0.0f, 1.0f}, c::MaterialId{1u}));
    add_mesh_inst(scene, gid, make_quad_n(
        {{{-0.95f, -0.85f, 0.0f}, {-0.95f, 0.85f, 0.0f},
          {-0.95f, 0.85f, 0.90f}, {-0.95f, -0.85f, 0.90f}}},
        {1.0f, 0.0f, 0.0f}, c::MaterialId{1u}));

    // Right (x in [0.10, 0.90]): sharp 90-deg ridge at x=0.50 with Bevel normal blending, lit from +X.
    {
      c::TriangleMeshDesc ridge;
      ridge.positions = {
          {0.10f, -0.80f, 0.00f}, {0.50f, -0.80f, 0.40f}, {0.50f, 0.80f, 0.40f}, {0.10f, 0.80f, 0.00f},
          {0.50f, -0.80f, 0.40f}, {0.90f, -0.80f, 0.00f}, {0.90f, 0.80f, 0.00f}, {0.50f, 0.80f, 0.40f},
      };
      const Vec3f nl{-0.707107f, 0.0f, 0.707107f};
      const Vec3f nr{0.707107f, 0.0f, 0.707107f};
      ridge.normals = {c::MeshAttributeDomain::point, {nl, nl, nl, nl, nr, nr, nr, nr}};
      ridge.uv = {c::MeshAttributeDomain::corner, std::vector<Vec2f>(12u, {0.5f, 0.5f})};
      ridge.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}, {4u, 5u, 6u}, {4u, 6u, 7u}};
      ridge.material_slots = {c::MaterialId{2u}};
      ridge.triangle_material_slots = {0u, 0u, 0u, 0u};
      add_mesh_inst(scene, gid, std::move(ridge));
    }
    // Overhead diffuse light on -Y/+X side so bevel edge catches asymmetric illumination.
    add_mesh_inst(scene, gid, make_quad_n(
        {{{1.2f, -1.6f, 0.6f}, {2.4f, -1.6f, 0.6f},
          {2.4f, 1.6f, 0.6f}, {1.2f, 1.6f, 0.6f}}},
        {-0.4f, 0.0f, -0.916515f}, c::MaterialId{3u}));
    add_mesh_inst(scene, gid, make_quad_n(
        {{{-1.2f, -2.0f, 1.5f}, {1.2f, -2.0f, 1.5f},
          {1.2f, -1.1f, 1.5f}, {-1.2f, -1.1f, 1.5f}}},
        {0.0f, 0.0f, -1.0f}, c::MaterialId{3u}));

    const auto comp = engine.compile_scene(scene);
    check_req(comp.ok() && comp.scene != nullptr, "3A compile failed");
    auto flat_scene = scene;
    flat_scene.materials.at(c::MaterialId{2u}).shader =
        cornell::diffuse_graph({0.78f, 0.78f, 0.78f});
    const auto flat_comp = engine.compile_scene(flat_scene);
    check_req(flat_comp.ok() && flat_comp.scene != nullptr, "3A flat control compile failed");
    auto flat_s = make_mode_settings(16u, 16u, {.plugin_name = "path"}, 100u, is_cpu);
    flat_s.integrator.max_bounces = 2u;
    const auto flat_ref = render_mode(engine, *flat_comp.scene, flat_s, 64u, "flat_bevel_ctrl");
    const auto flat_bev_left = roi_stats(flat_ref, 9u, 12u, 2u, 14u);

    run_all_modes(
        engine, *comp.scene, 16u, 16u, 96u, is_cpu, "ao_and_bevel",
        [&](c::RenderSettings &s) { s.integrator.max_bounces = 2u; },
        [&](const ModeSpec &m, const ImageResult &ref, const ImageResult &got) {
          const auto ref_ao_corner = roi_stats(ref, 0u, 2u, 2u, 14u);
          const auto ref_ao_open = roi_stats(ref, 5u, 7u, 2u, 14u);
          const auto got_ao_corner = roi_stats(got, 0u, 2u, 2u, 14u);
          const auto got_ao_open = roi_stats(got, 5u, 7u, 2u, 14u);
          const auto ref_bev_left = roi_stats(ref, 9u, 12u, 2u, 14u);
          const auto got_bev_left = roi_stats(got, 9u, 12u, 2u, 14u);
          check_req(ref_ao_corner.mean_lum < 0.85 * ref_ao_open.mean_lum,
                    "ref AO corner not darkened relative to open area");
          check_req(got_ao_corner.mean_lum < 0.88 * got_ao_open.mean_lum,
                    "AO corner darkening missing");
          assert_rel_lum("ao_open", got_ao_open.mean_lum, ref_ao_open.mean_lum, m.rel_tol);
          assert_rel_lum("ao_corner", got_ao_corner.mean_lum, ref_ao_corner.mean_lum, m.rel_tol);
          check_req(std::abs(ref_bev_left.mean_lum - flat_bev_left.mean_lum) > 0.005,
                    "ref bevel did not alter ridge shading relative to unbeveled control");
          check_req(ref_bev_left.mean_lum > 0.04, "ref bevel dark side unexpectedly black");
          assert_rel_lum("bevel_ridge", got_bev_left.mean_lum, ref_bev_left.mean_lum, m.rel_tol);
        },
        failures);
  }

  // Part B: Fast GI Replace & recoverable additive AO rejection
  {
    std::uint32_t sidx = 0u;
    std::uint32_t gid = 1u;
    auto scene = make_base_ortho_scene(
        sidx, {0.75f, 0.85f, 0.95f}, 1.0f, c::WorldSampling::automatic);
    add_mat(scene, 1u, "Diff", cornell::diffuse_graph({0.80f, 0.80f, 0.80f}), sidx);
    add_mesh_inst(scene, gid, make_quad_n(
        {{{-0.9f, -0.9f, 0.0f}, {0.9f, -0.9f, 0.0f},
          {0.9f, 0.9f, 0.0f}, {-0.9f, 0.9f, 0.0f}}},
        {0.0f, 0.0f, 1.0f}, c::MaterialId{1u}));
    add_mesh_inst(scene, gid, make_quad_n(
        {{{-0.9f, 0.9f, 0.0f}, {0.9f, 0.9f, 0.0f},
          {0.9f, 0.9f, 0.5f}, {-0.9f, 0.9f, 0.5f}}},
        {0.0f, -1.0f, 0.0f}, c::MaterialId{1u}));

    const auto comp = engine.compile_scene(scene);
    check_req(comp.ok() && comp.scene != nullptr, "3B compile failed");

    const auto s_off = make_mode_settings(16u, 16u, {.plugin_name = "path"}, 100u, is_cpu);
    const auto pt_no_fgi = render_mode(engine, *comp.scene, s_off, 48u, "fastgi_off_path");

    run_all_modes(
        engine, *comp.scene, 16u, 16u, 48u, is_cpu, "fastgi_replace_b1",
        [&](c::RenderSettings &s) {
          s.integrator.max_bounces = 4u;
          s.integrator.ambient_occlusion_bounces = 1u;
          s.integrator.ambient_occlusion_factor = 0.25f;
          s.integrator.ambient_occlusion_distance = 0.7f;
        },
        [&](const ModeSpec &m, const ImageResult &ref, const ImageResult &got) {
          check_req(ref.mean_lum < 0.70 * pt_no_fgi.mean_lum,
                    "ref Fast GI did not reduce bounce luminance");
          assert_rel_lum("fast_gi", got.mean_lum, ref.mean_lum, m.rel_tol);
        },
        failures);

    // Recoverable ambient_occlusion_additive_factor > 0 rejection on all integrators
    std::vector<c::IntegratorConfig> cfgs{{.plugin_name = "path"}};
    for (const auto &m : custom_modes(is_cpu)) {
      cfgs.push_back(m.cfg);
    }
    for (const auto &cfg : cfgs) {
      auto bad = make_mode_settings(16u, 16u, cfg, 1u, is_cpu);
      bad.integrator.ambient_occlusion_additive_factor = 0.5f;
      if (engine.create_session(*comp.scene, bad) != nullptr) {
        add_failure(failures, "additive_ao_reject/" + cfg.plugin_name +
                                  (cfg.use_nrc ? "_nrc" : "") + ": expected null session");
      }
    }
    const auto recovered = render_mode(engine, *comp.scene, s_off, 8u, "additive_ao_recover_path");
    check_req(recovered.mean_lum > 0.1, "engine failed to recover after additive AO rejection");
  }
}

struct PortalCase {
  const char *name;
  unsigned geom_bytes;
  bool expect_zero;
  bool expect_negative;
};

struct PortalBundle {
  std::filesystem::path dir = std::filesystem::temp_directory_path() /
      ("psycles-c10-portal-" + std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count()));
  explicit PortalBundle(const PortalCase &pc) {
    check_req(std::filesystem::create_directory(dir), "cannot create portal temp dir");
    const auto prefix = std::filesystem::path{PSYCLES_RAY_PORTAL_RENDER_FIXTURES} / pc.name;
    std::filesystem::copy_file(prefix.string() + "-scene.json", dir / "scene.json");
    std::ifstream in{prefix.string() + "-geometry.txt"};
    std::ofstream out{dir / "geometry.bin", std::ios::binary};
    unsigned bval = 0u, count = 0u;
    while (in >> std::hex >> bval) {
      out.put(static_cast<char>(bval));
      ++count;
    }
    check_req(in.eof() && count == pc.geom_bytes && out.good(), "truncated portal geometry");
  }
  ~PortalBundle() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

// Subcase 4: Ray Portal parity using original Blender fixtures across all custom integrators.
void test_ray_portal_fixtures(
    b::Engine &engine, bool is_cpu, std::vector<std::string> &failures) {
  std::cout << "[Subcase 4] Ray Portal fixture parity across custom integrators...\n";
  constexpr std::array pcases{
      PortalCase{"ray-portal", 496u, false, false},
      PortalCase{"portal-signed-weight", 496u, false, true},
      PortalCase{"portal-limit-zero", 496u, false, false},
      PortalCase{"portal-transparent-mix", 976u, false, false},
      PortalCase{"portal-depth-nee", 976u, false, false},
      PortalCase{"portal-depth-shadow", 1456u, false, false},
  };
  for (const auto &pc : pcases) {
    PortalBundle bundle{pc};
    const auto imported = psycles::adapter::blender::load_blender_scene_bundle(bundle.dir);
    check_req(imported.ok(), std::string{pc.name} + ": import failed");
    const auto comp = engine.compile_scene(*imported.scene);
    check_req(comp.ok() && comp.scene != nullptr, std::string{pc.name} + ": compile failed");

    auto setup_portal_settings = [&](c::RenderSettings &s) {
      s.seed = imported.seed;
      s.transparent_background = imported.transparent_background;
      s.pixel_filter = imported.pixel_filter;
      s.filter_width = imported.filter_width;
      s.pass_alpha_threshold = imported.pass_alpha_threshold;
      s.integrator.max_bounces = imported.integrator.max_bounces;
      s.integrator.diffuse_bounces = imported.integrator.diffuse_bounces;
      s.integrator.glossy_bounces = imported.integrator.glossy_bounces;
      s.integrator.transmission_bounces = imported.integrator.transmission_bounces;
      s.integrator.transparent_max_bounces = imported.integrator.transparent_max_bounces;
    };

    auto ref_s = make_mode_settings(16u, 16u, {.plugin_name = "path"}, 100u, is_cpu);
    setup_portal_settings(ref_s);
    const std::uint32_t base_spp = 32u;
    const ImageResult ref = render_mode(
        engine, *comp.scene, ref_s, base_spp, std::string{pc.name} + "_path");

    std::uint32_t seed = 300u;
    for (const auto &m : custom_modes(is_cpu)) {
      try {
        auto s = make_mode_settings(16u, 16u, m.cfg, ++seed, is_cpu);
        setup_portal_settings(s);
        const std::uint32_t spp = base_spp * m.spp_scale;
        const ImageResult got = render_mode(
            engine, *comp.scene, s, spp, std::string{pc.name} + "_" + m.name);
        if (pc.expect_zero) {
          check_req(ref.max_rgb < 1.0e-4f, "ref portal-limit-zero not zero");
          check_req(got.max_rgb < 1.0e-4f,
                    "portal-limit-zero non-zero max_rgb=" + std::to_string(got.max_rgb));
        } else if (pc.expect_negative) {
          check_req(ref.min_rgb < -1.0e-3f, "ref portal-signed-weight missing negative pixel");
          check_req(got.min_rgb < -1.0e-3f,
                    "portal-signed-weight clamped negative pixel (min=" +
                        std::to_string(got.min_rgb) + ")");
          const double tol = std::max(0.05, 0.25 * std::abs(ref.mean_lum));
          if (std::abs(got.mean_lum - ref.mean_lum) > tol) {
            throw std::runtime_error{"portal-signed-weight mean_lum mismatch (" +
                                     std::to_string(got.mean_lum) + " vs " +
                                     std::to_string(ref.mean_lum) + ")"};
          }
        } else {
          check_req(ref.mean_lum > 0.02, std::string{pc.name} + ": ref lum unexpectedly dark");
          assert_rel_lum(pc.name, got.mean_lum, ref.mean_lum, std::max(m.rel_tol, 0.20));
        }
        std::cout << "[PASS] " << pc.name << "/" << m.name
                  << " mean_lum=" << got.mean_lum << " min=" << got.min_rgb << '\n';
      } catch (const std::exception &e) {
        add_failure(failures, std::string{pc.name} + "/" + m.name + ": " + e.what());
      }
    }
  }
}

// Subcase 5: NODE_BLACKBODY & NODE_WAVELENGTH under srgb + recoverable spectral rejection.
void test_blackbody_wavelength_and_spectral_reject(
    b::Engine &engine, bool is_cpu, std::vector<std::string> &failures) {
  std::cout << "[Subcase 5] NODE_BLACKBODY / NODE_WAVELENGTH srgb & spectral rejection...\n";
  std::uint32_t sidx = 0u;
  std::uint32_t gid = 1u;
  auto scene = make_base_ortho_scene(sidx);
  // Left quad (u: 0..1 -> T: 1500..6000 K), Right quad (v: 0..1 -> lambda: 420..680 nm).
  add_mat(scene, 1u, "BlackbodyDiff",
          make_uv_spectral_node_diffuse_shader(true, false, 4500.0f, 1500.0f), sidx);
  add_mat(scene, 2u, "WavelengthDiff",
          make_uv_spectral_node_diffuse_shader(false, true, 260.0f, 420.0f), sidx);
  add_mat(scene, 3u, "WhiteLight", cornell::emission_graph({1.0f, 1.0f, 1.0f}, 18.0f), sidx);

  add_mesh_inst(scene, gid, make_quad_n(
      {{{-0.95f, -0.85f, 0.0f}, {-0.05f, -0.85f, 0.0f},
        {-0.05f, 0.85f, 0.0f}, {-0.95f, 0.85f, 0.0f}}},
      {0.0f, 0.0f, 1.0f}, c::MaterialId{1u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{0.05f, -0.85f, 0.0f}, {0.95f, -0.85f, 0.0f},
        {0.95f, 0.85f, 0.0f}, {0.05f, 0.85f, 0.0f}}},
      {0.0f, 0.0f, 1.0f}, c::MaterialId{2u}));
  add_mesh_inst(scene, gid, make_quad_n(
      {{{-1.4f, -2.2f, 1.6f}, {1.4f, -2.2f, 1.6f},
        {1.4f, -1.1f, 1.6f}, {-1.4f, -1.1f, 1.6f}}},
      {0.0f, 0.0f, -1.0f}, c::MaterialId{3u}));

  const auto comp = compile_checked(engine, scene, "Subcase 5");

  run_all_modes(
      engine, *comp.scene, 20u, 20u, 192u, is_cpu, "blackbody_wavelength",
      [&](c::RenderSettings &s) {
        s.integrator.max_bounces = 2u;
        auto &ic = s.integrator.integrator_config;
        if (ic.plugin_name == "pssmlt" || ic.plugin_name == "mmlt") {
          ic.mlt_bootstrap_samples = is_cpu ? 16384u : 65536u;
          ic.mlt_num_chains = 256u;
        }
      },
      [&](const ModeSpec &m, const ImageResult &ref, const ImageResult &got) {
        const auto ref_bb = roi_stats(ref, 1u, 8u, 2u, 18u);
        const auto got_bb = roi_stats(got, 1u, 8u, 2u, 18u);
        const auto ref_bb_warm = roi_stats(ref, 1u, 3u, 4u, 16u);
        const auto got_bb_warm = roi_stats(got, 1u, 3u, 4u, 16u);
        const auto ref_wl_red = roi_stats(ref, 12u, 18u, 2u, 6u);
        const auto got_wl_red = roi_stats(got, 12u, 18u, 2u, 6u);
        const auto ref_wl_blue = roi_stats(ref, 12u, 18u, 14u, 18u);
        const auto got_wl_blue = roi_stats(got, 12u, 18u, 14u, 18u);
        check_req(ref_bb_warm.mean_rgb[0] > 2.0 * ref_bb_warm.mean_rgb[2] &&
                      got_bb_warm.mean_rgb[0] > 2.0 * got_bb_warm.mean_rgb[2],
                  "blackbody warm 1500K chromaticity mismatch");
        check_req(ref_wl_blue.mean_rgb[2] > ref_wl_blue.mean_rgb[0] &&
                      got_wl_blue.mean_rgb[2] > got_wl_blue.mean_rgb[0],
                  "wavelength blue 440nm chromaticity mismatch");
        check_req(ref_wl_red.mean_rgb[0] > ref_wl_red.mean_rgb[2] &&
                      got_wl_red.mean_rgb[0] > got_wl_red.mean_rgb[2],
                  "wavelength red 640nm chromaticity mismatch");
        assert_rel_lum("blackbody_mean", got_bb.mean_lum, ref_bb.mean_lum, m.rel_tol);
        assert_rel_lum("wavelength_blue", got_wl_blue.mean_lum, ref_wl_blue.mean_lum, m.rel_tol);
        assert_rel_lum("wavelength_red", got_wl_red.mean_lum, ref_wl_red.mean_lum, m.rel_tol);
      },
      failures);

  // Recoverable non-RGB spectral transport rejection across all 8 custom modes
  for (const auto &m : custom_modes(is_cpu)) {
    auto spec_s = make_mode_settings(20u, 20u, m.cfg, 1u, is_cpu);
    spec_s.integrator.spectrum = {.plugin_name = "hero_4"};
    if (engine.create_session(*comp.scene, spec_s) != nullptr) {
      add_failure(failures, std::string{"spectral_reject/"} + m.name + ": expected null session");
    }
  }
  const auto ok_s = make_mode_settings(20u, 20u, {.plugin_name = "path"}, 77u, is_cpu);
  const auto recovered = render_mode(engine, *comp.scene, ok_s, 8u, "spectral_recover_path");
  check_req(recovered.mean_lum > 0.05, "engine failed to recover after spectral rejection");
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::string backend = argc > 1 ? argv[1] : "fallback";
    luisa::compute::Context ctx{argv[0]};
    auto device = ctx.create_device(backend);
    const bool is_cpu = psycles::platform::execution_policy(device).is_scalar_cpu();

    b::Engine engine{
        luisa::compute::Device{device.impl_shared()},
        {.next_event_estimation = true,
         .scheduler = b::PathScheduler::wavefront_staged,
         .wavefront_frame_capacity = 256u,
         .virtual_texture_cache = {.enabled = false}}};

    std::vector<std::string> failures;
    test_max_zero_include_direct(engine, is_cpu, failures);
    test_diffuse_bounces(engine, is_cpu, failures);
    test_glossy_caustics_and_filter(engine, is_cpu, failures);
    test_transmission_and_refractive_caustics(engine, is_cpu, failures);
    test_transparent_stack_18_and_shadow_budget(engine, is_cpu, failures);
    test_ao_bevel_fastgi_and_rejection(engine, is_cpu, failures);
    test_ray_portal_fixtures(engine, is_cpu, failures);
    test_blackbody_wavelength_and_spectral_reject(engine, is_cpu, failures);

    if (!failures.empty()) {
      std::cerr << "\nTotal failures (" << failures.size() << "):\n";
      for (const auto &f : failures) {
        std::cerr << "  - " << f << '\n';
      }
      return 1;
    }
    std::cout << "All Commit #10 custom integrator parity tests passed on " << backend << ".\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FATAL: " << e.what() << '\n';
    return 1;
  }
}
