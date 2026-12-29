// SPDX-License-Identifier: Apache-2.0
#include "cornell_scene.h"

#include <psycles/io/image.h>
#include <psycles/io/optical_prescription.h>
#include <psycles/platform/device_execution.h>
#include <psycles/render/lenses/compile.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/scene/integrator.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace b = psycles::render;
namespace c = psycles::scene;
namespace cornell = psycles::test_support::cornell;
namespace optics = b::lenses::optics;
using luisa::compute::Context;
using luisa::compute::Device;

const std::filesystem::path kOpticalFixtures{PSYCLES_OPTICAL_FIXTURES};

void require(bool ok, const std::string &msg) {
  if (!ok) {
    throw std::runtime_error(msg);
  }
}

[[nodiscard]] psycles::Mat4f make_translated(psycles::Vec3f pos) {
  psycles::Mat4f m{};
  m.elements = {
      1.0f, 0.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f, 0.0f,
      0.0f, 0.0f, 1.0f, 0.0f,
      pos.x, pos.y, pos.z, 1.0f};
  return m;
}

[[nodiscard]] c::CameraDesc make_dof_camera(
    std::uint32_t w, std::uint32_t h, float fov_y,
    float focal_distance, float aperture_radius,
    std::uint32_t blades, float rotation, float ratio) {
  c::CameraDesc cam{};
  cam.projection = c::CameraProjection::perspective;
  cam.transform = make_translated({0.0f, 0.0f, 0.0f});
  cam.field_of_view = fov_y;
  const float aspect = static_cast<float>(w) / static_cast<float>(h);
  cam.horizontal_field_of_view = 2.0f * std::atan(aspect * std::tan(0.5f * fov_y));
  cam.sensor_fit = c::CameraSensorFit::vertical;
  cam.near_clip = 0.05f;
  cam.far_clip = 100.0f;
  cam.focal_distance = focal_distance;
  cam.aperture_radius = aperture_radius;
  cam.aperture_blades = blades;
  cam.aperture_rotation = rotation;
  cam.aperture_ratio = ratio;
  return cam;
}

struct ImageMetrics {
  std::vector<float> rgba;
  double mean_lum{0.0};
  double mean_alpha{0.0};
};

[[nodiscard]] double pixel_lum(const float *p) {
  return 0.2126 * std::max(0.0, static_cast<double>(p[0])) +
         0.7152 * std::max(0.0, static_cast<double>(p[1])) +
         0.0722 * std::max(0.0, static_cast<double>(p[2]));
}

[[nodiscard]] double roi_mean_lum(
    const ImageMetrics &img, std::uint32_t w,
    std::uint32_t x0, std::uint32_t x1, std::uint32_t y0, std::uint32_t y1) {
  double sum = 0.0;
  std::size_t n = 0u;
  for (std::uint32_t y = y0; y < y1; ++y) {
    for (std::uint32_t x = x0; x < x1; ++x) {
      sum += pixel_lum(img.rgba.data() + (static_cast<std::size_t>(y) * w + x) * 4u);
      ++n;
    }
  }
  return n > 0u ? (sum / static_cast<double>(n)) : 0.0;
}

[[nodiscard]] double ring_mean_lum(
    const ImageMetrics &img, std::uint32_t w, std::uint32_t h,
    double cx, double cy, double r_min, double r_max) {
  double sum = 0.0;
  std::size_t n = 0u;
  for (std::uint32_t y = 0u; y < h; ++y) {
    for (std::uint32_t x = 0u; x < w; ++x) {
      const double dx = static_cast<double>(x) + 0.5 - cx;
      const double dy = static_cast<double>(y) + 0.5 - cy;
      const double r = std::sqrt(dx * dx + dy * dy);
      if (r >= r_min && r < r_max) {
        sum += pixel_lum(img.rgba.data() + (static_cast<std::size_t>(y) * w + x) * 4u);
        ++n;
      }
    }
  }
  return n > 0u ? (sum / static_cast<double>(n)) : 0.0;
}

[[nodiscard]] ImageMetrics render_image(
    b::Engine &engine, const c::CompiledScene &compiled,
    c::CameraDesc cam, std::uint32_t w, std::uint32_t h,
    c::IntegratorConfig cfg, std::uint32_t spp, std::uint32_t seed,
    std::uint32_t max_bounces, bool transparent_bg, bool is_cpu,
    std::string_view label) {
  if (cfg.plugin_name == "nrc" || cfg.use_nrc) {
    if ((cfg.nrc_mode & 0xffu) == 2u) {
      cfg.nrc_train_batch_size = 256u;
      cfg.nrc_warmup_steps = 0u;
      cfg.nrc_train_steps_per_pass = 0u;
      cfg.nrc_hash_table_log2 = 10u;
    } else {
      cfg.nrc_train_batch_size = is_cpu ? 512u : 2048u;
      cfg.nrc_warmup_steps = is_cpu ? 6u : 16u;
      cfg.nrc_train_steps_per_pass = is_cpu ? 2u : 4u;
      cfg.nrc_train_suffix_bounces = 4u;
      cfg.nrc_hash_table_log2 = is_cpu ? 12u : 14u;
    }
  }

  c::RenderSettings settings{};
  settings.full_extent = {w, h};
  settings.seed = seed;
  settings.pixel_filter = c::PixelFilter::box;
  settings.filter_width = 1.0f;
  settings.transparent_background = transparent_bg;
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
  require(session != nullptr, std::string{label} + ": failed to create session");
  require(session->update_camera(cam, settings), std::string{label} + ": failed update_camera");

  psycles::io::MemoryOutputSink sink;
  require(session->render_samples({.first = 0u, .count = spp, .offset = 0u, .total = spp}, sink),
          std::string{label} + ": render failed");
  const auto *combined = sink.find(c::PassKind::combined);
  const auto *counts = sink.find(c::PassKind::sample_count);
  require(combined && counts && combined->pixels.size() == w * h * 4u && counts->pixels.size() == w * h,
          std::string{label} + ": unexpected pass size");

  ImageMetrics out;
  out.rgba = combined->pixels;
  double lum_sum = 0.0;
  double alpha_sum = 0.0;
  for (std::size_t i = 0u; i < w * h; ++i) {
    require(counts->pixels[i] == static_cast<float>(spp),
            std::string{label} + ": sample_count mismatch");
    const float *p = out.rgba.data() + i * 4u;
    for (unsigned ch = 0u; ch < 4u; ++ch) {
      require(std::isfinite(p[ch]), std::string{label} + ": non-finite pixel");
    }
    require(p[3] >= -1.0e-5f && p[3] <= 1.0f + 1.0e-5f,
            std::string{label} + ": out-of-range alpha");
    lum_sum += pixel_lum(p);
    alpha_sum += static_cast<double>(p[3]);
  }
  out.mean_lum = lum_sum / static_cast<double>(w * h);
  out.mean_alpha = alpha_sum / static_cast<double>(w * h);
  return out;
}

void add_quad_instance(
    c::SceneSnapshot &snap, std::uint32_t &gid, std::uint32_t &obj_idx,
    std::string name, std::array<psycles::Vec3f, 4> verts, c::MaterialId mat) {
  auto mesh = cornell::make_quad(verts, mat);
  snap.geometries.emplace(c::GeometryId{gid}, std::move(mesh));
  snap.instances.emplace(
      c::InstanceId{gid},
      c::InstanceDesc{.name = std::move(name),
                      .geometry = c::GeometryId{gid},
                      .transform = make_translated({0.0f, 0.0f, 0.0f}),
                      .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++}});
  ++gid;
}

void check_reverse_splat_dof(b::Engine &engine, bool is_cpu) {
  constexpr std::uint32_t w = 48u;
  constexpr std::uint32_t h = 32u;

  auto build_scene = [&](psycles::Vec3f light_pos, float light_power,
                         float card_half, float aperture_radius) {
    c::SceneSnapshot snap;
    std::uint32_t shader_idx = 0u;
    std::uint32_t obj_idx = 0u;
    std::uint32_t gid = 1u;

    snap.materials.emplace(
        c::MaterialId{100u},
        c::MaterialDesc{.name = "World",
                        .shader = cornell::background_graph({0.0f, 0.0f, 0.0f}, 0.0f),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
    snap.world_shader = c::MaterialId{100u};
    snap.world_sampling = c::WorldSampling::none;
    c::ensure_source_metadata(snap).background_object_index = obj_idx++;

    snap.materials.emplace(
        c::MaterialId{1u},
        c::MaterialDesc{.name = "Card",
                        .shader = cornell::diffuse_graph({0.9f, 0.55f, 0.25f}),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});

    const float z_card = -1.6f;
    add_quad_instance(
        snap, gid, obj_idx, "NearCard",
        {{psycles::Vec3f{-card_half, -card_half, z_card},
          psycles::Vec3f{+card_half, -card_half, z_card},
          psycles::Vec3f{+card_half, +card_half, z_card},
          psycles::Vec3f{-card_half, +card_half, z_card}}},
        c::MaterialId{1u});

    c::LightDesc pt{};
    pt.name = "Lamp";
    pt.type = c::LightType::point;
    pt.transform = make_translated(light_pos);
    pt.power = light_power;
    pt.color = {1.0f, 1.0f, 1.0f};
    pt.size = 0.0f;
    pt.max_bounces = 8u;
    c::ensure_source_metadata(pt).shader_index = shader_idx++;
    c::ensure_source_metadata(pt).object_index = obj_idx++;
    snap.lights.emplace(c::LightId{1u}, std::move(pt));

    snap.cameras.emplace(
        c::CameraId{1u},
        make_dof_camera(w, h, 0.90f, 3.0f, aperture_radius, 6u, 0.35f, 1.35f));
    snap.active_camera = c::CameraId{1u};
    return snap;
  };

  // A1: Isolated (s=2, t=1) reverse splat vs (s=1, t=2) forward NEE vs full BDPT/MMLT/PT.
  {
    const auto snap = build_scene({0.35f, 0.25f, -0.8f}, 30.0f, 0.14f, 0.36f);
    const auto &cam = snap.cameras.at(*snap.active_camera);
    auto compiled = engine.compile_scene(snap);
    require(compiled.ok() && compiled.scene, "A1 scene compile failed");

    const auto pt_ref = render_image(
        engine, *compiled.scene, cam, w, h,
        {.plugin_name = "path"}, 192u, 11u, 3u, false, is_cpu, "A1_path");
    const auto bdpt_t1 = render_image(
        engine, *compiled.scene, cam, w, h,
        {.plugin_name = "bdpt", .bdpt_debug_s = 2, .bdpt_debug_t = 1},
        256u, 22u, 3u, false, is_cpu, "A1_bdpt_s2_t1");
    const auto bdpt_t2 = render_image(
        engine, *compiled.scene, cam, w, h,
        {.plugin_name = "bdpt", .bdpt_debug_s = 1, .bdpt_debug_t = 2},
        192u, 33u, 3u, false, is_cpu, "A1_bdpt_s1_t2");
    const auto bdpt_mis = render_image(
        engine, *compiled.scene, cam, w, h,
        {.plugin_name = "bdpt"}, 128u, 44u, 3u, false, is_cpu, "A1_bdpt_mis");
    const auto mmlt = render_image(
        engine, *compiled.scene, cam, w, h,
        {.plugin_name = "mmlt", .mlt_bootstrap_samples = 4096u, .mlt_num_chains = 256u},
        96u, 55u, 3u, false, is_cpu, "A1_mmlt");

    // In pinhole projection the 0.14m card fits completely within r < 4.1 px;
    // the outer ring r in [4.5, 7.5) is pure thin-lens aperture bokeh.
    const double core_pt = ring_mean_lum(pt_ref, w, h, 24.0, 16.0, 0.0, 3.5);
    const double ring_pt = ring_mean_lum(pt_ref, w, h, 24.0, 16.0, 4.5, 7.5);
    const double core_t1 = ring_mean_lum(bdpt_t1, w, h, 24.0, 16.0, 0.0, 3.5);
    const double ring_t1 = ring_mean_lum(bdpt_t1, w, h, 24.0, 16.0, 4.5, 7.5);
    require(pt_ref.mean_lum > 0.01 && ring_pt > 0.01,
            "A1: reference bokeh ring unexpectedly dark");
    require(bdpt_t1.mean_lum > 0.01 && ring_t1 > 0.01,
            "A1: isolated (s=2, t=1) reverse splat produced zero/pinhole bokeh");
    require(std::abs(bdpt_t1.mean_lum - pt_ref.mean_lum) <= 0.06 * pt_ref.mean_lum &&
                std::abs(bdpt_t2.mean_lum - pt_ref.mean_lum) <= 0.05 * pt_ref.mean_lum &&
                std::abs(core_t1 - core_pt) <= 0.08 * core_pt &&
                std::abs(ring_t1 - ring_pt) <= 0.10 * ring_pt &&
                std::abs(bdpt_mis.mean_lum - pt_ref.mean_lum) <= 0.05 * pt_ref.mean_lum &&
                std::abs(mmlt.mean_lum - pt_ref.mean_lum) <= 0.10 * pt_ref.mean_lum,
            "A1: thin-lens reverse splat flux or bokeh profile diverged from PT");
    std::cout << "[PASS] dof reverse splat (s=2,t=1): pt=" << pt_ref.mean_lum
              << " s2t1=" << bdpt_t1.mean_lum << " s1t2=" << bdpt_t2.mean_lum
              << " ring_pt=" << ring_pt << " ring_s2t1=" << ring_t1 << '\n';
  }

  // A2: Near-point-light MIS regime where light subpath density dominates NEE.
  {
    const auto snap = build_scene({0.04f, 0.03f, -1.45f}, 1.8f, 0.28f, 0.30f);
    const auto &cam = snap.cameras.at(*snap.active_camera);
    auto compiled = engine.compile_scene(snap);
    require(compiled.ok() && compiled.scene, "A2 scene compile failed");

    const auto pt_ref = render_image(
        engine, *compiled.scene, cam, w, h,
        {.plugin_name = "path"}, 192u, 61u, 3u, false, is_cpu, "A2_path");
    const auto bdpt_mis = render_image(
        engine, *compiled.scene, cam, w, h,
        {.plugin_name = "bdpt"}, 128u, 62u, 3u, false, is_cpu, "A2_bdpt");
    const auto mmlt = render_image(
        engine, *compiled.scene, cam, w, h,
        {.plugin_name = "mmlt", .mlt_bootstrap_samples = 8192u, .mlt_num_chains = 256u},
        96u, 63u, 3u, false, is_cpu, "A2_mmlt");
    const double ring_pt = ring_mean_lum(pt_ref, w, h, 24.0, 16.0, 4.0, 9.0);
    const double ring_bdpt = ring_mean_lum(bdpt_mis, w, h, 24.0, 16.0, 4.0, 9.0);
    require(pt_ref.mean_lum > 0.02 && ring_pt > 0.01, "A2: dark reference");
    require(std::abs(bdpt_mis.mean_lum - pt_ref.mean_lum) <= 0.07 * pt_ref.mean_lum &&
                std::abs(ring_bdpt - ring_pt) <= 0.09 * ring_pt &&
                std::abs(mmlt.mean_lum - pt_ref.mean_lum) <= 0.12 * pt_ref.mean_lum,
            "A2: near-light MIS DoF mismatch");
    std::cout << "[PASS] dof near-point-light MIS: pt=" << pt_ref.mean_lum
              << " bdpt=" << bdpt_mis.mean_lum << " mmlt=" << mmlt.mean_lum << '\n';
  }
}

void check_pinhole_vs_dof_parity(b::Engine &engine, bool is_cpu) {
  constexpr std::uint32_t w = 48u;
  constexpr std::uint32_t h = 32u;

  auto build_scene = [&](float aperture_radius) {
    c::SceneSnapshot snap;
    std::uint32_t shader_idx = 0u;
    std::uint32_t obj_idx = 0u;
    std::uint32_t gid = 1u;

    snap.materials.emplace(
        c::MaterialId{100u},
        c::MaterialDesc{.name = "World",
                        .shader = cornell::background_graph({0.06f, 0.08f, 0.12f}, 0.5f),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
    snap.world_shader = c::MaterialId{100u};
    snap.world_sampling = c::WorldSampling::automatic;
    c::ensure_source_metadata(snap).background_object_index = obj_idx++;

    snap.materials.emplace(
        c::MaterialId{1u},
        c::MaterialDesc{.name = "FocusBar",
                        .shader = cornell::diffuse_graph({0.90f, 0.50f, 0.20f}),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
    snap.materials.emplace(
        c::MaterialId{2u},
        c::MaterialDesc{.name = "NearBar",
                        .shader = cornell::diffuse_graph({0.25f, 0.75f, 0.95f}),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
    snap.materials.emplace(
        c::MaterialId{3u},
        c::MaterialDesc{.name = "Floor",
                        .shader = cornell::diffuse_graph({0.25f, 0.25f, 0.25f}),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});

    // Left target strictly on the focal plane z = -2.6 (cols ~ 9..14, rows ~ 12..19).
    add_quad_instance(
        snap, gid, obj_idx, "FocusInst",
        {{psycles::Vec3f{-1.15f, -0.35f, -2.6f},
          psycles::Vec3f{-0.60f, -0.35f, -2.6f},
          psycles::Vec3f{-0.60f, +0.40f, -2.6f},
          psycles::Vec3f{-1.15f, +0.40f, -2.6f}}},
        c::MaterialId{1u});

    // Right target out-of-focus at z = -1.45 (pinhole cols ~ 34..40, DoF bokeh spills into cols 31..33).
    add_quad_instance(
        snap, gid, obj_idx, "NearInst",
        {{psycles::Vec3f{0.42f, -0.16f, -1.45f},
          psycles::Vec3f{0.68f, -0.16f, -1.45f},
          psycles::Vec3f{0.68f, +0.22f, -1.45f},
          psycles::Vec3f{0.42f, +0.22f, -1.45f}}},
        c::MaterialId{2u});

    // Indirect floor leaving upper rows transparent to test Alpha edge blur as well.
    add_quad_instance(
        snap, gid, obj_idx, "FloorInst",
        {{psycles::Vec3f{-3.0f, -0.60f, -0.8f},
          psycles::Vec3f{+3.0f, -0.60f, -0.8f},
          psycles::Vec3f{+3.0f, -0.60f, -4.0f},
          psycles::Vec3f{-3.0f, -0.60f, -4.0f}}},
        c::MaterialId{3u});

    c::LightDesc pt{};
    pt.name = "KeyLight";
    pt.type = c::LightType::point;
    pt.transform = make_translated({0.0f, 0.8f, -0.6f});
    pt.power = 120.0f;
    pt.color = {1.0f, 1.0f, 1.0f};
    pt.size = 0.0f;
    pt.max_bounces = 8u;
    c::ensure_source_metadata(pt).shader_index = shader_idx++;
    c::ensure_source_metadata(pt).object_index = obj_idx++;
    snap.lights.emplace(c::LightId{1u}, std::move(pt));

    snap.cameras.emplace(
        c::CameraId{1u},
        make_dof_camera(w, h, 0.85f, 2.6f, aperture_radius, 5u, 0.25f, 1.0f));
    snap.active_camera = c::CameraId{1u};
    return snap;
  };

  const auto pin_scene = build_scene(0.0f);
  const auto dof_scene = build_scene(0.34f);
  const auto &pin_cam = pin_scene.cameras.at(*pin_scene.active_camera);
  const auto &dof_cam = dof_scene.cameras.at(*dof_scene.active_camera);

  auto compiled = engine.compile_scene(dof_scene);
  require(compiled.ok() && compiled.scene, "parity scene compile failed");

  const auto pt_pin = render_image(
      engine, *compiled.scene, pin_cam, w, h,
      {.plugin_name = "path"}, 192u, 101u, 3u, true, is_cpu, "pin_path");
  const auto pt_dof = render_image(
      engine, *compiled.scene, dof_cam, w, h,
      {.plugin_name = "path"}, 256u, 102u, 3u, true, is_cpu, "dof_path");

  // Focal ROI (cols 9..14, rows 12..19), Focal shoulder right of FocusBar (cols 17..19, rows 12..18),
  // Right core (cols 35..40, rows 11..18), Right bokeh shoulder left of NearBar (cols 31..33, rows 11..18).
  const double pin_focus_core = roi_mean_lum(pt_pin, w, 9u, 14u, 12u, 19u);
  const double pin_focus_shoulder = roi_mean_lum(pt_pin, w, 17u, 19u, 12u, 18u);
  const double pin_right_core = roi_mean_lum(pt_pin, w, 35u, 40u, 11u, 18u);
  const double pin_right_shoulder = roi_mean_lum(pt_pin, w, 31u, 33u, 11u, 18u);
  const double dof_focus_core = roi_mean_lum(pt_dof, w, 9u, 14u, 12u, 19u);
  const double dof_focus_shoulder = roi_mean_lum(pt_dof, w, 17u, 19u, 12u, 18u);
  const double dof_right_core = roi_mean_lum(pt_dof, w, 35u, 40u, 11u, 18u);
  const double dof_right_shoulder = roi_mean_lum(pt_dof, w, 31u, 33u, 11u, 18u);

  std::cout << "[INFO] PT DoF ROIs: pin_fc=" << pin_focus_core
            << " pin_fsh=" << pin_focus_shoulder << " dof_fc=" << dof_focus_core
            << " dof_fsh=" << dof_focus_shoulder << " pin_rc=" << pin_right_core
            << " pin_rsh=" << pin_right_shoulder << " dof_rc=" << dof_right_core
            << " dof_rsh=" << dof_right_shoulder << '\n';
  require(pin_focus_core > 0.20 && pin_focus_shoulder < 0.20 * pin_focus_core,
          "pinhole left focal edge should stay sharp");
  require(pin_right_core > 0.20 && pin_right_shoulder < 0.20 * pin_right_core,
          "pinhole right edge should stay sharp");
  require(dof_focus_core >= 0.90 * pin_focus_core &&
              dof_focus_shoulder <= 1.35 * std::max(pin_focus_shoulder, 0.05),
          "DoF lost sharpness on focal-plane target");
  require(dof_right_shoulder > 3.0 * pin_right_shoulder && dof_right_core < 0.90 * pin_right_core,
          "DoF failed to blur out-of-focus target into bokeh shoulder");

  struct IntegratorSpec {
    const char *name;
    c::IntegratorConfig cfg;
    std::uint32_t spp;
    std::uint32_t max_bounces;
    double mean_tol;
    double roi_tol;
    double shoulder_tol;
    bool compare_b0_ref;
  };
  const std::vector<IntegratorSpec> specs{
      {"direct_lighting", {.plugin_name = "direct_lighting"}, 64u, 0u, 0.04, 0.06, 0.08, true},
      {"bdpt", {.plugin_name = "bdpt"}, 256u, 3u, 0.04, 0.06, 0.08, false},
      {"pssmlt", {.plugin_name = "pssmlt", .mlt_bootstrap_samples = 4096u, .mlt_num_chains = 256u},
       128u, 3u, 0.12, 0.18, 0.22, false},
      {"mmlt", {.plugin_name = "mmlt", .mlt_bootstrap_samples = 8192u, .mlt_num_chains = 256u},
       192u, 3u, 0.10, 0.16, 0.20, false},
      {"veach_mlt", {.plugin_name = "veach_mlt", .mlt_bootstrap_samples = 4096u, .mlt_num_chains = 256u},
       128u, 3u, 0.14, 0.20, 0.25, false},
      {"gdpt", {.plugin_name = "gdpt"}, 64u, 3u, 0.06, 0.10, 0.25, false},
      {"restir_pt", {.plugin_name = "restir_pt", .restir_spatial_rounds = 2u},
       64u, 3u, 0.06, 0.10, 0.15, false},
      {"nrc", {.plugin_name = "nrc", .nrc_mode = 0u}, 64u, 3u, 0.08, 0.12, 0.18, false},
      {"path_cached_nrc", {.plugin_name = "path", .nrc_mode = 0u, .use_nrc = true},
       64u, 3u, 0.08, 0.12, 0.18, false},
  };

  const auto pt_pin_b0 = render_image(
      engine, *compiled.scene, pin_cam, w, h,
      {.plugin_name = "path"}, 64u, 103u, 0u, true, is_cpu, "pin_path_b0");
  const auto pt_dof_b0 = render_image(
      engine, *compiled.scene, dof_cam, w, h,
      {.plugin_name = "path"}, 192u, 104u, 0u, true, is_cpu, "dof_path_b0");

  std::uint32_t seed = 200u;
  std::string first_failure;
  for (const auto &sp : specs) {
    const auto &ref_pin = sp.compare_b0_ref ? pt_pin_b0 : pt_pin;
    const auto &ref_dof = sp.compare_b0_ref ? pt_dof_b0 : pt_dof;
    const double ref_dof_sh = roi_mean_lum(ref_dof, w, 31u, 33u, 11u, 18u);
    const double ref_pin_sh = roi_mean_lum(ref_pin, w, 31u, 33u, 11u, 18u);
    const double ref_dof_fc = roi_mean_lum(ref_dof, w, 9u, 14u, 12u, 19u);
    const double ref_dof_fsh = roi_mean_lum(ref_dof, w, 17u, 19u, 12u, 18u);
    const double ref_dof_rc = roi_mean_lum(ref_dof, w, 35u, 40u, 11u, 18u);

    const auto got_pin = render_image(
        engine, *compiled.scene, pin_cam, w, h, sp.cfg, sp.spp, ++seed,
        sp.max_bounces, true, is_cpu, std::string{sp.name} + "_pin");
    const auto got_dof = render_image(
        engine, *compiled.scene, dof_cam, w, h, sp.cfg, sp.spp, ++seed,
        sp.max_bounces, true, is_cpu, std::string{sp.name} + "_dof");

    const double got_pin_sh = roi_mean_lum(got_pin, w, 31u, 33u, 11u, 18u);
    const double got_dof_fc = roi_mean_lum(got_dof, w, 9u, 14u, 12u, 19u);
    const double got_dof_fsh = roi_mean_lum(got_dof, w, 17u, 19u, 12u, 18u);
    const double got_dof_rc = roi_mean_lum(got_dof, w, 35u, 40u, 11u, 18u);
    const double got_dof_sh = roi_mean_lum(got_dof, w, 31u, 33u, 11u, 18u);

    const bool pin_ok =
        std::abs(got_pin.mean_lum - ref_pin.mean_lum) <= sp.mean_tol * ref_pin.mean_lum &&
        std::abs(got_pin.mean_alpha - ref_pin.mean_alpha) <= 0.03 &&
        got_pin_sh <= 2.0 * std::max(ref_pin_sh, 0.02);
    const bool dof_ok =
        got_dof_sh > 2.8 * std::max(got_pin_sh, 1.0e-4) &&
        got_dof_fsh <= 1.35 * std::max(ref_dof_fsh, 0.05) &&
        std::abs(got_dof.mean_lum - ref_dof.mean_lum) <= sp.mean_tol * ref_dof.mean_lum &&
        std::abs(got_dof_fc - ref_dof_fc) <= sp.roi_tol * ref_dof_fc &&
        std::abs(got_dof_rc - ref_dof_rc) <= sp.roi_tol * ref_dof_rc &&
        std::abs(got_dof_sh - ref_dof_sh) <= sp.shoulder_tol * ref_dof_sh &&
        std::abs(got_dof.mean_alpha - ref_dof.mean_alpha) <= 0.03;

    std::cout << (pin_ok && dof_ok ? "[PASS] " : "[FAIL] ") << sp.name
              << ": pin=" << got_pin.mean_lum << "(ref " << ref_pin.mean_lum << ")"
              << " dof=" << got_dof.mean_lum << "(ref " << ref_dof.mean_lum << ")"
              << " fc=" << got_dof_fc << "(ref " << ref_dof_fc << ")"
              << " rc=" << got_dof_rc << "(ref " << ref_dof_rc << ")"
              << " sh=" << got_dof_sh << "(ref " << ref_dof_sh << ")"
              << " fsh=" << got_dof_fsh << "(ref " << ref_dof_fsh << ")"
              << " a=" << got_dof.mean_alpha << "(ref " << ref_dof.mean_alpha << ")\n";
    if (!pin_ok && first_failure.empty()) {
      first_failure = std::string{sp.name} + ": pinhole control diverged";
    } else if (!dof_ok && first_failure.empty()) {
      first_failure = std::string{sp.name} + ": thin-lens DoF parity failed";
    }
  }
  require(first_failure.empty(), first_failure);
}

void check_compound_lens_rejection(b::Engine &engine, bool is_cpu) {
  auto snap = cornell::make_cornell_box(false, false);
  auto slab = psycles::io::read_prescription(kOpticalFixtures / "slab.lensx", 36, 2, 1.e9);
  const auto lens = std::make_shared<const c::CompoundLens>(optics::compile(slab));
  require(lens && lens->valid(), "failed to compile slab.lensx");

  const auto standard_cam = make_dof_camera(16u, 12u, 0.85f, 3.0f, 0.15f, 0u, 0.0f, 1.0f);
  auto compound_cam = standard_cam;
  compound_cam.model.kind = c::CameraModelKind::compound_lens;
  compound_cam.model.compound_lens = lens;
  compound_cam.focal_distance = float(0.001 * slab.focus);
  compound_cam.aperture_radius = lens->aperture_extent();

  auto compiled = engine.compile_scene(snap);
  require(compiled.ok() && compiled.scene, "rejection scene compile failed");

  const std::vector<c::IntegratorConfig> projective_integrators{
      {.plugin_name = "bdpt"},
      {.plugin_name = "pssmlt", .mlt_bootstrap_samples = 64u, .mlt_num_chains = 16u},
      {.plugin_name = "mmlt", .mlt_bootstrap_samples = 64u, .mlt_num_chains = 16u},
      {.plugin_name = "veach_mlt", .mlt_bootstrap_samples = 64u, .mlt_num_chains = 16u},
      {.plugin_name = "gdpt"},
      {.plugin_name = "restir_pt"},
      {.plugin_name = "nrc", .nrc_mode = 0u},
      {.plugin_name = "path", .nrc_mode = 0u, .use_nrc = true},
  };

  auto expect_invalid_arg = [&](const c::CameraDesc &bad_cam, const c::IntegratorConfig &cfg,
                                const char *expected_substr, const char *tag) {
    c::SceneSnapshot tmp = snap;
    tmp.cameras.at(*tmp.active_camera) = bad_cam;
    auto comp_bad = engine.compile_scene(tmp);
    require(comp_bad.ok() && comp_bad.scene, "bad camera compile failed");
    c::RenderSettings settings{};
    settings.full_extent = {16u, 12u};
    settings.pixel_filter = c::PixelFilter::box;
    settings.filter_width = 1.0f;
    settings.integrator.integrator_config = cfg;
    settings.integrator.caustics_solver.clear();
    settings.integrator.spectrum.plugin_name = "srgb";
    settings.passes = {{.kind = c::PassKind::combined, .channels = 4u},
                       {.kind = c::PassKind::sample_count, .channels = 1u}};
    bool threw = false;
    try {
      (void)engine.create_session(*comp_bad.scene, settings);
    } catch (const std::invalid_argument &e) {
      threw = true;
      require(std::string{e.what()}.find(expected_substr) != std::string::npos,
              std::string{tag} + ": unexpected invalid_argument: " + e.what());
    }
    require(threw, std::string{tag} + ": failed to reject unsupported camera");
  };

  for (const auto &cfg : projective_integrators) {
    expect_invalid_arg(compound_cam, cfg, "projective sensor", cfg.plugin_name.c_str());
  }

  auto c3de_cam = standard_cam;
  c3de_cam.model.kind = c::CameraModelKind::classic_3de;
  c3de_cam.model.classic_3de.distortion = 0.08f;
  auto opencv_cam = standard_cam;
  opencv_cam.model.kind = c::CameraModelKind::opencv_pinhole;
  opencv_cam.model.opencv_pinhole = {
      .width = 64u, .height = 48u, .fx = 50.0f, .fy = 50.0f, .cx = 32.0f, .cy = 24.0f,
      .distortion = {-0.2f, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  auto eq_cam = standard_cam;
  eq_cam.model.kind = c::CameraModelKind::equidistant;
  eq_cam.model.equidistant = {
      .width = 64u, .height = 48u, .fx = 30.0f, .fy = 30.0f, .cx = 32.0f, .cy = 24.0f};
  auto pano_cam = standard_cam;
  pano_cam.projection = c::CameraProjection::panorama;
  pano_cam.aperture_radius = 0.0f;
  for (const auto &cfg : {c::IntegratorConfig{.plugin_name = "bdpt"},
                          c::IntegratorConfig{.plugin_name = "restir_pt"},
                          c::IntegratorConfig{.plugin_name = "nrc", .nrc_mode = 0u}}) {
    const std::string c3de_tag = std::string{"classic_3de/"} + cfg.plugin_name;
    const std::string opencv_tag = std::string{"opencv_pinhole/"} + cfg.plugin_name;
    const std::string eq_tag = std::string{"equidistant/"} + cfg.plugin_name;
    const std::string pano_tag = std::string{"panorama/"} + cfg.plugin_name;
    expect_invalid_arg(c3de_cam, cfg, "projective sensor", c3de_tag.c_str());
    expect_invalid_arg(opencv_cam, cfg, "projective sensor", opencv_tag.c_str());
    expect_invalid_arg(eq_cam, cfg, "projective sensor", eq_tag.c_str());
    expect_invalid_arg(pano_cam, cfg, "panorama", pano_tag.c_str());
  }

  // Verify the host engine remains completely usable for standard thin-lens DoF after rejection.
  const auto recovered_bdpt = render_image(
      engine, *compiled.scene, standard_cam, 16u, 12u,
      {.plugin_name = "bdpt"}, 8u, 777u, 3u, false, is_cpu, "recovery_bdpt");
  const auto recovered_restir = render_image(
      engine, *compiled.scene, standard_cam, 16u, 12u,
      {.plugin_name = "restir_pt"}, 8u, 778u, 3u, false, is_cpu, "recovery_restir");
  require(recovered_bdpt.mean_lum > 0.01 && recovered_restir.mean_lum > 0.01,
          "engine recovery render after compound_lens rejection failed");
  std::cout << "[PASS] unsupported compound_lens/classic_3de/panorama rejection + recovery\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    Context context{argv[0]};
    const std::string backend = argc > 1 ? argv[1] : "fallback";
    Device device = context.create_device(backend);
    const bool is_cpu = psycles::platform::execution_policy(device).is_scalar_cpu();

    b::EngineConfig options{};
    options.scheduler = is_cpu ? b::PathScheduler::megakernel
                               : b::PathScheduler::wavefront_staged;
    options.wavefront_frame_capacity = 2048u;
    b::Engine engine{Device{device.impl_shared()}, options};

    check_compound_lens_rejection(engine, is_cpu);
    check_reverse_splat_dof(engine, is_cpu);
    check_pinhole_vs_dof_parity(engine, is_cpu);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL luisa_custom_integrators_dof: " << e.what() << '\n';
    return 1;
  }
}
