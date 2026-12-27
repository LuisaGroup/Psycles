#include "cornell_scene.h"
#include "custom_integrator_replay_fixture.h"

#include "../src/render/integrators/transport/bidir/surface.h"
#include "../src/render/shaders/context/kernel_globals.h"
#include "../src/render/shaders/context/shadow.h"
#include "../src/render/world/compiled_scene.h"
#include "../src/render/world/scene_data.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/core/device/pack.h>
#include <psycles/core/device/transform.h>
#include <psycles/platform/device_execution.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/render/sensors/projection.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace b = psycles::render;
namespace bd = psycles::render::detail;
namespace bdb = psycles::render::detail::bidir;
namespace c = psycles::scene;
namespace nc = psycles::compiler::node_type;
namespace shaders = psycles::render::shaders;
namespace vt_fix = psycles::test_support::vt_cache;
using luisa::compute::BufferFloat;
using luisa::compute::Context;
using luisa::compute::Device;
using luisa::compute::Kernel1D;
using luisa::compute::Stream;
using luisa::compute::Var;
using luisa::compute::make_float2;
using luisa::compute::make_float3;
using luisa::compute::make_ray;
using luisa::compute::synchronize;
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

[[nodiscard]] c::TriangleMeshDesc make_uv_quad(
    psycles::Vec3f p0, psycles::Vec3f p1, psycles::Vec3f p2, psycles::Vec3f p3,
    psycles::Vec3f normal, float u_rep, float v_rep, c::MaterialId mat_id) {
  c::TriangleMeshDesc mesh;
  mesh.positions = {p0, p1, p2, p3};
  mesh.normals = {c::MeshAttributeDomain::point, {normal, normal, normal, normal}};
  mesh.uv = {c::MeshAttributeDomain::corner,
             {{0.0f, 0.0f},
              {u_rep, 0.0f},
              {u_rep, v_rep},
              {0.0f, 0.0f},
              {u_rep, v_rep},
              {0.0f, v_rep}}};
  mesh.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
  mesh.material_slots = {mat_id};
  mesh.triangle_material_slots = {0u, 0u};
  return mesh;
}

[[nodiscard]] c::ImageDesc make_high_freq_mip_image(
    std::uint32_t width = 512u, std::uint32_t height = 512u) {
  std::vector<std::uint8_t> px(static_cast<std::size_t>(width) * height * 4u, 255u);
  for (std::uint32_t y = 0u; y < height; ++y) {
    for (std::uint32_t x = 0u; x < width; ++x) {
      const std::size_t o = (static_cast<std::size_t>(y) * width + x) * 4u;
      const bool block8 = (((x >> 3u) ^ (y >> 3u)) & 1u) != 0u;
      const bool fine = ((x ^ y) & 1u) != 0u;
      px[o + 0u] = block8 ? 250u : 10u;
      px[o + 1u] = block8 ? 10u : 250u;
      px[o + 2u] = fine ? 220u : 20u;
      px[o + 3u] = 255u;
    }
  }
  return c::ImageDesc{
      .name = "high_freq_mip.png",
      .source_format = "png",
      .color_space = c::ImageColorSpace::data,
      .alpha_type = c::ImageAlphaType::straight,
      .width = width,
      .height = height,
      .encoded_data = vt_fix::encode_png_rgba8(width, height, px)};
}

[[nodiscard]] c::ShaderGraph make_wave_bump_diffuse_shader(psycles::Vec3f albedo) {
  c::ShaderGraph g;
  const auto tc = g.add_node(nc::texture_coordinate, "BumpTC");
  const auto p2v = g.add_node(nc::point_to_vector, "BumpUv");
  const auto wave = g.add_node(nc::wave_texture, "Wave");
  const auto bump = g.add_node(nc::bump, "Bump");
  const auto bsdf = g.add_node(nc::diffuse_bsdf, "BumpDiff");
  require(g.set_property(wave, "WaveType", c::SocketValue::string("BANDS")) &&
              g.set_property(wave, "BandsDirection", c::SocketValue::string("X")) &&
              g.set_property(wave, "Profile", c::SocketValue::string("SIN")) &&
              g.set_input(wave, "Scale", c::SocketValue::floating(6.0f)) &&
              g.set_input(wave, "Distortion", c::SocketValue::floating(0.0f)) &&
              g.set_input(wave, "Detail", c::SocketValue::floating(0.0f)) &&
              g.set_input(bump, "Strength", c::SocketValue::floating(0.9f)) &&
              g.set_input(bump, "Distance", c::SocketValue::floating(0.25f)) &&
              g.set_input(bump, "FilterWidth", c::SocketValue::floating(0.1f)) &&
              g.set_property(bump, "Invert", c::SocketValue::boolean(false)) &&
              g.set_property(bump, "UseObjectSpace", c::SocketValue::boolean(false)) &&
              g.set_input(bsdf, "Color", c::SocketValue::color(albedo)) &&
              g.set_input(bsdf, "Roughness", c::SocketValue::floating(0.0f)) &&
              g.connect({tc, "UV"}, p2v, "Point") &&
              g.connect({p2v, "Vector"}, wave, "Vector") &&
              g.connect({wave, "Factor"}, bump, "Height") &&
              g.connect({bump, "Normal"}, bsdf, "Normal"),
          "failed to configure wave bump shader");
  g.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return g;
}

[[nodiscard]] c::ShaderGraph make_huang_hair_shader(float roughness, float radial_roughness) {
  c::ShaderGraph g;
  const auto hair = g.add_node(nc::principled_hair_bsdf, "HuangHair");
  require(g.set_property(hair, "Model", c::SocketValue::string("HUANG")) &&
              g.set_property(hair, "Parametrization", c::SocketValue::string("COLOR")) &&
              g.set_input(hair, "Color", c::SocketValue::color({0.65f, 0.42f, 0.24f})) &&
              g.set_input(hair, "Roughness", c::SocketValue::floating(roughness)) &&
              g.set_input(hair, "RadialRoughness", c::SocketValue::floating(radial_roughness)) &&
              g.set_input(hair, "IOR", c::SocketValue::floating(1.55f)) &&
              g.set_input(hair, "AspectRatio", c::SocketValue::floating(0.85f)) &&
              g.set_input(hair, "R", c::SocketValue::floating(1.0f)) &&
              g.set_input(hair, "TT", c::SocketValue::floating(1.0f)) &&
              g.set_input(hair, "TRT", c::SocketValue::floating(1.0f)),
          "failed to configure huang hair shader");
  g.set_root(c::ShaderDomain::surface, c::OutputRef{hair, "Closure"});
  return g;
}

[[nodiscard]] c::CameraDesc make_test_camera(float aperture_radius = 0.0f) {
  return c::CameraDesc{
      .projection = c::CameraProjection::perspective,
      .transform = make_frame(
          {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
          {0.0f, 0.0f, 4.0f}),
      .field_of_view = 1.0f,
      .horizontal_field_of_view = 1.0f,
      .sensor_fit = c::CameraSensorFit::vertical,
      .aperture_radius = aperture_radius,
      .focal_distance = 4.0f};
}

struct RoiStats {
  std::array<double, 3u> mean_rgb{};
  std::array<double, 3u> stddev_rgb{};
  double mean_lum{};
  double stddev_lum{};
  double stddev_rg_chroma{};
};

[[nodiscard]] RoiStats compute_roi_stats(
    const std::vector<float> &rgba, std::uint32_t width,
    std::uint32_t x0, std::uint32_t x1_excl,
    std::uint32_t y0, std::uint32_t y1_excl) noexcept {
  std::array<double, 3u> sum{};
  double lum_sum = 0.0;
  double chroma_sum = 0.0;
  std::uint32_t n = 0u;
  for (std::uint32_t y = y0; y < y1_excl; ++y) {
    for (std::uint32_t x = x0; x < x1_excl; ++x) {
      const std::size_t i = (static_cast<std::size_t>(y) * width + x) * 4u;
      for (std::size_t ch = 0u; ch < 3u; ++ch) {
        sum[ch] += static_cast<double>(rgba[i + ch]);
      }
      lum_sum += 0.2126 * std::max(0.0, static_cast<double>(rgba[i + 0u])) +
                 0.7152 * std::max(0.0, static_cast<double>(rgba[i + 1u])) +
                 0.0722 * std::max(0.0, static_cast<double>(rgba[i + 2u]));
      const double rv = std::max(0.0, static_cast<double>(rgba[i + 0u]));
      const double gv = std::max(0.0, static_cast<double>(rgba[i + 1u]));
      chroma_sum += (rv - gv) / (rv + gv + 1.0e-4);
      ++n;
    }
  }
  const double inv = n > 0u ? 1.0 / static_cast<double>(n) : 0.0;
  RoiStats st{};
  for (std::size_t ch = 0u; ch < 3u; ++ch) {
    st.mean_rgb[ch] = sum[ch] * inv;
  }
  st.mean_lum = lum_sum * inv;
  const double mean_chroma = chroma_sum * inv;
  std::array<double, 3u> sq{};
  double lum_sq = 0.0;
  double chroma_sq = 0.0;
  for (std::uint32_t y = y0; y < y1_excl; ++y) {
    for (std::uint32_t x = x0; x < x1_excl; ++x) {
      const std::size_t i = (static_cast<std::size_t>(y) * width + x) * 4u;
      for (std::size_t ch = 0u; ch < 3u; ++ch) {
        const double d = static_cast<double>(rgba[i + ch]) - st.mean_rgb[ch];
        sq[ch] += d * d;
      }
      const double lum = 0.2126 * std::max(0.0, static_cast<double>(rgba[i + 0u])) +
                         0.7152 * std::max(0.0, static_cast<double>(rgba[i + 1u])) +
                         0.0722 * std::max(0.0, static_cast<double>(rgba[i + 2u]));
      const double dl = lum - st.mean_lum;
      lum_sq += dl * dl;
      const double rv = std::max(0.0, static_cast<double>(rgba[i + 0u]));
      const double gv = std::max(0.0, static_cast<double>(rgba[i + 1u]));
      const double dc = ((rv - gv) / (rv + gv + 1.0e-4)) - mean_chroma;
      chroma_sq += dc * dc;
    }
  }
  for (std::size_t ch = 0u; ch < 3u; ++ch) {
    st.stddev_rgb[ch] = std::sqrt(sq[ch] * inv);
  }
  st.stddev_lum = std::sqrt(lum_sq * inv);
  st.stddev_rg_chroma = std::sqrt(chroma_sq * inv);
  return st;
}

struct RenderWithTelemetry {
  std::vector<float> rgba;
  std::vector<float> counts;
  b::TextureLodTelemetry lod;
  bool has_lod{false};
};

[[nodiscard]] RenderWithTelemetry render_scene(
    Device &device, const c::SceneSnapshot &snap, const c::RenderSettings &settings,
    std::uint32_t spp, b::TextureMipMode mip_mode, bool capture_lod,
    std::string_view label) {
  b::EngineConfig opts{
      .next_event_estimation = true,
      .enable_fast_math = true,
      .scheduler = b::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 2048u,
      .virtual_texture_cache = {
          .enabled = true,
          .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
          .physical_tile_size = 64u,
          .mip_mode = mip_mode},
      .direct_texture_mip_mode = mip_mode};
  RenderWithTelemetry out{};
  if (capture_lod) {
    opts.texture_lod_telemetry = b::TextureLodTelemetryRequest{
        .capture_per_pixel = true,
        .callback = [&](const b::TextureLodTelemetry &t) {
          out.lod = t;
          out.has_lod = true;
        }};
  }
  b::Engine eng{Device{device.impl_shared()}, opts};
  const auto comp = eng.compile_scene(snap, settings);
  if (!comp.ok()) {
    for (const auto &d : comp.diagnostics) {
      std::cerr << label << " diag: " << d.message << '\n';
    }
  }
  require(comp.ok() && comp.scene != nullptr, std::string{label} + ": compile_scene failed");
  auto sess = eng.create_session(*comp.scene, settings);
  require(sess != nullptr, std::string{label} + ": create_session failed");
  psycles::io::MemoryOutputSink sink;
  require(sess->render_samples({.first = 0u, .count = spp, .offset = 0u, .total = spp}, sink),
          std::string{label} + ": render_samples failed");
  const auto *combined = sink.find(c::PassKind::combined);
  const auto *counts = sink.find(c::PassKind::sample_count);
  require(combined != nullptr && counts != nullptr,
          std::string{label} + ": missing Combined or SampleCount pass");
  const std::size_t npix =
      static_cast<std::size_t>(settings.full_extent.width) * settings.full_extent.height;
  require(combined->pixels.size() == npix * 4u && counts->pixels.size() == npix,
          std::string{label} + ": buffer size mismatch");
  for (std::size_t i = 0u; i < npix; ++i) {
    require(counts->pixels[i] == static_cast<float>(spp),
            std::string{label} + ": SampleCount mismatch");
    for (std::size_t ch = 0u; ch < 4u; ++ch) {
      require(std::isfinite(combined->pixels[i * 4u + ch]),
              std::string{label} + ": non-finite pixel value");
    }
  }
  out.rgba = combined->pixels;
  out.counts = counts->pixels;
  if (capture_lod) {
    require(out.has_lod, std::string{label} + ": TextureLodTelemetry callback did not fire");
  }
  return out;
}

[[nodiscard]] c::RenderSettings make_scene1_settings(
    std::string_view plugin, bool use_nrc = false,
    bool sample_scaled_diff = false,
    c::SecondaryFootprint secondary_footprint = c::SecondaryFootprint::ray_cone,
    std::uint32_t mlt_boot = 2048u, std::uint32_t mlt_chains = 128u) {
  auto s = make_render_settings(plugin, 3u, use_nrc, false, 6u, 2u);
  s.full_extent = {48u, 32u};
  s.window = {0u, 0u, 48u, 32u};
  s.seed = 707u;
  s.sample_scaled_differentials = sample_scaled_diff;
  s.secondary_footprint = secondary_footprint;
  auto &cfg = s.integrator.integrator_config;
  cfg.nrc_mode = 0u;
  cfg.mlt_bootstrap_samples = mlt_boot;
  cfg.mlt_num_chains = mlt_chains;
  cfg.nrc_train_batch_size = 512u;
  cfg.nrc_train_suffix_bounces = 3u;
  cfg.nrc_hash_table_log2 = 12u;
  s.integrator.nee_ris_candidates = 1u;
  s.integrator.max_bounces = 3u;
  s.integrator.diffuse_bounces = 2u;
  s.integrator.glossy_bounces = 2u;
  return s;
}

[[nodiscard]] c::SceneSnapshot build_scene1(float aperture_radius = 0.0f) {
  c::SceneSnapshot snap;
  snap.images.emplace(c::ImageId{1u}, make_high_freq_mip_image(512u, 512u));

  std::uint32_t shader_idx = 0u;
  snap.materials.emplace(
      c::MaterialId{100u},
      c::MaterialDesc{.name = "WorldBg",
                      .shader = make_solid_background_shader({0.18f, 0.20f, 0.24f}, 0.25f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
  snap.world_shader = c::MaterialId{100u};
  snap.world_sampling = c::WorldSampling::automatic;

  snap.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "TexturedVtDiff",
                      .shader = make_textured_diffuse_shader(c::ImageId{1u}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
  snap.materials.emplace(
      c::MaterialId{2u},
      c::MaterialDesc{.name = "WaveBumpDiff",
                      .shader = make_wave_bump_diffuse_shader({0.78f, 0.72f, 0.65f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});

  c::ShaderGraph glossy;
  const auto gl = glossy.add_node(nc::glossy_bsdf, "FloorGlossy");
  require(glossy.set_input(gl, "Color", c::SocketValue::color({0.95f, 0.95f, 0.95f})) &&
              glossy.set_input(gl, "Roughness", c::SocketValue::floating(0.45f)),
          "glossy floor");
  glossy.set_root(c::ShaderDomain::surface, c::OutputRef{gl, "Closure"});
  snap.materials.emplace(
      c::MaterialId{3u},
      c::MaterialDesc{.name = "FloorGlossyMat",
                      .shader = std::move(glossy),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});

  std::uint32_t obj_idx = 0u;
  auto add_q = [&](std::uint32_t id, c::TriangleMeshDesc mesh) {
    snap.geometries.emplace(c::GeometryId{id}, std::move(mesh));
    snap.instances.emplace(
        c::InstanceId{id},
        c::InstanceDesc{.geometry = c::GeometryId{id},
                        .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++}});
  };

  // Quad A (left): primary VT quad + reflection target.
  add_q(1u, make_uv_quad(
      {-3.2f, -0.6f, 0.0f}, {-0.15f, -0.6f, 0.0f},
      {-0.15f, 2.2f, 0.0f}, {-3.2f, 2.2f, 0.0f},
      {0.0f, 0.0f, 1.0f}, 0.7f, 0.7f, c::MaterialId{1u}));
  // Quad B (right): smooth wave bump quad catching oblique +X light.
  add_q(2u, make_uv_quad(
      {0.15f, -0.6f, 0.0f}, {3.2f, -0.6f, 0.0f},
      {3.2f, 2.2f, 0.0f}, {0.15f, 2.2f, 0.0f},
      {0.0f, 0.0f, 1.0f}, 1.0f, 1.0f, c::MaterialId{2u}));
  // Quad C (lower strip): glossy floor reflecting rays from camera onto Quad A.
  add_q(3u, make_uv_quad(
      {-3.2f, -1.1f, -0.1f}, {-0.15f, -1.1f, -0.1f},
      {-0.15f, -1.1f, 3.0f}, {-3.2f, -1.1f, 3.0f},
      {0.0f, 1.0f, 0.0f}, 1.0f, 1.0f, c::MaterialId{3u}));

  c::LightDesc key{};
  key.name = "ObliqueAreaKey";
  key.type = c::LightType::area;
  // Area lights emit along -Z in local space, so +Z points opposite the light direction.
  const psycles::Vec3f lz = {0.76f, 0.35f, 0.55f};
  const float inv_lz = 1.0f / std::sqrt(lz.x * lz.x + lz.y * lz.y + lz.z * lz.z);
  const psycles::Vec3f zn{lz.x * inv_lz, lz.y * inv_lz, lz.z * inv_lz};
  const psycles::Vec3f up{0.0f, 1.0f, 0.0f};
  const psycles::Vec3f xr{
      up.y * zn.z - up.z * zn.y,
      up.z * zn.x - up.x * zn.z,
      up.x * zn.y - up.y * zn.x};
  const float inv_x = 1.0f / std::sqrt(xr.x * xr.x + xr.y * xr.y + xr.z * xr.z);
  const psycles::Vec3f xn{xr.x * inv_x, xr.y * inv_x, xr.z * inv_x};
  const psycles::Vec3f yn{
      zn.y * xn.z - zn.z * xn.y,
      zn.z * xn.x - zn.x * xn.z,
      zn.x * xn.y - zn.y * xn.x};
  key.transform = make_frame(xn, yn, zn, {4.2f, 1.6f, 2.2f});
  key.size = 1.6f;
  key.size_y = 1.6f;
  key.color = {1.0f, 0.96f, 0.90f};
  key.power = 450.0f;
  key.opaque_to_camera = false;
  key.use_mis = true;
  c::ensure_source_metadata(key).shader_index = shader_idx++;
  c::ensure_source_metadata(key).object_index = obj_idx++;
  snap.lights.emplace(c::LightId{1u}, key);

  snap.cameras.emplace(c::CameraId{1u}, make_test_camera(aperture_radius));
  snap.active_camera = c::CameraId{1u};
  return snap;
}

void test_differentials_and_lod(Device &device) {
  std::cout << "[Subtest 1] VT Mip LOD, TextureLodTelemetry, Bump, DoF & Footprint parity...\n";
  const auto scene_pinhole = build_scene1(0.0f);
  const auto path_settings = make_scene1_settings("path");

  const auto pt_mip0 = render_scene(
      device, scene_pinhole, path_settings, 16u, b::TextureMipMode::mip0, true, "pt_mip0");
  const auto pt_iso = render_scene(
      device, scene_pinhole, path_settings, 16u, b::TextureMipMode::isotropic, true, "pt_iso");

  // Quad A interior ROI: px [4..20), py [3..18).
  const auto mip0_roi = compute_roi_stats(pt_mip0.rgba, 48u, 4u, 20u, 3u, 18u);
  const auto pt_vt_roi = compute_roi_stats(pt_iso.rgba, 48u, 4u, 20u, 3u, 18u);
  const auto pt_bump_roi = compute_roi_stats(pt_iso.rgba, 48u, 28u, 44u, 3u, 18u);

  double vt_rmse_sum = 0.0;
  std::uint32_t vt_cnt = 0u;
  for (std::uint32_t y = 3u; y < 18u; ++y) {
    for (std::uint32_t x = 4u; x < 20u; ++x) {
      const std::size_t i = (static_cast<std::size_t>(y) * 48u + x) * 4u;
      for (std::size_t ch = 0u; ch < 3u; ++ch) {
        const double d = static_cast<double>(pt_mip0.rgba[i + ch]) - pt_iso.rgba[i + ch];
        vt_rmse_sum += d * d;
      }
      ++vt_cnt;
    }
  }
  const double vt_mip0_vs_iso_rmse = std::sqrt(vt_rmse_sum / (3.0 * vt_cnt));
  std::cout << "  [PT ref] pri_hits=" << pt_iso.lod.primary_hit_count
            << " pri_mip=" << pt_iso.lod.primary_mean_sampled_mip
            << " sec_hits=" << pt_iso.lod.secondary_hit_count
            << " vt_mip0_vs_iso_rmse=" << vt_mip0_vs_iso_rmse
            << " vt_rg_std(m0/iso)=" << mip0_roi.stddev_rg_chroma << "/" << pt_vt_roi.stddev_rg_chroma
            << " bump_lum(mean/std)=" << pt_bump_roi.mean_lum << "/" << pt_bump_roi.stddev_lum
            << '\n';
  require(pt_iso.lod.primary_hit_count > 0u && pt_iso.lod.primary_mean_sampled_mip >= 1.5,
          "PT reference did not select coarse VT mip levels");
  require(vt_mip0_vs_iso_rmse > 0.025 &&
              pt_vt_roi.stddev_rg_chroma < 0.35 * std::max(mip0_roi.stddev_rg_chroma, 1.0e-5),
          "PT mip0 vs isotropic did not separate coarse filtering on Quad A");
  require(pt_bump_roi.mean_lum > 0.05 && pt_bump_roi.stddev_lum > 0.02,
          "PT bump ROI failed to show wave ridge contrast");

  struct IntSpec {
    const char *plugin;
    const char *tag;
    bool use_nrc;
    std::uint32_t spp;
    double rgb_tol;
    double bump_tol;
  };
  const std::array<IntSpec, 8u> specs{{
      {"bdpt", "bdpt", false, 16u, 0.06, 0.08},
      {"pssmlt", "pssmlt", false, 32u, 0.12, 0.15},
      {"mmlt", "mmlt", false, 32u, 0.12, 0.15},
      {"veach_mlt", "veach_mlt", false, 32u, 0.12, 0.15},
      {"gdpt", "gdpt", false, 16u, 0.06, 0.08},
      {"restir_pt", "restir_pt", false, 16u, 0.06, 0.08},
      {"nrc", "nrc", false, 16u, 0.12, 0.15},
      {"path", "path_cached_nrc", true, 16u, 0.06, 0.08},
  }};
  std::vector<std::string> lod_failures;
  for (const auto &sp : specs) {
    const auto s = make_scene1_settings(sp.plugin, sp.use_nrc);
    const auto res = render_scene(
        device, scene_pinhole, s, sp.spp, b::TextureMipMode::isotropic, true, sp.tag);
    const auto vt_roi = compute_roi_stats(res.rgba, 48u, 4u, 20u, 3u, 18u);
    const auto bump_roi = compute_roi_stats(res.rgba, 48u, 28u, 44u, 3u, 18u);
    const double mip_diff =
        std::abs(res.lod.primary_mean_sampled_mip - pt_iso.lod.primary_mean_sampled_mip);
    const double rgb_err = std::max({
        std::abs(vt_roi.mean_rgb[0] - pt_vt_roi.mean_rgb[0]) / std::max(pt_vt_roi.mean_rgb[0], 0.05),
        std::abs(vt_roi.mean_rgb[1] - pt_vt_roi.mean_rgb[1]) / std::max(pt_vt_roi.mean_rgb[1], 0.05),
        std::abs(vt_roi.mean_rgb[2] - pt_vt_roi.mean_rgb[2]) / std::max(pt_vt_roi.mean_rgb[2], 0.05)});
    const double bump_rel = std::abs(bump_roi.mean_lum - pt_bump_roi.mean_lum) / pt_bump_roi.mean_lum;
    std::cout << "  [" << sp.tag << "] pri_hits=" << res.lod.primary_hit_count
              << " pri_mip=" << res.lod.primary_mean_sampled_mip
              << " vt_rg_std=" << vt_roi.stddev_rg_chroma
              << " rgb_rel=" << rgb_err
              << " bump_mean=" << bump_roi.mean_lum
              << " bump_std=" << bump_roi.stddev_lum
              << " bump_rel=" << bump_rel << '\n';
    if (!(res.lod.primary_hit_count > 0u && res.lod.primary_mean_sampled_mip >= 1.5 &&
          mip_diff <= 0.35)) {
      lod_failures.push_back(std::string{sp.tag} + ": primary VT LOD telemetry mismatch");
    }
    if (!(rgb_err <= sp.rgb_tol &&
          vt_roi.stddev_rg_chroma < 0.40 * std::max(mip0_roi.stddev_rg_chroma, 1.0e-5))) {
      lod_failures.push_back(std::string{sp.tag} + ": VT filtered ROI mismatch vs path");
    }
    if (!(bump_roi.stddev_lum > 0.02 && bump_rel <= sp.bump_tol)) {
      lod_failures.push_back(std::string{sp.tag} + ": bump contrast/luminance mismatch vs path");
    }
  }
  if (!lod_failures.empty()) {
    for (const auto &msg : lod_failures) {
      std::cerr << "  FAIL: " << msg << '\n';
    }
    require(false, lod_failures.front());
  }

  // MLT bootstrap / chain-init replay suppression check: spp=2 => 3072 mutations vs 8704 replay walks.
  for (const char *mlt : {"pssmlt", "mmlt"}) {
    const auto s = make_scene1_settings(mlt, false, false, c::SecondaryFootprint::ray_cone,
                                        8192u, 512u);
    const auto r = render_scene(
        device, scene_pinhole, s, 2u, b::TextureMipMode::isotropic, true,
        std::string{mlt} + "_replay_suppress");
    const std::uint64_t total_muts = 48ull * 32ull * 2ull;
    std::cout << "  [" << mlt << " replay_suppress] pri_hits=" << r.lod.primary_hit_count
              << " muts=" << total_muts << '\n';
    require(r.lod.primary_hit_count > 0u && r.lod.primary_hit_count <= total_muts,
            std::string{mlt} + ": bootstrap/init replay polluted primary LOD telemetry");
  }

  // Thin-lens DoF mip retention check (aperture_radius = 0.15).
  const auto scene_dof = build_scene1(0.15f);
  for (const auto &sp : std::array<std::pair<const char *, std::uint32_t>, 6u>{{
           {"path", 16u}, {"bdpt", 16u}, {"gdpt", 16u},
           {"restir_pt", 16u}, {"veach_mlt", 24u}, {"nrc", 16u}}}) {
    const auto s = make_scene1_settings(sp.first);
    const auto r = render_scene(
        device, scene_dof, s, sp.second, b::TextureMipMode::isotropic, true,
        std::string{sp.first} + "_dof");
    const double d_mip = std::abs(r.lod.primary_mean_sampled_mip - pt_iso.lod.primary_mean_sampled_mip);
    std::cout << "  [" << sp.first << " dof] pri_mip=" << r.lod.primary_mean_sampled_mip
              << " diff=" << d_mip << '\n';
    require(r.lod.primary_hit_count > 0u && r.lod.primary_mean_sampled_mip >= 1.5 && d_mip <= 0.5,
            std::string{sp.first} + ": thin-lens DoF failed to retain pixel cone dD");
  }

  // sample_scaled_differentials=true vs false at spp=64 (expect >= 1.5 mip drop).
  double pt_scaled_lod = 0.0;
  for (const auto &sp : std::array<std::pair<const char *, std::uint32_t>, 5u>{{
           {"path", 64u}, {"bdpt", 64u}, {"gdpt", 64u}, {"restir_pt", 64u}, {"nrc", 64u}}}) {
    const auto s_off = make_scene1_settings(sp.first, false, false);
    const auto s_on = make_scene1_settings(sp.first, false, true);
    const auto r_off = render_scene(
        device, scene_pinhole, s_off, sp.second, b::TextureMipMode::isotropic, true,
        std::string{sp.first} + "_unscaled");
    const auto r_on = render_scene(
        device, scene_pinhole, s_on, sp.second, b::TextureMipMode::isotropic, true,
        std::string{sp.first} + "_scaled");
    const double drop = r_off.lod.primary_mean_continuous_lod - r_on.lod.primary_mean_continuous_lod;
    const double req_drop = r_off.lod.primary_mean_requested_mip - r_on.lod.primary_mean_requested_mip;
    if (std::string_view{sp.first} == "path") {
      pt_scaled_lod = r_on.lod.primary_mean_continuous_lod;
    }
    const double pt_match = std::abs(r_on.lod.primary_mean_continuous_lod - pt_scaled_lod);
    std::cout << "  [" << sp.first << " scaled64] lod=" << r_off.lod.primary_mean_continuous_lod
              << "->" << r_on.lod.primary_mean_continuous_lod << " (drop=" << drop
              << ", req_drop=" << req_drop << ")\n";
    require(drop >= 1.5 && req_drop >= 1.5 && pt_match <= 0.25,
            std::string{sp.first} + ": sample_scaled_differentials did not match path drop");
  }

  // SecondaryFootprint::projected vs SecondaryFootprint::ray_cone on glossy Floor -> Quad A bounce.
  double pt_cone_sec = 0.0;
  double pt_proj_sec = 0.0;
  for (const auto &sp : std::array<std::pair<const char *, std::uint32_t>, 4u>{{
           {"path", 16u}, {"bdpt", 16u}, {"gdpt", 16u}, {"restir_pt", 16u}}}) {
    const auto s_cone = make_scene1_settings(sp.first, false, false, c::SecondaryFootprint::ray_cone);
    const auto s_proj = make_scene1_settings(sp.first, false, false, c::SecondaryFootprint::projected);
    const auto r_cone = render_scene(
        device, scene_pinhole, s_cone, sp.second, b::TextureMipMode::isotropic, true,
        std::string{sp.first} + "_sec_cone");
    const auto r_proj = render_scene(
        device, scene_pinhole, s_proj, sp.second, b::TextureMipMode::isotropic, true,
        std::string{sp.first} + "_sec_proj");
    if (std::string_view{sp.first} == "path") {
      pt_cone_sec = r_cone.lod.secondary_mean_continuous_lod;
      pt_proj_sec = r_proj.lod.secondary_mean_continuous_lod;
    }
    const double delta = r_cone.lod.secondary_mean_continuous_lod - r_proj.lod.secondary_mean_continuous_lod;
    std::cout << "  [" << sp.first << " secondary] hits=(" << r_cone.lod.secondary_hit_count
              << "/" << r_proj.lod.secondary_hit_count << ") cone="
              << r_cone.lod.secondary_mean_continuous_lod << " proj="
              << r_proj.lod.secondary_mean_continuous_lod << " delta=" << delta << '\n';
    require(r_cone.lod.secondary_hit_count > 0u && r_proj.lod.secondary_hit_count > 0u,
            std::string{sp.first} + ": missing secondary VT telemetry hits");
    require(delta >= 0.4,
            std::string{sp.first} + ": ray_cone vs projected secondary LOD separation too small");
    require(std::abs(r_cone.lod.secondary_mean_continuous_lod - pt_cone_sec) <= 0.35 &&
                std::abs(r_proj.lod.secondary_mean_continuous_lod - pt_proj_sec) <= 0.35,
            std::string{sp.first} + ": secondary LOD mismatch vs path");
  }
}

[[nodiscard]] c::SceneSnapshot build_huang_hair_scene() {
  c::SceneSnapshot snap;
  std::uint32_t shader_idx = 0u;
  snap.materials.emplace(
      c::MaterialId{100u},
      c::MaterialDesc{.name = "WorldBg",
                      .shader = make_solid_background_shader({0.42f, 0.42f, 0.42f}, 0.8f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
  snap.world_shader = c::MaterialId{100u};
  snap.world_sampling = c::WorldSampling::automatic;

  snap.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "HuangHair",
                      .shader = make_huang_hair_shader(0.35f, 0.40f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});

  c::CurveGeometryDesc curves;
  curves.name = "HuangRibbonWall";
  curves.shape = c::CurveShape::ribbon;
  curves.subdivisions = 2u;
  curves.material_slots = {c::MaterialId{1u}};
  for (int i = 0; i < 9; ++i) {
    const float y = -1.2f + static_cast<float>(i) * 0.30f;
    curves.curve_first_key.push_back(static_cast<std::uint32_t>(curves.keys.size()));
    curves.curve_material_slots.push_back(0u);
    curves.keys.push_back({-1.8f, y, 0.0f, 0.22f});
    curves.keys.push_back({1.8f, y, 0.0f, 0.22f});
    curves.intercept.push_back(0.0f);
    curves.intercept.push_back(1.0f);
    curves.length.push_back(3.6f);
    curves.random.push_back(0.37f);
  }
  snap.curve_geometries.emplace(c::GeometryId{1u}, std::move(curves));
  snap.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});

  c::LightDesc key{};
  key.name = "FrontHairKey";
  key.type = c::LightType::area;
  key.transform = make_frame(
      {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
      {0.4f, 0.4f, 2.2f});
  key.size = 1.6f;
  key.size_y = 1.6f;
  key.color = {1.0f, 0.96f, 0.92f};
  key.power = 250.0f;
  key.opaque_to_camera = false;
  key.use_mis = true;
  c::ensure_source_metadata(key).shader_index = shader_idx++;
  c::ensure_source_metadata(key).object_index = 1u;
  snap.lights.emplace(c::LightId{1u}, key);

  snap.cameras.emplace(c::CameraId{1u}, make_test_camera(0.0f));
  snap.active_camera = c::CameraId{1u};
  return snap;
}

void test_huang_hair_lcg_rng(Device &device) {
  std::cout << "[Subtest 2] Huang Principled Hair lcg_state convergence & MLT replay...\n";
  const auto snap = build_huang_hair_scene();
  auto make_hair_settings = [&](std::string_view plugin, bool use_nrc = false,
                                std::uint32_t seed = 313u) {
    auto s = make_render_settings(plugin, 2u, use_nrc, false, 6u, 2u);
    s.full_extent = {24u, 24u};
    s.window = {0u, 0u, 24u, 24u};
    s.seed = seed;
    auto &cfg = s.integrator.integrator_config;
    cfg.nrc_mode = 0u;
    cfg.mlt_bootstrap_samples = 2048u;
    cfg.mlt_num_chains = 128u;
    cfg.nrc_train_batch_size = 512u;
    cfg.nrc_train_suffix_bounces = 2u;
    cfg.nrc_hash_table_log2 = 12u;
    s.integrator.nee_ris_candidates = 1u;
    s.integrator.max_bounces = 2u;
    s.integrator.diffuse_bounces = 2u;
    s.integrator.glossy_bounces = 2u;
    return s;
  };

  for (const char *plugin : {"path", "bdpt", "gdpt", "restir_pt"}) {
    const auto s = make_hair_settings(plugin);
    const auto r1 = render_scene(
        device, snap, s, 1u, b::TextureMipMode::isotropic, false,
        std::string{plugin} + "_hair_1spp");
    const auto r32 = render_scene(
        device, snap, s, 32u, b::TextureMipMode::isotropic, false,
        std::string{plugin} + "_hair_32spp");
    const auto st1 = compute_roi_stats(r1.rgba, 24u, 6u, 18u, 6u, 18u);
    const auto st32 = compute_roi_stats(r32.rgba, 24u, 6u, 18u, 6u, 18u);
    const double var1 = st1.stddev_lum * st1.stddev_lum;
    const double var32 = std::max(st32.stddev_lum * st32.stddev_lum, 1.0e-12);
    const double ratio = var1 / var32;
    std::cout << "  [" << plugin << " convergence] var1=" << var1 << " var32=" << var32
              << " ratio=" << ratio << '\n';
    require(st32.mean_lum > 0.02 && ratio >= 2.5,
            std::string{plugin} + ": Huang hair spatial variance failed to converge 1->32 spp");
  }

  const auto pt_32 = render_scene(
      device, snap, make_hair_settings("path"), 32u, b::TextureMipMode::isotropic, false,
      "path_hair_ref");
  const auto pt_roi = compute_roi_stats(pt_32.rgba, 24u, 6u, 18u, 6u, 18u);
  struct HairSpec {
    const char *plugin;
    const char *tag;
    bool use_nrc;
    std::uint32_t spp;
    double rel_tol;
  };
  const std::array<HairSpec, 8u> specs{{
      {"bdpt", "bdpt", false, 32u, 0.10},
      {"pssmlt", "pssmlt", false, 48u, 0.18},
      {"mmlt", "mmlt", false, 48u, 0.18},
      {"veach_mlt", "veach_mlt", false, 48u, 0.18},
      {"gdpt", "gdpt", false, 32u, 0.10},
      {"restir_pt", "restir_pt", false, 32u, 0.10},
      {"nrc", "nrc", false, 32u, 0.18},
      {"path", "path_cached_nrc", true, 32u, 0.15},
  }};
  std::vector<std::string> hair_failures;
  for (const auto &sp : specs) {
    const auto r = render_scene(
        device, snap, make_hair_settings(sp.plugin, sp.use_nrc),
        sp.spp, b::TextureMipMode::isotropic, false, sp.tag);
    const auto roi = compute_roi_stats(r.rgba, 24u, 6u, 18u, 6u, 18u);
    const double rel = std::abs(roi.mean_lum - pt_roi.mean_lum) / pt_roi.mean_lum;
    std::cout << "  [hair " << sp.tag << "] lum=" << roi.mean_lum << " (pt=" << pt_roi.mean_lum
              << ", rel=" << rel << ")\n";
    if (!(roi.mean_lum > 0.02 && rel <= sp.rel_tol)) {
      hair_failures.push_back(std::string{sp.tag} + ": Huang hair mean luminance mismatch vs path");
    }
  }
  if (!hair_failures.empty()) {
    for (const auto &msg : hair_failures) {
      std::cerr << "  FAIL: " << msg << '\n';
    }
    require(false, hair_failures.front());
  }

  for (const char *mlt : {"pssmlt", "mmlt"}) {
    const auto s = make_hair_settings(mlt, false, 909u);
    const auto r_a = render_scene(
        device, snap, s, 32u, b::TextureMipMode::isotropic, false, std::string{mlt} + "_det_a");
    const auto r_b = render_scene(
        device, snap, s, 32u, b::TextureMipMode::isotropic, false, std::string{mlt} + "_det_b");
    float max_diff = 0.0f;
    for (std::size_t i = 0u; i < r_a.rgba.size(); ++i) {
      max_diff = std::max(max_diff, std::abs(r_a.rgba[i] - r_b.rgba[i]));
    }
    std::cout << "  [hair " << mlt << " replay det] max_abs=" << max_diff << '\n';
    require(max_diff <= 1.0e-5f,
            std::string{mlt} + ": same-seed Huang hair MLT replay not deterministic");
  }
}

void test_ray_time_and_motion_rejection(Device &device, Stream &stream) {
  std::cout << "[Subtest 3] ray_time == 0.5f device check & motion rejection...\n";
  static_assert(bdb::kBidirDefaultRayTime == 0.5f);

  c::SceneSnapshot snap;
  snap.materials.emplace(
      c::MaterialId{100u},
      c::MaterialDesc{.name = "World",
                      .shader = make_solid_background_shader({0.1f, 0.1f, 0.1f}, 0.5f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  snap.world_shader = c::MaterialId{100u};
  snap.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "Surf",
                      .shader = make_solid_diffuse_shader({0.7f, 0.7f, 0.7f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  snap.geometries.emplace(
      c::GeometryId{1u},
      make_uv_quad({-1.0f, -1.0f, 0.0f}, {1.0f, -1.0f, 0.0f},
                   {1.0f, 1.0f, 0.0f}, {-1.0f, 1.0f, 0.0f},
                   {0.0f, 0.0f, 1.0f}, 1.0f, 1.0f, c::MaterialId{1u}));
  snap.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});
  const auto cam = make_test_camera(0.0f);
  snap.cameras.emplace(c::CameraId{1u}, cam);
  snap.active_camera = c::CameraId{1u};

  b::Engine engine{Device{device.impl_shared()}, b::EngineConfig{}};
  const auto comp = engine.compile_scene(snap);
  require(comp.ok() && comp.scene != nullptr, "ray_time fixture compile failed");
  const auto *ds = dynamic_cast<const bd::DeviceScene *>(comp.scene.get());
  require(ds != nullptr && ds->data() != nullptr, "missing DeviceScene");
  const auto scene_data = ds->data();

  const auto proj = b::sensors::make_projection(cam, 16u, 16u);
  bd::RenderKernelParameters params{};
  params.window_width = 16u;
  params.full_width = 16u;
  params.full_height = 16u;
  params.camera_near = cam.near_clip;
  params.camera_far = cam.far_clip;
  params.camera_aperture_ratio = cam.aperture_ratio;
  params.camera_inv_aperture_ratio = 1.0f / cam.aperture_ratio;
  params.camera_horizontal_tangent = proj.horizontal_tangent;
  params.camera_vertical_tangent = proj.vertical_tangent;
  params.camera_transform = psycles::core::device::pack(cam.transform);
  params.camera_inverse_transform = luisa::inverse(params.camera_transform);
  params.camera_raster_to_camera = psycles::core::device::pack(proj.raster_to_camera);
  params.camera_dx = psycles::core::device::pack(proj.dx);
  params.camera_dy = psycles::core::device::pack(proj.dy);

  Kernel1D k = [scene_data](Var<bd::RenderKernelParameters> rp, BufferFloat out) noexcept {
    const auto ray = make_ray(make_float3(0.0f, 0.0f, 4.0f),
                              make_float3(0.0f, 0.0f, -1.0f), 0.0f, 100.0f);
    bdb::BidirSurfaceContext ctx{scene_data, rp, c::CameraProjection::perspective};
    bdb::visit_surface_hit(
        scene_data, ctx, rp, ray, 0u, 0u, make_float2(0.25f, 0.25f), 4.0f,
        bdb::SurfaceHistory::camera(),
        [&](shaders::ShaderData &sd, const shaders::ClosurePool &,
            const shaders::TransformState &, const shaders::TriangleVertices &,
            const shaders::TriangleNormals &, luisa::compute::Bool) noexcept {
          out.write(0u, sd.time);
        });
    const bd::SceneKernelGlobals kg{scene_data, rp, c::CameraProjection::perspective, true, true};
    Var<bd::ShadowIntersectionCall> inter{};
    inter.instance = 0u;
    inter.primitive = 0u;
    inter.hit_type = 1u;
    inter.distance = 4.0f;
    inter.barycentric = make_float2(0.25f, 0.25f);
    Var<bd::ShadowShaderContextCall> sctx{};
    sctx.ray_time = bdb::kBidirDefaultRayTime;
    const auto shad = bd::setup_shadow_shader_data(
        scene_data, kg, ray, inter, 0.05f, 0.01f, sctx, rp);
    out.write(1u, shad.shader_data.time);
  };
  auto shader = device.compile(k);
  auto dev_out = device.create_buffer<float>(2u);
  std::array<float, 2u> times{};
  stream << shader(params, dev_out).dispatch(1u) << dev_out.copy_to(times.data()) << synchronize();
  require(times[0] == 0.5f && times[1] == 0.5f,
          "expected sd.time == 0.5f in bidir surface and shadow evaluation");

  c::SceneSnapshot motion_snap = snap;
  motion_snap.instances.at(c::InstanceId{1u}).motion.emplace_back(c::MotionTransformKey{});
  const auto motion_comp = engine.compile_scene(motion_snap);
  require(!motion_comp.ok() && !motion_comp.diagnostics.empty(),
          "expected diagnostic rejection when instance.motion is non-empty");
}

} // namespace

int main(int argc, char **argv) {
  try {
    Context context{argv[0]};
    const std::string backend = argc > 1 ? argv[1] : "fallback";
    Device device = context.create_device(backend);
    Stream stream = device.create_stream();
    test_differentials_and_lod(device);
    test_huang_hair_lcg_rng(device);
    test_ray_time_and_motion_rejection(device, stream);
    std::cout << "[PASS] luisa_custom_integrators_differentials_rng\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL luisa_custom_integrators_differentials_rng: " << e.what() << '\n';
    return 1;
  }
}
