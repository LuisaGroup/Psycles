#include "custom_integrator_replay_fixture.h"

#include "../src/render/world/compiled_scene.h"
#include "../src/render/world/scene_data.h"

#include <psycles/compiler/graph/core_nodes.h>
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
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace b = psycles::render;
namespace bd = psycles::render::detail;
namespace c = psycles::scene;
namespace nc = psycles::compiler::node_type;
namespace vt_fix = psycles::test_support::vt_cache;
using luisa::compute::Context;
using luisa::compute::Device;
using namespace psycles::test_support::custom_replay;

[[nodiscard]] c::ImageDesc make_hdri_equirect_image(
    std::uint32_t width = 512u, std::uint32_t height = 256u) {
  std::vector<std::uint8_t> rgba(static_cast<std::size_t>(width) * height * 4u, 255u);
  for (std::uint32_t y = 0u; y < height; ++y) {
    const float fy = (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
    for (std::uint32_t x = 0u; x < width; ++x) {
      const float fx = (static_cast<float>(x) + 0.5f) / static_cast<float>(width);
      const float az = std::sin(fx * 6.2831853f);
      const float dx_hs = std::sin((fx - 0.35f) * 3.14159265f);
      const float dy_hs = fy - 0.72f;
      const float hotspot = 0.72f * std::exp(-(dx_hs * dx_hs * 18.0f + dy_hs * dy_hs * 14.0f));
      const float r = std::clamp(0.18f + 0.42f * (0.5f + 0.5f * az) + hotspot, 0.05f, 1.0f);
      const float g = std::clamp(0.22f + 0.38f * fy + 0.70f * hotspot, 0.05f, 1.0f);
      const float bl = std::clamp(0.58f - 0.38f * (0.5f + 0.5f * az) + 0.25f * (1.0f - fy),
                                  0.05f, 1.0f);
      const std::size_t idx = (static_cast<std::size_t>(y) * width + x) * 4u;
      rgba[idx + 0u] = static_cast<std::uint8_t>(std::clamp(r * 255.0f, 8.0f, 255.0f));
      rgba[idx + 1u] = static_cast<std::uint8_t>(std::clamp(g * 255.0f, 8.0f, 255.0f));
      rgba[idx + 2u] = static_cast<std::uint8_t>(std::clamp(bl * 255.0f, 8.0f, 255.0f));
      rgba[idx + 3u] = 255u;
    }
  }
  auto png = vt_fix::encode_png_rgba8(width, height, rgba);
  return c::ImageDesc{.name = "hdri_equirect.png",
                      .source_format = "png",
                      .color_space = c::ImageColorSpace::data,
                      .alpha_type = c::ImageAlphaType::straight,
                      .width = width,
                      .height = height,
                      .encoded_data = std::move(png)};
}

[[nodiscard]] c::ShaderGraph make_world_env_shader(c::ImageId image_id, float strength) {
  c::ShaderGraph g;
  const auto tc = g.add_node(nc::texture_coordinate, "WorldTC");
  const auto p2v = g.add_node(nc::point_to_vector, "GenToVec");
  const auto env = g.add_node(nc::environment_texture, "EnvTex");
  const auto bg = g.add_node(nc::background, "Bg");
  require(g.set_property(env, "Image", c::SocketValue::unsigned_integer(image_id.value)) &&
              g.set_property(env, "Interpolation", c::SocketValue::string("Linear")) &&
              g.set_property(env, "Projection", c::SocketValue::string("EQUIRECTANGULAR")) &&
              g.set_property(env, "ColorSpace", c::SocketValue::string("Non-Color")) &&
              g.connect({tc, "Generated"}, p2v, "Point") &&
              g.connect({p2v, "Vector"}, env, "Vector") &&
              g.connect({env, "Color"}, bg, "Color") &&
              g.set_input(bg, "Strength", c::SocketValue::floating(strength)),
          "failed to build textured world shader");
  g.set_root(c::ShaderDomain::surface, c::OutputRef{bg, "Closure"});
  return g;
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

[[nodiscard]] c::SceneSnapshot make_open_hdri_slab_scene(
    float strength, c::WorldSampling sampling,
    std::uint32_t world_vis = c::all_ray_visibility) {
  c::SceneSnapshot s;
  s.images.emplace(c::ImageId{1u}, make_hdri_equirect_image());
  s.materials.emplace(
      c::MaterialId{100u},
      c::MaterialDesc{.name = "WorldHDRI",
                      .shader = make_world_env_shader(c::ImageId{1u}, strength),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  s.world_shader = c::MaterialId{100u};
  s.world_sampling = sampling;
  s.world_visibility_mask = world_vis;

  s.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "MatteSlab",
                      .shader = make_solid_diffuse_shader({0.75f, 0.75f, 0.75f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  s.geometries.emplace(
      c::GeometryId{1u},
      make_uv_grid_mesh(0.0f, 0.0f, 0.0f, 1.35f, 1.55f, 6u, 6u, c::MaterialId{1u}));
  s.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});

  psycles::Mat4f cam_tfm;
  cam_tfm.elements[14] = 4.0f;
  s.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::perspective,
                    .transform = cam_tfm,
                    .field_of_view = 1.25f,
                    .horizontal_field_of_view = 1.25f,
                    .sensor_fit = c::CameraSensorFit::vertical});
  s.active_camera = c::CameraId{1u};
  return s;
}

[[nodiscard]] std::array<float, 3u> pixel_rgb(const RenderedPixels &px, std::uint32_t x,
                                              std::uint32_t y) noexcept {
  const std::size_t idx = (static_cast<std::size_t>(y) * 32u + x) * 4u;
  return {px.rgba[idx + 0u], px.rgba[idx + 1u], px.rgba[idx + 2u]};
}

[[nodiscard]] std::array<double, 3u> mean_rgb_rect(
    const RenderedPixels &px, std::uint32_t x0, std::uint32_t x1_excl,
    std::uint32_t y0, std::uint32_t y1_excl) noexcept {
  std::array<double, 3u> sum{0.0, 0.0, 0.0};
  std::uint32_t cnt = 0u;
  for (std::uint32_t y = y0; y < y1_excl; ++y) {
    for (std::uint32_t x = x0; x < x1_excl; ++x) {
      const auto rgb = pixel_rgb(px, x, y);
      sum[0] += static_cast<double>(rgb[0]);
      sum[1] += static_cast<double>(rgb[1]);
      sum[2] += static_cast<double>(rgb[2]);
      ++cnt;
    }
  }
  const double inv = cnt > 0u ? (1.0 / static_cast<double>(cnt)) : 0.0;
  return {sum[0] * inv, sum[1] * inv, sum[2] * inv};
}

[[nodiscard]] double mean_lum_rect(const RenderedPixels &px, std::uint32_t x0,
                                   std::uint32_t x1_excl, std::uint32_t y0,
                                   std::uint32_t y1_excl) noexcept {
  double sum = 0.0;
  std::uint32_t cnt = 0u;
  for (std::uint32_t y = y0; y < y1_excl; ++y) {
    for (std::uint32_t x = x0; x < x1_excl; ++x) {
      const auto rgb = pixel_rgb(px, x, y);
      sum += 0.2126 * std::max(0.0, static_cast<double>(rgb[0])) +
             0.7152 * std::max(0.0, static_cast<double>(rgb[1])) +
             0.0722 * std::max(0.0, static_cast<double>(rgb[2]));
      ++cnt;
    }
  }
  return cnt > 0u ? sum / static_cast<double>(cnt) : 0.0;
}

struct EnvSceneMetaSnapshot {
  bool valid{};
  bool environment_in_light_distribution{};
  bool environment_emission_is_constant{};
  float background_map_weight{};
  std::uint32_t light_distribution_count{};
  std::uint32_t portal_count{};
  float background_portal_weight{};
};

[[nodiscard]] RenderedPixels render_env_scene(
    Device &device, const c::SceneSnapshot &scene, std::string_view plugin,
    std::uint32_t spp, std::uint32_t max_bounces, std::uint64_t vt_budget_bytes,
    bool vt_enabled, bool use_nrc = false,
    std::optional<std::uint32_t> nrc_mode_override = std::nullopt,
    std::optional<c::DirectLightSampling> dls_override = std::nullopt,
    bd::VirtualTextureCacheStats *out_vt_stats = nullptr,
    EnvSceneMetaSnapshot *out_scene_meta = nullptr,
    std::string_view tag_prefix = "env") {
  const b::EngineConfig opts{
      .next_event_estimation = true,
      .scheduler = b::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 1024u,
      .virtual_texture_cache = {.enabled = vt_enabled,
                                .gpu_cache_budget_bytes = vt_budget_bytes,
                                .physical_tile_size = 64u,
                                .enable_preflight = false,
                                .mip_mode = b::TextureMipMode::mip0},
      .direct_texture_mip_mode = b::TextureMipMode::mip0};
  auto s = make_render_settings(plugin, max_bounces, use_nrc, false, 2u, 1u);
  s.integrator.integrator_config.mlt_bootstrap_samples = (spp <= 4u) ? 512u : 2048u;
  s.integrator.integrator_config.mlt_num_chains = (spp <= 4u) ? 64u : 128u;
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
  if (dls_override.has_value()) {
    s.integrator.direct_light_sampling = *dls_override;
  }
  b::Engine eng{Device{device.impl_shared()}, opts};
  const auto comp = eng.compile_scene(scene, s);
  const std::string label = std::string{tag_prefix} + "_" + std::string{plugin};
  require(comp.ok(), label + ": compile_scene failed");
  const auto *ds = dynamic_cast<const bd::DeviceScene *>(comp.scene.get());
  require(ds && ds->data(), label + ": missing DeviceScene");
  if (out_scene_meta != nullptr) {
    const auto &data = *ds->data();
    *out_scene_meta = {
        .valid = true,
        .environment_in_light_distribution = data.environment_in_light_distribution,
        .environment_emission_is_constant = data.environment_emission_is_constant,
        .background_map_weight = data.background_map_weight,
        .light_distribution_count = data.light_distribution_count,
        .portal_count = data.portal_count,
        .background_portal_weight = data.background_portal_weight};
  }
  auto sess = eng.create_session(*comp.scene, s);
  require(sess != nullptr, label + ": create_session failed");
  psycles::io::MemoryOutputSink sink;
  require(sess->render_samples({.first = 0u, .count = spp, .offset = 0u, .total = spp}, sink),
          label + ": render_samples failed");
  if (vt_enabled && out_vt_stats != nullptr) {
    require(ds->data()->virtual_texture_cache != nullptr,
            label + ": missing VirtualTextureCache");
    *out_vt_stats = ds->data()->virtual_texture_cache->stats();
  }
  return audit_sink_and_extract(sink, spp, label, false);
}

void test_textured_hdri_world_and_coro_vt_all_integrators(Device &device, bool is_cpu) {
  std::cout << "[Test 1] Textured HDRI world + Coro VT paging across all integrators...\n";
  const auto scene = make_open_hdri_slab_scene(2.2f, c::WorldSampling::automatic);
  constexpr std::uint64_t kLargeVt = 64ull * 1024ull * 1024ull;
  constexpr std::uint64_t kSmallVt = 64ull * 1024ull;

  EnvSceneMetaSnapshot sm{};
  const auto pt_ref = render_env_scene(
      device, scene, "path", 64u, 2u, kLargeVt, true, false, std::nullopt,
      std::nullopt, nullptr, &sm, "hdri_ref");
  require(sm.valid && sm.environment_in_light_distribution &&
              !sm.environment_emission_is_constant && sm.background_map_weight > 0.0f,
          "expected non-constant equirect world HDRI to enter light distribution");

  const auto sky_a = pixel_rgb(pt_ref, 1u, 6u);
  const auto sky_b = pixel_rgb(pt_ref, 30u, 25u);
  const float sky_diff = std::max({std::abs(sky_a[0] - sky_b[0]),
                                   std::abs(sky_a[1] - sky_b[1]),
                                   std::abs(sky_a[2] - sky_b[2])});
  std::cout << "  [HDRI pattern] sky(1,6)=(" << sky_a[0] << "," << sky_a[1] << "," << sky_a[2]
            << ") sky(30,25)=(" << sky_b[0] << "," << sky_b[1] << "," << sky_b[2]
            << ") diff=" << sky_diff << '\n';
  require(sky_diff > 0.08f,
          "textured HDRI sky pixels did not show expected spatial variation");
  const double pt_slab_lum = mean_lum_rect(pt_ref, 10u, 22u, 10u, 22u);

  struct ParitySpec {
    const char *plugin;
    const char *tag;
    bool use_nrc;
    std::optional<std::uint32_t> nrc_mode;
    std::uint32_t spp;
    std::uint32_t max_bounces;
    bool sky_roi;
    double sky_tol;
    double slab_rel_tol;
  };
  const std::array<ParitySpec, 10u> parity_cases{{
      {"direct_lighting", "direct_lighting", false, std::nullopt, 32u, 0u, false, 0.02, 0.12},
      {"bdpt", "bdpt", false, std::nullopt, 32u, 2u, false, 0.02, 0.15},
      {"pssmlt", "pssmlt", false, std::nullopt, 64u, 2u, true, 0.14, 0.22},
      {"mmlt", "mmlt", false, std::nullopt, 64u, 2u, true, 0.14, 0.22},
      {"veach_mlt", "veach_mlt", false, std::nullopt, 64u, 2u, true, 0.14, 0.22},
      {"gdpt", "gdpt", false, std::nullopt, 32u, 2u, true, 0.14, 0.15},
      {"restir_pt", "restir_pt", false, std::nullopt, 32u, 2u, false, 0.02, 0.15},
      {"nrc", "nrc_frozen", false, 2u, 32u, 2u, false, 0.02, 0.15},
      {"nrc", "nrc_online", false, 0u, 32u, 2u, false, 0.02, 0.22},
      {"path", "path_cached_nrc", true, 2u, 32u, 2u, false, 0.02, 0.15},
  }};
  for (const auto &pc : parity_cases) {
    const auto px = render_env_scene(
        device, scene, pc.plugin, pc.spp, pc.max_bounces, kLargeVt, true,
        pc.use_nrc, pc.nrc_mode, std::nullopt, nullptr, nullptr, "hdri_1a");
    if (pc.sky_roi) {
      for (const auto &box : std::array<std::array<std::uint32_t, 4u>, 2u>{
               {{0u, 4u, 0u, 16u}, {28u, 32u, 16u, 32u}}}) {
        const auto r_rgb = mean_rgb_rect(pt_ref, box[0], box[1], box[2], box[3]);
        const auto t_rgb = mean_rgb_rect(px, box[0], box[1], box[2], box[3]);
        const double d = std::max({std::abs(r_rgb[0] - t_rgb[0]),
                                   std::abs(r_rgb[1] - t_rgb[1]),
                                   std::abs(r_rgb[2] - t_rgb[2])});
        require(d <= pc.sky_tol,
                std::string{pc.tag} + ": sky ROI mismatch (" + std::to_string(d) + " > " +
                    std::to_string(pc.sky_tol) + ")");
      }
    } else {
      for (const auto &coord : std::array<std::pair<std::uint32_t, std::uint32_t>, 2u>{
               {{1u, 6u}, {30u, 25u}}}) {
        const auto r_rgb = pixel_rgb(pt_ref, coord.first, coord.second);
        const auto t_rgb = pixel_rgb(px, coord.first, coord.second);
        const double d = std::max({std::abs(r_rgb[0] - t_rgb[0]),
                                   std::abs(r_rgb[1] - t_rgb[1]),
                                   std::abs(r_rgb[2] - t_rgb[2])});
        require(d <= pc.sky_tol,
                std::string{pc.tag} + ": sky pixel mismatch (" + std::to_string(d) + " > " +
                    std::to_string(pc.sky_tol) + ")");
      }
    }
    const double slab_lum = mean_lum_rect(px, 10u, 22u, 10u, 22u);
    const double rel = std::abs(slab_lum - pt_slab_lum) / pt_slab_lum;
    std::cout << "  [1A " << pc.tag << "] slab_lum=" << slab_lum
              << " ref=" << pt_slab_lum << " rel=" << rel << '\n';
    require(rel <= pc.slab_rel_tol,
            std::string{pc.tag} + ": HDRI slab luminance diverged (rel=" +
                std::to_string(rel) + " > " + std::to_string(pc.slab_rel_tol) + ")");
  }

  struct VtCase {
    const char *plugin;
    std::optional<std::uint32_t> nrc_mode;
    std::uint32_t max_bounces;
    bool require_eviction;
  };
  const std::array<VtCase, 9u> vt_cases{{
      {"path", std::nullopt, 2u, true},
      {"direct_lighting", std::nullopt, 0u, false},
      {"bdpt", std::nullopt, 2u, true},
      {"pssmlt", std::nullopt, 2u, true},
      {"mmlt", std::nullopt, 2u, true},
      {"veach_mlt", std::nullopt, 2u, true},
      {"gdpt", std::nullopt, 2u, true},
      {"restir_pt", std::nullopt, 2u, true},
      {"nrc", 2u, 2u, true},
  }};
  for (const auto &vc : vt_cases) {
    bd::VirtualTextureCacheStats ref_vt{}, small_vt{};
    const auto ref_px = render_env_scene(
        device, scene, vc.plugin, 4u, vc.max_bounces, kLargeVt, true, false,
        vc.nrc_mode, std::nullopt, &ref_vt, nullptr, "hdri_vt_ref");
    const auto small_px = render_env_scene(
        device, scene, vc.plugin, 4u, vc.max_bounces, kSmallVt, true, false,
        vc.nrc_mode, std::nullopt, &small_vt, nullptr, "hdri_vt_small");
    const auto d = compare_rendered_pixels(ref_px, small_px, std::string{"vt_"} + vc.plugin);
    std::cout << "  [1B " << vc.plugin << "] cap=" << small_vt.byte4_cache_capacity
              << " evicted=" << small_vt.tiles_evicted
              << " reloaded=" << small_vt.tiles_reloaded
              << " max_rgb=" << d.max_rgb_abs_diff
              << " mixed=" << d.mixed_tol_outliers
              << " max_alpha=" << d.max_alpha_abs_diff << '\n';
    require(d.alpha_1e5_outliers == 0u,
            std::string{vc.plugin} + ": 1B alpha mismatch under 64 KiB VT");
    if (is_cpu) {
      require(d.max_rgb_abs_diff <= 1.0e-6f,
              std::string{vc.plugin} + ": 1B CPU VT parity mismatch");
    } else {
      require(d.mixed_tol_outliers == 0u && d.max_rgb_abs_diff <= 5.0e-4f,
              std::string{vc.plugin} + ": 1B GPU VT parity diverged (max_rgb=" +
                  std::to_string(d.max_rgb_abs_diff) + ")");
      if (vc.require_eviction) {
        require(small_vt.tiles_evicted > 0u && small_vt.tiles_reloaded > 0u,
                std::string{vc.plugin} + ": expected background VT eviction/reload under 64 KiB");
      }
    }
  }
}

void test_world_sampling_none_forward_only_hdri(Device &device, bool) {
  std::cout << "[Test 2] WorldSampling::none forward-only textured HDRI across integrators...\n";
  const auto scene = make_open_hdri_slab_scene(2.2f, c::WorldSampling::none);
  constexpr std::uint64_t kLargeVt = 64ull * 1024ull * 1024ull;

  EnvSceneMetaSnapshot sm{};
  const auto pt_ref = render_env_scene(
      device, scene, "path", 64u, 2u, kLargeVt, true, false, std::nullopt,
      std::nullopt, nullptr, &sm, "ws_none");
  require(sm.valid && !sm.environment_in_light_distribution &&
              sm.light_distribution_count == 0u,
          "WorldSampling::none scene must omit background from light_distribution");
  const double pt_slab_lum = mean_lum_rect(pt_ref, 10u, 22u, 10u, 22u);
  require(pt_slab_lum > 0.05, "WorldSampling::none reference slab too dark");

  struct Case {
    const char *plugin;
    std::optional<std::uint32_t> nrc_mode;
    std::uint32_t spp;
    bool sky_roi;
    double sky_tol;
    double slab_rel_tol;
  };
  const std::array<Case, 7u> cases{{
      {"bdpt", std::nullopt, 32u, false, 0.02, 0.18},
      {"pssmlt", std::nullopt, 64u, true, 0.14, 0.25},
      {"mmlt", std::nullopt, 64u, true, 0.14, 0.25},
      {"veach_mlt", std::nullopt, 64u, true, 0.14, 0.25},
      {"gdpt", std::nullopt, 32u, true, 0.14, 0.18},
      {"restir_pt", std::nullopt, 32u, false, 0.02, 0.18},
      {"nrc", 2u, 32u, false, 0.02, 0.18},
  }};
  for (const auto &tc : cases) {
    const auto px = render_env_scene(
        device, scene, tc.plugin, tc.spp, 2u, kLargeVt, true, false,
        tc.nrc_mode, std::nullopt, nullptr, nullptr, "ws_none");
    if (tc.sky_roi) {
      for (const auto &box : std::array<std::array<std::uint32_t, 4u>, 2u>{
               {{0u, 4u, 0u, 16u}, {28u, 32u, 16u, 32u}}}) {
        const auto r_rgb = mean_rgb_rect(pt_ref, box[0], box[1], box[2], box[3]);
        const auto t_rgb = mean_rgb_rect(px, box[0], box[1], box[2], box[3]);
        const double d = std::max({std::abs(r_rgb[0] - t_rgb[0]),
                                   std::abs(r_rgb[1] - t_rgb[1]),
                                   std::abs(r_rgb[2] - t_rgb[2])});
        require(d <= tc.sky_tol,
                std::string{tc.plugin} + ": WorldSampling::none sky ROI mismatch (" +
                    std::to_string(d) + ")");
      }
    } else {
      for (const auto &coord : std::array<std::pair<std::uint32_t, std::uint32_t>, 2u>{
               {{1u, 6u}, {30u, 25u}}}) {
        const auto r_rgb = pixel_rgb(pt_ref, coord.first, coord.second);
        const auto t_rgb = pixel_rgb(px, coord.first, coord.second);
        const double d = std::max({std::abs(r_rgb[0] - t_rgb[0]),
                                   std::abs(r_rgb[1] - t_rgb[1]),
                                   std::abs(r_rgb[2] - t_rgb[2])});
        require(d <= tc.sky_tol,
                std::string{tc.plugin} + ": WorldSampling::none sky mismatch (" +
                    std::to_string(d) + ")");
      }
    }
    const double lum = mean_lum_rect(px, 10u, 22u, 10u, 22u);
    const double rel = std::abs(lum - pt_slab_lum) / pt_slab_lum;
    std::cout << "  [ws_none " << tc.plugin << "] slab_lum=" << lum
              << " ref=" << pt_slab_lum << " rel=" << rel << '\n';
    require(rel <= tc.slab_rel_tol,
            std::string{tc.plugin} + ": WorldSampling::none slab lum mismatch (rel=" +
                std::to_string(rel) + ")");
  }
}

void test_environment_portal_enclosed_room_all_integrators(Device &device, bool) {
  std::cout << "[Test 3] EnvironmentPortal enclosed room + window across all integrators...\n";
  c::SceneSnapshot s;
  s.images.emplace(c::ImageId{1u}, make_hdri_equirect_image());
  s.materials.emplace(
      c::MaterialId{100u},
      c::MaterialDesc{.name = "PortalWorldHDRI",
                      .shader = make_world_env_shader(c::ImageId{1u}, 28.0f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  s.world_shader = c::MaterialId{100u};
  s.world_sampling = c::WorldSampling::automatic;
  s.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "RoomDiffuse",
                      .shader = make_solid_diffuse_shader({0.72f, 0.72f, 0.72f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});

  std::uint32_t gid = 1u;
  std::uint32_t obj = 0u;
  auto add_quad = [&](psycles::Vec3f p0, psycles::Vec3f p1, psycles::Vec3f p2,
                      psycles::Vec3f p3, psycles::Vec3f n) {
    const c::GeometryId g{gid};
    const c::InstanceId i{gid};
    ++gid;
    s.geometries.emplace(g, make_axis_quad_mesh(p0, p1, p2, p3, n, c::MaterialId{1u}));
    s.instances.emplace(
        i,
        c::InstanceDesc{.geometry = g,
                        .source_metadata = c::InstanceSourceMetadata{.object_index = obj++}});
  };
  // Enclosed box x,y in [-1.5, 1.5], z in [0.0, 2.6] with inward normals.
  add_quad({-1.5f, -1.5f, 0.0f}, {1.5f, -1.5f, 0.0f}, {1.5f, 1.5f, 0.0f}, {-1.5f, 1.5f, 0.0f},
           {0.0f, 0.0f, 1.0f});
  add_quad({-1.5f, -1.5f, 0.0f}, {-1.5f, 1.5f, 0.0f}, {-1.5f, 1.5f, 2.6f}, {-1.5f, -1.5f, 2.6f},
           {1.0f, 0.0f, 0.0f});
  add_quad({1.5f, 1.5f, 0.0f}, {1.5f, -1.5f, 0.0f}, {1.5f, -1.5f, 2.6f}, {1.5f, 1.5f, 2.6f},
           {-1.0f, 0.0f, 0.0f});
  add_quad({1.5f, -1.5f, 0.0f}, {-1.5f, -1.5f, 0.0f}, {-1.5f, -1.5f, 2.6f}, {1.5f, -1.5f, 2.6f},
           {0.0f, 1.0f, 0.0f});
  add_quad({-1.5f, 1.5f, 0.0f}, {1.5f, 1.5f, 0.0f}, {1.5f, 1.5f, 2.6f}, {-1.5f, 1.5f, 2.6f},
           {0.0f, -1.0f, 0.0f});
  auto add_ceil = [&](float x0, float x1, float y0, float y1) {
    add_quad({x0, y0, 2.6f}, {x0, y1, 2.6f}, {x1, y1, 2.6f}, {x1, y0, 2.6f},
             {0.0f, 0.0f, -1.0f});
  };
  // Ceiling leaves a single 0.6 x 0.6 window opening over [0.3, 0.9] x [-0.3, 0.3].
  add_ceil(-1.5f, 0.3f, -1.5f, 1.5f);
  add_ceil(0.9f, 1.5f, -1.5f, 1.5f);
  add_ceil(0.3f, 0.9f, -1.5f, -0.3f);
  add_ceil(0.3f, 0.9f, 0.3f, 1.5f);

  s.lights.emplace(
      c::LightId{1u},
      c::LightDesc{.name = "CeilingPortal",
                   .type = c::LightType::area,
                   .transform = vt_fix::translated(0.6f, 0.0f, 2.6f),
                   .size = 0.6f,
                   .size_y = 0.6f,
                   .is_portal = true});
  s.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::orthographic,
                    .transform = vt_fix::translated(0.0f, 0.0f, 2.2f),
                    .orthographic_scale = 2.6f});
  s.active_camera = c::CameraId{1u};

  constexpr std::uint64_t kLargeVt = 64ull * 1024ull * 1024ull;
  EnvSceneMetaSnapshot sm{};
  const auto pt_b2 = render_env_scene(
      device, s, "path", 64u, 2u, kLargeVt, true, false, std::nullopt,
      std::nullopt, nullptr, &sm, "portal");
  require(sm.valid && sm.environment_in_light_distribution &&
              sm.portal_count == 1u && sm.background_portal_weight > 0.0f,
          "portal must register inside enclosed room scene");
  const auto pt_b0_nee = render_env_scene(
      device, s, "path", 32u, 0u, kLargeVt, true, false, std::nullopt,
      c::DirectLightSampling::next_event_estimation, nullptr, nullptr, "portal_b0");
  const auto dl_b0 = render_env_scene(
      device, s, "direct_lighting", 32u, 0u, kLargeVt, true, false, std::nullopt,
      c::DirectLightSampling::multiple_importance_sampling, nullptr, nullptr, "portal_dl");
  const double dl_rel = std::abs(dl_b0.mean_lum - pt_b0_nee.mean_lum) / pt_b0_nee.mean_lum;
  std::cout << "  [portal direct_lighting] dl_lum=" << dl_b0.mean_lum
            << " pt_b0_nee=" << pt_b0_nee.mean_lum << " rel=" << dl_rel << '\n';
  require(dl_rel <= 0.12,
          "portal direct_lighting diverged from pt(max_bounces=0): rel=" + std::to_string(dl_rel));

  struct PortalCase {
    const char *plugin;
    const char *tag;
    std::uint32_t spp;
    std::optional<std::uint32_t> nrc_mode;
    double rel_tol;
  };
  const std::array<PortalCase, 7u> cases{{
      {"bdpt", "bdpt", 32u, std::nullopt, 0.16},
      {"pssmlt", "pssmlt", 64u, std::nullopt, 0.24},
      {"mmlt", "mmlt", 64u, std::nullopt, 0.24},
      {"veach_mlt", "veach_mlt", 64u, std::nullopt, 0.24},
      {"gdpt", "gdpt", 32u, std::nullopt, 0.16},
      {"restir_pt", "restir_pt", 32u, std::nullopt, 0.16},
      {"nrc", "nrc_frozen", 32u, 2u, 0.16},
  }};
  for (const auto &pc : cases) {
    const auto px = render_env_scene(
        device, s, pc.plugin, pc.spp, 2u, kLargeVt, true, false,
        pc.nrc_mode, std::nullopt, nullptr, nullptr, "portal");
    const double rel = std::abs(px.mean_lum - pt_b2.mean_lum) / pt_b2.mean_lum;
    std::cout << "  [portal " << pc.tag << "] floor_lum=" << px.mean_lum
              << " pt_b2=" << pt_b2.mean_lum << " rel=" << rel << '\n';
    require(rel <= pc.rel_tol,
            std::string{pc.tag} + ": portal room mean_lum mismatch (rel=" +
                std::to_string(rel) + ")");
  }

  const auto pt_b10 = render_env_scene(
      device, s, "path", 64u, 10u, kLargeVt, true, false, std::nullopt,
      std::nullopt, nullptr, nullptr, "portal_b10");
  struct OnlinePortalCase {
    const char *plugin;
    const char *tag;
    bool use_nrc;
  };
  const std::array<OnlinePortalCase, 2u> online_cases{{
      {"nrc", "nrc_online", false},
      {"path", "path_cached_nrc", true},
  }};
  for (const auto &oc : online_cases) {
    const auto px = render_env_scene(
        device, s, oc.plugin, 32u, 10u, kLargeVt, true, oc.use_nrc,
        0u, std::nullopt, nullptr, nullptr, "portal_b10");
    const double rel = std::abs(px.mean_lum - pt_b10.mean_lum) / pt_b10.mean_lum;
    std::cout << "  [portal " << oc.tag << "] floor_lum=" << px.mean_lum
              << " pt_b10=" << pt_b10.mean_lum << " rel=" << rel << '\n';
    require(rel <= 0.16,
            std::string{oc.tag} + ": portal room multi-bounce mean_lum mismatch (rel=" +
                std::to_string(rel) + ")");
  }
}

void test_world_visibility_camera_excluded(Device &device, bool) {
  std::cout << "[Test 4] World visibility mask (camera excluded, indirect preserved)...\n";
  const auto vis_mask = c::all_ray_visibility & ~c::visibility_bit(c::RayVisibility::camera);
  const auto scene = make_open_hdri_slab_scene(4.0f, c::WorldSampling::automatic, vis_mask);
  constexpr std::uint64_t kLargeVt = 64ull * 1024ull * 1024ull;

  const auto pt_ref = render_env_scene(
      device, scene, "path", 32u, 2u, kLargeVt, true, false, std::nullopt,
      std::nullopt, nullptr, nullptr, "wvis");
  const double pt_slab_lum = mean_lum_rect(pt_ref, 10u, 22u, 10u, 22u);
  require(pt_slab_lum > 0.10, "world_visibility camera-excluded slab too dark");

  struct Case {
    const char *plugin;
    std::uint32_t spp;
    std::uint32_t max_bounces;
    std::optional<std::uint32_t> nrc_mode;
    float sky_black_tol;
    double slab_rel_tol;
  };
  const std::array<Case, 9u> cases{{
      {"path", 32u, 2u, std::nullopt, 1.0e-5f, 0.01},
      {"direct_lighting", 16u, 0u, std::nullopt, 1.0e-5f, 0.25},
      {"bdpt", 24u, 2u, std::nullopt, 1.0e-5f, 0.18},
      {"pssmlt", 48u, 2u, std::nullopt, 1.0e-5f, 0.25},
      {"mmlt", 48u, 2u, std::nullopt, 1.0e-5f, 0.25},
      {"veach_mlt", 48u, 2u, std::nullopt, 1.0e-5f, 0.25},
      {"gdpt", 24u, 2u, std::nullopt, 0.06f, 0.18},
      {"restir_pt", 24u, 2u, std::nullopt, 1.0e-5f, 0.18},
      {"nrc", 24u, 2u, 2u, 1.0e-5f, 0.18},
  }};
  for (const auto &tc : cases) {
    const auto px = render_env_scene(
        device, scene, tc.plugin, tc.spp, tc.max_bounces, kLargeVt, true, false,
        tc.nrc_mode, std::nullopt, nullptr, nullptr, "wvis");
    float max_sky_rgb = 0.0f;
    float max_alpha_err = 0.0f;
    double border_lum_sum = 0.0;
    for (std::uint32_t y = 0u; y < 32u; ++y) {
      for (const std::uint32_t x : {0u, 31u}) {
        const std::size_t idx = (static_cast<std::size_t>(y) * 32u + x) * 4u;
        const float r = px.rgba[idx + 0u];
        const float g = px.rgba[idx + 1u];
        const float bl = px.rgba[idx + 2u];
        max_sky_rgb = std::max({max_sky_rgb, std::abs(r), std::abs(g), std::abs(bl)});
        max_alpha_err = std::max(max_alpha_err, std::abs(px.rgba[idx + 3u] - 1.0f));
        border_lum_sum += 0.2126 * std::max(0.0f, r) +
                          0.7152 * std::max(0.0f, g) +
                          0.0722 * std::max(0.0f, bl);
      }
    }
    const double border_lum = border_lum_sum / 64.0;
    const double slab_lum = mean_lum_rect(px, 10u, 22u, 10u, 22u);
    const double rel = std::abs(slab_lum - pt_slab_lum) / pt_slab_lum;
    std::cout << "  [wvis " << tc.plugin << "] sky_max=" << max_sky_rgb
              << " border_lum=" << border_lum
              << " alpha_err=" << max_alpha_err
              << " slab_lum=" << slab_lum << " rel=" << rel << '\n';
    require(max_sky_rgb <= tc.sky_black_tol && border_lum <= 0.01,
            std::string{tc.plugin} + ": camera-excluded sky leaked radiance " +
                std::to_string(max_sky_rgb) + " border_lum=" + std::to_string(border_lum));
    require(max_alpha_err <= 1.0e-5f,
            std::string{tc.plugin} + ": opaque world visibility altered sky alpha " +
                std::to_string(max_alpha_err));
    require(rel <= tc.slab_rel_tol,
            std::string{tc.plugin} + ": indirect world illumination mismatch (rel=" +
                std::to_string(rel) + ")");
  }
}

} // namespace

int main(int argc, char **argv) try {
  const std::string_view backend{argc > 1 ? argv[1] : "fallback"};
  Context context{argv[0]};
  auto device = context.create_device(backend);
  const bool is_cpu = psycles::platform::execution_policy(device).is_scalar_cpu();

  std::cout << std::unitbuf << "Running test_luisa_custom_integrators_environment on "
            << backend << "...\n";
  test_textured_hdri_world_and_coro_vt_all_integrators(device, is_cpu);
  test_world_sampling_none_forward_only_hdri(device, is_cpu);
  test_environment_portal_enclosed_room_all_integrators(device, is_cpu);
  test_world_visibility_camera_excluded(device, is_cpu);
  std::cout << "ALL CUSTOM INTEGRATOR ENVIRONMENT TESTS PASSED on " << backend << '\n';
  return EXIT_SUCCESS;
} catch (const std::exception &e) {
  std::cerr << "FAILED: " << e.what() << '\n';
  return EXIT_FAILURE;
}
