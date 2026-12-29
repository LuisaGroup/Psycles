#pragma once

#include "vt_cache_fixture.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/io/image.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace psycles::test_support::custom_replay {

namespace c = psycles::scene;
namespace nc = psycles::compiler::node_type;
namespace vt_fix = psycles::test_support::vt_cache;
using vt_fix::require;

[[nodiscard]] inline std::vector<std::uint8_t> make_procedural_png(
    std::uint32_t width, std::uint32_t height, std::uint32_t variant, bool green_only = false) {
  std::vector<std::uint8_t> rgba(static_cast<std::size_t>(width) * height * 4u, 255u);
  for (std::uint32_t y = 0u; y < height; ++y) {
    for (std::uint32_t x = 0u; x < width; ++x) {
      const std::size_t idx = (static_cast<std::size_t>(y) * width + x) * 4u;
      const float fx = static_cast<float>(x) / static_cast<float>(width);
      const float fy = static_cast<float>(y) / static_cast<float>(height);
      const std::uint32_t checker = ((x / 32u) + (y / 32u) + variant) & 1u;
      const float band = 0.35f + 0.65f * (checker ? 0.85f : 0.45f);
      float r = 0.5f, g = 0.5f, bl = 0.5f;
      if (variant == 0u) {
        r = band * (0.25f + 0.70f * fx);
        g = band * (0.25f + 0.65f * fy);
        bl = band * 0.55f;
      } else if (variant == 1u) {
        r = band * (0.40f + 0.55f * (1.0f - fx));
        g = band * (0.35f + 0.60f * fx);
        bl = band * (0.30f + 0.65f * fy);
      } else if (variant == 2u) {
        r = 0.80f + 0.20f * fx;
        g = 0.75f + 0.20f * fy;
        bl = 0.65f + 0.30f * (1.0f - fx);
      } else {
        r = 0.45f + 0.45f * fx;
        g = 0.55f + 0.35f * fy;
        bl = 0.65f + 0.30f * (1.0f - fy);
      }
      rgba[idx + 0u] = static_cast<std::uint8_t>(std::clamp(r * 255.0f, 16.0f, 255.0f));
      rgba[idx + 1u] = static_cast<std::uint8_t>(std::clamp(g * 255.0f, 16.0f, 255.0f));
      rgba[idx + 2u] = static_cast<std::uint8_t>(std::clamp(bl * 255.0f, 16.0f, 255.0f));
      rgba[idx + 3u] = 255u;
      if (green_only) { rgba[idx] = rgba[idx + 2u] = 0u; }
    }
  }
  return vt_fix::encode_png_rgba8(width, height, rgba);
}

[[nodiscard]] inline c::ImageDesc make_vt_image(
    std::string name, std::uint32_t width, std::uint32_t height, std::uint32_t variant) {
  auto png = make_procedural_png(width, height, variant);
  return c::ImageDesc{.name = std::move(name),
                      .source_format = "png",
                      .color_space = c::ImageColorSpace::data,
                      .alpha_type = c::ImageAlphaType::straight,
                      .width = width,
                      .height = height,
                      .encoded_data = std::move(png)};
}

[[nodiscard]] inline c::ShaderGraph make_textured_diffuse_shader(c::ImageId image_id) {
  c::ShaderGraph graph;
  const auto tex = vt_fix::add_uv_image_node(graph, image_id);
  const auto bsdf = graph.add_node(nc::diffuse_bsdf, "Diff");
  require(graph.connect({tex, "Color"}, bsdf, "Color") &&
              graph.set_input(bsdf, "Roughness", c::SocketValue::floating(0.0f)),
          "failed to configure textured diffuse shader");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] inline c::ShaderGraph make_textured_glossy_shader(
    c::ImageId image_id, float roughness) {
  c::ShaderGraph graph;
  const auto tex = vt_fix::add_uv_image_node(graph, image_id);
  const auto bsdf = graph.add_node(nc::glossy_bsdf, "Glossy");
  require(graph.connect({tex, "Color"}, bsdf, "Color") &&
              graph.set_input(bsdf, "Roughness", c::SocketValue::floating(roughness)),
          "failed to configure textured glossy shader");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] inline c::ShaderGraph make_textured_transparent_mix_shader(c::ImageId image_id) {
  c::ShaderGraph graph;
  const auto tex = vt_fix::add_uv_image_node(graph, image_id);
  const auto trans = graph.add_node(nc::transparent_bsdf, "Trans");
  const auto diff = graph.add_node(nc::diffuse_bsdf, "Diff");
  const auto mix = graph.add_node(nc::mix_closure, "Mix");
  require(graph.connect({tex, "Color"}, trans, "Color") &&
              graph.connect({tex, "Color"}, diff, "Color") &&
              graph.set_input(diff, "Roughness", c::SocketValue::floating(0.0f)) &&
              graph.set_input(mix, "Factor", c::SocketValue::floating(0.55f)) &&
              graph.connect({diff, "Closure"}, mix, "A") &&
              graph.connect({trans, "Closure"}, mix, "B"),
          "failed to configure textured transparent shader");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{mix, "Closure"});
  return graph;
}

[[nodiscard]] inline c::ShaderGraph make_solid_diffuse_shader(psycles::Vec3f color) {
  c::ShaderGraph graph;
  const auto bsdf = graph.add_node(nc::diffuse_bsdf, "Diff");
  require(graph.set_input(bsdf, "Color", c::SocketValue::color(color)) &&
              graph.set_input(bsdf, "Roughness", c::SocketValue::floating(0.0f)),
          "failed to configure solid diffuse shader");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] inline c::ShaderGraph make_solid_background_shader(
    psycles::Vec3f color, float strength) {
  c::ShaderGraph graph;
  const auto bg = graph.add_node(nc::background, "Bg");
  require(graph.set_input(bg, "Color", c::SocketValue::color(color)) &&
              graph.set_input(bg, "Strength", c::SocketValue::floating(strength)),
          "failed to configure background shader");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bg, "Closure"});
  return graph;
}

[[nodiscard]] inline c::ShaderGraph make_solid_holdout_shader() {
  c::ShaderGraph graph;
  const auto ho = graph.add_node(nc::holdout, "Holdout");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{ho, "Closure"});
  return graph;
}

[[nodiscard]] inline c::TriangleMeshDesc make_uv_grid_mesh(
    float cx, float cy, float cz, float half_w, float half_h,
    std::uint32_t nx, std::uint32_t ny, c::MaterialId mat_id,
    float z_wave = 0.0f, bool flip_winding = false) {
  c::TriangleMeshDesc mesh;
  mesh.positions.reserve(static_cast<std::size_t>(nx + 1u) * (ny + 1u));
  std::vector<psycles::Vec2f> point_uvs;
  point_uvs.reserve(static_cast<std::size_t>(nx + 1u) * (ny + 1u));
  const psycles::Vec3f n = flip_winding ? psycles::Vec3f{0.0f, 0.0f, -1.0f}
                                        : psycles::Vec3f{0.0f, 0.0f, 1.0f};
  mesh.normals.domain = c::MeshAttributeDomain::point;
  mesh.normals.values.assign(static_cast<std::size_t>(nx + 1u) * (ny + 1u), n);

  for (std::uint32_t j = 0u; j <= ny; ++j) {
    const float v = static_cast<float>(j) / static_cast<float>(ny);
    const float y = cy + (v * 2.0f - 1.0f) * half_h;
    for (std::uint32_t i = 0u; i <= nx; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(nx);
      const float x = cx + (u * 2.0f - 1.0f) * half_w;
      const float z = cz + z_wave * std::sin(u * 6.28318f) * std::cos(v * 6.28318f);
      mesh.positions.push_back({x, y, z});
      point_uvs.push_back({u, v});
    }
  }

  mesh.triangles.reserve(static_cast<std::size_t>(nx) * ny * 2u);
  mesh.uv.domain = c::MeshAttributeDomain::corner;
  mesh.uv.values.reserve(static_cast<std::size_t>(nx) * ny * 6u);
  for (std::uint32_t j = 0u; j < ny; ++j) {
    for (std::uint32_t i = 0u; i < nx; ++i) {
      const std::uint32_t v00 = j * (nx + 1u) + i;
      const std::uint32_t v10 = v00 + 1u;
      const std::uint32_t v01 = v00 + (nx + 1u);
      const std::uint32_t v11 = v01 + 1u;
      if (flip_winding) {
        mesh.triangles.push_back({v00, v11, v10});
        mesh.uv.values.push_back(point_uvs[v00]);
        mesh.uv.values.push_back(point_uvs[v11]);
        mesh.uv.values.push_back(point_uvs[v10]);
        mesh.triangles.push_back({v00, v01, v11});
        mesh.uv.values.push_back(point_uvs[v00]);
        mesh.uv.values.push_back(point_uvs[v01]);
        mesh.uv.values.push_back(point_uvs[v11]);
      } else {
        mesh.triangles.push_back({v00, v10, v11});
        mesh.uv.values.push_back(point_uvs[v00]);
        mesh.uv.values.push_back(point_uvs[v10]);
        mesh.uv.values.push_back(point_uvs[v11]);
        mesh.triangles.push_back({v00, v11, v01});
        mesh.uv.values.push_back(point_uvs[v00]);
        mesh.uv.values.push_back(point_uvs[v11]);
        mesh.uv.values.push_back(point_uvs[v01]);
      }
    }
  }
  mesh.material_slots = {mat_id};
  mesh.triangle_material_slots.assign(mesh.triangles.size(), 0u);
  return mesh;
}

[[nodiscard]] inline c::SceneSnapshot make_simple_resident_scene(
    bool pure_diffuse, bool with_holdout) {
  c::SceneSnapshot scene;
  scene.materials.emplace(
      c::MaterialId{10u},
      c::MaterialDesc{.name = "Bg",
                      .shader = make_solid_background_shader({0.1f, 0.1f, 0.1f}, 0.5f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  scene.world_shader = c::MaterialId{10u};
  scene.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "Surf",
                      .shader = make_solid_diffuse_shader({0.7f, 0.7f, 0.7f}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  if (!pure_diffuse) {
    c::ShaderGraph glossy;
    const auto gnode = glossy.add_node(nc::glossy_bsdf, "G");
    require(glossy.set_input(gnode, "Color", c::SocketValue::color({0.7f, 0.7f, 0.7f})) &&
                glossy.set_input(gnode, "Roughness", c::SocketValue::floating(0.25f)),
            "glossy");
    glossy.set_root(c::ShaderDomain::surface, c::OutputRef{gnode, "Closure"});
    scene.materials.at(c::MaterialId{1u}).shader = std::move(glossy);
  }
  if (with_holdout) {
    scene.materials.emplace(
        c::MaterialId{2u},
        c::MaterialDesc{.name = "Holdout",
                        .shader = make_solid_holdout_shader(),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = 2u}});
  }
  scene.geometries.emplace(
      c::GeometryId{1u},
      make_uv_grid_mesh(0.0f, 0.0f, 0.0f, 1.5f, 1.5f, 2u, 2u, c::MaterialId{1u}));
  scene.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});
  if (with_holdout) {
    scene.geometries.emplace(
        c::GeometryId{2u},
        make_uv_grid_mesh(0.0f, 1.0f, 0.1f, 0.4f, 0.4f, 2u, 2u, c::MaterialId{2u}));
    scene.instances.emplace(
        c::InstanceId{2u},
        c::InstanceDesc{.geometry = c::GeometryId{2u},
                        .source_metadata = c::InstanceSourceMetadata{.object_index = 1u}});
  }
  psycles::Mat4f cam_tfm;
  cam_tfm.elements[14] = 4.0f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::orthographic,
                    .transform = cam_tfm,
                    .orthographic_scale = 3.0f});
  scene.active_camera = c::CameraId{1u};
  return scene;
}

[[nodiscard]] inline c::SceneSnapshot make_multi_replay_scene(bool include_partitions) {
  c::SceneSnapshot scene;
  constexpr std::uint32_t kTexDim = 512u;

  scene.images.emplace(c::ImageId{1u}, make_vt_image("diff.png", kTexDim, kTexDim, 0u));
  scene.images.emplace(c::ImageId{2u}, make_vt_image("glossy.png", kTexDim, kTexDim, 1u));
  scene.images.emplace(c::ImageId{3u}, make_vt_image("emit.png", kTexDim, kTexDim, 2u));
  scene.images.emplace(c::ImageId{4u}, make_vt_image("trans.png", kTexDim, kTexDim, 3u));

  std::uint32_t shader_idx = 0u;
  scene.materials.emplace(
      c::MaterialId{100u},
      c::MaterialDesc{.name = "WorldBg",
                      .shader = make_solid_background_shader({0.05f, 0.06f, 0.08f}, 0.4f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
  scene.world_shader = c::MaterialId{100u};
  scene.world_sampling = c::WorldSampling::automatic;

  scene.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "TexturedDiffuse",
                      .shader = make_textured_diffuse_shader(c::ImageId{1u}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
  scene.materials.emplace(
      c::MaterialId{2u},
      c::MaterialDesc{.name = "TexturedGlossy",
                      .shader = make_textured_glossy_shader(c::ImageId{2u}, 0.22f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
  scene.materials.emplace(
      c::MaterialId{3u},
      c::MaterialDesc{.name = "TexturedEmission",
                      .shader = vt_fix::make_textured_emission_shader(c::ImageId{3u}, 16.0f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});
  scene.materials.emplace(
      c::MaterialId{4u},
      c::MaterialDesc{.name = "TexturedTransparent",
                      .shader = make_textured_transparent_mix_shader(c::ImageId{4u}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = shader_idx++}});

  std::uint32_t obj_idx = 0u;
  auto add_mesh = [&](c::GeometryId gid, c::InstanceId iid, c::TriangleMeshDesc mesh,
                      std::uint8_t vis = c::all_ray_visibility) {
    scene.geometries.emplace(gid, std::move(mesh));
    scene.instances.emplace(
        iid,
        c::InstanceDesc{.geometry = gid,
                        .visibility_mask = vis,
                        .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++}});
  };

  add_mesh(c::GeometryId{1u}, c::InstanceId{1u},
           make_uv_grid_mesh(0.10f, 0.0f, -0.25f, 1.30f, 2.0f, 48u, 48u,
                             c::MaterialId{1u}, 0.05f));
  add_mesh(c::GeometryId{2u}, c::InstanceId{2u},
           make_uv_grid_mesh(0.05f, -0.90f, 0.20f, 1.25f, 0.55f, 48u, 48u,
                             c::MaterialId{2u}, 0.04f));
  add_mesh(c::GeometryId{3u}, c::InstanceId{3u},
           make_uv_grid_mesh(-1.36f, 0.75f, 0.55f, 0.30f, 0.55f, 36u, 36u,
                             c::MaterialId{4u}, 0.02f));
  add_mesh(c::GeometryId{4u}, c::InstanceId{4u},
           make_uv_grid_mesh(0.72f, 0.75f, 0.10f, 0.65f, 0.60f, 48u, 48u,
                             c::MaterialId{1u}, 0.04f));
  add_mesh(c::GeometryId{5u}, c::InstanceId{5u},
           make_uv_grid_mesh(0.05f, 0.0f, 2.6f, 1.30f, 1.9f, 48u, 48u,
                             c::MaterialId{3u}, 0.0f, true),
           c::all_ray_visibility & ~c::visibility_bit(c::RayVisibility::camera));
  add_mesh(c::GeometryId{6u}, c::InstanceId{6u},
           make_uv_grid_mesh(0.10f, 1.45f, 0.35f, 1.20f, 0.22f, 24u, 24u,
                             c::MaterialId{3u}));

  if (include_partitions) {
    c::GeometryId tpl_gid{7u};
    c::InstanceId tpl_iid{7u};
    scene.geometries.emplace(
        tpl_gid,
        make_uv_grid_mesh(0.0f, 0.0f, 0.0f, 0.30f, 0.42f, 8u, 8u, c::MaterialId{1u}));
    scene.instances.emplace(
        tpl_iid,
        c::InstanceDesc{.geometry = tpl_gid,
                        .hidden_in_primary_tlas = true,
                        .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++}});

    auto part = std::make_shared<c::InstancedPartitionSet>();
    part->templates.push_back({.template_instance_id = tpl_iid, .geometry = tpl_gid});
    std::uint32_t rec_offset = 0u;
    for (std::uint32_t cell = 0u; cell < 4u; ++cell) {
      const float cx = -1.125f + static_cast<float>(cell) * 0.75f;
      const std::uint32_t n_rec = (cell == 1u) ? 2u : 1u;
      part->cells.push_back({.bounds_min = {cx - 0.34f, -0.50f, 0.22f},
                             .bounds_max = {cx + 0.34f, 0.50f, 0.88f},
                             .first_record = rec_offset,
                             .record_count = n_rec});
      {
        c::PartitionedInstanceRecord rec{};
        rec.transform_3x4 = {1.0f, 0.0f, 0.0f, cx,
                             0.0f, 1.0f, 0.0f, 0.0f,
                             0.0f, 0.0f, 1.0f, 0.32f};
        rec.template_index = 0u;
        rec.global_id = rec_offset;
        part->records.push_back(rec);
        ++rec_offset;
      }
      if (cell == 1u) {
        c::PartitionedInstanceRecord front{};
        front.transform_3x4 = {1.0f, 0.0f, 0.0f, cx + 0.05f,
                               0.0f, 1.0f, 0.0f, 0.0f,
                               0.0f, 0.0f, 1.0f, 0.74f};
        front.template_index = 0u;
        front.global_id = rec_offset;
        part->records.push_back(front);
        ++rec_offset;
      }
    }
    scene.partitioned_instances = std::move(part);
  }

  psycles::Mat4f cam_tfm;
  cam_tfm.elements[14] = 5.0f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::orthographic,
                    .transform = cam_tfm,
                    .orthographic_scale = 3.6f});
  scene.active_camera = c::CameraId{1u};
  return scene;
}

[[nodiscard]] inline c::RenderSettings make_render_settings(
    std::string_view plugin_name, std::uint32_t max_bounces, bool use_nrc = false,
    bool transparent_bg = false, std::uint32_t nrc_warmup = 2u,
    std::uint32_t nrc_train_steps = 1u) {
  c::RenderSettings s{.full_extent = {32u, 32u},
                      .seed = 42u,
                      .transparent_background = transparent_bg,
                      .pixel_filter = c::PixelFilter::box,
                      .filter_width = 1.0f};
  auto &cfg = s.integrator.integrator_config;
  cfg.plugin_name = std::string{plugin_name};
  cfg.use_nrc = use_nrc;
  cfg.mlt_bootstrap_samples = 256u;
  cfg.mlt_num_chains = 64u;
  cfg.restir_spatial_rounds = 1u;
  cfg.restir_spatial_neighbors = 4u;
  cfg.restir_temporal_reuse = true;
  cfg.nrc_train_batch_size = 256u;
  cfg.nrc_warmup_steps = nrc_warmup;
  cfg.nrc_train_steps_per_pass = nrc_train_steps;
  cfg.nrc_train_suffix_bounces = 2u;
  cfg.nrc_hash_table_log2 = 10u;
  cfg.nrc_mode = 1u;
  s.integrator.spectrum = {.plugin_name = "srgb"};
  s.integrator.caustics_solver.clear();
  s.integrator.max_bounces = max_bounces;
  s.integrator.diffuse_bounces = max_bounces;
  s.integrator.glossy_bounces = max_bounces;
  s.integrator.transmission_bounces = max_bounces;
  s.integrator.transparent_max_bounces = 6u;
  s.passes = {{.kind = c::PassKind::combined, .channels = 4u},
              {.kind = c::PassKind::sample_count, .channels = 1u}};
  return s;
}

struct RenderedPixels {
  std::vector<float> rgba;
  std::vector<float> counts;
  double mean_lum{};
  std::uint32_t zero_alpha_pixels{};
  std::uint32_t fractional_alpha_pixels{};
  std::uint32_t opaque_alpha_pixels{};
};

struct PixelDiffMetrics {
  float max_rgb_abs_diff{};
  double mean_rgb_abs_diff{};
  float max_alpha_abs_diff{};
  std::uint32_t max_rgb_x{};
  std::uint32_t max_rgb_y{};
  float ref_val{};
  float test_val{};
  std::uint32_t fixed_1e5_outliers{};
  std::uint32_t mixed_tol_outliers{};
  std::uint32_t atomic_tol_outliers{};
  std::uint32_t alpha_1e5_outliers{};
};

[[nodiscard]] inline RenderedPixels audit_sink_and_extract(
    const psycles::io::MemoryOutputSink &sink, std::uint32_t expected_spp,
    std::string_view label, bool require_nontrivial_alpha = false) {
  const auto *combined = sink.find(c::PassKind::combined);
  const auto *counts = sink.find(c::PassKind::sample_count);
  require(combined != nullptr && counts != nullptr,
          std::string{label} + ": missing Combined or SampleCount pass");
  require(combined->channels == 4u && counts->channels == 1u &&
              combined->pixels.size() == 32u * 32u * 4u &&
              counts->pixels.size() == 32u * 32u,
          std::string{label} + ": buffer extent mismatch");
  double lum_sum = 0.0;
  std::uint32_t zero_a = 0u;
  std::uint32_t frac_a = 0u;
  std::uint32_t opaque_a = 0u;
  for (std::size_t i = 0u; i < 32u * 32u; ++i) {
    require(counts->pixels[i] == static_cast<float>(expected_spp),
            std::string{label} + ": SampleCount mismatch (expected " +
                std::to_string(expected_spp) + ", got " +
                std::to_string(counts->pixels[i]) + ")");
    const float r = combined->pixels[i * 4u + 0u];
    const float g = combined->pixels[i * 4u + 1u];
    const float bl = combined->pixels[i * 4u + 2u];
    const float a = combined->pixels[i * 4u + 3u];
    require(std::isfinite(r) && std::isfinite(g) && std::isfinite(bl) && std::isfinite(a),
            std::string{label} + ": non-finite pixel detected");
    require(a >= 0.0f && a <= 1.0f + 1.0e-5f,
            std::string{label} + ": out-of-range alpha " + std::to_string(a));
    const std::uint32_t px = static_cast<std::uint32_t>(i % 32u);
    const bool pure_open_sky = require_nontrivial_alpha && (px == 0u || px >= 29u);
    if (pure_open_sky) {
      require(a == 0.0f && r == 0.0f && g == 0.0f && bl == 0.0f,
              std::string{label} + ": expected zero RGBA on pure open-sky pixel " +
                  std::to_string(i));
    }
    if (a == 0.0f) {
      ++zero_a;
    } else if (a < 1.0f - 1.0e-5f) {
      ++frac_a;
    } else {
      ++opaque_a;
    }
    lum_sum += 0.2126 * std::max(0.0, static_cast<double>(r)) +
               0.7152 * std::max(0.0, static_cast<double>(g)) +
               0.0722 * std::max(0.0, static_cast<double>(bl));
  }
  const double mean_lum = lum_sum / (32.0 * 32.0);
  require(mean_lum > 0.01,
          std::string{label} + ": near-black mean luminance " + std::to_string(mean_lum));
  if (require_nontrivial_alpha) {
    require(zero_a > 0u && frac_a > 0u && opaque_a > 0u,
            std::string{label} + ": expected zero/fractional/opaque alpha pixels, got " +
                std::to_string(zero_a) + "/" + std::to_string(frac_a) + "/" +
                std::to_string(opaque_a));
  }
  return {.rgba = combined->pixels,
          .counts = counts->pixels,
          .mean_lum = mean_lum,
          .zero_alpha_pixels = zero_a,
          .fractional_alpha_pixels = frac_a,
          .opaque_alpha_pixels = opaque_a};
}

[[nodiscard]] inline PixelDiffMetrics compare_rendered_pixels(
    const RenderedPixels &ref, const RenderedPixels &test, std::string_view label) {
  require(ref.rgba.size() == 32u * 32u * 4u && test.rgba.size() == ref.rgba.size() &&
              ref.counts.size() == 32u * 32u && test.counts.size() == ref.counts.size(),
          std::string{label} + ": buffer size mismatch");
  PixelDiffMetrics m{};
  double rgb_abs_sum = 0.0;
  for (std::size_t i = 0u; i < 32u * 32u; ++i) {
    require(ref.counts[i] == test.counts[i],
            std::string{label} + ": SampleCount mismatch at pixel " + std::to_string(i));
    for (std::size_t ch = 0u; ch < 3u; ++ch) {
      const float av = ref.rgba[i * 4u + ch];
      const float bv = test.rgba[i * 4u + ch];
      const float abs_diff = std::abs(av - bv);
      const float scale = std::max(std::abs(av), std::abs(bv));
      rgb_abs_sum += abs_diff;
      if (abs_diff > 1.0e-5f) {
        ++m.fixed_1e5_outliers;
      }
      if (abs_diff > 1.0e-5f + 2.0e-5f * scale) {
        ++m.mixed_tol_outliers;
      }
      if (abs_diff > 1.0e-4f + 1.0e-4f * scale) {
        ++m.atomic_tol_outliers;
      }
      if (abs_diff > m.max_rgb_abs_diff) {
        m.max_rgb_abs_diff = abs_diff;
        m.max_rgb_x = static_cast<std::uint32_t>(i % 32u);
        m.max_rgb_y = static_cast<std::uint32_t>(i / 32u);
        m.ref_val = av;
        m.test_val = bv;
      }
    }
    const float alpha_diff = std::abs(ref.rgba[i * 4u + 3u] - test.rgba[i * 4u + 3u]);
    if (alpha_diff > 1.0e-5f) {
      ++m.alpha_1e5_outliers;
    }
    m.max_alpha_abs_diff = std::max(m.max_alpha_abs_diff, alpha_diff);
  }
  m.mean_rgb_abs_diff = rgb_abs_sum / (32.0 * 32.0 * 3.0);
  return m;
}

// Matching two VT budgets cannot detect a fallback colour shared by both.
// With no red or blue light in the RGB scene, neither channel can gain energy.
template<typename Telemetry, typename Options, typename Run>
inline void check_green_emitter(c::SceneSnapshot &scene, const Options &small, Run &run) {
  auto &image = scene.images.at(c::ImageId{3u});
  image.encoded_data = make_procedural_png(image.width, image.height, 2u, true);
  scene.materials.at(c::MaterialId{100u}).shader =
      make_solid_background_shader({0.f, 0.06f, 0.f}, 0.4f);
  Telemetry tel{};
  const auto pixels = run(small, make_render_settings("restir_pt", 3u, false, true, 0u, 0u),
                          "restir_pt_green_emitter", true, false, false, tel);
  float max_green = 0.f;
  for (std::size_t i = 0u; i < pixels.rgba.size(); i += 4u) {
    require(std::abs(pixels.rgba[i]) <= 1.e-6f && std::abs(pixels.rgba[i + 2u]) <= 1.e-6f,
            "ReSTIR PT emitted red or blue under green-only lights");
    max_green = std::max(max_green, pixels.rgba[i + 1u]);
  }
  require(max_green > 0.1f, "ReSTIR PT green emitter contributed no direct light");
}

} // namespace psycles::test_support::custom_replay
