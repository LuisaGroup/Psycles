#include "vt_cache_fixture.h"

#include "../src/render/integrators/transport/bidir/residency.h"
#include "../src/render/integrators/transport/mlt/batch.h"
#include "../src/render/integrators/transport/nrc/types.h"
#include "../src/render/schedule/executor.h"
#include "../src/render/schedule/memory/geometry_replay.h"
#include "../src/render/schedule/memory/ooc/accel_cache.h"
#include "../src/render/schedule/memory/ooc/instance_partition_cache.h"
#include "../src/render/schedule/memory/render_memory.h"
#include "../src/render/schedule/memory/vt/cache.h"
#include "../src/render/schedule/stage_plan.h"
#include "../src/render/world/compiled_scene.h"
#include "../src/render/world/scene_data.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/io/image.h>
#include <psycles/platform/device_execution.h>
#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/memory/render_memory.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/render/spectra/cache.h>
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
using namespace luisa::compute;
using vt_fix::require;

[[nodiscard]] std::vector<std::uint8_t> make_procedural_png(
    std::uint32_t width, std::uint32_t height, std::uint32_t variant) {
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
    }
  }
  return vt_fix::encode_png_rgba8(width, height, rgba);
}

[[nodiscard]] c::ImageDesc make_vt_image(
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

[[nodiscard]] c::ShaderGraph make_textured_diffuse_shader(c::ImageId image_id) {
  c::ShaderGraph graph;
  const auto tex = vt_fix::add_uv_image_node(graph, image_id);
  const auto bsdf = graph.add_node(nc::diffuse_bsdf, "Diff");
  require(graph.connect({tex, "Color"}, bsdf, "Color") &&
              graph.set_input(bsdf, "Roughness", c::SocketValue::floating(0.0f)),
          "failed to configure textured diffuse shader");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph make_textured_glossy_shader(c::ImageId image_id, float roughness) {
  c::ShaderGraph graph;
  const auto tex = vt_fix::add_uv_image_node(graph, image_id);
  const auto bsdf = graph.add_node(nc::glossy_bsdf, "Glossy");
  require(graph.connect({tex, "Color"}, bsdf, "Color") &&
              graph.set_input(bsdf, "Roughness", c::SocketValue::floating(roughness)),
          "failed to configure textured glossy shader");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph make_textured_transparent_mix_shader(c::ImageId image_id) {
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

[[nodiscard]] c::ShaderGraph make_solid_diffuse_shader(psycles::Vec3f color) {
  c::ShaderGraph graph;
  const auto bsdf = graph.add_node(nc::diffuse_bsdf, "Diff");
  require(graph.set_input(bsdf, "Color", c::SocketValue::color(color)) &&
              graph.set_input(bsdf, "Roughness", c::SocketValue::floating(0.0f)),
          "failed to configure solid diffuse shader");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bsdf, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph make_solid_background_shader(psycles::Vec3f color, float strength) {
  c::ShaderGraph graph;
  const auto bg = graph.add_node(nc::background, "Bg");
  require(graph.set_input(bg, "Color", c::SocketValue::color(color)) &&
              graph.set_input(bg, "Strength", c::SocketValue::floating(strength)),
          "failed to configure background shader");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{bg, "Closure"});
  return graph;
}

[[nodiscard]] c::ShaderGraph make_solid_holdout_shader() {
  c::ShaderGraph graph;
  const auto ho = graph.add_node(nc::holdout, "Holdout");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{ho, "Closure"});
  return graph;
}

[[nodiscard]] c::TriangleMeshDesc make_uv_grid_mesh(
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

[[nodiscard]] c::SceneSnapshot make_simple_resident_scene(bool pure_diffuse, bool with_holdout) {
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
                      .shader = pure_diffuse
                                    ? make_solid_diffuse_shader({0.7f, 0.7f, 0.7f})
                                    : make_textured_glossy_shader(c::ImageId{999u}, 0.25f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  if (pure_diffuse) {
    // Re-author cleanly without broken image id for glossy test below.
  }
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

[[nodiscard]] c::SceneSnapshot make_multi_replay_scene(bool include_partitions) {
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

  // 1. Dense diffuse backdrop at z = -0.25 covering [-1.20, 1.40] x [-2, 2]
  //    (leaves [-1.80, -1.20) and (1.40, 1.80] open for background/transparent alpha checks).
  add_mesh(c::GeometryId{1u}, c::InstanceId{1u},
           make_uv_grid_mesh(0.10f, 0.0f, -0.25f, 1.30f, 2.0f, 48u, 48u,
                             c::MaterialId{1u}, 0.05f));

  // 2. Dense glossy strip across lower view y in [-1.45, -0.35] at z = 0.20 (forces non-Lambertian).
  add_mesh(c::GeometryId{2u}, c::InstanceId{2u},
           make_uv_grid_mesh(0.05f, -0.90f, 0.20f, 1.25f, 0.55f, 48u, 48u,
                             c::MaterialId{2u}, 0.04f));

  // 3. Dense transparent + diffuse filter panel on upper-left at z = 0.55 extending over
  //    empty background x in [-1.66, -1.20), y in [0.45, 1.30] for fractional alpha.
  add_mesh(c::GeometryId{3u}, c::InstanceId{3u},
           make_uv_grid_mesh(-1.36f, 0.75f, 0.55f, 0.30f, 0.55f, 36u, 36u,
                             c::MaterialId{4u}, 0.02f));

  // 4. Dense side bounce wall right/behind to force extra OOC BLAS traffic across bounces.
  add_mesh(c::GeometryId{4u}, c::InstanceId{4u},
           make_uv_grid_mesh(0.72f, 0.75f, 0.10f, 0.65f, 0.60f, 48u, 48u,
                             c::MaterialId{1u}, 0.04f));

  // 5. Dense textured emissive light panel at z = 2.6 facing -Z toward camera-facing surfaces
  //    (narrowed within [-1.25, 1.35] so right-edge background columns have zero direct emitter overlap).
  add_mesh(c::GeometryId{5u}, c::InstanceId{5u},
           make_uv_grid_mesh(0.05f, 0.0f, 2.6f, 1.30f, 1.9f, 48u, 48u,
                             c::MaterialId{3u}, 0.0f, true),
           c::all_ray_visibility & ~c::visibility_bit(c::RayVisibility::camera));

  // 6. Small directly visible textured emitter strip near top edge (keeps camera->light paths active).
  add_mesh(c::GeometryId{6u}, c::InstanceId{6u},
           make_uv_grid_mesh(0.10f, 1.45f, 0.35f, 1.20f, 0.22f, 24u, 24u,
                             c::MaterialId{3u}));

  if (include_partitions) {
    // Hidden template geometry exposed only through 4 spatial partition cells in [-1.5, 1.5]^2.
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

[[nodiscard]] c::RenderSettings make_render_settings(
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

[[nodiscard]] RenderedPixels audit_sink_and_extract(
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

[[nodiscard]] PixelDiffMetrics compare_rendered_pixels(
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

class SyntheticAuxPlugin final : public b::IntegratorPlugin,
                                 public b::AuxiliaryWavefrontProvider {
  class Instance final : public b::IntegratorInstance {
    c::IntegratorConfig _cfg;

  public:
    explicit Instance(c::IntegratorConfig cfg) noexcept : _cfg{std::move(cfg)} {}
    [[nodiscard]] std::string_view name() const noexcept override {
      return "__test_aux_wavefront_plugin";
    }
    [[nodiscard]] const c::IntegratorConfig &config() const noexcept override { return _cfg; }
    [[nodiscard]] b::IntegratorCapabilities capabilities() const noexcept override {
      return {.supports_direct_light_queue = false,
              .supports_caustics_queue = false,
              .supports_surface_sorting = false,
              .supports_volume_guiding = false,
              .uses_path_stage_partition = false};
    }
    void emit_sample(const bd::PathKernelConfig &, bd::PathSampleContext &,
                     bd::PathCoroutineCutPolicy, const SampleCompleteHandler &) const noexcept override {}
  };

public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "__test_aux_wavefront_plugin";
  }
  [[nodiscard]] std::shared_ptr<b::IntegratorInstance>
  create(const c::IntegratorConfig &cfg) const override {
    return std::make_shared<Instance>(cfg);
  }
  [[nodiscard]] std::uint64_t auxiliary_wavefront_frames(
      const b::AuxiliaryWavefrontRequest &request) const noexcept override {
    return request.residency.active() ? 3ull * request.bounded_frames(1024u) : 0ull;
  }
};

class UnboundCustomRunner final : public b::CustomIntegratorRunner {
public:
  void render(Stream &, const bd::PathKernelDispatch &, bool) override {}
};

void test_auxiliary_wavefront_provider_and_dedup(Device &device, bool is_cpu) {
  std::cout << "[Test 1] AuxiliaryWavefrontProvider & SceneData capability dedup...\n";
  auto &reg = b::IntegratorRegistry::instance();
  if (!reg.find("__test_aux_wavefront_plugin")) {
    reg.register_plugin(std::make_shared<SyntheticAuxPlugin>());
  }

  constexpr std::uint32_t kFrameBytes = 1024u;
  constexpr std::uint32_t kPrimaryCap = 8192u;
  const bd::scheduler::ReplayStages all_replay{.textures = true, .geometry = true, .partitions = true};
  const bd::scheduler::ReplayStages tex_only{.textures = true};
  const bd::scheduler::ReplayStages ray_only{.geometry = true, .partitions = true};

  auto query_aux = [&](const c::IntegratorConfig &cfg,
                       b::PathScheduler sched,
                       std::uint32_t primary_cap,
                       bd::scheduler::ReplayStages replay,
                       bool transparent_or_holdout,
                       bool has_non_lambertian,
                       bool has_transparent_surfaces = false,
                       std::uint32_t max_bounces = 4u) noexcept -> std::uint64_t {
    const b::RenderMemoryRequest mem{device, cfg, 256u, sched, 4u, max_bounces, false};
    return bd::planned_auxiliary_coro_frame_bytes(bd::AuxiliaryCoroFrameRequest{
        .memory = mem,
        .primary_frame_capacity = primary_cap,
        .frame_bytes = kFrameBytes,
        .replay = replay,
        .transparent_or_holdout = transparent_or_holdout,
        .has_non_lambertian = has_non_lambertian,
        .has_transparent_surfaces = has_transparent_surfaces});
  };

  const c::IntegratorConfig syn_cfg{.plugin_name = "__test_aux_wavefront_plugin"};
  if (is_cpu) {
    require(query_aux(syn_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, false, true) == 0ull,
            "CPU scalar backend must report 0 auxiliary Coro frame bytes");
  } else {
    require(query_aux(syn_cfg, b::PathScheduler::wavefront_staged, 2048u, all_replay, false, true) ==
                3ull * 1024u * kFrameBytes,
            "Polymorphic AuxiliaryWavefrontProvider dispatch mismatch");
    require(query_aux(syn_cfg, b::PathScheduler::wavefront, 2048u, all_replay, false, true) == 0ull &&
                query_aux(syn_cfg, b::PathScheduler::wavefront_staged, 0u, all_replay, false, true) == 0ull &&
                query_aux(syn_cfg, b::PathScheduler::wavefront_staged, 2048u, {}, false, true) == 0ull,
            "Auxiliary planner must return 0 when non-staged, zero capacity, or replay inactive");

    const c::IntegratorConfig bdpt_cfg{.plugin_name = "bdpt"};
    require(query_aux(bdpt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, false, true, false) ==
                4ull * kPrimaryCap * kFrameBytes &&
                query_aux(bdpt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, ray_only, false, true, false) ==
                    1ull * kPrimaryCap * kFrameBytes &&
                query_aux(bdpt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, ray_only, false, true, true) ==
                    2ull * kPrimaryCap * kFrameBytes &&
                query_aux(bdpt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, tex_only, false, true, false) ==
                    3ull * kPrimaryCap * kFrameBytes,
            "BDPT auxiliary pool count mismatch");

    const c::IntegratorConfig pss_cfg{.plugin_name = "pssmlt"};
    require(query_aux(pss_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, false, true) == 0ull &&
                query_aux(pss_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, true, true) ==
                    1ull * kPrimaryCap * kFrameBytes,
            "PSSMLT transparency auxiliary pool mismatch");

    c::IntegratorConfig mmlt_cfg{.plugin_name = "mmlt", .mlt_bootstrap_samples = 256u, .mlt_num_chains = 64u};
    require(query_aux(mmlt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, ray_only, false, true, false) ==
                1ull * kPrimaryCap * kFrameBytes &&
                query_aux(mmlt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, ray_only, false, true, true) ==
                    (kPrimaryCap + 256u + 64u) * kFrameBytes &&
                query_aux(mmlt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, true, true, true) ==
                    (kPrimaryCap + 256u + 64u + kPrimaryCap) * kFrameBytes,
            "MMLT auxiliary pool accounting mismatch");

    c::IntegratorConfig veach_cfg{.plugin_name = "veach_mlt", .mlt_num_chains = 128u};
    require(query_aux(veach_cfg, b::PathScheduler::wavefront_staged, 40000u, all_replay, false, true, false, 1u) == 0ull &&
                query_aux(veach_cfg, b::PathScheduler::wavefront_staged, 40000u, all_replay, false, true, false, 4u) ==
                    6ull * 32768ull * kFrameBytes &&
                query_aux(veach_cfg, b::PathScheduler::wavefront_staged, 40000u, all_replay, true, true, false, 4u) ==
                    (6ull * 32768ull + 40000ull) * kFrameBytes,
            "Veach MLT indirect/transparency auxiliary pool mismatch");

    const c::IntegratorConfig gdpt_cfg{.plugin_name = "gdpt"};
    require(query_aux(gdpt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, true, true) == 0ull,
            "GDPT should report 0 auxiliary pools");

    c::IntegratorConfig nrc_cfg{.plugin_name = "nrc", .nrc_mode = 1u};
    require(query_aux(nrc_cfg, b::PathScheduler::wavefront_staged, 16384u, all_replay, false, true) ==
                std::min(16384u, bd::nrc::kMaxTrainRays) * std::uint64_t{kFrameBytes},
            "NRC training auxiliary pool mismatch");
    nrc_cfg.nrc_mode = 2u;
    require(query_aux(nrc_cfg, b::PathScheduler::wavefront_staged, 16384u, all_replay, false, true) == 0ull,
            "NRC mode=2 should report 0 training auxiliary pools");

    c::IntegratorConfig path_cfg{.plugin_name = "path", .use_nrc = false};
    require(query_aux(path_cfg, b::PathScheduler::wavefront_staged, 16384u, all_replay, false, true) == 0ull,
            "Plain path must report 0 auxiliary pools");
    path_cfg.use_nrc = true;
    require(query_aux(path_cfg, b::PathScheduler::wavefront_staged, 16384u, all_replay, false, true) ==
                std::min(16384u, bd::nrc::kMaxTrainRays) * std::uint64_t{kFrameBytes},
            "Cached path must report NRC training auxiliary pool");

    c::IntegratorConfig ris_cfg{.plugin_name = "restir_pt", .restir_temporal_reuse = false};
    require(query_aux(ris_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, ray_only, false, false) ==
                5ull * kPrimaryCap * kFrameBytes &&
                query_aux(ris_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, tex_only, false, false) ==
                    1ull * kPrimaryCap * kFrameBytes &&
                query_aux(ris_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, false, true) ==
                    (5ull + 3ull) * kPrimaryCap * kFrameBytes,
            "ReSTIR PT auxiliary pool mismatch (temporal=false)");
    ris_cfg.restir_temporal_reuse = true;
    require(query_aux(ris_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, false, true) ==
                9ull * kPrimaryCap * kFrameBytes,
            "ReSTIR PT auxiliary pool mismatch (temporal=true)");
  }

  // Verify deduplicated SceneData helpers.
  b::Engine eng{Device{device.impl_shared()}, {.scheduler = b::PathScheduler::wavefront_staged}};
  const auto diff_comp = eng.compile_scene(make_simple_resident_scene(true, false));
  const auto mix_comp = eng.compile_scene(make_simple_resident_scene(false, true));
  require(diff_comp.ok() && mix_comp.ok(), "resident test scene compile failed");
  const auto *diff_ds = dynamic_cast<const bd::DeviceScene *>(diff_comp.scene.get());
  const auto *mix_ds = dynamic_cast<const bd::DeviceScene *>(mix_comp.scene.get());
  require(diff_ds && mix_ds, "missing DeviceScene");
  require(diff_ds->data()->has_pure_diffuse_surfaces_only() &&
              !diff_ds->data()->may_have_holdout() &&
              !diff_ds->data()->may_have_transparent_surfaces(),
          "pure diffuse / no-holdout / no-transparent scene predicate mismatch");
  require(!mix_ds->data()->has_pure_diffuse_surfaces_only() && mix_ds->data()->may_have_holdout(),
          "non-lambertian / holdout scene predicate mismatch");
}

void test_replay_policy_and_live_planning(Device &device, bool is_cpu) {
  std::cout << "[Test 2] Eviction policy alignment & live coexisting Coro frame-pool planning...\n";
  auto &reg = b::IntegratorRegistry::instance();

  // 1. Pre-compile supports_upcoming_geometry_replay checks.
  for (const std::string_view key :
       {"bdpt", "pssmlt", "mmlt", "veach_mlt", "gdpt", "nrc", "restir_pt"}) {
    const auto inst = reg.create(c::IntegratorConfig{.plugin_name = std::string{key}});
    require(bd::supports_upcoming_geometry_replay(
                device, b::PathScheduler::wavefront_staged, inst.get()) == !is_cpu,
            std::string{"supports_upcoming_geometry_replay mismatch for "} + std::string{key});
    require(!bd::supports_upcoming_geometry_replay(
                device, b::PathScheduler::wavefront, inst.get()) &&
                !bd::supports_upcoming_geometry_replay(
                    device, b::PathScheduler::megakernel, inst.get()),
            "Non-staged scheduler must not report custom runner geometry replay");
  }
  {
    const auto cached_path = reg.create(c::IntegratorConfig{.plugin_name = "path", .use_nrc = true});
    require(bd::supports_upcoming_geometry_replay(
                device, b::PathScheduler::wavefront_staged, cached_path.get()) == !is_cpu &&
                !bd::supports_upcoming_geometry_replay(
                    device, b::PathScheduler::wavefront, cached_path.get()),
            "Cached path upcoming geometry replay mismatch");
    const auto direct = reg.create(c::IntegratorConfig{.plugin_name = "direct_lighting"});
    const auto unbound = reg.create(c::IntegratorConfig{.plugin_name = "__test_aux_wavefront_plugin"});
    require(!bd::supports_upcoming_geometry_replay(
                device, b::PathScheduler::wavefront_staged, direct.get()) &&
                !bd::supports_upcoming_geometry_replay(
                    device, b::PathScheduler::wavefront_staged, unbound.get()),
            "direct_lighting and unbound plugins must never report geometry replay");
  }

  UnboundCustomRunner unbound_runner;
  require(!bd::runner_replays_geometry(&unbound_runner),
          "Unbound CustomIntegratorRunner must not report geometry replay");

  // 2. Compile Replay Scene & Resident No-OOC Scene for live runner checks.
  const b::EngineConfig replay_opts{
      .next_event_estimation = true,
      .scheduler = b::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 2048u,
      .virtual_texture_cache = {.enabled = true,
                                .gpu_cache_budget_bytes = 256ull * 1024ull,
                                .physical_tile_size = 64u},
      .ooc_accel_cache = {.enabled = !is_cpu,
                          .gpu_budget_bytes = 96ull * 1024ull,
                          .storage_mode = b::OocAccelStorageMode::memory,
                          .max_imports_per_step = 1u,
                          .initial_resident_limit = 0u,
                          .lru_pin_steps = 0u,
                          .pin_auxiliary_geometries = false},
      .ooc_instance_partition = {.enabled = !is_cpu, .max_resident_slots = 2u}};
  b::Engine replay_engine{Device{device.impl_shared()}, replay_opts};
  const auto replay_comp = replay_engine.compile_scene(make_multi_replay_scene(!is_cpu));
  require(replay_comp.ok(), "replay scene compile failed");
  const auto *replay_ds = dynamic_cast<const bd::DeviceScene *>(replay_comp.scene.get());
  require(replay_ds != nullptr, "missing replay DeviceScene");

  const b::EngineConfig resident_opts{
      .next_event_estimation = true,
      .scheduler = b::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 2048u};
  b::Engine resident_engine{Device{device.impl_shared()}, resident_opts};
  const auto resident_comp = resident_engine.compile_scene(make_simple_resident_scene(true, false));
  require(resident_comp.ok(), "resident scene compile failed");
  const auto *resident_ds = dynamic_cast<const bd::DeviceScene *>(resident_comp.scene.get());
  require(resident_ds != nullptr, "missing resident DeviceScene");

  using NullFnBuilder = luisa::shared_ptr<const luisa::compute::detail::FunctionBuilder>;
  auto init_stream = device.create_stream();
  b::SpectrumCache spectrum_cache{device, init_stream};
  const auto sampler = b::SamplerRegistry::instance().create(
      device, init_stream, {.plugin_name = "tabulated_sobol"});
  const auto spectrum = b::SpectrumRegistry::instance().create(
      spectrum_cache, {.plugin_name = "srgb"});
  init_stream << synchronize();
  const auto make_kcfg = [&](const std::shared_ptr<bd::SceneData> &s) {
    return bd::PathKernelConfig{
        .scene = s,
        .camera = {.projection = c::CameraProjection::perspective},
        .next_event_estimation = true,
        .sampler = sampler,
        .light_transport = bd::make_light_transport_callables(
            c::DirectLightSampling::multiple_importance_sampling),
        .light_distribution_sample = bd::make_light_distribution_sample_callable(s),
        .light_tree = bd::make_light_tree_callables(s, false),
        .surfaces = bd::make_surface_callables(s),
        .shade_shadow_surface = bd::EvaluateShadowSurfaceCallable{NullFnBuilder{}},
        .trace_shadow = bd::TraceShadowCallable{NullFnBuilder{}},
        .enable_virtual_texture_cache = s->virtual_texture_cache != nullptr,
        .enable_ooc_accel_cache = s->ooc_accel_cache != nullptr,
        .enable_ooc_instance_partition = s->ooc_instance_partition_cache != nullptr,
        .spectrum = spectrum,
        .transparent_background = false};
  };
  const bd::PathKernelExecutorConfig exec_cfg{
      .scheduler = b::PathScheduler::wavefront_staged,
      .render_pixel_count = 1024u,
      .wavefront_frame_capacity = 2048u};

  // Verify ResidencyProgram1D::uses_coro() is false on resident no-replay scene and !is_cpu on replay scene.
  {
    auto compile_probe = [&](const std::shared_ptr<bd::SceneData> &s) {
      bd::bidir::ResidencyProgram1D<Buffer<float>> prog;
      prog.compile(
          s, exec_cfg, bd::bidir::ResidencyDomain::rays_and_shading, "residency_probe", 64u,
          [](BufferFloat out) noexcept { out.write(dispatch_x(), 1.0f); }, 512u,
          ShaderOption{.enable_cache = true});
      return prog;
    };
    const auto resident_probe = compile_probe(resident_ds->data());
    require(!resident_probe.uses_coro() && resident_probe.live_frame_bytes() == 0ull,
            "Resident no-replay ResidencyProgram1D must compile scalar with 0 frame bytes");
    const auto replay_probe = compile_probe(replay_ds->data());
    require(replay_probe.uses_coro() == !is_cpu &&
                (is_cpu || replay_probe.live_frame_bytes() > 0ull),
            "Replay ResidencyProgram1D mismatch");
  }

  const auto replay_kcfg = make_kcfg(replay_ds->data());
  const auto resident_kcfg = make_kcfg(resident_ds->data());

  for (const std::string_view key :
       {"bdpt", "pssmlt", "mmlt", "veach_mlt", "gdpt", "nrc", "restir_pt"}) {
    auto s = make_render_settings(key, 3u);
    const auto &cfg = s.integrator.integrator_config;
    const auto inst = reg.create(cfg);
    auto runner = inst->create_custom_runner(replay_kcfg, exec_cfg);
    const b::RenderMemoryRequest req{device, cfg, 1024u, b::PathScheduler::wavefront_staged, 4u, 3u};
    const auto cold_plan = bd::plan_integrator_memory(req);
    std::optional<psycles::core::RenderMemoryPlan> bdpt_unprepared_plan;
    if (key == "bdpt") {
      bdpt_unprepared_plan = bd::plan_integrator_memory(req, runner.get());
    }
    if (auto *depth = dynamic_cast<bd::DepthSpecializedKernels *>(runner.get())) {
      depth->prepare_depth(3u);
    }
    require(bd::runner_replays_geometry(runner.get()) == !is_cpu,
            std::string{"runner_replays_geometry mismatch for "} + std::string{key});

    const auto live_plan = bd::plan_integrator_memory(req, runner.get());
    if (!is_cpu) {
      require(live_plan.current > 0ull &&
                  live_plan.retained >= cold_plan.retained + live_plan.current,
              std::string{key} + ": live plan failed to charge coexisting Coro pools");
      if (key == "bdpt") {
        require(bdpt_unprepared_plan->additional > cold_plan.additional &&
                    live_plan.current > bdpt_unprepared_plan->current,
                "BDPT unprepared reserve and prepared connection Coro pools mismatch");
      }
      if (key == "veach_mlt") {
        auto d1_runner = inst->create_custom_runner(replay_kcfg, exec_cfg);
        if (auto *dk = dynamic_cast<bd::DepthSpecializedKernels *>(d1_runner.get())) {
          dk->prepare_depth(1u);
        }
        const b::RenderMemoryRequest d1_req{
            device, cfg, 1024u, b::PathScheduler::wavefront_staged, 4u, 1u};
        const auto d1_cold = bd::plan_integrator_memory(d1_req);
        const auto d1_live = bd::plan_integrator_memory(d1_req, d1_runner.get());
        const auto d3_grow = bd::plan_integrator_memory(req, d1_runner.get());
        require(d1_live.current > 0ull &&
                    d1_live.retained >= d1_cold.retained + d1_live.current &&
                    d3_grow.additional > cold_plan.additional,
                "VeachMltRunner direct->indirect frame pool growth check failed");
      }
    }
  }

  // Verify live BDPT runner on Resident No-OOC Scene reports false geometry replay,
  // allocates 0 auxiliary connection/shadow Coro pools in wavefront_staged, and 0 total Coro bytes in wavefront.
  {
    const c::IntegratorConfig bdpt_cfg{.plugin_name = "bdpt"};
    auto runner = reg.create(bdpt_cfg)->create_custom_runner(resident_kcfg, exec_cfg);
    const b::RenderMemoryRequest req{device, bdpt_cfg, 1024u, b::PathScheduler::wavefront_staged, 4u, 3u};
    const auto res_cold = bd::plan_integrator_memory(req);
    const auto res_unprepared = bd::plan_integrator_memory(req, runner.get());
    dynamic_cast<bd::DepthSpecializedKernels *>(runner.get())->prepare_depth(3u);
    require(!bd::runner_replays_geometry(runner.get()),
            "Resident no-OOC BdptRunner must report false for runner_replays_geometry");
    const auto res_live = bd::plan_integrator_memory(req, runner.get());
    if (is_cpu) {
      require(res_live.current == 0ull && res_live.retained == res_cold.retained,
              "CPU Resident no-OOC BdptRunner should allocate 0 Coro frame bytes");
    } else {
      require(res_unprepared.additional == res_cold.additional &&
                  res_live.current > 0ull &&
                  res_live.current == res_unprepared.current &&
                  res_live.retained == res_cold.retained + res_live.current,
              "GPU Resident no-OOC staged BdptRunner must allocate only primary walk Coro frames (0 auxiliary pools)");
    }

    auto queued_exec = exec_cfg;
    queued_exec.scheduler = b::PathScheduler::wavefront;
    auto q_runner = reg.create(bdpt_cfg)->create_custom_runner(resident_kcfg, queued_exec);
    dynamic_cast<bd::DepthSpecializedKernels *>(q_runner.get())->prepare_depth(3u);
    const b::RenderMemoryRequest q_req{device, bdpt_cfg, 1024u, b::PathScheduler::wavefront, 4u, 3u};
    const auto q_cold = bd::plan_integrator_memory(q_req);
    const auto q_live = bd::plan_integrator_memory(q_req, q_runner.get());
    require(!bd::runner_replays_geometry(q_runner.get()) &&
                q_live.current == 0ull && q_live.retained == q_cold.retained,
            "Queued wavefront BdptRunner must allocate 0 Coro frame bytes");
  }
}

void test_small_budget_multi_integrator_replay(Device &device, bool is_cpu) {
  std::cout << "[Test 3] Isolated single-variable & combined small-budget VT/OOC/Partition "
               "per-pixel parity across custom runners...\n";
  struct Case {
    const char *label;
    const char *plugin;
    bool use_nrc;
    std::uint32_t nrc_warmup;
    std::uint32_t nrc_train_steps;
    bool deterministic_rgb;
  };
  const std::array<Case, 10u> cases{{
      {"bdpt", "bdpt", false, 0u, 0u, true},
      {"pssmlt", "pssmlt", false, 0u, 0u, true},
      {"mmlt", "mmlt", false, 0u, 0u, true},
      {"veach_mlt", "veach_mlt", false, 0u, 0u, true},
      {"gdpt", "gdpt", false, 0u, 0u, true},
      {"restir_pt", "restir_pt", false, 0u, 0u, true},
      {"nrc_frozen", "nrc", false, 0u, 0u, true},
      {"path_nrc_cache_frozen", "path", true, 0u, 0u, true},
      {"nrc_online", "nrc", false, 2u, 1u, false},
      {"path_nrc_cache_online", "path", true, 2u, 1u, false},
  }};

  const auto scene = make_multi_replay_scene(!is_cpu);

  const b::EngineConfig large_budget_opts{
      .next_event_estimation = true,
      .scheduler = b::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 1024u,
      .virtual_texture_cache = {.enabled = true,
                                .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
                                .physical_tile_size = 64u,
                                .enable_preflight = false},
      .ooc_accel_cache = {.enabled = !is_cpu,
                          .gpu_budget_bytes = 64ull * 1024ull * 1024ull,
                          .storage_mode = b::OocAccelStorageMode::memory,
                          .max_imports_per_step = 16u,
                          .initial_resident_limit = std::nullopt,
                          .lru_pin_steps = 0u,
                          .pin_auxiliary_geometries = true},
      .ooc_instance_partition = {.enabled = !is_cpu, .max_resident_slots = 4u}};

  b::EngineConfig vt_only_small_opts = large_budget_opts;
  vt_only_small_opts.virtual_texture_cache.gpu_cache_budget_bytes = 256ull * 1024ull;

  b::EngineConfig ooc_only_small_opts = large_budget_opts;
  ooc_only_small_opts.ooc_accel_cache.gpu_budget_bytes = 96ull * 1024ull;
  ooc_only_small_opts.ooc_accel_cache.max_imports_per_step = 1u;
  ooc_only_small_opts.ooc_accel_cache.initial_resident_limit = 0u;
  ooc_only_small_opts.ooc_accel_cache.pin_auxiliary_geometries = false;

  b::EngineConfig part_only_small_opts = large_budget_opts;
  part_only_small_opts.ooc_instance_partition.max_resident_slots = 2u;

  b::EngineConfig tight_opts = ooc_only_small_opts;
  tight_opts.virtual_texture_cache.gpu_cache_budget_bytes = 256ull * 1024ull;
  tight_opts.ooc_instance_partition.max_resident_slots = 2u;

  struct TelemetrySnapshot {
    std::uint64_t vt_uniq{};
    std::uint64_t vt_reload{};
    std::uint64_t vt_faults{};
    bool ooc_full{true};
    std::uint64_t ooc_dem{};
    std::uint64_t ooc_aux{};
    std::uint64_t ooc_imp{};
    std::uint64_t ooc_ev{};
    std::uint64_t part_loads{};
    std::uint32_t part_slots{};
    std::uint64_t part_ev{};
    std::uint64_t part_dem{};
    std::uint64_t part_aux{};
  };

  auto run_cfg = [&](const b::EngineConfig &opts, const c::RenderSettings &settings,
                     std::string_view tag, bool expect_vt_reload, bool expect_ooc_evict,
                     bool expect_part_evict, TelemetrySnapshot &out_tel) -> RenderedPixels {
    b::Engine eng{Device{device.impl_shared()}, opts};
    const auto comp = eng.compile_scene(scene, settings);
    require(comp.ok(), std::string{tag} + ": compile_scene failed");
    auto sess = eng.create_session(*comp.scene, settings);
    require(sess != nullptr, std::string{tag} + ": create_session failed");
    psycles::io::MemoryOutputSink sink;
    require(sess->render_samples({.first = 0u, .count = 4u, .offset = 0u, .total = 4u}, sink),
            std::string{tag} + ": render_samples failed");
    const auto *ds = dynamic_cast<const bd::DeviceScene *>(comp.scene.get());
    require(ds && ds->data(), std::string{tag} + ": missing DeviceScene");
    if (!is_cpu) {
      require(ds->data()->virtual_texture_cache != nullptr &&
                  ds->data()->ooc_accel_cache != nullptr &&
                  ds->data()->ooc_instance_partition_cache != nullptr,
              std::string{tag} + ": missing VT/OOC/Partition caches");
      const auto vt = ds->data()->virtual_texture_cache->stats();
      const auto ooc = ds->data()->ooc_accel_cache->stats();
      const auto part = ds->data()->ooc_instance_partition_cache->stats();
      out_tel = {.vt_uniq = vt.unique_pages_loaded,
                 .vt_reload = vt.tiles_reloaded,
                 .vt_faults = vt.fault_frames_total,
                 .ooc_full = ooc.full_residency,
                 .ooc_dem = ooc.demand_service_passes,
                 .ooc_aux = ooc.aux_service_passes,
                 .ooc_imp = ooc.blas_imports,
                 .ooc_ev = ooc.evictions,
                 .part_loads = part.loads,
                 .part_slots = part.active_slots,
                 .part_ev = part.evictions,
                 .part_dem = part.demand_batches,
                 .part_aux = part.aux_miss_batches};
      if (expect_vt_reload) {
        require(vt.unique_pages_loaded > 0ull && vt.tiles_reloaded > 0ull &&
                    vt.fault_frames_total > 0ull,
                std::string{tag} + ": expected active VT miss/reload telemetry");
      } else {
        require(vt.tiles_reloaded == 0ull,
                std::string{tag} + ": unexpected VT reload " + std::to_string(vt.tiles_reloaded));
      }
      if (expect_ooc_evict) {
        require(!ooc.full_residency &&
                    (ooc.demand_service_passes + ooc.aux_service_passes > 0ull) &&
                    ooc.blas_imports > 0ull && ooc.evictions > 0ull,
                std::string{tag} + ": expected active OOC BLAS import/eviction telemetry");
      } else {
        require(ooc.full_residency && ooc.evictions == 0ull,
                std::string{tag} + ": expected full-resident OOC with 0 evictions");
      }
      if (expect_part_evict) {
        require(part.loads > part.active_slots && part.evictions > 0ull,
                std::string{tag} + ": expected active partition slot loads and evictions");
      } else {
        require(part.evictions == 0ull,
                std::string{tag} + ": unexpected partition eviction " +
                    std::to_string(part.evictions));
      }
    }
    return audit_sink_and_extract(sink, 4u, tag, true);
  };

  auto assert_deterministic_diff = [&](const PixelDiffMetrics &d, std::string_view tag) {
    require(d.alpha_1e5_outliers == 0u && d.max_alpha_abs_diff <= 1.0e-5f,
            std::string{tag} + ": Alpha parity violated (max_alpha_diff=" +
                std::to_string(d.max_alpha_abs_diff) + ", outliers=" +
                std::to_string(d.alpha_1e5_outliers) + ")");
    if (is_cpu) {
      require(d.max_rgb_abs_diff <= 1.0e-6f,
              std::string{tag} + ": CPU per-pixel RGB diff " +
                  std::to_string(d.max_rgb_abs_diff) + " > 1e-6 at (" +
                  std::to_string(d.max_rgb_x) + "," + std::to_string(d.max_rgb_y) + ")");
    } else {
      require(d.mixed_tol_outliers == 0u && d.atomic_tol_outliers == 0u &&
                  d.max_rgb_abs_diff <= 5.0e-4f,
              std::string{tag} + ": per-pixel RGB diff exceeded tolerance at (" +
                  std::to_string(d.max_rgb_x) + "," + std::to_string(d.max_rgb_y) +
                  "): ref=" + std::to_string(d.ref_val) + " test=" +
                  std::to_string(d.test_val) + " max_diff=" +
                  std::to_string(d.max_rgb_abs_diff) + " mixed_outliers=" +
                  std::to_string(d.mixed_tol_outliers) + " atomic_outliers=" +
                  std::to_string(d.atomic_tol_outliers));
    }
  };

  // Phase A: Single-variable isolated small-budget checks on bdpt and restir_pt.
  for (const char *plugin : {"bdpt", "restir_pt"}) {
    const auto settings = make_render_settings(plugin, 3u, false, true, 0u, 0u);
    TelemetrySnapshot ref_tel{};
    const auto ref_px = run_cfg(
        large_budget_opts, settings, std::string{plugin} + "_large_ref",
        false, false, false, ref_tel);
    struct SingleVar {
      const char *suffix;
      const b::EngineConfig *cfg;
      bool vt_rel;
      bool ooc_ev;
      bool part_ev;
    };
    const std::array<SingleVar, 3u> singles{{
        {"vt_only", &vt_only_small_opts, true, false, false},
        {"ooc_only", &ooc_only_small_opts, false, true, false},
        {"part_only", &part_only_small_opts, false, false, true},
    }};
    for (const auto &sv : singles) {
      const std::string tag = std::string{plugin} + "_" + sv.suffix;
      TelemetrySnapshot tel{};
      const auto px = run_cfg(*sv.cfg, settings, tag, sv.vt_rel, sv.ooc_ev, sv.part_ev, tel);
      const auto d = compare_rendered_pixels(ref_px, px, tag);
      std::cout << "  [single-var " << tag << "] max_rgb=" << d.max_rgb_abs_diff
                << " mean_rgb=" << d.mean_rgb_abs_diff
                << " fixed_1e5=" << d.fixed_1e5_outliers
                << " mixed=" << d.mixed_tol_outliers
                << " atomic_out=" << d.atomic_tol_outliers
                << " max_alpha=" << d.max_alpha_abs_diff
                << " vt_rel=" << tel.vt_reload
                << " ooc_ev=" << tel.ooc_ev
                << " part_ev=" << tel.part_ev << '\n';
      assert_deterministic_diff(d, tag);
    }
  }

  // Phase B: Triple-paged small budget vs large-budget reference across all custom runners + NRC.
  for (const auto &tc : cases) {
    const auto settings = make_render_settings(
        tc.plugin, 3u, tc.use_nrc, true, tc.nrc_warmup, tc.nrc_train_steps);
    TelemetrySnapshot ref_tel{};
    const auto ref_px = run_cfg(
        large_budget_opts, settings, std::string{tc.label} + "_ref",
        false, false, false, ref_tel);
    TelemetrySnapshot tight_tel{};
    const auto replay_px = run_cfg(
        tight_opts, settings, std::string{tc.label} + "_replay",
        true, true, true, tight_tel);
    const auto d = compare_rendered_pixels(ref_px, replay_px, tc.label);

    if (!is_cpu) {
      std::cout << "  [" << tc.label << "] max_rgb=" << d.max_rgb_abs_diff
                << " mean_rgb=" << d.mean_rgb_abs_diff
                << " fixed_1e5=" << d.fixed_1e5_outliers
                << " mixed=" << d.mixed_tol_outliers
                << " atomic_out=" << d.atomic_tol_outliers
                << " max_alpha=" << d.max_alpha_abs_diff
                << " alpha(z/f/o)=" << replay_px.zero_alpha_pixels << "/"
                << replay_px.fractional_alpha_pixels << "/" << replay_px.opaque_alpha_pixels
                << " vt=(uniq=" << tight_tel.vt_uniq << ",reload=" << tight_tel.vt_reload
                << ",faults=" << tight_tel.vt_faults << ")"
                << " ooc=(full=" << tight_tel.ooc_full
                << ",dem=" << tight_tel.ooc_dem << ",aux=" << tight_tel.ooc_aux
                << ",imp=" << tight_tel.ooc_imp << ",ev=" << tight_tel.ooc_ev << ")"
                << " part=(loads=" << tight_tel.part_loads << ",slots=" << tight_tel.part_slots
                << ",ev=" << tight_tel.part_ev << ",dem=" << tight_tel.part_dem
                << ",aux=" << tight_tel.part_aux << ")\n";
    } else {
      std::cout << "  [" << tc.label << " fallback] max_rgb=" << d.max_rgb_abs_diff
                << " mean_rgb=" << d.mean_rgb_abs_diff
                << " max_alpha=" << d.max_alpha_abs_diff << '\n';
    }

    if (tc.deterministic_rgb) {
      assert_deterministic_diff(d, tc.label);
    } else {
      // Online NRC training allocates training sample indices via atomicAdd on sample_counter
      // and updates hash_grad with FP32 atomics; verify SampleCount + Alpha strictly and log RGB drift.
      require(d.alpha_1e5_outliers == 0u && d.max_alpha_abs_diff <= 1.0e-5f,
              std::string{tc.label} + ": online NRC Alpha parity violated (max_alpha_diff=" +
                  std::to_string(d.max_alpha_abs_diff) + ")");
      std::cout << "  [ONLINE_NRC_REPORT " << tc.label
                << "] non_deterministic_training=true"
                << " max_rgb_abs_diff=" << d.max_rgb_abs_diff
                << " mean_rgb_abs_diff=" << d.mean_rgb_abs_diff
                << " fixed_1e5_outliers=" << d.fixed_1e5_outliers
                << " mixed_tol_outliers=" << d.mixed_tol_outliers
                << " max_at=(" << d.max_rgb_x << "," << d.max_rgb_y
                << ") ref=" << d.ref_val << " test=" << d.test_val << '\n';
    }
  }
}

void test_cross_batch_reuse_and_ooc_trim(Device &device, bool is_cpu) {
  std::cout << "[Test 4] Cross-batch progressive reuse & custom-runner OOC trim...\n";
  const auto scene = make_multi_replay_scene(!is_cpu);
  const b::EngineConfig opts{
      .next_event_estimation = true,
      .scheduler = b::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 2048u,
      .virtual_texture_cache = {.enabled = true,
                                .gpu_cache_budget_bytes = 256ull * 1024ull,
                                .physical_tile_size = 64u,
                                .enable_preflight = false},
      .ooc_accel_cache = {.enabled = !is_cpu,
                          .gpu_budget_bytes = 96ull * 1024ull,
                          .storage_mode = b::OocAccelStorageMode::memory,
                          .max_imports_per_step = 1u,
                          .initial_resident_limit = 0u,
                          .lru_pin_steps = 0u,
                          .pin_auxiliary_geometries = false},
      .ooc_instance_partition = {.enabled = !is_cpu, .max_resident_slots = 2u}};

  for (const char *plugin : {"bdpt", "restir_pt"}) {
    b::Engine engine{Device{device.impl_shared()}, opts};
    const auto settings = make_render_settings(plugin, 3u);
    const auto compiled = engine.compile_scene(scene, settings);
    require(compiled.ok(), std::string{plugin} + ": cross-batch compile failed");
    const auto *ds = dynamic_cast<const bd::DeviceScene *>(compiled.scene.get());
    require(ds && ds->data(), "missing DeviceScene");

    auto session = engine.create_session(*compiled.scene, settings);
    require(session != nullptr, std::string{plugin} + ": create_session failed");
    psycles::io::MemoryOutputSink sink;
    require(session->render_samples({.first = 0u, .count = 2u, .offset = 0u, .total = 4u}, sink),
            std::string{plugin} + ": batch 1 failed");
    require(session->executor_build_count() == 1ull,
            std::string{plugin} + ": expected executor_build_count == 1 after batch 1");

    std::uint64_t imports_before_trim = 0ull;
    if (!is_cpu) {
      auto &ooc = *ds->data()->ooc_accel_cache;
      const auto st1 = ooc.stats();
      imports_before_trim = st1.blas_imports;
      if (st1.resident_blas_bytes > 0ull) {
        auto stream = device.create_stream();
        const auto freed = ooc.trim_to_target_bytes(0ull, stream, false);
        stream << synchronize();
        require(freed > 0ull, std::string{plugin} + ": OOC trim freed 0 bytes");
      }
    }

    require(session->render_samples({.first = 2u, .count = 2u, .offset = 0u, .total = 4u}, sink),
            std::string{plugin} + ": batch 2 failed after OOC trim");
    require(session->executor_build_count() == 1ull,
            std::string{plugin} + ": expected executor_build_count == 1 across batches");
    static_cast<void>(audit_sink_and_extract(sink, 4u, std::string{plugin} + "_cross_batch"));
    if (!is_cpu) {
      const auto st2 = ds->data()->ooc_accel_cache->stats();
      require(st2.blas_imports > imports_before_trim,
              std::string{plugin} + ": batch 2 did not re-import trimmed OOC BLASes");
    }
  }
}

void test_recoverable_non_replay_guard(Device &device, bool is_cpu) {
  std::cout << "[Test 5] Recoverable non-replay guard (megakernel & partial partitions)...\n";
  const auto part_scene = make_multi_replay_scene(true);
  b::Engine mk_engine{
      Device{device.impl_shared()},
      {.next_event_estimation = true,
       .scheduler = b::PathScheduler::megakernel,
       .virtual_texture_cache = {.enabled = true,
                                 .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
                                 .physical_tile_size = 64u},
       .ooc_instance_partition = {.enabled = true, .max_resident_slots = 2u},
       .tuning = {.non_replay_max_eager_bytes = 1024ull}}};
  const auto mk_comp = mk_engine.compile_scene(part_scene);
  require(mk_comp.ok(), "guard scene compile failed");

  bool threw_part = false;
  try {
    static_cast<void>(mk_engine.create_session(*mk_comp.scene, make_render_settings("bdpt", 2u)));
  } catch (const std::runtime_error &e) {
    threw_part = std::string_view{e.what()}.find("requires all partitioned cells resident") !=
                 std::string_view::npos;
  }
  require(threw_part, "megakernel with cells > active_slots must throw recoverable runtime_error");

  // Also check megakernel non_replay_max_eager_bytes rejection on non-partitioned VT scene.
  const auto vt_scene = make_multi_replay_scene(false);
  const auto vt_comp = mk_engine.compile_scene(vt_scene);
  require(vt_comp.ok(), "vt guard compile failed");
  bool threw_eager = false;
  try {
    static_cast<void>(mk_engine.create_session(*vt_comp.scene, make_render_settings("bdpt", 2u)));
  } catch (const std::runtime_error &e) {
    threw_eager =
        std::string_view{e.what()}.find("Non-replay path traversal") != std::string_view::npos;
  }
  require(threw_eager, "megakernel under 1 KiB eager cap must throw recoverable runtime_error");

  // Same Device must still compile & render cleanly under wavefront_staged.
  b::Engine ok_engine{
      Device{device.impl_shared()},
      {.next_event_estimation = true,
       .scheduler = b::PathScheduler::wavefront_staged,
       .wavefront_frame_capacity = 1024u,
       .virtual_texture_cache = {.enabled = true,
                                 .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
                                 .physical_tile_size = 64u},
       .ooc_instance_partition = {.enabled = !is_cpu, .max_resident_slots = 2u}}};
  const auto ok_comp = ok_engine.compile_scene(make_multi_replay_scene(!is_cpu));
  require(ok_comp.ok(), "post-guard staged compile failed");
  auto ok_sess = ok_engine.create_session(*ok_comp.scene, make_render_settings("bdpt", 2u));
  require(ok_sess != nullptr, "post-guard staged create_session failed");
  psycles::io::MemoryOutputSink ok_sink;
  require(ok_sess->render_samples({.first = 0u, .count = 4u, .offset = 0u, .total = 4u}, ok_sink),
          "post-guard staged render_samples failed");
  static_cast<void>(audit_sink_and_extract(ok_sink, 4u, "post_guard_recovery"));
}

} // namespace

int main(int argc, char **argv) try {
  const std::string_view backend{argc > 1 ? argv[1] : "fallback"};
  Context context{argv[0]};
  auto device = context.create_device(backend);
  const bool is_cpu = psycles::platform::execution_policy(device).is_scalar_cpu();

  std::cout << std::unitbuf << "Running test_luisa_custom_integrators_residency_replay on "
            << backend << "...\n";
  test_auxiliary_wavefront_provider_and_dedup(device, is_cpu);
  test_replay_policy_and_live_planning(device, is_cpu);
  test_small_budget_multi_integrator_replay(device, is_cpu);
  test_cross_batch_reuse_and_ooc_trim(device, is_cpu);
  test_recoverable_non_replay_guard(device, is_cpu);
  std::cout << "ALL CUSTOM INTEGRATOR RESIDENCY REPLAY TESTS PASSED on " << backend << '\n';
  return EXIT_SUCCESS;
} catch (const std::exception &e) {
  std::cerr << "FAILED: " << e.what() << '\n';
  return EXIT_FAILURE;
}
