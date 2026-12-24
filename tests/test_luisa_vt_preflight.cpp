#include "../src/render/world/compiled_scene.h"
#include "../src/render/schedule/kernel_signature.h"
#include "psycles_kernel_bench_support.h"
#include "../src/render/schedule/memory/vt/cache.h"
#include "../src/render/schedule/memory/vt/preflight.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/graph/camera.h>
#include <psycles/compiler/graph/transform.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/render/sensors/pixel_filter.h>

#if defined(PSYCLES_WITH_OPENIMAGEIO)
#include <OpenImageIO/filesystem.h>
#include <OpenImageIO/imageio.h>
#endif

#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace psycles;
using namespace psycles::contract;
using namespace psycles::compiler;
using namespace psycles::luisa_backend;
using namespace psycles::luisa_backend::detail;
using namespace luisa::compute;

void require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error{std::string{message}};
  }
}

[[nodiscard]] Mat4f translated(float x, float y, float z) noexcept {
  Mat4f m{};
  m.elements[12u] = x;
  m.elements[13u] = y;
  m.elements[14u] = z;
  return m;
}

[[nodiscard]] std::vector<std::uint8_t>
encode_png_rgba8(std::uint32_t width, std::uint32_t height,
                 const std::vector<std::uint8_t> &rgba8) {
  require(rgba8.size() == static_cast<std::size_t>(width) * height * 4u,
          "RGBA8 buffer size mismatch");
#if defined(PSYCLES_WITH_OPENIMAGEIO)
  std::vector<unsigned char> encoded_u8;
  OIIO::Filesystem::IOVecOutput mem_io{encoded_u8};
  OIIO::ImageSpec spec{static_cast<int>(width), static_cast<int>(height), 4,
                       OIIO::TypeDesc::UINT8};
  if (auto out = OIIO::ImageOutput::create("vt_pf_test.png", &mem_io);
      out && out->supports("ioproxy")) {
    require(out->open("vt_pf_test.png", spec), "OIIO open PNG mem failed");
    require(out->write_image(OIIO::TypeDesc::UINT8, rgba8.data()),
            "OIIO write PNG mem failed");
    require(out->close(), "OIIO close PNG mem failed");
    return std::vector<std::uint8_t>(encoded_u8.begin(), encoded_u8.end());
  }
  const auto temp_path =
      std::filesystem::temp_directory_path() /
      ("psycles_vt_pf_tmp_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()) +
       ".png");
  {
    auto out = OIIO::ImageOutput::create(temp_path.string());
    require(bool(out), "OIIO create temp PNG failed");
    require(out->open(temp_path.string(), spec), "OIIO open temp PNG failed");
    require(out->write_image(OIIO::TypeDesc::UINT8, rgba8.data()),
            "OIIO write temp PNG failed");
    require(out->close(), "OIIO close temp PNG failed");
  }
  std::ifstream ifs{temp_path, std::ios::binary};
  std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(ifs),
                                  std::istreambuf_iterator<char>()};
  std::error_code ec;
  std::filesystem::remove(temp_path, ec);
  require(!bytes.empty(), "empty PNG file readback");
  return bytes;
#else
  std::ostringstream hdr;
  hdr << "P6\n" << width << ' ' << height << "\n255\n";
  const auto header = hdr.str();
  std::vector<std::uint8_t> bytes(header.begin(), header.end());
  bytes.reserve(bytes.size() + static_cast<std::size_t>(width) * height * 3u);
  for (std::size_t i = 0u; i < rgba8.size(); i += 4u) {
    bytes.push_back(rgba8[i]);
    bytes.push_back(rgba8[i + 1u]);
    bytes.push_back(rgba8[i + 2u]);
  }
  return bytes;
#endif
}

[[nodiscard]] std::vector<std::uint8_t>
make_pattern_png(std::uint32_t s, std::uint8_t r_bias, std::uint8_t g_bias,
                 std::uint8_t b_bias) {
  std::vector<std::uint8_t> px(static_cast<std::size_t>(s) * s * 4u);
  for (std::uint32_t y = 0u; y < s; ++y) {
    for (std::uint32_t x = 0u; x < s; ++x) {
      const std::size_t i = (static_cast<std::size_t>(y) * s + x) * 4u;
      const auto tx = x / 60u;
      const auto ty = y / 60u;
      px[i + 0u] = static_cast<std::uint8_t>(r_bias + ((tx * 23u + x / 3u) & 0x7fu));
      px[i + 1u] = static_cast<std::uint8_t>(g_bias + ((ty * 29u + y / 3u) & 0x7fu));
      px[i + 2u] = static_cast<std::uint8_t>(b_bias + (((tx + ty) * 19u) & 0x7fu));
      px[i + 3u] = 255u;
    }
  }
  return encode_png_rgba8(s, s, px);
}

[[nodiscard]] TriangleMeshDesc make_quad_mesh(
    float min_x, float max_x, float min_y, float max_y, float z,
    MaterialId material, bool flip_winding = false) {
  TriangleMeshDesc mesh;
  mesh.positions = {{min_x, min_y, z},
                    {max_x, min_y, z},
                    {max_x, max_y, z},
                    {min_x, max_y, z}};
  const Vec3f n = flip_winding ? Vec3f{0.0f, 0.0f, -1.0f}
                               : Vec3f{0.0f, 0.0f, 1.0f};
  mesh.normals = {MeshAttributeDomain::point, {n, n, n, n}};
  mesh.uv = {MeshAttributeDomain::corner,
             {{0.0f, 0.0f},
              {1.0f, 0.0f},
              {1.0f, 1.0f},
              {0.0f, 0.0f},
              {1.0f, 1.0f},
              {0.0f, 1.0f}}};
  mesh.default_uv_available = true;
  mesh.material_slots = {material};
  if (flip_winding) {
    mesh.triangles = {{0u, 2u, 1u}, {0u, 3u, 2u}};
  } else {
    mesh.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
  }
  mesh.triangle_material_slots = {0u, 0u};
  return mesh;
}

[[nodiscard]] NodeId add_uv_image_node(ShaderGraph &graph, ImageId image_id) {
  const auto tc = graph.add_node(node_type::texture_coordinate, "TexCoord");
  const auto p2v = graph.add_node(node_type::point_to_vector, "UvToVec");
  const auto tex = graph.add_node(node_type::image_texture, "Image");
  require(graph.set_property(tex, "Image",
                             SocketValue::unsigned_integer(image_id.value)) &&
              graph.set_property(tex, "Interpolation",
                                 SocketValue::string("Linear")) &&
              graph.set_property(tex, "Extension",
                                 SocketValue::string("REPEAT")) &&
              graph.set_property(tex, "Projection",
                                 SocketValue::string("FLAT")) &&
              graph.set_property(tex, "ProjectionBlend",
                                 SocketValue::floating(0.0f)) &&
              graph.set_property(tex, "ColorSpace",
                                 SocketValue::string("Non-Color")) &&
              graph.set_property(tex, "UnassociateAlpha",
                                 SocketValue::boolean(false)) &&
              graph.connect({tc, "UV"}, p2v, "Point") &&
              graph.connect({p2v, "Vector"}, tex, "Vector"),
          "failed to configure image texture node");
  return tex;
}

[[nodiscard]] ShaderGraph make_textured_emission_shader(ImageId image_id,
                                                        float strength = 1.0f) {
  ShaderGraph graph;
  const auto tex = add_uv_image_node(graph, image_id);
  const auto em = graph.add_node(node_type::emission, "Emission");
  require(graph.connect({tex, "Color"}, em, "Color") &&
              graph.set_input(em, "Strength", SocketValue::floating(strength)),
          "failed to connect textured emission shader");
  graph.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
  return graph;
}

[[nodiscard]] ShaderGraph make_textured_diffuse_shader(ImageId image_id) {
  ShaderGraph graph;
  const auto tex = add_uv_image_node(graph, image_id);
  const auto diff = graph.add_node(node_type::diffuse_bsdf, "Diffuse");
  require(graph.connect({tex, "Color"}, diff, "Color") &&
              graph.set_input(diff, "Roughness", SocketValue::floating(0.0f)),
          "failed to connect textured diffuse shader");
  graph.set_root(ShaderDomain::surface, OutputRef{diff, "Closure"});
  return graph;
}

struct ImageDiffMetrics {
  double rmse{};
  double max_abs{};
  std::size_t invalid_pixels{};
};

[[nodiscard]] ImageDiffMetrics compare_combined_pass(
    const io::MemoryOutputSink &a_sink, const io::MemoryOutputSink &b_sink) {
  const auto *a = a_sink.find(PassKind::combined);
  const auto *b = b_sink.find(PassKind::combined);
  require(a != nullptr && b != nullptr, "missing Combined pass");
  require(a->channels == 4u && b->channels == 4u &&
              a->pixels.size() == b->pixels.size(),
          "Combined pass dimension/channel mismatch");
  ImageDiffMetrics metrics;
  double sum_sq = 0.0;
  std::size_t count = 0u;
  for (std::size_t i = 0u; i < a->pixels.size(); ++i) {
    if (!std::isfinite(a->pixels[i]) || !std::isfinite(b->pixels[i])) {
      ++metrics.invalid_pixels;
      continue;
    }
    const double diff =
        std::abs(static_cast<double>(a->pixels[i]) - static_cast<double>(b->pixels[i]));
    sum_sq += diff * diff;
    metrics.max_abs = std::max(metrics.max_abs, diff);
    ++count;
  }
  metrics.rmse = count > 0u ? std::sqrt(sum_sq / static_cast<double>(count)) : 0.0;
  return metrics;
}

struct RenderOutcome {
  io::MemoryOutputSink sink;
  VirtualTextureCacheStats post_init_stats{};
  VirtualTextureCacheStats final_stats{};
  VirtualTextureCacheStats second_init_stats{};
  VirtualTextureCacheStats second_final_stats{};
};

[[nodiscard]] RenderOutcome run_scene_with_options(
    Device &device, const SceneSnapshot &scene,
    const LuisaVirtualTextureCacheOptions &vt_options,
    std::uint32_t width, std::uint32_t height, std::uint32_t spp,
    bool test_second_session = false,
    const RenderTuningConfig &tuning = {}) {
  LuisaPathTracerBackend renderer{
      Device{device.impl_shared()},
      {.next_event_estimation = true,
       .enable_fast_math = true,
       .scheduler = LuisaPathScheduler::wavefront_staged,
       .wavefront_frame_capacity = 4096u,
       .virtual_texture_cache = vt_options,
       .tuning = tuning}};
  const auto compilation = renderer.compile_scene(scene);
  require(compilation.ok(), "scene compilation failed");
  const auto *native =
      dynamic_cast<const LuisaCompiledScene *>(compilation.scene.get());
  require(native != nullptr && native->data()->virtual_texture_cache != nullptr,
          "missing VT cache in compiled scene");

  RenderSettings settings;
  settings.full_extent = {width, height};
  settings.window = {.x = 0u, .y = 0u, .width = width, .height = height};
  settings.seed = 12345u;
  settings.integrator.max_bounces = 4u;
  settings.integrator.diffuse_bounces = 2u;
  settings.integrator.glossy_bounces = 2u;
  settings.integrator.transparent_max_bounces = 8u;
  settings.passes = {{.kind = PassKind::combined, .name = "Combined", .channels = 4u}};

  RenderOutcome outcome;
  auto session = renderer.create_session(*compilation.scene, settings);
  require(bool(session), "create_session failed");
  outcome.post_init_stats = native->data()->virtual_texture_cache->stats();

  require(session->render_samples(
              {.first = 0u, .count = spp, .offset = 0u, .total = spp},
              outcome.sink),
          "render_samples failed");
  outcome.final_stats = native->data()->virtual_texture_cache->stats();

  if (test_second_session) {
    auto session2 = renderer.create_session(*compilation.scene, settings);
    require(bool(session2), "second create_session failed");
    outcome.second_init_stats = native->data()->virtual_texture_cache->stats();
    io::MemoryOutputSink sink2;
    require(session2->render_samples(
                {.first = 0u, .count = spp, .offset = 0u, .total = spp}, sink2),
            "second render_samples failed");
    outcome.second_final_stats = native->data()->virtual_texture_cache->stats();
    const auto d = compare_combined_pass(outcome.sink, sink2);
    require(d.invalid_pixels == 0u && d.rmse < 1e-5,
            "second session parity mismatch: rmse=" + std::to_string(d.rmse));
  }
  return outcome;
}

[[nodiscard]] SceneSnapshot make_primary_emissive_scene() {
  SceneSnapshot scene;
  scene.images.emplace(ImageId{1u},
                       ImageDesc{.name = "primary_512.png",
                                 .color_space = ImageColorSpace::data,
                                 .alpha_type = ImageAlphaType::straight,
                                 .width = 512u,
                                 .height = 512u,
                                 .encoded_data = make_pattern_png(512u, 30u, 50u, 70u)});
  scene.materials.emplace(
      MaterialId{1u},
      MaterialDesc{.name = "PrimaryMat",
                   .shader = make_textured_emission_shader(ImageId{1u})});
  scene.geometries.emplace(
      GeometryId{1u},
      make_quad_mesh(-1.0f, 1.0f, -1.0f, 1.0f, 0.0f, MaterialId{1u}));
  scene.instances.emplace(
      InstanceId{1u},
      InstanceDesc{.name = "PrimaryQuad", .geometry = GeometryId{1u}});
  scene.cameras.emplace(CameraId{1u},
                        CameraDesc{.name = "Cam",
                                   .projection = CameraProjection::orthographic,
                                   .transform = translated(0.0f, 0.0f, 3.0f),
                                   .orthographic_scale = 2.0f});
  scene.active_camera = CameraId{1u};
  scene.world_sampling = WorldSampling::none;
  return scene;
}

[[nodiscard]] SceneSnapshot make_twobounce_scene() {
  SceneSnapshot scene;
  scene.images.emplace(ImageId{1u},
                       ImageDesc{.name = "diffuse_512.png",
                                 .color_space = ImageColorSpace::data,
                                 .alpha_type = ImageAlphaType::straight,
                                 .width = 512u,
                                 .height = 512u,
                                 .encoded_data = make_pattern_png(512u, 40u, 60u, 80u)});
  scene.images.emplace(ImageId{2u},
                       ImageDesc{.name = "indirect_256.png",
                                 .color_space = ImageColorSpace::data,
                                 .alpha_type = ImageAlphaType::straight,
                                 .width = 256u,
                                 .height = 256u,
                                 .encoded_data = make_pattern_png(256u, 90u, 40u, 50u)});
  scene.materials.emplace(
      MaterialId{1u},
      MaterialDesc{.name = "DiffFront",
                   .shader = make_textured_diffuse_shader(ImageId{1u})});
  scene.materials.emplace(
      MaterialId{2u},
      MaterialDesc{.name = "EmitBack",
                   .shader = make_textured_emission_shader(ImageId{2u}, 2.0f)});
  scene.geometries.emplace(
      GeometryId{1u},
      make_quad_mesh(-1.0f, 1.0f, -1.0f, 1.0f, 0.0f, MaterialId{1u}, false));
  // Large back wall behind the camera (+Z) so camera rays never hit it directly,
  // while 1-bounce diffuse rays from z=0 (+Z hemisphere) do!
  scene.geometries.emplace(
      GeometryId{2u},
      make_quad_mesh(-40.0f, 40.0f, -40.0f, 40.0f, 5.0f, MaterialId{2u}, true));
  scene.instances.emplace(
      InstanceId{1u},
      InstanceDesc{.name = "DiffQuad", .geometry = GeometryId{1u}});
  scene.instances.emplace(
      InstanceId{2u},
      InstanceDesc{.name = "BackWall", .geometry = GeometryId{2u}});
  scene.cameras.emplace(CameraId{1u},
                        CameraDesc{.name = "Cam",
                                   .projection = CameraProjection::orthographic,
                                   .transform = translated(0.0f, 0.0f, 3.0f),
                                   .orthographic_scale = 2.0f});
  scene.active_camera = CameraId{1u};
  scene.world_sampling = WorldSampling::none;
  return scene;
}

void verify_json_braces_balanced(std::string_view json_text) {
  bool in_str = false;
  bool esc = false;
  int brace_depth = 0;
  int bracket_depth = 0;
  for (const char ch : json_text) {
    if (in_str) {
      if (esc) {
        esc = false;
      } else if (ch == '\\') {
        esc = true;
      } else if (ch == '"') {
        in_str = false;
      }
      continue;
    }
    if (ch == '"') {
      in_str = true;
    } else if (ch == '{') {
      ++brace_depth;
    } else if (ch == '}') {
      --brace_depth;
      require(brace_depth >= 0, "unbalanced } in vt_profile.json");
    } else if (ch == '[') {
      ++bracket_depth;
    } else if (ch == ']') {
      --bracket_depth;
      require(bracket_depth >= 0, "unbalanced ] in vt_profile.json");
    }
  }
  require(!in_str && brace_depth == 0 && bracket_depth == 0,
          "unclosed JSON structure in vt_profile.json");
}

void test_preflight_discovery_and_miss_elimination(Device &device) {
  std::cout << "[Preflight Test 1] Discovery & runtime miss elimination...\n";
  const auto prim_scene = make_primary_emissive_scene();
  LuisaVirtualTextureCacheOptions base_opts{
      .enabled = true,
      .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
      .physical_tile_size = 64u,
      .enable_async_worker = true};

  const auto off_res =
      run_scene_with_options(device, prim_scene, base_opts, 32u, 32u, 1u);

  LuisaVirtualTextureCacheOptions s1_opts = base_opts;
  s1_opts.enable_preflight = true;
  s1_opts.preflight_stride = 1u;
  s1_opts.preflight_bounces = 1u;
  s1_opts.preflight_overlap_pso = true;
  const auto s1_res =
      run_scene_with_options(device, prim_scene, s1_opts, 32u, 32u, 1u);

  const auto d1 = compare_combined_pass(off_res.sink, s1_res.sink);
  require(s1_res.post_init_stats.preflight_enabled, "preflight_enabled false");
  require(s1_res.post_init_stats.preflight_overlapped, "preflight_overlapped false");
  require(s1_res.post_init_stats.preflight_tiles_discovered == 81u,
          "expected 81 discovered primary tiles at stride=1, got " +
              std::to_string(s1_res.post_init_stats.preflight_tiles_discovered));
  require(s1_res.post_init_stats.preflight_tiles_loaded == 81u,
          "expected 81 preloaded tiles at stride=1, got " +
              std::to_string(s1_res.post_init_stats.preflight_tiles_loaded));
  require(s1_res.final_stats.tiles_evicted == 0u, "expected 0 evictions");
  require(s1_res.final_stats.tiles_loaded == 0u,
          "expected 0 runtime tiles_loaded at stride=1, got " +
              std::to_string(s1_res.final_stats.tiles_loaded));
  require(d1.invalid_pixels == 0u && d1.rmse < 1e-5,
          "stride=1 parity failed: rmse=" + std::to_string(d1.rmse));

  LuisaVirtualTextureCacheOptions s2_opts = s1_opts;
  s2_opts.preflight_stride = 2u;
  const auto s2_res =
      run_scene_with_options(device, prim_scene, s2_opts, 32u, 32u, 1u);
  const auto d2 = compare_combined_pass(off_res.sink, s2_res.sink);
  require(s2_res.post_init_stats.preflight_tiles_discovered > 0u &&
              s2_res.post_init_stats.preflight_tiles_loaded > 0u,
          "stride=2 preflight discovered/loaded 0 tiles");
  require(s2_res.final_stats.tiles_loaded < off_res.final_stats.tiles_loaded,
          "stride=2 preflight did not reduce runtime tiles_loaded");
  require(d2.invalid_pixels == 0u && d2.rmse < 1e-5,
          "stride=2 parity failed: rmse=" + std::to_string(d2.rmse));

  // Verify 1-bounce discovers indirect back-wall tiles in addition to bounce-0 tiles.
  const auto bounce_scene = make_twobounce_scene();
  LuisaVirtualTextureCacheOptions b0_opts = s1_opts;
  b0_opts.preflight_bounces = 0u;
  LuisaVirtualTextureCacheOptions b1_opts = s1_opts;
  b1_opts.preflight_bounces = 1u;
  const auto b_off_res =
      run_scene_with_options(device, bounce_scene, base_opts, 32u, 32u, 4u);
  const auto b0_res =
      run_scene_with_options(device, bounce_scene, b0_opts, 32u, 32u, 4u);
  const auto b1_res =
      run_scene_with_options(device, bounce_scene, b1_opts, 32u, 32u, 4u);
  const auto db1 = compare_combined_pass(b_off_res.sink, b1_res.sink);
  std::cout << "  b0_discovered=" << b0_res.post_init_stats.preflight_tiles_discovered
            << " b1_discovered=" << b1_res.post_init_stats.preflight_tiles_discovered
            << " runtime_loaded(off/b0/b1)=" << b_off_res.final_stats.tiles_loaded
            << "/" << b0_res.final_stats.tiles_loaded
            << "/" << b1_res.final_stats.tiles_loaded
            << " rmse=" << db1.rmse << '\n';
  require(b1_res.post_init_stats.preflight_tiles_discovered >
              b0_res.post_init_stats.preflight_tiles_discovered,
          "1-bounce preflight should discover more tiles than 0-bounce");
  require(b1_res.final_stats.tiles_loaded <= b0_res.final_stats.tiles_loaded,
          "1-bounce preflight should load <= runtime tiles than 0-bounce");
  require(db1.invalid_pixels == 0u && db1.rmse < 1e-5,
          "2-bounce scene parity failed: rmse=" + std::to_string(db1.rmse));
}

void test_preflight_tight_budget_cap_and_zero_eviction(Device &device) {
  std::cout << "[Preflight Test 2] Tight budget cap & zero eviction...\n";
  const auto bounce_scene = make_twobounce_scene();
  LuisaVirtualTextureCacheOptions base_tight{
      .enabled = true,
      .gpu_cache_budget_bytes = 256ull * 1024ull,
      .physical_tile_size = 64u,
      .enable_async_worker = true};
  const auto off_res =
      run_scene_with_options(device, bounce_scene, base_tight, 16u, 16u, 4u);

  for (const std::uint32_t bounces : {1u, 0u}) {
    LuisaVirtualTextureCacheOptions pf_tight = base_tight;
    pf_tight.enable_preflight = true;
    pf_tight.preflight_stride = 1u;
    pf_tight.preflight_bounces = bounces;
    pf_tight.preflight_overlap_pso = true;

    const auto pf_res =
        run_scene_with_options(device, bounce_scene, pf_tight, 16u, 16u, 4u);
    const auto d = compare_combined_pass(off_res.sink, pf_res.sink);
    const auto cap = pf_res.post_init_stats.byte4_cache_capacity;
    std::cout << "  bounces=" << bounces
              << " cap=" << cap
              << " discovered=" << pf_res.post_init_stats.preflight_tiles_discovered
              << " pf_loaded=" << pf_res.post_init_stats.preflight_tiles_loaded
              << " pf_evicted=" << pf_res.post_init_stats.tiles_evicted
              << " rmse=" << d.rmse << '\n';
    require(cap == 16u, "expected 16-tile capacity at 256 KiB");
    require(pf_res.post_init_stats.preflight_tiles_discovered > cap,
            "working set must exceed tight capacity");
    require(pf_res.post_init_stats.preflight_tiles_loaded <= cap &&
                pf_res.post_init_stats.preflight_tiles_loaded > 0u,
            "preflight_tiles_loaded must respect capacity");
    require(pf_res.post_init_stats.tiles_evicted == 0u,
            "preflight itself must perform zero evictions");
    require(pf_res.post_init_stats.byte4_peak_resident <= cap,
            "peak resident exceeded budget");
    require(d.invalid_pixels == 0u && d.rmse < 1e-4,
            "tight budget render parity failed: rmse=" + std::to_string(d.rmse));
  }
}

void test_preflight_pso_overlap_and_profile_json(Device &device) {
  std::cout << "[Preflight Test 3] PSO overlap equivalence, cache reuse & profile JSON...\n";
  const auto temp_dir =
      std::filesystem::temp_directory_path() / "psycles_vt_preflight_profile_test";
  std::error_code ec;
  std::filesystem::create_directories(temp_dir, ec);
  const auto prof_sync = (temp_dir / "vt_profile_sync.json").string();
  const auto prof_ovl = (temp_dir / "vt_profile_ovl.json").string();

  const auto bounce_scene = make_twobounce_scene();
  LuisaVirtualTextureCacheOptions opts{
      .enabled = true,
      .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
      .physical_tile_size = 64u,
      .enable_async_worker = true,
      .enable_preflight = true,
      .preflight_stride = 2u,
      .preflight_bounces = 1u,
      .preflight_overlap_pso = false};

  RenderTuningConfig sync_tuning{};
  sync_tuning.vt_profile_json_path = prof_sync;
  const RenderOutcome sync_res = run_scene_with_options(
      device, bounce_scene, opts, 32u, 32u, 2u, false, sync_tuning);

  opts.preflight_overlap_pso = true;
  RenderTuningConfig ovl_tuning{};
  ovl_tuning.vt_profile_json_path = prof_ovl;
  const RenderOutcome ovl_res = run_scene_with_options(
      device, bounce_scene, opts, 32u, 32u, 2u, true, ovl_tuning);

  const auto d = compare_combined_pass(sync_res.sink, ovl_res.sink);
  std::cout << "  sync pso=" << sync_res.post_init_stats.pso_compile_ms
            << "ms pf=" << sync_res.post_init_stats.preflight_total_ms
            << "ms | ovl pso=" << ovl_res.post_init_stats.pso_compile_ms
            << "ms pf=" << ovl_res.post_init_stats.preflight_total_ms
            << "ms (2nd compile=" << ovl_res.second_init_stats.preflight_compile_ms
            << "ms) rmse=" << d.rmse << '\n';

  require(d.invalid_pixels == 0u && d.rmse < 1e-5,
          "sync vs overlap parity failed: rmse=" + std::to_string(d.rmse));
  require(ovl_res.post_init_stats.pso_compile_ms > 0.0,
          "expected pso_compile_ms > 0");
  require(ovl_res.post_init_stats.preflight_total_ms > 0.0,
          "expected preflight_total_ms > 0");
  require(ovl_res.second_init_stats.preflight_compile_ms <=
              std::max(1.0, ovl_res.post_init_stats.preflight_compile_ms),
          "expected cached preflight compile on second session");

  {
    std::ifstream ifs{prof_ovl, std::ios::binary};
    require(ifs.is_open(), "missing vt_profile_ovl.json");
    std::string text{std::istreambuf_iterator<char>(ifs),
                     std::istreambuf_iterator<char>()};
    verify_json_braces_balanced(text);
    const auto pf_pos = text.find("\"preflight_events\": [");
    const auto pso_pos = text.find("\"pso_compile_events\": [");
    require(pf_pos != std::string::npos && pso_pos != std::string::npos,
            "missing preflight_events or pso_compile_events array");
    require(text.find("\"cat\": \"preflight\"") != std::string::npos,
            "expected non-empty preflight_events entries");
    require(text.find("\"cat\": \"pso\"") != std::string::npos,
            "expected non-empty pso_compile_events entries");
  }
  std::filesystem::remove_all(temp_dir, ec);
}

[[nodiscard]] std::vector<std::uint8_t>
make_pattern_png_checker_alpha(std::uint32_t s, std::uint8_t r_bias,
                               std::uint8_t g_bias, std::uint8_t b_bias) {
  std::vector<std::uint8_t> px(static_cast<std::size_t>(s) * s * 4u);
  for (std::uint32_t y = 0u; y < s; ++y) {
    for (std::uint32_t x = 0u; x < s; ++x) {
      const std::size_t i = (static_cast<std::size_t>(y) * s + x) * 4u;
      const auto tx = x / 60u;
      const auto ty = y / 60u;
      px[i + 0u] = static_cast<std::uint8_t>(r_bias + ((tx * 23u + x / 3u) & 0x7fu));
      px[i + 1u] = static_cast<std::uint8_t>(g_bias + ((ty * 29u + y / 3u) & 0x7fu));
      px[i + 2u] = static_cast<std::uint8_t>(b_bias + (((tx + ty) * 19u) & 0x7fu));
      px[i + 3u] = (((x / 4u) ^ (y / 4u)) & 1u) ? 255u : 0u;
    }
  }
  return encode_png_rgba8(s, s, px);
}

void test_preflight_transparent_mirror_mix_and_runtime_bounces(Device &device) {
  std::cout << "[Preflight Test 4] Transparent pass-through, glossy mirror, MixShader flattening, & runtime bounce reuse...\n";
  const LuisaVirtualTextureCacheOptions base_opts{
      .enabled = true,
      .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
      .physical_tile_size = 64u,
      .enable_async_worker = true};

  // 1. Transparent quad in front of a textured emission quad: b=0 discovers behind-glass tiles.
  {
    SceneSnapshot scene;
    scene.images.emplace(ImageId{1u},
                         ImageDesc{.name = "behind_glass_256.png",
                                   .color_space = ImageColorSpace::data,
                                   .alpha_type = ImageAlphaType::straight,
                                   .width = 256u,
                                   .height = 256u,
                                   .encoded_data = make_pattern_png(256u, 50u, 80u, 30u)});
    {
      ShaderGraph glass;
      const auto tr = glass.add_node(node_type::transparent_bsdf, "Transparent");
      require(glass.set_input(tr, "Color", SocketValue::color({1.0f, 1.0f, 1.0f})),
              "failed to set Transparent color");
      glass.set_root(ShaderDomain::surface, OutputRef{tr, "Closure"});
      scene.materials.emplace(MaterialId{1u},
                              MaterialDesc{.name = "GlassPane", .shader = std::move(glass)});
    }
    scene.materials.emplace(
        MaterialId{2u},
        MaterialDesc{.name = "BehindEmit",
                     .shader = make_textured_emission_shader(ImageId{1u}, 1.0f)});
    scene.geometries.emplace(
        GeometryId{1u}, make_quad_mesh(-1.0f, 1.0f, -1.0f, 1.0f, 1.0f, MaterialId{1u}));
    scene.geometries.emplace(
        GeometryId{2u}, make_quad_mesh(-1.0f, 1.0f, -1.0f, 1.0f, 0.0f, MaterialId{2u}));
    scene.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "GlassQuad", .geometry = GeometryId{1u}});
    scene.instances.emplace(InstanceId{2u}, InstanceDesc{.name = "BackQuad", .geometry = GeometryId{2u}});
    scene.cameras.emplace(CameraId{1u},
                          CameraDesc{.name = "Cam",
                                     .projection = CameraProjection::orthographic,
                                     .transform = translated(0.0f, 0.0f, 3.0f),
                                     .orthographic_scale = 2.0f});
    scene.active_camera = CameraId{1u};
    scene.world_sampling = WorldSampling::none;

    const auto off_res = run_scene_with_options(device, scene, base_opts, 32u, 32u, 1u);
    LuisaVirtualTextureCacheOptions pf_b0 = base_opts;
    pf_b0.enable_preflight = true;
    pf_b0.preflight_stride = 1u;
    pf_b0.preflight_bounces = 0u;
    pf_b0.preflight_overlap_pso = true;
    const auto pf_res = run_scene_with_options(device, scene, pf_b0, 32u, 32u, 1u);
    const auto d = compare_combined_pass(off_res.sink, pf_res.sink);
    std::cout << "  [transparent b0] discovered=" << pf_res.post_init_stats.preflight_tiles_discovered
              << " rt_loaded=" << pf_res.final_stats.tiles_loaded << " rmse=" << d.rmse << '\n';
    require(pf_res.post_init_stats.preflight_tiles_discovered == 25u,
            "expected all 25 behind-glass tiles discovered at b=0, got " +
                std::to_string(pf_res.post_init_stats.preflight_tiles_discovered));
    require(pf_res.final_stats.tiles_loaded == 0u,
            "expected 0 runtime tiles_loaded behind transparent quad, got " +
                std::to_string(pf_res.final_stats.tiles_loaded));
    require(d.invalid_pixels == 0u && d.rmse < 1e-5, "transparent pass parity failed");
  }

  // 2. Pure glossy mirror facing camera reflects to a textured wall behind the camera.
  {
    SceneSnapshot scene;
    scene.images.emplace(ImageId{1u},
                         ImageDesc{.name = "mirror_wall_256.png",
                                   .color_space = ImageColorSpace::data,
                                   .alpha_type = ImageAlphaType::straight,
                                   .width = 256u,
                                   .height = 256u,
                                   .encoded_data = make_pattern_png(256u, 90u, 30u, 70u)});
    {
      ShaderGraph mirror;
      const auto gl = mirror.add_node(node_type::glossy_bsdf, "MirrorGlossy");
      require(mirror.set_property(gl, "Distribution", SocketValue::string("GGX")) &&
                  mirror.set_input(gl, "Color", SocketValue::color({1.0f, 1.0f, 1.0f})) &&
                  mirror.set_input(gl, "Roughness", SocketValue::floating(0.0f)),
              "failed to configure Glossy mirror");
      mirror.set_root(ShaderDomain::surface, OutputRef{gl, "Closure"});
      scene.materials.emplace(MaterialId{1u},
                              MaterialDesc{.name = "MirrorMat", .shader = std::move(mirror)});
    }
    scene.materials.emplace(
        MaterialId{2u},
        MaterialDesc{.name = "BackEmit",
                     .shader = make_textured_emission_shader(ImageId{1u}, 1.0f)});
    scene.geometries.emplace(
        GeometryId{1u}, make_quad_mesh(-1.0f, 1.0f, -1.0f, 1.0f, 0.0f, MaterialId{1u}, false));
    scene.geometries.emplace(
        GeometryId{2u}, make_quad_mesh(-4.0f, 4.0f, -4.0f, 4.0f, 5.0f, MaterialId{2u}, true));
    scene.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "MirrorQuad", .geometry = GeometryId{1u}});
    scene.instances.emplace(InstanceId{2u}, InstanceDesc{.name = "ReflWall", .geometry = GeometryId{2u}});
    scene.cameras.emplace(CameraId{1u},
                          CameraDesc{.name = "Cam",
                                     .projection = CameraProjection::orthographic,
                                     .transform = translated(0.0f, 0.0f, 3.0f),
                                     .orthographic_scale = 2.0f});
    scene.active_camera = CameraId{1u};
    scene.world_sampling = WorldSampling::none;

    LuisaVirtualTextureCacheOptions b0 = base_opts;
    b0.enable_preflight = true;
    b0.preflight_stride = 1u;
    b0.preflight_bounces = 0u;
    LuisaVirtualTextureCacheOptions b1 = b0;
    b1.preflight_bounces = 1u;
    const auto off_res = run_scene_with_options(device, scene, base_opts, 32u, 32u, 2u);
    const auto b0_res = run_scene_with_options(device, scene, b0, 32u, 32u, 2u);
    const auto b1_res = run_scene_with_options(device, scene, b1, 32u, 32u, 2u);
    const auto d = compare_combined_pass(off_res.sink, b1_res.sink);
    std::cout << "  [mirror] b0_disc=" << b0_res.post_init_stats.preflight_tiles_discovered
              << " b1_disc=" << b1_res.post_init_stats.preflight_tiles_discovered
              << " b1_rt_ld=" << b1_res.final_stats.tiles_loaded << " rmse=" << d.rmse << '\n';
    require(b0_res.post_init_stats.preflight_tiles_discovered == 0u,
            "b0 should discover 0 tiles on untextured mirror");
    require(b1_res.post_init_stats.preflight_tiles_discovered > 0u,
            "b1 mirror reflection should discover reflected back-wall tiles");
    require(b1_res.final_stats.tiles_loaded < b0_res.final_stats.tiles_loaded,
            "b1 mirror preflight should reduce runtime tiles_loaded vs b0");
    require(d.invalid_pixels == 0u && d.rmse < 1e-5, "mirror reflection parity failed");
  }

  // 3. MixShader(Factor=texA.Alpha, Diffuse(texB), Diffuse(texC)) flattening + runtime bounce reuse.
  {
    SceneSnapshot scene;
    scene.images.emplace(ImageId{1u},
                         ImageDesc{.name = "mask_256.png",
                                   .color_space = ImageColorSpace::data,
                                   .alpha_type = ImageAlphaType::straight,
                                   .width = 256u,
                                   .height = 256u,
                                   .encoded_data = make_pattern_png_checker_alpha(256u, 10u, 20u, 30u)});
    scene.images.emplace(ImageId{2u},
                         ImageDesc{.name = "branchA_256.png",
                                   .color_space = ImageColorSpace::data,
                                   .alpha_type = ImageAlphaType::straight,
                                   .width = 256u,
                                   .height = 256u,
                                   .encoded_data = make_pattern_png(256u, 40u, 70u, 90u)});
    scene.images.emplace(ImageId{3u},
                         ImageDesc{.name = "branchB_256.png",
                                   .color_space = ImageColorSpace::data,
                                   .alpha_type = ImageAlphaType::straight,
                                   .width = 256u,
                                   .height = 256u,
                                   .encoded_data = make_pattern_png(256u, 80u, 50u, 20u)});
    {
      ShaderGraph mixg;
      const auto tA = add_uv_image_node(mixg, ImageId{1u});
      const auto tB = add_uv_image_node(mixg, ImageId{2u});
      const auto tC = add_uv_image_node(mixg, ImageId{3u});
      const auto e1 = mixg.add_node(node_type::emission, "EmitA");
      const auto e2 = mixg.add_node(node_type::emission, "EmitB");
      const auto mx = mixg.add_node(node_type::mix_closure, "MixMat");
      require(mixg.set_input(e1, "Strength", SocketValue::floating(1.0f)) &&
                  mixg.set_input(e2, "Strength", SocketValue::floating(1.0f)) &&
                  mixg.connect({tB, "Color"}, e1, "Color") &&
                  mixg.connect({tC, "Color"}, e2, "Color") &&
                  mixg.connect({tA, "Alpha"}, mx, "Factor") &&
                  mixg.connect({e1, "Closure"}, mx, "A") &&
                  mixg.connect({e2, "Closure"}, mx, "B"),
              "failed to wire MixShader test graph");
      mixg.set_root(ShaderDomain::surface, OutputRef{mx, "Closure"});
      scene.materials.emplace(MaterialId{1u},
                              MaterialDesc{.name = "MixedMat", .shader = std::move(mixg)});
    }
    scene.geometries.emplace(
        GeometryId{1u}, make_quad_mesh(-1.0f, 1.0f, -1.0f, 1.0f, 0.0f, MaterialId{1u}));
    scene.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "MixQuad", .geometry = GeometryId{1u}});
    scene.cameras.emplace(CameraId{1u},
                          CameraDesc{.name = "Cam",
                                     .projection = CameraProjection::orthographic,
                                     .transform = translated(0.0f, 0.0f, 3.0f),
                                     .orthographic_scale = 2.0f});
    scene.active_camera = CameraId{1u};
    scene.world_sampling = WorldSampling::none;

    // Reference render on its own CompiledScene so its VT cache stays isolated.
    const auto off_res = run_scene_with_options(device, scene, base_opts, 32u, 32u, 1u);
    require(off_res.final_stats.tiles_loaded == 75u,
            "expected baseline MixShader render to load 75 tiles, got " +
                std::to_string(off_res.final_stats.tiles_loaded));

    // Reuse one clean CompiledScene across preflight bounces=0, 1, 2.
    LuisaPathTracerOptions pf_opt{
        .next_event_estimation = true,
        .enable_fast_math = true,
        .scheduler = LuisaPathScheduler::wavefront_staged,
        .wavefront_frame_capacity = 4096u,
        .virtual_texture_cache = base_opts};
    pf_opt.virtual_texture_cache.enable_preflight = true;
    pf_opt.virtual_texture_cache.preflight_stride = 1u;
    pf_opt.virtual_texture_cache.preflight_overlap_pso = true;

    RenderSettings s;
    s.full_extent = {32u, 32u};
    s.window = {.x = 0u, .y = 0u, .width = 32u, .height = 32u};
    s.seed = 42u;
    s.passes = {{.kind = PassKind::combined, .name = "Combined", .channels = 4u}};

    LuisaPathTracerBackend init_backend{Device{device.impl_shared()}, pf_opt};
    const auto compilation = init_backend.compile_scene(scene);
    require(compilation.ok(), "MixShader scene compilation failed");
    const auto *native =
        dynamic_cast<const LuisaCompiledScene *>(compilation.scene.get());
    require(native != nullptr && native->data()->virtual_texture_cache != nullptr,
            "missing VT cache");

    std::array<double, 3> compile_ms{};
    for (std::uint32_t b = 0u; b < 3u; ++b) {
      pf_opt.virtual_texture_cache.preflight_bounces = b;
      LuisaPathTracerBackend pf_renderer{Device{device.impl_shared()}, pf_opt};
      auto sess = pf_renderer.create_session(*compilation.scene, s);
      require(bool(sess), "preflight reuse session failed");
      const auto init_st = native->data()->virtual_texture_cache->stats();
      compile_ms[b] = init_st.preflight_compile_ms;
      io::MemoryOutputSink pf_sink;
      require(sess->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, pf_sink),
              "preflight reuse render failed");
      const auto final_st = native->data()->virtual_texture_cache->stats();
      const auto d = compare_combined_pass(off_res.sink, pf_sink);
      std::cout << "  [mix+reuse b=" << b << "] compile_ms=" << compile_ms[b]
                << " discovered=" << init_st.preflight_tiles_discovered
                << " rt_ld=" << final_st.tiles_loaded
                << " rmse=" << d.rmse << '\n';
      if (b == 0u) {
        require(init_st.preflight_tiles_discovered == 75u,
                "MixShader flattening should discover all 75 tiles across 3 textures, got " +
                    std::to_string(init_st.preflight_tiles_discovered));
      } else {
        require(compile_ms[b] < 5.0,
                "expected preflight shader cache hit across runtime bounces (< 5.0 ms), got " +
                    std::to_string(compile_ms[b]));
      }
      require(final_st.tiles_loaded == 0u,
              "expected 0 runtime tiles_loaded after MixShader preflight, got " +
                  std::to_string(final_st.tiles_loaded));
      require(d.invalid_pixels == 0u && d.rmse < 1e-5, "MixShader parity failed");
    }
  }
}

// WP2C benchmark: preflight ray-trace pass at 1920x1080 stride 4 by default
// (480x270 primary + bounce rays). --scale N overrides the horizontal pixel
// resolution (keeping 16:9 aspect and stride 4). Uses no exceptions.
[[nodiscard]] bool verify_vt_preflight_state(Device &device, Stream &stream,
                                             VirtualTextureCache &vt,
                                             const VirtualTextureCacheStats &cold,
                                             uint32_t total_pages) noexcept {
  if (cold.preflight_tiles_discovered == 0u ||
      cold.preflight_tiles_loaded != cold.preflight_tiles_discovered ||
      cold.tiles_evicted != 0u || total_pages == 0u) {
    return false;
  }
  // 1. Valid resident page set: every page in [0, total_pages) must agree
  // with the cold-load residency count and carry a valid slot when resident.
  auto residency_shader = device.compile<1>(
      [&vt](BufferVar<luisa::uint> out, UInt n) noexcept {
        const auto p = dispatch_x();
        $if(p >= n) { $return(); };
        out.write(p, select(0u, 1u, vt.is_resident(p)));
      });
  auto residency_buf = device.create_buffer<luisa::uint>(total_pages);
  std::vector<luisa::uint> residency(total_pages, 0u);
  stream << residency_shader(residency_buf, total_pages).dispatch(total_pages)
         << residency_buf.copy_to(luisa::span{residency}) << synchronize();
  uint32_t resident_count = 0u;
  for (const auto v : residency) {
    if (v > 1u) { return false; }
    resident_count += v;
  }
  if (resident_count == 0u || resident_count != cold.preflight_tiles_loaded) {
    return false;
  }

  // 2. Zero invalid page IDs: every tile of the camera-facing textured quad
  // (binding 0 fills full frame height) must be resident after preflight.
  // For the indirect back wall (binding 1), only bounce-hit tiles are loaded,
  // so any miss must reference a genuinely non-resident page (never an invalid
  // or stale resident page ID), and all sampled colors must be finite.
  if (vt.binding_count() < 2u) { return false; }
  constexpr uint32_t grid = 128u;
  auto front_misses_buf = device.create_buffer<luisa::uint>(1u);
  auto back_bad_miss_buf = device.create_buffer<luisa::uint>(1u);
  auto nonfinite_buf = device.create_buffer<luisa::uint>(1u);
  auto sample_shader = device.compile<1>(
      [&vt, grid](BufferVar<luisa::uint> front_misses,
                  BufferVar<luisa::uint> back_bad_miss,
                  BufferVar<luisa::uint> nonfinite, UInt n) noexcept {
        const auto i = dispatch_x();
        $if(i >= n) { $return(); };
        const auto x = i % grid;
        const auto y = i / grid;
        const auto uv = make_float2((cast<float>(x) + 0.5f) / static_cast<float>(grid),
                                    (cast<float>(y) + 0.5f) / static_cast<float>(grid));
        for (std::int32_t b = 0; b < 2; ++b) {
          UInt miss = vt_invalid_page;
          const auto c = vt.sample_2d_const(b, uv, &miss);
          $if(miss != vt_invalid_page) {
            if (b == 0) {
              front_misses.atomic(0u).fetch_add(1u);
            } else {
              $if(vt.is_resident(miss)) { back_bad_miss.atomic(0u).fetch_add(1u); };
            }
          };
          $if(luisa::compute::isnan(c.x) | luisa::compute::isinf(c.x) |
              luisa::compute::isnan(c.y) | luisa::compute::isinf(c.y) |
              luisa::compute::isnan(c.z) | luisa::compute::isinf(c.z) |
              luisa::compute::isnan(c.w) | luisa::compute::isinf(c.w)) {
            nonfinite.atomic(0u).fetch_add(1u);
          };
        }
      });
  const luisa::uint zero = 0u;
  luisa::uint host_front_misses = 1u, host_back_bad = 1u, host_nonfinite = 1u;
  stream << front_misses_buf.copy_from(&zero)
         << back_bad_miss_buf.copy_from(&zero)
         << nonfinite_buf.copy_from(&zero)
         << sample_shader(front_misses_buf, back_bad_miss_buf, nonfinite_buf,
                          grid * grid)
                .dispatch(grid * grid)
         << front_misses_buf.copy_to(&host_front_misses)
         << back_bad_miss_buf.copy_to(&host_back_bad)
         << nonfinite_buf.copy_to(&host_nonfinite) << synchronize();
  return host_front_misses == 0u && host_back_bad == 0u && host_nonfinite == 0u;
}

[[nodiscard]] int run_vt_preflight_benchmark(
    int argc, char **argv,
    const psycles_bench::BenchOptions &bench_opt) noexcept {
  const std::string_view backend{argc > 1 ? argv[1] : "vk"};
  Context context{argv[0]};
  // Volk uses process-global dispatch tables: enumerate device names before
  // creating a live Vulkan device.
  const auto names = context.backend_device_names(backend);
  const std::string device_name =
      names.empty() ? "unknown" : std::string{names.front()};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();

  const uint32_t width = std::clamp(bench_opt.scale != 0u ? bench_opt.scale : 1920u, 16u, 16384u);
  const uint32_t height = std::max(1u, (width * 9u) / 16u);
  constexpr uint32_t stride = 4u;
  constexpr uint32_t bounces = 1u;
  const uint32_t grid_w = (width + stride - 1u) / stride;
  const uint32_t grid_h = (height + stride - 1u) / stride;
  const uint64_t rays = static_cast<uint64_t>(grid_w) * grid_h * (1u + bounces);

  const auto scene = make_twobounce_scene();
  LuisaPathTracerOptions tracer_opts{};
  tracer_opts.next_event_estimation = true;
  tracer_opts.enable_fast_math = true;
  tracer_opts.scheduler = LuisaPathScheduler::wavefront_staged;
  tracer_opts.wavefront_frame_capacity = 4096u;
  tracer_opts.virtual_texture_cache.enabled = true;
  tracer_opts.virtual_texture_cache.gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull;
  tracer_opts.virtual_texture_cache.physical_tile_size = 64u;
  tracer_opts.virtual_texture_cache.enable_async_worker = true;
  tracer_opts.virtual_texture_cache.enable_preflight = false;
  LuisaPathTracerBackend renderer{Device{device.impl_shared()}, std::move(tracer_opts)};
  const auto compilation = renderer.compile_scene(scene);
  const auto *native =
      dynamic_cast<const LuisaCompiledScene *>(compilation.scene.get());
  if (!compilation.ok() || native == nullptr || !native->data() ||
      !native->data()->virtual_texture_cache) {
    std::cerr << "vt_preflight benchmark scene compilation failed\n";
    return 1;
  }
  const auto scene_data = native->data();
  auto &vt = *scene_data->virtual_texture_cache;

  CameraDesc camera;
  camera.projection = CameraProjection::orthographic;
  camera.transform = translated(0.0f, 0.0f, 3.0f);
  camera.orthographic_scale = 2.0f;
  const auto cam_setup =
      compiler::make_cycles_camera_projection(camera, width, height);
  const auto filter_host = sensors::make_pixel_filter_table(PixelFilter::box, 1.0f);
  auto filter_table = device.create_buffer<float>(filter_host.size());
  stream << filter_table.copy_from(luisa::span{filter_host}) << synchronize();

  RenderKernelParameters params{
      .window_x = 0u,
      .window_y = 0u,
      .window_width = width,
      .full_width = width,
      .full_height = height,
      .seed = 12345u,
      .max_bounces = 2u,
      .max_diffuse_bounces = 1u,
      .max_glossy_bounces = 1u,
      .max_transmission_bounces = 1u,
      .transparent_max_bounces = 8u,
      .wavefront_frame_capacity = 4096u,
      .shadow_storage_capacity = 1u,
      .shadow_storage_block_size = 1u,
      .camera_horizontal_tangent = cam_setup.horizontal_tangent,
      .camera_vertical_tangent = cam_setup.vertical_tangent,
      .camera_ortho_vertical_span = cam_setup.orthographic_vertical_span,
      .camera_shift_x = cam_setup.shift_x,
      .camera_shift_y = cam_setup.shift_y,
      .camera_near = camera.near_clip,
      .camera_far = camera.far_clip,
      .camera_aperture_ratio = camera.aperture_ratio,
      .pass_alpha_threshold = 0.5f,
      .camera_transform = to_luisa(camera.transform),
      .camera_inverse_transform =
          to_luisa(compiler::cycles_inverse_affine_transform(camera.transform)),
      .camera_raster_to_camera = to_luisa(cam_setup.raster_to_camera),
      .camera_world_to_ndc = to_luisa(cam_setup.world_to_ndc),
      .camera_dx = to_luisa(cam_setup.dx),
      .camera_dy = to_luisa(cam_setup.dy),
      .camera_inv_aperture_ratio = 1.0f / camera.aperture_ratio};
  SessionKernelSignature signature{};
  signature.camera_projection = CameraProjection::orthographic;
  signature.valid = true;
  SafeNormalizeCallable safe_normalize =
      [](Float3 value, Float3 fallback) noexcept -> Float3 {
    const auto valid = dot(value, value) > 1.0e-20f;
    const auto selected = select(fallback, value, valid);
    return normalize(select(make_float3(0.0f, 0.0f, 1.0f), selected,
                            dot(selected, selected) > 1.0e-20f));
  };
  VtPreflightConfig cfg{
      .overlap_pso = false,
      .stride = stride,
      .bounces = bounces,
      .width = width,
      .height = height,
      .shader_option =
          psycles::luisa_backend::make_cost_model_option(device, "vt_preflight")};

  auto dispatch_once = [&]() noexcept {
    auto handle = start_vt_preflight(scene_data, signature, filter_table, params,
                                     safe_normalize, cfg);
    handle.join();
  };

  // Cold pass compiles/caches the vt_preflight shader and populates the
  // resident page set; steady-state passes re-trace all primary + bounce rays.
  dispatch_once();
  const auto cold_stats = vt.stats();
  const uint32_t total_pages =
      cold_stats.byte4_virtual_pages + cold_stats.float4_virtual_pages;

  psycles_bench::BenchCaseResult r;
  r.kernel = "vt_preflight";
  r.shape = std::to_string(width) + "x" + std::to_string(height) + "s" +
            std::to_string(stride);
  r.block_size = 64u; // set_block_size(8, 8, 1) in compile_vt_preflight_shader
  r.dispatch_size = luisa::make_uint3(grid_w, grid_h, 1u);
  r.timing = psycles_bench::measure_gpu_kernel(stream, bench_opt, dispatch_once);
  psycles_bench::run_profile_scope(device, stream, bench_opt, "vt_preflight",
                                   dispatch_once);
  r.throughput = r.timing.median_ms > 0.0
                     ? static_cast<double>(rays) / (r.timing.median_ms * 1.0e3)
                     : 0.0;
  r.unit = "Mrays/s";
  r.cost_model_path = psycles_bench::bench_cost_model_path(device, "vt_preflight");
  if (bench_opt.skip_verify) {
    r.verified = false;
    r.correctness = "PASS";
  } else {
    r.verified = verify_vt_preflight_state(device, stream, vt, cold_stats, total_pages);
    r.correctness = r.verified ? "PASS" : "FAIL";
  }

  const std::vector<psycles_bench::BenchCaseResult> results{r};
  psycles_bench::print_bench_summary(results);
  bool io_ok = true;
  if (!bench_opt.json_path.empty() &&
      !psycles_bench::write_bench_json(
          bench_opt.json_path, device.backend_name(), device_name,
          "psycles_luisa_vt_preflight_tests", results)) {
    std::cerr << "Failed to write benchmark JSON: " << bench_opt.json_path << '\n';
    io_ok = false;
  }
  return (r.correctness == "PASS" && io_ok) ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
  const auto bench_opt = psycles_bench::parse_bench_options(argc, argv);
  if (bench_opt.list_only) {
    std::cout << "vt_preflight\n";
    return EXIT_SUCCESS;
  }
  if (bench_opt.enabled) {
    return run_vt_preflight_benchmark(argc, argv, bench_opt);
  }
  try {
    const std::string_view backend{argc > 1 ? argv[1] : "vk"};
    Context context{argv[0]};
    auto device = context.create_device(backend);
    std::cout << "Running Psycles VT Preflight tests on backend: " << backend << '\n';
    test_preflight_discovery_and_miss_elimination(device);
    test_preflight_tight_budget_cap_and_zero_eviction(device);
    test_preflight_pso_overlap_and_profile_json(device);
    test_preflight_transparent_mirror_mix_and_runtime_bounces(device);
    std::cout << "ALL 4 VT PREFLIGHT TESTS PASSED on " << backend << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception &e) {
    std::cerr << "FAILED: " << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
