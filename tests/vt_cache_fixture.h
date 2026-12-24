#pragma once

#include "../src/render/shaders/context/scene_image.h"
#include "../src/render/shaders/context/texture_sampling.h"
#include "../src/render/world/image_decode.h"
#include "../src/render/world/compiled_scene.h"
#include "../src/render/schedule/memory/vt/cache.h"
#include "../src/render/schedule/memory/vt/clear_dispatch.h"
#include "../src/render/schedule/memory/vram_residency_planner.h"
#include "../src/render/schedule/memory/vt/demand.h"
#include "../src/render/schedule/memory/vt/victim_selection.h"
#include "../src/render/schedule/memory/vt/cache_prepack.h"
#include "bench_virtual_texture_cache_support.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/render/sensors/projection.h>
#include <psycles/scene/scene.h>
#include <psycles/core/parallel.h>
#include <psycles/io/image.h>
#include <psycles/render/schedule/renderer.h>

#if __has_include(<luisa/runtime/dstorage.h>)
#include <luisa/runtime/dstorage.h>
#else
#include <luisa/backends/ext/dstorage_ext.hpp>
#endif

#if defined(PSYCLES_WITH_OPENIMAGEIO)
#include <OpenImageIO/filesystem.h>
#include <OpenImageIO/imageio.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/dsl/sugar.h>
#include <luisa/dsl/syntax.h>
#include <luisa/runtime/bindless_array.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/image.h>
#include <luisa/runtime/stream.h>

#ifdef PSYCLES_HAS_PTEX
#include <Ptexture.h>
#endif

namespace psycles::test_support::vt_cache {

using namespace psycles;
using namespace psycles::scene;
using namespace psycles::compiler;
using namespace psycles::render;
using namespace psycles::render::detail;
using namespace luisa::compute;

[[nodiscard]] inline bool supports_dstorage_upload(Device &device) noexcept {
#if __has_include(<luisa/runtime/dstorage.h>)
  return device.query_dstorage_capabilities().supports_upload;
#else
  return device.extension<DStorageExt>() != nullptr;
#endif
}

inline void require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error{std::string{message}};
  }
}

[[nodiscard]] inline Mat4f translated(float x, float y, float z) noexcept {
  Mat4f m{};
  m.elements[12u] = x;
  m.elements[13u] = y;
  m.elements[14u] = z;
  return m;
}

[[nodiscard]] inline Mat4f rotated_y_translated(float radians, float x, float y,
                                         float z) noexcept {
  const float c = std::cos(radians);
  const float s = std::sin(radians);
  Mat4f m{};
  // Column-major: col0 = (c, 0, -s, 0), col1 = (0, 1, 0, 0), col2 = (s, 0, c, 0).
  // Note local -Z maps to (-s, 0, -c).
  m.elements[0u] = c;
  m.elements[1u] = 0.0f;
  m.elements[2u] = -s;
  m.elements[8u] = s;
  m.elements[9u] = 0.0f;
  m.elements[10u] = c;
  m.elements[12u] = x;
  m.elements[13u] = y;
  m.elements[14u] = z;
  return m;
}

[[nodiscard]] inline std::vector<std::uint8_t>
encode_png_rgba8(std::uint32_t width, std::uint32_t height,
                 const std::vector<std::uint8_t> &rgba8) {
  require(rgba8.size() == static_cast<std::size_t>(width) * height * 4u,
          "RGBA8 buffer size mismatch");
#if defined(PSYCLES_WITH_OPENIMAGEIO)
  std::vector<unsigned char> encoded_u8;
  OIIO::Filesystem::IOVecOutput mem_io{encoded_u8};
  OIIO::ImageSpec spec{static_cast<int>(width), static_cast<int>(height), 4,
                       OIIO::TypeDesc::UINT8};
  if (auto out = OIIO::ImageOutput::create("vt_test.png", &mem_io);
      out && out->supports("ioproxy")) {
    require(out->open("vt_test.png", spec), "OIIO open PNG mem failed");
    require(out->write_image(OIIO::TypeDesc::UINT8, rgba8.data()),
            "OIIO write PNG mem failed");
    require(out->close(), "OIIO close PNG mem failed");
    return std::vector<std::uint8_t>(encoded_u8.begin(), encoded_u8.end());
  }
  const auto temp_path =
      std::filesystem::temp_directory_path() /
      ("psycles_vt_tmp_" +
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

[[nodiscard]] inline std::vector<std::uint8_t>
encode_exr_rgba32f(std::uint32_t width, std::uint32_t height,
                   const std::vector<float> &rgba32f) {
  require(rgba32f.size() == static_cast<std::size_t>(width) * height * 4u,
          "RGBA32F buffer size mismatch");
#if defined(PSYCLES_WITH_OPENIMAGEIO)
  std::vector<unsigned char> encoded_u8;
  OIIO::Filesystem::IOVecOutput mem_io{encoded_u8};
  OIIO::ImageSpec spec{static_cast<int>(width), static_cast<int>(height), 4,
                       OIIO::TypeDesc::FLOAT};
  if (auto out = OIIO::ImageOutput::create("vt_test.exr", &mem_io);
      out && out->supports("ioproxy")) {
    require(out->open("vt_test.exr", spec), "OIIO open EXR mem failed");
    require(out->write_image(OIIO::TypeDesc::FLOAT, rgba32f.data()),
            "OIIO write EXR mem failed");
    require(out->close(), "OIIO close EXR mem failed");
    return std::vector<std::uint8_t>(encoded_u8.begin(), encoded_u8.end());
  }
  const auto temp_path =
      std::filesystem::temp_directory_path() /
      ("psycles_vt_tmp_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()) +
       ".exr");
  {
    auto out = OIIO::ImageOutput::create(temp_path.string());
    require(bool(out), "OIIO create temp EXR failed");
    require(out->open(temp_path.string(), spec), "OIIO open temp EXR failed");
    require(out->write_image(OIIO::TypeDesc::FLOAT, rgba32f.data()),
            "OIIO write temp EXR failed");
    require(out->close(), "OIIO close temp EXR failed");
  }
  std::ifstream ifs{temp_path, std::ios::binary};
  std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(ifs),
                                  std::istreambuf_iterator<char>()};
  std::error_code ec;
  std::filesystem::remove(temp_path, ec);
  require(!bytes.empty(), "empty EXR file readback");
  return bytes;
#else
  std::ostringstream hdr;
  hdr << "PF\n" << width << ' ' << height << "\n-1.0\n";
  const auto header = hdr.str();
  std::vector<std::uint8_t> bytes(header.begin(), header.end());
  for (std::uint32_t row = height; row > 0u; --row) {
    const std::size_t y = row - 1u;
    for (std::uint32_t x = 0u; x < width; ++x) {
      const float *px = &rgba32f[(y * width + x) * 4u];
      const std::uint8_t *raw = reinterpret_cast<const std::uint8_t *>(px);
      bytes.insert(bytes.end(), raw, raw + 3u * sizeof(float));
    }
  }
  return bytes;
#endif
}

[[nodiscard]] inline TriangleMeshDesc make_quad_mesh(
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

[[nodiscard]] inline NodeId add_uv_image_node(
    ShaderGraph &graph, ImageId image_id,
    std::string_view interpolation = "Linear",
    std::string_view extension = "REPEAT",
    std::string_view color_space = "Non-Color") {
  const auto tc = graph.add_node(node_type::texture_coordinate, "TexCoord");
  const auto p2v = graph.add_node(node_type::point_to_vector, "UvToVec");
  const auto tex = graph.add_node(node_type::image_texture, "Image");
  require(
      graph.set_property(tex, "Image",
                         SocketValue::unsigned_integer(image_id.value)) &&
          graph.set_property(tex, "Interpolation",
                             SocketValue::string(std::string{interpolation})) &&
          graph.set_property(tex, "Extension",
                             SocketValue::string(std::string{extension})) &&
          graph.set_property(tex, "Projection", SocketValue::string("FLAT")) &&
          graph.set_property(tex, "ProjectionBlend",
                             SocketValue::floating(0.0f)) &&
          graph.set_property(tex, "ColorSpace",
                             SocketValue::string(std::string{color_space})) &&
          graph.set_property(tex, "UnassociateAlpha",
                             SocketValue::boolean(false)) &&
          graph.connect({tc, "UV"}, p2v, "Point") &&
          graph.connect({p2v, "Vector"}, tex, "Vector"),
      "failed to configure image texture node");
  return tex;
}

[[nodiscard]] inline ShaderGraph make_textured_world_shader(ImageId image_id) {
  ShaderGraph g;
  const auto tc = g.add_node(node_type::texture_coordinate, "WorldTC");
  const auto p2v = g.add_node(node_type::point_to_vector, "GenToVec");
  const auto env = g.add_node(node_type::environment_texture, "EnvTex");
  const auto bg = g.add_node(node_type::background, "Bg");
  require(g.set_property(env, "Image", SocketValue::unsigned_integer(image_id.value)) &&
              g.set_property(env, "Interpolation", SocketValue::string("Linear")) &&
              g.set_property(env, "Projection",
                             SocketValue::string("EQUIRECTANGULAR")) &&
              g.set_property(env, "ColorSpace", SocketValue::string("Non-Color")) &&
              g.connect({tc, "Generated"}, p2v, "Point") &&
              g.connect({p2v, "Vector"}, env, "Vector") &&
              g.connect({env, "Color"}, bg, "Color") &&
              g.set_input(bg, "Strength", SocketValue::floating(0.8f)),
          "failed to build textured world shader");
  g.set_root(ShaderDomain::surface, OutputRef{bg, "Closure"});
  return g;
}

[[nodiscard]] inline ShaderGraph make_textured_emission_shader(
    ImageId image_id, float strength = 1.0f,
    std::string_view interpolation = "Linear") {
  ShaderGraph graph;
  const auto tex = add_uv_image_node(graph, image_id, interpolation);
  const auto em = graph.add_node(node_type::emission, "Emission");
  require(graph.connect({tex, "Color"}, em, "Color") &&
              graph.set_input(em, "Strength", SocketValue::floating(strength)),
          "failed to connect textured emission shader");
  graph.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
  return graph;
}

struct SampleQuery {
  luisa::float2 uv;
  std::uint32_t binding_id{};
  std::uint32_t pad{};
};

struct TempDirGuard {
  std::filesystem::path dir;
  explicit TempDirGuard(std::filesystem::path d) : dir{std::move(d)} {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

struct ImageDiffMetrics {
  double rmse{};
  double max_abs{};
  std::size_t invalid_pixels{};
};

[[nodiscard]] inline ImageDiffMetrics compare_combined_pass(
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

[[nodiscard]] inline io::MemoryOutputSink render_test_scene(
    Device &device, const SceneSnapshot &scene, LuisaPathScheduler scheduler,
    const LuisaVirtualTextureCacheOptions &vt_options,
    std::uint32_t width, std::uint32_t height, std::uint32_t spp,
    VirtualTextureCacheStats *out_stats = nullptr,
    bool *out_eager_fallback = nullptr,
    io::MemoryOutputSink *out_warm_sink = nullptr,
    VirtualTextureCacheStats *out_warm_stats = nullptr) {
  LuisaPathTracerBackend renderer{
      Device{device.impl_shared()},
      {.next_event_estimation = true,
       .enable_fast_math = true,
       .scheduler = scheduler,
       .wavefront_frame_capacity = 4096u,
       .virtual_texture_cache = vt_options}};
  const auto compilation = renderer.compile_scene(scene);
  for (const auto &d : compilation.diagnostics) {
    std::cerr << "compile diagnostic: " << d.message << '\n';
  }
  require(compilation.ok(), "scene compilation failed");

  RenderSettings settings;
  settings.full_extent = {width, height};
  settings.window = {.x = 0u, .y = 0u, .width = width, .height = height};
  settings.seed = 12345u;
  settings.integrator.max_bounces = 4u;
  settings.integrator.diffuse_bounces = 2u;
  settings.integrator.glossy_bounces = 2u;
  settings.integrator.transparent_max_bounces = 8u;
  settings.passes = {{.kind = PassKind::combined, .name = "Combined", .channels = 4u}};

  auto session = renderer.create_session(*compilation.scene, settings);
  require(bool(session), "failed to create render session");
  io::MemoryOutputSink sink;
  require(session->render_samples(
              {.first = 0u, .count = spp, .offset = 0u, .total = spp}, sink),
          "render_samples failed");

  const auto *native =
      dynamic_cast<const LuisaCompiledScene *>(compilation.scene.get());
  require(native != nullptr, "missing LuisaCompiledScene");
  if (native->data()->virtual_texture_cache) {
    if (out_stats != nullptr) {
      *out_stats = native->data()->virtual_texture_cache->stats();
    }
    if (out_eager_fallback != nullptr) {
      *out_eager_fallback =
          native->data()->virtual_texture_cache->eager_fallback_active();
    }
  }
  if (out_warm_sink != nullptr) {
    auto session2 = renderer.create_session(*compilation.scene, settings);
    require(bool(session2), "failed to create warm render session");
    io::MemoryOutputSink warm_sink;
    require(session2->render_samples(
                {.first = 0u, .count = spp, .offset = 0u, .total = spp}, warm_sink),
            "warm render_samples failed");
    *out_warm_sink = std::move(warm_sink);
    if (out_warm_stats != nullptr && native->data()->virtual_texture_cache) {
      *out_warm_stats = native->data()->virtual_texture_cache->stats();
    }
  }
  return sink;
}


void test_prepacked_pages_byte_for_byte();
void run_disk_layout_microbench(std::string_view out_json_path);
void test_dstorage_integration(Device &device);
void test_path_only_2d_disk_streaming(Device &device);

#ifdef PSYCLES_HAS_PTEX
void test_deferred_ptex_hints(Device &device, const std::filesystem::path &path);
void test_ptex_native_parity_and_eviction(Device &device);
void test_analytic_ptex_lod_and_resolution_doubling(Device &device);
void test_vt_forced_miss_parity_and_fatal_errors(Device &device, Stream &stream);
#endif

} // namespace psycles::test_support::vt_cache
