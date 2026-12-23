#include "cycles_svm_scene_image.h"
#include "cycles_texture_sampling.h"
#include "path_tracer_image_decode.h"
#include "path_tracer_internal.h"
#include "virtual_texture_cache.h"
#include "detail/vt_clear_dispatch.h"
#include "detail/vram_residency_planner.h"
#include "detail/vt_demand.h"
#include "detail/vt_victim_selection.h"
#include "virtual_texture_cache_prepack.h"
#include "bench_virtual_texture_cache_support.h"

#include <psycles/compiler/core_nodes.h>
#include <psycles/compiler/cycles_camera.h>
#include <psycles/contract/scene.h>
#include <psycles/core/parallel.h>
#include <psycles/io/image.h>
#include <psycles/luisa/path_tracer.h>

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

namespace {

using namespace psycles;
using namespace psycles::contract;
using namespace psycles::compiler;
using namespace psycles::luisa_backend;
using namespace psycles::luisa_backend::detail;
using namespace luisa::compute;

[[nodiscard]] bool supports_dstorage_upload(Device &device) noexcept {
#if __has_include(<luisa/runtime/dstorage.h>)
  return device.query_dstorage_capabilities().supports_upload;
#else
  return device.extension<DStorageExt>() != nullptr;
#endif
}

void require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error{std::string{message}};
  }
}

void test_victim_selection() {
  // Crossing the guaranteed admission floor requires priorities, even by
  // one record. Secondary demand also needs partner hints from other pools.
  static_assert(!vt_sync_needs_source_hints(true, 120u, false, false, 20u, 0u));
  static_assert(vt_sync_needs_source_hints(true, 120u, false, false, 21u, 0u));
  static_assert(!vt_sync_needs_source_hints(true, 120u, true, false, 30u, 0u));
  static_assert(vt_sync_needs_source_hints(true, 120u, true, false, 31u, 0u));
  static_assert(!vt_sync_needs_source_hints(true, 120u, true, true, 99u, 0u));
  static_assert(vt_sync_needs_source_hints(true, 1u, true, false, 0u, 1u));
  static_assert(!vt_sync_needs_source_hints(false, 1u, false, false, 4u, 17u));
  static_assert(vt_rank_workers(131071u, 8u, nullptr) == 1u);
  static_assert(vt_rank_workers(131072u, 8u, nullptr) == 2u);
  static_assert(vt_rank_workers(524288u, 3u, nullptr) == 3u);
  static_assert(vt_rank_workers(524288u, 16u, nullptr) == 4u);
  static_assert(vt_rank_workers(524288u, 16u, "0") == 1u);
  using Slot = VtVictimSelection::Slot;
  using Key = std::array<std::uint64_t, 6>;
  // Independent full sort. Vary the final budget after collecting candidates
  // and reuse scratch across empty, cold, protected and auxiliary batches.
  auto key = [](const Slot &v) -> Key {
    switch (v.tier) {
    case 0u: return {0u, v.slot};
    case 1u: return {1u, v.last_hit_wf, v.hotness, v.initial_demand, v.slot};
    case 2u: return {2u, v.hotness, v.last_hit_wf, v.load_seq, v.initial_demand, v.slot};
    case 3u: return {3u, v.load_seq, v.hotness, v.initial_demand, v.slot};
    default: return {4u, v.load_seq, v.slot};
    }
  };
  std::uint32_t state = 1729u;
  auto rnd = [&](std::uint32_t n) {
    state = state * 1664525u + 1013904223u;
    return (state >> 8u) % n;
  };
  VtVictimSelection selection;
  std::array<VtVictimSelection, 4> parts;
  std::vector<std::uint32_t> chosen, merged, expected;
  std::vector<Slot> candidates;
  std::vector<Slot *> hot;
  for (auto batch = 0u; batch < 2048u; ++batch) {
    const bool aux = rnd(2u) != 0u;
    const auto cap = 1u + rnd(127u);
    const auto upper = 1u + rnd(cap);
    const auto budget = rnd(upper + 1u);
    candidates.clear();
    hot.clear();
    selection.begin_batch(upper);
    std::uint32_t safe = 0u;
    for (auto i = 0u; i < cap; ++i) {
      if (rnd(7u) == 0u) { continue; } // Ineligible slots never enter selection.
      Slot v{};
      v.slot = i;
      v.tier = static_cast<std::uint8_t>(rnd(5u));
      v.hotness = rnd(16u);
      v.initial_demand = rnd(7u);
      v.last_hit_wf = rnd(6u);
      v.load_seq = rnd(8u);
      safe += v.tier <= 1u;
      candidates.push_back(v);
      selection.add(v);
    }
    require(selection.count() == candidates.size() && selection.safe_count() == safe,
            "VT safe or total victim count");
    auto promote = [aux](auto slot) { return !aux && slot % 3u == 1u; };
    selection.choose(chosen, budget, cap, 5u, aux, promote);
    for (auto &part : parts) { part.begin_range(upper, cap, 5u); }
    for (const auto &slot : candidates) { parts[slot.slot * parts.size() / cap].add<true>(slot); }
    for (std::size_t i = 1u; i < parts.size(); ++i) { parts[0].append_range(parts[i]); }
    require(parts[0].safe_count() == safe && parts[0].count() == candidates.size(),
            "VT parallel classification changed the admission budget");
    parts[0].choose(merged, budget, cap, 5u, aux, promote);
    if (!aux) {
      for (auto &v : candidates) {
        if (v.tier >= 2u && v.hotness >= 3u && v.last_hit_wf >= 3u) { hot.push_back(&v); }
      }
      auto hot_key = [](const Slot *v) -> Key {
        return {v->hotness, v->last_hit_wf, v->initial_demand, v->load_seq, v->slot};
      };
      std::sort(hot.begin(), hot.end(), [&](auto a, auto b) { return hot_key(a) > hot_key(b); });
      for (auto i = 0u; i < hot.size() && i < cap / 4u; ++i) { hot[i]->tier = 4u; }
    }
    for (auto &v : candidates) {
      if (v.tier == 3u && promote(v.slot)) { v.tier = 4u; }
    }
    std::sort(candidates.begin(), candidates.end(),
              [&](const Slot &a, const Slot &b) { return key(a) < key(b); });
    expected.clear();
    for (auto i = 0u; i < candidates.size() && i < budget; ++i) { expected.push_back(candidates[i].slot); }
    std::sort(chosen.begin(), chosen.end());
    std::sort(expected.begin(), expected.end());
    std::sort(merged.begin(), merged.end());
    require(chosen == expected && merged == expected, "VT admission selected different victims");
  }

  // Spill in any range, including after earlier ranges used compact keys.
  // Large capacity does not require physically allocating the entire pool.
  constexpr auto largest = std::numeric_limits<std::uint64_t>::max();
  for (auto wave : std::array<std::uint64_t, 4>{0u, 1023u, 1ull << 31u, largest}) {
    for (auto spill = 0u; spill < 5u; ++spill) {
      const auto cap = spill == 4u ? UINT32_MAX : 13u;
      for (auto &part : parts) { part.begin_range(12u, cap, wave); }
      selection.begin_batch(12u);
      for (std::uint32_t i = 0; i < 12u; ++i) {
        const auto r = i / 3u;
        const auto slot = i == 11u ? cap - 1u : i;
        Slot v{slot, 1u, i % 2u ? 32u : 0u, i % 5u, wave, largest - i};
        if (r == spill && i % 3u == 1u) {
          if (spill == 1u) { v.hotness = 64u; }
          else if (spill == 2u) { v.last_hit_wf = largest; }
          else { v.initial_demand = UINT32_MAX; }
        }
        selection.add(v);
        parts[r].add<true>(v);
      }
      for (std::size_t i = 1; i < parts.size(); ++i) { parts[0].append_range(parts[i]); }
      for (auto n = 1u; n <= 12u; ++n) {
        const auto never = [](auto) { return false; };
        selection.choose(chosen, n, cap, wave, true, never);
        parts[0].choose(merged, n, cap, wave, true, never);
        std::sort(chosen.begin(), chosen.end());
        std::sort(merged.begin(), merged.end());
        require(chosen == merged, "VT compact keys lost bits or changed a cold victim on spill");
      }
    }
  }
}

void test_auxiliary_demand_pairs() {
  require(vt_aux_pair_words(2u, "1") == 0u && vt_aux_pair_words(3u, "1") == 3u &&
              vt_aux_pair_words(4096u, "0") == 0u &&
              vt_aux_pair_words(4096u, "1") == 129u,
          "Auxiliary demand scratch must fit the original allocation");
  constexpr auto large = 1u << 20u;
  require(vt_aux_pair_words(large - 1u, nullptr) == 0u &&
              vt_aux_pair_words(large, nullptr) == 32769u &&
              vt_aux_pair_words(large, "auto") == vt_aux_pair_words(large, "1") &&
              vt_aux_pair_words(large, "0") == 0u &&
              vt_aux_pair_words(large, "invalid") == 0u &&
              vt_aux_pair_words(UINT32_MAX, nullptr) < UINT32_MAX / 16u,
          "Auxiliary demand automatic readback threshold or override changed");
  VtAuxPairs scratch;
  using Entry = std::pair<std::uint32_t, std::uint32_t>;
  // GPU appends can arrive in any order. Include a secondary-only miss
  // below the first counted page and stale bits beyond the image.
  constexpr std::uint32_t pages = 67u;
  std::array<std::uint32_t, pages> dense{};
  const std::array bits{0x80000009u, 0xc0000001u, 0xfffffffdu};
  const std::array packed{4u, 66u, 0x80000002u, 32u, 6u, 3u, 1u, 33u, 2u};
  const std::vector<Entry> expected{
      {3u, 1u}, {32u, 6u}, {33u, 2u}, {66u, 0x80000002u},
      {0u, 1u}, {31u, 1u}, {62u, 1u}, {63u, 1u}, {64u, 1u}};
  for (std::size_t i = 0u; i < packed[0]; ++i) {
    dense[packed[2u * i + 1u]] = packed[2u * i + 2u];
  }
  const auto check = [&](const VtAuxPairs *pairs, const auto &reference) {
    std::vector<Entry> actual;
    vt_visit_aux_demand(pages, pairs == nullptr ? dense.data() : nullptr, pairs, bits,
                        [&](auto page, auto n) { actual.emplace_back(page, n); });
    require(actual == reference, "Auxiliary miss count, ordering or secondary merge changed");
  };
  require(scratch.prepare(packed), "Exact fit in auxiliary demand scratch was rejected");
  check(&scratch, expected);
  require(!scratch.prepare(std::span{packed}.first(8u)) && scratch.entries.empty(),
          "Truncated auxiliary demand must retry using the full source");
  check(nullptr, expected);
  const std::array<std::uint32_t, 3u> empty{0u, 5u, 77u};
  require(scratch.prepare(empty), "Zero-count auxiliary demand should ignore stale payload");
  check(&scratch, std::vector<Entry>{{0u, 1u}, {3u, 1u}, {31u, 1u}, {32u, 1u},
                                     {62u, 1u}, {63u, 1u}, {64u, 1u}, {66u, 1u}});
}

void test_wavefront_demand_ids() {
  require(vt_demand_id_limit(4096u, "0") == 0u &&
              vt_demand_id_limit(4096u, "1") == 4096u &&
              vt_demand_id_limit(4096u, nullptr) < 4096u &&
              vt_demand_id_limit(4096u, nullptr) > 0u,
          "VT demand routing must retain the histogram capacity bound");
  VtDemandIds scratch;
  // Reuse scratch across the small-sort and radix paths, an empty batch,
  // high-byte IDs, repeated requests, and a partially used final bit word.
  for (const auto count : {129u, 0u, 1u, 128u, 4097u, 7u}) {
    constexpr std::uint32_t pages = 67u;
    std::vector<std::uint32_t> ids;
    std::array<std::uint32_t, pages> hist{};
    for (std::uint32_t i = 0u; i < count; ++i) {
      constexpr std::uint32_t src[] = {
          66u, 32u, 32u, 0u, ~0u, 8u, 67u, 31u, 0x80000020u, 32u};
      const auto page = src[i % std::size(src)];
      ids.push_back(page);
      if (page < pages) { ++hist[page]; }
    }
    const auto ordered = scratch.prepare(ids.data(), count);
    for (const bool secondary : {true, false}) {
      const std::array<std::uint32_t, 3> bits{0x80000002u, 3u, 0xfffffffeu};
      std::uint32_t next = 0u;
      const auto bit = [&](auto i) {
        return secondary && ((bits[i / 32u] >> (i % 32u)) & 1u) != 0u;
      };
      const auto skip_empty = [&] {
        while (next < pages && hist[next] == 0u && !bit(next)) { ++next; }
      };
      vt_visit_demand_ids(ordered, pages, {bits.data(), secondary ? bits.size() : 0u},
                          [&](auto id, auto primary, bool set) {
                            skip_empty();
                            require(next < pages && id == next && hist[next] == primary &&
                                        bit(next) == set,
                                    "VT demand count, secondary flag or order changed");
                            ++next;
                          });
      skip_empty();
      require(next == pages, "VT dropped a primary or secondary page");
    }
  }
}

[[nodiscard]] Mat4f translated(float x, float y, float z) noexcept {
  Mat4f m{};
  m.elements[12u] = x;
  m.elements[13u] = y;
  m.elements[14u] = z;
  return m;
}

[[nodiscard]] Mat4f rotated_y_translated(float radians, float x, float y,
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

[[nodiscard]] std::vector<std::uint8_t>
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

[[nodiscard]] NodeId add_uv_image_node(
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

[[nodiscard]] ShaderGraph make_textured_world_shader(ImageId image_id) {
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

[[nodiscard]] ShaderGraph make_textured_emission_shader(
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

void test_auxiliary_demand_overflow(Device &device, Stream &stream) {
  // This entry runs in its own test process. Pack at most one distinct page
  // per collection and force both forms of readback on the same allocation.
#ifdef _WIN32
  const auto error = _putenv_s("PSYCLES_VT_AUX_PAIRS", "1");
#else
  const auto error = setenv("PSYCLES_VT_AUX_PAIRS", "1", 1);
#endif
  require(error == 0, "failed to enable packed auxiliary demand");
  constexpr std::uint32_t w = 256u, h = 128u;
  std::vector<std::uint8_t> pixels(w * h * 4u, 127u);
  const auto data = encode_png_rgba8(w, h, pixels);
  const auto info = probe_scene_image_info(data, "pages.png");
  require(info.has_value(), "auxiliary page image probe failed");
  const std::vector<VtProbedSceneImage> images{
      VtProbedSceneImage{.id = ImageId{1u}, .name = "pages.png",
                         .encoded_data = data, .alpha_type = ImageAlphaType::straight,
                         .color_space = ImageColorSpace::data, .probed = *info}};
  using namespace compiler::cycles_svm;
  const std::vector<ImageBinding> handles{
      {.resource_id = 1u, .interpolation = ImageInterpolation::closest, .extension = ImageExtension::repeat}};
  std::vector<CyclesSvmImageBindingGpu> gpu_bindings{
      make_cycles_svm_image_binding(0u, handles[0].interpolation, handles[0].extension)};
  const LuisaVirtualTextureCacheOptions options{
      .enabled = true, .gpu_cache_budget_bytes = 8ull << 20u, .physical_tile_size = 64u};
  auto vt = VirtualTextureCache::create(device, stream, options, images, handles, gpu_bindings);
  const auto pages = vt->stats().byte4_virtual_pages;
  require(pages >= 5u && vt_aux_pair_words(pages, "1") == 3u,
          "unexpected capacity in auxiliary recovery test");
  auto request = device.compile<1>([&](UInt start, UInt count) noexcept {
    vt->record_aux_miss(start + dispatch_x() % count);
  });
  // Duplicate page requests from two outstanding dispatches, no secondary
  // bits. Recover the complete primary list even on overflow.
  stream << request(0u, 2u).dispatch(17u) << request(2u, 2u).dispatch(15u);
  vt->service_aux_misses(stream);
  stream << synchronize();
  require(vt->stats().tiles_loaded == 4u, "auxiliary overflow lost a page");
  stream << request(4u, 1u).dispatch(31u);
  vt->service_aux_misses(stream);
  stream << synchronize();
  require(vt->stats().tiles_loaded == 5u, "single-page demand after overflow was lost");
  vt->service_aux_misses(stream);
  stream << synchronize();
  const auto stats = vt->stats_json();
  require(vt->stats().tiles_loaded == 5u &&
              stats.find("\"aux_pair_overflows\":1,") != std::string::npos &&
              stats.find("\"aux_pair_collects\":2,") != std::string::npos &&
              stats.find("\"aux_pair_pages\":1,") != std::string::npos,
          "auxiliary retry lost counts or retained stale pairs");
  std::cout << "[PASS] VT auxiliary readback, overflow recovery, exact fit and empty batch\n";
}

// A page can occupy a different atlas slot after a cache miss. Moving it
// must not change a material's transparency threshold. Exercise both axes
// around interpolation boundaries using two distinct images with the same
// texels in the sampled footprint.
void test_transfer_views(Device &device, Stream &stream) {
  using namespace compiler::cycles_svm;
  constexpr unsigned side = 128u;
  std::vector<std::uint8_t> pixels(side * side * 4u, 255u);
  for (unsigned i = 0; i < side * side; ++i) {
    pixels[4u * i] = (i % side < side / 2u) ? 0u : 255u;
    pixels[4u * i + 1u] = 128u;
  }
  const auto bytes = encode_png_rgba8(side, side, pixels);
  const auto info = probe_scene_image_info(bytes, "filter.png");
  require(info.has_value(), "transfer test PNG probe");
  const std::vector<VtProbedSceneImage> images{
      {.id = ImageId{1u}, .name = "color.png", .encoded_data = bytes,
       .alpha_type = ImageAlphaType::channel_packed,
       .color_space = ImageColorSpace::srgb_linear_filter, .probed = *info},
      {.id = ImageId{2u}, .name = "data.png", .encoded_data = bytes,
       .alpha_type = ImageAlphaType::channel_packed,
       .color_space = ImageColorSpace::data, .probed = *info}};
  const std::vector<ImageBinding> handles{
      {.resource_id = 1u, .interpolation = ImageInterpolation::linear,
       .extension = ImageExtension::repeat},
      {.resource_id = 2u, .interpolation = ImageInterpolation::linear,
       .extension = ImageExtension::repeat}};
  for (bool compressed : {false, true}) {
    std::vector<CyclesSvmImageBindingGpu> bindings;
    for (unsigned i = 0; i != 2u; ++i) {
      bindings.push_back(make_cycles_svm_image_binding(
          i, handles[i].interpolation, handles[i].extension));
    }
    LuisaVirtualTextureCacheOptions options{
        .enabled = true, .gpu_cache_budget_bytes = 4ull << 20u, .physical_tile_size = 64u};
    options.compression_mode = compressed ? LuisaVirtualTextureCompressionMode::bc7
                                          : LuisaVirtualTextureCompressionMode::off;
    auto vt = VirtualTextureCache::create(device, stream, options, images, handles, bindings);
    auto result = device.create_buffer<luisa::float4>(1u);
    auto missing = device.create_buffer<luisa::uint>(1u);
    auto sample = device.compile<1>([&](BufferVar<luisa::float4> dst,
                                       BufferVar<luisa::uint> miss) noexcept {
      UInt ma = vt_invalid_page, mb = vt_invalid_page;
      const auto a = vt->sample_2d_const(0u, make_float2(.5f), &ma);
      const auto b = vt->sample_2d_const(1u, make_float2(.5f), &mb);
      miss.write(0u, select(0u, 1u, (ma != vt_invalid_page) | (mb != vt_invalid_page)));
      dst.write(0u, make_float4(a.x, a.y, b.x, b.y));
    });
    std::uint32_t pending = 1u;
    luisa::float4 v{};
    for (unsigned pass = 0u; pending && pass < 5u; ++pass) {
      stream << sample(result, missing).dispatch(1u)
             << missing.copy_to(&pending) << result.copy_to(&v) << synchronize();
      if (pending) { vt->service_bitset_misses(stream); }
    }
    const auto eps = compressed ? .025f : .003f;
    std::cout << "Transfer views " << vt->stats().pool_summary << " samples="
              << v.x << "," << v.y << "," << v.z << "," << v.w << '\n';
    require(!pending && std::abs(v.x - .5f) < eps && std::abs(v.y - .21586f) < eps &&
                std::abs(v.z - .5f) < eps && std::abs(v.w - 128.f / 255.f) < eps,
            "texture transfer must precede interpolation without affecting a raw view");
  }
}

void test_linear_slot_invariance(Device &device, Stream &stream) {
  using namespace compiler::cycles_svm;
  constexpr std::uint32_t size = 128u;
  std::vector<float> pixels(size * size * 4u);
  for (std::uint32_t y = 0; y < size; ++y) {
    for (std::uint32_t x = 0; x < size; ++x) {
      const auto p = (y * size + x) * 4u;
      pixels[p] = static_cast<float>(x & 1u);
      pixels[p + 1u] = static_cast<float>(y & 1u);
      pixels[p + 3u] = 1.0f;
    }
  }
  const auto a = encode_exr_rgba32f(size, size, pixels);
  pixels[(size * (size / 2u) + 3u) * 4u + 2u] = 1.0f;
  const auto b = encode_exr_rgba32f(size, size, pixels);
  const auto info = probe_scene_image_info(a, "first.exr");
  require(info.has_value(), "Slot test failed to probe EXR");
  const std::vector<VtProbedSceneImage> images{
      {.id = ImageId{1u}, .name = "first.exr", .encoded_data = a,
       .alpha_type = ImageAlphaType::straight, .color_space = ImageColorSpace::data,
       .probed = *info},
      {.id = ImageId{2u}, .name = "second.exr", .encoded_data = b,
       .alpha_type = ImageAlphaType::straight, .color_space = ImageColorSpace::data,
       .probed = *info}};
  const std::vector<ImageBinding> handles{
      {.resource_id = 1u, .interpolation = ImageInterpolation::linear, .extension = ImageExtension::repeat},
      {.resource_id = 2u, .interpolation = ImageInterpolation::linear, .extension = ImageExtension::repeat}};
  std::vector<CyclesSvmImageBindingGpu> bindings;
  for (std::uint32_t i = 0; i < 2u; ++i) {
    bindings.push_back(make_cycles_svm_image_binding(i, handles[i].interpolation, handles[i].extension));
  }
  LuisaVirtualTextureCacheOptions options{
      .enabled = true, .gpu_cache_budget_bytes = 4ull << 20u, .physical_tile_size = 64u};
  auto vt = VirtualTextureCache::create(device, stream, options, images, handles, bindings);
  // Independent reference: an ordinary unpaged copy of the first image.
  const auto decoded = decode_scene_image(a, "first.exr");
  require(decoded.has_value(), "Slot test failed to decode EXR");
  auto reference = device.create_image<float>(PixelStorage::FLOAT4, size, size);
  auto direct_heap = device.create_bindless_array(8u);
  direct_heap.emplace_on_update(0u, reference, Sampler::linear_point_repeat());
  stream << reference.copy_from(decoded->float_pixels.data()) << direct_heap.update();
  // Include exponent transitions caused by a border translation and
  // footprints on both sides of the logical page boundaries.
  constexpr std::array starts{0u, 4u, 8u, 12u, 14u, 28u, 30u, 54u, 56u, 62u, 110u, 126u};
  constexpr std::uint32_t n = 256u * 32u * starts.size();
  std::vector<luisa::float2> uv;
  uv.reserve(n);
  for (std::uint32_t i = 0; i < n; ++i) {
    const auto x = static_cast<float>(starts[i / (256u * 32u)]);
    const auto t = (static_cast<float>(i / 32u % 256u) + 0.5f) / 256.0f +
                   (static_cast<float>(i % 32u) - 16.0f) * 0x1p-20f;
    uv.push_back(luisa::make_float2((x + 0.5f + t) / size, (x + 0.5f + t) / size));
  }
  auto coords = device.create_buffer<luisa::float2>(n);
  auto results = device.create_buffer<luisa::float4>(2u * n);
  auto misses = device.create_buffer<luisa::uint>(1u);
  auto sample = device.compile<1>(
      [&](BufferVar<luisa::float2> uvs, BufferVar<luisa::float4> values,
          BufferVar<luisa::uint> count) noexcept {
        const auto i = dispatch_x();
        const auto pos = uvs.read(i);
        UInt ma = vt_invalid_page;
        UInt mb = vt_invalid_page;
        const auto ca = vt->sample_2d_const(0, pos, &ma);
        const auto cb = vt->sample_2d_const(1, pos, &mb);
        $if((ma != vt_invalid_page) | (mb != vt_invalid_page)) {
          count.atomic(0u).fetch_add(1u);
        };
        const auto actual = sample_cycles_texture_2d(
            direct_heap, 0u, pos, cycles_svm_image_sampling_family(handles[0].interpolation),
            cycles_svm_image_sampling_extension(handles[0].extension));
        values.write(i, make_float4(ca.x, ca.y, cb.x, cb.y));
        values.write(i + n, actual);
      });
  stream << coords.copy_from(luisa::span{uv});
  std::uint32_t pending = n;
  const std::uint32_t zero = 0u;
  for (unsigned attempt = 0; attempt < 4u && pending; ++attempt) {
    stream << misses.copy_from(&zero) << sample(coords, results, misses).dispatch(n)
           << misses.copy_to(&pending) << synchronize();
    if (pending) { vt->service_bitset_misses(stream); }
  }
  require(!pending && vt->stats().tiles_loaded >= 2u, "Slot test needs two resident pages");
  std::vector<luisa::float4> samples(2u * n);
  stream << results.copy_to(luisa::span{samples}) << synchronize();
  std::size_t changed = 0u, crossed = 0u;
  bool low = false, high = false;
  std::size_t disagree = 0u, flips = 0u;
  float peak = 0.f;
  for (std::size_t i = 0u; i < n; ++i) {
    const auto v = samples[i];
    const auto ref = samples[n + i];
    const auto diff = std::max(std::abs(v.x - ref.x), std::abs(v.y - ref.y));
    disagree += diff > 2.e-6f;
    flips += (v.x < 0.5f) != (ref.x < 0.5f) || (v.y < 0.5f) != (ref.y < 0.5f);
    peak = std::max(peak, diff);
    changed += v.x != v.z || v.y != v.w;
    crossed += (v.x < 0.5f) != (v.z < 0.5f) || (v.y < 0.5f) != (v.w < 0.5f);
    low |= v.x < 0.25f;
    high |= v.x > 0.75f;
  }
  std::cout << "VT slot changes=" << changed << " threshold crossings=" << crossed << '\n';
  std::cout << "VT direct mismatches=" << disagree << " threshold crossings=" << flips
            << " max=" << peak << " samples=" << n << '\n';
  require(low && high && changed == 0u, "Linear VT sampling depends on atlas placement");
  require(disagree == 0u && flips == 0u, "Linear VT weights differ from the direct sampler");
}

void test_byte4_and_float4_roundtrip(Device &device, Stream &stream) {
  std::cout << "[VT Test 1] BYTE4 0-ULP + FLOAT4 HDR parity...\n";
  constexpr std::uint32_t w = 131u;
  constexpr std::uint32_t h = 97u;

  std::vector<std::uint8_t> b4_pixels(static_cast<std::size_t>(w) * h * 4u);
  std::vector<float> f4_pixels(static_cast<std::size_t>(w) * h * 4u);
  for (std::uint32_t y = 0u; y < h; ++y) {
    for (std::uint32_t x = 0u; x < w; ++x) {
      const std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4u;
      const std::uint32_t linear_idx = y * w + x;
      // Cover every 0..255 value across R, G, B, A.
      b4_pixels[idx + 0u] = static_cast<std::uint8_t>(linear_idx & 0xffu);
      b4_pixels[idx + 1u] = static_cast<std::uint8_t>((linear_idx * 3u + 17u) & 0xffu);
      b4_pixels[idx + 2u] = static_cast<std::uint8_t>((linear_idx * 7u + 91u) & 0xffu);
      b4_pixels[idx + 3u] = static_cast<std::uint8_t>((linear_idx * 13u + 205u) & 0xffu);

      // Cover negative, zero, sub-unit, and >1 HDR floats.
      const float u = static_cast<float>(x) / static_cast<float>(w - 1u);
      const float v = static_cast<float>(y) / static_cast<float>(h - 1u);
      f4_pixels[idx + 0u] = -0.25f + 12.75f * u;
      f4_pixels[idx + 1u] = 12.5f * (1.0f - v) - 0.125f;
      f4_pixels[idx + 2u] = 0.0f + 6.25f * (u * v);
      f4_pixels[idx + 3u] = 0.5f + 0.5f * std::sin(u * 9.0f + v * 5.0f);
    }
  }

  const auto png_bytes = encode_png_rgba8(w, h, b4_pixels);
  const auto exr_bytes = encode_exr_rgba32f(w, h, f4_pixels);
  const auto b4_probe = probe_scene_image_info(png_bytes, "b4.png");
  const auto f4_probe = probe_scene_image_info(exr_bytes, "f4.exr");
  require(b4_probe.has_value() && b4_probe->width == w && b4_probe->height == h &&
              b4_probe->storage == io::DecodedImageStorage::unorm8,
          "PNG probe mismatch");
  require(f4_probe.has_value() && f4_probe->width == w && f4_probe->height == h &&
              f4_probe->storage == io::DecodedImageStorage::float32,
          "EXR probe mismatch");

  const std::vector<VtProbedSceneImage> probed_images{
      VtProbedSceneImage{.id = ImageId{1u},
                         .name = "b4.png",
                         .encoded_data = png_bytes,
                         .alpha_type = ImageAlphaType::straight,
                         .color_space = ImageColorSpace::data,
                         .load_failed = false,
                         .force_direct = false,
                         .probed = *b4_probe},
      VtProbedSceneImage{.id = ImageId{2u},
                         .name = "f4.exr",
                         .encoded_data = exr_bytes,
                         .alpha_type = ImageAlphaType::straight,
                         .color_space = ImageColorSpace::data,
                         .load_failed = false,
                         .force_direct = false,
                         .probed = *f4_probe}};

  auto decoded_b4 = decode_scene_image(png_bytes, "b4.png");
  auto decoded_f4 = decode_scene_image(exr_bytes, "f4.exr");
  require(decoded_b4.has_value() && decoded_b4->storage == io::DecodedImageStorage::unorm8,
          "decoded PNG mismatch");
  require(decoded_f4.has_value() && decoded_f4->storage == io::DecodedImageStorage::float32,
          "decoded EXR mismatch");

  auto tex_b4 = device.create_image<float>(PixelStorage::BYTE4, w, h);
  auto tex_f4 = device.create_image<float>(PixelStorage::FLOAT4, w, h);
  BindlessArray direct_heap = device.create_bindless_array(8u);
  direct_heap.emplace_on_update(0u, tex_b4, Sampler::point_repeat());
  direct_heap.emplace_on_update(1u, tex_b4, Sampler::linear_point_repeat());
  direct_heap.emplace_on_update(2u, tex_b4, Sampler::linear_point_repeat());
  direct_heap.emplace_on_update(3u, tex_f4, Sampler::point_repeat());
  direct_heap.emplace_on_update(4u, tex_f4, Sampler::linear_point_repeat());
  direct_heap.emplace_on_update(5u, tex_f4, Sampler::linear_point_repeat());
  stream << tex_b4.copy_from(decoded_b4->unorm8_pixels.data())
         << tex_f4.copy_from(decoded_f4->float_pixels.data())
         << direct_heap.update() << synchronize();

  using compiler::cycles_svm::ImageBinding;
  using compiler::cycles_svm::ImageExtension;
  using compiler::cycles_svm::ImageInterpolation;
  const std::vector<ImageBinding> handles{
      {.resource_id = 1u, .interpolation = ImageInterpolation::closest, .extension = ImageExtension::repeat},
      {.resource_id = 1u, .interpolation = ImageInterpolation::linear, .extension = ImageExtension::repeat},
      {.resource_id = 1u, .interpolation = ImageInterpolation::cubic, .extension = ImageExtension::repeat},
      {.resource_id = 2u, .interpolation = ImageInterpolation::closest, .extension = ImageExtension::repeat},
      {.resource_id = 2u, .interpolation = ImageInterpolation::linear, .extension = ImageExtension::repeat},
      {.resource_id = 2u, .interpolation = ImageInterpolation::cubic, .extension = ImageExtension::repeat}};
  std::vector<CyclesSvmImageBindingGpu> gpu_bindings;
  for (std::uint32_t i = 0u; i < handles.size(); ++i) {
    gpu_bindings.push_back(make_cycles_svm_image_binding(
        i, handles[i].interpolation, handles[i].extension));
  }

  LuisaVirtualTextureCacheOptions vt_opts{
      .enabled = true,
      .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
      .physical_tile_size = 64u};
  auto vt = VirtualTextureCache::create(device, stream, vt_opts, probed_images,
                                        handles, gpu_bindings);

  std::vector<luisa::float2> test_uvs;
  test_uvs.reserve(static_cast<std::size_t>(w) * h * 2u);
  for (std::uint32_t y = 0u; y < h; ++y) {
    for (std::uint32_t x = 0u; x < w; ++x) {
      test_uvs.push_back(luisa::make_float2((static_cast<float>(x) + 0.5f) / w,
                                            (static_cast<float>(y) + 0.5f) / h));
    }
  }
  for (std::uint32_t y = 0u; y < h; ++y) {
    for (std::uint32_t x = 0u; x < w; ++x) {
      test_uvs.push_back(luisa::make_float2((static_cast<float>(x) + 0.37f) / w,
                                            (static_cast<float>(y) + 0.61f) / h));
    }
  }

  const auto n = static_cast<std::uint32_t>(test_uvs.size());
  auto uv_buf = device.create_buffer<luisa::float2>(n);
  auto vt_out = device.create_buffer<luisa::float4>(n * 6u);
  auto direct_out = device.create_buffer<luisa::float4>(n * 6u);
  auto miss_count = device.create_buffer<luisa::uint>(1u);
  stream << uv_buf.copy_from(luisa::span{test_uvs}) << synchronize();

  auto test_shader = device.compile<1>(
      [&](BufferVar<luisa::float2> uvs, BufferVar<luisa::float4> vt_res,
          BufferVar<luisa::float4> dir_res, BufferVar<luisa::uint> misses,
          UInt count) noexcept {
        const auto i = dispatch_x();
        $if(i >= count) { $return(); };
        const auto uv = uvs.read(i);
        for (std::uint32_t b = 0u; b < 6u; ++b) {
          UInt miss = vt_invalid_page;
          const auto vt_val = vt->sample_2d_const(static_cast<std::int32_t>(b), uv, &miss);
          $if(miss != vt_invalid_page) { misses.atomic(0u).fetch_add(1u); };
          const auto interp = cycles_svm_image_sampling_family(handles[b].interpolation);
          const auto ext = cycles_svm_image_sampling_extension(handles[b].extension);
          const auto dir_val = sample_cycles_texture_2d(direct_heap, b, uv, interp, ext);
          vt_res.write(b * count + i, vt_val);
          dir_res.write(b * count + i, dir_val);
        }
      });

  std::uint32_t zero_u32 = 0u;
  std::uint32_t host_misses = 0u;
  bool clean = false;
  for (int iter = 0; iter < 8; ++iter) {
    stream << miss_count.copy_from(&zero_u32)
           << test_shader(uv_buf, vt_out, direct_out, miss_count, n).dispatch(n)
           << miss_count.copy_to(&host_misses) << synchronize();
    if (host_misses == 0u) {
      clean = true;
      break;
    }
    vt->service_bitset_misses(stream);
  }
  require(clean, "Test 1 did not reach 0 misses after servicing");

  std::vector<luisa::float4> host_vt(n * 6u);
  std::vector<luisa::float4> host_dir(n * 6u);
  stream << vt_out.copy_to(luisa::span{host_vt})
         << direct_out.copy_to(luisa::span{host_dir}) << synchronize();

  const std::size_t texel_count = static_cast<std::size_t>(w) * h;
  for (std::uint32_t b = 0u; b < 6u; ++b) {
    const bool is_b4 = (b < 3u);
    const bool is_closest = (b == 0u || b == 3u);
    double max_err = 0.0;
    const std::size_t begin_i = is_closest ? 0u : texel_count;
    const std::size_t end_i = is_closest ? texel_count : n;
    for (std::size_t i = begin_i; i < end_i; ++i) {
      const auto a = host_vt[static_cast<std::size_t>(b) * n + i];
      const auto d = host_dir[static_cast<std::size_t>(b) * n + i];
      for (int c = 0; c < 4; ++c) {
        const float av = (&a.x)[c];
        const float dv = (&d.x)[c];
        require(std::isfinite(av), "non-finite VT value in Test 1");
        const double diff = std::abs(static_cast<double>(av) - static_cast<double>(dv));
        max_err = std::max(max_err, diff);
        if (is_closest) {
          require(av == dv,
                  "Test 1 Closest mismatch (> 0 ULP): binding=" +
                      std::to_string(b));
        } else if (is_b4) {
          // GPU hardware BYTE4 samplers quantize sub-texel lerp weights to ~8 bits.
          require(diff <= 0.006,
                  "Test 1 BYTE4 filtered mismatch: diff=" + std::to_string(diff));
        } else {
          const double tol = 2e-4 + 1e-4 * std::max(std::abs(av), std::abs(dv));
          require(diff <= tol,
                  "Test 1 FLOAT4 filtered mismatch: diff=" + std::to_string(diff));
        }
      }
    }
    std::cout << "  binding " << b << " max_abs_diff=" << max_err << '\n';
  }
}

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

void test_npot_wrap_filter_matrix(Device &device, Stream &stream) {
  std::cout << "[VT Test 2] NPOT 127x73 4x3 wrap x filter const & dynamic parity...\n";
  constexpr std::uint32_t w = 127u;
  constexpr std::uint32_t h = 73u;

  std::vector<std::uint8_t> rgba8(static_cast<std::size_t>(w) * h * 4u);
  for (std::uint32_t y = 0u; y < h; ++y) {
    for (std::uint32_t x = 0u; x < w; ++x) {
      const std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4u;
      rgba8[idx + 0u] = static_cast<std::uint8_t>((x * 29u + y * 7u + 13u) & 0xffu);
      rgba8[idx + 1u] = static_cast<std::uint8_t>((x * 11u + y * 53u + 41u) & 0xffu);
      rgba8[idx + 2u] = static_cast<std::uint8_t>((x * 43u + y * 19u + 79u) & 0xffu);
      rgba8[idx + 3u] = static_cast<std::uint8_t>((x * 5u + y * 37u + 128u) & 0xffu);
    }
  }
  const auto png_bytes = encode_png_rgba8(w, h, rgba8);
  const auto probed = probe_scene_image_info(png_bytes, "npot.png");
  require(probed.has_value() && probed->width == w && probed->height == h,
          "Test 2 PNG probe failed");
  const auto decoded = decode_scene_image(png_bytes, "npot.png");
  require(decoded.has_value(), "Test 2 PNG decode failed");

  auto direct_tex = device.create_image<float>(PixelStorage::BYTE4, w, h);
  BindlessArray direct_heap = device.create_bindless_array(16u);

  using compiler::cycles_svm::ImageBinding;
  using compiler::cycles_svm::ImageExtension;
  using compiler::cycles_svm::ImageInterpolation;
  constexpr std::array exts{ImageExtension::repeat, ImageExtension::clip,
                            ImageExtension::extend, ImageExtension::mirror};
  constexpr std::array interps{ImageInterpolation::closest,
                               ImageInterpolation::linear,
                               ImageInterpolation::cubic};

  std::vector<ImageBinding> handles;
  std::vector<CyclesSvmImageBindingGpu> gpu_bindings;
  for (std::uint32_t ei = 0u; ei < exts.size(); ++ei) {
    for (std::uint32_t ii = 0u; ii < interps.size(); ++ii) {
      const auto b_idx = static_cast<std::uint32_t>(handles.size());
      handles.push_back(ImageBinding{.resource_id = 10u,
                                     .interpolation = interps[ii],
                                     .extension = exts[ei]});
      gpu_bindings.push_back(
          make_cycles_svm_image_binding(b_idx, interps[ii], exts[ei]));
      direct_heap.emplace_on_update(
          b_idx, direct_tex, cycles_svm_texture_sampler(interps[ii], exts[ei]));
    }
  }
  stream << direct_tex.copy_from(decoded->unorm8_pixels.data())
         << direct_heap.update() << synchronize();

  const std::vector<VtProbedSceneImage> probed_images{
      VtProbedSceneImage{.id = ImageId{10u},
                         .name = "npot.png",
                         .encoded_data = png_bytes,
                         .alpha_type = ImageAlphaType::straight,
                         .color_space = ImageColorSpace::data,
                         .probed = *probed}};

  // Build test points: corners, tile seam texels (60 for P=64; 124 for P=128), interior, and out-of-range UVs.
  const std::array<float, 18> coord_x_texels{
      -1.75f * w, -0.01f * w, 0.0f,   0.5f,   1.5f,   59.5f,
      60.2f,      60.5f,      61.5f,  120.5f, 123.5f, 124.2f,
      124.5f,     125.5f,     126.5f, 1.0f * w, 1.01f * w, 2.37f * w};
  const std::array<float, 12> coord_y_texels{
      -1.75f * h, -0.01f * h, 0.0f, 0.5f, 59.5f, 60.3f,
      61.5f,      72.5f,      1.0f * h, 1.01f * h, 2.37f * h, 36.25f};

  std::vector<luisa::float2> center_uvs;
  std::vector<luisa::float2> general_uvs;
  for (std::uint32_t y : {0u, 1u, 59u, 60u, 61u, 72u}) {
    for (std::uint32_t x : {0u, 1u, 59u, 60u, 61u, 119u, 120u, 123u, 124u, 125u, 126u}) {
      center_uvs.push_back(luisa::make_float2((static_cast<float>(x) + 0.5f) / w,
                                              (static_cast<float>(y) + 0.5f) / h));
    }
  }
  for (const float tx : coord_x_texels) {
    for (const float ty : coord_y_texels) {
      general_uvs.push_back(luisa::make_float2(tx / static_cast<float>(w),
                                               ty / static_cast<float>(h)));
    }
  }
  // Exact boundary normalized UVs requested in spec.
  for (const float u : {-1.75f, -0.01f, 0.0f, 0.5f, 1.0f, 1.01f, 2.37f}) {
    for (const float v : {-1.75f, -0.01f, 0.0f, 0.5f, 1.0f, 1.01f, 2.37f}) {
      general_uvs.push_back(luisa::make_float2(u, v));
    }
  }

  std::vector<luisa::float2> all_uvs = center_uvs;
  all_uvs.insert(all_uvs.end(), general_uvs.begin(), general_uvs.end());
  const std::size_t center_count = center_uvs.size();
  const std::uint32_t u_count = static_cast<std::uint32_t>(all_uvs.size());
  const std::uint32_t b_count = static_cast<std::uint32_t>(handles.size());
  const std::uint32_t total = u_count * b_count;

  auto uv_buf = device.create_buffer<luisa::float2>(u_count);
  auto const_out = device.create_buffer<luisa::float4>(total);
  auto dyn_out = device.create_buffer<luisa::float4>(total);
  auto ref_out = device.create_buffer<luisa::float4>(total);
  auto miss_count = device.create_buffer<luisa::uint>(1u);
  stream << uv_buf.copy_from(luisa::span{all_uvs}) << synchronize();

  const TempDirGuard disk_guard{
      std::filesystem::temp_directory_path() / "psycles_vt_npot_disk_test"};

  struct MatrixRunResult {
    VirtualTextureCacheStats stats{};
    std::vector<luisa::float4> h_c;
    std::vector<luisa::float4> h_d;
  };

  auto run_vt_matrix_case = [&](std::string_view tag,
                                const LuisaVirtualTextureCacheOptions &vt_opts,
                                const std::vector<luisa::float4> *expected_c,
                                const std::vector<luisa::float4> *expected_d) {
    auto vt = VirtualTextureCache::create(device, stream, vt_opts, probed_images,
                                          handles, gpu_bindings);
    auto eval_kernel = device.compile<1>(
        [&](BufferVar<luisa::float2> uvs, BufferVar<luisa::float4> out_c,
            BufferVar<luisa::float4> out_d, BufferVar<luisa::float4> out_ref,
            BufferVar<luisa::uint> misses, UInt n_uv) noexcept {
          const auto u_idx = dispatch_x();
          $if(u_idx >= n_uv) { $return(); };
          const auto uv = uvs.read(u_idx);
          for (std::uint32_t b = 0u; b < 12u; ++b) {
            UInt miss_c = vt_invalid_page;
            UInt miss_d = vt_invalid_page;
            const auto vc =
                vt->sample_2d_const(static_cast<std::int32_t>(b), uv, &miss_c);
            const auto vd = vt->sample_2d_dynamic(
                Int(static_cast<std::int32_t>(b)), uv, direct_heap, &miss_d);
            $if((miss_c != vt_invalid_page) | (miss_d != vt_invalid_page)) {
              misses.atomic(0u).fetch_add(1u);
            };
            const auto interp =
                cycles_svm_image_sampling_family(handles[b].interpolation);
            const auto ext =
                cycles_svm_image_sampling_extension(handles[b].extension);
            const auto vr =
                sample_cycles_texture_2d(direct_heap, b, uv, interp, ext);
            const auto out_idx = b * n_uv + u_idx;
            out_c.write(out_idx, vc);
            out_d.write(out_idx, vd);
            out_ref.write(out_idx, vr);
          }
        });

    std::uint32_t zero_u32 = 0u;
    std::uint32_t host_misses = 0u;
    bool clean = false;
    for (int iter = 0; iter < 8; ++iter) {
      stream << miss_count.copy_from(&zero_u32)
             << eval_kernel(uv_buf, const_out, dyn_out, ref_out, miss_count,
                            u_count)
                    .dispatch(u_count)
             << miss_count.copy_to(&host_misses) << synchronize();
      if (host_misses == 0u) {
        clean = true;
        break;
      }
      vt->service_bitset_misses(stream);
    }
    require(clean, "Test 2 did not converge to 0 misses: " + std::string{tag});

    MatrixRunResult out;
    out.stats = vt->stats();
    out.h_c.resize(total);
    out.h_d.resize(total);
    std::vector<luisa::float4> h_r(total);
    stream << const_out.copy_to(luisa::span{out.h_c})
           << dyn_out.copy_to(luisa::span{out.h_d})
           << ref_out.copy_to(luisa::span{h_r}) << synchronize();

    for (std::uint32_t b = 0u; b < b_count; ++b) {
      const bool is_closest =
          (handles[b].interpolation == ImageInterpolation::closest);
      for (std::uint32_t u = 0u; u < u_count; ++u) {
        const std::size_t idx = static_cast<std::size_t>(b) * u_count + u;
        for (int c = 0; c < 4; ++c) {
          const float vc = (&out.h_c[idx].x)[c];
          const float vd = (&out.h_d[idx].x)[c];
          const float vr = (&h_r[idx].x)[c];
          require(std::isfinite(vc) && std::isfinite(vd),
                  "non-finite Test 2 sample");
          require(std::abs(vc - vd) <= 1e-4f,
                  "Test 2 const vs dynamic mismatch at binding=" +
                      std::to_string(b) + " u=" + std::to_string(u));
          const double diff =
              std::abs(static_cast<double>(vc) - static_cast<double>(vr));
          if (is_closest) {
            if (u < center_count) {
              require(vc == vr, "Test 2 Closest seam/center mismatch (> 0 ULP)");
            } else if (all_uvs[u].x != 0.0f && all_uvs[u].x != 1.0f &&
                       all_uvs[u].y != 0.0f && all_uvs[u].y != 1.0f) {
              require(vc == vr,
                      "Test 2 Closest non-integer-edge mismatch: got=" +
                          std::to_string(vc) + " ref=" + std::to_string(vr));
            }
          } else {
            require(diff <= 0.008, "Test 2 filtered mismatch at binding=" +
                                       std::to_string(b) +
                                       " u=" + std::to_string(u) +
                                       " diff=" + std::to_string(diff));
          }
        }
      }
    }
    if (expected_c != nullptr) {
      require(out.h_c.size() == expected_c->size() &&
                  std::memcmp(out.h_c.data(), expected_c->data(),
                              out.h_c.size() * sizeof(luisa::float4)) == 0,
              "Test 2 prepack GPU parity mismatch (const): " +
                  std::string{tag});
    }
    if (expected_d != nullptr) {
      require(out.h_d.size() == expected_d->size() &&
                  std::memcmp(out.h_d.data(), expected_d->data(),
                              out.h_d.size() * sizeof(luisa::float4)) == 0,
              "Test 2 prepack GPU parity mismatch (dynamic): " +
                  std::string{tag});
    }
    return out;
  };

  for (const std::uint32_t tile_size : {64u, 128u}) {
    const std::string ptag = "P=" + std::to_string(tile_size);
    LuisaVirtualTextureCacheOptions off_opts{
        .enabled = true,
        .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
        .physical_tile_size = tile_size,
        .prepack_mode = LuisaVirtualTexturePrepackMode::off};
    const auto off_res =
        run_vt_matrix_case(ptag + "_off", off_opts, nullptr, nullptr);

    LuisaVirtualTextureCacheOptions mem_warm_opts = off_opts;
    mem_warm_opts.prepack_mode = LuisaVirtualTexturePrepackMode::memory;
    mem_warm_opts.host_prepacked_cache_budget_bytes = 64ull * 1024ull * 1024ull;
    mem_warm_opts.prepack_warm_on_init = true;
    const auto mem_warm_res = run_vt_matrix_case(
        ptag + "_mem_warm", mem_warm_opts, &off_res.h_c, &off_res.h_d);
    require(mem_warm_res.stats.prepack_hits > 0u &&
                mem_warm_res.stats.prepack_misses == 0u,
            "Test 2 " + ptag + " mem_warm expected hits>0 and misses==0");

    LuisaVirtualTextureCacheOptions mem_lazy_opts = mem_warm_opts;
    mem_lazy_opts.prepack_warm_on_init = false;
    const auto mem_lazy_res = run_vt_matrix_case(
        ptag + "_mem_lazy", mem_lazy_opts, &off_res.h_c, &off_res.h_d);
    require(mem_lazy_res.stats.prepack_misses > 0u,
            "Test 2 " + ptag + " mem_lazy expected misses>0");

    LuisaVirtualTextureCacheOptions disk_opts = mem_lazy_opts;
    disk_opts.prepack_mode = LuisaVirtualTexturePrepackMode::disk;
    disk_opts.prepack_disk_dir = disk_guard.dir.string();
    const auto disk_cold_res = run_vt_matrix_case(
        ptag + "_disk_cold", disk_opts, &off_res.h_c, &off_res.h_d);
    require(disk_cold_res.stats.prepack_disk_writes > 0u,
            "Test 2 " + ptag + " disk_cold expected disk_writes>0");

    const auto disk_warm_res = run_vt_matrix_case(
        ptag + "_disk_warm", disk_opts, &off_res.h_c, &off_res.h_d);
    require(disk_warm_res.stats.images_decoded == 0u &&
                disk_warm_res.stats.prepack_disk_reads > 0u,
            "Test 2 " + ptag +
                " disk_warm expected images_decoded==0 and disk_reads>0");

    if (supports_dstorage_upload(device)) {
      LuisaVirtualTextureCacheOptions ds_staging = disk_opts;
      ds_staging.host_prepacked_cache_budget_bytes = 0ull;
      ds_staging.dstorage_mode = LuisaVirtualTextureDStorageMode::staging;
      const auto ds_st_res = run_vt_matrix_case(
          ptag + "_dstorage_staging", ds_staging, &off_res.h_c, &off_res.h_d);
      require(ds_st_res.stats.active_dstorage_mode ==
                      LuisaVirtualTextureDStorageMode::staging &&
                  ds_st_res.stats.images_decoded == 0u &&
                  ds_st_res.stats.dstorage_staging_reads > 0u &&
                  ds_st_res.stats.dstorage_staging_bytes > 0u,
              "Test 2 " + ptag + " dstorage staging assertions failed");

      LuisaVirtualTextureCacheOptions ds_bypass = ds_staging;
      ds_bypass.dstorage_bypass_os_cache = true;
      const auto ds_bp_res = run_vt_matrix_case(
          ptag + "_dstorage_staging_bypass", ds_bypass, &off_res.h_c,
          &off_res.h_d);
      require(ds_bp_res.stats.images_decoded == 0u &&
                  ds_bp_res.stats.dstorage_staging_reads > 0u,
              "Test 2 " + ptag + " dstorage bypass_os_cache assertions failed");

      LuisaVirtualTextureCacheOptions ds_direct = ds_staging;
      ds_direct.dstorage_mode = LuisaVirtualTextureDStorageMode::direct_atlas;
      const auto ds_dir_res = run_vt_matrix_case(
          ptag + "_dstorage_direct_atlas", ds_direct, &off_res.h_c,
          &off_res.h_d);
      require(ds_dir_res.stats.active_dstorage_mode ==
                      LuisaVirtualTextureDStorageMode::direct_atlas &&
                  ds_dir_res.stats.images_decoded == 0u &&
                  ds_dir_res.stats.dstorage_direct_reads > 0u &&
                  ds_dir_res.stats.dstorage_direct_bytes > 0u,
              "Test 2 " + ptag + " dstorage direct_atlas assertions failed");

      LuisaVirtualTextureCacheOptions ds_auto = ds_staging;
      ds_auto.dstorage_mode = LuisaVirtualTextureDStorageMode::auto_select;
      const auto ds_auto_res = run_vt_matrix_case(
          ptag + "_dstorage_auto", ds_auto, &off_res.h_c, &off_res.h_d);
      require(ds_auto_res.stats.active_dstorage_mode !=
                      LuisaVirtualTextureDStorageMode::off &&
                  ds_auto_res.stats.images_decoded == 0u &&
                  (ds_auto_res.stats.dstorage_staging_reads +
                   ds_auto_res.stats.dstorage_direct_reads) > 0u,
              "Test 2 " + ptag + " dstorage auto assertions failed");

      LuisaVirtualTextureCacheOptions ds_fallback = off_opts;
      ds_fallback.dstorage_mode = LuisaVirtualTextureDStorageMode::staging;
      const auto ds_fb_res = run_vt_matrix_case(
          ptag + "_dstorage_prepack_off_fallback", ds_fallback, &off_res.h_c,
          &off_res.h_d);
      require(ds_fb_res.stats.active_dstorage_mode ==
                  LuisaVirtualTextureDStorageMode::off,
              "Test 2 " + ptag +
                  " dstorage without prepack=disk must fall back to off");
    }
  }
  std::cout << "  all 12 wrap x filter combos passed across P=64/128 x prepack={off,mem_warm,mem_lazy,disk_cold,disk_warm,dstorage}!\n";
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

[[nodiscard]] io::MemoryOutputSink render_test_scene(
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

void test_lazy_decode_proof(Device &device) {
  std::cout << "[VT Test 3] Lazy decode proof (2 PNGs, 1 visible)...\n";
  auto make_png = [](std::uint8_t base_r, std::uint8_t base_g) {
    constexpr std::uint32_t s = 64u;
    std::vector<std::uint8_t> px(static_cast<std::size_t>(s) * s * 4u);
    for (std::uint32_t y = 0u; y < s; ++y) {
      for (std::uint32_t x = 0u; x < s; ++x) {
        const std::size_t i = (static_cast<std::size_t>(y) * s + x) * 4u;
        px[i + 0u] = static_cast<std::uint8_t>((base_r + x * 2u) & 0xffu);
        px[i + 1u] = static_cast<std::uint8_t>((base_g + y * 3u) & 0xffu);
        px[i + 2u] = 96u;
        px[i + 3u] = 255u;
      }
    }
    return encode_png_rgba8(s, s, px);
  };

  SceneSnapshot scene;
  scene.images.emplace(ImageId{1u}, ImageDesc{.name = "visible.png",
                                              .color_space = ImageColorSpace::data,
                                              .alpha_type = ImageAlphaType::straight,
                                              .width = 64u,
                                              .height = 64u,
                                              .encoded_data = make_png(20u, 40u)});
  scene.images.emplace(ImageId{2u}, ImageDesc{.name = "occluded.png",
                                              .color_space = ImageColorSpace::data,
                                              .alpha_type = ImageAlphaType::straight,
                                              .width = 64u,
                                              .height = 64u,
                                              .encoded_data = make_png(180u, 10u)});
  scene.materials.emplace(
      MaterialId{1u}, MaterialDesc{.name = "VisibleMat",
                                   .shader = make_textured_emission_shader(ImageId{1u})});
  scene.materials.emplace(
      MaterialId{2u}, MaterialDesc{.name = "OccludedMat",
                                   .shader = make_textured_emission_shader(ImageId{2u})});
  scene.geometries.emplace(
      GeometryId{1u}, make_quad_mesh(-5.0f, 5.0f, -5.0f, 5.0f, 0.0f, MaterialId{1u}));
  scene.geometries.emplace(
      GeometryId{2u}, make_quad_mesh(-2.0f, 2.0f, -2.0f, 2.0f, -4.0f, MaterialId{2u}));
  scene.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "Front", .geometry = GeometryId{1u}});
  scene.instances.emplace(InstanceId{2u}, InstanceDesc{.name = "Back", .geometry = GeometryId{2u}});
  scene.cameras.emplace(CameraId{1u},
                        CameraDesc{.name = "Cam",
                                   .projection = CameraProjection::orthographic,
                                   .transform = translated(0.0f, 0.0f, 3.0f),
                                   .orthographic_scale = 2.0f});
  scene.active_camera = CameraId{1u};
  scene.world_sampling = WorldSampling::none;

  const auto baseline = render_test_scene(
      device, scene, LuisaPathScheduler::wavefront_staged, {.enabled = false},
      16u, 16u, 2u);

  for (const auto sched :
       {LuisaPathScheduler::wavefront, LuisaPathScheduler::wavefront_staged}) {
    VirtualTextureCacheStats stats{};
    const auto vt_sink = render_test_scene(
        device, scene, sched,
        {.enabled = true, .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull},
        16u, 16u, 2u, &stats);
    const auto diff = compare_combined_pass(vt_sink, baseline);
    require(stats.virtual_images == 2u, "expected 2 virtual images");
    require(stats.images_decoded == 1u,
            "lazy decode failed: expected 1 decoded image, got " +
                std::to_string(stats.images_decoded));
    require(diff.invalid_pixels == 0u && diff.max_abs <= 0.01,
            "Test 3 pixel parity failed: max_abs=" + std::to_string(diff.max_abs));
    std::cout << "  scheduler=" << static_cast<int>(sched)
              << " decoded=" << stats.images_decoded << "/2 max_abs=" << diff.max_abs
              << '\n';
  }
}

void test_tiny_budget_eviction_stress(Device &device) {
  std::cout << "[VT Test 4] 256 KiB tiny-budget eviction stress...\n";
  constexpr std::uint32_t s = 512u;
  std::vector<std::uint8_t> px(static_cast<std::size_t>(s) * s * 4u);
  for (std::uint32_t y = 0u; y < s; ++y) {
    for (std::uint32_t x = 0u; x < s; ++x) {
      const std::size_t i = (static_cast<std::size_t>(y) * s + x) * 4u;
      const auto tx = x / 60u;
      const auto ty = y / 60u;
      px[i + 0u] = static_cast<std::uint8_t>((tx * 29u + x) & 0xffu);
      px[i + 1u] = static_cast<std::uint8_t>((ty * 31u + y) & 0xffu);
      px[i + 2u] = static_cast<std::uint8_t>(((tx + ty) * 19u + 40u) & 0xffu);
      px[i + 3u] = 255u;
    }
  }
  const auto png_bytes = encode_png_rgba8(s, s, px);

  SceneSnapshot scene;
  scene.images.emplace(ImageId{1u}, ImageDesc{.name = "big.png",
                                              .color_space = ImageColorSpace::data,
                                              .alpha_type = ImageAlphaType::straight,
                                              .width = s,
                                              .height = s,
                                              .encoded_data = png_bytes});
  scene.materials.emplace(
      MaterialId{1u}, MaterialDesc{.name = "BigMat",
                                   .shader = make_textured_emission_shader(ImageId{1u})});
  scene.geometries.emplace(
      GeometryId{1u}, make_quad_mesh(-1.0f, 1.0f, -1.0f, 1.0f, 0.0f, MaterialId{1u}));
  scene.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "Quad", .geometry = GeometryId{1u}});
  scene.cameras.emplace(CameraId{1u},
                        CameraDesc{.name = "Cam",
                                   .projection = CameraProjection::orthographic,
                                   .transform = translated(0.0f, 0.0f, 3.0f),
                                   .orthographic_scale = 2.0f});
  scene.active_camera = CameraId{1u};
  scene.world_sampling = WorldSampling::none;

  const auto baseline = render_test_scene(
      device, scene, LuisaPathScheduler::wavefront_staged, {.enabled = false},
      32u, 32u, 8u);

  for (const auto sched :
       {LuisaPathScheduler::wavefront, LuisaPathScheduler::wavefront_staged}) {
    VirtualTextureCacheStats stats{};
    const auto vt_sink = render_test_scene(
        device, scene, sched,
        {.enabled = true,
         .gpu_cache_budget_bytes = 256ull * 1024ull,
         .physical_tile_size = 64u},
        32u, 32u, 8u, &stats);
    const auto diff = compare_combined_pass(vt_sink, baseline);
    std::cout << "  scheduler=" << static_cast<int>(sched)
              << " pages=" << stats.byte4_virtual_pages
              << " cap=" << stats.byte4_cache_capacity
              << " peak=" << stats.byte4_peak_resident
              << " batches=" << stats.fault_batches
              << " loaded=" << stats.tiles_loaded
              << " evicted=" << stats.tiles_evicted
              << " max_abs=" << diff.max_abs << '\n';
    require(stats.byte4_virtual_pages == 81u, "expected 81 virtual pages for 512x512 at T=60");
    require(stats.byte4_cache_capacity == 16u, "expected 16-tile capacity for 256 KiB budget");
    require(stats.byte4_peak_resident <= stats.byte4_cache_capacity,
            "resident tiles exceeded bounded budget");
    require(stats.tiles_evicted > 0u, "expected evictions under 256 KiB budget");
    require(stats.fault_batches >= 2u, "expected >= 2 fault batches under eviction");
    require(diff.invalid_pixels == 0u && diff.max_abs <= 0.02,
            "Test 4 pixel parity failed: max_abs=" + std::to_string(diff.max_abs));
  }
}

void test_multistage_parity(Device &device) {
  std::cout << "[VT Test 5] Multi-stage parity (surface, shadow, area light, world env)...\n";
  auto make_checker_png = [](std::uint32_t w, std::uint32_t h,
                             std::array<std::uint8_t, 4> c0,
                             std::array<std::uint8_t, 4> c1) {
    std::vector<std::uint8_t> px(static_cast<std::size_t>(w) * h * 4u);
    for (std::uint32_t y = 0u; y < h; ++y) {
      for (std::uint32_t x = 0u; x < w; ++x) {
        const bool alt = ((x / 16u + y / 16u) & 1u) != 0u;
        const auto &c = alt ? c1 : c0;
        const std::size_t i = (static_cast<std::size_t>(y) * w + x) * 4u;
        px[i + 0u] = c[0u];
        px[i + 1u] = c[1u];
        px[i + 2u] = c[2u];
        px[i + 3u] = c[3u];
      }
    }
    return encode_png_rgba8(w, h, px);
  };

  constexpr std::uint32_t env_w = 128u;
  constexpr std::uint32_t env_h = 64u;
  std::vector<float> env_px(static_cast<std::size_t>(env_w) * env_h * 4u);
  for (std::uint32_t y = 0u; y < env_h; ++y) {
    for (std::uint32_t x = 0u; x < env_w; ++x) {
      const float u = static_cast<float>(x) / static_cast<float>(env_w);
      const float v = static_cast<float>(y) / static_cast<float>(env_h);
      const std::size_t i = (static_cast<std::size_t>(y) * env_w + x) * 4u;
      env_px[i + 0u] = 0.25f + 0.45f * u;
      env_px[i + 1u] = 0.30f + 0.35f * (1.0f - v);
      env_px[i + 2u] = 0.55f + 0.25f * std::sin(u * 6.28318f);
      env_px[i + 3u] = 1.0f;
    }
  }

  SceneSnapshot scene;
  // Image 1 & 2: two surface textures.
  scene.images.emplace(
      ImageId{1u},
      ImageDesc{.name = "surf_a.png",
                .color_space = ImageColorSpace::data,
                .alpha_type = ImageAlphaType::straight,
                .width = 128u,
                .height = 128u,
                .encoded_data = make_checker_png(128u, 128u, {200u, 80u, 60u, 255u},
                                                 {120u, 190u, 90u, 255u})});
  scene.images.emplace(
      ImageId{2u},
      ImageDesc{.name = "surf_b.png",
                .color_space = ImageColorSpace::data,
                .alpha_type = ImageAlphaType::straight,
                .width = 128u,
                .height = 128u,
                .encoded_data = make_checker_png(128u, 128u, {230u, 210u, 90u, 255u},
                                                 {90u, 140u, 220u, 255u})});
  // Image 3: transparent shadow caster color modulation.
  scene.images.emplace(
      ImageId{3u},
      ImageDesc{.name = "shadow.png",
                .color_space = ImageColorSpace::data,
                .alpha_type = ImageAlphaType::straight,
                .width = 128u,
                .height = 128u,
                .encoded_data = make_checker_png(128u, 128u, {220u, 120u, 120u, 255u},
                                                 {120u, 220u, 220u, 255u})});
  // Image 4: textured emissive area light.
  scene.images.emplace(
      ImageId{4u},
      ImageDesc{.name = "light.png",
                .color_space = ImageColorSpace::data,
                .alpha_type = ImageAlphaType::straight,
                .width = 128u,
                .height = 128u,
                .encoded_data = make_checker_png(128u, 128u, {255u, 230u, 160u, 255u},
                                                 {170u, 240u, 255u, 255u})});
  // Image 5: virtual HDR world environment texture.
  scene.images.emplace(
      ImageId{5u},
      ImageDesc{.name = "world.exr",
                .color_space = ImageColorSpace::data,
                .alpha_type = ImageAlphaType::straight,
                .width = env_w,
                .height = env_h,
                .encoded_data = encode_exr_rgba32f(env_w, env_h, env_px)});

  // Surface shader: blend Image 1 & Image 2 into diffuse_bsdf.
  {
    ShaderGraph g;
    const auto t1 = add_uv_image_node(g, ImageId{1u});
    const auto t2 = add_uv_image_node(g, ImageId{2u});
    const auto mix = g.add_node(node_type::mix_color, "MixSurf");
    const auto diff = g.add_node(node_type::diffuse_bsdf, "Diffuse");
    require(g.set_input(mix, "Factor", SocketValue::floating(0.5f)) &&
                g.connect({t1, "Color"}, mix, "A") &&
                g.connect({t2, "Color"}, mix, "B") &&
                g.connect({mix, "Color"}, diff, "Color") &&
                g.set_input(diff, "Roughness", SocketValue::floating(0.0f)),
            "failed to build Test 5 surface shader");
    g.set_root(ShaderDomain::surface, OutputRef{diff, "Closure"});
    scene.materials.emplace(MaterialId{1u},
                            MaterialDesc{.name = "ReceiverMat", .shader = std::move(g)});
  }

  // Transparent shadow caster shader (invisible to camera rays so shadow stage runs).
  {
    ShaderGraph g;
    const auto t3 = add_uv_image_node(g, ImageId{3u});
    const auto transp = g.add_node(node_type::transparent_bsdf, "Transp");
    require(g.connect({t3, "Color"}, transp, "Color"),
            "failed to build Test 5 transparent shader");
    g.set_root(ShaderDomain::surface, OutputRef{transp, "Closure"});
    scene.materials.emplace(MaterialId{2u},
                            MaterialDesc{.name = "CasterMat", .shader = std::move(g)});
  }

  // Area light emission shader.
  {
    ShaderGraph g;
    const auto geo = g.add_node(node_type::geometry, "Geo");
    const auto p2v = g.add_node(node_type::point_to_vector, "ParamToVec");
    const auto tex = g.add_node(node_type::image_texture, "LightTex");
    const auto em = g.add_node(node_type::emission, "LightEm");
    require(g.set_property(tex, "Image", SocketValue::unsigned_integer(4u)) &&
                g.set_property(tex, "Interpolation", SocketValue::string("Linear")) &&
                g.set_property(tex, "Extension", SocketValue::string("REPEAT")) &&
                g.set_property(tex, "Projection", SocketValue::string("FLAT")) &&
                g.set_property(tex, "ProjectionBlend", SocketValue::floating(0.0f)) &&
                g.set_property(tex, "ColorSpace", SocketValue::string("Non-Color")) &&
                g.set_property(tex, "UnassociateAlpha", SocketValue::boolean(false)) &&
                g.connect({geo, "Parametric"}, p2v, "Point") &&
                g.connect({p2v, "Vector"}, tex, "Vector") &&
                g.connect({tex, "Color"}, em, "Color") &&
                g.set_input(em, "Strength", SocketValue::floating(1.0f)),
            "failed to build Test 5 light shader");
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    scene.materials.emplace(MaterialId{3u},
                            MaterialDesc{.name = "LightMat", .shader = std::move(g)});
  }

  scene.materials.emplace(MaterialId{4u}, MaterialDesc{.name = "WorldMat",
      .shader = make_textured_world_shader(ImageId{5u})});

  // Receiver quad on left/center covering part of screen so outer pixels hit World background.
  scene.geometries.emplace(
      GeometryId{1u}, make_quad_mesh(-1.2f, 0.35f, -0.9f, 0.9f, 0.0f, MaterialId{1u}));
  // Transparent shadow caster between receiver and light (invisible to camera rays so
  // camera rays hit receiver/light/background while shadow rays must shade CasterMat).
  scene.geometries.emplace(
      GeometryId{2u}, make_quad_mesh(-0.8f, 0.8f, -0.8f, 0.8f, 0.0f, MaterialId{2u}));
  scene.instances.emplace(InstanceId{1u},
                          InstanceDesc{.name = "Receiver",
                                       .geometry = GeometryId{1u},
                                       .cycles_compat = ::psycles::contract::CyclesInstanceCompatMeta{.object_index = 0u}});
  scene.instances.emplace(InstanceId{2u},
                          InstanceDesc{.name = "TranspCaster",
                                       .geometry = GeometryId{2u},
                                       .transform = rotated_y_translated(
                                           1.5707963f, 0.55f, 0.1f, 0.35f),
                                       .visibility_mask =
                                           all_ray_visibility &
                                           ~visibility_bit(RayVisibility::camera),
                                       .cycles_compat = ::psycles::contract::CyclesInstanceCompatMeta{.object_index = 1u}});

  // Area light tilted 120 deg around Y at (1.1, 0.15, 0.25) so emit_dir = (-0.866, 0, +0.5):
  // visible to primary camera rays (forward_light) AND illuminates receiver (NEE).
  scene.lights.emplace(
      LightId{1u},
      LightDesc{.name = "TexturedAreaLight",
                .type = LightType::area,
                .transform = rotated_y_translated(2.0943951f, 1.1f, 0.15f, 0.25f),
                .color = {1.0f, 1.0f, 1.0f},
                .power = 25.0f,
                .size = 0.9f,
                .size_y = 0.9f,
                .spread = 3.14159265f,
                .normalize = true,
                .is_sphere = false,
                .shader = MaterialId{3u},
                .use_mis = true,
                .cast_shadow = true,
                .visibility_mask = all_ray_visibility,
                .cycles_compat = ::psycles::contract::CyclesLightCompatMeta{.object_index = 2u}});

  scene.cameras.emplace(CameraId{1u},
                        CameraDesc{.name = "Cam",
                                   .projection = CameraProjection::orthographic,
                                   .transform = translated(0.0f, 0.0f, 3.0f),
                                   .orthographic_scale = 3.6f});
  scene.active_camera = CameraId{1u};
  scene.world_shader = MaterialId{4u};
  scene.world_sampling = WorldSampling::automatic;
  scene.world_sample_map_resolution = 64u;

  const auto baseline = render_test_scene(
      device, scene, LuisaPathScheduler::wavefront_staged, {.enabled = false},
      48u, 32u, 4u);

  const auto baseline_wf = render_test_scene(
      device, scene, LuisaPathScheduler::wavefront, {.enabled = false},
      48u, 32u, 4u);
  {
    const auto wf_diff = compare_combined_pass(baseline_wf, baseline);
    std::cout << "  scheduler=2(VT OFF) rmse=" << wf_diff.rmse
              << " max_abs=" << wf_diff.max_abs << '\n';
  }

  const LuisaVirtualTextureCacheOptions vt_opts{
      .enabled = true,
      .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
      .physical_tile_size = 64u};

  bool all_ok = true;
  std::string fail_msg;
  auto print_top_diffs = [&](const io::MemoryOutputSink &sink_to_check,
                             std::size_t max_rows) {
    const auto *a = sink_to_check.find(PassKind::combined);
    const auto *b = baseline.find(PassKind::combined);
    struct PixDiff { std::uint32_t x, y; float d; float a[4]; float b[4]; };
    std::vector<PixDiff> top;
    for (std::uint32_t y = 0u; y < 32u; ++y) {
      for (std::uint32_t x = 0u; x < 48u; ++x) {
        const std::size_t off = (static_cast<std::size_t>(y) * 48u + x) * 4u;
        float md = 0.0f;
        for (int c = 0; c < 4; ++c) {
          md = std::max(md, std::abs(a->pixels[off + c] - b->pixels[off + c]));
        }
        if (md > 1e-3f) {
          PixDiff pd{x, y, md, {}, {}};
          for (int c = 0; c < 4; ++c) { pd.a[c] = a->pixels[off + c]; pd.b[c] = b->pixels[off + c]; }
          top.push_back(pd);
        }
      }
    }
    std::sort(top.begin(), top.end(), [](const PixDiff &p, const PixDiff &q) { return p.d > q.d; });
    std::cout << "    diff pixels (>1e-3): " << top.size() << '\n';
    for (std::size_t i = 0u; i < std::min<std::size_t>(top.size(), max_rows); ++i) {
      const auto &p = top[i];
      std::cout << "    px(" << p.x << "," << p.y << ") d=" << p.d
                << " got=(" << p.a[0] << "," << p.a[1] << "," << p.a[2] << "," << p.a[3] << ")"
                << " ref=(" << p.b[0] << "," << p.b[1] << "," << p.b[2] << "," << p.b[3] << ")\n";
    }
  };
  for (const auto sched : {LuisaPathScheduler::wavefront,
                           LuisaPathScheduler::wavefront_staged,
                           LuisaPathScheduler::megakernel}) {
    VirtualTextureCacheStats stats{};
    VirtualTextureCacheStats warm_stats{};
    bool eager = false;
    const bool do_warm =
        (sched == LuisaPathScheduler::wavefront ||
         sched == LuisaPathScheduler::wavefront_staged);
    io::MemoryOutputSink warm_sink;
    const auto sink = render_test_scene(
        device, scene, sched, vt_opts, 48u, 32u, 4u, &stats, &eager,
        do_warm ? &warm_sink : nullptr, do_warm ? &warm_stats : nullptr);
    if (sched == LuisaPathScheduler::megakernel) {
      require(eager, "expected megakernel to activate eager VT fallback");
    } else {
      require(!eager, "expected wavefront scheduler to keep VT active");
      require(stats.virtual_images == 5u, "expected 5 virtual images in Test 5");
    }
    const auto diff = compare_combined_pass(sink, baseline);
    std::cout << "  scheduler=" << static_cast<int>(sched)
              << " eager=" << eager << " decoded=" << stats.images_decoded
              << "/5 rmse=" << diff.rmse << " max_abs=" << diff.max_abs
              << " inv=" << diff.invalid_pixels << '\n';
    if (diff.invalid_pixels != 0u || diff.rmse > 2e-3 || diff.max_abs > 0.02) {
      all_ok = false;
      fail_msg = "Test 5 parity failed: rmse=" + std::to_string(diff.rmse) +
                 " max_abs=" + std::to_string(diff.max_abs);
      print_top_diffs(sink, 5u);
    }
    if (do_warm) {
      const auto warm_diff = compare_combined_pass(warm_sink, baseline);
      const auto batches_delta =
          warm_stats.fault_batches >= stats.fault_batches
              ? (warm_stats.fault_batches - stats.fault_batches)
              : 0ull;
      std::cout << "  scheduler=" << static_cast<int>(sched)
                << " WARM(batches_delta=" << batches_delta << ")"
                << " rmse=" << warm_diff.rmse << " max_abs=" << warm_diff.max_abs
                << " inv=" << warm_diff.invalid_pixels << '\n';
      if (batches_delta != 0u) {
        all_ok = false;
        if (fail_msg.empty()) {
          fail_msg = "Test 5 WARM parity failed: expected batches_delta == 0, got " +
                     std::to_string(batches_delta);
        }
      }
      if (warm_diff.invalid_pixels != 0u || warm_diff.rmse > 2e-3 ||
          warm_diff.max_abs > 0.02) {
        all_ok = false;
        if (fail_msg.empty()) {
          fail_msg = "Test 5 WARM parity failed: rmse=" +
                     std::to_string(warm_diff.rmse) +
                     " max_abs=" + std::to_string(warm_diff.max_abs);
        }
        print_top_diffs(warm_sink, 3u);
      }
    }
  }
  require(all_ok, fail_msg.empty() ? "Test 5 parity failed" : fail_msg);
}

[[nodiscard]] std::int32_t ref_wrap_index(
    std::int32_t coord,
    std::int32_t extent,
    std::uint32_t ext_mode) noexcept {
  switch (ext_mode) {
    case 0u: {
      std::int32_t m = coord % extent;
      if (m < 0) {
        m += extent;
      }
      return m;
    }
    case 1u:
      return (coord < 0 || coord >= extent) ? -1 : coord;
    case 2u:
      return std::clamp<std::int32_t>(coord, 0, extent - 1);
    case 3u: {
      const std::int32_t period = extent * 2;
      std::int32_t m = coord % period;
      if (m < 0) {
        m += period;
      }
      if (m >= extent) {
        m = period - 1 - m;
      }
      return std::clamp<std::int32_t>(m, 0, extent - 1);
    }
    default:
      return std::clamp<std::int32_t>(coord, 0, extent - 1);
  }
}

template <std::size_t ElemBytes>
void ref_pack_tile(
    const void *pixels,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t tx,
    std::uint32_t ty,
    std::uint32_t ext,
    std::uint32_t P,
    std::uint32_t logical,
    std::uint32_t border,
    std::vector<std::uint8_t> &out) {
  out.resize(static_cast<std::size_t>(P) * P * ElemBytes);
  const auto *src_u8 = static_cast<const std::uint8_t *>(pixels);
  const std::int32_t bx =
      static_cast<std::int32_t>(tx * logical) - static_cast<std::int32_t>(border);
  const std::int32_t by =
      static_cast<std::int32_t>(ty * logical) - static_cast<std::int32_t>(border);
  for (std::uint32_t dy = 0u; dy < P; ++dy) {
    const auto sy =
        ref_wrap_index(by + static_cast<std::int32_t>(dy),
                       static_cast<std::int32_t>(height), ext);
    for (std::uint32_t dx = 0u; dx < P; ++dx) {
      const auto sx =
          ref_wrap_index(bx + static_cast<std::int32_t>(dx),
                         static_cast<std::int32_t>(width), ext);
      const std::size_t dst_off =
          (static_cast<std::size_t>(dy) * P + dx) * ElemBytes;
      if (sx < 0 || sy < 0) {
        std::memset(out.data() + dst_off, 0, ElemBytes);
      } else {
        const std::size_t src_off =
            (static_cast<std::size_t>(sy) * width + sx) * ElemBytes;
        std::memcpy(out.data() + dst_off, src_u8 + src_off, ElemBytes);
      }
    }
  }
}

void test_prepacked_pages_byte_for_byte() {
  std::cout << "[Test 0] Prepacked physical pages byte-for-byte & keys...\n";
  struct DirCleanup {
    std::filesystem::path dir;
    explicit DirCleanup(std::filesystem::path p) : dir{std::move(p)} {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
    ~DirCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  };
  const DirCleanup cleanup{
      std::filesystem::temp_directory_path() / "psycles_vt_prepack_unit_test"};
  VtPrepackedDiskStore disk{cleanup.dir};

  // 1. Identity key stability and sensitivity checks.
  const std::vector<std::uint8_t> raw_a{10u, 20u, 30u, 40u, 50u, 60u, 70u, 80u};
  const std::vector<std::uint8_t> raw_a_copy = raw_a;
  std::vector<std::uint8_t> raw_b = raw_a;
  raw_b[3u] ^= 0x01u;
  const auto sid_a = vt_make_source_identity_key(
      raw_a, 127u, 73u, io::DecodedImageStorage::unorm8,
      ImageAlphaType::straight, ImageColorSpace::srgb);
  const auto sid_a2 = vt_make_source_identity_key(
      raw_a_copy, 127u, 73u, io::DecodedImageStorage::unorm8,
      ImageAlphaType::straight, ImageColorSpace::srgb);
  require(sid_a == sid_a2, "Source identity key should be deterministic");
  const VtPrepackedImageKey ik_base{
      .source = sid_a, .extension = 0u, .physical_tile_size = 64u, .tile_border = 2u};
  require(VtPrepackedPageKeyHash{}(VtPrepackedPageKey{.image = ik_base, .tile_x = 1u, .tile_y = 2u}) ==
              VtPrepackedPageKeyHash{}(VtPrepackedPageKey{.image = ik_base, .tile_x = 1u, .tile_y = 2u}),
          "Page key hash mismatch for equal keys");
  const auto p_base = disk.file_path_for(ik_base);
  const std::array<VtPrepackedImageKey, 8> mutated_keys{
      VtPrepackedImageKey{.source = vt_make_source_identity_key(
                              raw_b, 127u, 73u, io::DecodedImageStorage::unorm8,
                              ImageAlphaType::straight, ImageColorSpace::srgb),
                          .extension = 0u, .physical_tile_size = 64u, .tile_border = 2u},
      VtPrepackedImageKey{.source = vt_make_source_identity_key(
                              raw_a, 128u, 73u, io::DecodedImageStorage::unorm8,
                              ImageAlphaType::straight, ImageColorSpace::srgb),
                          .extension = 0u, .physical_tile_size = 64u, .tile_border = 2u},
      VtPrepackedImageKey{.source = vt_make_source_identity_key(
                              raw_a, 127u, 74u, io::DecodedImageStorage::unorm8,
                              ImageAlphaType::straight, ImageColorSpace::srgb),
                          .extension = 0u, .physical_tile_size = 64u, .tile_border = 2u},
      VtPrepackedImageKey{.source = vt_make_source_identity_key(
                              raw_a, 127u, 73u, io::DecodedImageStorage::float32,
                              ImageAlphaType::straight, ImageColorSpace::srgb),
                          .extension = 0u, .physical_tile_size = 64u, .tile_border = 2u},
      VtPrepackedImageKey{.source = vt_make_source_identity_key(
                              raw_a, 127u, 73u, io::DecodedImageStorage::unorm8,
                              ImageAlphaType::premultiplied, ImageColorSpace::srgb),
                          .extension = 0u, .physical_tile_size = 64u, .tile_border = 2u},
      VtPrepackedImageKey{.source = vt_make_source_identity_key(
                              raw_a, 127u, 73u, io::DecodedImageStorage::unorm8,
                              ImageAlphaType::straight, ImageColorSpace::data),
                          .extension = 0u, .physical_tile_size = 64u, .tile_border = 2u},
      VtPrepackedImageKey{.source = sid_a, .extension = 1u, .physical_tile_size = 64u, .tile_border = 2u},
      VtPrepackedImageKey{.source = sid_a, .extension = 0u, .physical_tile_size = 128u, .tile_border = 2u},
  };
  for (std::size_t mi = 0u; mi < mutated_keys.size(); ++mi) {
    require(!(mutated_keys[mi] == ik_base),
            "Mutated image key matched base at index " + std::to_string(mi));
    require(disk.file_path_for(mutated_keys[mi]) != p_base,
            "Mutated disk path collided at index " + std::to_string(mi));
  }
  const VtPrepackedImageKey ik_border3{
      .source = sid_a, .extension = 0u, .physical_tile_size = 64u, .tile_border = 3u};
  require(disk.file_path_for(ik_border3) != p_base,
          "Border mutation disk path collided");

  // 2. Byte-for-byte packer, memory cache, and multi-thread disk store matrix.
  constexpr std::array<std::pair<std::uint32_t, std::uint32_t>, 5> dims{
      {{127u, 73u}, {61u, 59u}, {1u, 1u}, {3u, 5u}, {131u, 257u}}};
  constexpr std::uint32_t border = 2u;

  std::vector<std::uint8_t> ref_bytes;
  std::vector<std::uint8_t> live_bytes;
  std::vector<std::uint8_t> disk_bytes;

  for (const auto [w, h] : dims) {
    std::vector<std::uint8_t> u8_pix(static_cast<std::size_t>(w) * h * 4u);
    std::vector<float> f32_pix(static_cast<std::size_t>(w) * h * 4u);
    for (std::uint32_t y = 0u; y < h; ++y) {
      for (std::uint32_t x = 0u; x < w; ++x) {
        const std::size_t i = (static_cast<std::size_t>(y) * w + x) * 4u;
        u8_pix[i + 0u] = static_cast<std::uint8_t>((x * 37u + y * 13u + 5u) & 0xffu);
        u8_pix[i + 1u] = static_cast<std::uint8_t>((x * 19u + y * 43u + 17u) & 0xffu);
        u8_pix[i + 2u] = static_cast<std::uint8_t>((x * 59u + y * 29u + 91u) & 0xffu);
        u8_pix[i + 3u] = static_cast<std::uint8_t>((x * 7u + y * 61u + 203u) & 0xffu);
        f32_pix[i + 0u] = 0.01f * static_cast<float>(u8_pix[i + 0u]);
        f32_pix[i + 1u] = 1.5f + 0.005f * static_cast<float>(u8_pix[i + 1u]);
        f32_pix[i + 2u] = 0.25f * static_cast<float>((x + y) % 17u);
        f32_pix[i + 3u] = 1.0f;
      }
    }
    const auto sid_b4 = vt_make_source_identity_key(
        u8_pix, w, h, io::DecodedImageStorage::unorm8,
        ImageAlphaType::straight, ImageColorSpace::data);
    const auto sid_f4 = vt_make_source_identity_key(
        u8_pix, w, h, io::DecodedImageStorage::float32,
        ImageAlphaType::straight, ImageColorSpace::data);

    for (const std::uint32_t P : {64u, 128u}) {
      const std::uint32_t logical = P - 2u * border;
      const std::uint32_t tiles_x = (w + logical - 1u) / logical;
      const std::uint32_t tiles_y = (h + logical - 1u) / logical;
      const std::size_t tile_texels = static_cast<std::size_t>(P) * P;
      VtPrepackedPageCache mem_cache{32ull * 1024ull * 1024ull};

      for (std::uint32_t ext = 0u; ext < 4u; ++ext) {
        const VtPrepackedImageKey ik_b4{
            .source = sid_b4, .extension = ext, .physical_tile_size = P, .tile_border = border};
        const VtPrepackedImageKey ik_f4{
            .source = sid_f4, .extension = ext, .physical_tile_size = P, .tile_border = border};
        require(disk.ensure_image_file(ik_b4, u8_pix.data(), nullptr, tiles_x, tiles_y),
                "ensure_image_file BYTE4 failed");
        require(disk.has_valid_file(ik_b4, tiles_x, tiles_y),
                "has_valid_file BYTE4 failed");
        require(disk.ensure_image_file(ik_f4, nullptr, f32_pix.data(), tiles_x, tiles_y),
                "ensure_image_file FLOAT4 failed");
        require(disk.has_valid_file(ik_f4, tiles_x, tiles_y),
                "has_valid_file FLOAT4 failed");

        const std::size_t b4_bytes = tile_texels * sizeof(luisa::uint);
        const std::size_t f4_bytes = tile_texels * sizeof(luisa::float4);
        live_bytes.resize(f4_bytes);
        disk_bytes.resize(f4_bytes);

        std::vector<VtPrepackedPageKey> keys_b4;
        for (std::uint32_t ty = 0u; ty < tiles_y; ++ty) {
          for (std::uint32_t tx = 0u; tx < tiles_x; ++tx) {
            keys_b4.push_back(VtPrepackedPageKey{
                .image = ik_b4, .tile_x = tx, .tile_y = ty});
            ref_pack_tile<4u>(u8_pix.data(), w, h, tx, ty, ext, P, logical, border,
                              ref_bytes);
            vt_pack_byte4_tile(
                u8_pix.data(), w, h, tx, ty, ext, P, logical, border,
                std::span<luisa::uint>{
                    reinterpret_cast<luisa::uint *>(live_bytes.data()),
                    tile_texels});
            require(std::memcmp(live_bytes.data(), ref_bytes.data(), b4_bytes) == 0,
                    "BYTE4 packer mismatch");
            require(disk.read_single_page(
                        keys_b4.back(), tiles_x, tiles_y,
                        std::span<std::uint8_t>{disk_bytes.data(), b4_bytes}),
                    "BYTE4 read_single_page failed");
            require(std::memcmp(disk_bytes.data(), ref_bytes.data(), b4_bytes) == 0,
                    "BYTE4 disk mismatch");

            ref_pack_tile<16u>(f32_pix.data(), w, h, tx, ty, ext, P, logical,
                               border, ref_bytes);
            vt_pack_float4_tile(
                f32_pix.data(), w, h, tx, ty, ext, P, logical, border,
                std::span<luisa::float4>{
                    reinterpret_cast<luisa::float4 *>(live_bytes.data()),
                    tile_texels});
            require(std::memcmp(live_bytes.data(), ref_bytes.data(), f4_bytes) == 0,
                    "FLOAT4 packer mismatch");
            require(disk.read_single_page(
                        VtPrepackedPageKey{.image = ik_f4, .tile_x = tx, .tile_y = ty},
                        tiles_x, tiles_y,
                        std::span<std::uint8_t>{disk_bytes.data(), f4_bytes}),
                    "FLOAT4 read_single_page failed");
            require(std::memcmp(disk_bytes.data(), ref_bytes.data(), f4_bytes) == 0,
                    "FLOAT4 disk mismatch");
          }
        }

        // Duplicate batch resolution + warm cache hit check + parallel_for disk readback.
        std::vector<VtPrepackedPageKey> dup_keys = keys_b4;
        dup_keys.push_back(keys_b4.front());
        std::vector<VtPrepackedPageCache::ResolvedTileSlot> slots;
        mem_cache.resolve_batch(dup_keys, b4_bytes, slots);
        require(!slots.front().is_hit && slots.front().fill_ptr != nullptr,
                "Expected cold cache miss fill_ptr");
        require(!slots.back().is_hit && slots.back().duplicate_of == 0,
                "Expected duplicate_of == 0 within batch");
        for (std::size_t ti = 0u; ti < keys_b4.size(); ++ti) {
          require(slots[ti].fill_ptr != nullptr, "Expected valid fill_ptr");
          vt_pack_byte4_tile(
              u8_pix.data(), w, h, keys_b4[ti].tile_x, keys_b4[ti].tile_y, ext,
              P, logical, border,
              std::span<luisa::uint>{
                  reinterpret_cast<luisa::uint *>(slots[ti].fill_ptr),
                  tile_texels});
        }
        mem_cache.unpin_batch(slots);

        std::vector<VtPrepackedPageCache::ResolvedTileSlot> hit_slots;
        mem_cache.resolve_batch(dup_keys, b4_bytes, hit_slots);
        for (std::size_t ti = 0u; ti < dup_keys.size(); ++ti) {
          require(hit_slots[ti].is_hit && hit_slots[ti].hit_ptr != nullptr,
                  "Expected warm cache hit");
          std::vector<std::uint8_t> expected;
          ref_pack_tile<4u>(u8_pix.data(), w, h, dup_keys[ti].tile_x,
                            dup_keys[ti].tile_y, ext, P, logical, border, expected);
          require(std::memcmp(hit_slots[ti].hit_ptr, expected.data(), b4_bytes) == 0,
                  "Cache hit payload mismatch");
        }
        mem_cache.unpin_batch(hit_slots);

        const std::array<std::uint32_t, 2u> idx_probe{
            static_cast<std::uint32_t>(keys_b4.size() - 1u), 0u};
        mem_cache.resolve_batch_indexed(keys_b4, idx_probe, b4_bytes, hit_slots);
        require(hit_slots.size() == 2u && hit_slots[0].is_hit && hit_slots[1].is_hit &&
                    hit_slots[0].hit_ptr == slots[keys_b4.size() - 1u].fill_ptr,
                "Indexed resolve hit mismatch");
        mem_cache.unpin_batch(hit_slots);

        // Multi-threaded read_single_page check across tiles.
        const std::size_t par_count = keys_b4.size() * 2u;
        std::vector<std::uint8_t> par_buf(par_count * b4_bytes);
        std::vector<std::uint8_t> par_ok(par_count, 0u);
        psycles::parallel_for(par_count, [&](std::size_t idx) noexcept {
          const auto &pk = keys_b4[idx % keys_b4.size()];
          par_ok[idx] = disk.read_single_page(
                            pk, tiles_x, tiles_y,
                            std::span<std::uint8_t>{
                                par_buf.data() + idx * b4_bytes, b4_bytes})
                            ? 1u
                            : 0u;
        });
        for (std::size_t idx = 0u; idx < par_count; ++idx) {
          require(par_ok[idx] == 1u, "Parallel disk read failed");
          const auto &pk = keys_b4[idx % keys_b4.size()];
          ref_pack_tile<4u>(u8_pix.data(), w, h, pk.tile_x, pk.tile_y, ext, P,
                            logical, border, ref_bytes);
          require(std::memcmp(par_buf.data() + idx * b4_bytes, ref_bytes.data(),
                              b4_bytes) == 0,
                  "Parallel disk payload mismatch");
        }
      }
    }
  }

  // 3. Bounded LRU eviction test.
  {
    const std::size_t tb = 64u * 64u * 4u;
    VtPrepackedPageCache lru_cache{2u * tb};
    std::vector<VtPrepackedPageKey> kvec;
    for (std::uint32_t i = 0u; i < 4u; ++i) {
      kvec.push_back(VtPrepackedPageKey{.image = ik_base, .tile_x = i, .tile_y = 0u});
    }
    std::vector<VtPrepackedPageCache::ResolvedTileSlot> slots;
    for (std::uint32_t i = 0u; i < 4u; ++i) {
      lru_cache.resolve_batch(std::span<const VtPrepackedPageKey>{&kvec[i], 1u}, tb,
                              slots);
      require(slots[0].fill_ptr != nullptr, "LRU test expected fill_ptr");
      std::memset(slots[0].fill_ptr, static_cast<int>(0x10u + i), tb);
      lru_cache.unpin_batch(slots);
    }
    const auto st = lru_cache.stats();
    require(st.resident_bytes <= 2u * tb && st.evictions >= 2u,
            "LRU budget/eviction invariant violated");
    const std::array<VtPrepackedPageKey, 2> probe{kvec[0], kvec[3]};
    lru_cache.resolve_batch(probe, tb, slots);
    require(!slots[0].is_hit && slots[1].is_hit,
            "Expected oldest tile evicted and newest tile hit");
    lru_cache.unpin_batch(slots);
  }
  std::cout << "  prepacked byte-for-byte, identity keys, LRU & multi-thread disk passed!\n";
}

void run_disk_layout_microbench(std::string_view out_json_path) {
  std::cout << "Running Psycles VT disk layout microbenchmark...\n";
#if defined(PSYCLES_WITH_OPENIMAGEIO)
  struct BenchDirGuard {
    std::filesystem::path dir;
    explicit BenchDirGuard(std::filesystem::path d) : dir{std::move(d)} {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
      std::filesystem::create_directories(dir, ec);
    }
    ~BenchDirGuard() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  };
  const BenchDirGuard tmp{
      std::filesystem::temp_directory_path() / "psycles_vt_disk_bench"};

  auto percentile_us = [](std::vector<double> &v, double q) -> double {
    if (v.empty()) {
      return 0.0;
    }
    std::sort(v.begin(), v.end());
    const std::size_t idx =
        std::min(v.size() - 1u,
                 static_cast<std::size_t>(q * static_cast<double>(v.size() - 1u)));
    return v[idx];
  };

  constexpr std::uint32_t P = 64u;
  constexpr std::uint32_t border = 2u;
  constexpr std::uint32_t logical = P - 2u * border;

  auto bench_vtpages_reads = [&](const VtPrepackedImageKey &img_key,
                                 std::uint32_t tx_cnt,
                                 std::uint32_t ty_cnt,
                                 std::size_t tile_bytes) {
    VtPrepackedDiskStore store{tmp.dir};
    std::vector<std::uint8_t> buf(tile_bytes);
    std::vector<double> lat_us;
    lat_us.reserve(128u);
    for (std::uint32_t i = 0u; i < 128u; ++i) {
      const VtPrepackedPageKey pk{
          .image = img_key,
          .tile_x = (i * 17u + 3u) % tx_cnt,
          .tile_y = (i * 23u + 5u) % ty_cnt};
      const auto t0 = std::chrono::steady_clock::now();
      require(store.read_single_page(pk, tx_cnt, ty_cnt, luisa::span{buf}),
              "bench_disk read_single_page failed");
      lat_us.push_back(std::chrono::duration<double, std::micro>(
                           std::chrono::steady_clock::now() - t0)
                           .count());
    }
    const double p50_us = percentile_us(lat_us, 0.50);
    const double p95_us = percentile_us(lat_us, 0.95);
    std::vector<std::uint8_t> par_buf(256u * tile_bytes);
    const auto par_t0 = std::chrono::steady_clock::now();
    psycles::parallel_for(256u, [&](std::size_t i) noexcept {
      const VtPrepackedPageKey pk{
          .image = img_key,
          .tile_x = static_cast<std::uint32_t>((i * 13u + 1u) % tx_cnt),
          .tile_y = static_cast<std::uint32_t>((i * 19u + 2u) % ty_cnt)};
      (void)store.read_single_page(
          pk, tx_cnt, ty_cnt,
          std::span<std::uint8_t>{par_buf.data() + i * tile_bytes, tile_bytes});
    });
    const double par_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - par_t0)
                              .count();
    const double par_mbs =
        (256.0 * static_cast<double>(tile_bytes) / (1024.0 * 1024.0)) /
        std::max(1e-9, par_ms / 1000.0);
    return std::array<double, 4>{p50_us, p95_us, par_ms, par_mbs};
  };

  // 1) BYTE4 2048x2048 PNG vs .vtpages
  constexpr std::uint32_t b4_w = 2048u;
  constexpr std::uint32_t b4_h = 2048u;
  std::vector<std::uint8_t> b4_pix(static_cast<std::size_t>(b4_w) * b4_h * 4u);
  for (std::uint32_t y = 0u; y < b4_h; ++y) {
    for (std::uint32_t x = 0u; x < b4_w; ++x) {
      const std::size_t idx = (static_cast<std::size_t>(y) * b4_w + x) * 4u;
      const std::uint32_t hval =
          ((x * 73856093u) ^ (y * 19349663u) ^ ((x >> 2u) * 83492791u));
      b4_pix[idx + 0u] = static_cast<std::uint8_t>((x + (hval & 0x3fu)) & 0xffu);
      b4_pix[idx + 1u] = static_cast<std::uint8_t>((y + ((hval >> 8u) & 0x3fu)) & 0xffu);
      b4_pix[idx + 2u] = static_cast<std::uint8_t>(((x ^ y) + ((hval >> 16u) & 0x3fu)) & 0xffu);
      b4_pix[idx + 3u] = 255u;
    }
  }
  const auto png_bytes = encode_png_rgba8(b4_w, b4_h, b4_pix);
  const auto png_path = tmp.dir / "tex_2048_b4.png";
  {
    std::ofstream ofs{png_path, std::ios::binary};
    ofs.write(reinterpret_cast<const char *>(png_bytes.data()),
              static_cast<std::streamsize>(png_bytes.size()));
  }
  const std::uint32_t b4_tx = (b4_w + logical - 1u) / logical;
  const std::uint32_t b4_ty = (b4_h + logical - 1u) / logical;
  const VtPrepackedImageKey b4_img_key{
      .source = vt_make_source_identity_key(
          png_bytes, b4_w, b4_h, io::DecodedImageStorage::unorm8,
          ImageAlphaType::straight, ImageColorSpace::srgb),
      .extension = 0u,
      .physical_tile_size = P,
      .tile_border = border};
  {
    VtPrepackedDiskStore init_store{tmp.dir};
    require(init_store.ensure_image_file(b4_img_key, b4_pix.data(), nullptr, b4_tx, b4_ty),
            "bench_disk ensure B4 failed");
  }
  const auto b4_vt_path = VtPrepackedDiskStore{tmp.dir}.file_path_for(b4_img_key);
  const std::uint64_t b4_png_size = std::filesystem::file_size(png_path);
  const std::uint64_t b4_vt_size = std::filesystem::file_size(b4_vt_path);

  const auto b4_dec_t0 = std::chrono::steady_clock::now();
  {
    std::ifstream ifs{png_path, std::ios::binary};
    std::vector<std::uint8_t> disk_png{std::istreambuf_iterator<char>(ifs),
                                       std::istreambuf_iterator<char>()};
    const auto dec = decode_scene_image(disk_png, "tex_2048_b4.png");
    require(dec.has_value(), "bench_disk B4 PNG decode failed");
    std::vector<luisa::uint> tmp_tile(P * P);
    vt_pack_byte4_tile(dec->unorm8_pixels.data(), b4_w, b4_h, 5u, 7u, 0u, P,
                       logical, border, luisa::span{tmp_tile});
  }
  const double b4_full_decode_pack_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - b4_dec_t0)
          .count();
  const auto b4_vt = bench_vtpages_reads(b4_img_key, b4_tx, b4_ty, P * P * 4u);

  // 2) FLOAT4 2048x1024 EXR vs .vtpages vs 64x64 Tiled EXR (none & zip)
  constexpr std::uint32_t f4_w = 2048u;
  constexpr std::uint32_t f4_h = 1024u;
  std::vector<float> f4_pix(static_cast<std::size_t>(f4_w) * f4_h * 4u);
  for (std::uint32_t y = 0u; y < f4_h; ++y) {
    for (std::uint32_t x = 0u; x < f4_w; ++x) {
      const std::size_t idx = (static_cast<std::size_t>(y) * f4_w + x) * 4u;
      const std::uint32_t hval = ((x * 2654435761u) ^ (y * 2246822519u));
      f4_pix[idx + 0u] = 0.001f * static_cast<float>((hval & 0x3ffu) + x % 31u);
      f4_pix[idx + 1u] = 0.002f * static_cast<float>(((hval >> 10u) & 0x3ffu) + y % 29u);
      f4_pix[idx + 2u] = 0.003f * static_cast<float>(((hval >> 20u) & 0x3ffu));
      f4_pix[idx + 3u] = 1.0f;
    }
  }
  const auto exr_scan_path = tmp.dir / "tex_2048_f4_scan.exr";
  const auto exr_t_none_path = tmp.dir / "tex_2048_f4_tiled_none.exr";
  const auto exr_t_zip_path = tmp.dir / "tex_2048_f4_tiled_zip.exr";
  auto write_exr_file = [&](const std::filesystem::path &path, int tw, int th,
                            const char *comp) {
    OIIO::ImageSpec spec{static_cast<int>(f4_w), static_cast<int>(f4_h), 4,
                         OIIO::TypeDesc::FLOAT};
    if (tw > 0 && th > 0) {
      spec.tile_width = tw;
      spec.tile_height = th;
    }
    spec.attribute("compression", comp);
    auto out = OIIO::ImageOutput::create(path.string());
    require(bool(out) && out->open(path.string(), spec),
            "bench_disk EXR open failed: " + path.string());
    require(out->write_image(OIIO::TypeDesc::FLOAT, f4_pix.data()),
            "bench_disk EXR write failed");
    require(out->close(), "bench_disk EXR close failed");
  };
  write_exr_file(exr_scan_path, 0, 0, "zip");
  write_exr_file(exr_t_none_path, 64, 64, "none");
  write_exr_file(exr_t_zip_path, 64, 64, "zip");

  std::vector<std::uint8_t> exr_scan_bytes;
  {
    std::ifstream ifs{exr_scan_path, std::ios::binary};
    exr_scan_bytes.assign(std::istreambuf_iterator<char>(ifs),
                          std::istreambuf_iterator<char>());
  }
  const std::uint32_t f4_tx = (f4_w + logical - 1u) / logical;
  const std::uint32_t f4_ty = (f4_h + logical - 1u) / logical;
  const VtPrepackedImageKey f4_img_key{
      .source = vt_make_source_identity_key(
          exr_scan_bytes, f4_w, f4_h, io::DecodedImageStorage::float32,
          ImageAlphaType::straight, ImageColorSpace::data),
      .extension = 0u,
      .physical_tile_size = P,
      .tile_border = border};
  {
    VtPrepackedDiskStore init_store{tmp.dir};
    require(init_store.ensure_image_file(f4_img_key, nullptr, f4_pix.data(), f4_tx, f4_ty),
            "bench_disk ensure F4 failed");
  }
  const auto f4_vt_path = VtPrepackedDiskStore{tmp.dir}.file_path_for(f4_img_key);

  const auto f4_dec_t0 = std::chrono::steady_clock::now();
  {
    auto in = OIIO::ImageInput::open(exr_scan_path.string());
    require(bool(in), "bench_disk open scanline EXR failed");
    std::vector<float> tmp_img(static_cast<std::size_t>(f4_w) * f4_h * 4u);
    require(in->read_image(0, 0, 0, 4, OIIO::TypeDesc::FLOAT, tmp_img.data()),
            "bench_disk read scanline EXR failed");
    in->close();
    std::vector<luisa::float4> tmp_tile(P * P);
    vt_pack_float4_tile(tmp_img.data(), f4_w, f4_h, 5u, 7u, 0u, P, logical,
                        border, luisa::span{tmp_tile});
  }
  const double f4_full_decode_pack_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - f4_dec_t0)
          .count();
  const auto f4_vt = bench_vtpages_reads(f4_img_key, f4_tx, f4_ty, P * P * 16u);

  auto bench_tiled_exr = [&](const std::filesystem::path &path) {
    auto in = OIIO::ImageInput::open(path.string());
    require(bool(in), "bench_disk open tiled EXR failed");
    const std::uint32_t exr_tx = f4_w / 64u;
    const std::uint32_t exr_ty = f4_h / 64u;
    std::vector<float> exr_tile(64u * 64u * 4u);
    std::vector<float> patch(128u * 128u * 4u);
    std::vector<luisa::float4> packed(P * P);
    std::vector<double> lat1_us, lat4_us;
    lat1_us.reserve(128u);
    lat4_us.reserve(128u);
    for (std::uint32_t i = 0u; i < 128u; ++i) {
      const int tx = static_cast<int>((i * 13u + 1u) % exr_tx);
      const int ty = static_cast<int>((i * 7u + 1u) % exr_ty);
      const auto t0 = std::chrono::steady_clock::now();
      require(in->read_tile(tx * 64, ty * 64, 0, OIIO::TypeDesc::FLOAT,
                            exr_tile.data()),
              "bench_disk read_tile 1x1 failed");
      lat1_us.push_back(std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - t0)
                            .count());

      const int bx = static_cast<int>((i * 13u + 1u) % (exr_tx - 1u));
      const int by = static_cast<int>((i * 7u + 1u) % (exr_ty - 1u));
      const auto r0 = std::chrono::steady_clock::now();
      for (int oy = 0; oy < 2; ++oy) {
        for (int ox = 0; ox < 2; ++ox) {
          require(in->read_tile((bx + ox) * 64, (by + oy) * 64, 0,
                                OIIO::TypeDesc::FLOAT, exr_tile.data()),
                  "bench_disk read_tile 2x2 failed");
          for (int row = 0; row < 64; ++row) {
            std::memcpy(
                patch.data() +
                    (static_cast<std::size_t>(oy * 64 + row) * 128u + ox * 64u) *
                        4u,
                exr_tile.data() + static_cast<std::size_t>(row) * 64u * 4u,
                64u * 4u * sizeof(float));
          }
        }
      }
      vt_pack_float4_tile(patch.data(), 128u, 128u, 0u, 0u, 0u, P, logical,
                          border, luisa::span{packed});
      lat4_us.push_back(std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - r0)
                            .count());
    }
    in->close();
    return std::array<double, 5>{
        static_cast<double>(std::filesystem::file_size(path)),
        percentile_us(lat1_us, 0.50),
        percentile_us(lat1_us, 0.95),
        percentile_us(lat4_us, 0.50),
        percentile_us(lat4_us, 0.95)};
  };

  const auto exr_none = bench_tiled_exr(exr_t_none_path);
  const auto exr_zip = bench_tiled_exr(exr_t_zip_path);

  std::ostringstream js;
  js << "{\n"
     << "  \"byte4_2048x2048\": {\n"
     << "    \"png_bytes\": " << b4_png_size << ",\n"
     << "    \"vtpages_bytes\": " << b4_vt_size << ",\n"
     << "    \"full_png_decode_plus_pack_ms\": " << b4_full_decode_pack_ms << ",\n"
     << "    \"vtpages_single_page_p50_us\": " << b4_vt[0] << ",\n"
     << "    \"vtpages_single_page_p95_us\": " << b4_vt[1] << ",\n"
     << "    \"vtpages_parallel_256_ms\": " << b4_vt[2] << ",\n"
     << "    \"vtpages_parallel_256_mb_s\": " << b4_vt[3] << "\n"
     << "  },\n"
     << "  \"float4_2048x1024\": {\n"
     << "    \"scanline_zip_exr_bytes\": " << std::filesystem::file_size(exr_scan_path) << ",\n"
     << "    \"vtpages_bytes\": " << std::filesystem::file_size(f4_vt_path) << ",\n"
     << "    \"full_exr_decode_plus_pack_ms\": " << f4_full_decode_pack_ms << ",\n"
     << "    \"vtpages_single_page_p50_us\": " << f4_vt[0] << ",\n"
     << "    \"vtpages_single_page_p95_us\": " << f4_vt[1] << ",\n"
     << "    \"vtpages_parallel_256_ms\": " << f4_vt[2] << ",\n"
     << "    \"vtpages_parallel_256_mb_s\": " << f4_vt[3] << ",\n"
     << "    \"tiled_exr_64_none\": {\"bytes\": " << static_cast<std::uint64_t>(exr_none[0])
     << ", \"tile1_p50_us\": " << exr_none[1] << ", \"tile1_p95_us\": " << exr_none[2]
     << ", \"tile4_repack_p50_us\": " << exr_none[3] << ", \"tile4_repack_p95_us\": " << exr_none[4] << "},\n"
     << "    \"tiled_exr_64_zip\": {\"bytes\": " << static_cast<std::uint64_t>(exr_zip[0])
     << ", \"tile1_p50_us\": " << exr_zip[1] << ", \"tile1_p95_us\": " << exr_zip[2]
     << ", \"tile4_repack_p50_us\": " << exr_zip[3] << ", \"tile4_repack_p95_us\": " << exr_zip[4] << "}\n"
     << "  }\n"
     << "}\n";
  const auto out_str = js.str();
  std::cout << out_str;
  if (!out_json_path.empty()) {
    std::ofstream ofs{std::filesystem::path{out_json_path}, std::ios::binary | std::ios::trunc};
    require(ofs.is_open(), "failed to open disk microbench output json");
    ofs << out_str;
  }
#else
  (void)out_json_path;
  throw std::runtime_error{"bench_disk requires PSYCLES_WITH_OPENIMAGEIO"};
#endif
}

void test_dstorage_integration(Device &device) {
  std::cout << "[VT Test 6] Bounded disk prepack and DStorage integration...\n";
  auto make_tex = [](std::uint32_t s, std::uint32_t salt) {
    std::vector<std::uint8_t> px(static_cast<std::size_t>(s) * s * 4u);
    for (std::uint32_t y = 0u; y < s; ++y) {
      for (std::uint32_t x = 0u; x < s; ++x) {
        const std::size_t i = (static_cast<std::size_t>(y) * s + x) * 4u;
        px[i + 0u] = static_cast<std::uint8_t>((x * 3u + y + salt * 41u) & 0xffu);
        px[i + 1u] = static_cast<std::uint8_t>((y * 5u + x * 2u + salt * 17u) & 0xffu);
        px[i + 2u] = static_cast<std::uint8_t>(((x ^ y) + salt * 73u) & 0xffu);
        px[i + 3u] = 255u;
      }
    }
    return encode_png_rgba8(s, s, px);
  };

  SceneSnapshot scene;
  scene.images.emplace(ImageId{1u}, ImageDesc{.name = "left_512.png",
                                              .color_space = ImageColorSpace::data,
                                              .alpha_type = ImageAlphaType::straight,
                                              .width = 512u,
                                              .height = 512u,
                                              .encoded_data = make_tex(512u, 1u)});
  scene.images.emplace(ImageId{2u}, ImageDesc{.name = "right_256.png",
                                              .color_space = ImageColorSpace::data,
                                              .alpha_type = ImageAlphaType::straight,
                                              .width = 256u,
                                              .height = 256u,
                                              .encoded_data = make_tex(256u, 5u)});
  scene.materials.emplace(
      MaterialId{1u}, MaterialDesc{.name = "MatLeft",
                                   .shader = make_textured_emission_shader(ImageId{1u})});
  scene.materials.emplace(
      MaterialId{2u}, MaterialDesc{.name = "MatRight",
                                   .shader = make_textured_emission_shader(ImageId{2u})});
  scene.geometries.emplace(
      GeometryId{1u}, make_quad_mesh(-1.0f, 0.0f, -1.0f, 1.0f, 0.0f, MaterialId{1u}));
  scene.geometries.emplace(
      GeometryId{2u}, make_quad_mesh(0.0f, 1.0f, -1.0f, 1.0f, 0.0f, MaterialId{2u}));
  scene.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "QuadL", .geometry = GeometryId{1u}});
  scene.instances.emplace(InstanceId{2u}, InstanceDesc{.name = "QuadR", .geometry = GeometryId{2u}});
  scene.cameras.emplace(CameraId{1u},
                        CameraDesc{.name = "Cam",
                                   .projection = CameraProjection::orthographic,
                                   .transform = translated(0.0f, 0.0f, 3.0f),
                                   .orthographic_scale = 2.0f});
  scene.active_camera = CameraId{1u};
  scene.world_sampling = WorldSampling::none;

  const TempDirGuard ds_guard{
      std::filesystem::temp_directory_path() / "psycles_vt_dstorage_int_test"};

  LuisaVirtualTextureCacheOptions base_opts{
      .enabled = true,
      .gpu_cache_budget_bytes = 256ull * 1024ull,
      .physical_tile_size = 64u,
      .prepack_mode = LuisaVirtualTexturePrepackMode::disk,
      .host_prepacked_cache_budget_bytes = 0ull,
      .prepack_disk_dir = ds_guard.dir.string(),
      .enable_async_worker = false};
  // Cold pass builds .vtpages cache files.
  VirtualTextureCacheStats cold_stats{};
  const auto cold_sink = render_test_scene(
      device, scene, LuisaPathScheduler::wavefront_staged, base_opts,
      48u, 48u, 4u, &cold_stats);
  require(cold_stats.prepack_disk_writes >= 2u,
          "Test 6 expected >= 2 .vtpages files written in warm-up");

  // Warm CPU disk prepack baseline under tiny GPU cache (forces eviction/reloads).
  VirtualTextureCacheStats off_stats{};
  const auto warm_off = render_test_scene(
      device, scene, LuisaPathScheduler::wavefront_staged, base_opts,
      48u, 48u, 4u, &off_stats);
  require(off_stats.images_decoded == 0u && off_stats.prepack_disk_reads > 0u,
          "Test 6 warm_off expected disk reads with 0 decodes");

  // Both images fit individually, never together. Force the loader to flush
  // the first decoded image before starting the second, including on CPU.
  auto bounded = base_opts;
  bounded.prepack_disk_dir = (ds_guard.dir / "bounded").string();
  bounded.prepack_warm_on_init = true;
  bounded.host_decoded_cache_budget_bytes = 512ull * 512ull * 4ull;
  bounded.host_prepacked_cache_budget_bytes = 64ull * 1024ull;
  VirtualTextureCacheStats build_stats{}, reopen_stats{};
  const auto built = render_test_scene(
      device, scene, LuisaPathScheduler::wavefront_staged, bounded,
      48u, 48u, 4u, &build_stats);
  const auto reopened = render_test_scene(
      device, scene, LuisaPathScheduler::wavefront_staged, bounded,
      48u, 48u, 4u, &reopen_stats);
  require(build_stats.images_decoded == 2u &&
              build_stats.prepack_disk_writes >= 2u &&
              build_stats.peak_host_decoded_bytes <= bounded.host_decoded_cache_budget_bytes &&
              reopen_stats.images_decoded == 0u,
          "Test 6 bounded warm init must decode once per source within budget");
  for (const auto *sink : {&built, &reopened}) {
    const auto diff = compare_combined_pass(*sink, warm_off);
    std::cout << "  warm-init decoded=" << build_stats.images_decoded
              << " peak=" << build_stats.peak_host_decoded_bytes
              << " rmse=" << diff.rmse << " max_abs=" << diff.max_abs << '\n';
    // The four samples can resume in a different order after eviction.
    require(diff.invalid_pixels == 0u &&
                diff.max_abs <= 2.0 * std::numeric_limits<float>::epsilon(),
            "Test 6 bounded warm init changed sampled pixels");
  }
  const auto single_lazy = render_test_scene(
      device, scene, LuisaPathScheduler::wavefront_staged, base_opts,
      48u, 48u, 1u);
  const auto single_warm = render_test_scene(
      device, scene, LuisaPathScheduler::wavefront_staged, bounded,
      48u, 48u, 1u);
  const auto exact = compare_combined_pass(single_lazy, single_warm);
  require(exact.invalid_pixels == 0u && exact.max_abs == 0.0,
          "Test 6 disk warm-init texels disagree for a single sample");
  if (!supports_dstorage_upload(device)) {
    std::cout << "[VT Test 6] Device has no DStorage upload support.\n";
    return;
  }

  // (a) Sync modes: staging, staging+bypass_os_cache, direct_atlas, auto_select.
  for (const auto &[label, ds_mode, bypass] : std::array{
           std::tuple{"sync_staging", LuisaVirtualTextureDStorageMode::staging, false},
           std::tuple{"sync_staging_bypass", LuisaVirtualTextureDStorageMode::staging, true},
           std::tuple{"sync_direct_atlas", LuisaVirtualTextureDStorageMode::direct_atlas, false},
           std::tuple{"sync_auto", LuisaVirtualTextureDStorageMode::auto_select, false}}) {
    auto opts = base_opts;
    opts.dstorage_mode = ds_mode;
    opts.dstorage_bypass_os_cache = bypass;
    VirtualTextureCacheStats stats{};
    const auto sink = render_test_scene(
        device, scene, LuisaPathScheduler::wavefront_staged, opts,
        48u, 48u, 4u, &stats);
    const auto diff = compare_combined_pass(sink, warm_off);
    const std::uint64_t total_ds =
        stats.dstorage_staging_reads + stats.dstorage_direct_reads;
    std::cout << "  " << label << " ds_reads=" << total_ds
              << " evicted=" << stats.tiles_evicted
              << " rmse=" << diff.rmse << '\n';
    require(stats.images_decoded == 0u && total_ds > 0u && stats.tiles_evicted > 0u,
            std::string{"Test 6 "} + label + " missing dstorage reads/evictions");
    require(diff.invalid_pixels == 0u && diff.rmse <= 1e-5,
            std::string{"Test 6 "} + label + " Combined parity failed: rmse=" +
                std::to_string(diff.rmse));
  }

  // (b) Async worker + non-zero host_prepacked_cache_budget_bytes across 2 passes
  //     (guards skip_populate against exposing unpopulated RAM cache slots on reuse).
  for (const auto &[label, ds_mode] : std::array{
           std::pair{"async_staging_skip_pop", LuisaVirtualTextureDStorageMode::staging},
           std::pair{"async_direct_skip_pop", LuisaVirtualTextureDStorageMode::direct_atlas}}) {
    auto opts = base_opts;
    opts.dstorage_mode = ds_mode;
    opts.enable_async_worker = true;
    opts.async_batch_slots = 2u;
    opts.host_prepacked_cache_budget_bytes = 256ull * 1024ull;
    VirtualTextureCacheStats s1{}, s2{};
    io::MemoryOutputSink sink2;
    const auto sink1 = render_test_scene(
        device, scene, LuisaPathScheduler::wavefront_staged, opts,
        48u, 48u, 4u, &s1, nullptr, &sink2, &s2);
    const auto d1 = compare_combined_pass(sink1, warm_off);
    const auto d2 = compare_combined_pass(sink2, warm_off);
    std::cout << "  " << label
              << " p1_ds=" << (s1.dstorage_staging_reads + s1.dstorage_direct_reads)
              << " p2_ds=" << (s2.dstorage_staging_reads + s2.dstorage_direct_reads)
              << " async_batches=" << s1.async_batches
              << " rmse1=" << d1.rmse << " rmse2=" << d2.rmse << '\n';
    require((s1.dstorage_staging_reads + s1.dstorage_direct_reads) > 0u &&
                (s2.dstorage_staging_reads + s2.dstorage_direct_reads) > 0u &&
                s1.async_batches > 0u,
            std::string{"Test 6 "} + label + " expected async batches + dstorage reads");
    require(d1.invalid_pixels == 0u && d1.rmse <= 1e-5 &&
                d2.invalid_pixels == 0u && d2.rmse <= 1e-5,
            std::string{"Test 6 "} + label + " parity failed");
  }

  // (c) Preflight + DStorage.
  {
    auto pf_off_opts = base_opts;
    pf_off_opts.enable_preflight = true;
    pf_off_opts.gpu_cache_budget_bytes = 4ull * 1024ull * 1024ull;
    VirtualTextureCacheStats pf_off_stats{};
    const auto pf_off_sink = render_test_scene(
        device, scene, LuisaPathScheduler::wavefront_staged, pf_off_opts,
        48u, 48u, 4u, &pf_off_stats);

    auto opts = pf_off_opts;
    opts.dstorage_mode = LuisaVirtualTextureDStorageMode::staging;
    VirtualTextureCacheStats pf_stats{};
    const auto pf_sink = render_test_scene(
        device, scene, LuisaPathScheduler::wavefront_staged, opts,
        48u, 48u, 4u, &pf_stats);
    const auto diff_pf = compare_combined_pass(pf_sink, pf_off_sink);
    const auto diff_cold = compare_combined_pass(pf_sink, cold_sink);
    std::cout << "  preflight+dstorage pf_loaded=" << pf_stats.preflight_tiles_loaded
              << " ds_reads=" << pf_stats.dstorage_staging_reads
              << " rmse_vs_pf_off=" << diff_pf.rmse
              << " max_abs_pf=" << diff_pf.max_abs
              << " rmse_vs_cold=" << diff_cold.rmse << '\n';
    require(pf_stats.preflight_tiles_loaded > 0u &&
                pf_stats.dstorage_staging_reads > 0u,
            "Test 6 preflight+dstorage expected preflight_tiles_loaded & ds reads");
    require(diff_pf.invalid_pixels == 0u && diff_pf.rmse <= 1e-5,
            "Test 6 preflight+dstorage vs pf_off parity failed: rmse=" +
                std::to_string(diff_pf.rmse));
    require(diff_cold.invalid_pixels == 0u && diff_cold.rmse <= 5e-5,
            "Test 6 preflight+dstorage vs cold parity failed: rmse=" +
                std::to_string(diff_cold.rmse));
  }

  // (d) Mixed cold/warm chunk: delete one .vtpages file so one texture loads via
  //     DStorage while the other decodes/packs on CPU within the same session/chunks.
  {
    std::size_t removed = 0u;
    for (const auto &entry : std::filesystem::directory_iterator(ds_guard.dir)) {
      if (entry.is_regular_file() && entry.path().extension() == ".vtpages") {
        std::filesystem::remove(entry.path());
        ++removed;
        break;
      }
    }
    require(removed == 1u, "Test 6 mixed chunk failed to remove one .vtpages file");
    auto opts = base_opts;
    opts.dstorage_mode = LuisaVirtualTextureDStorageMode::staging;
    opts.enable_async_worker = true;
    opts.async_batch_slots = 2u;
    VirtualTextureCacheStats mixed_stats{};
    const auto mixed_sink = render_test_scene(
        device, scene, LuisaPathScheduler::wavefront_staged, opts,
        48u, 48u, 4u, &mixed_stats);
    const auto diff = compare_combined_pass(mixed_sink, warm_off);
    std::cout << "  mixed_cold_warm decodes=" << mixed_stats.images_decoded
              << " writes=" << mixed_stats.prepack_disk_writes
              << " ds_reads=" << mixed_stats.dstorage_staging_reads
              << " rmse=" << diff.rmse << '\n';
    require(mixed_stats.images_decoded == 1u &&
                mixed_stats.prepack_disk_writes == 1u &&
                mixed_stats.dstorage_staging_reads > 0u,
            "Test 6 mixed_cold_warm expected 1 decode/write and dstorage reads");
    require(diff.invalid_pixels == 0u && diff.rmse <= 1e-5,
            "Test 6 mixed_cold_warm parity failed");
  }
}

void test_path_only_2d_disk_streaming(Device &device) {
  std::cout << "[VT Test 7] Path-only 2D image disk streaming (empty encoded_data)...\n";
  const TempDirGuard tmp{
      std::filesystem::temp_directory_path() / "psycles_vt_path_only_test"};
  std::filesystem::create_directories(tmp.dir);
  constexpr std::uint32_t s = 128u;
  std::vector<std::uint8_t> rgba(static_cast<std::size_t>(s) * s * 4u);
  for (std::uint32_t y = 0u; y < s; ++y) {
    for (std::uint32_t x = 0u; x < s; ++x) {
      const std::size_t idx = (static_cast<std::size_t>(y) * s + x) * 4u;
      rgba[idx + 0u] = static_cast<std::uint8_t>((x * 2u) & 0xffu);
      rgba[idx + 1u] = static_cast<std::uint8_t>((y * 2u) & 0xffu);
      rgba[idx + 2u] = static_cast<std::uint8_t>(((x + y) / 2u) & 0xffu);
      rgba[idx + 3u] = 255u;
    }
  }
  const auto encoded = encode_png_rgba8(s, s, rgba);
  const auto png_path = tmp.dir / "path_only.png";
  {
    std::ofstream ofs(png_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char *>(encoded.data()),
              static_cast<std::streamsize>(encoded.size()));
    require(bool(ofs), "failed writing path_only.png");
  }

  SceneSnapshot scene;
  scene.images.emplace(ImageId{1u}, ImageDesc{.name = "path_only.png",
                                              .source_format = "png",
                                              .color_space = ImageColorSpace::data,
                                              .alpha_type = ImageAlphaType::straight,
                                              .width = 0u,
                                              .height = 0u,
                                              .source_path = png_path.string(),
                                              .encoded_data = {}});
  scene.materials.emplace(
      MaterialId{1u},
      MaterialDesc{.name = "DiskOnlyMat",
                   .shader = make_textured_emission_shader(ImageId{1u})});
  scene.instances.emplace(
      InstanceId{1u}, InstanceDesc{.name = "Quad", .geometry = GeometryId{1u}});
  scene.cameras.emplace(
      CameraId{1u},
      CameraDesc{.name = "Cam",
                 .projection = CameraProjection::orthographic,
                 .transform = translated(0.0f, 0.0f, 3.0f),
                 .orthographic_scale = 2.0f});
  scene.active_camera = CameraId{1u};
  scene.world_sampling = WorldSampling::none;

  // Sample zero uses the center of the pixel filter table. With this 4:1
  // mapping nearly every sample lies on a half-step of an 8-bit bilinear
  // weight. Translating UVs into an atlas can round either way. Test that
  // boundary as well as a phase away from it, on the same nine pages.
  for (const auto phase : {0.0f, 1.0f / 3.0f}) {
    auto quad = make_quad_mesh(-1.0f, 1.0f, -1.0f, 1.0f, 0.0f, MaterialId{1u});
    for (auto &uv : quad.uv.values) {
      uv.x += phase / s;
      uv.y += phase / s;
    }
    scene.geometries.insert_or_assign(GeometryId{1u}, std::move(quad));
    const auto baseline = render_test_scene(
        device, scene, LuisaPathScheduler::wavefront_staged, {.enabled = false},
        32u, 32u, 1u);

    auto embedded = scene;
    auto &image = embedded.images.at(ImageId{1u});
    image.source_path.clear();
    image.encoded_data = encoded;

    for (const auto budget_b : {64ull * 1024ull * 1024ull, 128ull * 1024ull}) {
      VirtualTextureCacheStats stats{};
      LuisaVirtualTextureCacheOptions opts{
          .enabled = true,
          .gpu_cache_budget_bytes = budget_b};
      const auto vt_sink = render_test_scene(
          device, scene, LuisaPathScheduler::wavefront_staged, opts,
          32u, 32u, 1u, &stats);
      const auto from_memory = render_test_scene(
          device, embedded, LuisaPathScheduler::wavefront_staged, opts,
          32u, 32u, 1u);
      const auto source_diff = compare_combined_pass(vt_sink, from_memory);
      const auto diff = compare_combined_pass(vt_sink, baseline);
      std::cout << "  path_only budget=" << budget_b << " phase=" << phase
                << " decoded=" << stats.images_decoded
                << " loaded=" << stats.tiles_loaded
                << " evicted=" << stats.tiles_evicted
                << " rmse=" << diff.rmse << " max_abs=" << diff.max_abs
                << " embedded_max_abs=" << source_diff.max_abs << '\n';
      require(stats.virtual_images == 1u && stats.images_decoded == 1u,
              "Test 7 path-only expected 1 virtual image & 1 decode");
      require(source_diff.invalid_pixels == 0u && source_diff.max_abs == 0.0,
              "Test 7 disk and embedded PNG disagree under the same sampler");
      // At the tie, check each channel against a single filter weight step.
      // R and G change by 2/255 along one axis, B by at most 1/255 per axis.
      constexpr double step = 2.0 / (255.0 * 256.0);
      require(diff.invalid_pixels == 0u && diff.max_abs <= step + 1.0e-6,
              "Test 7 path-only difference exceeds one bilinear weight step");
      if (phase != 0.0f) {
        require(diff.rmse <= 1.0e-5, "Test 7 path-only VT parity failed");
      }
    }
  }
}

#ifdef PSYCLES_HAS_PTEX
// Ptex page preparation must overlap geometry builds even when the device
// atlas is deferred. Test the allocation boundary, not a wall-time threshold.
void test_deferred_ptex_hints(Device &device, const std::filesystem::path &path) {
  using namespace compiler::cycles_svm;
  auto stream = device.create_stream();
  const std::vector<VtProbedSceneImage> images{
      {.id = ImageId{1u}, .name = "multi.ptx", .source_path = path.string(), .is_ptex = true}};
  const std::vector<ImageBinding> handles{
      {.resource_id = 1u, .interpolation = ImageInterpolation::closest,
       .extension = ImageExtension::repeat}};
  std::vector<CyclesSvmImageBindingGpu> bindings{
      make_cycles_svm_image_binding(0u, handles[0].interpolation, handles[0].extension)};
  bindings.front().sampler |= cycles_svm_image_ptex_flag;
  const LuisaVirtualTextureCacheOptions opts{
      .enabled = true, .gpu_cache_budget_bytes = 0u, .physical_tile_size = 64u,
      .mip_mode = LuisaTextureMipMode::mip0};
  auto prepare = [&] {
    return VirtualTextureCache::create(
        device, stream, opts, images, handles, bindings, nullptr, {}, nullptr, true);
  };
  struct HintEnv {
    static int set(const char *value) {
#ifdef _WIN32
      return _putenv_s("PSYCLES_VT_HINTS_IN", value ? value : "");
#else
      return value ? setenv("PSYCLES_VT_HINTS_IN", value, 1) : unsetenv("PSYCLES_VT_HINTS_IN");
#endif
    }
    std::optional<std::string> saved;
    HintEnv() {
      if (const auto *s = std::getenv("PSYCLES_VT_HINTS_IN")) { saved = s; }
    }
    ~HintEnv() { set(saved ? saved->c_str() : nullptr); }
  } env;
  require(env.set(nullptr) == 0, "could not clear Ptex hint input");
  auto cold = prepare();
  require(cold->storage_pending() && cold->has_ptex_images(), "Ptex storage should be deferred");
  const auto &s = cold->stats();
  require(s.total_mip_pages > 0u, "missing synthetic Ptex pages");
  const std::array<std::uint32_t, 9> hint{
      0x48545650u, 1u, static_cast<std::uint32_t>(s.total_mip_pages),
      s.physical_tile_size, s.logical_tile_size, s.tile_border,
      static_cast<std::uint32_t>(opts.mip_mode), 1u, 0u};
  const auto file = path.parent_path() / "one-page.hints";
  {
    std::ofstream f(file, std::ios::binary);
    f.write(reinterpret_cast<const char *>(hint.data()), sizeof(hint));
    require(f.good(), "failed to write Ptex hint fixture");
  }
  cold->commit_storage(stream, {});
  require(!cold->storage_pending() && !cold->has_fatal_error(), "cold Ptex commit failed");
  const auto baseline = cold->stats().host_allocated_vt_bytes;
  require(env.set(file.string().c_str()) == 0, "could not set Ptex hint input");
  auto warm = prepare();
  require(warm->storage_pending() && warm->stats().gpu_allocated_atlas_bytes == 0u,
          "hint preparation allocated a device atlas too early");
  const auto reserved = warm->stats().host_allocated_vt_bytes;
  require(reserved >= 64u * 64u * 4u, "Ptex hint must start before device admission");
  warm->commit_storage(stream, {});
  require(!warm->storage_pending() && !warm->has_fatal_error() &&
              warm->stats().host_allocated_vt_bytes == baseline + reserved,
          "Ptex hints should be charged exactly once after allocation");
  // Early scene failure can destroy a pending cache before a commit.
  auto cancelled = prepare();
  require(cancelled->storage_pending(), "missing cancellable hint preparation");
}

void test_ptex_native_parity_and_eviction(Device &device) {
  std::cout << "[VT Test 8] Native Ptex multi-face/seam/tiled/gamma/sRGB + eviction test...\n";
  const TempDirGuard tmp{
      std::filesystem::temp_directory_path() / "psycles_vt_ptex_test"};
  std::filesystem::create_directories(tmp.dir);
  const auto ptx_path = tmp.dir / "synthetic_multi.ptx";

  // 6 quad faces:
  //   0: 16x16 (right edge meets face 1 left edge; top edge meets face 2 right edge rotated 90 deg)
  //   1: 16x16 (left edge meets face 0 right edge)
  //   2: 16x16 (right edge meets face 0 top edge rotated 90 deg)
  //   3: Constant face [204, 128, 51]
  //   4: 128x64 large face (spans 3x2 logical tiles of 60x60)
  //   5: 16x16 quad with flipped winding in mesh
  {
    Ptex::String err;
    Ptex::PtexWriter *w = Ptex::PtexWriter::open(
        ptx_path.string().c_str(), Ptex::mt_quad, Ptex::dt_uint8, 3, -1, 6, err,
        true);
    require(w != nullptr,
            std::string{"PtexWriter::open failed: "} + err.c_str());
    w->setBorderModes(Ptex::m_clamp, Ptex::m_clamp);

    // Face 0: bright blue on right side so seam with yellow Face 1 requires cross-face adjacency.
    {
      int adjfaces[4]{-1, 1, 2, -1};
      int adjedges[4]{0, Ptex::e_left, Ptex::e_right, 0};
      Ptex::FaceInfo fi(Ptex::Res(4, 4), adjfaces, adjedges);
      std::vector<std::uint8_t> data(16u * 16u * 3u);
      for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
          const std::size_t idx = (static_cast<std::size_t>(y) * 16u + x) * 3u;
          data[idx + 0u] = static_cast<std::uint8_t>(20 + y * 4);
          data[idx + 1u] = static_cast<std::uint8_t>(40 + x * 4);
          data[idx + 2u] = 230u;
        }
      }
      require(w->writeFace(0, fi, data.data()), "writeFace 0 failed");
    }
    // Face 1: bright yellow on left side meeting Face 0's e_right along e_left.
    {
      int adjfaces[4]{-1, -1, -1, 0};
      int adjedges[4]{0, 0, 0, Ptex::e_right};
      Ptex::FaceInfo fi(Ptex::Res(4, 4), adjfaces, adjedges);
      std::vector<std::uint8_t> data(16u * 16u * 3u);
      for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
          const std::size_t idx = (static_cast<std::size_t>(y) * 16u + x) * 3u;
          data[idx + 0u] = 240u;
          data[idx + 1u] = static_cast<std::uint8_t>(200 + y * 2);
          data[idx + 2u] = 20u;
        }
      }
      require(w->writeFace(1, fi, data.data()), "writeFace 1 failed");
    }
    // Face 2: sharp red/green gradient meeting Face 0's e_top along e_right (rotated 90 deg).
    {
      int adjfaces[4]{-1, 0, -1, -1};
      int adjedges[4]{0, Ptex::e_top, 0, 0};
      Ptex::FaceInfo fi(Ptex::Res(4, 4), adjfaces, adjedges);
      std::vector<std::uint8_t> data(16u * 16u * 3u);
      for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
          const std::size_t idx = (static_cast<std::size_t>(y) * 16u + x) * 3u;
          data[idx + 0u] = 230u;
          data[idx + 1u] = static_cast<std::uint8_t>(20 + y * 13);
          data[idx + 2u] = static_cast<std::uint8_t>(20 + (15 - x) * 10);
        }
      }
      require(w->writeFace(2, fi, data.data()), "writeFace 2 failed");
    }
    // Face 3: Constant face.
    {
      Ptex::FaceInfo fi(Ptex::Res(4, 4));
      const std::uint8_t rgb[3]{204u, 128u, 51u};
      require(w->writeConstantFace(3, fi, rgb), "writeConstantFace 3 failed");
    }
    // Face 4: 128x64 tiled face (covers multiple 64x64 VT tiles).
    {
      Ptex::FaceInfo fi(Ptex::Res(7, 6));
      std::vector<std::uint8_t> data(128u * 64u * 3u);
      for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 128; ++x) {
          const std::size_t idx = (static_cast<std::size_t>(y) * 128u + x) * 3u;
          data[idx + 0u] = static_cast<std::uint8_t>((x * 2) & 0xff);
          data[idx + 1u] = static_cast<std::uint8_t>((y * 4) & 0xff);
          data[idx + 2u] = static_cast<std::uint8_t>(64 + ((x + y) & 0x7f));
        }
      }
      require(w->writeFace(4, fi, data.data()), "writeFace 4 failed");
    }
    // Face 5: 16x16 face for flipped winding test.
    {
      Ptex::FaceInfo fi(Ptex::Res(4, 4));
      std::vector<std::uint8_t> data(16u * 16u * 3u);
      for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
          const std::size_t idx = (static_cast<std::size_t>(y) * 16u + x) * 3u;
          data[idx + 0u] = static_cast<std::uint8_t>(30 + x * 14);
          data[idx + 1u] = static_cast<std::uint8_t>(30 + y * 14);
          data[idx + 2u] = 180u;
        }
      }
      require(w->writeFace(5, fi, data.data()), "writeFace 5 failed");
    }
    require(w->close(err), std::string{"PtexWriter::close failed: "} + err.c_str());
    w->release();
  }

  auto make_ptex_shader = [&](ImageId iid, bool use_srgb, float gamma_val) {
    ShaderGraph graph;
    const auto uv = graph.add_node(node_type::uv_map, "UVMap");
    const auto p2v = graph.add_node(node_type::point_to_vector, "P2V");
    const auto tex = graph.add_node(node_type::image_texture, "PtexImg");
    require(graph.set_property(tex, "Image", SocketValue::unsigned_integer(iid.value)) &&
                graph.set_property(tex, "Interpolation", SocketValue::string("Linear")) &&
                graph.set_property(tex, "Extension", SocketValue::string("EXTEND")) &&
                graph.set_property(tex, "Projection", SocketValue::string("FLAT")) &&
                graph.set_property(tex, "ProjectionBlend", SocketValue::floating(0.0f)) &&
                graph.set_property(tex, "ColorSpace",
                                   SocketValue::string(use_srgb ? "sRGB" : "Non-Color")) &&
                graph.set_property(tex, "UnassociateAlpha", SocketValue::boolean(false)) &&
                graph.connect({uv, "UV"}, p2v, "Point") &&
                graph.connect({p2v, "Vector"}, tex, "Vector"),
            "failed configuring Ptex image node");
    const auto em = graph.add_node(node_type::emission, "Emission");
    require(graph.set_input(em, "Strength", SocketValue::floating(1.0f)), "em strength");
    if (gamma_val != 1.0f) {
      const auto gn = graph.add_node(node_type::gamma_color, "Gamma");
      require(graph.connect({tex, "Color"}, gn, "Color") &&
                  graph.set_input(gn, "Gamma", SocketValue::floating(gamma_val)) &&
                  graph.connect({gn, "Color"}, em, "Color"),
              "failed connecting gamma shader");
    } else {
      require(graph.connect({tex, "Color"}, em, "Color"), "failed connecting em");
    }
    graph.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    return graph;
  };

  auto build_multi_quad_ptex_mesh = [&](bool apply_gamma_and_srgb) {
    TriangleMeshDesc mesh;
    mesh.material_slots = apply_gamma_and_srgb
                              ? std::vector<MaterialId>{MaterialId{1u}, MaterialId{2u}}
                              : std::vector<MaterialId>{MaterialId{1u}, MaterialId{1u}};
    mesh.normals.domain = MeshAttributeDomain::corner;
    mesh.ptex_uv.domain = MeshAttributeDomain::corner;

    struct QuadSpec {
      float x0, y0, x1, y1;
      std::uint32_t face_id;
      std::uint32_t mat_slot;
      bool flip;
    };
    const std::array<QuadSpec, 6u> quads{{
        {-1.0f, -1.0f, 0.0f, 0.0f, 0u, 0u, false},   // Face 0 (bottom-left)
        {0.0f, -1.0f, 1.0f, 0.0f, 1u, 0u, false},    // Face 1 (bottom-right, meets Face 0)
        {-1.0f, 0.0f, 0.0f, 1.0f, 2u, 0u, false},    // Face 2 (top-left, meets Face 0 rotated)
        {0.0f, 0.0f, 0.5f, 0.5f, 3u, 0u, false},     // Face 3 (constant)
        {0.5f, 0.0f, 1.0f, 1.0f, 4u, 0u, false},     // Face 4 (128x64 tiled)
        {0.0f, 0.5f, 0.5f, 1.0f, 5u, 1u, true},      // Face 5 (flipped + mat slot 1)
    }};
    const std::array<Vec2f, 4u> kPtexUvs{{{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}}};
    for (const auto &q : quads) {
      const std::uint32_t bv = static_cast<std::uint32_t>(mesh.positions.size());
      mesh.positions.push_back({q.x0, q.y0, 0.0f});
      mesh.positions.push_back({q.x1, q.y0, 0.0f});
      mesh.positions.push_back({q.x1, q.y1, 0.0f});
      mesh.positions.push_back({q.x0, q.y1, 0.0f});
      const Vec3f n{0.0f, 0.0f, q.flip ? -1.0f : 1.0f};
      const std::array<std::array<std::uint32_t, 3u>, 2u> tris =
          q.flip ? std::array<std::array<std::uint32_t, 3u>, 2u>{{{0u, 2u, 1u}, {0u, 3u, 2u}}}
                 : std::array<std::array<std::uint32_t, 3u>, 2u>{{{0u, 1u, 2u}, {0u, 2u, 3u}}};
      for (std::uint32_t st = 0u; st < 2u; ++st) {
        const auto &t = tris[st];
        mesh.triangles.push_back({bv + t[0], bv + t[1], bv + t[2]});
        mesh.triangle_material_slots.push_back(q.mat_slot);
        mesh.triangle_smooth.push_back(0u);
        mesh.triangle_ptex_face_id.push_back(q.face_id);
        mesh.triangle_ptex_face_data.push_back((q.face_id << 1u) | st);
        for (int c = 0; c < 3; ++c) {
          mesh.normals.values.push_back(n);
          mesh.ptex_uv.values.push_back(kPtexUvs[t[c]]);
        }
      }
    }
    return mesh;
  };

  auto render_ptex_case = [&](const SceneSnapshot &sc,
                              LuisaTextureMipMode mip_mode,
                              bool use_vt,
                              std::uint64_t vt_budget_b,
                              VirtualTextureCacheStats *out_stats,
                              std::uint32_t res_w = 64u,
                              std::uint32_t res_h = 64u) {
    LuisaPathTracerOptions opts{
        .next_event_estimation = true,
        .enable_fast_math = true,
        .scheduler = LuisaPathScheduler::wavefront_staged,
        .wavefront_frame_capacity = 4096u,
        .virtual_texture_cache =
            {.enabled = use_vt,
             .gpu_cache_budget_bytes = vt_budget_b,
             .physical_tile_size = 64u,
             .mip_mode = mip_mode},
        .direct_texture_mip_mode = mip_mode};
    LuisaPathTracerBackend renderer{Device{device.impl_shared()}, opts};
    const auto comp = renderer.compile_scene(sc);
    for (const auto &d : comp.diagnostics) {
      std::cerr << "ptex compile diag: " << d.message << '\n';
    }
    require(comp.ok(), "Test 8 compile failed");
    RenderSettings settings;
    settings.full_extent = {res_w, res_h};
    settings.window = {.x = 0u, .y = 0u, .width = res_w, .height = res_h};
    settings.seed = 777u;
    settings.pixel_filter = PixelFilter::box;
    settings.filter_width = 1.0e-5f;
    settings.integrator.max_bounces = 1u;
    settings.passes = {{.kind = PassKind::combined, .name = "Combined", .channels = 4u}};
    auto session = renderer.create_session(*comp.scene, settings);
    require(bool(session), "Test 8 create_session failed");
    io::MemoryOutputSink sink;
    require(session->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, sink),
            "Test 8 render failed");
    if (out_stats != nullptr) {
      const auto *native = dynamic_cast<const LuisaCompiledScene *>(comp.scene.get());
      require(native != nullptr && native->data()->virtual_texture_cache, "missing VT");
      *out_stats = native->data()->virtual_texture_cache->stats();
    }
    return sink;
  };

  test_deferred_ptex_hints(device, ptx_path);

  // (a) Raw OpenPtex parity (Gamma=1.0, Non-Color) + rotated/straight seams + constant + tiled.
  {
    SceneSnapshot raw_scene;
    raw_scene.images.emplace(
        ImageId{1u}, ImageDesc{.name = "synthetic_multi.ptx",
                               .source_format = "ptex",
                               .color_space = ImageColorSpace::data,
                               .source_path = ptx_path.string()});
    raw_scene.materials.emplace(
        MaterialId{1u},
        MaterialDesc{.name = "RawPtexMat",
                     .shader = make_ptex_shader(ImageId{1u}, false, 1.0f)});
    raw_scene.geometries.emplace(
        GeometryId{1u}, build_multi_quad_ptex_mesh(false));
    raw_scene.instances.emplace(
        InstanceId{1u}, InstanceDesc{.name = "Grid", .geometry = GeometryId{1u}});
    raw_scene.cameras.emplace(
        CameraId{1u},
        CameraDesc{.name = "Cam",
                   .projection = CameraProjection::orthographic,
                   .transform = translated(0.0f, 0.0f, 3.0f),
                   .orthographic_scale = 2.0f});
    raw_scene.active_camera = CameraId{1u};
    raw_scene.world_sampling = WorldSampling::none;

    Ptex::String err;
    Ptex::PtexTexture *tx = Ptex::PtexTexture::open(ptx_path.string().c_str(), err, false);
    require(tx != nullptr, "Failed to reopen synthetic_multi.ptx");
    struct CloseTx {
      Ptex::PtexTexture *p;
      ~CloseTx() { if (p) p->release(); }
    } close_tx{tx};

    for (const auto mode : {LuisaTextureMipMode::mip0, LuisaTextureMipMode::isotropic}) {
      const auto direct_sink = render_ptex_case(raw_scene, mode, false, 0ull, nullptr);
      const auto *comb = direct_sink.find(PassKind::combined);
      require(comb != nullptr && comb->pixels.size() == 64u * 64u * 4u, "missing output");

      // Check Constant Face 3 at center of [0..0.5] x [0..0.5] -> pixel (x=40, y=24) in top-down coords:
      // Ortho [-1, 1] x [-1, 1], width=height=64 -> world x=(px+0.5)/32 - 1, world y=1 - (py+0.5)/32.
      auto check_px = [&](std::uint32_t px, std::uint32_t py, int expected_fid,
                          float fu, float fv, float tol) {
        const std::size_t off = (static_cast<std::size_t>(py) * 64u + px) * 4u;
        std::array<float, 3> ref{};
        const Ptex::PtexFilter::Options fopts(
            Ptex::PtexFilter::f_bilinear, mode == LuisaTextureMipMode::isotropic, 0.0f, false);
        const float fw = (mode == LuisaTextureMipMode::isotropic) ? (1.0f / 32.0f) : 0.0f;
        Ptex::PtexFilter::eval(tx, fopts, ref.data(), 0, 3, expected_fid, fu, fv,
                               fw, 0.0f, 0.0f, fw);
        for (int c = 0; c < 3; ++c) {
          const float got = comb->pixels[off + c];
          require(std::isfinite(got), "non-finite pixel in Ptex render");
          const float d = std::abs(got - ref[c]);
          require(d <= tol,
                  "Test 8 OpenPtex mismatch at px(" + std::to_string(px) + "," +
                      std::to_string(py) + ") face=" + std::to_string(expected_fid) +
                      " got=" + std::to_string(got) + " ref=" + std::to_string(ref[c]));
        }
      };
      // Interior Face 0 (x in [-1,0], y in [-1,0] => py in [32,63], px in [0,31]).
      check_px(16u, 48u, 0, (16.5f) / 32.0f, (15.5f) / 32.0f, 2.0e-3f);
      // Constant Face 3 (x in [0,0.5], y in [0,0.5] => px in [32,47], py in [16,31]).
      check_px(40u, 24u, 3, 0.5f, 0.5f, 1.0e-3f);
      // Cross-face straight seam Face 0 <-> Face 1 at px=31..32, py=48: u_face0 ~ 1.0.
      check_px(31u, 48u, 0, 31.5f / 32.0f, 15.5f / 32.0f, 5.0e-3f);
      // Cross-face rotated seam Face 0 <-> Face 2 at py=32 (y=0), px=16: v_face0 ~ 1.0.
      check_px(16u, 32u, 0, 16.5f / 32.0f, 31.5f / 32.0f, 5.0e-3f);

      // VT Off vs VT On Generous vs VT On Tiny Evicting (64 KiB = 4 slots -> must evict).
      VirtualTextureCacheStats gen_stats{};
      const auto vt_gen =
          render_ptex_case(raw_scene, mode, true, 16ull * 1024ull * 1024ull, &gen_stats);
      const auto diff_gen = compare_combined_pass(vt_gen, direct_sink);

      VirtualTextureCacheStats evict_stats{};
      const auto vt_evict =
          render_ptex_case(raw_scene, mode, true, 64ull * 1024ull, &evict_stats);
      const auto diff_evict = compare_combined_pass(vt_evict, direct_sink);

      std::cout << "  raw mode=" << (mode == LuisaTextureMipMode::isotropic ? "iso" : "mip0")
                << " gen_loaded=" << gen_stats.tiles_loaded
                << " gen_rmse=" << diff_gen.rmse
                << " tiny_loaded=" << evict_stats.tiles_loaded
                << " tiny_evicted=" << evict_stats.tiles_evicted
                << " tiny_rmse=" << diff_evict.rmse << '\n';
      require(gen_stats.tiles_loaded > 0u && diff_gen.invalid_pixels == 0u &&
                  diff_gen.rmse <= 1.0e-5,
              "Test 8 generous VT parity failed");
      if (mode == LuisaTextureMipMode::mip0) {
        require(evict_stats.tiles_evicted > 0u,
                "Test 8 mip0 expected eviction at 64 KiB");
      }
      require(diff_evict.invalid_pixels == 0u && diff_evict.rmse <= 1.0e-5,
              "Test 8 tiny eviction VT parity failed");
      if (mode == LuisaTextureMipMode::isotropic) {
        VirtualTextureCacheStats evict_hi_stats{};
        const auto direct_hi =
            render_ptex_case(raw_scene, mode, false, 0ull, nullptr, 320u, 320u);
        const auto vt_evict_hi =
            render_ptex_case(raw_scene, mode, true, 64ull * 1024ull, &evict_hi_stats, 320u, 320u);
        const auto diff_hi = compare_combined_pass(vt_evict_hi, direct_hi);
        std::cout << "  raw mode=iso_320x320 tiny_loaded=" << evict_hi_stats.tiles_loaded
                  << " tiny_evicted=" << evict_hi_stats.tiles_evicted
                  << " tiny_rmse=" << diff_hi.rmse << '\n';
        require(evict_hi_stats.tiles_evicted > 0u && diff_hi.invalid_pixels == 0u &&
                    diff_hi.rmse <= 1.0e-5,
                "Test 8 iso 320x320 eviction VT parity failed");
      }
    }
  }

  // (b) Composed Gamma(2.2) + sRGB material test + flipped winding quad.
  {
    SceneSnapshot col_scene;
    col_scene.images.emplace(
        ImageId{1u}, ImageDesc{.name = "synthetic_data.ptx",
                               .source_format = "ptex",
                               .color_space = ImageColorSpace::data,
                               .source_path = ptx_path.string()});
    col_scene.images.emplace(
        ImageId{2u}, ImageDesc{.name = "synthetic_srgb.ptx",
                               .source_format = "ptex",
                               .color_space = ImageColorSpace::srgb,
                               .source_path = ptx_path.string()});
    col_scene.materials.emplace(
        MaterialId{1u},
        MaterialDesc{.name = "Gamma22Mat",
                     .shader = make_ptex_shader(ImageId{1u}, false, 2.2f)});
    col_scene.materials.emplace(
        MaterialId{2u},
        MaterialDesc{.name = "SrgbMat",
                     .shader = make_ptex_shader(ImageId{2u}, true, 1.0f)});
    col_scene.geometries.emplace(
        GeometryId{1u}, build_multi_quad_ptex_mesh(true));
    col_scene.instances.emplace(
        InstanceId{1u}, InstanceDesc{.name = "Grid", .geometry = GeometryId{1u}});
    col_scene.cameras.emplace(
        CameraId{1u},
        CameraDesc{.name = "Cam",
                   .projection = CameraProjection::orthographic,
                   .transform = translated(0.0f, 0.0f, 3.0f),
                   .orthographic_scale = 2.0f});
    col_scene.active_camera = CameraId{1u};
    col_scene.world_sampling = WorldSampling::none;

    const auto direct_sink =
        render_ptex_case(col_scene, LuisaTextureMipMode::mip0, false, 0ull, nullptr);
    VirtualTextureCacheStats vt_stats{};
    const auto vt_sink =
        render_ptex_case(col_scene, LuisaTextureMipMode::mip0, true, 64ull * 1024ull, &vt_stats);
    const auto diff = compare_combined_pass(vt_sink, direct_sink);
    const auto *comb = direct_sink.find(PassKind::combined);
    require(comb != nullptr, "missing col_scene output");
    // Constant Face 3 = (204/255, 128/255, 51/255) ^ 2.2
    const std::size_t off_c = (24u * 64u + 40u) * 4u;
    for (int c = 0; c < 3; ++c) {
      const float base = (c == 0) ? (204.0f / 255.0f) : ((c == 1) ? (128.0f / 255.0f) : (51.0f / 255.0f));
      const float expected = std::pow(base, 2.2f);
      require(std::abs(comb->pixels[off_c + c] - expected) <= 1.0e-3f,
              "Test 8 Gamma(2.2) check failed");
    }
    std::cout << "  gamma22+srgb+flipped vt_evicted=" << vt_stats.tiles_evicted
              << " vt_vs_direct_rmse=" << diff.rmse << '\n';
    require(diff.invalid_pixels == 0u && diff.rmse <= 1.0e-5,
            "Test 8 gamma+srgb VT parity failed");
  }
}

void test_analytic_ptex_lod_and_resolution_doubling(Device &device) {
  std::cout << "[VT Test 9] Analytic Ptex LOD + independent OpenPtex + mirror + subdiv + res doubling...\n";
  const TempDirGuard tmp_guard{
      std::filesystem::temp_directory_path() / "psycles_vt_ptex_analytic_lod_test"};
  std::filesystem::create_directories(tmp_guard.dir);
  const std::filesystem::path ptx_path = tmp_guard.dir / "analytic_lod_test.ptx";

  // Author 5 Ptex faces with varied & rectangular dimensions + distinct patterns:
  //   0: 256x64   (rectangular landscape)
  //   1: 64x256   (rectangular portrait, placed at grazing angle)
  //   2: 512x512  (large square, subdivided 4x4 curved dome)
  //   3: 32x32    (small shelf-packed face)
  //   4: 256x256  (reflected face behind camera-invisible mask, hit via mirror bounce)
  struct FaceDim {
    int ulog2;
    int vlog2;
  };
  const std::array<FaceDim, 5u> face_dims{{{8, 6}, {6, 8}, {9, 9}, {5, 5}, {8, 8}}};
  {
    Ptex::String err;
    Ptex::PtexWriter *w = Ptex::PtexWriter::open(
        ptx_path.string().c_str(), Ptex::mt_quad, Ptex::dt_uint8, 3, -1, 5, err,
        true);
    require(w != nullptr, std::string{"Test 9 PtexWriter::open failed: "} + err.c_str());
    w->setBorderModes(Ptex::m_clamp, Ptex::m_clamp);
    for (int f = 0; f < 5; ++f) {
      const int ulog2 = face_dims[static_cast<std::size_t>(f)].ulog2;
      const int vlog2 = face_dims[static_cast<std::size_t>(f)].vlog2;
      const int fw = 1 << ulog2;
      const int fh = 1 << vlog2;
      std::vector<std::uint8_t> buf(static_cast<std::size_t>(fw) * fh * 3u);
      for (int y = 0; y < fh; ++y) {
        for (int x = 0; x < fw; ++x) {
          const float fx = (static_cast<float>(x) + 0.5f) / static_cast<float>(fw);
          const float fy = (static_cast<float>(y) + 0.5f) / static_cast<float>(fh);
          const float hi_u = ((x & 1) != 0) ? 0.85f : 0.15f;
          const float hi_v = (((y >> 1) & 1) != 0) ? 0.85f : 0.15f;
          const float mid_c = (((x >> 2) ^ (y >> 2)) & 1) != 0 ? 0.8f : 0.2f;
          float r = 0.0f, g = 0.0f, b = 0.0f;
          if (f == 0) {
            r = 0.2f + 0.6f * fx;
            g = hi_u;
            b = mid_c * (1.0f - 0.5f * fy);
          } else if (f == 1) {
            r = hi_u * 0.7f + 0.15f;
            g = hi_v * 0.7f + 0.15f;
            b = 0.3f + 0.5f * mid_c;
          } else if (f == 2) {
            r = mid_c * 0.6f + 0.3f * hi_u;
            g = 0.25f + 0.5f * fx + 0.2f * hi_v;
            b = 0.25f + 0.5f * fy;
          } else if (f == 3) {
            r = (((x >> 1) ^ (y >> 1)) & 1) ? 0.9f : 0.2f;
            g = 0.6f * fy + 0.2f;
            b = 0.7f * fx + 0.15f;
          } else {
            r = 0.35f + 0.5f * std::sin(fx * 18.0f) * 0.5f + 0.2f * hi_u;
            g = 0.45f + 0.4f * std::cos(fy * 14.0f) * 0.5f;
            b = 0.65f * mid_c + 0.2f;
          }
          const std::size_t off = (static_cast<std::size_t>(y) * fw + x) * 3u;
          buf[off + 0u] = static_cast<std::uint8_t>(std::clamp(r, 0.0f, 1.0f) * 255.0f + 0.5f);
          buf[off + 1u] = static_cast<std::uint8_t>(std::clamp(g, 0.0f, 1.0f) * 255.0f + 0.5f);
          buf[off + 2u] = static_cast<std::uint8_t>(std::clamp(b, 0.0f, 1.0f) * 255.0f + 0.5f);
        }
      }
      const Ptex::FaceInfo fi(Ptex::Res(static_cast<int8_t>(ulog2), static_cast<int8_t>(vlog2)));
      require(w->writeFace(f, fi, buf.data(), 0), "Test 9 writeFace failed");
    }
    require(w->close(err), std::string{"Test 9 PtexWriter::close failed: "} + err.c_str());
    w->release();
  }

  auto make_ptex_emissive = [&](ImageId iid) {
    ShaderGraph g;
    const auto uv = g.add_node(node_type::uv_map, "UV");
    const auto p2v = g.add_node(node_type::point_to_vector, "P2V");
    const auto tex = g.add_node(node_type::image_texture, "Tex");
    const auto em = g.add_node(node_type::emission, "Em");
    require(g.set_property(tex, "Image", SocketValue::unsigned_integer(iid.value)) &&
                g.set_property(tex, "Interpolation", SocketValue::string("Linear")) &&
                g.set_property(tex, "Extension", SocketValue::string("EXTEND")) &&
                g.set_property(tex, "Projection", SocketValue::string("FLAT")) &&
                g.set_property(tex, "ProjectionBlend", SocketValue::floating(0.0f)) &&
                g.set_property(tex, "ColorSpace", SocketValue::string("Non-Color")) &&
                g.set_property(tex, "UnassociateAlpha", SocketValue::boolean(false)) &&
                g.connect({uv, "UV"}, p2v, "Point") &&
                g.connect({p2v, "Vector"}, tex, "Vector") &&
                g.connect({tex, "Color"}, em, "Color") &&
                g.set_input(em, "Strength", SocketValue::floating(1.0f)),
            "Test 9 emissive shader build failed");
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    return g;
  };
  auto make_mirror_mat = [&]() {
    ShaderGraph mirror;
    const auto gl = mirror.add_node(node_type::glossy_bsdf, "MirrorGlossy");
    require(mirror.set_property(gl, "Distribution", SocketValue::string("GGX")) &&
                mirror.set_input(gl, "Color", SocketValue::color({1.0f, 1.0f, 1.0f})) &&
                mirror.set_input(gl, "Roughness", SocketValue::floating(0.0f)),
            "Test 9 mirror shader failed");
    mirror.set_root(ShaderDomain::surface, OutputRef{gl, "Closure"});
    return mirror;
  };

  struct CpuTri {
    Vec3f v0, v1, v2;
    Vec2f uv0, uv1, uv2;
    std::uint32_t face_id;
  };
  std::vector<CpuTri> primary_cpu_tris;

  auto append_patch = [&](TriangleMeshDesc &mesh, const Vec3f &p00, const Vec3f &p10,
                          const Vec3f &p11, const Vec3f &p01, std::uint32_t face_id,
                          std::uint32_t mat_slot, int subdiv_n, float dome_z,
                          bool record_primary) {
    mesh.normals.domain = MeshAttributeDomain::corner;
    mesh.ptex_uv.domain = MeshAttributeDomain::corner;
    auto eval_p = [&](float u, float v) -> Vec3f {
      const float b00 = (1.0f - u) * (1.0f - v);
      const float b10 = u * (1.0f - v);
      const float b11 = u * v;
      const float b01 = (1.0f - u) * v;
      const float bulge = dome_z * std::sin(u * 3.14159265f) * std::sin(v * 3.14159265f);
      return {b00 * p00.x + b10 * p10.x + b11 * p11.x + b01 * p01.x,
              b00 * p00.y + b10 * p10.y + b11 * p11.y + b01 * p01.y,
              b00 * p00.z + b10 * p10.z + b11 * p11.z + b01 * p01.z + bulge};
    };
    const int n = std::max(subdiv_n, 1);
    const std::uint32_t v_base = static_cast<std::uint32_t>(mesh.positions.size());
    for (int j = 0; j <= n; ++j) {
      const float v = static_cast<float>(j) / static_cast<float>(n);
      for (int i = 0; i <= n; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(n);
        mesh.positions.push_back(eval_p(u, v));
      }
    }
    const std::uint32_t stride = static_cast<std::uint32_t>(n + 1);
    for (int j = 0; j < n; ++j) {
      const float v0 = static_cast<float>(j) / static_cast<float>(n);
      const float v1 = static_cast<float>(j + 1) / static_cast<float>(n);
      for (int i = 0; i < n; ++i) {
        const float u0 = static_cast<float>(i) / static_cast<float>(n);
        const float u1 = static_cast<float>(i + 1) / static_cast<float>(n);
        const std::uint32_t i00 = v_base + static_cast<std::uint32_t>(j) * stride + static_cast<std::uint32_t>(i);
        const std::uint32_t i10 = i00 + 1u;
        const std::uint32_t i01 = i00 + stride;
        const std::uint32_t i11 = i01 + 1u;
        const Vec2f uv00{u0, v0}, uv10{u1, v0}, uv11{u1, v1}, uv01{u0, v1};
        const std::array<std::uint32_t, 3u> t_ids[2]{{i00, i10, i11}, {i00, i11, i01}};
        const std::array<Vec2f, 3u> t_uvs[2]{{uv00, uv10, uv11}, {uv00, uv11, uv01}};
        for (int s = 0; s < 2; ++s) {
          const auto &ti = t_ids[s];
          const auto &tu = t_uvs[s];
          mesh.triangles.push_back({ti[0], ti[1], ti[2]});
          mesh.triangle_material_slots.push_back(mat_slot);
          mesh.triangle_smooth.push_back(0u);
          mesh.triangle_ptex_face_id.push_back(face_id);
          mesh.triangle_ptex_face_data.push_back((face_id << 1u) | static_cast<std::uint32_t>(s));
          const Vec3f &va = mesh.positions[ti[0]];
          const Vec3f &vb = mesh.positions[ti[1]];
          const Vec3f &vc = mesh.positions[ti[2]];
          const Vec3f e1{vb.x - va.x, vb.y - va.y, vb.z - va.z};
          const Vec3f e2{vc.x - va.x, vc.y - va.y, vc.z - va.z};
          const Vec3f cx{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
          const float len = std::max(std::sqrt(cx.x * cx.x + cx.y * cx.y + cx.z * cx.z), 1e-12f);
          const Vec3f nrm{cx.x / len, cx.y / len, cx.z / len};
          for (int k = 0; k < 3; ++k) {
            mesh.normals.values.push_back(nrm);
            mesh.ptex_uv.values.push_back(tu[k]);
          }
          if (record_primary) {
            primary_cpu_tris.push_back({va, vb, vc, tu[0], tu[1], tu[2], face_id});
          }
        }
      }
    }
  };

  SceneSnapshot scene;
  scene.images.emplace(
      ImageId{1u}, ImageDesc{.name = "analytic_lod_test.ptx",
                             .source_format = "ptex",
                             .color_space = ImageColorSpace::data,
                             .source_path = ptx_path.string()});
  scene.materials.emplace(
      MaterialId{1u}, MaterialDesc{.name = "PtexEmissive", .shader = make_ptex_emissive(ImageId{1u})});
  scene.materials.emplace(
      MaterialId{2u}, MaterialDesc{.name = "MirrorMat", .shader = make_mirror_mat()});

  TriangleMeshDesc primary_mesh;
  primary_mesh.material_slots = {MaterialId{1u}};
  // Face 0 (256x64): top-left rectangular quad
  append_patch(primary_mesh, {-1.40f, 0.15f, -2.4f}, {-0.15f, 0.15f, -2.4f},
               {-0.15f, 0.95f, -2.4f}, {-1.40f, 0.95f, -2.4f}, 0u, 0u, 1, 0.0f, true);
  // Face 1 (64x256): top-right grazing quad (~63 deg around X, raw_aniso ~5 within max_aniso=8)
  append_patch(primary_mesh, {0.15f, 0.18f, -1.95f}, {1.45f, 0.18f, -1.95f},
               {1.45f, 0.92f, -2.95f}, {0.15f, 0.92f, -2.95f}, 1u, 0u, 1, 0.0f, true);
  // Face 2 (512x512): bottom-left 4x4 Catmull-Clark subdivided curved dome patch
  append_patch(primary_mesh, {-1.45f, -1.00f, -2.6f}, {-0.20f, -1.00f, -2.6f},
               {-0.20f, -0.10f, -2.6f}, {-1.45f, -0.10f, -2.6f}, 2u, 0u, 4, 0.15f, true);
  // Face 3 (32x32): bottom-center small shelf-packed face
  append_patch(primary_mesh, {-0.15f, -0.95f, -2.1f}, {0.42f, -0.95f, -2.1f},
               {0.42f, -0.25f, -2.1f}, {-0.15f, -0.25f, -2.1f}, 3u, 0u, 1, 0.0f, true);
  scene.geometries.emplace(GeometryId{1u}, std::move(primary_mesh));
  scene.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "PrimaryPatches", .geometry = GeometryId{1u}});

  // Planar mirror bottom-right tilted ~30 deg around Y reflecting rays toward (-X, +Z) onto Face 4.
  TriangleMeshDesc mirror_mesh;
  mirror_mesh.material_slots = {MaterialId{2u}};
  append_patch(mirror_mesh, {-0.45f, -0.45f, 0.0f}, {0.45f, -0.45f, 0.0f},
               {0.45f, 0.45f, 0.0f}, {-0.45f, 0.45f, 0.0f}, 0u, 0u, 1, 0.0f, false);
  scene.geometries.emplace(GeometryId{2u}, std::move(mirror_mesh));
  scene.instances.emplace(
      InstanceId{2u},
      InstanceDesc{.name = "Mirror",
                   .geometry = GeometryId{2u},
                   .transform = rotated_y_translated(-0.55f, 0.92f, -0.55f, -2.20f)});

  // Face 4 (256x256): camera-invisible reflected target placed along mirror reflection direction.
  TriangleMeshDesc refl_mesh;
  refl_mesh.material_slots = {MaterialId{1u}};
  append_patch(refl_mesh, {-2.2f, -2.2f, 0.0f}, {2.2f, -2.2f, 0.0f},
               {2.2f, 2.2f, 0.0f}, {-2.2f, 2.2f, 0.0f}, 4u, 0u, 1, 0.0f, false);
  scene.geometries.emplace(GeometryId{3u}, std::move(refl_mesh));
  scene.instances.emplace(
      InstanceId{3u},
      InstanceDesc{.name = "ReflectedFace4",
                   .geometry = GeometryId{3u},
                   .transform = rotated_y_translated(1.25f, -0.60f, -0.80f, -1.10f),
                   .visibility_mask =
                       all_ray_visibility & ~visibility_bit(RayVisibility::camera)});

  const CameraDesc cam{
      .name = "Cam",
      .projection = CameraProjection::perspective,
      .transform = translated(0.0f, 0.0f, 0.0f),
      .horizontal_field_of_view = 1.04719755f, // 60 deg
      .sensor_fit = CameraSensorFit::horizontal,
      .near_clip = 0.05f,
      .far_clip = 100.0f};
  scene.cameras.emplace(CameraId{1u}, cam);
  scene.active_camera = CameraId{1u};
  scene.world_sampling = WorldSampling::none;

  // Independent CPU neighboring-ray Ptex::PtexFilter::eval reference over primary_cpu_tris (Faces 0..3),
  // plus 8x8 supersampled mip0 pixel-footprint ground truth (rgb_gt).
  struct CpuRefImage {
    std::vector<Vec3f> rgb;
    std::vector<Vec3f> rgb_gt;
    std::vector<std::int32_t> face_id;
  };
  auto build_independent_ref = [&](std::uint32_t w, std::uint32_t h) -> CpuRefImage {
    CpuRefImage out;
    out.rgb.resize(static_cast<std::size_t>(w) * h, {0.0f, 0.0f, 0.0f});
    out.rgb_gt.resize(static_cast<std::size_t>(w) * h, {0.0f, 0.0f, 0.0f});
    out.face_id.resize(static_cast<std::size_t>(w) * h, -1);
    const auto proj = make_cycles_camera_projection(cam, w, h);
    auto dot3 = [](const Vec3f &a, const Vec3f &b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
    auto cross3 = [](const Vec3f &a, const Vec3f &b) -> Vec3f {
      return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    };
    auto norm3 = [&](const Vec3f &v) -> Vec3f {
      const float l = std::sqrt(std::max(dot3(v, v), 1e-24f));
      return {v.x / l, v.y / l, v.z / l};
    };
    auto xform_persp = [](const Mat4f &m, float rx, float ry) -> Vec3f {
      const auto &e = m.elements;
      auto drow = [&](int r) { return rx * e[0 + r] + ry * e[4 + r] + e[12 + r]; };
      const float wv = drow(3);
      return (wv != 0.0f) ? Vec3f{drow(0) / wv, drow(1) / wv, drow(2) / wv} : Vec3f{};
    };
    auto cam_dir = [&](float rx, float ry) -> Vec3f {
      const Vec3f pc = xform_persp(proj.raster_to_camera, rx, ry);
      return norm3({pc.x, pc.y, -pc.z});
    };
    Ptex::String perr;
    Ptex::PtexTexture *tx = Ptex::PtexTexture::open(ptx_path.string().c_str(), perr, false);
    require(tx != nullptr, std::string{"Test 9 independent open failed: "} + perr.c_str());
    const Ptex::PtexFilter::Options fopts(Ptex::PtexFilter::f_bilinear, true, 0.0f, false);
    const Ptex::PtexFilter::Options gt_opts(Ptex::PtexFilter::f_bilinear, false, 0.0f, false);
    for (std::uint32_t py = 0u; py < h; ++py) {
      const float cy = static_cast<float>(h - 1u - py) + 0.5f;
      for (std::uint32_t px = 0u; px < w; ++px) {
        const float cx = static_cast<float>(px) + 0.5f;
        const Vec3f dir = cam_dir(cx, cy);
        float best_t = 1e20f;
        float best_u = 0.0f, best_v = 0.0f;
        std::size_t best_idx = ~std::size_t{0u};
        for (std::size_t ti = 0u; ti < primary_cpu_tris.size(); ++ti) {
          const auto &tr = primary_cpu_tris[ti];
          const Vec3f e1{tr.v1.x - tr.v0.x, tr.v1.y - tr.v0.y, tr.v1.z - tr.v0.z};
          const Vec3f e2{tr.v2.x - tr.v0.x, tr.v2.y - tr.v0.y, tr.v2.z - tr.v0.z};
          const Vec3f pvec = cross3(dir, e2);
          const float det = dot3(e1, pvec);
          if (std::abs(det) < 1e-12f) continue;
          const float inv_d = 1.0f / det;
          const Vec3f tvec{-tr.v0.x, -tr.v0.y, -tr.v0.z};
          const float u = dot3(tvec, pvec) * inv_d;
          if (u < -1e-5f || u > 1.00001f) continue;
          const Vec3f qvec = cross3(tvec, e1);
          const float v = dot3(dir, qvec) * inv_d;
          if (v < -1e-5f || u + v > 1.00001f) continue;
          const float t = dot3(e2, qvec) * inv_d;
          if (t > 0.05f && t < best_t) {
            best_t = t; best_u = u; best_v = v; best_idx = ti;
          }
        }
        if (best_idx == ~std::size_t{0u}) continue;
        const auto &tr = primary_cpu_tris[best_idx];
        const Vec3f e1{tr.v1.x - tr.v0.x, tr.v1.y - tr.v0.y, tr.v1.z - tr.v0.z};
        const Vec3f e2{tr.v2.x - tr.v0.x, tr.v2.y - tr.v0.y, tr.v2.z - tr.v0.z};
        const Vec3f ng = cross3(e1, e2);
        const float ng2 = dot3(ng, ng);
        auto plane_uv = [&](float rx, float ry) -> Vec2f {
          const Vec3f nd = cam_dir(rx, ry);
          const float denom = dot3(nd, ng);
          const float t_p = dot3(tr.v0, ng) / denom;
          const Vec3f delta{t_p * nd.x - tr.v0.x, t_p * nd.y - tr.v0.y, t_p * nd.z - tr.v0.z};
          const float ub = dot3(cross3(delta, e2), ng) / ng2;
          const float vb = dot3(cross3(e1, delta), ng) / ng2;
          const float wb = 1.0f - ub - vb;
          return {wb * tr.uv0.x + ub * tr.uv1.x + vb * tr.uv2.x,
                  wb * tr.uv0.y + ub * tr.uv1.y + vb * tr.uv2.y};
        };
        const Vec2f uv_c = {(1.0f - best_u - best_v) * tr.uv0.x + best_u * tr.uv1.x + best_v * tr.uv2.x,
                            (1.0f - best_u - best_v) * tr.uv0.y + best_u * tr.uv1.y + best_v * tr.uv2.y};
        const Vec2f uv_xm = plane_uv(cx - 0.5f, cy), uv_xp = plane_uv(cx + 0.5f, cy);
        const Vec2f uv_ym = plane_uv(cx, cy - 0.5f), uv_yp = plane_uv(cx, cy + 0.5f);
        std::array<float, 4> fval{};
        Ptex::PtexFilter::eval(
            tx, fopts, fval.data(), 0, 3, static_cast<int>(tr.face_id),
            std::clamp(uv_c.x, 0.0f, 1.0f), std::clamp(uv_c.y, 0.0f, 1.0f),
            uv_xp.x - uv_xm.x, uv_xp.y - uv_xm.y,
            uv_yp.x - uv_ym.x, uv_yp.y - uv_ym.y);
        double gt_r = 0.0, gt_g = 0.0, gt_b = 0.0;
        for (int sy = 0; sy < 8; ++sy) {
          for (int sx = 0; sx < 8; ++sx) {
            const float srx = cx - 0.5f + (static_cast<float>(sx) + 0.5f) / 8.0f;
            const float sry = cy - 0.5f + (static_cast<float>(sy) + 0.5f) / 8.0f;
            const Vec2f suv = plane_uv(srx, sry);
            std::array<float, 4> gt_s{};
            Ptex::PtexFilter::eval(
                tx, gt_opts, gt_s.data(), 0, 3, static_cast<int>(tr.face_id),
                std::clamp(suv.x, 0.0f, 1.0f), std::clamp(suv.y, 0.0f, 1.0f),
                0.0f, 0.0f, 0.0f, 0.0f);
            gt_r += gt_s[0];
            gt_g += gt_s[1];
            gt_b += gt_s[2];
          }
        }
        const std::size_t pi = static_cast<std::size_t>(py) * w + px;
        out.rgb[pi] = {fval[0], fval[1], fval[2]};
        out.rgb_gt[pi] = {static_cast<float>(gt_r / 64.0),
                          static_cast<float>(gt_g / 64.0),
                          static_cast<float>(gt_b / 64.0)};
        out.face_id[pi] = static_cast<std::int32_t>(tr.face_id);
      }
    }
    tx->release();
    return out;
  };

  struct RunRes {
    io::MemoryOutputSink sink;
    LuisaTextureLodTelemetry lod;
  };
  auto run_arm = [&](LuisaTextureMipMode mip_mode, bool use_vt, bool legacy_lod,
                     std::uint32_t max_aniso, std::uint32_t w, std::uint32_t h) -> RunRes {
    RunRes res;
    LuisaPathTracerOptions opts{
        .next_event_estimation = true,
        .enable_fast_math = true,
        .scheduler = LuisaPathScheduler::wavefront_staged,
        .wavefront_frame_capacity = 8192u,
        .virtual_texture_cache =
            {.enabled = use_vt,
             .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
             .physical_tile_size = 64u,
             .mip_mode = mip_mode,
             .ptex_max_anisotropy = max_aniso,
             .ptex_legacy_compact_derivatives = legacy_lod},
        .direct_texture_mip_mode = mip_mode,
        .ptex_max_anisotropy = max_aniso,
        .ptex_legacy_compact_derivatives = legacy_lod,
        .texture_lod_telemetry = LuisaTextureLodTelemetryRequest{
            .capture_per_pixel = true,
            .callback = [&](const LuisaTextureLodTelemetry &t) { res.lod = t; }}};
    LuisaPathTracerBackend renderer{Device{device.impl_shared()}, opts};
    const auto comp = renderer.compile_scene(scene);
    require(comp.ok(), "Test 9 compile failed");
    RenderSettings settings;
    settings.full_extent = {w, h};
    settings.window = {.x = 0u, .y = 0u, .width = w, .height = h};
    settings.seed = 4242u;
    settings.pixel_filter = PixelFilter::box;
    settings.filter_width = 1.0e-5f;
    settings.integrator.max_bounces = 2u;
    settings.integrator.glossy_bounces = 2u;
    settings.passes = {{.kind = PassKind::combined, .name = "Combined", .channels = 4u}};
    auto session = renderer.create_session(*comp.scene, settings);
    require(bool(session), "Test 9 create_session failed");
    require(session->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, res.sink),
            "Test 9 render failed");
    return res;
  };

  constexpr std::uint32_t W = 128u, H = 128u;
  const auto ind_ref = build_independent_ref(W, H);
  const auto r_legacy = run_arm(LuisaTextureMipMode::isotropic, false, true, 1u, W, H);
  const auto r_iso_dir = run_arm(LuisaTextureMipMode::isotropic, false, false, 1u, W, H);
  const auto r_iso_vt = run_arm(LuisaTextureMipMode::isotropic, true, false, 1u, W, H);
  const auto r_aniso_dir = run_arm(LuisaTextureMipMode::anisotropic, false, false, 8u, W, H);
  const auto r_aniso_vt = run_arm(LuisaTextureMipMode::anisotropic, true, false, 8u, W, H);

  auto rmse_vs_ind = [&](const io::MemoryOutputSink &s, int target_face, bool use_gt) -> double {
    const auto *comb = s.find(PassKind::combined);
    require(comb != nullptr, "missing Combined in Test 9");
    const auto &ref_vec = use_gt ? ind_ref.rgb_gt : ind_ref.rgb;
    double ss = 0.0;
    std::size_t cnt = 0u;
    for (std::size_t p = 0u; p < static_cast<std::size_t>(W) * H; ++p) {
      const int f = ind_ref.face_id[p];
      if (f < 0 || (target_face >= 0 && f != target_face)) continue;
      for (int c = 0; c < 3; ++c) {
        const float rc = (c == 0) ? ref_vec[p].x : ((c == 1) ? ref_vec[p].y : ref_vec[p].z);
        const double d = static_cast<double>(comb->pixels[p * 4u + static_cast<std::size_t>(c)]) - rc;
        ss += d * d;
        ++cnt;
      }
    }
    return cnt > 0u ? std::sqrt(ss / static_cast<double>(cnt)) : 0.0;
  };

  const double rmse_leg_all = rmse_vs_ind(r_legacy.sink, -1, false);
  const double rmse_iso_all = rmse_vs_ind(r_iso_vt.sink, -1, false);
  const double rmse_ani_all = rmse_vs_ind(r_aniso_vt.sink, -1, false);
  const double rmse_leg_f1 = rmse_vs_ind(r_legacy.sink, 1, false);
  const double rmse_iso_f1 = rmse_vs_ind(r_iso_vt.sink, 1, false);
  const double rmse_ani_f1 = rmse_vs_ind(r_aniso_vt.sink, 1, false);
  const double gt_leg_all = rmse_vs_ind(r_legacy.sink, -1, true);
  const double gt_iso_all = rmse_vs_ind(r_iso_vt.sink, -1, true);
  const double gt_ani_all = rmse_vs_ind(r_aniso_vt.sink, -1, true);
  const double gt_leg_f1 = rmse_vs_ind(r_legacy.sink, 1, true);
  const double gt_iso_f1 = rmse_vs_ind(r_iso_vt.sink, 1, true);
  const double gt_ani_f1 = rmse_vs_ind(r_aniso_vt.sink, 1, true);
  const auto vt_vs_dir_iso = compare_combined_pass(r_iso_vt.sink, r_iso_dir.sink);
  const auto vt_vs_dir_ani = compare_combined_pass(r_aniso_vt.sink, r_aniso_dir.sink);
  std::cout << "  vs OpenPtexFilter(all): legacy=" << rmse_leg_all
            << " iso_vt=" << rmse_iso_all << " aniso_vt=" << rmse_ani_all << '\n'
            << "  vs OpenPtexFilter(Face1_grazing): legacy=" << rmse_leg_f1
            << " iso_vt=" << rmse_iso_f1 << " aniso_vt=" << rmse_ani_f1 << '\n'
            << "  vs 8x8_GT(all): legacy=" << gt_leg_all
            << " iso_vt=" << gt_iso_all << " aniso_vt=" << gt_ani_all << '\n'
            << "  vs 8x8_GT(Face1_grazing): legacy=" << gt_leg_f1
            << " iso_vt=" << gt_iso_f1 << " aniso_vt=" << gt_ani_f1 << '\n'
            << "  Direct vs VT: iso(rmse=" << vt_vs_dir_iso.rmse << ",max_abs=" << vt_vs_dir_iso.max_abs
            << ") aniso(rmse=" << vt_vs_dir_ani.rmse << ",max_abs=" << vt_vs_dir_ani.max_abs << ")\n"
            << "  Aniso telemetry: pri_hits=" << r_aniso_vt.lod.primary_hit_count
            << " sec_hits=" << r_aniso_vt.lod.secondary_hit_count
            << " pri_mismatch=" << r_aniso_vt.lod.primary_mismatch_count
            << " sec_mismatch=" << r_aniso_vt.lod.secondary_mismatch_count
            << " pri_aniso=" << r_aniso_vt.lod.primary_mean_aniso_ratio
            << " pri_taps=" << r_aniso_vt.lod.primary_mean_tap_count << '\n';

  require(rmse_ani_f1 < rmse_iso_f1 && rmse_ani_f1 < rmse_leg_f1 &&
              gt_ani_f1 < gt_iso_f1 && gt_ani_f1 < gt_leg_f1,
          "Test 9 grazing Face 1 anisotropic filter should beat isotropic and legacy");
  require(rmse_ani_all < rmse_iso_all && rmse_ani_all < rmse_leg_all &&
              gt_ani_all < gt_iso_all && gt_ani_all < gt_leg_all,
          "Test 9 overall anisotropic filter should beat isotropic and legacy");
  require(vt_vs_dir_iso.rmse < 5.0e-4 && vt_vs_dir_iso.max_abs < 3.5e-3 &&
              vt_vs_dir_ani.rmse < 5.0e-4 && vt_vs_dir_ani.max_abs < 3.5e-3,
          "Test 9 DirectPtexStore vs VT mismatch");
  if (device.backend_name() == "fallback") {
    require(vt_vs_dir_iso.max_abs < 1.0e-4 && vt_vs_dir_ani.max_abs < 1.0e-4,
            "Test 9 CPU fallback DirectPtexStore vs VT max_abs exceeded 1e-4");
  }
  for (const auto *r : {&r_iso_dir, &r_iso_vt, &r_aniso_dir, &r_aniso_vt}) {
    require(r->lod.primary_hit_count > 1000u && r->lod.secondary_hit_count > 20u,
            "Test 9 missing primary or secondary mirror hits");
    require(r->lod.primary_mismatch_count == 0u && r->lod.secondary_mismatch_count == 0u &&
                r->lod.primary_max_abs_diff < 1.0e-4 && r->lod.secondary_max_abs_diff < 1.0e-4,
            "Test 9 requested vs sampled mip mismatch");
  }
  require(r_aniso_vt.lod.primary_mean_aniso_ratio > 1.3 &&
              r_aniso_vt.lod.primary_mean_tap_count > 1.3,
          "Test 9 expected multi-tap anisotropy on grazing/rectangular faces");

  // Resolution doubling: 64x64 -> 128x128 -> 256x256 should shift continuous LOD by -1.0 each
  // on matched pixels that stay strictly unclamped (requested_mip > 0.05 at the finer resolution).
  auto unclamped_delta = [](const LuisaTextureLodTelemetry &coarse,
                            const LuisaTextureLodTelemetry &fine,
                            std::size_t &matched_out) -> double {
    double sum_delta = 0.0;
    matched_out = 0u;
    for (std::uint32_t py = 0u; py < fine.height; ++py) {
      const std::uint32_t cy = std::min(py / 2u, coarse.height - 1u);
      for (std::uint32_t px = 0u; px < fine.width; ++px) {
        const std::uint32_t cx = std::min(px / 2u, coarse.width - 1u);
        const std::size_t fi = (static_cast<std::size_t>(py) * fine.width + px) * 4u;
        const std::size_t ci = (static_cast<std::size_t>(cy) * coarse.width + cx) * 4u;
        if (fine.primary_lod_rgba[fi + 3u] > 0.0f &&
            coarse.primary_lod_rgba[ci + 3u] > 0.0f &&
            fine.primary_lod_rgba[fi + 1u] > 0.05f &&
            coarse.primary_lod_rgba[ci + 1u] > 0.05f) {
          sum_delta += static_cast<double>(fine.primary_lod_rgba[fi + 0u]) -
                       static_cast<double>(coarse.primary_lod_rgba[ci + 0u]);
          ++matched_out;
        }
      }
    }
    return matched_out > 0u ? (sum_delta / static_cast<double>(matched_out)) : 0.0;
  };
  for (const auto mode : {LuisaTextureMipMode::isotropic, LuisaTextureMipMode::anisotropic}) {
    const auto lod_64 = run_arm(mode, true, false, 8u, 64u, 64u).lod;
    const auto lod_128 = run_arm(mode, true, false, 8u, 128u, 128u).lod;
    const auto lod_256 = run_arm(mode, true, false, 8u, 256u, 256u).lod;
    std::size_t n1 = 0u, n2 = 0u;
    const double d1 = unclamped_delta(lod_64, lod_128, n1);
    const double d2 = unclamped_delta(lod_128, lod_256, n2);
    std::cout << "  Res doubling mode=" << (mode == LuisaTextureMipMode::anisotropic ? "aniso" : "iso")
              << " mean=(" << lod_64.primary_mean_continuous_lod
              << "," << lod_128.primary_mean_continuous_lod
              << "," << lod_256.primary_mean_continuous_lod << ")"
              << " unclamped_d1=" << d1 << " (n=" << n1 << ")"
              << " unclamped_d2=" << d2 << " (n=" << n2 << ")\n";
    require(n1 > 500u && n2 > 500u && d1 >= -1.15 && d1 <= -0.85 &&
                d2 >= -1.15 && d2 <= -0.85,
            "Test 9 resolution doubling did not shift unclamped continuous LOD by ~-1.0");
  }
}

void test_vt_forced_miss_parity_and_fatal_errors(Device &device, Stream &stream) {
  std::cout << "[VT Test 10] Forced-miss strict parity (2D & Ptex+shadow NEE) + permanent load failures...\n";
  const TempDirGuard tmp_guard{
      std::filesystem::temp_directory_path() / "psycles_vt_forced_miss_fatal_test"};
  std::filesystem::create_directories(tmp_guard.dir);

  auto fill_distinct_mip_rgba = [](std::uint32_t w, std::uint32_t h) {
    std::vector<std::uint8_t> rgba(static_cast<std::size_t>(w) * h * 4u);
    for (std::uint32_t y = 0u; y < h; ++y) {
      for (std::uint32_t x = 0u; x < w; ++x) {
        const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 4u;
        rgba[off + 0u] = ((x & 1u) != 0u) ? 255u : 0u;
        rgba[off + 1u] = (((y >> 1u) & 1u) != 0u) ? 255u : 0u;
        rgba[off + 2u] = ((((x >> 2u) ^ (y >> 2u)) & 1u) != 0u) ? 255u : 0u;
        rgba[off + 3u] = 255u;
      }
    }
    return rgba;
  };

  auto run_forced_miss_case = [&](const char *label, const SceneSnapshot &sc,
                                  LuisaTextureMipMode mip_mode, bool uses_nee,
                                  std::uint32_t minimum_volume_fault_batches = 0u,
                                  bool spectral_volume = false) {
    const LuisaPathTracerOptions opts{
        .next_event_estimation = uses_nee,
        .enable_fast_math = true,
        .scheduler = LuisaPathScheduler::wavefront_staged,
        .wavefront_frame_capacity = 8192u,
        .virtual_texture_cache =
            {.enabled = true,
             .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
             .physical_tile_size = 64u,
             .enable_preflight = false,
             .mip_mode = mip_mode,
             .ptex_max_anisotropy = 8u},
        .direct_texture_mip_mode = mip_mode,
        .ptex_max_anisotropy = 8u};
    LuisaTextureLodTelemetry miss_lod{};
    auto miss_opts = opts;
    miss_opts.texture_lod_telemetry = LuisaTextureLodTelemetryRequest{
        .capture_per_pixel = false,
        .callback = [&](const LuisaTextureLodTelemetry &t) { miss_lod = t; }};

    LuisaPathTracerBackend backend{Device{device.impl_shared()}, opts};
    const auto comp = backend.compile_scene(sc);
    for (const auto &d : comp.diagnostics) {
      std::cerr << label << " diag: " << d.message << '\n';
    }
    require(comp.ok(), std::string{label} + " compile failed");
    const auto *native = dynamic_cast<const LuisaCompiledScene *>(comp.scene.get());
    require(native != nullptr && native->data()->virtual_texture_cache,
            std::string{label} + " missing VT");
    const auto &vt = native->data()->virtual_texture_cache;

    RenderSettings rset;
    rset.full_extent = {128u, 128u};
    rset.window = {.x = 0u, .y = 0u, .width = 128u, .height = 128u};
    rset.seed = 2026u;
    rset.integrator.max_bounces = 4u;
    rset.integrator.diffuse_bounces = 2u;
    rset.integrator.transparent_max_bounces = 8u;
    rset.integrator.direct_light_sampling =
        uses_nee ? DirectLightSampling::multiple_importance_sampling
                 : DirectLightSampling::forward_path_tracing;
    rset.passes = {{.kind = PassKind::combined, .name = "Combined", .channels = 4u}};

    if (minimum_volume_fault_batches != 0u) {
      rset.integrator.spectral_rendering = spectral_volume;
      rset.integrator.max_bounces = 1u;
      rset.integrator.volume_bounces = 0u;
      rset.passes.push_back({.kind = PassKind::volume_direct, .name = "Volume Direct", .channels = 3u});
    }

    // Session 1: warm all touched mips into 64 MiB cache.
    {
      io::MemoryOutputSink s1;
      auto sess1 = backend.create_session(*comp.scene, rset);
      require(bool(sess1), std::string{label} + " create_session warmup failed");
      require(sess1->render_samples({.first = 0u, .count = 4u, .offset = 0u, .total = 4u}, s1),
              std::string{label} + " warmup failed");
    }
    // Session 2: resident same-seed baseline (zero faults).
    io::MemoryOutputSink resident_sink;
    {
      const auto st_b = vt->stats();
      auto sess2 = backend.create_session(*comp.scene, rset);
      require(bool(sess2), std::string{label} + " create_session resident baseline failed");
      require(sess2->render_samples({.first = 0u, .count = 4u, .offset = 0u, .total = 4u}, resident_sink),
              std::string{label} + " resident baseline failed");
      require(vt->stats().fault_batches == st_b.fault_batches,
              std::string{label} + " resident baseline triggered unexpected faults");
    }
    // Evict mip < 2 while keeping coarse mips >= 2 resident!
    const std::uint32_t evicted = vt->evict_pages_below_mip_for_test(stream, 2u);
    require(evicted > 0u, std::string{label} + " expected fine mip eviction > 0");
    const auto pre_miss_stats = vt->stats();

    // Session 3: forced-miss render with telemetry via second backend sharing same scene cache.
    LuisaPathTracerBackend miss_backend{Device{device.impl_shared()}, miss_opts};
    io::MemoryOutputSink miss_sink;
    {
      auto sess3 = miss_backend.create_session(*comp.scene, rset);
      require(bool(sess3), std::string{label} + " create_session forced-miss failed");
      require(sess3->render_samples({.first = 0u, .count = 4u, .offset = 0u, .total = 4u}, miss_sink),
              std::string{label} + " forced-miss render failed");
    }
    const auto post_miss_stats = vt->stats();
    const std::uint64_t new_faults = post_miss_stats.fault_batches - pre_miss_stats.fault_batches;

    // Session 4: post-reload stationary same-seed render (0 faults, identical atlas slots to Session 3).
    io::MemoryOutputSink stationary_sink;
    {
      auto sess4 = backend.create_session(*comp.scene, rset);
      require(bool(sess4), std::string{label} + " create_session stationary baseline failed");
      require(sess4->render_samples({.first = 0u, .count = 4u, .offset = 0u, .total = 4u}, stationary_sink),
              std::string{label} + " stationary baseline failed");
      require(vt->stats().fault_batches == post_miss_stats.fault_batches,
              std::string{label} + " stationary baseline triggered unexpected faults");
    }

    if (minimum_volume_fault_batches != 0u) {
      require(new_faults >= minimum_volume_fault_batches,
              std::string{label} + " did not fault on the cold volume lighting resources");
      const auto *cold = miss_sink.find(PassKind::volume_direct);
      const auto *warm = stationary_sink.find(PassKind::volume_direct);
      require(cold && warm && !warm->pixels.empty() && cold->pixels.size() == warm->pixels.size(),
              std::string{label} + " Volume Direct pass missing");
      float peak = 0.0f;
      for (std::size_t i = 0u; i < warm->pixels.size(); ++i) {
        require(std::abs(cold->pixels[i] - warm->pixels[i]) < 1.0e-6f,
                std::string{label} + " Volume Direct differs after forced fine-page eviction");
        peak = std::max(peak, warm->pixels[i]);
      }
      require(peak > 1.0e-4f, std::string{label} + " Volume Direct reference is dark");
    }
    const auto diff_stationary = compare_combined_pass(miss_sink, stationary_sink);
    const auto diff_pre = compare_combined_pass(miss_sink, resident_sink);
    std::cout << "  " << label << " evicted=" << evicted
              << " fault_batches=" << new_faults
              << " stationary_max_abs=" << diff_stationary.max_abs
              << " pre_rmse=" << diff_pre.rmse
              << " pre_max_abs=" << diff_pre.max_abs
              << " pri_hits=" << miss_lod.primary_hit_count
              << " sec_hits=" << miss_lod.secondary_hit_count
              << " mismatches=(" << miss_lod.primary_mismatch_count << ","
              << miss_lod.secondary_mismatch_count << ")\n";
    require(new_faults >= 1u, std::string{label} + " did not trigger VT faults after eviction");
    require(diff_stationary.invalid_pixels == 0u && diff_stationary.max_abs < 1.0e-6,
            std::string{label} + " forced-miss stationary parity differed (replay/RNG error)");
    require(diff_pre.invalid_pixels == 0u && diff_pre.rmse < 5.0e-4 && diff_pre.max_abs < 3.5e-3,
            std::string{label} + " forced-miss vs pre-eviction parity exceeded linear atlas quantization");
    if (device.backend_name() == "fallback") {
      require(diff_pre.max_abs < 1.0e-4,
              std::string{label} + " CPU fallback pre-eviction max_abs exceeded 1e-4");
    }
    require(miss_lod.primary_mismatch_count == 0u && miss_lod.secondary_mismatch_count == 0u,
            std::string{label} + " requested vs sampled mip mismatch on completed samples");
  };

  // 10A: 2D distinct-mip tilted quad spanning mip 0..3.
  {
    const auto png_bytes = encode_png_rgba8(256u, 256u, fill_distinct_mip_rgba(256u, 256u));
    SceneSnapshot s2d;
    s2d.images.emplace(
        ImageId{1u}, ImageDesc{.name = "distinct_mips_2d.png",
                               .color_space = ImageColorSpace::data,
                               .alpha_type = ImageAlphaType::straight,
                               .width = 256u,
                               .height = 256u,
                               .encoded_data = png_bytes});
    s2d.materials.emplace(
        MaterialId{1u}, MaterialDesc{.name = "Tex2DEm", .shader = make_textured_emission_shader(ImageId{1u})});
    TriangleMeshDesc qmesh;
    qmesh.material_slots = {MaterialId{1u}};
    qmesh.positions = {{-1.0f, -0.75f, -1.2f}, {1.0f, -0.75f, -1.2f},
                       {1.0f, 0.90f, -16.0f}, {-1.0f, 0.90f, -16.0f}};
    qmesh.normals = {MeshAttributeDomain::corner,
                     std::vector<Vec3f>(6u, {0.0f, 0.9938f, 0.1111f})};
    qmesh.uv = {MeshAttributeDomain::corner,
                {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f},
                 {0.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}}};
    qmesh.default_uv_available = true;
    qmesh.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
    qmesh.triangle_material_slots = {0u, 0u};
    qmesh.triangle_smooth = {0u, 0u};
    s2d.geometries.emplace(GeometryId{1u}, std::move(qmesh));
    s2d.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "Tilted2D", .geometry = GeometryId{1u}});
    s2d.cameras.emplace(
        CameraId{1u}, CameraDesc{.name = "Cam",
                                 .projection = CameraProjection::perspective,
                                 .transform = translated(0.0f, 0.0f, 0.0f),
                                 .horizontal_field_of_view = 1.04719755f,
                                 .sensor_fit = CameraSensorFit::horizontal,
                                 .near_clip = 0.05f,
                                 .far_clip = 100.0f});
    s2d.active_camera = CameraId{1u};
    s2d.world_sampling = WorldSampling::none;
    run_forced_miss_case("10A_2D_forced_miss", s2d, LuisaTextureMipMode::isotropic, false);
  }

  // 10B: Ptex forced-miss with transparent shadow DirectLightQueue NEE.
  const std::filesystem::path fm_ptx = tmp_guard.dir / "forced_miss_ptex.ptx";
  {
    const auto rgba = fill_distinct_mip_rgba(256u, 256u);
    std::vector<std::uint8_t> rgb(256u * 256u * 3u);
    for (std::size_t i = 0u; i < 256u * 256u; ++i) {
      rgb[i * 3u + 0u] = rgba[i * 4u + 0u];
      rgb[i * 3u + 1u] = rgba[i * 4u + 1u];
      rgb[i * 3u + 2u] = rgba[i * 4u + 2u];
    }
    Ptex::String err;
    Ptex::PtexWriter *w = Ptex::PtexWriter::open(
        fm_ptx.string().c_str(), Ptex::mt_quad, Ptex::dt_uint8, 3, -1, 2, err, true);
    require(w != nullptr, "Test 10B PtexWriter::open failed");
    w->setBorderModes(Ptex::m_clamp, Ptex::m_clamp);
    const Ptex::FaceInfo fi(Ptex::Res(8, 8));
    require(w->writeFace(0, fi, rgb.data(), 0) && w->writeFace(1, fi, rgb.data(), 0),
            "Test 10B writeFace failed");
    require(w->close(err), "Test 10B PtexWriter::close failed");
    w->release();
  }
  {
    auto build_ptex_mat = [&](bool transparent_cutout, std::uint32_t image_id = 1u) {
      ShaderGraph g;
      const auto uv = g.add_node(node_type::uv_map, "UV");
      const auto p2v = g.add_node(node_type::point_to_vector, "P2V");
      const auto tex = g.add_node(node_type::image_texture, "Tex");
      require(g.set_property(tex, "Image", SocketValue::unsigned_integer(image_id)) &&
                  g.set_property(tex, "Interpolation", SocketValue::string("Linear")) &&
                  g.set_property(tex, "Extension", SocketValue::string("EXTEND")) &&
                  g.set_property(tex, "Projection", SocketValue::string("FLAT")) &&
                  g.set_property(tex, "ProjectionBlend", SocketValue::floating(0.0f)) &&
                  g.set_property(tex, "ColorSpace", SocketValue::string("Non-Color")) &&
                  g.set_property(tex, "UnassociateAlpha", SocketValue::boolean(false)) &&
                  g.connect({uv, "UV"}, p2v, "Point") &&
                  g.connect({p2v, "Vector"}, tex, "Vector"),
              "Test 10B ptex tex setup failed");
      if (!transparent_cutout) {
        const auto diff = g.add_node(node_type::diffuse_bsdf, "Diff");
        require(g.connect({tex, "Color"}, diff, "Color") &&
                    g.set_input(diff, "Roughness", SocketValue::floating(0.0f)),
                "Test 10B diff setup failed");
        g.set_root(ShaderDomain::surface, OutputRef{diff, "Closure"});
      } else {
        const auto sep = g.add_node(node_type::separate_color, "Sep");
        const auto tr = g.add_node(node_type::transparent_bsdf, "Transp");
        const auto diff = g.add_node(node_type::diffuse_bsdf, "Opaque");
        const auto mix = g.add_node(node_type::mix_closure, "Mix");
        require(g.connect({tex, "Color"}, sep, "Color") &&
                    g.set_input(tr, "Color", SocketValue::color({0.95f, 0.95f, 0.95f})) &&
                    g.connect({tex, "Color"}, diff, "Color") &&
                    g.connect({sep, "B"}, mix, "Factor") &&
                    g.connect({tr, "Closure"}, mix, "A") &&
                    g.connect({diff, "Closure"}, mix, "B"),
                "Test 10B cutout shadow setup failed");
        g.set_root(ShaderDomain::surface, OutputRef{mix, "Closure"});
      }
      return g;
    };
    auto make_ptex_quad_mesh = [](const std::array<Vec3f, 4u> &pts, std::uint32_t face_id) {
      TriangleMeshDesc m;
      m.material_slots = {MaterialId{face_id == 0u ? 1u : 2u}};
      m.positions.assign(pts.begin(), pts.end());
      m.normals.domain = MeshAttributeDomain::corner;
      m.ptex_uv.domain = MeshAttributeDomain::corner;
      const Vec3f e1{pts[1].x - pts[0].x, pts[1].y - pts[0].y, pts[1].z - pts[0].z};
      const Vec3f e2{pts[2].x - pts[0].x, pts[2].y - pts[0].y, pts[2].z - pts[0].z};
      const Vec3f cx{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
      const float len = std::max(std::sqrt(cx.x * cx.x + cx.y * cx.y + cx.z * cx.z), 1e-12f);
      const Vec3f nrm{cx.x / len, cx.y / len, cx.z / len};
      const Vec2f puvs[4]{{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
      const std::uint32_t tids[2][3]{{0u, 1u, 2u}, {0u, 2u, 3u}};
      for (std::uint32_t s = 0u; s < 2u; ++s) {
        m.triangles.push_back({tids[s][0], tids[s][1], tids[s][2]});
        m.triangle_material_slots.push_back(0u);
        m.triangle_smooth.push_back(0u);
        m.triangle_ptex_face_id.push_back(face_id);
        m.triangle_ptex_face_data.push_back((face_id << 1u) | s);
        for (int k = 0; k < 3; ++k) {
          m.normals.values.push_back(nrm);
          m.ptex_uv.values.push_back(puvs[tids[s][k]]);
        }
      }
      return m;
    };

    SceneSnapshot s_ptex;
    s_ptex.images.emplace(
        ImageId{1u}, ImageDesc{.name = "forced_miss_ptex.ptx",
                               .source_format = "ptex",
                               .color_space = ImageColorSpace::data,
                               .source_path = fm_ptx.string()});
    s_ptex.materials.emplace(
        MaterialId{1u}, MaterialDesc{.name = "RecvPtex", .shader = build_ptex_mat(false)});
    s_ptex.materials.emplace(
        MaterialId{2u}, MaterialDesc{.name = "CasterPtex", .shader = build_ptex_mat(true)});
    s_ptex.geometries.emplace(
        GeometryId{1u},
        make_ptex_quad_mesh(
            {{{-1.2f, -0.75f, -1.2f}, {1.2f, -0.75f, -1.2f},
              {1.2f, 0.90f, -14.0f}, {-1.2f, 0.90f, -14.0f}}},
            0u));
    s_ptex.geometries.emplace(
        GeometryId{2u},
        make_ptex_quad_mesh(
            {{{-1.0f, 0.95f, -1.2f}, {1.0f, 0.95f, -1.2f},
              {1.0f, 0.95f, -10.0f}, {-1.0f, 0.95f, -10.0f}}},
            1u));
    s_ptex.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "PtexReceiver", .geometry = GeometryId{1u}});
    s_ptex.instances.emplace(
        InstanceId{2u},
        InstanceDesc{.name = "PtexCaster",
                     .geometry = GeometryId{2u},
                     .visibility_mask =
                         all_ray_visibility & ~visibility_bit(RayVisibility::camera)});
    s_ptex.lights.emplace(
        LightId{1u},
        LightDesc{.name = "TopArea",
                  .type = LightType::area,
                  .transform = translated(0.0f, 3.0f, -3.5f),
                  .color = {1.0f, 1.0f, 1.0f},
                  .power = 120.0f,
                  .size = 1.5f,
                  .size_y = 1.5f,
                  .spread = 3.14159265f,
                  .normalize = true,
                  .cast_shadow = true,
                  .visibility_mask = all_ray_visibility});
    s_ptex.cameras.emplace(
        CameraId{1u}, CameraDesc{.name = "Cam",
                                 .projection = CameraProjection::perspective,
                                 .transform = translated(0.0f, 0.0f, 0.0f),
                                 .horizontal_field_of_view = 1.04719755f,
                                 .sensor_fit = CameraSensorFit::horizontal,
                                 .near_clip = 0.05f,
                                 .far_clip = 100.0f});
    s_ptex.active_camera = CameraId{1u};
    s_ptex.world_sampling = WorldSampling::none;
    run_forced_miss_case("10B_Ptex_Shadow_forced_miss", s_ptex, LuisaTextureMipMode::anisotropic, true);

    if (device.backend_name() == "vk") {
      // Every volume-to-light segment crosses both shadow-only cards. Each
      // samples a separate Ptex source, so the second page cannot resolve the first.
      ShaderGraph fog;
      const auto scatter = fog.add_node(node_type::volume_scatter, "Fog");
      require(fog.set_input(scatter, "Color", SocketValue::color({0.9f, 0.9f, 0.9f})) &&
                  fog.set_input(scatter, "Density", SocketValue::floating(0.5f)),
              "volume Ptex shadow material setup failed");
      fog.set_root(ShaderDomain::volume, OutputRef{scatter, "Volume"});
      s_ptex.materials.at(MaterialId{1u}) = MaterialDesc{.name = "Scatter receiver", .shader = std::move(fog)};
      TriangleMeshDesc box;
      box.positions = {{-2, -2, -4}, {2, -2, -4}, {2, 2, -4}, {-2, 2, -4},
                       {-2, -2, -1}, {2, -2, -1}, {2, 2, -1}, {-2, 2, -1}};
      box.triangles = {{0, 3, 2}, {0, 2, 1}, {4, 5, 6}, {4, 6, 7}, {0, 1, 5}, {0, 5, 4},
                       {1, 2, 6}, {1, 6, 5}, {2, 3, 7}, {2, 7, 6}, {3, 0, 4}, {3, 4, 7}};
      box.material_slots = {MaterialId{1u}};
      box.triangle_material_slots.assign(box.triangles.size(), 0u);
      s_ptex.geometries.at(GeometryId{1u}) = std::move(box);
      s_ptex.geometries.at(GeometryId{2u}) = make_ptex_quad_mesh(
          {{{-1.5f, -1.5f, -0.5f}, {1.5f, -1.5f, -0.5f},
            {1.5f, 1.5f, -0.5f}, {-1.5f, 1.5f, -0.5f}}}, 1u);
      s_ptex.instances.at(InstanceId{2u}).visibility_mask = visibility_bit(RayVisibility::shadow);
      const auto second_ptx = tmp_guard.dir / "second_shadow.ptx";
      std::filesystem::copy_file(fm_ptx, second_ptx, std::filesystem::copy_options::overwrite_existing);
      s_ptex.images.emplace(ImageId{2u}, ImageDesc{.name = "second_shadow.ptx",
          .source_format = "ptex", .color_space = ImageColorSpace::data, .source_path = second_ptx.string()});
      s_ptex.materials.emplace(MaterialId{3u}, MaterialDesc{
          .name = "Second shadow caster", .shader = build_ptex_mat(true, 2u)});
      auto second = make_ptex_quad_mesh(
          {{{-1.5f, -1.5f, -0.25f}, {1.5f, -1.5f, -0.25f},
            {1.5f, 1.5f, -0.25f}, {-1.5f, 1.5f, -0.25f}}}, 0u);
      second.material_slots = {MaterialId{3u}};
      s_ptex.geometries.emplace(GeometryId{3u}, std::move(second));
      s_ptex.instances.emplace(InstanceId{3u}, InstanceDesc{.name = "Second shadow-only card",
          .geometry = GeometryId{3u}, .visibility_mask = visibility_bit(RayVisibility::shadow)});
      s_ptex.lights.at(LightId{1u}) = LightDesc{.name = "Fog light", .type = LightType::point,
          .transform = translated(0.0f, 0.0f, 0.5f), .power = 24.0f};
      run_forced_miss_case("10B_Ptex_Volume_Shadow", s_ptex, LuisaTextureMipMode::anisotropic, true, 2u);

      // The dome is visible only to volume scattering. With zero volume
      // continuation bounces, only a deferred NEE emission lookup can fault.
      SceneSnapshot dome;
      dome.materials.emplace(MaterialId{1u}, s_ptex.materials.at(MaterialId{1u}));
      dome.geometries.emplace(GeometryId{1u}, s_ptex.geometries.at(GeometryId{1u}));
      dome.instances.emplace(InstanceId{1u}, s_ptex.instances.at(InstanceId{1u}));
      dome.cameras = s_ptex.cameras;
      dome.active_camera = s_ptex.active_camera;
      dome.images.emplace(ImageId{1u}, ImageDesc{.name = "volume-dome.png", .color_space = ImageColorSpace::data,
          .alpha_type = ImageAlphaType::straight, .width = 256u, .height = 128u,
          .encoded_data = encode_png_rgba8(256u, 128u, fill_distinct_mip_rgba(256u, 128u))});
      dome.materials.emplace(MaterialId{2u}, MaterialDesc{.name = "Volume-only dome",
          .shader = make_textured_world_shader(ImageId{1u})});
      dome.world_shader = MaterialId{2u};
      dome.world_sampling = WorldSampling::automatic;
      dome.world_visibility_mask = visibility_bit(RayVisibility::volume_scatter);
      run_forced_miss_case("10B_Volume_Dome_RGB", dome, LuisaTextureMipMode::anisotropic, true, 1u);
      run_forced_miss_case("10B_Volume_Dome_Spectral", dome, LuisaTextureMipMode::anisotropic, true, 1u, true);
    }
  }

  // 10C: Permanent load failure surfacing (compile-time corrupt ptex, runtime ptex corrupt, runtime disk png missing).
  {
    const std::filesystem::path bad_ptx = tmp_guard.dir / "corrupt.ptx";
    {
      std::ofstream bf(bad_ptx, std::ios::binary);
      bf << "NOT_A_VALID_PTEX_FILE";
    }
    SceneSnapshot bad_comp;
    bad_comp.images.emplace(
        ImageId{1u}, ImageDesc{.name = "corrupt.ptx",
                               .source_format = "ptex",
                               .color_space = ImageColorSpace::data,
                               .source_path = bad_ptx.string()});
    ShaderGraph g;
    const auto em = g.add_node(node_type::emission, "Em");
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    bad_comp.materials.emplace(MaterialId{1u}, MaterialDesc{.name = "M", .shader = std::move(g)});
    bad_comp.geometries.emplace(GeometryId{1u}, make_quad_mesh(-1.0f, 1.0f, -1.0f, 1.0f, 0.0f, MaterialId{1u}));
    bad_comp.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "Q", .geometry = GeometryId{1u}});
    bad_comp.cameras.emplace(
        CameraId{1u}, CameraDesc{.name = "Cam",
                                 .projection = CameraProjection::orthographic,
                                 .transform = translated(0.0f, 0.0f, 3.0f),
                                 .orthographic_scale = 2.0f});
    bad_comp.active_camera = CameraId{1u};
    bad_comp.world_sampling = WorldSampling::none;

    LuisaPathTracerBackend bad_be{
        Device{device.impl_shared()},
        {.scheduler = LuisaPathScheduler::wavefront_staged,
         .virtual_texture_cache = {.enabled = true, .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull}}};
    const auto comp = bad_be.compile_scene(bad_comp);
    require(!comp.ok() && !comp.diagnostics.empty(),
            "Test 10C corrupt .ptx should fail compile_scene with diagnostics");
  }

  // Runtime .ptx corruption after successful compilation.
  {
    SceneSnapshot rt_ptx;
    rt_ptx.images.emplace(
        ImageId{1u}, ImageDesc{.name = "forced_miss_ptex.ptx",
                               .source_format = "ptex",
                               .color_space = ImageColorSpace::data,
                               .source_path = fm_ptx.string()});
    ShaderGraph g;
    const auto uv = g.add_node(node_type::uv_map, "UV");
    const auto p2v = g.add_node(node_type::point_to_vector, "P2V");
    const auto tex = g.add_node(node_type::image_texture, "Tex");
    const auto em = g.add_node(node_type::emission, "Em");
    require(g.set_property(tex, "Image", SocketValue::unsigned_integer(1u)) &&
                g.set_property(tex, "Interpolation", SocketValue::string("Linear")) &&
                g.set_property(tex, "Extension", SocketValue::string("EXTEND")) &&
                g.set_property(tex, "Projection", SocketValue::string("FLAT")) &&
                g.set_property(tex, "ProjectionBlend", SocketValue::floating(0.0f)) &&
                g.set_property(tex, "ColorSpace", SocketValue::string("Non-Color")) &&
                g.set_property(tex, "UnassociateAlpha", SocketValue::boolean(false)) &&
                g.connect({uv, "UV"}, p2v, "Point") &&
                g.connect({p2v, "Vector"}, tex, "Vector") &&
                g.connect({tex, "Color"}, em, "Color"),
            "Test 10C rt_ptx shader failed");
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    rt_ptx.materials.emplace(MaterialId{1u}, MaterialDesc{.name = "P", .shader = std::move(g)});

    TriangleMeshDesc m;
    m.material_slots = {MaterialId{1u}};
    m.positions = {{-1.0f, -1.0f, 0.0f}, {1.0f, -1.0f, 0.0f}, {1.0f, 1.0f, 0.0f}, {-1.0f, 1.0f, 0.0f}};
    m.normals = {MeshAttributeDomain::corner,
                 std::vector<Vec3f>(6u, {0.0f, 0.0f, 1.0f})};
    m.ptex_uv = {MeshAttributeDomain::corner,
                 {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f},
                  {0.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}}};
    m.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
    m.triangle_material_slots = {0u, 0u};
    m.triangle_smooth = {0u, 0u};
    m.triangle_ptex_face_id = {0u, 0u};
    m.triangle_ptex_face_data = {0u, 1u};
    rt_ptx.geometries.emplace(GeometryId{1u}, std::move(m));
    rt_ptx.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "Q", .geometry = GeometryId{1u}});
    rt_ptx.cameras.emplace(
        CameraId{1u}, CameraDesc{.name = "Cam",
                                 .projection = CameraProjection::orthographic,
                                 .transform = translated(0.0f, 0.0f, 3.0f),
                                 .orthographic_scale = 2.0f});
    rt_ptx.active_camera = CameraId{1u};
    rt_ptx.world_sampling = WorldSampling::none;

    LuisaPathTracerBackend be{
        Device{device.impl_shared()},
        {.scheduler = LuisaPathScheduler::wavefront_staged,
         .virtual_texture_cache = {.enabled = true,
                                   .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
                                   .enable_preflight = false,
                                   .mip_mode = LuisaTextureMipMode::isotropic}}};
    const auto comp = be.compile_scene(rt_ptx);
    require(comp.ok(), "Test 10C valid ptex compile failed");
    const auto *native = dynamic_cast<const LuisaCompiledScene *>(comp.scene.get());
    require(native != nullptr && native->data()->virtual_texture_cache, "missing VT");
    {
      std::ofstream bf(fm_ptx, std::ios::binary | std::ios::trunc);
      bf << "CORRUPTED_RUNTIME_PTEX";
    }
    native->data()->virtual_texture_cache->invalidate_host_cache_for_test(stream);
    RenderSettings rset;
    rset.full_extent = {32u, 32u};
    rset.window = {.x = 0u, .y = 0u, .width = 32u, .height = 32u};
    rset.passes = {{.kind = PassKind::combined, .name = "Combined", .channels = 4u}};
    auto sess = be.create_session(*comp.scene, rset);
    require(bool(sess), "Test 10C runtime corrupt ptex create_session failed");
    io::MemoryOutputSink sink;
    const bool ok = sess->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, sink);
    std::cout << "  10C runtime corrupt ptex: ok=" << ok
              << " fatal=" << native->data()->virtual_texture_cache->has_fatal_error()
              << " msg=\"" << native->data()->virtual_texture_cache->fatal_error_message() << "\"\n";
    require(!ok && native->data()->virtual_texture_cache->has_fatal_error() &&
                !native->data()->virtual_texture_cache->fatal_error_message().empty(),
            "Test 10C runtime corrupt ptex must fail cleanly with fatal error");
  }

  // Runtime path-only .png deletion after successful compilation.
  {
    const std::filesystem::path disk_png = tmp_guard.dir / "runtime_missing.png";
    const auto bytes = encode_png_rgba8(128u, 128u, fill_distinct_mip_rgba(128u, 128u));
    {
      std::ofstream pf(disk_png, std::ios::binary);
      pf.write(reinterpret_cast<const char *>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    }
    SceneSnapshot rt_png;
    rt_png.images.emplace(
        ImageId{1u}, ImageDesc{.name = "runtime_missing.png",
                               .color_space = ImageColorSpace::data,
                               .alpha_type = ImageAlphaType::straight,
                               .width = 128u,
                               .height = 128u,
                               .source_path = disk_png.string()});
    rt_png.materials.emplace(
        MaterialId{1u}, MaterialDesc{.name = "M", .shader = make_textured_emission_shader(ImageId{1u})});
    rt_png.geometries.emplace(
        GeometryId{1u}, make_quad_mesh(-1.0f, 1.0f, -1.0f, 1.0f, 0.0f, MaterialId{1u}));
    rt_png.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "Q", .geometry = GeometryId{1u}});
    rt_png.cameras.emplace(
        CameraId{1u}, CameraDesc{.name = "Cam",
                                 .projection = CameraProjection::orthographic,
                                 .transform = translated(0.0f, 0.0f, 3.0f),
                                 .orthographic_scale = 2.0f});
    rt_png.active_camera = CameraId{1u};
    rt_png.world_sampling = WorldSampling::none;

    LuisaPathTracerBackend be{
        Device{device.impl_shared()},
        {.scheduler = LuisaPathScheduler::wavefront_staged,
         .virtual_texture_cache = {.enabled = true,
                                   .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
                                   .enable_preflight = false,
                                   .mip_mode = LuisaTextureMipMode::isotropic}}};
    const auto comp = be.compile_scene(rt_png);
    require(comp.ok(), "Test 10C valid path-only png compile failed");
    const auto *native = dynamic_cast<const LuisaCompiledScene *>(comp.scene.get());
    require(native != nullptr && native->data()->virtual_texture_cache, "missing VT");
    std::filesystem::remove(disk_png);
    native->data()->virtual_texture_cache->invalidate_host_cache_for_test(stream);
    RenderSettings rset;
    rset.full_extent = {32u, 32u};
    rset.window = {.x = 0u, .y = 0u, .width = 32u, .height = 32u};
    rset.passes = {{.kind = PassKind::combined, .name = "Combined", .channels = 4u}};
    auto sess = be.create_session(*comp.scene, rset);
    require(bool(sess), "Test 10C runtime deleted png create_session failed");
    io::MemoryOutputSink sink;
    const bool ok = sess->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, sink);
    std::cout << "  10C runtime deleted png: ok=" << ok
              << " fatal=" << native->data()->virtual_texture_cache->has_fatal_error()
              << " msg=\"" << native->data()->virtual_texture_cache->fatal_error_message() << "\"\n";
    require(!ok && native->data()->virtual_texture_cache->has_fatal_error() &&
                !native->data()->virtual_texture_cache->fatal_error_message().empty(),
            "Test 10C runtime deleted png must fail cleanly with fatal error");
  }
}
#endif

void test_tiered_host_cache(Device &device, Stream &stream) {
  using namespace compiler::cycles_svm;
  constexpr unsigned side = 256u;
  std::vector<std::uint8_t> pixels(side * side * 4u);
  for (unsigned i = 0; i < side * side; ++i) {
    pixels[4u * i] = static_cast<std::uint8_t>(i * 13u);
    pixels[4u * i + 1u] = static_cast<std::uint8_t>((i / side) * 7u);
    pixels[4u * i + 2u] = static_cast<std::uint8_t>(i ^ (i >> 7u));
    pixels[4u * i + 3u] = 255u;
  }
  const auto data = encode_png_rgba8(side, side, pixels);
  const auto info = probe_scene_image_info(data, "tiers.png");
  require(info.has_value(), "tier probe failed");
  const std::vector<VtProbedSceneImage> images{
      {.id = ImageId{1u}, .name = "tiers.png", .encoded_data = data,
       .alpha_type = ImageAlphaType::straight, .color_space = ImageColorSpace::srgb,
       .probed = *info}};
  const std::vector<ImageBinding> handles{
      {.resource_id = 1u, .interpolation = ImageInterpolation::linear,
       .extension = ImageExtension::repeat}};
  const auto run = [&](std::uint64_t budget) {
    LuisaVirtualTextureCacheOptions opts{
        .enabled = true, .gpu_cache_budget_bytes = 4ull << 20u,
        .physical_tile_size = 64u, .mip_mode = LuisaTextureMipMode::isotropic};
    opts.host_decoded_cache_budget_bytes = budget;
    opts.host_prepacked_cache_budget_bytes = 0u;
    std::vector<CyclesSvmImageBindingGpu> bindings{
        make_cycles_svm_image_binding(0u, handles[0].interpolation, handles[0].extension)};
    auto vt = VirtualTextureCache::create(device, stream, opts, images, handles, bindings);
    auto result = device.create_buffer<luisa::float4>(1u);
    auto miss = device.create_buffer<luisa::uint>(1u);
    auto shader = device.compile<1>(
        [&](Float footprint, BufferVar<luisa::float4> value, BufferVar<luisa::uint> page) noexcept {
          UInt pending = vt_invalid_page;
          const auto texel = vt->sample_2d_const_mip(
              0, make_float2(0.3515625f, 0.6328125f), make_float2(footprint, 0.f),
              make_float2(0.f, footprint), &pending);
          value.write(0u, texel);
          page.write(0u, pending);
        });
    std::array<luisa::float4, 4> samples{};
    const auto read = [&](unsigned slot, float width) {
      for (unsigned i = 0; i < 5; ++i) {
        std::uint32_t pending{};
        stream << shader(width / side, result, miss).dispatch(1u)
               << miss.copy_to(&pending) << result.copy_to(&samples[slot]) << synchronize();
        if (pending == vt_invalid_page) return;
        vt->service_bitset_misses(stream);
      }
      require(false, "tier test fault replay did not retire");
    };
    read(0, 1.f);
    const auto cold = vt->stats();
    require(cold.images_decoded == 1u, "unexpected cold decode count");
    // Mips 0 and 1 together exceed the tight budget. Level 3 is not resident
    // on the GPU yet and must be served from the original filtered suffix.
    read(1, 8.f);
    require(vt->stats().images_decoded == cold.images_decoded &&
                vt->stats().tiles_loaded > cold.tiles_loaded,
            "retained coarse mip triggered a source decode or never faulted");
    if (budget) {
      require(cold.host_decode_evictions && cold.host_tail_evictions && vt->stats().host_tail_hits,
              "host budget did not evict both fine levels and retain the tail");
    }
    require(vt->evict_pages_below_mip_for_test(stream, 5u) != 0u, "tier eviction failed");
    read(2, 8.f);
    require(vt->stats().images_decoded == cold.images_decoded, "coarse reload decoded source");
    read(3, 1.f);
    require(vt->stats().images_decoded == cold.images_decoded + (budget ? 1u : 0u),
            "fine reload did not decode exactly once");
    return samples;
  };
  const auto full = run(0u);
  const auto tight = run(32u << 10u);
  require(std::memcmp(full.data(), tight.data(), sizeof(full)) == 0 &&
              std::memcmp(&full[0], &full[3], sizeof(full[0])) == 0 &&
              std::memcmp(&full[1], &full[2], sizeof(full[1])) == 0 &&
              std::memcmp(&full[0], &full[1], sizeof(full[0])) != 0,
          "tiered host eviction changed a sample or failed to select distinct mips");
  std::cout << "[PASS] tiered host eviction, coarse hits and bit-exact fine reload\n";
}

} // namespace

int main(int argc, char **argv) {
  if (const int rc = psycles::luisa_backend::detail::vt_cache_bench::run_if_requested(argc, argv); rc >= 0) { return rc; }
  try {
    if (argc > 2 && std::string_view{argv[2]} == "bench_disk") {
      run_disk_layout_microbench(argc > 3 ? std::string_view{argv[3]} : "");
      return EXIT_SUCCESS;
    }
    const std::string_view backend{argc > 1 ? argv[1] : "fallback"};
    const std::string_view filter{argc > 2 ? argv[2] : ""};
    test_victim_selection();
    test_auxiliary_demand_pairs();
    test_wavefront_demand_ids();
    const bool test5_only = (filter == "test5");
    const bool test9_only = (filter == "test9");
    const bool test10_only = (filter == "test10");
    Context context{argv[0]};
    auto device = context.create_device(backend);
    auto stream = device.create_stream();
    std::cout << "Running Psycles VT tests on backend: " << backend << '\n';

    if (filter.empty() || filter == "transfer") {
      test_transfer_views(device, stream);
      if (filter == "transfer") { return EXIT_SUCCESS; }
    }
    if (filter.empty() || filter == "tiers") {
      test_tiered_host_cache(device, stream);
      if (!filter.empty()) return EXIT_SUCCESS;
    }
    if (filter == "test_slot") {
      test_linear_slot_invariance(device, stream);
      return EXIT_SUCCESS;
    }
    if (filter == "test_aux") {
      test_auxiliary_demand_overflow(device, stream);
      return EXIT_SUCCESS;
    }
    if (filter == "test6") {
      test_dstorage_integration(device);
      return EXIT_SUCCESS;
    }
    if (filter == "large_clear") {
      namespace clear = psycles::luisa_backend::detail::vt_clear;
      auto shader = clear::compile(device);
      constexpr auto limit = clear::clear_block_size * clear::clear_max_groups;
      constexpr auto size = limit + 1027u;
      auto buffer = device.create_buffer<luisa::uint>(size);
      std::vector<luisa::uint> pixels(size);
      for (const auto count : {31u, limit - 1u, limit, limit + 1u, size - 1u}) {
        std::fill(pixels.begin(), pixels.end(), 0xfefefefeu);
        stream << buffer.copy_from(pixels.data())
               << clear::dispatch(shader, buffer, count)
               << buffer.copy_to(pixels.data()) << synchronize();
        for (std::size_t i = 0; i < size; ++i) {
          if (pixels[i] != (i < count ? 0u : 0xfefefefeu)) {
            throw std::runtime_error("VT clear range failed at " + std::to_string(i));
          }
        }
      }
      std::cout << "[PASS] VT clear dispatch boundary and untouched suffix\n";
    } else if (test9_only) {
#ifdef PSYCLES_HAS_PTEX
      test_analytic_ptex_lod_and_resolution_doubling(device);
#else
      std::cout << "PSYCLES_HAS_PTEX disabled; skipping Test 9\n";
#endif
    } else if (test10_only) {
#ifdef PSYCLES_HAS_PTEX
      test_vt_forced_miss_parity_and_fatal_errors(device, stream);
#else
      std::cout << "PSYCLES_HAS_PTEX disabled; skipping Test 10\n";
#endif
    } else {
      if (!test5_only) {
        test_prepacked_pages_byte_for_byte();
        test_byte4_and_float4_roundtrip(device, stream);
        test_linear_slot_invariance(device, stream);
        test_npot_wrap_filter_matrix(device, stream);
        test_lazy_decode_proof(device);
        test_tiny_budget_eviction_stress(device);
      }
      test_multistage_parity(device);
      if (!test5_only) {
        test_dstorage_integration(device);
        test_path_only_2d_disk_streaming(device);
#ifdef PSYCLES_HAS_PTEX
        test_ptex_native_parity_and_eviction(device);
        test_analytic_ptex_lod_and_resolution_doubling(device);
        test_vt_forced_miss_parity_and_fatal_errors(device, stream);
#endif
      }
    }

    std::cout << (test5_only ? "VT TEST 5 PASSED on " : "ALL VT TESTS PASSED on ")
              << backend << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception &e) {
    std::cerr << "FAILED: " << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
