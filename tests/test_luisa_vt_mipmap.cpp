#include "vt_temp_dir.h"
#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/io/image_path.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/platform/device_execution.h>

#if defined(PSYCLES_WITH_OPENIMAGEIO)
#include <OpenImageIO/filesystem.h>
#include <OpenImageIO/imageio.h>
#include "native_exr_fixture.h"
#include "../src/render/world/image_decode.h"
#include "../src/render/schedule/memory/vt/cache_prepack.h"
#include "../src/render/schedule/memory/vt/native_pages.h"
#endif

#include "../src/render/world/compiled_scene.h"
#include "../src/render/schedule/memory/vt/budget.h"
#include "../src/render/schedule/memory/vt/source_blocks.h"
#include "../src/render/schedule/memory/vt/cache.h"
#include "../src/render/schedule/memory/vt/cache_lod.h"
#include "../src/render/schedule/memory/vt/cache_mipmap.h"

#include <luisa/dsl/syntax.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace psycles;
using psycles::test_support::vt_cache::TempDirGuard;
using namespace psycles::scene;
using namespace psycles::compiler;
using namespace psycles::render;
using namespace psycles::render::detail;
using namespace luisa::compute;

void require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error{std::string{message}};
  }
}

void test_source_block_pages() {
  // A non-square image with partial final tiles, followed by authored
  // lower levels. Each block has a unique payload, including its mip.
  for (const auto fmt : {95u, 98u}) {
    std::vector<std::uint8_t> dds(148);
    auto word = [&](std::uint32_t i, std::uint32_t value) {
      for (unsigned j = 0; j < 4; ++j) {
        dds[4u*i + j] = static_cast<std::uint8_t>(value >> (8u * j));
      }
    };
    word(0, 0x20534444u); word(1, 124); word(3, 64); word(4, 128);
    word(7, 5); word(19, 32); word(20, 4); word(21, 0x30315844u);
    word(32, fmt); word(33, 3); word(35, 1);
    std::array<std::size_t, 5> offsets{};
    for (unsigned m = 0; m < 5; ++m) {
      offsets[m] = dds.size();
      for (unsigned b = 0; b < ((32u >> m) * (16u >> m)); ++b) {
        for (unsigned j = 0; j < 16; ++j) {
          dds.push_back(static_cast<std::uint8_t>(b * 47 + j + m * 19 + b / 256));
        }
      }
    }
    const auto layout = VtSourceBlocks::inspect(dds);
    require(layout.levels == 5 && layout.aligned_levels == 5 &&
            (layout.format == VtSourceBlocks::Format::bc7_unorm) == (fmt == 98),
            "source BC mip layout");
    std::array<std::uint8_t, 64 * 64> page{};
    for (unsigned m = 0; m < 5; ++m) {
      const int w = 32 >> m, h = 16 >> m;
      for (int ty = 0; ty * 14 < h; ++ty) {
        for (int tx = 0; tx * 14 < w; ++tx) {
          require(layout.copy_repeat_page(dds, m, tx, ty, 64, 4, page), "BC block gather");
          for (int y = 0; y < 16; ++y) {
            for (int x = 0; x < 16; ++x) {
              const int u = (tx * 14 + x - 1 + w) % w;
              const int v = (ty * 14 + y - 1 + h) % h;
              require(std::memcmp(page.data() + (16*y + x) * 16,
                                  dds.data() + offsets[m] + (v*w + u) * 16, 16) == 0,
                      "BC guard or authored mip changed a block");
            }
          }
        }
      }
    }
    require(!layout.copy_repeat_page(dds, 0, 0, 0, 64, 2, page), "unaligned BC guard");
    require(!layout.copy_repeat_page(dds, 5, 0, 0, 64, 4, page), "BC mip out of range");
    word(35, 2);
    require(!VtSourceBlocks::inspect(dds).levels, "array interpreted as 2D");
    word(35, 1); word(32, 99);
    require(!VtSourceBlocks::inspect(dds).levels, "sRGB interpreted as linear");
    word(32, fmt); word(7, 6);
    dds.resize(dds.size() + 16u);
    const auto tail = VtSourceBlocks::inspect(dds);
    require(tail.levels == 6 && tail.aligned_levels == 5 &&
            !tail.copy_repeat_page(dds, 5, 0, 0, 64, 4, page), "partial BC edge must decode");
    dds.pop_back();
    require(!VtSourceBlocks::inspect(dds).levels, "truncated BC payload");
  }
}

void test_pool_budget() {
  // Check both upload paths against the actual charged rows, including
  // multiple full atlases followed by every possible tail at each width.
  for (auto side : {32u, 64u, 128u}) {
    for (auto rows = 1u; rows <= side; ++rows) {
      for (auto base : {0u, 2u * side * side}) {
        for (auto ptex : {false, true}) {
          const auto n = base + rows * side - 1u;
          const auto layout = VtAtlasLayout::make(n, side, ptex);
          std::uint32_t seen = 0u;
          for (auto i = 0u; i < layout.count(); ++i) {
            const auto h = layout.height(i);
            require(h && (!ptex || std::has_single_bit(h)), "invalid Ptex atlas height");
            for (auto y = 0u; y < h; ++y) {
              for (auto x : {0u, layout.columns - 1u}) {
                const auto p = layout.address(seen + x);
                require(p.atlas == i && p.x == x && p.y == y, "VT atlas address mismatch");
              }
              seen += layout.columns;
            }
          }
          const VtPoolDemand demand{n, 16u, 0u, side, 1u};
          require(seen * 16u == demand.resident_bytes(n), "VT atlas row cost mismatch");
        }
      }
    }
  }
  constexpr VtPoolDemand partial{17, 16, 8, 8, 2};
  static_assert(partial.resident_bytes(16) == 16 * 24);
  static_assert(partial.resident_bytes(17) == 24 * 16 + 17 * 8);
  static_assert(vt_atlas_columns(1, 32) == 1 && vt_atlas_columns(5, 32) == 4);
  static_assert(vt_atlas_columns(1025, 32) == 32);
  // The two small pools are close to complete. Only the oversubscribed
  // pool can contribute, and the allocation must include row padding.
  constexpr std::array pools{VtPoolDemand{2000, 16, 0, 16, 2}, partial,
                             VtPoolDemand{25, 8, 0, 8, 2}};
  constexpr std::array initial{512u, 16u, 20u};
  const auto used = [&](const auto &slots) {
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < slots.size(); ++i) sum += pools[i].resident_bytes(slots[i]);
    return sum;
  };
  auto slots = initial;
  vt_complete_pools(pools, slots, used(initial));
  require(slots[0] >= 448 && slots[1] == 17 && slots[2] == 25 &&
              used(slots) <= used(initial), "mixed VT pool allocation or alignment");
  const auto settled = slots;
  vt_complete_pools(pools, slots, used(initial));
  require(slots == settled, "repeated VT pool planning changed a resident set");
  slots = initial;
  vt_complete_pools(pools, slots, 1);
  require(slots == initial, "insufficient VT budget changed the minimum allocation");
  auto guarded = pools;
  guarded[0].minimum = initial[0];
  vt_complete_pools(guarded, slots, used(initial));
  require(slots == initial, "reclaimed protected dual-mip or admission floor");
  slots = {512, 5, 8};
  const auto small = slots;
  vt_complete_pools(pools, slots, used(slots));
  require(slots == small, "no near-resident pool should preserve proportional budgets");

  // With every format above half residency, the large one is also
  // a completion candidate. Funding a small pool must still be possible.
  {
    std::array mix{VtPoolDemand{1000, 16, 0, 8, 2},
                   VtPoolDemand{100, 32, 0, 8, 2}};
    constexpr std::array quota{800u, 88u};
    constexpr auto budget = 800u * 16u + 88u * 32u;
    auto result = quota;
    vt_complete_pools(mix, result, budget);
    require(result[0] == 768u && result[1] == 100u,
            "nearly resident donor excluded, or final atlas row ignored");
    result = quota;
    mix[0].world_pages = 790u;
    vt_complete_pools(mix, result, budget);
    require(result == quota, "a donor lost covered world pages");
    mix[0].world_pages = 0;
    mix[1].pages = 88u;
    vt_complete_pools(mix, result, budget);
    require(result == quota, "a large pool financed its own completion");
    mix[0].pages = 808u;
    vt_complete_pools(mix, result, budget);
    require(result == quota, "a small shortfall was funded by its own donation");
    vt_complete_pools(mix, result, budget + 8u * 16u);
    require(result[0] == 808u && result[1] == 88u,
            "free space could not complete a large donor");
  }

  // Preserve mixed-pool quotas when the world is absent, already covered,
  // too large for one share, or the potential donor needs its own slots.
  const VtPoolDemand local{10000, 16, 0, 8, 0};
  const VtPoolDemand environment{160, 32, 0, 8, 0};
  constexpr std::uint64_t available = 15360;
  const auto base = vt_plan_pools({local, environment}, available, 2);
  auto hot = environment;
  hot.world_pages = 145;
  const auto covered = vt_plan_pools({local, hot}, available, 2);
  require(base.slots[1] < hot.world_pages && covered.slots[1] == hot.pages &&
              covered.slots[0] < base.slots[0] && covered.slots[0] >= available / 2 / 16 &&
              covered.resident_bytes <= available,
          "a globally accessed pool did not fit within its fair share");
  auto protected_pool = local;
  protected_pool.world_pages = base.slots[0];
  require(vt_plan_pools({protected_pool, hot}, available, 2).slots == base.slots,
          "a world-sensitive donor lost its working set");
  require(vt_plan_pools({local, hot}, 8000, 2).slots ==
              vt_plan_pools({local, environment}, 8000, 2).slots,
          "an oversized world displaced another pool");
  hot.world_pages = 1;
  require(vt_plan_pools({local, hot}, available, 2).slots == base.slots,
          "a covered world changed the proportional allocation");

  // A large environment in its own format competes with many sparse local
  // textures. A full mip chain is larger than the budget, but an equal share
  // can hold a useful subset. Charge row padding and metadata on both sides.
  {
    const VtPoolDemand sky{1280, 32, 8, 8, 0, 1280};
    constexpr auto budget = available + 22u;
    const auto split = vt_plan_pools({local, sky}, budget, 2);
    const auto count = split.slots[1];
    require(count == 192u && sky.resident_bytes(count) <= budget / 2 &&
                sky.resident_bytes(count + 1) > budget / 2 &&
                split.slots[0] >= 480u && split.resident_bytes <= budget,
            "dedicated world format starved by the local virtual page count");
    const auto reversed = vt_plan_pools({sky, local}, budget, 2);
    require(reversed.slots[0] == count && reversed.slots[1] == split.slots[0],
            "world allocation depended on format enumeration order");
    auto pinned = local;
    pinned.simultaneous_pages = 544u;
    const auto guarded_split = vt_plan_pools({pinned, sky}, budget, 2);
    require(guarded_split.slots[0] >= 544u && guarded_split.resident_bytes <= budget,
            "world allocation consumed a simultaneous sampling floor");
  }

  // One page past an atlas row, including a small per-slot decode range.
  const auto tight = vt_plan_pools({partial}, 17 * 24, 2);
  require(tight.slots == std::vector<std::uint32_t>{16u} &&
              tight.resident_bytes == partial.resident_bytes(16),
          "single VT atlas did not account for the last row");
  const auto full = vt_plan_pools({partial}, partial.resident_bytes(17), 2);
  require(full.slots[0] == 17 && full.resident_bytes == partial.resident_bytes(17),
          "a fitting atlas lost a page");
  const VtPoolDemand small_mip{1, 64, 0, 4, 0};
  const auto forced = vt_plan_pools({partial, small_mip}, 1, 2);
  require(forced.slots == std::vector<std::uint32_t>{2u, 1u} &&
              forced.minimum_bytes == 112 && forced.resident_bytes == forced.minimum_bytes,
          "a tiny VT budget hid the cost of mandatory simultaneous samples");
  const std::vector<VtPoolDemand> formats{
      {454, 8, 1, 8, 0}, {73, 16, 0, 16, 0}, {17, 128, 4, 4, 0}, small_mip};
  for (auto level_count : {1u, 2u}) {
    for (std::uint64_t budget = 1; budget < 9000; budget += 7) {
      const auto check = vt_plan_pools(formats, budget, level_count);
      std::uint64_t allocated = 0, minimum = 0, all = 0;
      for (std::size_t i = 0; i < formats.size(); ++i) {
        const auto &fmt = formats[i];
        const auto count = check.slots[i];
        const auto needed = std::min(level_count, fmt.pages);
        require(count >= needed && count <= fmt.pages, "invalid VT capacity");
        allocated += fmt.resident_bytes(count);
        minimum += fmt.resident_bytes(needed);
        all += fmt.resident_bytes(fmt.pages);
      }
      require(check.resident_bytes == allocated && check.minimum_bytes == minimum &&
                  allocated <= std::max(minimum, budget) && (budget < all || allocated == all),
              "VT atlas rows or per-page metadata exceeded the budget");
    }
  }
}

[[nodiscard]] Mat4f translated(float tx, float ty, float tz) noexcept {
  Mat4f m{};
  m.elements[12u] = tx;
  m.elements[13u] = ty;
  m.elements[14u] = tz;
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
  if (auto out = OIIO::ImageOutput::create("vt_mip_test.png", &mem_io);
      out && out->supports("ioproxy")) {
    require(out->open("vt_mip_test.png", spec), "OIIO open PNG mem failed");
    require(out->write_image(OIIO::TypeDesc::UINT8, rgba8.data()),
            "OIIO write PNG mem failed");
    require(out->close(), "OIIO close PNG mem failed");
    return std::vector<std::uint8_t>(encoded_u8.begin(), encoded_u8.end());
  }
  const TempDirGuard tmp{"psycles_vt_mip_test"};
  const auto temp_path = tmp.dir / "tmp.png";
  auto out = OIIO::ImageOutput::create(temp_path.string());
  require(out != nullptr, "OIIO PNG output create failed");
  require(out->open(temp_path.string(), spec), "OIIO PNG open failed");
  require(out->write_image(OIIO::TypeDesc::UINT8, rgba8.data()),
          "OIIO PNG write failed");
  require(out->close(), "OIIO PNG close failed");
  std::ifstream ifs{temp_path, std::ios::binary | std::ios::ate};
  require(ifs.is_open(), "temp PNG reopen failed");
  const auto sz = static_cast<std::size_t>(ifs.tellg());
  std::vector<std::uint8_t> bytes(sz);
  ifs.seekg(0);
  ifs.read(reinterpret_cast<char *>(bytes.data()),
           static_cast<std::streamsize>(sz));
  return bytes;
#else
  (void)width;
  (void)height;
  throw std::runtime_error{"PSYCLES_WITH_OPENIMAGEIO is required for test PNG"};
#endif
}

// High-frequency checker/stripe pattern whose mip 0 averages cleanly to smoother
// intermediate colors at coarser mip levels so mip 0 vs isotropic are distinctly
// separable while remaining exact against direct multi-mip reference.
[[nodiscard]] std::vector<std::uint8_t> make_mipmap_pattern_png(
    std::uint32_t width, std::uint32_t height,
    std::uint8_t r_bias = 20u, std::uint8_t g_bias = 30u,
    std::uint8_t b_bias = 40u) {
  std::vector<std::uint8_t> px(static_cast<std::size_t>(width) * height * 4u);
  for (std::uint32_t y = 0u; y < height; ++y) {
    for (std::uint32_t x = 0u; x < width; ++x) {
      const std::size_t o = (static_cast<std::size_t>(y) * width + x) * 4u;
      const bool fine_chk = ((x ^ y) & 1u) != 0u;
      const bool coarse_chk = (((x >> 4u) ^ (y >> 4u)) & 1u) != 0u;
      const float u_grad = static_cast<float>(x) / static_cast<float>(std::max(width, 1u));
      const float v_grad = static_cast<float>(y) / static_cast<float>(std::max(height, 1u));
      const std::uint32_t r =
          (fine_chk ? 220u : 20u) + static_cast<std::uint32_t>(u_grad * 30.0f) + r_bias;
      const std::uint32_t g =
          (coarse_chk ? 180u : 45u) + static_cast<std::uint32_t>(v_grad * 40.0f) + g_bias;
      const std::uint32_t b =
          ((x + y) % 3u == 0u ? 200u : 40u) + b_bias;
      px[o + 0u] = static_cast<std::uint8_t>(std::min(r, 255u));
      px[o + 1u] = static_cast<std::uint8_t>(std::min(g, 255u));
      px[o + 2u] = static_cast<std::uint8_t>(std::min(b, 255u));
      px[o + 3u] = 255u;
    }
  }
  return encode_png_rgba8(width, height, px);
}

[[nodiscard]] TriangleMeshDesc make_tilted_foreshortened_quad(
    MaterialId material) {
  // Large quad sloping away from camera (-Z), creating magnification near
  // bottom edge and strong minification toward the far top edge.
  TriangleMeshDesc mesh;
  mesh.positions = {
      {-2.2f, -1.6f, 0.2f},
      { 2.2f, -1.6f, 0.2f},
      { 2.2f,  4.0f, -18.0f},
      {-2.2f,  4.0f, -18.0f}};
  const Vec3f n{0.0f, 0.96f, 0.28f};
  mesh.normals = {MeshAttributeDomain::point, {n, n, n, n}};
  mesh.uv = {MeshAttributeDomain::corner,
             {{0.0f, 0.0f},
              {1.0f, 0.0f},
              {1.0f, 1.0f},
              {0.0f, 0.0f},
              {1.0f, 1.0f},
              {0.0f, 1.0f}}};
  mesh.material_slots = {material};
  mesh.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
  mesh.triangle_material_slots = {0u, 0u};
  return mesh;
}

[[nodiscard]] ShaderGraph make_mapped_image_emission_shader(
    ImageId image_id,
    Vec3f location,
    Vec3f rotation,
    Vec3f scale,
    std::string_view interpolation,
    std::string_view extension) {
  ShaderGraph graph;
  const auto tc = graph.add_node(node_type::texture_coordinate, "TexCoord");
  const auto p2v = graph.add_node(node_type::point_to_vector, "UvToVec");
  const auto map = graph.add_node(node_type::mapping, "Mapping");
  const auto tex = graph.add_node(node_type::image_texture, "Image");
  const auto em = graph.add_node(node_type::emission, "Emission");
  require(
      graph.set_property(map, "VectorType", SocketValue::string("POINT")) &&
          graph.set_input(map, "Location", SocketValue::vector(location)) &&
          graph.set_input(map, "Rotation", SocketValue::vector(rotation)) &&
          graph.set_input(map, "Scale", SocketValue::vector(scale)) &&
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
                             SocketValue::string("Non-Color")) &&
          graph.set_property(tex, "UnassociateAlpha",
                             SocketValue::boolean(false)) &&
          graph.connect({tc, "UV"}, p2v, "Point") &&
          graph.connect({p2v, "Vector"}, map, "Vector") &&
          graph.connect({map, "Vector"}, tex, "Vector") &&
          graph.connect({tex, "Color"}, em, "Color") &&
          graph.set_input(em, "Strength", SocketValue::floating(1.0f)),
      "failed to configure mapped image emission shader");
  graph.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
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
    const double diff = std::abs(
        static_cast<double>(a->pixels[i]) - static_cast<double>(b->pixels[i]));
    sum_sq += diff * diff;
    metrics.max_abs = std::max(metrics.max_abs, diff);
    ++count;
  }
  metrics.rmse = count > 0u ? std::sqrt(sum_sq / static_cast<double>(count)) : 0.0;
  return metrics;
}

struct RenderOutcome {
  io::MemoryOutputSink sink;
  VirtualTextureCacheStats post_init_stats;
  VirtualTextureCacheStats final_stats;
  bool has_vt{false};
};

[[nodiscard]] RenderOutcome run_scene(
    Device &device,
    const SceneSnapshot &scene,
    const VirtualTextureCacheOptions &vt_options,
    TextureMipMode direct_mip_mode,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t spp) {
  Engine renderer{
      Device{device.impl_shared()},
      {.next_event_estimation = true,
       .enable_fast_math = true,
       .scheduler = PathScheduler::wavefront_staged,
       .wavefront_frame_capacity = 8192u,
       .virtual_texture_cache = vt_options,
       .direct_texture_mip_mode = direct_mip_mode}};
  const auto compilation = renderer.compile_scene(scene);
  if (!compilation.ok()) {
    for (const auto &d : compilation.diagnostics) {
      std::cerr << "Compile error: " << d.message << '\n';
    }
  }
  require(compilation.ok(), "compile_scene failed");

  RenderSettings settings;
  settings.full_extent = {width, height};
  settings.window = {.x = 0u, .y = 0u, .width = width, .height = height};
  settings.integrator.max_bounces = 4u;
  settings.integrator.direct_light_sampling =
      DirectLightSampling::multiple_importance_sampling;
  settings.seed = 42u;
  settings.passes = {{.kind = PassKind::combined, .name = "Combined", .channels = 4u}};

  auto session = renderer.create_session(*compilation.scene, settings);
  require(bool(session), "create_session returned null");

  RenderOutcome out;
  const auto *native =
      dynamic_cast<const DeviceScene *>(compilation.scene.get());
  if (native != nullptr && native->data()->virtual_texture_cache != nullptr) {
    out.has_vt = true;
    out.post_init_stats = native->data()->virtual_texture_cache->stats();
  }
  require(session->render_samples(
              {.first = 0u, .count = spp, .offset = 0u, .total = spp}, out.sink),
          "render_samples failed");
  if (native != nullptr && native->data()->virtual_texture_cache != nullptr) {
    out.final_stats = native->data()->virtual_texture_cache->stats();
  }
  return out;
}

void test_lod_math_and_invalid_gradient_fallback(Device &device) {
  std::cout << "[Mip Test 1] LOD math & invalid gradient fallback...\n";
  struct Case {
    luisa::float4 grads; // dux, duy, dvx, dvy
    luisa::uint width;
    luisa::uint height;
    luisa::uint mip_count;
    luisa::uint is_closest;
    float expected_lod;
    luisa::uint expected_mip0;
    luisa::uint expected_mip1;
    float expected_frac;
  };
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const std::vector<Case> cases{
      {{qnan, 0.0f, 0.0f, 0.0f}, 512u, 128u, 10u, 0u, 0.0f, 0u, 0u, 0.0f},
      {{inf, 0.0f, 0.0f, 0.0f}, 512u, 128u, 10u, 0u, 0.0f, 0u, 0u, 0.0f},
      {{0.0f, -inf, 0.0f, 0.0f}, 512u, 128u, 10u, 0u, 0.0f, 0u, 0u, 0.0f},
      {{0.0f, 0.0f, 0.0f, 0.0f}, 512u, 128u, 10u, 0u, 0.0f, 0u, 0u, 0.0f},
      // Magnification -> clamped to mip 0
      {{0.5f / 512.0f, 0.0f, 0.0f, 0.25f / 128.0f}, 512u, 128u, 10u, 0u, 0.0f, 0u, 0u, 0.0f},
      // Separate width vs height scaling on 512x128:
      {{8.0f / 512.0f, 0.0f, 0.0f, 1.0f / 128.0f}, 512u, 128u, 10u, 0u, 3.0f, 3u, 3u, 0.0f},
      {{1.0f / 512.0f, 0.0f, 0.0f, 8.0f / 128.0f}, 512u, 128u, 10u, 0u, 3.0f, 3u, 3u, 0.0f},
      // Fractional LOD = 1.5 (max_len2 = 8 -> log2(8)*0.5 = 1.5)
      {{std::sqrt(8.0f) / 512.0f, 0.0f, 0.0f, 1.0f / 128.0f}, 512u, 128u, 10u, 0u, 1.5f, 1u, 2u, 0.5f},
      // Closest rounds 1.6 -> 2
      {{std::pow(2.0f, 1.6f) / 512.0f, 0.0f, 0.0f, 0.0f}, 512u, 128u, 10u, 1u, 1.6f, 2u, 2u, 0.0f},
      // Clamp to max_mip (mip_count - 1)
      {{4096.0f / 512.0f, 0.0f, 0.0f, 0.0f}, 512u, 128u, 10u, 0u, 9.0f, 9u, 9u, 0.0f},
  };
  const std::uint32_t n = static_cast<std::uint32_t>(cases.size());
  auto grad_buf = device.create_buffer<luisa::float4>(n);
  auto meta_buf = device.create_buffer<luisa::uint4>(n);
  auto out_buf = device.create_buffer<luisa::float4>(n);
  std::vector<luisa::float4> host_g(n);
  std::vector<luisa::uint4> host_m(n);
  for (std::uint32_t i = 0u; i < n; ++i) {
    host_g[i] = cases[i].grads;
    host_m[i] = luisa::make_uint4(
        cases[i].width, cases[i].height, cases[i].mip_count, cases[i].is_closest);
  }
  auto stream = device.create_stream();
  auto kernel = device.compile<1>([&](BufferFloat4 gbuf, BufferUInt4 mbuf, BufferFloat4 obuf) noexcept {
    const auto i = dispatch_x();
    const auto g = gbuf.read(i);
    const auto m = mbuf.read(i);
    const auto duv_dx = make_float2(g.x, g.z);
    const auto duv_dy = make_float2(g.y, g.w);
    const auto lod = vt_compute_isotropic_lod(duv_dx, duv_dy, m.x, m.y, m.z);
    const auto sel = vt_select_mip_levels(lod, m.z, m.w != 0u);
    obuf.write(i, make_float4(lod, cast<float>(sel.mip0), cast<float>(sel.mip1), sel.frac));
  });
  std::vector<luisa::float4> host_out(n);
  stream << grad_buf.copy_from(host_g.data())
         << meta_buf.copy_from(host_m.data())
         << kernel(grad_buf, meta_buf, out_buf).dispatch(n)
         << out_buf.copy_to(host_out.data())
         << synchronize();
  for (std::uint32_t i = 0u; i < n; ++i) {
    const auto &c = cases[i];
    const auto got = host_out[i];
    require(std::abs(got.x - c.expected_lod) < 1e-4f,
            "LOD mismatch at case " + std::to_string(i));
    require(static_cast<std::uint32_t>(std::lround(got.y)) == c.expected_mip0,
            "mip0 mismatch at case " + std::to_string(i));
    require(static_cast<std::uint32_t>(std::lround(got.z)) == c.expected_mip1,
            "mip1 mismatch at case " + std::to_string(i));
    require(std::abs(got.w - c.expected_frac) < 1e-4f,
            "frac mismatch at case " + std::to_string(i));
  }
}

#if defined(PSYCLES_WITH_OPENIMAGEIO)
void test_native_exr_pages() {
  const psycles::test_support::NativeExrFixture native{true, true};
  // Carry an ordinary UTF-8 asset name through the probe and both decode paths.
  const auto dir = native.path.parent_path() / (native.path.stem().string() + std::string(120, 'd'));
  const auto file = dir / std::filesystem::path{std::u8string(125, u8't') + u8"-\u7eb9\u7406.1001.exr"};
  require(file.native().size() > 260u, "expected a long EXR fixture path");
  const auto path = io::image_path_utf8(file);
  require(io::image_path_from_utf8(path) == file, "UTF-8 path round trip failed");
#ifdef _WIN32
  const auto disk = io::image_read_name(file);
  require(disk.starts_with(R"(\\?\)") && !path.starts_with(R"(\\?\)") &&
              disk.find('/') == std::string::npos &&
              io::image_read_name(io::image_path_from_utf8(disk)) == disk,
          "extended prefix should be applied once, only at the I/O boundary");
  // Transform a synthetic UNC path without trying to access a network share.
  const auto tail = std::wstring(140, L'x') + L"\\" + std::wstring(120, L'y') + L".exr";
  require(io::image_read_path(L"//server/share/./" + tail).native() ==
              LR"(\\?\UNC\server\share\)" + tail,
          "UNC path prefix or separator error");
#endif
  // Win32 reserves room for a short child name when creating a directory.
  // Use the same extended path for setup, decoding and cleanup even when
  // the parent alone is a few characters short of MAX_PATH.
  const auto disk_file = io::image_read_path(file);
  const auto disk_dir = disk_file.parent_path();
  require(std::filesystem::create_directory(disk_dir), "test directory creation failed");
  struct Cleanup {
    std::filesystem::path file, dir;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove(file, ec);
      std::filesystem::remove(dir, ec);
    }
  } cleanup{disk_file, disk_dir};
  require(std::filesystem::copy_file(native.path, cleanup.file), "long path EXR copy failed");
  require(read_scene_image_file_bytes(path).has_value(), "long path EXR byte read failed");
  const auto probe = probe_scene_image_info_from_file(path, "pattern.exr");
  require(probe && probe->native_mip_count == 7u, "missing patterned mip chain");
  io::NativeExrReader reader{io::image_path_from_utf8(path), *probe};
  constexpr std::uint32_t side = 64u, border = 2u, logical = side - 2u * border;
  std::vector<luisa::float4> reference(side * side);
  std::vector<std::uint8_t> page(reference.size() * sizeof(luisa::float4));
  for (const auto alpha : {ImageAlphaType::straight, ImageAlphaType::ignore}) {
    io::DecodedImageRgba base;
    std::vector<VtFloat4MipLevel> tail;
    require(read_scene_native_mips(path, *probe, alpha, ImageColorSpace::acescg, base, tail),
            "native EXR reference decode failed");
    io::DecodedImageRgba partial;
    std::vector<VtFloat4MipLevel> suffix;
    require(read_scene_native_mips(path, *probe, alpha, ImageColorSpace::acescg, partial, suffix, 2u) &&
                partial.width == base.width && partial.height == base.height &&
                partial.float_pixels.empty() && suffix.size() == tail.size() && suffix[0].rgba.empty(),
            "native EXR tail decoded excluded levels or renumbered a mip");
    for (std::size_t i = 1; i < tail.size(); ++i) {
      require(!tail[i].rgba.empty() && tail[i].rgba.size() == suffix[i].rgba.size() &&
                  std::memcmp(tail[i].rgba.data(), suffix[i].rgba.data(),
                              tail[i].rgba.size() * sizeof(tail[i].rgba[0])) == 0,
              "native EXR tail changed authored float texels");
    }
    for (std::uint32_t m = 0; m < probe->native_mip_count; ++m) {
      const auto width = probe->width >> m, height = probe->height >> m;
      const auto *pixels = m ? tail[m - 1u].rgba.data() : base.float_pixels.data();
      for (std::uint32_t ext = 0; ext < 4; ++ext) {
        for (std::uint32_t y = 0; y * logical < height; ++y) {
          for (std::uint32_t x = 0; x * logical < width; ++x) {
            vt_pack_float4_tile(pixels, width, height, x, y, ext, side, logical, border, reference);
            require(vt_read_native_exr_page(reader, alpha, ImageColorSpace::acescg,
                                            m, x, y, ext, side, border, page) &&
                        std::memcmp(reference.data(), page.data(), page.size()) == 0,
                    "sparse EXR page differed from full decode at mip " + std::to_string(m) +
                    " extension " + std::to_string(ext));
          }
        }
      }
    }
  }
  auto stale = *probe;
  stale.width *= 2;
  const auto previous = page;
  io::NativeExrReader changed{io::image_path_from_utf8(path), stale};
  require(!vt_read_native_exr_page(changed, ImageAlphaType::straight, ImageColorSpace::data,
                                   0, 0, 0, 2, side, border, page) && page == previous,
          "a stale native EXR probe published a partial page");
}

void test_native_exr_cache() {
  require(vt_native_budget(1024, 4096, 256, UINT64_MAX, true) == 512 &&
          vt_native_budget(1024, 8192, 256, UINT64_MAX, true) == 768 &&
          vt_native_budget(1024, 8192, 256, UINT64_MAX, false) == 0 &&
          vt_native_budget(1024, 0, 256, UINT64_MAX, true) == 0 &&
          vt_native_budget(1024, 4096, 256, 0, true) == 0, "native RAM cap");
  const auto format = [](std::array<float,4> pixel) {
    VtNativeRange range;
    range.inspect(pixel);
    return range.format();
  };
  require(format({.25f,.25f,.25f,1}) == VtTileFormat::bc4 &&
          format({1,0,0,.5f}) == VtTileFormat::bc7 &&
          format({5,1,0,1}) == VtTileFormat::bc6h &&
          format({-2,-2,-2,1}) == VtTileFormat::float1 &&
          format({1,-1,0,1}) == VtTileFormat::float4 &&
          format({5,1,0,.25f}) == VtTileFormat::float4 &&
          format({65536,0,0,1}) == VtTileFormat::float4, "native BC range guard");
  std::array<float,64> hdr;
  hdr.fill(1.0f);
  std::array<std::uint8_t,16> block{};
  hdr[0] = -0.01f;
  require(!vt_encode_native_page(hdr, 4, VtTileFormat::bc6h, block) &&
          !vt_encode_native_page(hdr, 4, VtTileFormat::bc7, block), "negative silently clipped");
  hdr[0] = 2.0f;
  require(vt_encode_native_page(hdr, 4, VtTileFormat::bc6h, block), "positive HDR not encoded");
  hdr[3] = 0.5f;
  require(!vt_encode_native_page(hdr, 4, VtTileFormat::bc6h, block), "lost alpha");
  std::array<std::uint8_t,16 + vt_range_bytes> scaled{};
  hdr[4] = -0.25f;
  require(vt_encode_native_page(hdr, 4, VtTileFormat::bc7, scaled, true),
          "adaptive negative or HDR alpha");
  std::array<float,vt_range_words> transform{};
  std::memcpy(transform.data(), scaled.data()+16, vt_range_bytes);
  require(transform == std::array<float,8>{-.25f,1.f,1.f,.5f,2.25f,0.f,0.f,.5f},
          "adaptive offset, range or constant channel");
  std::array<std::uint8_t,8 + vt_range_bytes> gray{};
  require(!vt_encode_native_page(hdr, 4, VtTileFormat::bc4, gray, true),
          "BC4 discarded color or alpha");
  hdr.fill(1.f);
  hdr[0] = hdr[1] = hdr[2] = -4.f;
  require(vt_encode_native_page(hdr, 4, VtTileFormat::bc4, gray, true),
          "BC4 negative scalar");
  hdr[1] = std::numeric_limits<float>::quiet_NaN();
  require(!vt_encode_native_page(hdr, 4, VtTileFormat::bc7, scaled, true) &&
          !vt_encode_native_page(hdr, 4, VtTileFormat::bc7, block, true),
          "invalid adaptive block");
  const psycles::test_support::NativeExrFixture image{true, true};
  const auto probe = probe_scene_image_info_from_file(image.path.string(), "range.exr");
  std::size_t n = 0;
  require(probe && io::visit_exr_native_bands(image.path, *probe, [&](io::DecodedImageRgba &band) {
    n += band.float_pixels.size() / 4u;
    return true;
  }) && n == 5461, "range scan skipped an authored mip");
  VtPrepackedPageKey a{};
  a.image.source = vt_make_source_identity_key({}, 64,64,probe->storage, ImageAlphaType::straight,
        ImageColorSpace::acescg, image.path.string(), probe->native_mip_count);
  a.image.physical_tile_size = 64;
  a.image.tile_border = 2;
  a.image.compression = vt_disk_compression_tag(VtTileFormat::bc7);
  auto affine = a;
  affine.image.compression |= vt_native_range_flag;
  require(vt_native_has_range(affine) && !vt_native_has_range(a) &&
          vt_native_key(affine) != vt_native_key(a), "native pack BC transform collision");
  auto b = a;
  ++b.image.mip_level;
  auto stale = a;
  ++stale.image.source.content_hash_hi;
  auto other = a;
  other.image.compression = vt_disk_compression_tag(VtTileFormat::bc6h);
  std::vector<std::uint8_t> page(4096, 0xa5u), copy(page.size());
  auto path = image.path;
  path += ".vtpack";
  using Hit = VtNativePages::Hit;
  {
    const auto p = page.size();
    require(vt_native_budget(16*p, 64*p, p, 6*p, true) == 4*p &&
            vt_native_reuse_limit(16*p, 64*p, 6*p) == 6*p &&
            vt_native_reuse_limit(8*p, 64*p, UINT64_MAX) == 6*p &&
            vt_native_reuse_limit(16*p, 64*p, UINT64_MAX) == 8*p &&
            vt_native_reuse_limit(16*p, 0, UINT64_MAX) == 0, "native reuse limits");
    VtNativePages off(0, 8*p);
    off.keep(7, page);
    require(off.limit() == 0 && off.bytes() == 0, "disabled page cache grew");
    VtNativePages cache(4*p, 6*p);
    for (unsigned i = 0; i < 10; ++i) cache.keep(i, page);
    require(cache.bytes() == 4*p && cache.limit() == 4*p && cache.evictions == 6,
            "one-pass stream enlarged host cache");
    for (unsigned i = 0; i < 10; ++i)
      require(cache.get(9, a, copy) == Hit::memory && page == copy, "native reuse hit");
    require(cache.limit() == 5*p, "one hot page enlarged host cache repeatedly");
    cache.keep(10, page);
    require(cache.get(8, b, copy) == Hit::memory && cache.get(7, a, copy) == Hit::memory &&
            cache.limit() == 6*p, "reuse exceeded explicit ceiling");
    cache.keep(11, page);
    require(cache.bytes() == 6*p && cache.evictions == 6, "reused set did not fit");
    cache.set_host_room(2*p);
    cache.keep(12, page);
    require(cache.bytes() == 2*p && cache.limit() == 2*p &&
            cache.get(11, a, copy) == Hit::memory, "native pages displaced a decoded image");
    cache.set_host_room(16*p);
    require(cache.limit() == 6*p, "native cache failed to recover");
    cache.clear_memory();
    require(cache.limit() == 4*p && cache.bytes() == 0, "native reuse survived invalidation");
  }
  {
    auto race = path;
    race += ".race";
    VtNativeOutput first, second;
    require(first.open(race) && second.open(race), "concurrent pack creation");
    first.stream.put('a');
    second.stream.put('b');
    require(first.publish() && !second.publish(), "overwrote the first published pack");
    require(std::ifstream(race, std::ios::binary).get() == 'a', "published pack changed");
    std::filesystem::remove(race);
  }
  {
    // Starting with record 2, 121 ordinary records and one longer
    // payload position the next header 32 bytes before a 256 KiB edge.
    // Include two large payloads and another dense run after the edge.
    auto mixed = path;
    mixed += ".mixed";
    constexpr auto count = 265u;
    constexpr auto limit = 2u << 20u;
    const auto key = [&](unsigned i) {
      auto k = a;
      k.tile_x = i;
      return k;
    };
    const auto bytes = [](unsigned i) {
      const auto size = i == 123u ? 2624u : (i == 125u || i == 126u ? 262144u : 2080u);
      return std::vector<std::uint8_t>(size, static_cast<std::uint8_t>(i));
    };
    {
      VtNativePages cache(0);
      require(cache.open(mixed, limit), "open mixed native pack");
      for (auto i = 0u; i < count; ++i) { cache.put(i, key(i), bytes(i)); }
      require(cache.disk_writes == count && cache.publish(), "publish mixed native pack");
    }
    {
      VtNativePages cache(0);
      require(cache.open(mixed, limit, true) && cache.indexed() == count, "index mixed native pack");
      for (auto i = count; i-- > 0u;) {
        const auto expected = bytes(i);
        std::vector<std::uint8_t> data(expected.size());
        require(cache.get(i, key(i), data) == Hit::disk && data == expected,
                "native pack index changed a payload");
      }
    }
    std::filesystem::resize_file(mixed, 8u + 2u * (64u + 2080u) + 262144u);
    VtNativePages truncated(0);
    require(!truncated.open(mixed, limit, true) && truncated.indexed() == 0u,
            "truncated header at the window edge accepted");
    std::filesystem::remove(mixed);
  }
  {
    auto chain = path;
    chain += ".chain";
    const auto part = [&](unsigned i) {
      auto p = chain;
      if (i) p += ".part-" + std::to_string(i);
      return p;
    };
    constexpr std::uint64_t limit = 8u << 20u;
    const auto key = [&](unsigned i) {
      auto k = a;
      k.tile_y = i;
      return k;
    };
    const auto value = [](unsigned i) {
      return std::vector<std::uint8_t>(4096u, static_cast<std::uint8_t>(i + 31u));
    };
    for (auto i = 0u; i < 4u; ++i) {
      VtNativePages writer(0);
      require(writer.open(part(i), limit), "open native pack segment");
      for (auto j = 0u; j < 32u; ++j) writer.put(j, key(i + j * 4u), value(i));
      if (i) writer.put(0u, key(0u), value(i));
      require(writer.publish(), "publish native pack segment");
    }
    for (const auto threads : {1u, 2u, 4u}) {
      VtNativePages cache(0);
      require(cache.open(chain, limit, true, true, threads) && !cache.writing() &&
              cache.indexed() == 128u, "incorrect native pack union");
      require(cache.scan_width() == std::min<std::size_t>(threads, psycles::default_parallel_threads()),
              "wrong native pack scan width");
      for (auto i = 4u; i-- > 0u;) {
        require(cache.get(i, key(i), copy) == Hit::disk && copy == value(i),
                "worker completion order changed native pack precedence");
      }
    }
    {
      VtNativePages cache(0);
      require(cache.open(chain, limit, true, true, 4u, 0u) && cache.scan_width() == 1u &&
              cache.indexed() == 128u, "native pack parallel scan ignored its memory allowance");
    }
    {
      VtNativePages cache(0);
      const auto cap = std::filesystem::file_size(chain) + std::filesystem::file_size(part(1u));
      require(cache.open(chain, cap, false, true, 4u) && !cache.writing() &&
              cache.indexed() == 64u && cache.get(2u, key(2u), copy) == Hit::miss,
              "parallel pack scan exceeded the aggregate disk limit");
    }
    std::filesystem::resize_file(part(2u), 125u);
    {
      VtNativePages cache(0);
      require(cache.open(chain, limit, false, true, 4u) && !cache.writing() &&
              cache.indexed() == 64u && cache.get(3u, key(3u), copy) == Hit::miss &&
              cache.get(0u, key(0u), copy) == Hit::disk && copy == value(0u),
              "parallel scan published a segment after an invalid one");
    }
    for (auto i = 0u; i < 4u; ++i) std::filesystem::remove(part(i));
  }
  {
    VtNativePages cache(page.size());
    require(cache.open(path, 4300), "native pack create");
    cache.put(7, a, page);
    require(cache.get(7, a, copy) == Hit::memory && copy == page, "native RAM hit");
    cache.put(8, b, copy);
    require(cache.evictions == 1 && cache.bytes() == page.size() &&
            cache.get(8, b, copy) == Hit::memory && cache.disk_writes == 1,
            "host or file budget exceeded");
    copy.assign(page.size(), 0);
    require(cache.reading() && cache.has_record(a, page.size()) &&
            !cache.has_record(b, page.size()) && cache.get(7, stale, copy, false) == Hit::miss &&
            cache.get(7, a, copy) == Hit::disk && copy == page &&
            cache.evictions == 2 && cache.bytes() == page.size() &&
            !std::filesystem::exists(path), "evicted page was not recovered from the private segment");
    require(cache.publish(), "native page publish");
  }
  {
    VtNativePages cache(0);
    require(cache.open(path, 4300) && cache.indexed() == 1 && !cache.writing(), "native pack reopen");
    require(cache.get(0,b,copy) == Hit::miss && cache.get(7,stale,copy) == Hit::miss &&
            cache.get(0,other,copy) == Hit::miss, "stale page accepted");
    copy.assign(page.size(),0);
    require(cache.get(27,a,copy) == Hit::disk && copy == page && cache.bytes() == 0,
            "disk page depended on original IDs or exceeded RAM limit");
  }
  // Ordinary textures skip the native RAM tier. Exercise append after
  // readback, wrong sizes, duplicate writes and abort without publication.
  {
    auto pending = path;
    pending += ".pending";
    {
      VtNativePages cache(0);
      require(cache.open(pending, 20000u), "empty writer");
      cache.put(1, a, page, false);
      auto wrong = std::span<std::uint8_t>(copy).first(page.size() - 1);
      require(cache.get(1, a, wrong, false) == Hit::miss, "private page size mismatch");
      copy.assign(page.size(), 0);
      require(cache.get(2, a, copy, false) == Hit::disk && copy == page, "regular private page miss");
      auto distinct = page;
      distinct.front() ^= 0xffu;
      cache.put(2, b, distinct, false);
      cache.put(3, a, distinct, false);
      require(cache.disk_writes == 2 && cache.bytes() == 0 &&
              cache.get(3, b, copy, false) == Hit::disk && copy == distinct &&
              cache.get(4, a, copy, false) == Hit::disk && copy == page,
              "append after readback changed page bytes");
      VtNativePages other_reader(0);
      require(!other_reader.open(pending, 20000u, true), "unpublished pages escaped to another reader");
    }
    require(!std::filesystem::exists(pending), "aborted private segment was published");
  }
  const auto original_bytes = std::filesystem::file_size(path);
  auto extra = path;
  extra += ".part-1";
  auto next = path;
  next += ".part-2";
  {
    VtNativePages cache(0);
    require(cache.open(path, 8200u, false, true) && cache.reading(),
            "open base under small residual budget");
    cache.put(8, b, page);
    require(cache.disk_writes == 0, "aggregate limit exceeded");
  }
  require(!std::filesystem::exists(extra), "no partial extension on budget miss");
  {
    VtNativePages cache(0);
    require(cache.open(path, 20000u, false, true) && cache.reading() && cache.writing(),
            "extension open");
    require(cache.get(27, a, copy) == Hit::disk && copy == page,
            "base unavailable while recording new pages");
    cache.put(27, a, page);
    cache.put(27, b, page);
    cache.put(27, b, page);
    require(cache.disk_writes == 1 && cache.get(8, b, copy, false) == Hit::disk &&
            copy == page && cache.get(7, a, copy, false) == Hit::disk && copy == page &&
            !std::filesystem::exists(extra) && cache.publish(), "append only new page keys");
  }
  require(std::filesystem::file_size(path) == original_bytes &&
          std::filesystem::file_size(extra) == original_bytes, "base pack changed");
  {
    VtNativePages cache(0);
    require(cache.open(path, 20000u, false, true) && cache.indexed() == 2u &&
            cache.get(9,b,copy) == Hit::disk && copy == page &&
            cache.get(4,a,copy) == Hit::disk && copy == page,
            "immutable pack union");
  }
  require(!std::filesystem::exists(next), "cache replay created an empty file");
  std::filesystem::resize_file(extra, 100u);
  {
    VtNativePages cache(0);
    require(cache.open(path, 20000u, false, true) && cache.indexed() == 1u &&
            !cache.writing() && cache.get(27,a,copy) == Hit::disk &&
            cache.get(28,b,copy) == Hit::miss, "invalid extension damaged base");
  }
  std::filesystem::remove(extra);
  {
    std::fstream stream(path, std::ios::binary | std::ios::in | std::ios::out);
    stream.seekp(-1,std::ios::end);
    stream.put(0);
  }
  {
    VtNativePages cache(0);
    require(cache.open(path,4300) && cache.get(0,a,copy) == Hit::miss, "corrupt page accepted");
  }
  std::filesystem::resize_file(path, 137);
  {
    VtNativePages cache(0);
    require(!cache.open(path,4300), "partial file accepted");
  }
  std::filesystem::remove(path);
}

void test_native_exr_host() {
  test_native_exr_cache();
  test_native_exr_pages();
  const psycles::test_support::NativeExrFixture native;
  const auto path = native.path.string();
  const auto info = probe_scene_image_info_from_file(path, "albedo.exr");
  require(info && info->native_mip_count == 7u, "expected a complete 64x64 EXR mip pyramid");
  const auto key = [&](ImageColorSpace cs, std::uint8_t levels) {
    return vt_make_source_identity_key({}, info->width, info->height, info->storage,
                                      ImageAlphaType::straight, cs, path, levels);
  };
  require(key(ImageColorSpace::acescg, 7u) != key(ImageColorSpace::acescg, 0u) &&
          key(ImageColorSpace::data, 7u) != key(ImageColorSpace::acescg, 7u),
          "native, generated and color-converted pages must not alias");
  io::DecodedImageRgba base;
  std::vector<VtFloat4MipLevel> tail;
  require(read_scene_native_mips(path, *info, ImageAlphaType::straight,
                                 ImageColorSpace::data, base, tail) &&
              tail.size() == 6 && tail.back().rgba[0] == 0.75f && tail.back().rgba[3] == 0.5f,
          "data mip should not be transformed or premultiplied");
  require(read_scene_native_mips(path, *info, ImageAlphaType::straight,
                                 ImageColorSpace::acescg, base, tail) && tail.size() == 6,
          "ACEScg mip chain decode failed");
  for (const auto &m : tail) {
    const float red = (1.70505099f * 0.75f - 0.62179212f * 0.25f - 0.08325887f * 0.125f) * 0.5f;
    require(std::abs(m.rgba[0] - red) < 1.e-6f && m.rgba[3] == 0.5f,
            "native EXR level has inconsistent color or alpha");
  }
}

void test_native_exr_render(Device &device) {
  const psycles::test_support::NativeExrFixture native;
  SceneSnapshot scene;
  scene.images.emplace(ImageId{1u},
      ImageDesc{.name = "native.exr", .source_format = "exr",
                .color_space = ImageColorSpace::acescg, .alpha_type = ImageAlphaType::straight,
                .width = 64, .height = 64, .source_path = native.path.string()});
  scene.materials.emplace(MaterialId{1u},
      MaterialDesc{.name = "NativeMip",
                   .shader = make_mapped_image_emission_shader(
                       ImageId{1u}, {}, {}, {8.f, 8.f, 1.f}, "Linear", "REPEAT")});
  scene.geometries.emplace(GeometryId{1u}, make_tilted_foreshortened_quad(MaterialId{1u}));
  scene.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "Quad", .geometry = GeometryId{1u}});
  scene.cameras.emplace(CameraId{1u}, CameraDesc{.name = "Test",
      .projection = CameraProjection::perspective, .transform = translated(0.f, 0.f, 2.5f),
      .field_of_view = 0.85f});
  scene.active_camera = CameraId{1u};
  scene.world_sampling = WorldSampling::none;
  const VirtualTextureCacheOptions direct{.enabled = false};
  const VirtualTextureCacheOptions vt{.enabled = true,
      .gpu_cache_budget_bytes = 16ull * 1024ull * 1024ull,
      .physical_tile_size = 64u, .mip_mode = TextureMipMode::isotropic};
  const auto fine = run_scene(device, scene, direct, TextureMipMode::mip0, 64u, 64u, 2u);
  const auto full = run_scene(device, scene, direct, TextureMipMode::isotropic, 64u, 64u, 2u);
  const auto paged = run_scene(device, scene, vt, TextureMipMode::isotropic, 64u, 64u, 2u);
  const auto parity = compare_combined_pass(full.sink, paged.sink);
  const auto separation = compare_combined_pass(fine.sink, full.sink);
  require(paged.final_stats.native_exr_page_decodes > 0u,
          "native EXR VT render did not use sparse reads");
  require(paged.has_vt && parity.invalid_pixels == 0 && parity.rmse < 0.005,
          "native EXR VT and direct samples diverged");
  require(separation.invalid_pixels == 0 && separation.rmse > 0.03,
          "authored EXR mips were silently generated from black mip zero");
  auto compressed = vt;
  compressed.compression_mode = VirtualTextureCompressionMode::bc7;
  compressed.native_adaptive_bc = true;
  compressed.native_page_limit_bytes = 0;
  const auto bc = run_scene(device, scene, compressed, TextureMipMode::isotropic, 64u, 64u, 2u);
  const auto bc_diff = compare_combined_pass(paged.sink, bc.sink);
  require(bc_diff.invalid_pixels == 0 && bc_diff.rmse < 0.0001,
          "per-mip constant EXR samples changed under adaptive BC");
  const bool capable = psycles::platform::execution_policy(device).properties.batch_copy_cmd;
  require(bc.final_stats.active_compression_mode == (capable ?
      VirtualTextureCompressionMode::bc7 : VirtualTextureCompressionMode::off),
      "unexpected compression capability fallback");
  if (!capable) return;

  // Independent colored levels, with different affine ranges on both axes.
  // The large image forces a physical slot to be reused by multiple pages.
  const psycles::test_support::NativeExrFixture large{true, false, 512};
  scene.images.at(ImageId{1u}).source_path = large.path.string();
  scene.images.at(ImageId{1u}).width = scene.images.at(ImageId{1u}).height = 512;
  scene.materials.at(MaterialId{1u}).shader = make_mapped_image_emission_shader(
      ImageId{1u}, {}, {}, {0.5f, 0.5f, 1.f}, "Linear", "REPEAT");
  compressed.physical_tile_size = 128u;
  const auto iso = TextureMipMode::isotropic;
  const auto wide = run_scene(device, scene, compressed, iso, 160u, 160u, 2u);
  const auto raw = run_scene(device, scene, vt, iso, 160u, 160u, 2u);
  const auto err = compare_combined_pass(raw.sink, wide.sink);
  auto pf = compressed;
  pf.enable_preflight = true;
  pf.preflight_stride = 1u;
  const auto prepared = run_scene(device, scene, pf, iso, 160u, 160u, 2u);
  const auto pre = compare_combined_pass(wide.sink, prepared.sink);
  require(pre.invalid_pixels == 0 && pre.rmse < 0.0001,
          "preflight changed the native page representation");
  std::cout << "[Native BC] HDR rmse=" << err.rmse << " loaded=" << wide.final_stats.tiles_loaded << '\n';
  require(err.invalid_pixels == 0 && err.rmse < 0.015, "adaptive HDR decoding");
  compressed.gpu_cache_budget_bytes = 5u * (128u * 128u + vt_range_bytes);
  compressed.native_page_limit_bytes = UINT64_MAX;
  compressed.enable_async_worker = true;
  compressed.async_batch_slots = 2;
  const auto tight = run_scene(device, scene, compressed, iso, 160u, 160u, 2u);
  const auto replay = compare_combined_pass(wide.sink, tight.sink);
  std::cout << "[Native BC] reload rmse=" << replay.rmse << " evicted=" << tight.final_stats.tiles_evicted
            << " reloaded=" << tight.final_stats.tiles_reloaded << '\n';
  require(tight.final_stats.tiles_evicted && tight.final_stats.tiles_reloaded &&
          replay.invalid_pixels == 0 && replay.rmse < 0.0001, "stale adaptive metadata after eviction");
}

void test_regular_u16_adaptive_bc(Device &device) {
  std::cout << "[Mip Test 1b] 16-bit PNG per-tile affine BC7/BC4 + --vt-pack + eviction parity...\n";
  const bool capable = psycles::platform::execution_policy(device).properties.batch_copy_cmd;
  if (!capable) return;

  auto encode_u16_png = [](std::uint32_t w, std::uint32_t h, int channels,
                           const std::vector<std::uint16_t> &px) {
    std::vector<unsigned char> encoded_u8;
    OIIO::Filesystem::IOVecOutput mem_io{encoded_u8};
    OIIO::ImageSpec spec{static_cast<int>(w), static_cast<int>(h), channels,
                         OIIO::TypeDesc::UINT16};
    if (auto out = OIIO::ImageOutput::create("u16.png", &mem_io);
        out && out->supports("ioproxy")) {
      require(out->open("u16.png", spec) &&
                  out->write_image(OIIO::TypeDesc::UINT16, px.data()) &&
                  out->close(),
              "Failed to write 16-bit PNG in memory");
      return std::vector<std::uint8_t>(encoded_u8.begin(), encoded_u8.end());
    }
    const TempDirGuard tmp{"psycles_u16_png_tmp"};
    const auto temp_path = tmp.dir / "u16.png";
    auto out = OIIO::ImageOutput::create(temp_path.string());
    require(out != nullptr && out->open(temp_path.string(), spec) &&
                out->write_image(OIIO::TypeDesc::UINT16, px.data()) &&
                out->close(),
            "Failed to write 16-bit PNG to temp file");
    std::ifstream ifs{temp_path, std::ios::binary | std::ios::ate};
    require(ifs.is_open(), "temp 16-bit PNG reopen failed");
    const auto sz = static_cast<std::size_t>(ifs.tellg());
    std::vector<std::uint8_t> bytes(sz);
    ifs.seekg(0);
    ifs.read(reinterpret_cast<char *>(bytes.data()),
             static_cast<std::streamsize>(sz));
    return bytes;
  };

  // Narrow-range 16-bit gradient ([0.48, 0.52]) where plain 8-bit BC7 loses precision,
  // while per-tile affine range normalization preserves ~12-14+ bit local precision.
  constexpr std::uint32_t W = 512u, H = 512u;
  std::vector<std::uint16_t> rgba16(static_cast<std::size_t>(W) * H * 4u);
  std::vector<std::uint16_t> gray16(static_cast<std::size_t>(W) * H);
  for (std::uint32_t y = 0; y < H; ++y) {
    for (std::uint32_t x = 0; x < W; ++x) {
      const float u = static_cast<float>(x) / static_cast<float>(W - 1u);
      const float v = static_cast<float>(y) / static_cast<float>(H - 1u);
      const std::size_t idx = static_cast<std::size_t>(y) * W + x;
      const auto q16 = [](float f) -> std::uint16_t {
        return static_cast<std::uint16_t>(std::clamp(f, 0.f, 1.f) * 65535.f + 0.5f);
      };
      // Each tile covers a distinct sub-range to stress eviction & slot-range updates.
      const float tile_bias = 0.15f * static_cast<float>((x / 128u) + (y / 128u));
      rgba16[idx * 4u + 0u] = q16(0.10f + tile_bias * 0.5f + 0.03f * u);
      rgba16[idx * 4u + 1u] = q16(0.48f + 0.04f * v);
      rgba16[idx * 4u + 2u] = q16(0.30f + 0.02f * (u + v));
      rgba16[idx * 4u + 3u] = q16(0.75f + 0.20f * u);
      gray16[idx] = q16(0.48f + 0.04f * (0.6f * u + 0.4f * v) + tile_bias * 0.25f);
    }
  }
  const auto png_rgba16 = encode_u16_png(W, H, 4, rgba16);
  const auto png_gray16 = encode_u16_png(W, H, 1, gray16);

  const VirtualTextureCacheOptions ref_vt{
      .enabled = true,
      .gpu_cache_budget_bytes = 16ull * 1024ull * 1024ull,
      .physical_tile_size = 128u,
      .mip_mode = TextureMipMode::isotropic};

  // Case A: 16-bit RGBA -> per-tile affine BC7 + --vt-pack roundtrip + tight eviction + async
  {
    SceneSnapshot scene;
    scene.images.emplace(ImageId{1u}, ImageDesc{
        .name = "narrow_rgba16.png", .color_space = ImageColorSpace::linear,
        .alpha_type = ImageAlphaType::straight, .width = W, .height = H,
        .encoded_data = png_rgba16});
    scene.materials.emplace(MaterialId{1u}, MaterialDesc{
        .name = "MatRgba16",
        .shader = make_mapped_image_emission_shader(
            ImageId{1u}, {}, {}, {1.f, 1.f, 1.f}, "Linear", "REPEAT")});
    scene.geometries.emplace(GeometryId{1u}, make_tilted_foreshortened_quad(MaterialId{1u}));
    scene.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "Quad", .geometry = GeometryId{1u}});
    scene.cameras.emplace(CameraId{1u}, CameraDesc{
        .name = "Test", .projection = CameraProjection::perspective,
        .transform = translated(0.f, 0.f, 2.5f), .field_of_view = 0.85f});
    scene.active_camera = CameraId{1u};
    scene.world_sampling = WorldSampling::none;

    const auto ref = run_scene(device, scene, ref_vt, TextureMipMode::isotropic, 128u, 128u, 2u);
    TempDirGuard pack_dir{"psycles_u16_adaptive_bc"};
    const auto pack_path = (pack_dir.dir / "u16.vtpack").string();

    auto bc_opts = ref_vt;
    bc_opts.compression_mode = VirtualTextureCompressionMode::bc7;
    bc_opts.native_adaptive_bc = true;
    bc_opts.pack_regular_images = true;
    bc_opts.native_page_file = pack_path;
    const auto cold = run_scene(device, scene, bc_opts, TextureMipMode::isotropic, 128u, 128u, 2u);
    const auto err = compare_combined_pass(ref.sink, cold.sink);
    std::cout << "  [16-bit RGBA -> affine BC7] pool=" << cold.final_stats.pool_summary
              << " rmse=" << err.rmse
              << " pack_writes=" << cold.final_stats.regular_pack_writes << '\n';
    require(cold.final_stats.pool_summary.find("bc7:") != std::string::npos &&
                cold.final_stats.pool_summary.find("float4:") == std::string::npos &&
                cold.final_stats.pool_summary.find("short4:") == std::string::npos,
            "16-bit RGBA did not route to affine BC7 pool");
    require(err.invalid_pixels == 0 && err.rmse < 0.002,
            "16-bit RGBA affine BC7 diverged from lossless float4 reference");
    require(cold.final_stats.regular_pack_writes > 0u,
            "16-bit RGBA affine BC7 did not write --vt-pack records");

    // Warm read from --vt-pack must match cold bit-for-bit.
    const auto warm = run_scene(device, scene, bc_opts, TextureMipMode::isotropic, 128u, 128u, 2u);
    const auto warm_diff = compare_combined_pass(cold.sink, warm.sink);
    std::cout << "  [16-bit RGBA --vt-pack warm] pack_reads=" << warm.final_stats.regular_pack_reads
              << " rmse=" << warm_diff.rmse << '\n';
    require(warm.final_stats.regular_pack_reads > 0u &&
                warm_diff.invalid_pixels == 0 && warm_diff.rmse < 0.0001,
            "16-bit RGBA --vt-pack warm read diverged from cold");

    // Tight eviction + async worker parity (verifies range metadata updates on slot reuse).
    auto tight_opts = ref_vt;
    tight_opts.compression_mode = VirtualTextureCompressionMode::bc7;
    tight_opts.native_adaptive_bc = true;
    tight_opts.gpu_cache_budget_bytes = 5u * (128u * 128u + vt_range_bytes);
    tight_opts.enable_async_worker = true;
    tight_opts.async_batch_slots = 2u;
    const auto tight = run_scene(device, scene, tight_opts, TextureMipMode::isotropic, 128u, 128u, 2u);
    const auto tight_diff = compare_combined_pass(cold.sink, tight.sink);
    std::cout << "  [16-bit RGBA tight+async] evicted=" << tight.final_stats.tiles_evicted
              << " reloaded=" << tight.final_stats.tiles_reloaded
              << " rmse=" << tight_diff.rmse << '\n';
    require(tight.final_stats.tiles_evicted > 0u && tight.final_stats.tiles_reloaded > 0u &&
                tight_diff.invalid_pixels == 0 && tight_diff.rmse < 0.0001,
            "16-bit RGBA affine BC7 stale metadata after tight eviction");
  }

  // Case B: 16-bit 1-channel data PNG -> per-tile affine BC4 (0.5 B/px)
  {
    SceneSnapshot scene;
    scene.images.emplace(ImageId{1u}, ImageDesc{
        .name = "narrow_gray16.png", .color_space = ImageColorSpace::data,
        .alpha_type = ImageAlphaType::ignore, .width = W, .height = H,
        .encoded_data = png_gray16});
    scene.materials.emplace(MaterialId{1u}, MaterialDesc{
        .name = "MatGray16",
        .shader = make_mapped_image_emission_shader(
            ImageId{1u}, {}, {}, {1.f, 1.f, 1.f}, "Linear", "REPEAT")});
    scene.geometries.emplace(GeometryId{1u}, make_tilted_foreshortened_quad(MaterialId{1u}));
    scene.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "Quad", .geometry = GeometryId{1u}});
    scene.cameras.emplace(CameraId{1u}, CameraDesc{
        .name = "Test", .projection = CameraProjection::perspective,
        .transform = translated(0.f, 0.f, 2.5f), .field_of_view = 0.85f});
    scene.active_camera = CameraId{1u};
    scene.world_sampling = WorldSampling::none;

    const auto ref = run_scene(device, scene, ref_vt, TextureMipMode::isotropic, 128u, 128u, 2u);
    auto bc_opts = ref_vt;
    bc_opts.compression_mode = VirtualTextureCompressionMode::bc7;
    bc_opts.native_adaptive_bc = true;
    const auto got = run_scene(device, scene, bc_opts, TextureMipMode::isotropic, 128u, 128u, 2u);
    const auto err = compare_combined_pass(ref.sink, got.sink);
    std::cout << "  [16-bit 1ch -> affine BC4] pool=" << got.final_stats.pool_summary
              << " rmse=" << err.rmse << '\n';
    require(got.final_stats.pool_summary.find("bc4:") != std::string::npos &&
                got.final_stats.pool_summary.find("short1:") == std::string::npos &&
                got.final_stats.pool_summary.find("float4:") == std::string::npos,
            "16-bit 1ch data PNG did not route to affine BC4 pool");
    require(err.invalid_pixels == 0 && err.rmse < 0.002,
            "16-bit 1ch affine BC4 diverged from lossless reference");
  }

  // Case C: Mixed 8-bit RGBA + 16-bit RGBA sharing the SAME bc7 pool
  // (8-bit uses decode_offset==0, 16-bit uses per-slot affine range decode).
  {
    const auto png_rgba8 = make_mipmap_pattern_png(W, H, 15u, 25u, 35u);
    SceneSnapshot scene;
    scene.images.emplace(ImageId{1u}, ImageDesc{
        .name = "mix_rgba16.png", .color_space = ImageColorSpace::linear,
        .alpha_type = ImageAlphaType::straight, .width = W, .height = H,
        .encoded_data = png_rgba16});
    scene.images.emplace(ImageId{2u}, ImageDesc{
        .name = "mix_rgba8.png", .color_space = ImageColorSpace::linear,
        .alpha_type = ImageAlphaType::straight, .width = W, .height = H,
        .encoded_data = png_rgba8});
    scene.materials.emplace(MaterialId{1u}, MaterialDesc{
        .name = "MatMix16",
        .shader = make_mapped_image_emission_shader(
            ImageId{1u}, {}, {}, {1.f, 1.f, 1.f}, "Linear", "REPEAT")});
    scene.materials.emplace(MaterialId{2u}, MaterialDesc{
        .name = "MatMix8",
        .shader = make_mapped_image_emission_shader(
            ImageId{2u}, {}, {}, {1.f, 1.f, 1.f}, "Linear", "REPEAT")});
    scene.geometries.emplace(GeometryId{1u}, make_tilted_foreshortened_quad(MaterialId{1u}));
    scene.geometries.emplace(GeometryId{2u}, make_tilted_foreshortened_quad(MaterialId{2u}));
    scene.instances.emplace(InstanceId{1u}, InstanceDesc{
        .name = "Quad16", .geometry = GeometryId{1u},
        .transform = translated(-2.3f, 0.f, 0.f)});
    scene.instances.emplace(InstanceId{2u}, InstanceDesc{
        .name = "Quad8", .geometry = GeometryId{2u},
        .transform = translated(2.3f, 0.f, 0.f)});
    scene.cameras.emplace(CameraId{1u}, CameraDesc{
        .name = "Test", .projection = CameraProjection::perspective,
        .transform = translated(0.f, 0.f, 6.0f), .field_of_view = 1.05f});
    scene.active_camera = CameraId{1u};
    scene.world_sampling = WorldSampling::none;

    const auto ref = run_scene(device, scene, ref_vt, TextureMipMode::isotropic, 128u, 128u, 2u);
    TempDirGuard mix_pack_dir{"psycles_mix_u8_u16_bc"};
    auto bc_opts = ref_vt;
    bc_opts.compression_mode = VirtualTextureCompressionMode::bc7;
    bc_opts.native_adaptive_bc = true;
    bc_opts.pack_regular_images = true;
    bc_opts.native_page_file = (mix_pack_dir.dir / "mix.vtpack").string();
    const auto cold = run_scene(device, scene, bc_opts, TextureMipMode::isotropic, 128u, 128u, 2u);
    const auto warm = run_scene(device, scene, bc_opts, TextureMipMode::isotropic, 128u, 128u, 2u);
    const auto err_ref = compare_combined_pass(ref.sink, cold.sink);
    const auto err_warm = compare_combined_pass(cold.sink, warm.sink);
    std::cout << "  [Mixed u8+u16 shared BC7] pool=" << cold.final_stats.pool_summary
              << " ref_rmse=" << err_ref.rmse
              << " warm_rmse=" << err_warm.rmse
              << " pack_reads=" << warm.final_stats.regular_pack_reads << '\n';
    require(cold.final_stats.pool_summary.find("bc7:") != std::string::npos &&
                cold.final_stats.pool_summary.find("float4:") == std::string::npos &&
                cold.final_stats.pool_summary.find("short4:") == std::string::npos,
            "Mixed u8+u16 did not share single BC7 pool");
    require(err_ref.invalid_pixels == 0 && err_ref.rmse < 0.015,
            "Mixed u8+u16 shared BC7 diverged from lossless reference");
    require(warm.final_stats.regular_pack_reads > 0u &&
                err_warm.invalid_pixels == 0 && err_warm.rmse < 0.0001,
            "Mixed u8+u16 --vt-pack warm read diverged from cold");

    auto tight_opts = ref_vt;
    tight_opts.compression_mode = VirtualTextureCompressionMode::bc7;
    tight_opts.native_adaptive_bc = true;
    tight_opts.gpu_cache_budget_bytes = 6u * (128u * 128u + vt_range_bytes);
    tight_opts.enable_async_worker = true;
    tight_opts.async_batch_slots = 2u;
    const auto tight = run_scene(device, scene, tight_opts, TextureMipMode::isotropic, 128u, 128u, 2u);
    const auto err_tight = compare_combined_pass(cold.sink, tight.sink);
    std::cout << "  [Mixed u8+u16 tight+async] evicted=" << tight.final_stats.tiles_evicted
              << " reloaded=" << tight.final_stats.tiles_reloaded
              << " rmse=" << err_tight.rmse << '\n';
    require(tight.final_stats.tiles_evicted > 0u && tight.final_stats.tiles_reloaded > 0u &&
                err_tight.invalid_pixels == 0 && err_tight.rmse < 0.0001,
            "Mixed u8+u16 shared BC7 stale metadata after slot reuse");

    // Verify offline parallel --vt-pack-only produces 100% cache hits (decoded=0)
    // and bit-exact parity for both 8-bit BC7 and 16-bit affine BC7.
    TempDirGuard offline_pack_dir{"psycles_mix_u8_u16_offline_pack"};
    auto offline_opts = ref_vt;
    offline_opts.compression_mode = VirtualTextureCompressionMode::bc7;
    offline_opts.native_adaptive_bc = true;
    offline_opts.pack_regular_images = true;
    offline_opts.native_page_file = (offline_pack_dir.dir / "offline.vtpack").string();
    {
      EngineConfig cfg{};
      cfg.scheduler = PathScheduler::wavefront_staged;
      cfg.direct_texture_mip_mode = TextureMipMode::isotropic;
      cfg.virtual_texture_cache = offline_opts;
      cfg.virtual_texture_cache.mip_mode = TextureMipMode::isotropic;
      Engine engine{luisa::compute::Device{device.impl_shared()}, cfg};
      RenderSettings settings{};
      settings.full_extent = {.width = 128u, .height = 128u};
      settings.window = {.x = 0u, .y = 0u, .width = 128u, .height = 128u};
      auto compiled = engine.compile_scene(scene, settings);
      require(compiled.ok(), "Offline VT pack compile_scene failed");
      require(compiled_scene_pack_virtual_textures(*compiled.scene),
              "compiled_scene_pack_virtual_textures failed");
      // Second call (same session and fresh session) must resume cleanly with zero missing pages.
      require(compiled_scene_pack_virtual_textures(*compiled.scene),
              "compiled_scene_pack_virtual_textures same-session resume failed");
      auto compiled2 = engine.compile_scene(scene, settings);
      require(compiled2.ok() && compiled_scene_pack_virtual_textures(*compiled2.scene),
              "compiled_scene_pack_virtual_textures cross-session resume failed");
    }
    const auto offline_warm =
        run_scene(device, scene, offline_opts, TextureMipMode::isotropic, 128u, 128u, 2u);
    const auto offline_warm2 =
        run_scene(device, scene, offline_opts, TextureMipMode::isotropic, 128u, 128u, 2u);
    const auto err_offline_ref = compare_combined_pass(ref.sink, offline_warm.sink);
    const auto err_offline_cold = compare_combined_pass(cold.sink, offline_warm.sink);
    const auto err_offline_rep = compare_combined_pass(offline_warm.sink, offline_warm2.sink);
    std::cout << "  [Mixed u8+u16 offline pack] pack_reads="
              << offline_warm.final_stats.regular_pack_reads
              << " decoded=" << offline_warm.final_stats.images_decoded
              << " ref_rmse=" << err_offline_ref.rmse
              << " cold_rmse=" << err_offline_cold.rmse
              << " rep_rmse=" << err_offline_rep.rmse << '\n';
    require(offline_warm.final_stats.regular_pack_reads > 0u &&
                offline_warm.final_stats.images_decoded == 0u &&
                err_offline_ref.invalid_pixels == 0 && err_offline_ref.rmse < 0.015 &&
                err_offline_cold.invalid_pixels == 0 && err_offline_cold.rmse < 0.005 &&
                err_offline_rep.invalid_pixels == 0 && err_offline_rep.rmse < 0.0001,
            "Mixed u8+u16 offline pack warm render diverged or decoded from source");

    // Verify camera-preflight-scoped --vt-preflight --vt-pack-only packs demanded
    // pages cleanly and achieves warm pack hits (decoded=0) on render.
    TempDirGuard pf_pack_dir{"psycles_mix_u8_u16_pf_pack"};
    auto pf_opts = ref_vt;
    pf_opts.compression_mode = VirtualTextureCompressionMode::bc7;
    pf_opts.native_adaptive_bc = true;
    pf_opts.pack_regular_images = true;
    pf_opts.enable_preflight = true;
    pf_opts.preflight_stride = 1u;
    pf_opts.preflight_bounces = 1u;
    pf_opts.native_page_file = (pf_pack_dir.dir / "preflight.vtpack").string();
    {
      EngineConfig cfg{};
      cfg.scheduler = PathScheduler::wavefront_staged;
      cfg.direct_texture_mip_mode = TextureMipMode::isotropic;
      cfg.virtual_texture_cache = pf_opts;
      cfg.virtual_texture_cache.mip_mode = TextureMipMode::isotropic;
      Engine engine{luisa::compute::Device{device.impl_shared()}, cfg};
      RenderSettings settings{};
      settings.full_extent = {.width = 128u, .height = 128u};
      settings.window = {.x = 0u, .y = 0u, .width = 128u, .height = 128u};
      auto compiled = engine.compile_scene(scene, settings);
      require(compiled.ok(), "Preflight offline VT pack compile_scene failed");
      require(compiled_scene_pack_virtual_textures(*compiled.scene, settings, 2u),
              "compiled_scene_pack_virtual_textures(preflight) failed");
    }
    auto pf_warm_opts = pf_opts;
    pf_warm_opts.enable_preflight = false;
    const auto pf_warm =
        run_scene(device, scene, pf_warm_opts, TextureMipMode::isotropic, 128u, 128u, 2u);
    const auto err_pf_ref = compare_combined_pass(ref.sink, pf_warm.sink);
    std::cout << "  [Mixed u8+u16 preflight offline pack] pack_reads="
              << pf_warm.final_stats.regular_pack_reads
              << " decoded=" << pf_warm.final_stats.images_decoded
              << " ref_rmse=" << err_pf_ref.rmse << '\n';
    require(pf_warm.final_stats.regular_pack_reads > 0u &&
                pf_warm.final_stats.images_decoded == 0u &&
                err_pf_ref.invalid_pixels == 0 && err_pf_ref.rmse < 0.015,
            "Mixed u8+u16 preflight offline pack warm render diverged or decoded from source");
  }
}
#endif

void test_nonsquare_and_npot_with_transforms(Device &device) {
  std::cout << "[Mip Test 2] Non-square 512x128 & NPOT 257x129 with transforms vs direct reference...\n";
  struct ShapeCase {
    std::string name;
    std::uint32_t w;
    std::uint32_t h;
  };
  const std::vector<ShapeCase> shapes{
      {"nonsq_512x128.png", 512u, 128u},
      {"npot_257x129.png", 257u, 129u}};
  for (const auto &sh : shapes) {
    SceneSnapshot scene;
    scene.images.emplace(
        ImageId{1u},
        ImageDesc{.name = sh.name,
                  .color_space = ImageColorSpace::srgb,
                  .alpha_type = ImageAlphaType::straight,
                  .width = sh.w,
                  .height = sh.h,
                  .encoded_data = make_mipmap_pattern_png(sh.w, sh.h)});
    scene.materials.emplace(
        MaterialId{1u},
        MaterialDesc{
            .name = "MappedEmissive",
            .shader = make_mapped_image_emission_shader(
                ImageId{1u}, {0.1f, -0.2f, 0.0f}, {0.0f, 0.0f, 0.35f},
                {3.5f, 2.0f, 1.0f}, "Linear", "REPEAT")});
    scene.geometries.emplace(
        GeometryId{1u}, make_tilted_foreshortened_quad(MaterialId{1u}));
    scene.instances.emplace(
        InstanceId{1u},
        InstanceDesc{.name = "TiltedQuad", .geometry = GeometryId{1u}});
    scene.cameras.emplace(
        CameraId{1u},
        CameraDesc{.name = "PerspCam",
                   .projection = CameraProjection::perspective,
                   .transform = translated(0.0f, 0.0f, 2.5f),
                   .field_of_view = 0.85f});
    scene.active_camera = CameraId{1u};
    scene.world_sampling = WorldSampling::none;

    VirtualTextureCacheOptions vt_off{.enabled = false};
    VirtualTextureCacheOptions vt_m0{
        .enabled = true,
        .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
        .physical_tile_size = 64u,
        .enable_async_worker = true,
        .mip_mode = TextureMipMode::mip0};
    VirtualTextureCacheOptions vt_iso = vt_m0;
    vt_iso.mip_mode = TextureMipMode::isotropic;
    if (sh.w == 257) {
      auto packed = vt_iso;
      packed.compression_mode = VirtualTextureCompressionMode::bc7;
      packed.enable_async_worker = false;
      packed.pack_regular_images = true;
      const auto pack = std::filesystem::temp_directory_path() /
          ("psycles-vt-pack-" + std::to_string(
              std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin");
      packed.native_page_file = pack.string();
      const auto first = run_scene(device, scene, packed, TextureMipMode::isotropic, 64u, 64u, 2u);
      require(first.final_stats.regular_pack_writes && std::filesystem::exists(pack),
              "no regular texture pages were published");
      const auto again = run_scene(device, scene, packed, TextureMipMode::isotropic, 64u, 64u, 2u);
      const auto diff = compare_combined_pass(first.sink, again.sink);
      require(again.final_stats.regular_pack_reads == again.final_stats.tiles_loaded &&
              again.final_stats.images_decoded == 0u && diff.invalid_pixels == 0 &&
              diff.rmse < .00001, "regular texture demand pack replay");
      std::cout << "[VT pack] reads=" << again.final_stats.regular_pack_reads
                << " decoded=" << again.final_stats.images_decoded << " rmse=" << diff.rmse << '\n';
      auto changed = packed;
      changed.compression_mode = VirtualTextureCompressionMode::off;
      if (psycles::platform::execution_policy(device).properties.batch_copy_cmd) {
        const auto exact = run_scene(device, scene, changed, TextureMipMode::isotropic, 64u, 64u, 2u);
        require(!exact.final_stats.regular_pack_reads && exact.final_stats.images_decoded,
                "a BC demand pack affected an uncompressed render");
      }
      std::filesystem::remove(pack);
    }

    const auto dir_m0 = run_scene(
        device, scene, vt_off, TextureMipMode::mip0, 128u, 128u, 8u);
    const auto dir_iso = run_scene(
        device, scene, vt_off, TextureMipMode::isotropic, 128u, 128u, 8u);
    const auto vt_m0_res = run_scene(
        device, scene, vt_m0, TextureMipMode::mip0, 128u, 128u, 8u);
    const auto vt_iso_res = run_scene(
        device, scene, vt_iso, TextureMipMode::isotropic, 128u, 128u, 8u);

    const auto d_m0 = compare_combined_pass(dir_m0.sink, vt_m0_res.sink);
    const auto d_iso = compare_combined_pass(dir_iso.sink, vt_iso_res.sink);
    const auto d_m0_vs_iso = compare_combined_pass(dir_m0.sink, dir_iso.sink);
    std::cout << "  [" << sh.name << "] rmse(vt_m0/dir_m0)=" << d_m0.rmse
              << " rmse(vt_iso/dir_iso)=" << d_iso.rmse
              << " diff(m0 vs iso)=" << d_m0_vs_iso.rmse
              << " unique(m0/iso)=" << vt_m0_res.final_stats.unique_pages_loaded
              << "/" << vt_iso_res.final_stats.unique_pages_loaded << '\n';
    require(d_m0.invalid_pixels == 0u && d_m0.rmse < 1e-4,
            "mip0 VT vs direct reference failed on " + sh.name);
    require(d_iso.invalid_pixels == 0u && d_iso.rmse < 0.005,
            "isotropic VT vs direct reference failed on " + sh.name);
    require(d_m0_vs_iso.rmse > 0.03,
            "expected distinct filtering between mip0 and isotropic on " + sh.name);
    require(vt_iso_res.final_stats.active_mip_mode == TextureMipMode::isotropic,
            "active_mip_mode mismatch");
    std::uint64_t coarse_unique = 0ull;
    for (std::size_t m = 1u; m < vt_iso_res.final_stats.unique_pages_per_mip.size(); ++m) {
      coarse_unique += vt_iso_res.final_stats.unique_pages_per_mip[m];
    }
    require(coarse_unique > 0ull,
            "expected coarse mips (>0) loaded on foreshortened " + sh.name);
  }
}

void test_tile_boundaries_extensions_and_filters(Device &device) {
  std::cout << "[Mip Test 3] Tile boundaries, extensions, and interpolation filters across mips...\n";
  SceneSnapshot base_scene;
  base_scene.images.emplace(
      ImageId{1u},
      ImageDesc{.name = "multi_tile_256x192.png",
                .color_space = ImageColorSpace::data,
                .alpha_type = ImageAlphaType::straight,
                .width = 256u,
                .height = 192u,
                .encoded_data = make_mipmap_pattern_png(256u, 192u, 15u, 25u, 35u)});
  base_scene.geometries.emplace(
      GeometryId{1u}, make_tilted_foreshortened_quad(MaterialId{1u}));
  base_scene.instances.emplace(
      InstanceId{1u},
      InstanceDesc{.name = "Quad", .geometry = GeometryId{1u}});
  base_scene.cameras.emplace(
      CameraId{1u},
      CameraDesc{.name = "Cam",
                 .projection = CameraProjection::perspective,
                 .transform = translated(0.0f, 0.0f, 2.4f),
                 .field_of_view = 0.85f});
  base_scene.active_camera = CameraId{1u};
  base_scene.world_sampling = WorldSampling::none;

  const std::vector<std::string_view> extensions{"REPEAT", "EXTEND", "CLIP", "MIRROR"};
  const std::vector<std::string_view> interps{"Closest", "Linear", "Cubic"};
  for (const auto ext : extensions) {
    for (const auto interp : interps) {
      SceneSnapshot s = base_scene;
      s.materials.emplace(
          MaterialId{1u},
          MaterialDesc{
              .name = "TestMat",
              .shader = make_mapped_image_emission_shader(
                  ImageId{1u}, {-0.35f, -0.25f, 0.0f}, {0.0f, 0.0f, 0.15f},
                  {2.8f, 2.4f, 1.0f}, interp, ext)});
      VirtualTextureCacheOptions vt_off{.enabled = false};
      VirtualTextureCacheOptions vt_iso{
          .enabled = true,
          .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
          .physical_tile_size = 64u,
          .enable_async_worker = true,
          .mip_mode = TextureMipMode::isotropic};
      const auto ref = run_scene(
          device, s, vt_off, TextureMipMode::isotropic, 96u, 96u, 4u);
      const auto vt = run_scene(
          device, s, vt_iso, TextureMipMode::isotropic, 96u, 96u, 4u);
      const auto d = compare_combined_pass(ref.sink, vt.sink);
      std::cout << "  [" << ext << "/" << interp << "] rmse=" << d.rmse
                << " max_abs=" << d.max_abs << '\n';
      require(d.invalid_pixels == 0u && d.rmse < 0.015,
              std::string{"extension/filter mismatch: "} + std::string{ext} + "/" +
                  std::string{interp});
    }
  }
}

void test_tight_eviction_dual_mip_misses(Device &device) {
  std::cout << "[Mip Test 4] Dual-mip misses under tight 5-slot eviction pressure...\n";
  SceneSnapshot scene;
  scene.images.emplace(
      ImageId{1u},
      ImageDesc{.name = "tight_512x512.png",
                .color_space = ImageColorSpace::data,
                .alpha_type = ImageAlphaType::straight,
                .width = 512u,
                .height = 512u,
                .encoded_data = make_mipmap_pattern_png(512u, 512u)});
  scene.materials.emplace(
      MaterialId{1u},
      MaterialDesc{
          .name = "TightMat",
          .shader = make_mapped_image_emission_shader(
              ImageId{1u}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.25f},
              {2.5f, 2.5f, 1.0f}, "Linear", "REPEAT")});
  scene.geometries.emplace(
      GeometryId{1u}, make_tilted_foreshortened_quad(MaterialId{1u}));
  scene.instances.emplace(
      InstanceId{1u}, InstanceDesc{.name = "Quad", .geometry = GeometryId{1u}});
  scene.cameras.emplace(
      CameraId{1u},
      CameraDesc{.name = "Cam",
                 .projection = CameraProjection::perspective,
                 .transform = translated(0.0f, 0.0f, 2.5f),
                 .field_of_view = 0.85f});
  scene.active_camera = CameraId{1u};
  scene.world_sampling = WorldSampling::none;

  const auto ref = run_scene(
      device, scene, {.enabled = false}, TextureMipMode::isotropic,
      96u, 96u, 4u);

  const bool supports_bc_vt = psycles::platform::execution_policy(device).properties.batch_copy_cmd;
  for (const auto comp : {VirtualTextureCompressionMode::off,
                          VirtualTextureCompressionMode::auto_hq}) {
    if (comp != VirtualTextureCompressionMode::off && !supports_bc_vt) {
      continue;
    }
    for (const std::uint32_t slots : {1u, 2u}) {
      // physical_tile_size=128: RGBA8 tile=64 KiB -> 320 KiB = 5 slots;
      // BC7 tile=16 KiB -> 80 KiB = 5 slots (both >= 64 KiB minimum).
      const std::uint64_t budget =
          (comp == VirtualTextureCompressionMode::off)
              ? 320ull * 1024ull
              : 80ull * 1024ull;
      VirtualTextureCacheOptions opts{
          .enabled = true,
          .gpu_cache_budget_bytes = budget,
          .physical_tile_size = 128u,
          .enable_async_worker = true,
          .async_batch_slots = slots,
          .compression_mode = comp,
          .mip_mode = TextureMipMode::isotropic};
      const auto res = run_scene(
          device, scene, opts, TextureMipMode::isotropic, 96u, 96u, 4u);
      const auto d = compare_combined_pass(ref.sink, res.sink);
      std::cout << "  [comp=" << virtual_texture_compression_mode_name(comp)
                << ", slots=" << slots << "] loaded=" << res.final_stats.tiles_loaded
                << " evicted=" << res.final_stats.tiles_evicted
                << " reloaded=" << res.final_stats.tiles_reloaded
                << " faults=" << res.final_stats.fault_frames_total
                << " rmse=" << d.rmse << '\n';
      require(d.invalid_pixels == 0u, "tight eviction produced NaN/Inf");
      require(res.final_stats.tiles_evicted > 0u,
              "expected tiles_evicted > 0 under 5-slot pressure");
      require(res.final_stats.tiles_reloaded > 0u,
              "expected tiles_reloaded > 0 under 5-slot pressure");
      require(res.final_stats.fault_frames_total > 0u,
              "expected fault_frames_total > 0 under 5-slot pressure");
      const double max_rmse =
          (comp == VirtualTextureCompressionMode::off) ? 0.005 : 0.05;
      require(d.rmse < max_rmse,
              "tight eviction dual-mip render deviated from direct reference");
    }
  }
}

void test_preflight_isotropic_shared_lod_consistency(Device &device) {
  std::cout << "[Mip Test 5] Preflight + isotropic shared LOD consistency...\n";
  SceneSnapshot scene;
  scene.images.emplace(
      ImageId{1u},
      ImageDesc{.name = "pf_512x256.png",
                .color_space = ImageColorSpace::data,
                .alpha_type = ImageAlphaType::straight,
                .width = 512u,
                .height = 256u,
                .encoded_data = make_mipmap_pattern_png(512u, 256u)});
  scene.materials.emplace(
      MaterialId{1u},
      MaterialDesc{
          .name = "PfMat",
          .shader = make_mapped_image_emission_shader(
              ImageId{1u}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.3f},
              {3.0f, 2.0f, 1.0f}, "Linear", "REPEAT")});
  scene.geometries.emplace(
      GeometryId{1u}, make_tilted_foreshortened_quad(MaterialId{1u}));
  scene.instances.emplace(
      InstanceId{1u}, InstanceDesc{.name = "Quad", .geometry = GeometryId{1u}});
  scene.cameras.emplace(
      CameraId{1u},
      CameraDesc{.name = "Cam",
                 .projection = CameraProjection::perspective,
                 .transform = translated(0.0f, 0.0f, 2.5f),
                 .field_of_view = 0.85f});
  scene.active_camera = CameraId{1u};
  scene.world_sampling = WorldSampling::none;

  const auto ref = run_scene(
      device, scene, {.enabled = false}, TextureMipMode::isotropic,
      96u, 96u, 4u);

  VirtualTextureCacheOptions base_opts{
      .enabled = true,
      .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
      .physical_tile_size = 64u,
      .enable_async_worker = true,
      .mip_mode = TextureMipMode::isotropic};
  VirtualTextureCacheOptions pf_s2 = base_opts;
  pf_s2.enable_preflight = true;
  pf_s2.preflight_stride = 2u;
  pf_s2.preflight_bounces = 0u;
  VirtualTextureCacheOptions pf_s1 = pf_s2;
  pf_s1.preflight_stride = 1u;

  const auto no_pf = run_scene(
      device, scene, base_opts, TextureMipMode::isotropic, 96u, 96u, 4u);
  const auto s2_res = run_scene(
      device, scene, pf_s2, TextureMipMode::isotropic, 96u, 96u, 4u);
  const auto s1_res = run_scene(
      device, scene, pf_s1, TextureMipMode::isotropic, 96u, 96u, 4u);

  const auto d_s1 = compare_combined_pass(ref.sink, s1_res.sink);
  const auto d_s2 = compare_combined_pass(ref.sink, s2_res.sink);
  std::cout << "  [pf] no_pf_rt_ld=" << no_pf.final_stats.tiles_loaded
            << " s2(disc/pf_ld/rt_ld)="
            << s2_res.post_init_stats.preflight_tiles_discovered << "/"
            << s2_res.post_init_stats.preflight_tiles_loaded << "/"
            << s2_res.final_stats.tiles_loaded
            << " s1(pf_ld/pf_bytes/rt_ld)="
            << s1_res.post_init_stats.preflight_tiles_loaded << "/"
            << s1_res.post_init_stats.preflight_bytes_loaded << "/"
            << s1_res.final_stats.tiles_loaded
            << " rmse(s1/s2)=" << d_s1.rmse << "/" << d_s2.rmse << '\n';
  require(s1_res.post_init_stats.preflight_tiles_discovered > 0u,
          "expected preflight_tiles_discovered > 0");
  require(s1_res.post_init_stats.preflight_tiles_loaded > 0u,
          "expected preflight_tiles_loaded > 0");
  require(s1_res.post_init_stats.preflight_bytes_loaded > 0ull,
          "expected preflight_bytes_loaded > 0");
  require(s1_res.final_stats.tiles_loaded < no_pf.final_stats.tiles_loaded,
          "stride=1 preflight did not reduce runtime tiles_loaded");
  require(s2_res.final_stats.tiles_loaded < no_pf.final_stats.tiles_loaded,
          "stride=2 preflight did not reduce runtime tiles_loaded");
  require(d_s1.invalid_pixels == 0u && d_s1.rmse < 0.005,
          "stride=1 preflight parity failed");
  require(d_s2.invalid_pixels == 0u && d_s2.rmse < 0.005,
          "stride=2 preflight parity failed");
}

void test_streamed_byte_mips() {
  // Include one-dimensional inputs, odd three-tap footprints, strip
  // transitions, and both sides of the parallel threshold.
  constexpr std::array<std::array<std::uint32_t, 2>, 9> sizes{{
      {1, 1}, {1, 257}, {129, 1}, {2, 3}, {3, 2}, {17, 33},
      {63, 64}, {128, 67}, {259, 131}}};
  for (const auto &size : sizes) {
    const auto w = size[0], h = size[1];
    for (const auto channels : {1u, 2u, 4u}) {
      std::vector<std::uint8_t> base(static_cast<std::size_t>(w) * h * channels);
      std::vector<float> linear(base.size());
      for (std::size_t i = 0; i < base.size(); ++i) {
        base[i] = static_cast<std::uint8_t>(i * 29u + (i / channels) * 7u + i / 31u);
        linear[i] = static_cast<float>(base[i]) * (1.0f / 255.0f);
      }
      const auto expected = vt_build_float_channel_tail_mips(linear, w, h, channels);
      const auto actual = vt_build_unorm8_channel_tail_mips(base, w, h, channels, false);
      const auto color = vt_build_unorm8_channel_tail_mips(base, w, h, channels, true);
      require(actual.size() == expected.size() && color.size() == expected.size(),
              "Streamed byte mip count mismatch");
      for (std::size_t m = 0; m < expected.size(); ++m) {
        const auto &ref = expected[m];
        require(actual[m].width == ref.width && actual[m].height == ref.height &&
                    actual[m].rgba.size() == ref.rgba.size() &&
                    color[m].rgba.size() == ref.rgba.size(),
                "Streamed byte mip extent mismatch");
        for (std::size_t i = 0; i < ref.rgba.size(); ++i) {
          const auto value = std::lround(std::clamp(ref.rgba[i], 0.0f, 1.0f) * 255.0f);
          require(actual[m].rgba[i] == value, "Byte mip lost linear precision");
          if (channels > 1u && i % channels == channels - 1u) {
            require(color[m].rgba[i] == value, "Alpha passed through sRGB conversion");
          }
        }
      }
    }
  }
}

void test_srgb_lut_and_npot_mipmap_parity() {
  std::cout << "[VT Mipmap Test 6] Fast float-bit sRGB LUT + NPOT parity...\n";
  // Full 256-value sRGB ramp + NPOT 137x89 image to exercise both 1:1 ramp
  // values, fractional linear averages, and odd NPOT 3-tap vertical rows.
  constexpr std::uint32_t kW = 137u;
  constexpr std::uint32_t kH = 89u;
  std::vector<std::uint8_t> rgba(static_cast<std::size_t>(kW) * kH * 4u);
  for (std::uint32_t y = 0u; y < kH; ++y) {
    for (std::uint32_t x = 0u; x < kW; ++x) {
      const std::size_t i = static_cast<std::size_t>(y) * kW + x;
      const std::size_t off = i * 4u;
      rgba[off + 0u] = static_cast<std::uint8_t>(i & 255u);
      rgba[off + 1u] = static_cast<std::uint8_t>((x * 255u) / (kW - 1u));
      rgba[off + 2u] = static_cast<std::uint8_t>((y * 255u) / (kH - 1u));
      rgba[off + 3u] = static_cast<std::uint8_t>((i * 7u) & 255u);
    }
  }
  const auto mips = vt_build_unorm8_tail_mips(rgba, kW, kH, true);
  require(!mips.empty(), "Expected non-empty NPOT sRGB mip pyramid");

  auto ref_srgb_to_lin = [](std::uint8_t v) noexcept -> float {
    const float s = static_cast<float>(v) / 255.0f;
    return (s <= 0.04045f) ? (s / 12.92f)
                           : std::pow((s + 0.055f) / 1.055f, 2.4f);
  };
  auto ref_lin_to_srgb = [](float v) noexcept -> std::uint8_t {
    const float c = std::clamp(v, 0.0f, 1.0f);
    const float s = (c <= 0.0031308f)
                        ? (c * 12.92f)
                        : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    return static_cast<std::uint8_t>(
        std::clamp(std::lround(std::clamp(s, 0.0f, 1.0f) * 255.0f), 0l, 255l));
  };
  auto ref_downsample_line = [](const float *src, std::size_t s_stride,
                                std::uint32_t s_len, float *dst,
                                std::size_t d_stride,
                                std::uint32_t d_len) noexcept {
    if (s_len == d_len) {
      for (std::uint32_t i = 0u; i < d_len; ++i) {
        for (int c = 0; c < 4; ++c) {
          dst[i * d_stride + c] = src[i * s_stride + c];
        }
      }
      return;
    }
    if ((s_len & 1u) == 0u && s_len == d_len * 2u) {
      for (std::uint32_t i = 0u; i < d_len; ++i) {
        const float *s0 = src + static_cast<std::size_t>(i * 2u) * s_stride;
        const float *s1 = s0 + s_stride;
        float *d = dst + static_cast<std::size_t>(i) * d_stride;
        for (int c = 0; c < 4; ++c) {
          d[c] = 0.5f * (s0[c] + s1[c]);
        }
      }
      return;
    }
    const float inv = 1.0f / static_cast<float>(s_len);
    for (std::uint32_t i = 0u; i < d_len; ++i) {
      const float w0 = static_cast<float>(d_len - i) * inv;
      const float w1 = static_cast<float>(d_len) * inv;
      const float w2 = static_cast<float>(i + 1u) * inv;
      const std::size_t base = static_cast<std::size_t>(i) * 2u;
      const float *s0 = src + base * s_stride;
      const float *s1 = s0 + s_stride;
      const float *s2 =
          src + std::min<std::size_t>(base + 2u, s_len - 1u) * s_stride;
      float *d = dst + static_cast<std::size_t>(i) * d_stride;
      for (int c = 0; c < 4; ++c) {
        d[c] = w0 * s0[c] + w1 * s1[c] + w2 * s2[c];
      }
    }
  };

  std::vector<float> cur_lin(static_cast<std::size_t>(kW) * kH * 4u);
  for (std::size_t i = 0u; i < static_cast<std::size_t>(kW) * kH; ++i) {
    cur_lin[i * 4u + 0u] = ref_srgb_to_lin(rgba[i * 4u + 0u]);
    cur_lin[i * 4u + 1u] = ref_srgb_to_lin(rgba[i * 4u + 1u]);
    cur_lin[i * 4u + 2u] = ref_srgb_to_lin(rgba[i * 4u + 2u]);
    cur_lin[i * 4u + 3u] = static_cast<float>(rgba[i * 4u + 3u]) / 255.0f;
  }
  std::uint32_t cw = kW;
  std::uint32_t ch = kH;
  int max_ulp_srgb = 0;
  int max_ulp_alpha = 0;
  for (std::size_t m = 0u; m < mips.size(); ++m) {
    const std::uint32_t dw = mips[m].width;
    const std::uint32_t dh = mips[m].height;
    std::vector<float> horiz(static_cast<std::size_t>(dw) * ch * 4u);
    std::vector<float> next_lin(static_cast<std::size_t>(dw) * dh * 4u);
    for (std::uint32_t y = 0u; y < ch; ++y) {
      ref_downsample_line(cur_lin.data() + static_cast<std::size_t>(y) * cw * 4u,
                          4u, cw,
                          horiz.data() + static_cast<std::size_t>(y) * dw * 4u,
                          4u, dw);
    }
    for (std::uint32_t x = 0u; x < dw; ++x) {
      ref_downsample_line(horiz.data() + static_cast<std::size_t>(x) * 4u,
                          static_cast<std::size_t>(dw) * 4u, ch,
                          next_lin.data() + static_cast<std::size_t>(x) * 4u,
                          static_cast<std::size_t>(dw) * 4u, dh);
    }
    const std::size_t np = static_cast<std::size_t>(dw) * dh;
    for (std::size_t i = 0u; i < np; ++i) {
      for (int c = 0; c < 3; ++c) {
        const std::uint8_t exp_u8 = ref_lin_to_srgb(next_lin[i * 4u + c]);
        const int diff = std::abs(static_cast<int>(mips[m].rgba[i * 4u + c]) -
                                  static_cast<int>(exp_u8));
        max_ulp_srgb = std::max(max_ulp_srgb, diff);
      }
      const std::uint8_t exp_a = static_cast<std::uint8_t>(std::clamp(
          std::lround(std::clamp(next_lin[i * 4u + 3u], 0.0f, 1.0f) * 255.0f),
          0l, 255l));
      max_ulp_alpha = std::max(
          max_ulp_alpha, std::abs(static_cast<int>(mips[m].rgba[i * 4u + 3u]) -
                                  static_cast<int>(exp_a)));
    }
    cur_lin.swap(next_lin);
    cw = dw;
    ch = dh;
  }
  std::cout << "  NPOT 137x89 mip pyramid max_ulp(srgb/alpha)="
            << max_ulp_srgb << "/" << max_ulp_alpha << '\n';
  require(max_ulp_srgb <= 1, "sRGB LUT mip pyramid exceeded 1 ULP vs std::pow");
  require(max_ulp_alpha == 0, "Alpha mip pyramid differed from reference");
}

} // namespace

int main(int argc, char **argv) {
  try {
    test_source_block_pages();
    test_pool_budget();
    test_streamed_byte_mips();
    test_srgb_lut_and_npot_mipmap_parity();
    const std::string_view backend{argc > 1 ? argv[1] : "vk"};
#if defined(PSYCLES_WITH_OPENIMAGEIO)
    test_native_exr_host();
    if (backend == "--native-exr-host") {
      std::cout << "Native EXR host tests passed\n";
      return EXIT_SUCCESS;
    }
#else
    if (backend == "--native-exr-host") return EXIT_FAILURE;
#endif
    Context context{argv[0]};
    auto device = context.create_device(backend);
    std::cout << "Running Psycles VT Mipmap tests on backend: " << backend << '\n';
#if defined(PSYCLES_WITH_OPENIMAGEIO)
    test_native_exr_render(device);
    test_regular_u16_adaptive_bc(device);
#endif
    test_lod_math_and_invalid_gradient_fallback(device);
    test_nonsquare_and_npot_with_transforms(device);
    test_tile_boundaries_extensions_and_filters(device);
    test_tight_eviction_dual_mip_misses(device);
    test_preflight_isotropic_shared_lod_consistency(device);
    std::cout << "ALL VT MIPMAP TESTS PASSED on " << backend << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception &e) {
    std::cerr << "FAILED: " << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
