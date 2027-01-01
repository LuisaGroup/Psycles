#include "../src/render/world/compiled_scene.h"
#include "vt_cache_fixture.h"

#include <iomanip>

namespace psycles::test_support::vt_cache {

#ifdef PSYCLES_HAS_PTEX
// Ptex page preparation must overlap geometry builds even when the device
// atlas is deferred. Test the allocation boundary, not a wall-time threshold.
void test_deferred_ptex_hints(Device &device, const std::filesystem::path &path) {
  using namespace compiler::svm;
  auto stream = device.create_stream();
  const std::vector<VtProbedSceneImage> images{
      {.id = ImageId{1u}, .name = "multi.ptx", .source_path = path.string(), .is_ptex = true}};
  const std::vector<ImageBinding> handles{
      {.resource_id = 1u, .interpolation = ImageInterpolation::closest,
       .extension = ImageExtension::repeat}};
  std::vector<ImageBindingGpu> bindings{
      make_image_binding(0u, handles[0].interpolation, handles[0].extension)};
  bindings.front().sampler |= image_ptex_flag;
  const VirtualTextureCacheOptions opts{
      .enabled = true, .gpu_cache_budget_bytes = 0u, .physical_tile_size = 64u,
      .mip_mode = TextureMipMode::mip0};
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
  const auto write_hint = [&](const auto &words) {
    std::ofstream f(file, std::ios::binary);
    f.write(reinterpret_cast<const char *>(words.data()),
            static_cast<std::streamsize>(words.size() * sizeof(words[0])));
    require(f.good(), "failed to write Ptex hint fixture");
  };
  write_hint(hint);
  const auto unhinted = s.host_allocated_vt_bytes;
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

  const auto check = [&](const auto &words, bool accept, const char *reason) {
    write_hint(words);
    auto batch = prepare();
    require(batch->storage_pending() && !batch->has_fatal_error() &&
                batch->stats().host_allocated_vt_bytes == (accept ? reserved : unhinted),
            reason);
  };
  auto changed = hint;
  ++changed[2];
  check(changed, true, "unrelated page count change discarded a valid Ptex request");
  changed.back() = hint[2];
  check(changed, false, "Ptex hint indexed beyond the live page table");
  changed = hint;
  changed[2] = 0u;
  check(changed, false, "nonempty hint cannot refer to an empty page table");
  if (hint[2] > 1u) {
    changed[2] = 1u;
    check(changed, true, "live page growth discarded a valid Ptex request");
    changed.back() = 1u;
    check(changed, false, "Ptex hint indexed beyond the recorded page table");
  }
  for (unsigned i : {0u, 1u, 3u, 4u, 5u, 6u}) {
    changed = hint;
    ++changed[i];
    check(changed, false, "incompatible Ptex layout must fall back to demand packing");
  }
  std::vector<std::uint32_t> duplicate(hint.begin(), hint.end());
  duplicate.push_back(0u);
  check(duplicate, false, "Ptex hint with trailing data must be rejected");
  duplicate[7] = 2u;
  check(duplicate, false, "duplicate Ptex requests must be rejected");
  duplicate.pop_back();
  check(duplicate, false, "truncated Ptex requests must be rejected");
}

// A retry can place the same logical page in a different atlas slot. Exercise
// both sides of sampler rounding thresholds on a tiled face and on a
// shelf-packed face in the anisotropic sampler.
static bool ptex_slot_invariant(Device &device, const std::filesystem::path &path, bool shelf) {
  using namespace compiler::svm;
  auto stream = device.create_stream();
  const std::vector<VtProbedSceneImage> images{
      {.id = ImageId{1u}, .name = "multi.ptx", .source_path = path.string(), .is_ptex = true}};
  const std::vector<ImageBinding> handles{
      {.resource_id = 1u, .interpolation = ImageInterpolation::linear,
       .extension = ImageExtension::repeat}};
  const VirtualTextureCacheOptions opts{
      .enabled = true, .gpu_cache_budget_bytes = 4ull << 20u, .physical_tile_size = 64u,
      .mip_mode = shelf ? TextureMipMode::anisotropic : TextureMipMode::mip0,
      .ptex_max_anisotropy = 8u};
  constexpr auto n = 256u * 32u;
  std::vector<luisa::float2> uv(n);
  for (auto i = 0u; i < n; ++i) {
    const auto t = (static_cast<float>(i / 32u) + 0.5f) / 256.0f +
                   (static_cast<float>(i % 32u) - 16.0f) * 0x1p-20f;
    uv[i] = luisa::make_float2((4.5f + t) / (shelf ? 16.0f : 128.0f),
                               (3.5f + t) / (shelf ? 16.0f : 64.0f));
  }
  auto coords = device.create_buffer<luisa::float2>(n);
  auto values = device.create_buffer<luisa::float4>(n);
  auto misses = device.create_buffer<luisa::uint>(1u);
  stream << coords.copy_from(luisa::span{uv});
  std::uint64_t expected_pages = 0u;
  const auto read_page = [&](bool prefill) {
    std::vector<ImageBindingGpu> bindings{
        make_image_binding(0u, handles[0].interpolation, handles[0].extension)};
    bindings.front().sampler |= image_ptex_flag;
    const auto cache = VirtualTextureCache::create(device, stream, opts, images, handles, bindings);
    require(cache && cache->has_ptex_images(), "Slot test needs Ptex storage");
    auto sample = device.compile<1>(
        [&](BufferVar<luisa::float2> points, BufferVar<luisa::float4> result,
            BufferVar<luisa::uint> count, UInt warmup) noexcept {
          const auto i = dispatch_x();
          const auto preloading = warmup != 0u;
          const auto pos = ite(preloading, make_float2(0.8f, 0.4f), points.read(i));
          UInt page = vt_invalid_page;
          const auto zero = make_float2(0.0f);
          const auto face = ite(preloading, 4u, shelf ? 5u : 4u);
          // Orthogonal derivatives with a major axis spanning several taps
          // and a minor axis strictly between the first two mip levels.
          const auto filtered = (!preloading) & Bool{shelf};
          const auto dx = ite(filtered, make_float2(3.f, 2.f) / 16.f, zero);
          const auto dy = ite(filtered, make_float2(-0.75f, 1.125f) / 16.f, zero);
          VtLodSampleInfo lod;
          const auto color = cache->sample_ptex_const(0, face, pos, dx, dy, &page, true, &lod);
          $if(page != vt_invalid_page) { count.atomic(0u).fetch_add(1u); };
          result.write(i, make_float4(color.x, color.y, lod.tap_count, lod.sampled_mip));
        });
    const auto resolve = [&](std::uint32_t warmup) {
      const std::uint32_t zero = 0u;
      std::uint32_t pending = n;
      for (auto attempt = 0u; attempt < 4u && pending; ++attempt) {
        stream << misses.copy_from(&zero)
               << sample(coords, values, misses, warmup).dispatch(warmup ? 1u : n)
               << misses.copy_to(&pending) << synchronize();
        if (pending) { cache->service_bitset_misses(stream); }
      }
      require(!pending, "Ptex slot test did not resolve its page");
    };
    if (prefill) { resolve(1u); }
    resolve(0u);
    if (!prefill) { expected_pages = cache->stats().tiles_loaded; }
    require(expected_pages > 0u && cache->stats().tiles_loaded == expected_pages + (prefill ? 1u : 0u),
            "Ptex test must have a different first page");
    std::vector<luisa::float4> out(n);
    stream << values.copy_to(luisa::span{out}) << synchronize();
    return out;
  };
  const auto first = read_page(false);
  const auto second = read_page(true);
  if (shelf) {
    const auto footprint = [](luisa::float4 v) { return v.z > 1.f && v.w > 0.f && v.w < 1.f; };
    require(footprint(first.front()) && footprint(second.front()),
            "Ptex shelf test must blend two mips across multiple taps");
  }
  std::uint32_t changed = 0u;
  float peak = 0.0f;
  for (auto i = 0u; i < n; ++i) {
    const auto delta = std::max(std::abs(first[i].x - second[i].x),
                                std::abs(first[i].y - second[i].y));
    peak = std::max(peak, delta);
    if (delta && changed == 0u) {
      std::cout << std::setprecision(10) << "Ptex moved sample " << i
                << " uv=(" << uv[i].x << ", " << uv[i].y << ")"
                << " first=(" << first[i].x << ", " << first[i].y << ")"
                << " second=(" << second[i].x << ", " << second[i].y << ")\n";
    }
    changed += delta != 0.0f;
  }
  std::cout << "Ptex slot changes=" << changed << " max=" << peak << " samples=" << n
            << " shelf=" << shelf << " taps=" << first.front().z << " lod=" << first.front().w << '\n';
  require(first.front().x != first.back().x && first.front().y != first.back().y,
          "Ptex slot test must span the gradient");
  return changed == 0u;
}

// A 512 by 256 face takes 9 by 5 logical pages here, with 8 atlas
// columns. Check the 4 + 2 row split all the way through upload and sample.
static void test_ptex_atlas_tail(Device &device, const std::filesystem::path &path) {
  using namespace compiler::svm;
  constexpr auto w = 512u, h = 256u, count = w * h;
  std::vector<std::uint8_t> pixels(count * 3u);
  for (auto i = 0u; i < count; ++i) {
    pixels[3u * i] = static_cast<std::uint8_t>(i & 255u);
    pixels[3u * i + 1u] = static_cast<std::uint8_t>(i / w);
    pixels[3u * i + 2u] = static_cast<std::uint8_t>((i >> 8u) & 1u ? 255u : 0u);
  }
  Ptex::String err;
  auto *writer = Ptex::PtexWriter::open(
      path.string().c_str(), Ptex::mt_quad, Ptex::dt_uint8, 3, -1, 1, err, true);
  require(writer != nullptr, "cannot create Ptex atlas tail probe");
  const Ptex::FaceInfo info(Ptex::Res(9, 8));
  const bool ok = writer->writeFace(0, info, pixels.data()) && writer->close(err);
  writer->release();
  require(ok, "cannot write Ptex atlas tail probe");

  auto stream = device.create_stream();
  const std::vector<VtProbedSceneImage> images{
      {.id = ImageId{1u}, .name = "tail.ptx", .source_path = path.string(), .is_ptex = true}};
  const std::vector<ImageBinding> handles{
      {.resource_id = 1u, .interpolation = ImageInterpolation::linear,
       .extension = ImageExtension::repeat}};
  std::vector<ImageBindingGpu> bindings{
      make_image_binding(0u, handles[0].interpolation, handles[0].extension)};
  bindings.front().sampler |= image_ptex_flag;
  const VirtualTextureCacheOptions opts{
      .enabled = true, .gpu_cache_budget_bytes = 4ull << 20u, .physical_tile_size = 64u,
      .mip_mode = TextureMipMode::mip0};
  const auto cache = VirtualTextureCache::create(device, stream, opts, images, handles, bindings);
  require(cache && cache->has_ptex_images(), "missing Ptex tail atlas");
  auto result = device.create_buffer<luisa::float4>(count);
  auto sample = device.compile<1>([&](BufferVar<luisa::float4> output) noexcept {
    const auto i = dispatch_x();
    const auto uv = (make_float2(make_uint2(i % w, i / w)) + 0.5f) /
                    make_float2(static_cast<float>(w), static_cast<float>(h));
    const auto zero = make_float2(0.0f);
    UInt page = vt_invalid_page;
    const auto value = cache->sample_ptex_const(0, 0u, uv, zero, zero, &page, true);
    output.write(i, make_float4(value.xyz(), ite(page != vt_invalid_page, 0.f, 1.f)));
  });
  std::vector<luisa::float4> out(count);
  stream << sample(result).dispatch(count) << synchronize();
  cache->service_bitset_misses(stream);
  stream << sample(result).dispatch(count) << result.copy_to(out.data()) << synchronize();
  require(cache->stats().tiles_loaded == 45u &&
              cache->stats().gpu_allocated_atlas_bytes == 48u * 64u * 64u * 4u,
          "Ptex atlas row split changed charged storage");
  for (auto i = 0u; i < count; ++i) {
    const auto &v = out[i];
    require(v.w == 1.0f && std::abs(v.x - pixels[i * 3u] / 255.0f) < 1e-6f &&
                std::abs(v.y - pixels[i * 3u + 1u] / 255.0f) < 1e-6f &&
                std::abs(v.z - pixels[i * 3u + 2u] / 255.0f) < 1e-6f,
            "Ptex atlas tail did not round-trip");
  }
}

// Use identical texels with two unrelated page maps. The first two mip
// reductions stay exact because each constant patch covers four texels.
static void test_image_and_face(Device &device, const std::filesystem::path &path) {
  using namespace compiler::svm;
  using ::operator==;
  constexpr auto size = 128u;
  std::vector<std::uint8_t> rgb(size * size * 3u), rgba(size * size * 4u, 255u);
  for (auto i = 0u; i < size * size; ++i) {
    const auto x = i % size, y = i / size;
    rgb[3u * i] = rgba[4u * i] = (x & 4u) ? 255u : 0u;
    rgb[3u * i + 1u] = rgba[4u * i + 1u] = (y & 4u) ? 255u : 0u;
    rgb[3u * i + 2u] = rgba[4u * i + 2u] = ((x ^ y) & 4u) ? 255u : 0u;
  }
  Ptex::String err;
  auto *writer = Ptex::PtexWriter::open(
      path.string().c_str(), Ptex::mt_quad, Ptex::dt_uint8, 3, -1, 1, err, true);
  require(writer != nullptr, "cannot open paired filter image");
  writer->setBorderModes(Ptex::m_clamp, Ptex::m_clamp);
  const bool written = writer->writeFace(0, Ptex::FaceInfo(Ptex::Res(7, 7)), rgb.data()) &&
                       writer->close(err);
  writer->release();
  require(written, "cannot write paired filter image");
  const auto bytes = encode_png_rgba8(size, size, rgba);
  const auto info = probe_scene_image_info(bytes, "grid.png");
  require(info.has_value(), "paired PNG probe failed");
  const std::vector<VtProbedSceneImage> images{
      {.id = ImageId{1u}, .name = "grid.png", .encoded_data = bytes,
       .color_space = ImageColorSpace::data, .probed = *info},
      {.id = ImageId{2u}, .name = "pair.ptx", .source_path = path.string(), .is_ptex = true}};
  const std::vector<ImageBinding> handles{
      {.resource_id = 1u, .interpolation = ImageInterpolation::linear, .extension = ImageExtension::extend},
      {.resource_id = 2u, .interpolation = ImageInterpolation::linear, .extension = ImageExtension::extend}};
  std::vector<ImageBindingGpu> bindings;
  for (auto i = 0u; i < 2u; ++i) {
    bindings.push_back(make_image_binding(i, handles[i].interpolation, handles[i].extension));
  }
  bindings.back().sampler |= image_ptex_flag;
  auto stream = device.create_stream();
  const VirtualTextureCacheOptions opts{
      .enabled = true, .gpu_cache_budget_bytes = 4ull << 20u, .physical_tile_size = 64u,
      .mip_mode = TextureMipMode::isotropic};
  auto cache = VirtualTextureCache::create(device, stream, opts, images, handles, bindings);
  require(cache && cache->has_ptex_images(), "paired VT and Ptex setup failed");
  constexpr std::array axis{0.f, .25f, .5f, 3.875f, 7.5f, 31.875f, 59.75f, 60.f, 60.125f,
                            63.5f, 63.75f, 64.f, 64.25f, 64.5f, 119.75f, 120.125f, 127.5f, 128.f};
  std::vector<luisa::float4> positions;
  for (float w : {1.f, 1.5f, 2.f, 4.f}) {
    for (float y : axis) {
      for (float x : axis) {
        positions.emplace_back(x / size, y / size, w / size, std::log2(w));
      }
    }
  }
  const auto n = static_cast<unsigned>(positions.size());
  auto coords = device.create_buffer<luisa::float4>(n);
  auto values = device.create_buffer<luisa::float4>(2u * n);
  auto sample = device.compile<1>([&](BufferVar<luisa::float4> uv, BufferVar<luisa::float4> dst) {
    const auto i = dispatch_x();
    const auto p = uv.read(i);
    const auto dx = make_float2(p.z, 0.f), dy = make_float2(0.f, p.z);
    UInt ma = vt_invalid_page, mb = vt_invalid_page;
    VtLodSampleInfo a, b;
    const auto u = cache->sample_2d_const_mip(0, p.xy(), dx, dy, &ma, true, &a);
    const auto v = cache->sample_ptex_const(1, 0u, p.xy(), dx, dy, &mb, true, &b);
    dst.write(2u * i, make_float4(u.xyz(), ite(a.valid & (ma == vt_invalid_page), a.sampled_mip, -1.f)));
    dst.write(2u * i + 1u, make_float4(v.xyz(), ite(b.valid & (mb == vt_invalid_page), b.sampled_mip, -1.f)));
  });
  std::vector<luisa::float4> result(2u * n);
  stream << coords.copy_from(luisa::span{positions});
  auto run = [&] {
    stream << sample(coords, values).dispatch(n)
           << values.copy_to(luisa::span{result}) << synchronize();
  };
  run();
  for (const auto &v : result) { require(v.w < 0.f, "cold sample published an incomplete pair"); }
  cache->service_bitset_misses(stream);
  run();
  float peak = 0.f, lo = 1.f, hi = 0.f;
  for (auto i = 0u; i < n; ++i) {
    const auto &a = result[2u * i], &b = result[2u * i + 1u];
    const auto lod = positions[i].w;
    require(std::abs(a.w - lod) < 2e-6f && std::abs(b.w - lod) < 2e-6f, "paired mip replay failed");
    lo = std::min(lo, a.x);
    hi = std::max(hi, a.x);
    peak = std::max({peak, std::abs(a.x - b.x), std::abs(a.y - b.y), std::abs(a.z - b.z)});
  }
  std::cout << "VT image and face samples=" << n << " max=" << peak << '\n';
  require(lo == 0.f && hi == 1.f && peak <= 2e-6f, "image and face filtering disagree");
}

void test_ptex_native_parity_and_eviction(Device &device) {
  std::cout << "[VT Test 8] Native Ptex multi-face/seam/tiled/gamma/sRGB + eviction test...\n";
  const TempDirGuard tmp{"psycles_vt_ptex_test"};
  const auto ptx_path = tmp.dir / "synthetic_multi.ptx";
  test_ptex_atlas_tail(device, tmp.dir / "tail.ptx");
  test_image_and_face(device, tmp.dir / "pair.ptx");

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
                              TextureMipMode mip_mode,
                              bool use_vt,
                              std::uint64_t vt_budget_b,
                              VirtualTextureCacheStats *out_stats,
                              std::uint32_t res_w = 64u,
                              std::uint32_t res_h = 64u) {
    EngineConfig opts{
        .next_event_estimation = true,
        .enable_fast_math = true,
        .scheduler = PathScheduler::wavefront_staged,
        .wavefront_frame_capacity = 4096u,
        .virtual_texture_cache =
            {.enabled = use_vt,
             .gpu_cache_budget_bytes = vt_budget_b,
             .physical_tile_size = 64u,
             .mip_mode = mip_mode},
        .direct_texture_mip_mode = mip_mode};
    Engine renderer{Device{device.impl_shared()}, opts};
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
      const auto *native = dynamic_cast<const DeviceScene *>(comp.scene.get());
      require(native != nullptr && native->data()->virtual_texture_cache, "missing VT");
      *out_stats = native->data()->virtual_texture_cache->stats();
    }
    return sink;
  };

  test_deferred_ptex_hints(device, ptx_path);
  const bool tiled_ok = ptex_slot_invariant(device, ptx_path, false);
  const bool shelf_ok = ptex_slot_invariant(device, ptx_path, true);
  require(tiled_ok && shelf_ok, "Ptex interpolation depends on the physical atlas slot");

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

    for (const auto mode : {TextureMipMode::mip0, TextureMipMode::isotropic}) {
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
            Ptex::PtexFilter::f_bilinear, mode == TextureMipMode::isotropic, 0.0f, false);
        const float fw = (mode == TextureMipMode::isotropic) ? (1.0f / 32.0f) : 0.0f;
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

      std::cout << "  raw mode=" << (mode == TextureMipMode::isotropic ? "iso" : "mip0")
                << " gen_loaded=" << gen_stats.tiles_loaded
                << " gen_rmse=" << diff_gen.rmse
                << " tiny_loaded=" << evict_stats.tiles_loaded
                << " tiny_evicted=" << evict_stats.tiles_evicted
                << " tiny_rmse=" << diff_evict.rmse << '\n';
      require(gen_stats.tiles_loaded > 0u && diff_gen.invalid_pixels == 0u &&
                  diff_gen.rmse <= 1.0e-5,
              "Test 8 generous VT parity failed");
      if (mode == TextureMipMode::mip0) {
        require(evict_stats.tiles_evicted > 0u,
                "Test 8 mip0 expected eviction at 64 KiB");
      }
      require(diff_evict.invalid_pixels == 0u && diff_evict.rmse <= 1.0e-5,
              "Test 8 tiny eviction VT parity failed");
      if (mode == TextureMipMode::isotropic) {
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
        render_ptex_case(col_scene, TextureMipMode::mip0, false, 0ull, nullptr);
    VirtualTextureCacheStats vt_stats{};
    const auto vt_sink =
        render_ptex_case(col_scene, TextureMipMode::mip0, true, 64ull * 1024ull, &vt_stats);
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
  const TempDirGuard tmp_guard{"psycles_vt_ptex_analytic_lod_test"};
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
    const auto proj = psycles::render::sensors::make_projection(cam, w, h);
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
    TextureLodTelemetry lod;
  };
  auto run_arm = [&](TextureMipMode mip_mode, bool use_vt,
                     std::uint32_t max_aniso, std::uint32_t w, std::uint32_t h) -> RunRes {
    RunRes res;
    EngineConfig opts{
        .next_event_estimation = true,
        .enable_fast_math = true,
        .scheduler = PathScheduler::wavefront_staged,
        .wavefront_frame_capacity = 8192u,
        .virtual_texture_cache =
            {.enabled = use_vt,
             .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
             .physical_tile_size = 64u,
             .mip_mode = mip_mode,
             .ptex_max_anisotropy = max_aniso},
        .direct_texture_mip_mode = mip_mode,
        .texture_lod_telemetry = TextureLodTelemetryRequest{
            .capture_per_pixel = true,
            .callback = [&](const TextureLodTelemetry &t) { res.lod = t; }}};
    Engine renderer{Device{device.impl_shared()}, opts};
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
  const auto r_iso_dir = run_arm(TextureMipMode::isotropic, false, 1u, W, H);
  const auto r_iso_vt = run_arm(TextureMipMode::isotropic, true, 1u, W, H);
  const auto r_aniso_dir = run_arm(TextureMipMode::anisotropic, false, 8u, W, H);
  const auto r_aniso_vt = run_arm(TextureMipMode::anisotropic, true, 8u, W, H);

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

  const double rmse_iso_all = rmse_vs_ind(r_iso_vt.sink, -1, false);
  const double rmse_ani_all = rmse_vs_ind(r_aniso_vt.sink, -1, false);
  const double rmse_iso_f1 = rmse_vs_ind(r_iso_vt.sink, 1, false);
  const double rmse_ani_f1 = rmse_vs_ind(r_aniso_vt.sink, 1, false);
  const double gt_iso_all = rmse_vs_ind(r_iso_vt.sink, -1, true);
  const double gt_ani_all = rmse_vs_ind(r_aniso_vt.sink, -1, true);
  const double gt_iso_f1 = rmse_vs_ind(r_iso_vt.sink, 1, true);
  const double gt_ani_f1 = rmse_vs_ind(r_aniso_vt.sink, 1, true);
  const auto vt_vs_dir_iso = compare_combined_pass(r_iso_vt.sink, r_iso_dir.sink);
  const auto vt_vs_dir_ani = compare_combined_pass(r_aniso_vt.sink, r_aniso_dir.sink);
  std::cout << "  vs OpenPtexFilter(all): iso_vt=" << rmse_iso_all << " aniso_vt=" << rmse_ani_all << '\n'
            << "  vs OpenPtexFilter(Face1_grazing): iso_vt=" << rmse_iso_f1 << " aniso_vt=" << rmse_ani_f1 << '\n'
            << "  vs 8x8_GT(all): iso_vt=" << gt_iso_all << " aniso_vt=" << gt_ani_all << '\n'
            << "  vs 8x8_GT(Face1_grazing): iso_vt=" << gt_iso_f1 << " aniso_vt=" << gt_ani_f1 << '\n'
            << "  Direct vs VT: iso(rmse=" << vt_vs_dir_iso.rmse << ",max_abs=" << vt_vs_dir_iso.max_abs
            << ") aniso(rmse=" << vt_vs_dir_ani.rmse << ",max_abs=" << vt_vs_dir_ani.max_abs << ")\n"
            << "  Aniso telemetry: pri_hits=" << r_aniso_vt.lod.primary_hit_count
            << " sec_hits=" << r_aniso_vt.lod.secondary_hit_count
            << " pri_mismatch=" << r_aniso_vt.lod.primary_mismatch_count
            << " sec_mismatch=" << r_aniso_vt.lod.secondary_mismatch_count
            << " pri_aniso=" << r_aniso_vt.lod.primary_mean_aniso_ratio
            << " pri_taps=" << r_aniso_vt.lod.primary_mean_tap_count << '\n';

  // Keep both live references and independent ceilings. Before removing
  // the unprojected footprint, its lowest RMSE on fallback and Vulkan was
  // 0.04028/0.07728 vs OpenPtex and 0.03216/0.06114 vs 8x8 (all/grazing).
  // The tighter limits also catch a regression shared by both filters.
  require(rmse_ani_f1 < rmse_iso_f1 && rmse_ani_f1 < 0.055 &&
              gt_ani_f1 < gt_iso_f1 && gt_ani_f1 < 0.024,
          "Test 9 grazing Face 1 anisotropic filtering exceeded the error budget");
  require(rmse_ani_all < rmse_iso_all && rmse_ani_all < 0.030 &&
              gt_ani_all < gt_iso_all && gt_ani_all < 0.016,
          "Test 9 overall anisotropic filtering exceeded the error budget");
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

  // Use a non-default limit on both stores. The unconstrained footprint
  // above needs more than two taps on average, so ignoring the limit fails.
  for (const bool streaming : {false, true}) {
    const auto limited = run_arm(TextureMipMode::anisotropic, streaming, 2u, W, H).lod;
    require(limited.primary_hit_count == r_aniso_vt.lod.primary_hit_count &&
                limited.primary_mean_tap_count > 1.0 && limited.primary_mean_tap_count <= 2.0 &&
                limited.primary_mean_tap_count < r_aniso_vt.lod.primary_mean_tap_count,
            "Test 9 Ptex filtering did not honor the shared two-tap limit");
  }

  // Resolution doubling: 64x64 -> 128x128 -> 256x256 should shift continuous LOD by -1.0 each
  // on matched pixels that stay strictly unclamped (requested_mip > 0.05 at the finer resolution).
  auto unclamped_delta = [](const TextureLodTelemetry &coarse,
                            const TextureLodTelemetry &fine,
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
  for (const auto mode : {TextureMipMode::isotropic, TextureMipMode::anisotropic}) {
    const auto lod_64 = run_arm(mode, true, 8u, 64u, 64u).lod;
    const auto lod_128 = run_arm(mode, true, 8u, 128u, 128u).lod;
    const auto lod_256 = run_arm(mode, true, 8u, 256u, 256u).lod;
    std::size_t n1 = 0u, n2 = 0u;
    const double d1 = unclamped_delta(lod_64, lod_128, n1);
    const double d2 = unclamped_delta(lod_128, lod_256, n2);
    std::cout << "  Res doubling mode=" << (mode == TextureMipMode::anisotropic ? "aniso" : "iso")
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
  const TempDirGuard tmp_guard{"psycles_vt_forced_miss_fatal_test"};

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
                                  TextureMipMode mip_mode, bool uses_nee,
                                  std::uint32_t minimum_volume_fault_batches = 0u,
                                  bool spectral_volume = false) {
    const EngineConfig opts{
        .next_event_estimation = uses_nee,
        .enable_fast_math = true,
        .scheduler = PathScheduler::wavefront_staged,
        .wavefront_frame_capacity = 8192u,
        .virtual_texture_cache =
            {.enabled = true,
             .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
             .physical_tile_size = 64u,
             .enable_preflight = false,
             .mip_mode = mip_mode,
             .ptex_max_anisotropy = 8u},
        .direct_texture_mip_mode = mip_mode};
    TextureLodTelemetry miss_lod{};
    auto miss_opts = opts;
    miss_opts.texture_lod_telemetry = TextureLodTelemetryRequest{
        .capture_per_pixel = false,
        .callback = [&](const TextureLodTelemetry &t) { miss_lod = t; }};

    Engine backend{Device{device.impl_shared()}, opts};
    const auto comp = backend.compile_scene(sc);
    for (const auto &d : comp.diagnostics) {
      std::cerr << label << " diag: " << d.message << '\n';
    }
    require(comp.ok(), std::string{label} + " compile failed");
    const auto *native = dynamic_cast<const DeviceScene *>(comp.scene.get());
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
      rset.integrator.spectrum.plugin_name = spectral_volume ? "hero_4" : "srgb";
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
    Engine miss_backend{Device{device.impl_shared()}, miss_opts};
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
    run_forced_miss_case("10A_2D_forced_miss", s2d, TextureMipMode::isotropic, false);
  }

  // 10B: Ptex forced-miss with transparent shadow NEE in a joined task.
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
    run_forced_miss_case("10B_Ptex_Shadow_forced_miss", s_ptex, TextureMipMode::anisotropic, true);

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
      run_forced_miss_case("10B_Ptex_Volume_Shadow", s_ptex, TextureMipMode::anisotropic, true, 2u);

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
      run_forced_miss_case("10B_Volume_Dome_RGB", dome, TextureMipMode::anisotropic, true, 1u);
      run_forced_miss_case("10B_Volume_Dome_Spectral", dome, TextureMipMode::anisotropic, true, 1u, true);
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

    Engine bad_be{
        Device{device.impl_shared()},
        {.scheduler = PathScheduler::wavefront_staged,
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

    Engine be{
        Device{device.impl_shared()},
        {.scheduler = PathScheduler::wavefront_staged,
         .virtual_texture_cache = {.enabled = true,
                                   .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
                                   .enable_preflight = false,
                                   .mip_mode = TextureMipMode::isotropic}}};
    const auto comp = be.compile_scene(rt_ptx);
    require(comp.ok(), "Test 10C valid ptex compile failed");
    const auto *native = dynamic_cast<const DeviceScene *>(comp.scene.get());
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

    Engine be{
        Device{device.impl_shared()},
        {.scheduler = PathScheduler::wavefront_staged,
         .virtual_texture_cache = {.enabled = true,
                                   .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
                                   .enable_preflight = false,
                                   .mip_mode = TextureMipMode::isotropic}}};
    const auto comp = be.compile_scene(rt_png);
    require(comp.ok(), "Test 10C valid path-only png compile failed");
    const auto *native = dynamic_cast<const DeviceScene *>(comp.scene.get());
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

} // namespace psycles::test_support::vt_cache
