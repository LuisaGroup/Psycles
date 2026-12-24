#include "vt_cache_fixture.h"

namespace psycles::test_support::vt_cache {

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

} // namespace psycles::test_support::vt_cache
