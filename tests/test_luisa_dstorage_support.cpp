/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/platform/device_features.h>
#include <psycles/platform/dstorage_support.h>

#include <luisa/core/logging.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {


bool check(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
  }
  return true;
}

std::filesystem::path make_temp_file_path(const std::string &tag) {
  std::error_code ec;
  auto dir = std::filesystem::temp_directory_path(ec) /
             "psycles_dstorage_support_tests";
  std::filesystem::create_directories(dir, ec);
  return dir / (tag + ".bin");
}

bool test_capability_gating_and_fail_closed(luisa::compute::Device &device) {
  auto stream = device.create_stream();
  auto buf = device.create_buffer<float>(256u);
  luisa::vector<float> host_in(256u, 3.25f);
  stream << buf.copy_from(luisa::span{host_in}) << luisa::compute::synchronize();

  // Upload-only simulation (Metal-like): supports_upload=true,
  // supports_download=false. D1 must fail closed without creating a Download
  // stream.
  {
    psycles::platform::DeviceFeatureSet upload_only{};
    upload_only.dstorage_upload = true;
    upload_only.dstorage_download = false;
    upload_only.dstorage_host_allocation = true;
    psycles::platform::DStorageRuntime rt{device, upload_only};
    if (!check(rt.can_upload_file(), "upload-only can_upload_file")) {
      return false;
    }
    if (!check(!rt.can_download(), "upload-only must not report can_download")) {
      return false;
    }
    psycles::platform::DStorageDownloadRing ring{rt, 256u * sizeof(float)};
    if (!check(!ring.ready(),
               "upload-only DStorageDownloadRing must fail closed")) {
      return false;
    }
    luisa::vector<float> out(256u, 0.0f);
    if (!check(!rt.download_buffer_floats(stream, buf.view(), 256u,
                                          luisa::span{out}),
               "upload-only download_buffer_floats must return false")) {
      return false;
    }
    if (!check(rt.stats().fallbacks >= 1u,
               "upload-only download fallback counter must increment")) {
      return false;
    }
  }

  // No-DStorage simulation (fallback/simd/hip): every helper falls back cleanly
  // and `upload_buffer_span_maybe_dstorage` still uploads bitwise identically.
  {
    psycles::platform::DeviceFeatureSet no_ds{};
    psycles::platform::DStorageRuntime rt{device, no_ds};
    if (!check(!rt.can_upload_file() && !rt.can_upload_memory() &&
                   !rt.can_download(),
               "no-DStorage capabilities must all be false")) {
      return false;
    }
    auto dst = device.create_buffer<std::uint32_t>(256u);
    luisa::vector<std::uint32_t> src(256u);
    for (std::uint32_t i = 0u; i < 256u; ++i) {
      src[i] = 0xA5000000u ^ (i * 2654435761u);
    }
    psycles::platform::upload_buffer_span_maybe_dstorage(
        &rt, stream, dst, luisa::span<const std::uint32_t>{src},
        psycles::platform::DStoragePathMode::Auto, 16u);
    luisa::vector<std::uint32_t> got(256u, 0u);
    stream << dst.copy_to(luisa::span{got}) << luisa::compute::synchronize();
    if (!check(std::memcmp(src.data(), got.data(),
                           src.size() * sizeof(std::uint32_t)) == 0,
               "no-DStorage fallback upload must be bitwise identical")) {
      return false;
    }
    if (!check(rt.stats().upload_batches == 0u,
               "no-DStorage must not record upload batches")) {
      return false;
    }
  }
  return true;
}

bool test_u1_file_slices_and_windows_rewrite(
    luisa::compute::Device &device,
    const psycles::platform::DeviceFeatureSet &features,
    const std::string &backend) {
  if (!features.dstorage_upload || !features.dstorage_host_allocation) {
    std::cout << "[SKIP] U1 file slice test: backend reports no DStorage upload\n";
    return true;
  }

  const auto path = make_temp_file_path("u1_pack_" + backend);
  constexpr std::size_t kInitialBytes = 192u * 1024u;
  std::vector<std::byte> file_data(kInitialBytes);
  for (std::size_t i = 0u; i < kInitialBytes; ++i) {
    file_data[i] = static_cast<std::byte>((i * 131u + 17u) & 0xFFu);
  }
  {
    std::ofstream ofs{path, std::ios::binary | std::ios::trunc};
    if (!check(ofs.is_open(), "create temp U1 pack file")) {
      return false;
    }
    ofs.write(reinterpret_cast<const char *>(file_data.data()),
              static_cast<std::streamsize>(file_data.size()));
    if (!check(ofs.good(), "write temp U1 pack file")) {
      return false;
    }
  }

  psycles::platform::DStorageRuntime rt{device, features};
  const psycles::platform::DStorageFileSliceRequest slices[] = {
      {.offset_bytes = 0u, .size_bytes = 4096u},
      {.offset_bytes = 4096u, .size_bytes = 12345u},
      {.offset_bytes = 65536u, .size_bytes = 32768u},
      {.offset_bytes = 131072u, .size_bytes = 61440u},
  };

  for (bool bypass : {false, false, true}) {
    luisa::vector<luisa::vector<std::byte>> out;
    if (!check(rt.read_file_slices(path, luisa::span{slices}, bypass, out),
               "DStorageRuntime::read_file_slices must succeed")) {
      return false;
    }
    if (!check(out.size() == 4u, "slice count matches")) {
      return false;
    }
    for (std::size_t i = 0u; i < 4u; ++i) {
      if (!check(out[i].size() == slices[i].size_bytes, "slice size matches")) {
        return false;
      }
      if (!check(std::memcmp(out[i].data(),
                             file_data.data() + slices[i].offset_bytes,
                             slices[i].size_bytes) == 0,
                 "U1 DStorage slice bytes must be bitwise identical to file")) {
        return false;
      }
    }
  }

  const auto stats_after_reads = rt.stats();
  if (!check(stats_after_reads.upload_batches >= 3u,
             "U1 upload_batches incremented") ||
      !check(stats_after_reads.file_cache_hits >= 1u,
             "U1 open-file cache hit on second read") ||
      !check(stats_after_reads.file_cache_misses >= 2u,
             "U1 open-file cache miss on bypass_os_cache change")) {
    return false;
  }

  // Windows file-lock test: drain and evict open handle, then immediately
  // append a new slice to the same file and read it back via DStorage.
  rt.drain_and_evict(path);
  constexpr std::size_t kAppendBytes = 8192u;
  std::vector<std::byte> appended(kAppendBytes);
  for (std::size_t i = 0u; i < kAppendBytes; ++i) {
    appended[i] = static_cast<std::byte>((i * 53u + 99u) & 0xFFu);
  }
  {
    std::ofstream ofs{path, std::ios::binary | std::ios::in | std::ios::out};
    if (!check(ofs.is_open(),
               "reopen pack file for append after drain_and_evict (Windows lock test)")) {
      return false;
    }
    ofs.seekp(static_cast<std::streamoff>(kInitialBytes), std::ios::beg);
    ofs.write(reinterpret_cast<const char *>(appended.data()),
              static_cast<std::streamsize>(appended.size()));
    if (!check(ofs.good(), "append bytes to pack file after drain_and_evict")) {
      return false;
    }
  }

  const psycles::platform::DStorageFileSliceRequest appended_slice[] = {
      {.offset_bytes = kInitialBytes, .size_bytes = kAppendBytes},
  };
  luisa::vector<luisa::vector<std::byte>> out_appended;
  if (!check(rt.read_file_slices(path, luisa::span{appended_slice}, false,
                                 out_appended),
             "read appended slice via DStorage after rewrite")) {
    return false;
  }
  if (!check(out_appended.size() == 1u &&
                 out_appended[0].size() == kAppendBytes &&
                 std::memcmp(out_appended[0].data(), appended.data(),
                             kAppendBytes) == 0,
             "appended slice bytes must be bitwise identical")) {
    return false;
  }

  // Recoverable error / out-of-range / missing-file fallback tests.
  const auto fallbacks_before = rt.stats().fallbacks;
  luisa::vector<luisa::vector<std::byte>> bad_out;
  const psycles::platform::DStorageFileSliceRequest oob_slice[] = {
      {.offset_bytes = kInitialBytes + kAppendBytes, .size_bytes = 64u},
  };
  if (!check(!rt.read_file_slices(path, luisa::span{oob_slice}, false, bad_out),
             "out-of-range slice must return false cleanly")) {
    return false;
  }
  if (!check(!rt.read_file_slices(make_temp_file_path("does_not_exist_" + backend),
                                  luisa::span{appended_slice}, false, bad_out),
             "missing file must return false cleanly")) {
    return false;
  }
  if (!check(rt.stats().fallbacks >= fallbacks_before + 2u,
             "error fallbacks counter must increment")) {
    return false;
  }

  rt.drain_and_evict_all();
  std::error_code ec;
  std::filesystem::remove(path, ec);
  return true;
}

bool test_u1_path_alias_eviction_and_bypass_cache(
    luisa::compute::Device &device,
    const psycles::platform::DeviceFeatureSet &features,
    const std::string &backend) {
  if (!features.dstorage_upload || !features.dstorage_host_allocation) {
    std::cout << "[SKIP] U1 path-alias eviction test: backend reports no DStorage upload\n";
    return true;
  }

  const auto path = make_temp_file_path("u1_alias_" + backend);
  constexpr std::size_t kChunkBytes = 4096u;
  std::vector<std::byte> initial(kChunkBytes);
  for (std::size_t i = 0u; i < kChunkBytes; ++i) {
    initial[i] = static_cast<std::byte>((i * 29u + 7u) & 0xFFu);
  }
  {
    std::ofstream ofs{path, std::ios::binary | std::ios::trunc};
    if (!check(ofs.is_open(), "create temp U1 alias file")) {
      return false;
    }
    ofs.write(reinterpret_cast<const char *>(initial.data()),
              static_cast<std::streamsize>(initial.size()));
    if (!check(ofs.good(), "write temp U1 alias file")) {
      return false;
    }
  }

  psycles::platform::DStorageRuntime rt{device, features};
  // Equivalent, un-normalized path alias: `<dir>/./<filename>`.
  const auto alias_path = path.parent_path() / "." / path.filename();

  const psycles::platform::DStorageFileSliceRequest first_slice[] = {
      {.offset_bytes = 0u, .size_bytes = kChunkBytes},
  };
  luisa::vector<luisa::vector<std::byte>> out_alias;
  if (!check(rt.read_file_slices(alias_path, luisa::span{first_slice}, false,
                                 out_alias),
             "read slice via un-normalized alias path must succeed") ||
      !check(out_alias.size() == 1u && out_alias[0].size() == kChunkBytes &&
                 std::memcmp(out_alias[0].data(), initial.data(),
                             kChunkBytes) == 0,
             "alias path slice bytes must be bitwise identical")) {
    return false;
  }

  // Eviction with the normalized path must also evict the alias cache entry.
  rt.drain_and_evict(path);
  std::vector<std::byte> appended(kChunkBytes);
  for (std::size_t i = 0u; i < kChunkBytes; ++i) {
    appended[i] = static_cast<std::byte>((i * 61u + 3u) & 0xFFu);
  }
  {
    std::ofstream ofs{path, std::ios::binary | std::ios::app};
    if (!check(ofs.is_open(), "append to temp U1 alias file")) {
      return false;
    }
    ofs.write(reinterpret_cast<const char *>(appended.data()),
              static_cast<std::streamsize>(appended.size()));
    if (!check(ofs.good(), "write appended bytes to temp U1 alias file")) {
      return false;
    }
  }

  // Without path normalization in the cache key, drain_and_evict(path) misses
  // alias_path and the stale 4096-byte handle fails the range check.
  const psycles::platform::DStorageFileSliceRequest appended_slice[] = {
      {.offset_bytes = kChunkBytes, .size_bytes = kChunkBytes},
  };
  luisa::vector<luisa::vector<std::byte>> out_appended;
  if (!check(rt.read_file_slices(alias_path, luisa::span{appended_slice},
                                 false, out_appended),
             "read appended slice via alias path after drain_and_evict(path)") ||
      !check(out_appended.size() == 1u &&
                 out_appended[0].size() == kChunkBytes &&
                 std::memcmp(out_appended[0].data(), appended.data(),
                             kChunkBytes) == 0,
             "appended alias slice bytes must be bitwise identical")) {
    return false;
  }

  // `bypass_os_cache` must participate in the open-file cache key.
  rt.drain_and_evict(path);
  luisa::vector<luisa::vector<std::byte>> out_cached;
  if (!check(rt.read_file_slices(path, luisa::span{first_slice}, false,
                                 out_cached),
             "read with bypass_os_cache=false must succeed")) {
    return false;
  }
  const auto misses_false = rt.stats().file_cache_misses;
  luisa::vector<luisa::vector<std::byte>> out_bypass;
  if (!check(rt.read_file_slices(path, luisa::span{first_slice}, true,
                                 out_bypass),
             "read with bypass_os_cache=true must succeed")) {
    return false;
  }
  if (!check(rt.stats().file_cache_misses > misses_false,
             "bypass_os_cache=true must not reuse handle opened with "
             "bypass_os_cache=false")) {
    return false;
  }

  rt.drain_and_evict_all();
  std::error_code ec;
  std::filesystem::remove(path, ec);
  return true;
}

bool test_u2_large_buffer_upload_equivalence(
    luisa::compute::Device &device,
    const psycles::platform::DeviceFeatureSet &features) {
  if (!features.dstorage_upload || !features.dstorage_host_allocation) {
    std::cout << "[SKIP] U2 upload test: backend reports no DStorage upload\n";
    return true;
  }

  auto stream = device.create_stream();
  psycles::platform::DStorageRuntime rt{device, features};

  constexpr std::size_t kCount = 65536u; // 256 KiB
  luisa::vector<std::uint32_t> src(kCount);
  for (std::size_t i = 0u; i < kCount; ++i) {
    src[i] = static_cast<std::uint32_t>((i * 2246822519u) ^ 0x5A3C96E1u);
  }

  auto buf_ds = device.create_buffer<std::uint32_t>(kCount);
  auto buf_ref = device.create_buffer<std::uint32_t>(kCount);

  psycles::platform::upload_buffer_span_maybe_dstorage(
      &rt, stream, buf_ds, luisa::span<const std::uint32_t>{src},
      psycles::platform::DStoragePathMode::Auto, 4096u);
  stream << buf_ref.copy_from(luisa::span{src});

  luisa::vector<std::uint32_t> got_ds(kCount, 0u);
  luisa::vector<std::uint32_t> got_ref(kCount, 0u);
  stream << buf_ds.copy_to(luisa::span{got_ds})
         << buf_ref.copy_to(luisa::span{got_ref})
         << luisa::compute::synchronize();

  if (!check(std::memcmp(got_ds.data(), got_ref.data(),
                         kCount * sizeof(std::uint32_t)) == 0,
             "U2 DStorage buffer upload must be bitwise identical to copy_from")) {
    return false;
  }
  const auto st = rt.stats();
  if (!check(st.upload_batches == 1u &&
                 st.upload_bytes == kCount * sizeof(std::uint32_t),
             "U2 upload stats recorded")) {
    return false;
  }

  // Below threshold: must use copy_from without incrementing upload_batches.
  auto buf_small = device.create_buffer<std::uint32_t>(64u);
  luisa::vector<std::uint32_t> small_src(64u, 0x12345678u);
  psycles::platform::upload_buffer_span_maybe_dstorage(
      &rt, stream, buf_small, luisa::span<const std::uint32_t>{small_src},
      psycles::platform::DStoragePathMode::Auto, 4096u);
  luisa::vector<std::uint32_t> small_got(64u, 0u);
  stream << buf_small.copy_to(luisa::span{small_got})
         << luisa::compute::synchronize();
  if (!check(std::memcmp(small_src.data(), small_got.data(),
                         small_src.size() * sizeof(std::uint32_t)) == 0,
             "below-threshold upload must be bitwise identical") ||
      !check(rt.stats().upload_batches == 1u,
             "below-threshold upload must bypass DStorage")) {
    return false;
  }
  return true;
}

bool test_d1_download_ring_equivalence(
    luisa::compute::Device &device,
    const psycles::platform::DeviceFeatureSet &features) {
  if (!features.dstorage_download || !features.dstorage_host_allocation) {
    std::cout << "[SKIP] D1 download test: backend reports no DStorage download\n";
    return true;
  }

  auto stream = device.create_stream();
  psycles::platform::DStorageRuntime rt{device, features};

  // Multi-chunk non-uniform tail (5 chunks across 2 alternating staging slots).
  constexpr std::size_t kChunkFloats = 32768u; // 128 KiB (256-byte aligned)
  constexpr std::size_t kTotalFloats = kChunkFloats * 4u + 137u;

  luisa::vector<float> expected(kTotalFloats);
  for (std::size_t i = 0u; i < kTotalFloats; ++i) {
    const float v = std::sin(static_cast<float>(i) * 0.0137f) *
                    (static_cast<float>((i % 97u) + 1u) * 0.25f);
    expected[i] = (i % 13u == 0u) ? -v : v;
  }

  // Test 1: single-chunk download_buffer_floats.
  {
    auto gpu = device.create_buffer<float>(kChunkFloats);
    stream << gpu.copy_from(luisa::span{expected.data(), kChunkFloats});
    luisa::vector<float> got(kChunkFloats, -999.0f);
    if (!check(rt.download_buffer_floats(stream, gpu.view(), kChunkFloats,
                                         luisa::span{got}),
               "D1 single-chunk download_buffer_floats must succeed")) {
      return false;
    }
    if (!check(std::memcmp(expected.data(), got.data(),
                           kChunkFloats * sizeof(float)) == 0,
               "D1 single-chunk floats must be bitwise identical")) {
      return false;
    }
  }

  // Test 2: double-buffered DStorageDownloadRing over 2 disjoint halves of one
  // staging buffer (exact pattern used in `LuisaRenderSession::write_passes`).
  {
    auto staging = device.create_buffer<float>(kChunkFloats * 2u);
    psycles::platform::DStorageDownloadRing ring{rt, kChunkFloats * sizeof(float)};
    if (!check(ring.ready(), "DStorageDownloadRing must initialize")) {
      return false;
    }
    luisa::vector<float> got(kTotalFloats, -777.0f);
    for (std::size_t offset = 0u; offset < kTotalFloats; offset += kChunkFloats) {
      const std::size_t n = std::min(kChunkFloats, kTotalFloats - offset);
      const std::size_t slot = ring.next_slot_index();
      if (!check(ring.prepare_next_slot(), "ring.prepare_next_slot")) {
        return false;
      }
      const auto slot_view = staging.view(slot * kChunkFloats, n);
      stream << slot_view.copy_from(luisa::span{expected.data() + offset, n});
      if (!check(ring.enqueue_chunk(stream, slot_view, n, got.data() + offset),
                 "ring.enqueue_chunk")) {
        return false;
      }
    }
    if (!check(ring.finish(), "ring.finish")) {
      return false;
    }
    if (!check(std::memcmp(expected.data(), got.data(),
                           kTotalFloats * sizeof(float)) == 0,
               "D1 multi-chunk ring floats must be bitwise identical")) {
      return false;
    }
    if (!check(rt.stats().download_batches >= 6u,
               "D1 download_batches recorded")) {
      return false;
    }
  }
  return true;
}

bool test_d1_download_offset_alignment_and_ring_slot_preservation(
    luisa::compute::Device &device,
    const psycles::platform::DeviceFeatureSet &features) {
  if (!features.dstorage_download || !features.dstorage_host_allocation) {
    std::cout << "[SKIP] D1 alignment test: backend reports no DStorage download\n";
    return true;
  }

  auto aligned_features = features;
  aligned_features.dstorage_download_device_offset_alignment = 256u;
  psycles::platform::DStorageRuntime aligned_rt{device, aligned_features};

  auto stream = device.create_stream();
  auto buf = device.create_buffer<float>(512u);
  luisa::vector<float> src(512u, 0.0f);
  for (std::size_t i = 0u; i < src.size(); ++i) {
    src[i] = static_cast<float>(i) + 0.5f;
  }
  stream << buf.copy_from(luisa::span{src}) << luisa::compute::synchronize();

  // offset_bytes == 4, not a multiple of the 256-byte device offset alignment.
  const auto bad_view = buf.view(1u, 16u);
  if (!check(bad_view.offset_bytes() == 4u,
             "bad_view must start at a 4-byte misaligned device offset")) {
    return false;
  }

  luisa::vector<float> dst(16u, -1.0f);
  const auto fallbacks_before = aligned_rt.stats().fallbacks;
  if (!check(!aligned_rt.download_buffer_floats(stream, bad_view, 16u,
                                                luisa::span{dst}),
             "download_buffer_floats must fail closed on misaligned device "
             "offset")) {
    return false;
  }
  if (!check(aligned_rt.stats().fallbacks > fallbacks_before,
             "misaligned download_buffer_floats must increment fallbacks")) {
    return false;
  }

  psycles::platform::DStorageDownloadRing ring{aligned_rt, 64u * sizeof(float)};
  if (!check(ring.ready(), "aligned DStorageDownloadRing must initialize")) {
    return false;
  }
  const auto slot_before = ring.next_slot_index();
  if (!check(!ring.enqueue_chunk(stream, bad_view, 16u, dst.data()),
             "ring.enqueue_chunk must fail closed on misaligned device "
             "offset")) {
    return false;
  }
  if (!check(ring.next_slot_index() == slot_before,
             "failed ring.enqueue_chunk must preserve _next_slot")) {
    return false;
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  std::string backend = "vk";
  if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
    backend = argv[1];
  }

  luisa::compute::Context ctx{argv[0]};
  auto device = ctx.create_device(backend);
  if (!device) {
    std::cerr << "[FAIL] Could not create device for backend " << backend << "\n";
    return 1;
  }

  const auto features = psycles::platform::query_device_features(device);
  std::cout << "DStorage support test on " << backend << ": "
            << "upload=" << features.dstorage_upload
            << " download=" << features.dstorage_download
            << " host_alloc=" << features.dstorage_host_allocation << "\n";

  bool ok = true;
  ok &= test_capability_gating_and_fail_closed(device);
  ok &= test_u1_file_slices_and_windows_rewrite(device, features, backend);
  ok &= test_u1_path_alias_eviction_and_bypass_cache(device, features, backend);
  ok &= test_u2_large_buffer_upload_equivalence(device, features);
  ok &= test_d1_download_ring_equivalence(device, features);
  ok &= test_d1_download_offset_alignment_and_ring_slot_preservation(device, features);

  if (!ok) {
    std::cerr << "[FAIL] test_luisa_dstorage_support failed on " << backend << "\n";
    return 1;
  }
  std::cout << "[PASS] test_luisa_dstorage_support passed on " << backend << "\n";
  return 0;
}
