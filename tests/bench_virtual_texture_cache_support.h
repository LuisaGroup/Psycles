/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

// WP2C benchmark driver for psycles_luisa_virtual_texture_cache_tests.
// Lives in a companion header so test_luisa_virtual_texture_cache.cpp only
// needs a two-line hook and does not grow its pre-existing size debt.

#include "psycles_kernel_bench_support.h"
#include "../src/render/schedule/memory/vt/clear_dispatch.h"
#include "../src/render/schedule/memory/vt/cache.h"

#include <luisa/coro/coro_frame_storage.h>
#include <luisa/dsl/sugar.h>
#include <luisa/dsl/syntax.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/byte_buffer.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/image.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace psycles::luisa_backend::detail::vt_cache_bench {

using namespace luisa::compute;
using psycles_bench::BenchCaseResult;
using psycles_bench::BenchOptions;

inline constexpr std::array<std::string_view, 6u> kBenchCases{
    "vt_upload_byte4", "vt_upload_float4", "vt_apply_page_table_updates",
    "vt_collect", "vt_filter_ready", "vt_clear_buffer"};

namespace {

template<typename Shader>
[[nodiscard]] uint32_t block_threads(const Shader &s) noexcept {
  const auto b = s.block_size();
  return b.x * b.y * b.z;
}

[[nodiscard]] double gbps(uint64_t bytes, double ms) noexcept {
  return ms > 0.0 ? static_cast<double>(bytes) / (ms * 1.0e6) : 0.0;
}

[[nodiscard]] double mitems(uint64_t items, double ms) noexcept {
  return ms > 0.0 ? static_cast<double>(items) / (ms * 1.0e3) : 0.0;
}

template<typename VerifyFn>
void finish_case(BenchCaseResult &r, const BenchOptions &opt, bool &all_ok,
                 VerifyFn &&verify) noexcept {
  if (opt.skip_verify) {
    r.verified = false;
    r.correctness = "PASS";
    return;
  }
  const bool ok = static_cast<bool>(verify());
  r.verified = ok;
  r.correctness = ok ? "PASS" : "FAIL";
  if (!ok) {
    all_ok = false;
    LUISA_WARNING("Benchmark verification failed for {}", r.kernel);
  }
}

// Exact production vt_upload_byte4 / vt_upload_float4 kernel body
// (src/render/schedule/memory/vt/cache.cpp) over 256x256 tiles in one slab.
BenchCaseResult bench_upload(Device &device, Stream &stream,
                             const BenchOptions &opt, bool is_float4,
                             bool &all_ok) noexcept {
  const std::string_view name =
      is_float4 ? "vt_upload_float4" : "vt_upload_byte4";
  constexpr uint32_t P = 256u;
  const uint32_t tiles =
      std::clamp(opt.scale != 0u ? opt.scale : 64u, 1u, 1024u);
  const uint32_t cols = std::min(tiles, 16u);
  const uint32_t rows = (tiles + cols - 1u) / cols;
  const uint64_t texels = static_cast<uint64_t>(tiles) * P * P;
  const uint64_t words_per_texel = is_float4 ? 4u : 1u;

  auto shader = psycles_bench::compile_bench_kernel(
      device, name,
      Kernel3D{[is_float4](ImageVar<float> atlas, BufferVar<luisa::uint> staging,
                           BufferVar<luisa::uint4> meta, UInt meta_offset,
                           UInt tile_size) noexcept {
        const auto coord = dispatch_id();
        const auto m = meta.read(meta_offset + coord.z);
        const auto texel_idx =
            (m.x * tile_size + coord.y) * tile_size + coord.x;
        if (!is_float4) {
          const auto packed = staging.read(texel_idx);
          constexpr float inv255 = 1.0f / 255.0f;
          const auto rgba = make_float4(
              cast<float>(packed & 0xffu) * inv255,
              cast<float>((packed >> 8u) & 0xffu) * inv255,
              cast<float>((packed >> 16u) & 0xffu) * inv255,
              cast<float>((packed >> 24u) & 0xffu) * inv255);
          atlas.write(make_uint2(m.y + coord.x, m.z + coord.y), rgba);
        } else {
          const auto word_base = texel_idx * 4u;
          const auto rgba = make_float4(
              staging.read(word_base + 0u).as<float>(),
              staging.read(word_base + 1u).as<float>(),
              staging.read(word_base + 2u).as<float>(),
              staging.read(word_base + 3u).as<float>());
          atlas.write(make_uint2(m.y + coord.x, m.z + coord.y), rgba);
        }
      }});

  auto atlas = device.create_image<float>(
      is_float4 ? PixelStorage::FLOAT4 : PixelStorage::BYTE4, cols * P, rows * P);
  auto staging = device.create_buffer<luisa::uint>(texels * words_per_texel);
  auto meta = device.create_buffer<luisa::uint4>(tiles);

  std::vector<luisa::uint> host_in(texels * words_per_texel);
  for (uint64_t i = 0u; i < texels; ++i) {
    if (!is_float4) {
      host_in[i] = (static_cast<luisa::uint>(i) * 2654435761u) ^ (i >> 5u);
    } else {
      // Exact binary fractions in [-8, 8) round-trip bitwise through FLOAT4.
      for (uint32_t c = 0u; c < 4u; ++c) {
        const auto v = static_cast<float>(
                           static_cast<int>((i * 4u + c) % 4096u) - 2048) *
                       0.00390625f;
        host_in[i * 4u + c] = std::bit_cast<luisa::uint>(v);
      }
    }
  }
  std::vector<luisa::uint4> host_meta(tiles);
  for (uint32_t t = 0u; t < tiles; ++t) {
    host_meta[t] = luisa::make_uint4(t, (t % cols) * P, (t / cols) * P, 0u);
  }
  stream << staging.copy_from(luisa::span{host_in})
         << meta.copy_from(luisa::span{host_meta}) << synchronize();

  auto dispatch_once = [&]() noexcept {
    stream << shader(atlas, staging, meta, 0u, P).dispatch(P, P, tiles);
  };
  BenchCaseResult r;
  r.kernel = std::string{name};
  r.shape = std::to_string(tiles) + "x256x256";
  r.block_size = block_threads(shader);
  r.dispatch_size = luisa::make_uint3(P, P, tiles);
  r.timing = psycles_bench::measure_gpu_kernel(stream, opt, dispatch_once);
  psycles_bench::run_profile_scope(device, stream, opt, name, dispatch_once);
  r.throughput =
      gbps(texels * words_per_texel * 2u * sizeof(luisa::uint), r.timing.median_ms);
  r.unit = "GB/s";
  r.cost_model_path = psycles_bench::bench_cost_model_path(device, name);

  finish_case(r, opt, all_ok, [&]() noexcept {
    auto readback = device.compile<1>(
        [P, cols, is_float4](ImageVar<float> img, BufferVar<luisa::uint> dst,
                             UInt count) noexcept {
          const auto i = dispatch_x();
          $if(i >= count) { $return(); };
          const auto t = i / (P * P);
          const auto local = i - t * (P * P);
          const auto y = local / P;
          const auto x = local - y * P;
          const auto rgba =
              img.read(make_uint2((t % cols) * P + x, (t / cols) * P + y));
          if (is_float4) {
            dst.write(i * 4u + 0u, rgba.x.as<luisa::uint>());
            dst.write(i * 4u + 1u, rgba.y.as<luisa::uint>());
            dst.write(i * 4u + 2u, rgba.z.as<luisa::uint>());
            dst.write(i * 4u + 3u, rgba.w.as<luisa::uint>());
          } else {
            const auto rr =
                cast<luisa::uint>(clamp(rgba.x, 0.0f, 1.0f) * 255.0f + 0.5f);
            const auto gg =
                cast<luisa::uint>(clamp(rgba.y, 0.0f, 1.0f) * 255.0f + 0.5f);
            const auto bb =
                cast<luisa::uint>(clamp(rgba.z, 0.0f, 1.0f) * 255.0f + 0.5f);
            const auto aa =
                cast<luisa::uint>(clamp(rgba.w, 0.0f, 1.0f) * 255.0f + 0.5f);
            dst.write(i, rr | (gg << 8u) | (bb << 16u) | (aa << 24u));
          }
        });
    auto out_buf = device.create_buffer<luisa::uint>(host_in.size());
    std::vector<luisa::uint> host_out(host_in.size(), 0u);
    const auto texels_u32 = static_cast<luisa::uint>(texels);
    stream << readback(atlas, out_buf, texels_u32).dispatch(texels_u32)
           << out_buf.copy_to(luisa::span{host_out}) << synchronize();
    return std::memcmp(host_in.data(), host_out.data(),
                       host_in.size() * sizeof(luisa::uint)) == 0;
  });
  return r;
}

BenchCaseResult bench_page_table_updates(Device &device, Stream &stream,
                                         const BenchOptions &opt,
                                         bool &all_ok) noexcept {
  constexpr std::string_view name = "vt_apply_page_table_updates";
  const uint32_t count =
      std::clamp(opt.scale != 0u ? opt.scale : 65536u, 1u, 1u << 24u);
  auto shader = psycles_bench::compile_bench_kernel(
      device, name,
      Kernel1D{[](BufferVar<luisa::uint> page_table, BufferVar<luisa::uint2> updates,
                  UInt n) noexcept {
        const auto x = dispatch_x();
        $if(x < n) {
          const auto u = updates.read(x);
          page_table.write(u.x, u.y);
        };
      }});
  auto page_table = device.create_buffer<luisa::uint>(count);
  auto updates = device.create_buffer<luisa::uint2>(count);
  std::vector<luisa::uint> init(count, 0xdeadbeefu);
  std::vector<luisa::uint2> host_upd(count);
  std::vector<luisa::uint> expected(count);
  for (uint32_t i = 0u; i < count; ++i) {
    expected[i] = vt_page_resident_bit | ((i * 2654435761u) & 0x7fffffffu);
    host_upd[i] = luisa::make_uint2(i, expected[i]);
  }
  stream << page_table.copy_from(luisa::span{init})
         << updates.copy_from(luisa::span{host_upd}) << synchronize();

  auto dispatch_once = [&]() noexcept {
    stream << shader(page_table, updates, count).dispatch(count);
  };
  BenchCaseResult r;
  r.kernel = std::string{name};
  r.shape = std::to_string(count);
  r.block_size = block_threads(shader);
  r.dispatch_size = luisa::make_uint3(count, 1u, 1u);
  r.timing = psycles_bench::measure_gpu_kernel(stream, opt, dispatch_once);
  psycles_bench::run_profile_scope(device, stream, opt, name, dispatch_once);
  r.throughput = mitems(count, r.timing.median_ms);
  r.unit = "Mitems/s";
  r.cost_model_path = psycles_bench::bench_cost_model_path(device, name);

  finish_case(r, opt, all_ok, [&]() noexcept {
    std::vector<luisa::uint> got(count, 0u);
    stream << page_table.copy_to(luisa::span{got}) << synchronize();
    return got == expected;
  });
  return r;
}

// Shared 262144-frame single-field runtime-SoA coroutine fixture matching the
// production vt_collect / vt_filter_ready wavefront binding layout.
struct MissFrameFixture {
  static constexpr uint32_t total_pages = 4096u;
  // CoroFrameDesc reserves fields [0, reserved_field_count) for scheduler
  // identity/token slots; user fields such as "page_id" start at index 7,
  // matching the single-field page binding read by production vt_collect.
  static constexpr size_t page_field = CoroFrameDesc::reserved_field_count;
  uint32_t n{0u};
  std::vector<luisa::uint> host_pages;
  std::vector<luisa::uint> host_indices;
  std::vector<luisa::uint> host_pt;
  coro::CoroFrameStorageLayout layout{};
  Buffer<luisa::uint> frame_u32;
  ByteBuffer frame_bytes;
  Buffer<luisa::uint> indices;
  Buffer<luisa::uint> page_table;
  Buffer<luisa::uint> demand_hist;
  Buffer<luisa::uint> ready_flags;

  MissFrameFixture(Device &device, Stream &stream, uint32_t count)
      : n{count},
        host_pages(count),
        host_indices(count),
        host_pt(total_pages),
        frame_u32{},
        frame_bytes{},
        indices{device.create_buffer<luisa::uint>(count)},
        page_table{device.create_buffer<luisa::uint>(total_pages)},
        demand_hist{device.create_buffer<luisa::uint>(total_pages)},
        ready_flags{device.create_buffer<luisa::uint>(count)} {
    CoroFrameDesc desc;
    desc.add_field("page_id", Type::of<luisa::uint>());
    layout = coro::CoroFrameStorageLayout::make_runtime_soa(desc, n);
    std::vector<luisa::uint> host_frames(layout.size_bytes / sizeof(luisa::uint), 0u);
    const size_t base = layout.field_offsets[page_field] +
                        (layout.has_runtime_capacity()
                             ? static_cast<size_t>(n) *
                                   layout.field_capacity_strides[page_field]
                             : 0u);
    for (uint32_t i = 0u; i < n; ++i) {
      // Bijection on [0, n) so every frame slot is visited exactly once.
      const uint32_t idx = ((i & 1u) == 0u) ? (i >> 1u) : (n - 1u - (i >> 1u));
      const uint32_t pid = idx % (total_pages + 16u);
      host_indices[i] = idx;
      host_pages[idx] = pid;
      host_frames[(base + static_cast<size_t>(idx) *
                                    layout.field_strides[page_field]) /
                  sizeof(luisa::uint)] = pid;
    }
    for (uint32_t p = 0u; p < total_pages; ++p) {
      host_pt[p] = ((p & 1u) == 0u) ? (vt_page_resident_bit | (p >> 1u))
                                    : (p & 0x7fffffffu);
    }
    frame_u32 = device.create_buffer<luisa::uint>(host_frames.size());
    frame_bytes = device.create_byte_buffer(layout.size_bytes);
    stream << frame_u32.copy_from(luisa::span{host_frames})
           << frame_bytes.copy_from(frame_u32)
           << indices.copy_from(luisa::span{host_indices})
           << page_table.copy_from(luisa::span{host_pt}) << synchronize();
  }
};

BenchCaseResult bench_collect_or_filter(Device &device, Stream &stream,
                                        const BenchOptions &opt, bool is_filter,
                                        bool &all_ok) noexcept {
  const std::string_view name = is_filter ? "vt_filter_ready" : "vt_collect";
  const uint32_t n = std::clamp(opt.scale != 0u ? opt.scale : 262144u, 1u, 1u << 24u);
  MissFrameFixture fx{device, stream, n};
  constexpr uint32_t total_pages = MissFrameFixture::total_pages;

  auto collect_shader = psycles_bench::compile_bench_kernel(
      device, name,
      Kernel1D{[total_pages, layout = fx.layout](
                   ByteBufferVar storage, BufferUInt indices, BufferUInt demand_hist,
                   UInt capacity, UInt count) noexcept {
        const auto x = dispatch_x();
        $if(x >= count) { $return(); };
        const auto idx = indices.read(x);
        const auto page_id = coro::coro_frame_read_field<luisa::uint>(
            storage, idx, capacity, layout, true, MissFrameFixture::page_field);
        $if(page_id < total_pages) {
          demand_hist.atomic(page_id).fetch_add(1u);
        };
      }});
  auto filter_shader = psycles_bench::compile_bench_kernel(
      device, name,
      Kernel1D{[total_pages, layout = fx.layout](
                   ByteBufferVar storage, BufferUInt indices, BufferUInt page_table,
                   BufferUInt ready_flags, UInt capacity, UInt count) noexcept {
        const auto x = dispatch_x();
        $if(x >= count) { $return(); };
        const auto idx = indices.read(x);
        const auto page_id = coro::coro_frame_read_field<luisa::uint>(
            storage, idx, capacity, layout, true, MissFrameFixture::page_field);
        UInt ready = def(1u);
        $if(page_id < total_pages) {
          ready = select(
              0u, 1u, (page_table.read(page_id) & vt_page_resident_bit) != 0u);
        };
        ready_flags.write(x, ready);
      }});

  auto dispatch_once = [&]() noexcept {
    if (is_filter) {
      stream << filter_shader(fx.frame_bytes, fx.indices, fx.page_table,
                              fx.ready_flags, n, n)
                    .dispatch(n);
    } else {
      stream << collect_shader(fx.frame_bytes, fx.indices, fx.demand_hist, n, n)
                    .dispatch(n);
    }
  };
  BenchCaseResult r;
  r.kernel = std::string{name};
  r.shape = std::to_string(n);
  r.block_size = is_filter ? block_threads(filter_shader)
                           : block_threads(collect_shader);
  r.dispatch_size = luisa::make_uint3(n, 1u, 1u);
  r.timing = psycles_bench::measure_gpu_kernel(stream, opt, dispatch_once);
  psycles_bench::run_profile_scope(device, stream, opt, name, dispatch_once);
  r.throughput = mitems(n, r.timing.median_ms);
  r.unit = "Mitems/s";
  r.cost_model_path = psycles_bench::bench_cost_model_path(device, name);

  finish_case(r, opt, all_ok, [&]() noexcept {
    if (!is_filter) {
      std::vector<luisa::uint> expected(total_pages, 0u);
      for (uint32_t i = 0u; i < n; ++i) {
        const auto pid = fx.host_pages[fx.host_indices[i]];
        if (pid < total_pages) { ++expected[pid]; }
      }
      std::vector<luisa::uint> zero(total_pages, 0u), got(total_pages, 0u);
      stream << fx.demand_hist.copy_from(luisa::span{zero})
             << collect_shader(fx.frame_bytes, fx.indices, fx.demand_hist, n, n)
                    .dispatch(n)
             << fx.demand_hist.copy_to(luisa::span{got}) << synchronize();
      return got == expected;
    }
    std::vector<luisa::uint> expected(n, 0u), got(n, 0u);
    for (uint32_t i = 0u; i < n; ++i) {
      const auto pid = fx.host_pages[fx.host_indices[i]];
      expected[i] = (pid < total_pages &&
                     (fx.host_pt[pid] & vt_page_resident_bit) == 0u)
                        ? 0u
                        : 1u;
    }
    stream << fx.ready_flags.copy_to(luisa::span{got}) << synchronize();
    return got == expected;
  });
  return r;
}

BenchCaseResult bench_clear_buffer(Device &device, Stream &stream,
                                   const BenchOptions &opt, bool &all_ok) noexcept {
  constexpr std::string_view name = "vt_clear_buffer";
  const uint32_t count =
      std::clamp(opt.scale != 0u ? opt.scale : 1048576u, 1u, 1u << 26u);
  auto shader = vt_clear::compile(device, name);
  constexpr uint32_t sentinel = 0xfefefefeu;
  auto buffer = device.create_buffer<luisa::uint>(static_cast<size_t>(count) + 1027u);
  std::vector<luisa::uint> init(static_cast<size_t>(count) + 1027u, sentinel);
  stream << buffer.copy_from(luisa::span{init}) << synchronize();

  auto dispatch_once = [&]() noexcept {
    stream << vt_clear::dispatch(shader, buffer, count);
  };
  BenchCaseResult r;
  r.kernel = std::string{name};
  r.shape = std::to_string(count);
  r.block_size = block_threads(shader);
  r.dispatch_size = luisa::make_uint3(
      std::min(count, vt_clear::clear_block_size * vt_clear::clear_max_groups), 1u, 1u);
  r.timing = psycles_bench::measure_gpu_kernel(stream, opt, dispatch_once);
  psycles_bench::run_profile_scope(device, stream, opt, name, dispatch_once);
  r.throughput = gbps(static_cast<uint64_t>(count) * sizeof(luisa::uint),
                      r.timing.median_ms);
  r.unit = "GB/s";
  r.cost_model_path = psycles_bench::bench_cost_model_path(device, name);

  finish_case(r, opt, all_ok, [&]() noexcept {
    std::vector<luisa::uint> got(init.size(), 0u);
    stream << buffer.copy_to(luisa::span{got}) << synchronize();
    for (size_t i = 0u; i < got.size(); ++i) {
      if (got[i] != (i < count ? 0u : sentinel)) { return false; }
    }
    return true;
  });
  return r;
}

} // namespace

// Returns -1 when neither --benchmark nor --list was requested so main() runs
// the original correctness tests untouched.
[[nodiscard]] inline int run_if_requested(int argc, char **argv) noexcept {
  const auto bench_opt = psycles_bench::parse_bench_options(argc, argv);
  if (!bench_opt.enabled && !bench_opt.list_only) { return -1; }
  if (bench_opt.list_only) {
    for (const auto name : kBenchCases) { std::cout << name << '\n'; }
    return 0;
  }

  const std::string_view backend{argc > 1 ? argv[1] : "fallback"};
  Context context{argv[0]};
  // Volk uses process-global dispatch tables: enumerate device names before
  // creating a live Vulkan device.
  const auto names = context.backend_device_names(backend);
  const std::string device_name =
      names.empty() ? "unknown" : std::string{names.front()};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();

  std::vector<BenchCaseResult> results;
  bool all_ok = true;
  for (const auto name : kBenchCases) {
    if (!psycles_bench::bench_kernel_selected(bench_opt, name)) { continue; }
    if (name == "vt_upload_byte4") {
      results.push_back(bench_upload(device, stream, bench_opt, false, all_ok));
    } else if (name == "vt_upload_float4") {
      results.push_back(bench_upload(device, stream, bench_opt, true, all_ok));
    } else if (name == "vt_apply_page_table_updates") {
      results.push_back(bench_page_table_updates(device, stream, bench_opt, all_ok));
    } else if (name == "vt_collect") {
      results.push_back(bench_collect_or_filter(device, stream, bench_opt, false, all_ok));
    } else if (name == "vt_filter_ready") {
      results.push_back(bench_collect_or_filter(device, stream, bench_opt, true, all_ok));
    } else if (name == "vt_clear_buffer") {
      results.push_back(bench_clear_buffer(device, stream, bench_opt, all_ok));
    }
  }

  psycles_bench::print_bench_summary(results);
  if (!bench_opt.json_path.empty() &&
      !psycles_bench::write_bench_json(
          bench_opt.json_path, device.backend_name(), device_name,
          "psycles_luisa_virtual_texture_cache_tests", results)) {
    std::cerr << "Failed to write benchmark JSON: " << bench_opt.json_path << '\n';
    all_ok = false;
  }
  return all_ok ? 0 : 1;
}

} // namespace psycles::luisa_backend::detail::vt_cache_bench
