#pragma once

#include "../src/luisa/film/path_kernel_film.h"
#include "../src/luisa/scheduler/scheduler_tiling.h"

#include <luisa/dsl/syntax.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace psycles::test_support {

// A deliberately coherent main + shadow pair per path. This isolates the
// production Combined sink and a terminal count. It does not model the
// reordering caused by tracing, material sorts, detached queues or OOC faults.
inline int run_film_atomic_order(luisa::compute::Context &context, std::string_view backend,
                                 int argc, char **argv) try {
  using namespace luisa::compute;
  namespace pd = ::psycles::luisa_backend::detail;
  constexpr unsigned width = 1024u, height = 429u, pixels = width * height, pairs = 8u;
  constexpr unsigned first_sample = 17u;
  unsigned edge = 128u;
  if (backend != "vk" || argc > 4) {
    throw std::runtime_error{"usage: psycles_luisa_cycles_film_routing_tests vk --atomic-order [tile_edge]"};
  }
  if (argc == 4) {
    const std::string_view arg{argv[3]};
    const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), edge);
    if (parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size() || !edge) {
      throw std::runtime_error{"tile_edge must be a positive unsigned integer"};
    }
  }
  auto device = context.create_device("vk");
  auto stream = device.create_stream();
  auto combined = device.create_buffer<luisa::float4>(pixels);
  auto counts = device.create_buffer<unsigned>(pixels);
  std::vector<luisa::float4> result(pixels);
  std::vector<unsigned> sample_counts(pixels);
  std::vector<pd::WavefrontScreenTile> tiles;
  pd::for_each_wavefront_screen_tile(width, height, edge,
      [&](pd::WavefrontScreenTile tile) { tiles.push_back(tile); });
  Kernel1D<> clear = [&] {
    const auto pixel = dispatch_x();
    combined->write(pixel, make_float4(0.0f));
    counts->write(pixel, 0u);
  };
  const auto zero = device.compile(clear);
  const auto make_film_shader = [&](bool spp_inner) {
    Kernel1D<Buffer<luisa::float4>, unsigned, unsigned, unsigned, unsigned, unsigned> kernel =
        [&](BufferFloat4 film, UInt x0, UInt y0, UInt w, UInt h, UInt spp) {
      set_block_size(64u);
      const UInt tile_pixels = w * h;
      const UInt linear = dispatch_x();
      $if(linear < tile_pixels * spp) {
        const auto [local, sub] = pd::decode_wavefront_tile_work<UInt>(
            linear, tile_pixels, spp, spp_inner);
        const auto ly = local / w;
        const auto lx = local - ly * w;
        const auto x = ite(((y0 / edge) & 1u) != 0u, w - 1u - lx, lx);
        const UInt pixel = (y0 + ly) * width + x0 + x;
        const Float value = cast<float>(1u + ((pixel ^ (first_sample + sub)) & 3u));
        // Both staged main and visible detached shadow paths use this sink.
        pd::atomic_accumulate_radiance(film, film, pixel, 0u, false, 0u, 0u, 0u,
                                      make_float3(value, 2.0f * value, 3.0f * value));
        pd::atomic_accumulate_radiance(film, film, pixel, 0u, false, 0u, 0u, 0u,
                                      make_float3(4.0f * value, value, 4.0f * value));
        counts->atomic(pixel).fetch_add(1u);
      };
    };
    return device.compile(kernel);
  };
  const auto pixel_fast = make_film_shader(false);
  const auto spp_fast = make_film_shader(true);
  const auto timing_query = [&](const char *verb) {
    return device.impl()->query(luisa::format("vk_stream_timing_{}:{}", verb, stream.handle()));
  };
  if (timing_query("enable") != "1") { throw std::runtime_error{"Vulkan stream timing unavailable"}; }
  struct StreamTimingRef {
    const decltype(timing_query) &query;
    ~StreamTimingRef() { static_cast<void>(query("disable")); }
  } timing{timing_query};
  const auto read_timing = [&] {
    std::uint64_t ns{}, gap{}, sequence{};
    std::istringstream input{timing_query("read").c_str()};
    if (!(input >> ns >> gap >> sequence)) { throw std::runtime_error{"invalid native timing response"}; }
    return std::pair{ns, sequence};
  };
  const auto verify = [&](unsigned spp) {
    stream << combined.copy_to(result.data()) << counts.copy_to(sample_counts.data()) << synchronize();
    std::array<unsigned, 4u> expected{};
    for (unsigned s = 0u; s < spp; ++s) {
      for (unsigned p = 0u; p < expected.size(); ++p) {
        expected[p] += 1u + ((p ^ (first_sample + s)) & 3u);
      }
    }
    std::uint64_t digest = 14695981039346656037ull;
    const auto hash_word = [&](std::uint32_t word) {
      for (unsigned i = 0u; i < 4u; ++i) {
        digest ^= (word >> (i * 8u)) & 0xffu;
        digest *= 1099511628211ull;
      }
    };
    for (unsigned p = 0u; p < pixels; ++p) {
      const float a = static_cast<float>(expected[p & 3u]);
      const auto v = result[p];
      if (v.x != 5.0f * a || v.y != 3.0f * a || v.z != 7.0f * a ||
          v.w != 0.0f || sample_counts[p] != spp) {
        throw std::runtime_error{"Combined/count mismatch at pixel " + std::to_string(p)};
      }
      for (auto channel : {v.x, v.y, v.z, v.w}) {
        hash_word(std::bit_cast<std::uint32_t>(channel));
      }
      hash_word(sample_counts[p]);
    }
    return digest;
  };
  const auto measure = [&](auto &shader, unsigned spp) {
    stream << zero().dispatch(pixels) << synchronize();
    auto previous_sequence = read_timing().second;
    std::uint64_t total_ns{};
    for (const auto tile : tiles) {
      stream << shader(combined, tile.x, tile.y, tile.width, tile.height, spp)
                    .dispatch(tile.width * tile.height * spp) << synchronize();
      const auto [ns, sequence] = read_timing();
      if (sequence != previous_sequence + 1u || !ns) {
        throw std::runtime_error{"missing or ambiguous native GPU timing for tile"};
      }
      total_ns += ns;
      previous_sequence = sequence;
    }
    return std::pair{total_ns, verify(spp)};
  };
  std::cout << "FILM_ATOMIC_CONFIG={\"width\":" << width << ",\"height\":" << height
            << ",\"first_sample\":" << first_sample << ",\"edge\":" << edge
            << ",\"tiles\":" << tiles.size() << ",\"block_size\":64,\"paired_reps\":" << pairs
            << ",\"warmup_per_mode\":1,\"combined_rgb_deposits_per_path\":2,"
               "\"float_adds_per_path\":6,\"sample_count_adds_per_path\":1}\n";
  for (const unsigned spp : {1u, 2u, 4u, 32u}) {
    const auto expected_hash = measure(pixel_fast, spp).second;
    if (measure(spp_fast, spp).second != expected_hash) {
      throw std::runtime_error{"warmup film hashes differ"};
    }
    for (unsigned pair = 0u; pair < pairs; ++pair) {
      std::array<std::uint64_t, 2u> ns{};
      for (unsigned pass = 0u; pass < 2u; ++pass) {
        const auto mode = (pass + pair) & 1u;
        const auto [elapsed, hash] = measure(mode ? spp_fast : pixel_fast, spp);
        if (hash != expected_hash) { throw std::runtime_error{"paired film hash differs"}; }
        ns[mode] = elapsed;
      }
      std::cout << "FILM_ATOMIC_PAIR={\"spp\":" << spp << ",\"pair\":" << pair
                << ",\"spp_fast_first\":" << ((pair & 1u) ? "true" : "false")
                << ",\"pixel_fast_gpu_ns\":" << ns[0] << ",\"spp_fast_gpu_ns\":" << ns[1]
                << ",\"film_and_sample_count_fnv1a64\":\"" << std::hex << expected_hash
                << std::dec << "\"}\n";
    }
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "FILM_ATOMIC_ERROR " << e.what() << '\n';
  return 1;
}

} // namespace psycles::test_support
