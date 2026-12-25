#include "../src/render/integrators/transport/volume/guiding_filter.h"
#include "psycles_kernel_bench_support.h"

#include <psycles/render/integrators/transport/volume/guiding.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

using namespace luisa::compute;
namespace guiding =
    psycles::render::volume::guiding;
using psycles::render::detail::
    VolumeGuidingFilter;

[[nodiscard]] bool same_float(
    float actual, float expected) noexcept {
    return std::bit_cast<std::uint32_t>(actual) ==
           std::bit_cast<std::uint32_t>(expected);
}

[[nodiscard]] bool same_float3(
    luisa::float4 actual,
    luisa::float3 expected) noexcept {
    return same_float(actual.x, expected.x) &&
           same_float(actual.y, expected.y) &&
           same_float(actual.z, expected.z);
}

void fail(std::string_view backend,
          std::string_view stage,
          std::size_t index,
          std::uint32_t actual,
          std::uint32_t expected) {
    std::cerr << "Cycles VSPG " << stage
              << " oracle failed on " << backend
              << " at record " << index
              << ": got 0x" << std::hex << actual
              << ", expected 0x" << expected
              << std::dec << '\n';
    std::exit(EXIT_FAILURE);
}

inline constexpr std::array bench_gaussian{
    0.0012273699895602f, 0.0084674212370284f, 0.0379843612914121f,
    0.1108921888487800f, 0.2108379677336155f, 0.2611813817992076f,
    0.2108379677336155f, 0.1108921888487800f, 0.0379843612914121f,
    0.0084674212370284f, 0.0012273699895602f};

inline constexpr std::uint32_t bench_block_x = 32u;
inline constexpr std::uint32_t bench_block_y = 4u;
inline constexpr std::uint32_t bench_x_tile_width =
    bench_block_x + 2u * guiding::filter_radius;
inline constexpr std::uint32_t bench_y_block_x = 32u;
inline constexpr std::uint32_t bench_y_block_y = 8u;
inline constexpr std::uint32_t bench_y_output_rows = 2u * bench_y_block_y;
inline constexpr std::uint32_t bench_y_tile_height =
    bench_y_output_rows + 2u * guiding::filter_radius;
inline constexpr std::uint32_t bench_y_block_threads =
    bench_y_block_x * bench_y_block_y;
inline constexpr std::uint32_t bench_y_tile_texels =
    bench_y_block_x * bench_y_tile_height;
static_assert((bench_y_block_x & (bench_y_block_x - 1u)) == 0u);
// The flat staging path recovers the tile row with a shift by 5.
static_assert(bench_y_block_x == 32u);
static_assert(bench_y_tile_texels > 3u * bench_y_block_threads);
static_assert(bench_y_tile_texels <= 4u * bench_y_block_threads);

[[nodiscard]] Float3 decode_rgbe_fast(Expr<luisa::uint> rgbe) noexcept {
    const auto scale = as<Float>((((rgbe >> 24u) & 0x1fu) + 104u) << 23u);
    const auto mag = make_float3(
        cast<float>(rgbe & 0xffu),
        cast<float>((rgbe >> 8u) & 0xffu),
        cast<float>((rgbe >> 16u) & 0xffu)) *
        scale;
    auto bits = as<UInt3>(mag);
    bits.x |= (rgbe & 0x80000000u);
    bits.y |= (rgbe & 0x40000000u) << 1u;
    bits.z |= (rgbe & 0x20000000u) << 2u;
    return as<Float3>(bits);
}

// Standalone pass kernels matching src/render/integrators/transport/volume/guiding_filter.cpp.
// VolumeGuidingFilter::dispatch() submits X+Y together without exposing
// individual pass handles, so per-pass GPU timings use identical standalone
// kernels while VolumeGuidingFilter itself emits the canonical cost models.
[[nodiscard]] Kernel2D<Buffer<luisa::float4>,
                       Buffer<luisa::uint>,
                       Buffer<luisa::uint>,
                       std::uint32_t>
make_bench_filter_x() {
    auto kernel = Kernel2D{[](BufferFloat4 raw,
                              BufferUInt sample_count,
                              BufferUInt intermediate,
                              UInt width) noexcept {
        set_block_size(bench_block_x, bench_block_y, 1u);
        // Channel-planar Shared<float> tiles: lane local_x reads
        // shared_row + local_x + tap with +1 float stride, so consecutive
        // lanes hit distinct banks (zero bank conflicts on every tap). A
        // float4 tile is 16-byte strided (4-way bank-conflicted) and larger:
        // 7 * 42 * 4 * 4 B = 4.59 KiB vs 5.25 KiB.
        constexpr auto bench_x_tile_texels =
            bench_x_tile_width * bench_block_y;
        Shared<float> tile_sx{bench_x_tile_texels};
        Shared<float> tile_sy{bench_x_tile_texels};
        Shared<float> tile_sz{bench_x_tile_texels};
        Shared<float> tile_inv_c{bench_x_tile_texels};
        Shared<float> tile_tx{bench_x_tile_texels};
        Shared<float> tile_ty{bench_x_tile_texels};
        Shared<float> tile_tz{bench_x_tile_texels};

        const auto total_pixels = sample_count.size();
        const auto local_x = thread_x();
        const auto local_y = thread_y();
        const auto base_x = cast<int>(block_x() * bench_block_x) -
                            static_cast<int>(guiding::filter_radius);
        const auto base_y = cast<int>(block_y() * bench_block_y) +
                            cast<int>(local_y);

        const auto stage_texel = [&](Int global_x,
                                     Int global_y,
                                     UInt shared_index) noexcept {
            const auto pixel =
                cast<uint>(luisa::compute::max(global_y, 0)) * width +
                cast<uint>(luisa::compute::max(global_x, 0));
            const Bool inside =
                (global_x >= 0) & (global_x < cast<int>(width)) &
                (global_y >= 0) & (pixel < total_pixels);
            $if(inside) {
                const auto count = sample_count.read(pixel);
                // Hoist 1/count to once per staged texel. Keeping the raw
                // reciprocal preserves the original count==0 -> +inf result.
                const auto inv_count = 1.0f / cast<float>(count);
                const auto raw_base = pixel * guiding::raw_pixel_stride;
                const auto scatter_raw =
                    raw.read(raw_base + guiding::raw_scatter_slot);
                tile_sx.write(shared_index, scatter_raw.x);
                tile_sy.write(shared_index, scatter_raw.y);
                tile_sz.write(shared_index, scatter_raw.z);
                tile_inv_c.write(shared_index, inv_count);
                const auto transmit_raw =
                    raw.read(raw_base + guiding::raw_transmit_slot);
                tile_tx.write(shared_index, transmit_raw.x);
                tile_ty.write(shared_index, transmit_raw.y);
                tile_tz.write(shared_index, transmit_raw.z);
            } $else {
                // Zero-padding matches skipped out-of-bounds taps without
                // introducing 0 * inf NaNs when a neighbor has count == 0.
                tile_sx.write(shared_index, 0.0f);
                tile_sy.write(shared_index, 0.0f);
                tile_sz.write(shared_index, 0.0f);
                tile_inv_c.write(shared_index, 0.0f);
                tile_tx.write(shared_index, 0.0f);
                tile_ty.write(shared_index, 0.0f);
                tile_tz.write(shared_index, 0.0f);
            };
        };

        // One warp per row: lanes 0..31 load columns [0, 32) and lanes 0..9
        // load the remaining 10 columns. No integer div/mod is needed.
        const auto shared_row = local_y * bench_x_tile_width;
        stage_texel(base_x + cast<int>(local_x),
                    base_y,
                    shared_row + local_x);
        $if(local_x < 2u * guiding::filter_radius) {
            stage_texel(base_x + cast<int>(local_x + bench_block_x),
                        base_y,
                        shared_row + local_x + bench_block_x);
        };
        sync_block();

        const auto x = block_x() * bench_block_x + local_x;
        const auto y = block_y() * bench_block_y + local_y;
        const auto pixel = y * width + x;
        $if((x < width) & (pixel < total_pixels)) {
            Float3 scatter = make_float3(0.0f);
            Float3 transmit = make_float3(0.0f);
            const auto shared_base = shared_row + local_x;
            for (auto tap = 0u; tap < guiding::filter_width; ++tap) {
                const auto index = shared_base + tap;
                const auto weight =
                    bench_gaussian[tap] * tile_inv_c.read(index);
                scatter += make_float3(tile_sx.read(index),
                                       tile_sy.read(index),
                                       tile_sz.read(index)) *
                           weight;
                transmit += make_float3(tile_tx.read(index),
                                        tile_ty.read(index),
                                        tile_tz.read(index)) *
                            weight;
            }
            const auto output_base = pixel * guiding::denoised_pixel_stride;
            intermediate.write(output_base + guiding::denoised_scatter_slot,
                               guiding::encode_rgbe(scatter));
            intermediate.write(output_base + guiding::denoised_transmit_slot,
                               guiding::encode_rgbe(transmit));
        };
    }};
#if defined(PSYCLES_COST_MODEL_ENABLE)
    kernel.function()->set_name("volume_guiding_filter_x");
#endif
    return kernel;
}

[[nodiscard]] Kernel2D<Buffer<luisa::uint>,
                       Buffer<luisa::uint>,
                       std::uint32_t,
                       std::uint32_t>
make_bench_filter_y() {
    auto kernel = Kernel2D{[](BufferUInt intermediate,
                              BufferUInt denoised,
                              UInt width,
                              UInt height) noexcept {
        set_block_size(bench_y_block_x, bench_y_block_y, 1u);
        // Decode each staged texel once instead of 22 RGBE decodes per pixel.
        // Six channel-planar Shared<float> arrays: 6 * 576 * 4 B = 13.5 KiB
        // guaranteed on DXIL and SPIR-V (a float3 tile is 16-byte strided,
        // i.e. 18 KiB, and 4-way bank-conflicted). Consecutive lanes touch
        // consecutive words, so every tap is bank-conflict-free.
        Shared<float> tile_sx{bench_y_tile_texels};
        Shared<float> tile_sy{bench_y_tile_texels};
        Shared<float> tile_sz{bench_y_tile_texels};
        Shared<float> tile_tx{bench_y_tile_texels};
        Shared<float> tile_ty{bench_y_tile_texels};
        Shared<float> tile_tz{bench_y_tile_texels};

        const auto local_x = thread_x();
        const auto local_y = thread_y();
        const auto x = block_x() * bench_y_block_x + local_x;
                const auto base_y = cast<int>(block_y() * bench_y_output_rows) -
                            static_cast<int>(guiding::filter_radius);

        // Flat 1D staging: 576 texels / 256 threads = two full batches plus a
        // 64-texel tail (rows 16..17) handled uniformly by warps 0 and 1.
        // Consecutive lanes always read consecutive pixels (128 B per warp).
        const auto stage_texel = [&](UInt shared_index) noexcept {
            const auto global_y =
                base_y + cast<int>(shared_index >> 5u);
            $if((x < width) & (global_y >= 0) &
                (global_y < cast<int>(height))) {
                const auto input_base =
                    (cast<uint>(global_y) * width + x) *
                    guiding::denoised_pixel_stride;
                const auto scatter = decode_rgbe_fast(intermediate.read(
                    input_base + guiding::denoised_scatter_slot));
                tile_sx.write(shared_index, scatter.x);
                tile_sy.write(shared_index, scatter.y);
                tile_sz.write(shared_index, scatter.z);
                const auto transmit = decode_rgbe_fast(intermediate.read(
                    input_base + guiding::denoised_transmit_slot));
                tile_tx.write(shared_index, transmit.x);
                tile_ty.write(shared_index, transmit.y);
                tile_tz.write(shared_index, transmit.z);
            } $else {
                tile_sx.write(shared_index, 0.0f);
                tile_sy.write(shared_index, 0.0f);
                tile_sz.write(shared_index, 0.0f);
                tile_tx.write(shared_index, 0.0f);
                tile_ty.write(shared_index, 0.0f);
                tile_tz.write(shared_index, 0.0f);
            };
        };

                const auto tid = local_y * bench_y_block_x + local_x;
        stage_texel(tid);
        stage_texel(tid + bench_y_block_threads);
        stage_texel(tid + 2u * bench_y_block_threads);
        $if(tid < bench_y_tile_texels - 3u * bench_y_block_threads) {
            stage_texel(tid + 3u * bench_y_block_threads);
        };
        sync_block();

        const auto y0 = block_y() * bench_y_output_rows + 2u * local_y;
        const auto y1 = y0 + 1u;
        const auto shared_base = (2u * local_y) * bench_y_block_x + local_x;
        Float3 scatter0 = make_float3(0.0f);
        Float3 transmit0 = make_float3(0.0f);
        Float3 scatter1 = make_float3(0.0f);
        Float3 transmit1 = make_float3(0.0f);
        for (auto tap = 0u; tap < guiding::filter_width + 1u; ++tap) {
            const auto index = shared_base + tap * bench_y_block_x;
            const auto s = make_float3(tile_sx.read(index),
                                       tile_sy.read(index),
                                       tile_sz.read(index));
            const auto t = make_float3(tile_tx.read(index),
                                       tile_ty.read(index),
                                       tile_tz.read(index));
            if (tap < guiding::filter_width) {
                const auto weight = bench_gaussian[tap];
                scatter0 += s * weight;
                transmit0 += t * weight;
            }
            if (tap > 0u) {
                const auto weight = bench_gaussian[tap - 1u];
                scatter1 += s * weight;
                transmit1 += t * weight;
            }
        }
        auto store_row = [&](const auto &y, const auto &scatter,
                             const auto &transmit) noexcept {
            const auto output_base =
                (y * width + x) * guiding::denoised_pixel_stride;
            denoised.write(output_base + guiding::denoised_scatter_slot,
                           guiding::encode_rgbe(abs(scatter)));
            denoised.write(output_base + guiding::denoised_transmit_slot,
                           guiding::encode_rgbe(abs(transmit)));
        };
        $if((x < width) & (y0 < height)) {
            store_row(y0, scatter0, transmit0);
        };
        $if((x < width) & (y1 < height)) {
            store_row(y1, scatter1, transmit1);
        };
    }};
#if defined(PSYCLES_COST_MODEL_ENABLE)
    kernel.function()->set_name("volume_guiding_filter_y");
#endif
    return kernel;
}

[[nodiscard]] luisa::float3 decode_rgbe_host(std::uint32_t rgbe) noexcept {
    if (rgbe == 0u) { return {0.0f, 0.0f, 0.0f}; }
    const auto exponent = static_cast<int>((rgbe >> 24u) & 0x1fu) - 23;
    const float scale = std::ldexp(1.0f, exponent);
    auto channel = [&](std::uint32_t bits, std::uint32_t sign_mask) noexcept {
        const float magnitude = static_cast<float>((rgbe >> bits) & 0xffu) * scale;
        return ((rgbe >> 24u) & sign_mask) != 0u ? -magnitude : magnitude;
    };
    return {channel(0u, 0x80u), channel(8u, 0x40u), channel(16u, 0x20u)};
}

[[nodiscard]] std::uint32_t encode_rgbe_host(luisa::float3 rgb) noexcept {
    constexpr int exponent_bias = 15;
    constexpr int mantissa_bits = 8;
    const auto absolute = luisa::make_float3(std::abs(rgb.x), std::abs(rgb.y), std::abs(rgb.z));
    const float maximum_component =
        std::min(std::max({absolute.x, absolute.y, absolute.z}), 65280.0f);
    if (!(maximum_component >= 0x1p-24f)) { return 0u; }
    int exponent =
        std::max(-exponent_bias - 1,
                 static_cast<int>((std::bit_cast<std::uint32_t>(maximum_component) >> 23u) & 0xffu) - 127) + 1;
    float scale = std::ldexp(1.0f, mantissa_bits - exponent);
    if (static_cast<int>(std::nearbyint(maximum_component * scale)) == (1 << mantissa_bits)) {
        ++exponent;
        scale *= 0.5f;
    }
    const auto sign_of = [](float v) noexcept -> std::uint32_t {
        return (std::bit_cast<std::uint32_t>(v) >> 31u) & 1u;
    };
    const auto sign_bits = (sign_of(rgb.x) << 7u) | (sign_of(rgb.y) << 6u) | (sign_of(rgb.z) << 5u);
    const auto quantize = [&](float v) noexcept -> std::uint32_t {
        return static_cast<std::uint32_t>(std::min(std::nearbyint(v * scale), 255.0f));
    };
    const auto exponent_byte = (static_cast<std::uint32_t>(exponent + exponent_bias) & 0x1fu) | sign_bits;
    return quantize(absolute.x) | (quantize(absolute.y) << 8u) |
           (quantize(absolute.z) << 16u) | (exponent_byte << 24u);
}

[[nodiscard]] bool close_rgb(luisa::float3 actual, luisa::float3 expected) noexcept {
    auto close1 = [](float a, float e) noexcept {
        return std::isfinite(a) && std::abs(a - e) <= 2.0e-4f + 2.0e-3f * std::abs(e);
    };
    return close1(actual.x, expected.x) && close1(actual.y, expected.y) && close1(actual.z, expected.z);
}

[[nodiscard]] bool verify_filtered_output(
    const luisa::vector<luisa::uint> &words,
    const luisa::vector<luisa::float4> &raw,
    const luisa::vector<luisa::uint> &counts,
    std::uint32_t width,
    std::uint32_t height,
    bool separable_y) noexcept {
    if (words.size() != static_cast<std::size_t>(width) * height * guiding::denoised_pixel_stride) {
        return false;
    }
    double energy = 0.0;
    for (const auto word : words) {
        if (separable_y && (word & 0xe0000000u) != 0u) { return false; }
        const auto rgb = decode_rgbe_host(word);
        if (!std::isfinite(rgb.x) || !std::isfinite(rgb.y) || !std::isfinite(rgb.z)) { return false; }
        energy += static_cast<double>(rgb.x) + rgb.y + rgb.z;
    }
    if (!(energy > 0.0) || !std::isfinite(energy)) { return false; }

    // Check separable two-pass RGBE host-oracle parity at sample pixels.
    const std::array<std::uint32_t, 4u> xs{0u, width / 3u, width * 2u / 3u, width - 1u};
    const std::array<std::uint32_t, 4u> ys{0u, height / 3u, height * 2u / 3u, height - 1u};
    for (const auto y : ys) {
        for (const auto x : xs) {
            for (auto slot = 0u; slot < 2u; ++slot) {
                luisa::float3 accum{0.0f, 0.0f, 0.0f};
                if (!separable_y) {
                    for (auto tx = 0u; tx < guiding::filter_width; ++tx) {
                        const int nx = static_cast<int>(x) + static_cast<int>(tx) - static_cast<int>(guiding::filter_radius);
                        if (nx < 0 || nx >= static_cast<int>(width)) { continue; }
                        const auto n = static_cast<std::size_t>(y) * width + static_cast<std::size_t>(nx);
                        const auto base = n * guiding::raw_pixel_stride +
                                          (slot == 0u ? guiding::raw_scatter_slot : guiding::raw_transmit_slot);
                        const float w = bench_gaussian[tx] / static_cast<float>(counts[n]);
                        const auto &v = raw[base];
                        accum.x += v.x * w;
                        accum.y += v.y * w;
                        accum.z += v.z * w;
                    }
                } else {
                    for (auto ty = 0u; ty < guiding::filter_width; ++ty) {
                        const int ny = static_cast<int>(y) + static_cast<int>(ty) - static_cast<int>(guiding::filter_radius);
                        if (ny < 0 || ny >= static_cast<int>(height)) { continue; }
                        luisa::float3 row_accum{0.0f, 0.0f, 0.0f};
                        for (auto tx = 0u; tx < guiding::filter_width; ++tx) {
                            const int nx = static_cast<int>(x) + static_cast<int>(tx) - static_cast<int>(guiding::filter_radius);
                            if (nx < 0 || nx >= static_cast<int>(width)) { continue; }
                            const auto n = static_cast<std::size_t>(ny) * width + static_cast<std::size_t>(nx);
                            const auto base = n * guiding::raw_pixel_stride +
                                              (slot == 0u ? guiding::raw_scatter_slot : guiding::raw_transmit_slot);
                            const float w = bench_gaussian[tx] / static_cast<float>(counts[n]);
                            const auto &v = raw[base];
                            row_accum.x += v.x * w;
                            row_accum.y += v.y * w;
                            row_accum.z += v.z * w;
                        }
                        const auto quantized_row = decode_rgbe_host(encode_rgbe_host(row_accum));
                        accum.x += quantized_row.x * bench_gaussian[ty];
                        accum.y += quantized_row.y * bench_gaussian[ty];
                        accum.z += quantized_row.z * bench_gaussian[ty];
                    }
                    accum = {std::abs(accum.x), std::abs(accum.y), std::abs(accum.z)};
                }
                const auto expected = decode_rgbe_host(encode_rgbe_host(accum));
                const auto index = (static_cast<std::size_t>(y) * width + x) * guiding::denoised_pixel_stride + slot;
                if (!close_rgb(decode_rgbe_host(words[index]), expected)) { return false; }
            }
        }
    }
    return true;
}

[[nodiscard]] int run_volume_guiding_benchmark(
    Device &device,
    Stream &stream,
    std::string_view backend,
    std::string_view device_name,
    const psycles_bench::BenchOptions &bench_opt) {
    const auto target_pixels = bench_opt.scale == 0u ? 1920u * 1080u : bench_opt.scale;
    // Keep 16:9 aspect and 8x8 extent multiples for baseline-comparable
    // benchmark shapes (the tiled 32x4 kernels guard ragged edges exactly).
    const auto width = bench_opt.scale == 0u
        ? 1920u
        : std::max(8u, (static_cast<std::uint32_t>(std::sqrt(static_cast<double>(target_pixels) * 16.0 / 9.0)) + 7u) & ~7u);
    const auto height = bench_opt.scale == 0u
        ? 1080u
        : std::max(8u, ((target_pixels + width - 1u) / width + 7u) & ~7u);
    const auto pixels = static_cast<std::size_t>(width) * height;

    luisa::vector<luisa::float4> raw(pixels * guiding::raw_pixel_stride, luisa::make_float4(0.0f));
    luisa::vector<luisa::uint> sample_count(pixels);
    for (std::uint32_t y = 0u; y < height; ++y) {
        for (std::uint32_t x = 0u; x < width; ++x) {
            const auto pixel = static_cast<std::size_t>(y) * width + x;
            const auto base = pixel * guiding::raw_pixel_stride;
            const float fx = static_cast<float>(x) / static_cast<float>(width);
            const float fy = static_cast<float>(y) / static_cast<float>(height);
            // Alternate channel signs so benchmark verification also covers
            // signed RGBE mantissas (not just positive radiance).
            const float sy = ((x + y) & 1u) != 0u ? -1.0f : 1.0f;
            const float sz = ((x / 3u + y) & 1u) != 0u ? -1.0f : 1.0f;
            raw[base + guiding::raw_scatter_slot] = luisa::make_float4(
                0.25f + fx, (0.5f + 0.5f * fy) * sy,
                (0.75f + 0.25f * fx * fy) * sz, 0.0f);
            raw[base + guiding::raw_transmit_slot] = luisa::make_float4(
                0.5f + 0.5f * fy, (0.25f + 0.5f * fx) * sz,
                (1.0f - 0.25f * fx * fy) * sy, 0.0f);
            sample_count[pixel] = pixel % 64u + 1u;
        }
    }

    auto raw_buffer = device.create_buffer<luisa::float4>(raw.size());
    auto count_buffer = device.create_buffer<luisa::uint>(sample_count.size());
    auto intermediate_buffer = device.create_buffer<luisa::uint>(pixels * guiding::denoised_pixel_stride);
    auto denoised_buffer = device.create_buffer<luisa::uint>(pixels * guiding::denoised_pixel_stride);
    stream << raw_buffer.copy_from(luisa::span{raw})
           << count_buffer.copy_from(luisa::span{sample_count}) << synchronize();

    // Production component emits canonical volume_guiding_filter_{x,y} cost models.
    VolumeGuidingFilter production_filter{device};
    production_filter.dispatch(stream, raw_buffer, count_buffer,
                               intermediate_buffer, denoised_buffer, width, height);
    stream << synchronize();

    auto filter_x = psycles_bench::compile_bench_kernel(
        device, "volume_guiding_filter_x", make_bench_filter_x());
    auto filter_y = psycles_bench::compile_bench_kernel(
        device, "volume_guiding_filter_y", make_bench_filter_y());

    std::vector<psycles_bench::BenchCaseResult> results;
    const auto shape = std::to_string(width) + "x" + std::to_string(height);
    for (const auto pass : {0u, 1u}) {
        const std::string_view name = pass == 0u ? "volume_guiding_filter_x" : "volume_guiding_filter_y";
        if (!psycles_bench::bench_kernel_selected(bench_opt, name)) { continue; }
        // Match VolumeGuidingFilter::dispatch(): launch whole 32x4 (X) / 32x8
        // (Y) tiles so no lane is clipped by the codegen's dispatch_size
        // prologue guard before cooperative shared staging.
                const auto bx = pass == 0u ? bench_block_x : bench_y_block_x;
        const auto by = pass == 0u ? bench_block_y : bench_y_block_y;
        const auto dispatch_width =
            (width + bx - 1u) / bx * bx;
        const auto dispatch_height =
            pass == 0u
                ? (height + by - 1u) / by * by
                : (height + bench_y_output_rows - 1u) /
                      bench_y_output_rows * bench_y_block_y;
        auto dispatch_once = [&]() noexcept {
            if (pass == 0u) {
                stream << filter_x(raw_buffer, count_buffer, intermediate_buffer, width)
                              .dispatch(dispatch_width, dispatch_height);
            } else {
                stream << filter_y(intermediate_buffer, denoised_buffer, width, height)
                              .dispatch(dispatch_width, dispatch_height);
            }
        };
        psycles_bench::BenchCaseResult result;
        result.kernel = std::string{name};
        result.shape = shape;
        result.block_size = bx * by;
        result.dispatch_size = luisa::make_uint3(dispatch_width, dispatch_height, 1u);
        result.timing = psycles_bench::measure_gpu_kernel(stream, bench_opt, dispatch_once);
        psycles_bench::run_profile_scope(device, stream, bench_opt, name, dispatch_once);

        auto ok = true;
        if (!bench_opt.skip_verify) {
            luisa::vector<luisa::uint> words(pixels * guiding::denoised_pixel_stride);
            if (pass == 0u) {
                stream << intermediate_buffer.copy_to(luisa::span{words}) << synchronize();
            } else {
                stream << denoised_buffer.copy_to(luisa::span{words}) << synchronize();
            }
            ok = verify_filtered_output(words, raw, sample_count, width, height, pass == 1u);
        }
        result.verified = !bench_opt.skip_verify && ok;
        result.correctness = ok ? "PASS" : "FAIL";
        const double ms = std::max(result.timing.median_ms, 1.0e-9);
        if (pass == 0u) {
            // Unique DRAM traffic: 2x float4 raw + uint count read, 2x uint RGBE written per pixel.
            constexpr double bytes_per_pixel = 2.0 * 16.0 + 4.0 + 2.0 * 4.0;
            result.throughput = static_cast<double>(pixels) * bytes_per_pixel / (ms * 1.0e-3) / 1.0e9;
            result.unit = "GB/s";
        } else {
            result.throughput = static_cast<double>(pixels) / (ms * 1.0e-3) / 1.0e6;
            result.unit = "Mpx/s";
        }
        result.cost_model_path = psycles_bench::bench_cost_model_path(device, name);
        if (!ok) {
            std::cerr << "Cycles VSPG " << name << " output verification failed on " << backend << '\n';
        }
        results.emplace_back(std::move(result));
    }

    psycles_bench::print_bench_summary(results);
    bool json_ok = true;
    if (!bench_opt.json_path.empty()) {
        json_ok = psycles_bench::write_bench_json(
            bench_opt.json_path, backend, device_name,
            "psycles_luisa_volume_guiding_tests", results);
        if (!json_ok) {
            std::cerr << "Failed to write benchmark JSON to " << bench_opt.json_path << '\n';
        }
    }
    const bool all_passed = std::all_of(results.begin(), results.end(), [](const auto &r) {
        return r.correctness == "PASS";
    });
    return all_passed && json_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}// namespace

int main(int argc, char **argv) {
    const auto bench_opt = psycles_bench::parse_bench_options(argc, argv);
    if (bench_opt.list_only) {
        std::cout << "volume_guiding_filter_x\nvolume_guiding_filter_y\n";
        return EXIT_SUCCESS;
    }
    const auto backend =
        std::string_view{
            argc > 1 ? argv[1] : "fallback"};
    Context context{argv[0]};
    // Volk uses process-global dispatch tables: enumerate device names before
    // creating a live Vulkan device.
    const auto names = bench_opt.enabled
                           ? context.backend_device_names(backend)
                           : luisa::vector<luisa::string>{};
    const auto device_name =
        names.empty() ? std::string_view{"unknown"}
                      : std::string_view{names.front().c_str(), names.front().size()};
    auto device = context.create_device(backend);
    auto stream = device.create_stream();

    constexpr std::array codec_expected{
        0x00000000u,
        0x10204080u,
        0xb1c08040u,
        0x5f0180ffu,
        0x00000001u,
        0x00000000u,
        0xd0008000u,
        0x38204080u};
    constexpr std::array codec_decoded{
        luisa::float3{0.0f, 0.0f, 0.0f},
        luisa::float3{1.0f, 0.5f, 0.25f},
        luisa::float3{-1.0f, 2.0f, -3.0f},
        luisa::float3{65280.0f, -32768.0f, 256.0f},
        luisa::float3{0x1p-23f, 0.0f, 0.0f},
        luisa::float3{0.0f, 0.0f, 0.0f},
        luisa::float3{-0.0f, -1.0f, 0.0f},
        luisa::float3{256.0f, 128.0f, -64.0f}};

    auto codec_packed =
        device.create_buffer<luisa::uint>(
            codec_expected.size());
    auto codec_rgb =
        device.create_buffer<luisa::float4>(
            codec_expected.size());
    Kernel1D codec =
        [](BufferUInt packed,
           BufferFloat4 decoded) noexcept {
            const auto write =
                [&](std::uint32_t index,
                    Float3 rgb) noexcept {
                    const auto rgbe =
                        guiding::encode_rgbe(rgb);
                    packed.write(index, rgbe);
                    decoded.write(
                        index,
                        make_float4(
                            guiding::decode_rgbe(
                                rgbe),
                            0.0f));
                };
            write(0u, make_float3(0.0f));
            write(1u, make_float3(
                          1.0f, 0.5f, 0.25f));
            write(2u, make_float3(
                          -1.0f, 2.0f, -3.0f));
            write(3u, make_float3(
                          65280.0f,
                          -32640.0f,
                          255.0f));
            write(4u, make_float3(
                          0x1p-24f,
                          0.0f,
                          0.0f));
            write(5u, make_float3(
                          0x1p-25f,
                          0.0f,
                          0.0f));
            write(6u, make_float3(
                          -0.0f,
                          -1.0f,
                          0.0f));
            write(7u, make_float3(
                          255.5f,
                          127.75f,
                          -63.875f));
        };
    auto codec_shader =
        device.compile(
            codec,
            ShaderOption{
                .enable_cache = true,
                .enable_fast_math = false});
    std::array<luisa::uint, codec_expected.size()>
        actual_codec{};
    std::array<luisa::float4, codec_expected.size()>
        actual_decoded{};
    stream
        << codec_shader(codec_packed, codec_rgb)
               .dispatch(1u)
        << codec_packed.copy_to(
               luisa::span{actual_codec})
        << codec_rgb.copy_to(
               luisa::span{actual_decoded})
        << synchronize();
    for (std::size_t index = 0u;
         index < codec_expected.size();
         ++index) {
        if (actual_codec[index] !=
            codec_expected[index]) {
            fail(backend,
                 "RGBE encode",
                 index,
                 actual_codec[index],
                 codec_expected[index]);
        }
        if (!same_float3(
                actual_decoded[index],
                codec_decoded[index])) {
            std::cerr
                << "Cycles VSPG RGBE decode oracle "
                   "failed on "
                << backend << " at record " << index
                << '\n';
            return EXIT_FAILURE;
        }
    }

    if (bench_opt.enabled) {
        return run_volume_guiding_benchmark(device, stream, backend, device_name, bench_opt);
    }

    constexpr auto width = 4u;
    constexpr auto height = 3u;
    constexpr auto pixels = width * height;
    luisa::vector<luisa::float4> raw(
        pixels * guiding::raw_pixel_stride);
    luisa::vector<luisa::uint> sample_count(
        pixels);
    for (auto y = 0u; y < height; ++y) {
        for (auto x = 0u; x < width; ++x) {
            const auto pixel = y * width + x;
            const auto base =
                pixel *
                guiding::raw_pixel_stride;
            raw[
                base +
                guiding::raw_scatter_slot] =
                luisa::make_float4(
                    static_cast<float>(x + 1u) *
                        0.25f,
                    static_cast<float>(y + 1u) *
                        -0.5f,
                    static_cast<float>(
                        (x + 1u) * (y + 1u)) *
                        0.125f,
                    0.0f);
            raw[
                base +
                guiding::raw_transmit_slot] =
                luisa::make_float4(
                    1.0f +
                        0.1f *
                            static_cast<float>(
                                pixel),
                    0.25f *
                        static_cast<float>(
                            static_cast<int>(
                                pixel % 3u) -
                            1),
                    -0.05f *
                        static_cast<float>(
                            pixel + 1u),
                    0.0f);
            sample_count[pixel] =
                pixel % 4u + 1u;
        }
    }

    auto raw_buffer =
        device.create_buffer<luisa::float4>(
            raw.size());
    auto count_buffer =
        device.create_buffer<luisa::uint>(
            sample_count.size());
    auto intermediate_buffer =
        device.create_buffer<luisa::uint>(
            pixels *
            guiding::denoised_pixel_stride);
    auto denoised_buffer =
        device.create_buffer<luisa::uint>(
            pixels *
            guiding::denoised_pixel_stride);
    VolumeGuidingFilter filter{device};
    stream
        << raw_buffer.copy_from(luisa::span{raw})
        << count_buffer.copy_from(
               luisa::span{sample_count});
    filter.dispatch(stream,
                    raw_buffer,
                    count_buffer,
                    intermediate_buffer,
                    denoised_buffer,
                    width,
                    height);

    constexpr std::array expected_x{
        0x4d4fd39fu, 0x6e101edeu,
        0x4d66e1cbu, 0x6e1416f3u,
        0x4d66b6cbu, 0x6e140acdu,
        0x4d4f759fu, 0x6e100489u,
        0x4e4fd34fu, 0x2f1d0499u,
        0x4e66e166u, 0x2f2104a7u,
        0x4e66b666u, 0x2f1c018bu,
        0x4d9feb9fu, 0x6e2702b8u,
        0x4f3c9f28u, 0x2f320bc4u,
        0x4f4ca933u, 0x2f3707d4u,
        0x4f4c8933u, 0x2f2f04afu,
        0x4e77b04fu, 0x2e3f06e7u};
    constexpr std::array expected_y{
        0x0d51d75du, 0x0e1b04a6u,
        0x0d67e577u, 0x0e1f03b5u,
        0x0d67b977u, 0x0e1b0197u,
        0x0ca1eeb9u, 0x0d2702c8u,
        0x0e369036u, 0x0e2800d1u,
        0x0e459a46u, 0x0e2d00e4u,
        0x0d8bf98bu, 0x0e2700beu,
        0x0d6ca06cu, 0x0d3600fbu,
        0x0e348b2eu, 0x0e2804c0u,
        0x0e43943bu, 0x0e2d03d0u,
        0x0d86f077u, 0x0e2701adu,
        0x0d689a5cu, 0x0d3501e5u};
    std::array<luisa::uint, expected_x.size()>
        actual_x{};
    std::array<luisa::uint, expected_y.size()>
        actual_y{};
    stream
        << intermediate_buffer.copy_to(
               luisa::span{actual_x})
        << denoised_buffer.copy_to(
               luisa::span{actual_y})
        << synchronize();
    for (std::size_t index = 0u;
         index < expected_x.size();
         ++index) {
        if (actual_x[index] != expected_x[index]) {
            fail(backend,
                 "filter X",
                 index,
                 actual_x[index],
                 expected_x[index]);
        }
        if (actual_y[index] != expected_y[index]) {
            fail(backend,
                 "filter Y",
                 index,
                 actual_y[index],
                 expected_y[index]);
        }
    }
    return EXIT_SUCCESS;
}
